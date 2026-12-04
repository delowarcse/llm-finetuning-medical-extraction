"""BC5CDR corpus: download, PubTator parsing, and conversion to extraction targets.

BC5CDR (BioCreative V Chemical Disease Relation) has 1,500 PubMed abstracts split
500/500/500 into train/dev/test, with every chemical and disease mention annotated
and linked to MeSH, plus document-level "chemical induces disease" (CID) relations
between MeSH ids. It is a U.S. Government work in the public domain.

Each abstract becomes one supervised example:

    text   = title + " " + abstract
    target = {"chemicals": [...], "diseases": [...], "relations": [[chemical, disease], ...]}

Entity names are copied from the text (first surface form of each distinct name), and
relations use those same names, so the model never has to produce MeSH ids. Scoring maps
predicted relation names back to ids through the document's own mentions (see metrics.py).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import urllib.request
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .text import norm

log = logging.getLogger(__name__)

CDR_URL = "https://huggingface.co/datasets/bigbio/bc5cdr/resolve/main/CDR_Data.zip"
CDR_SHA256 = "0a359a7f038d283a7b05b084fa73de014e7410e1f5d7034bf3fd01f016fc2444"
SPLIT_FILES = {
    "train": "CDR_Data/CDR.Corpus.v010516/CDR_TrainingSet.PubTator.txt",
    "dev": "CDR_Data/CDR.Corpus.v010516/CDR_DevelopmentSet.PubTator.txt",
    "test": "CDR_Data/CDR.Corpus.v010516/CDR_TestSet.PubTator.txt",
}
TYPES = {"Chemical": "chemicals", "Disease": "diseases"}


@dataclass
class Mention:
    start: int
    end: int
    text: str
    type: str  # "Chemical" | "Disease"
    ids: tuple[str, ...]  # MeSH ids; ("-1",) when unlinked; several for composite mentions


@dataclass
class Doc:
    pmid: str
    title: str
    abstract: str
    mentions: list[Mention] = field(default_factory=list)
    relations: list[tuple[str, str]] = field(default_factory=list)  # (chemical id, disease id)

    @property
    def text(self) -> str:
        # PubTator offsets index into title + " " + abstract.
        return f"{self.title} {self.abstract}"


# ---------------------------------------------------------------------------- download


def download_cdr(raw_dir: str | Path, url: str = CDR_URL) -> Path:
    """Download CDR_Data.zip once and verify its checksum."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "CDR_Data.zip"
    if not path.exists():
        log.info("downloading %s", url)
        with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (fixed https URL)
            data = r.read()
        path.write_bytes(data)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != CDR_SHA256:
        raise ValueError(f"checksum mismatch for {path}: {digest}")
    return path


def read_split(zip_path: str | Path, split: str) -> list[Doc]:
    with zipfile.ZipFile(zip_path) as zf, zf.open(SPLIT_FILES[split]) as f:
        return list(parse_pubtator(io.TextIOWrapper(f, encoding="utf-8")))


# ---------------------------------------------------------------------------- parsing


def parse_pubtator(lines: Iterable[str]) -> Iterator[Doc]:
    """Parse PubTator: `pmid|t|title`, `pmid|a|abstract`, then tab-separated annotations.

    Mention lines: pmid, start, end, text, type, ids[, individual mentions].
    Relation lines: pmid, CID, chemical id, disease id. Documents end with a blank line.
    """
    doc: Doc | None = None
    for raw in lines:
        line = raw.rstrip("\n").rstrip("\r")
        if not line.strip():
            if doc is not None:
                yield doc
                doc = None
            continue
        if "|t|" in line[:20]:
            pmid, _, title = line.split("|", 2)
            doc = Doc(pmid=pmid, title=title, abstract="")
            continue
        if "|a|" in line[:20]:
            assert doc is not None
            doc.abstract = line.split("|", 2)[2]
            continue
        cols = line.split("\t")
        assert doc is not None and cols[0] == doc.pmid, f"unexpected line: {line[:80]}"
        if len(cols) >= 4 and cols[1] == "CID":
            doc.relations.append((cols[2], cols[3]))
        elif len(cols) >= 6:
            doc.mentions.append(
                Mention(
                    start=int(cols[1]),
                    end=int(cols[2]),
                    text=cols[3],
                    type=cols[4],
                    ids=tuple(cols[5].split("|")),
                )
            )
    if doc is not None:
        yield doc


# ---------------------------------------------------------------------------- targets


def build_target(doc: Doc) -> dict:
    """The JSON the model is trained to produce for one document."""
    out: dict[str, list] = {"chemicals": [], "diseases": [], "relations": []}
    seen: dict[str, set[str]] = {"chemicals": set(), "diseases": set()}
    first_name: dict[tuple[str, str], str] = {}  # (type, MeSH id) -> first surface form
    for m in sorted(doc.mentions, key=lambda m: m.start):
        key = TYPES.get(m.type)
        if key is None:
            continue
        n = norm(m.text)
        if n and n not in seen[key]:
            seen[key].add(n)
            out[key].append(m.text)
        for i in m.ids:
            first_name.setdefault((m.type, i), m.text)

    order = {name: i for i, name in enumerate(out["chemicals"] + out["diseases"])}
    pairs = []
    for chem_id, dis_id in doc.relations:
        c = first_name.get(("Chemical", chem_id))
        d = first_name.get(("Disease", dis_id))
        if c is None or d is None:
            continue
        pair = [c, d]
        if pair not in pairs:
            pairs.append(pair)
    pairs.sort(key=lambda p: (order.get(p[0], 1e9), order.get(p[1], 1e9)))
    out["relations"] = pairs
    return out


def build_gold(doc: Doc) -> dict:
    """What scoring needs: normalised entity sets, relation id pairs, and name -> ids maps."""
    name2id: dict[str, dict[str, list[str]]] = {"chemicals": {}, "diseases": {}}
    ents: dict[str, list[str]] = {"chemicals": [], "diseases": []}
    for m in doc.mentions:
        key = TYPES.get(m.type)
        if key is None:
            continue
        n = norm(m.text)
        if n not in ents[key]:
            ents[key].append(n)
        ids = name2id[key].setdefault(n, [])
        for i in m.ids:
            if i != "-1" and i not in ids:
                ids.append(i)
    rels = sorted({(c, d) for c, d in doc.relations})
    return {
        "chemicals": ents["chemicals"],
        "diseases": ents["diseases"],
        "relations": [list(r) for r in rels],
        "name2id": name2id,
    }


def to_record(doc: Doc) -> dict:
    return {"id": doc.pmid, "text": doc.text, "target": build_target(doc), "gold": build_gold(doc)}


# ---------------------------------------------------------------------------- jsonl


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare(raw_dir: str | Path, out_dir: str | Path) -> dict[str, int]:
    """Download BC5CDR and write train/dev/test JSONL. Returns document counts."""
    zip_path = download_cdr(raw_dir)
    counts = {}
    for split in SPLIT_FILES:
        docs = read_split(zip_path, split)
        for d in docs:  # offsets must line up with the text we train on
            for m in d.mentions:
                if d.text[m.start : m.end] != m.text:
                    raise ValueError(f"offset mismatch in {d.pmid}: {m}")
        counts[split] = write_jsonl(Path(out_dir) / f"{split}.jsonl", map(to_record, docs))
    return counts
