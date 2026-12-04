"""Parsing model output and scoring it against BC5CDR gold.

Entities are scored as sets of normalised names per document (a name counts once however
often it appears), micro-averaged over documents. Relations are scored at the MeSH-id level,
the way the BC5CDR CID task is: each predicted (chemical, disease) name pair is mapped to ids
through the document's own annotated mentions, so "cisplatin -> renal toxicity" and
"CDDP -> nephrotoxicity" count as the same relation when the annotators linked them to the
same ids. A pair whose names do not resolve is a false positive.

Beyond accuracy, two failure modes specific to generative extraction are tracked:
  * json_valid: the output parsed into the expected schema
  * hallucination: share of predicted entity names that do not occur in the input text
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from .text import norm

FIELDS = ("chemicals", "diseases", "relations")
_FENCE = re.compile(r"```(?:json)?", re.I)


# ---------------------------------------------------------------------------- parsing


@dataclass
class Parsed:
    valid: bool
    chemicals: list[str] = field(default_factory=list)
    diseases: list[str] = field(default_factory=list)
    relations: list[tuple[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "chemicals": self.chemicals,
            "diseases": self.diseases,
            "relations": [list(r) for r in self.relations],
        }


def parse_output(raw: str) -> Parsed:
    """Extract the first JSON object from model output and check its shape.

    Tolerates code fences and text before/after the object. Anything that does not yield
    an object with list-of-string entity fields is invalid and scored as an empty answer.
    """
    s = _FENCE.sub("", raw)
    start = s.find("{")
    if start < 0:
        return Parsed(valid=False)
    try:
        obj, _ = json.JSONDecoder().raw_decode(s[start:])
    except json.JSONDecodeError:
        return Parsed(valid=False)
    if not isinstance(obj, dict):
        return Parsed(valid=False)

    def str_list(v) -> list[str] | None:
        if v is None:
            return []
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            return None
        return v

    chems, dis = str_list(obj.get("chemicals")), str_list(obj.get("diseases"))
    rels_raw = obj.get("relations", [])
    if chems is None or dis is None or not isinstance(rels_raw, list):
        return Parsed(valid=False)
    rels = []
    for r in rels_raw:
        if isinstance(r, list | tuple) and len(r) == 2 and all(isinstance(x, str) for x in r):
            rels.append((r[0], r[1]))
        elif isinstance(r, dict) and isinstance(r.get("chemical"), str):
            rels.append((r["chemical"], str(r.get("disease", ""))))
        else:
            return Parsed(valid=False)
    return Parsed(valid=True, chemicals=chems, diseases=dis, relations=rels)


# ---------------------------------------------------------------------------- scoring


@dataclass
class DocScore:
    tp: dict[str, int]
    fp: dict[str, int]
    fn: dict[str, int]
    n_pred_entities: int
    n_ungrounded: int
    valid: bool


def score_doc(pred: Parsed, gold: dict, text: str) -> DocScore:
    tp, fp, fn = {}, {}, {}
    for key in ("chemicals", "diseases"):
        p = {n for n in (norm(x) for x in getattr(pred, key)) if n}
        g = set(gold[key])
        tp[key], fp[key], fn[key] = len(p & g), len(p - g), len(g - p)

    gold_rel = {tuple(r) for r in gold["relations"]}
    c2id, d2id = gold["name2id"]["chemicals"], gold["name2id"]["diseases"]
    matched: set[tuple[str, str]] = set()
    wrong: set[tuple[str, str]] = set()
    for c, d in pred.relations:
        cands = {(ci, di) for ci in c2id.get(norm(c), []) for di in d2id.get(norm(d), [])}
        hit = cands & gold_rel
        if hit:
            matched |= hit
        else:
            wrong.add((norm(c), norm(d)))
    tp["relations"], fp["relations"] = len(matched), len(wrong)
    fn["relations"] = len(gold_rel - matched)

    ntext = norm(text)
    ents = [n for n in (norm(x) for x in pred.chemicals + pred.diseases) if n]
    ungrounded = sum(1 for n in ents if n not in ntext)
    return DocScore(tp, fp, fn, len(ents), ungrounded, pred.valid)


def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _counts(scores: list[DocScore]) -> np.ndarray:
    """docs x fields x (tp, fp, fn), for vectorised bootstrap."""
    return np.array(
        [[[s.tp[k], s.fp[k], s.fn[k]] for k in FIELDS] for s in scores], dtype=np.float64
    )


def _f1_from_counts(c: np.ndarray) -> np.ndarray:
    """c: (..., fields, 3) summed counts -> (..., fields + 1) F1, last column = entity micro."""
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    ent = c[..., :2, :].sum(axis=-2)
    tp = np.concatenate([tp, ent[..., :1]], axis=-1)
    fp = np.concatenate([fp, ent[..., 1:2]], axis=-1)
    fn = np.concatenate([fn, ent[..., 2:3]], axis=-1)
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


F1_KEYS = (*FIELDS, "entities")


def aggregate(scores: list[DocScore], n_boot: int = 1000, seed: int = 0) -> dict:
    """Micro P/R/F1 per field, entity micro-F1, bootstrap 95% CIs, validity, hallucination."""
    c = _counts(scores)
    total = c.sum(axis=0)
    out: dict = {"n_docs": len(scores)}
    for i, k in enumerate(FIELDS):
        p, r, f = _prf(*total[i])
        out[k] = {"precision": p, "recall": r, "f1": f}
    p, r, f = _prf(*total[:2].sum(axis=0))
    out["entities"] = {"precision": p, "recall": r, "f1": f}

    if scores and n_boot:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(scores), size=(n_boot, len(scores)))
        boot = _f1_from_counts(c[idx].sum(axis=1))  # n_boot x 4
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for j, k in enumerate(F1_KEYS):
            out[k]["f1_ci"] = [float(lo[j]), float(hi[j])]

    n_ent = sum(s.n_pred_entities for s in scores)
    out["json_valid"] = float(np.mean([s.valid for s in scores])) if scores else 0.0
    out["hallucination"] = sum(s.n_ungrounded for s in scores) / n_ent if n_ent else 0.0
    return out


def paired_bootstrap(
    a: list[DocScore], b: list[DocScore], n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Two-sided p-value that systems a and b have equal F1, per field (same docs, same order)."""
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs the same documents for both systems")
    ca, cb = _counts(a), _counts(b)
    obs = _f1_from_counts(ca.sum(0)) - _f1_from_counts(cb.sum(0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    delta = _f1_from_counts(ca[idx].sum(1)) - _f1_from_counts(cb[idx].sum(1))
    # Shift the bootstrap distribution to the null (delta = 0) and count as-extreme deltas.
    centred = delta - obs
    p = ((np.abs(centred) >= np.abs(obs)).sum(axis=0) + 1) / (n_boot + 1)
    return {k: float(p[j]) for j, k in enumerate(F1_KEYS)}
