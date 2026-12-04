"""Run systems over a test split, score them, and write a comparison report.

Predictions are appended to `results/preds/<system>.jsonl` one document at a time, so a long
CPU run can be interrupted and resumed. Scoring reads those files back, which also means the
report can be regenerated without running any model.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

from .data import read_jsonl
from .metrics import F1_KEYS, aggregate, paired_bootstrap, parse_output, score_doc
from .text import norm

log = logging.getLogger(__name__)


def select_shots(train: list[dict], k: int) -> list[dict]:
    """k in-context examples: the shortest training abstracts that contain at least one relation.

    Short keeps the prompt affordable; requiring a relation makes sure the model sees one.
    Deterministic, so every run of the few-shot baseline uses the same examples.
    """
    pool = [r for r in train if r["target"]["relations"]]
    return sorted(pool, key=lambda r: len(r["text"]))[:k]


def run_system(
    name: str,
    extractor,
    records: list[dict],
    out_dir: str | Path,
    batch_size: int = 4,
) -> Path:
    path = Path(out_dir) / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = (
        {json.loads(line)["id"] for line in path.open(encoding="utf-8")} if path.exists() else set()
    )
    todo = [r for r in records if r["id"] not in done]
    if done:
        log.info("%s: resuming, %d done, %d to go", name, len(done), len(todo))
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for s in range(0, len(todo), batch_size):
            batch = todo[s : s + batch_size]
            raw, n_tok, secs = extractor.timed_batch([r["text"] for r in batch])
            for r, out, n in zip(batch, raw, n_tok, strict=True):
                row = {
                    "id": r["id"],
                    "raw": out,
                    "gen_tokens": n,
                    "batch_seconds": secs / len(batch),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            log.info("%s: %d/%d", name, len(done) + s + len(batch), len(records))
    return path


def load_scores(pred_path: str | Path, records: list[dict]) -> tuple[list, dict]:
    """DocScores in the order of `records` (only documents present in the predictions)."""
    preds = {r["id"]: r for r in read_jsonl(pred_path)}
    scores, meta = [], {"gen_tokens": [], "seconds": []}
    for rec in records:
        p = preds.get(rec["id"])
        if p is None:
            continue
        scores.append(score_doc(parse_output(p["raw"]), rec["gold"], rec["text"]))
        meta["gen_tokens"].append(p["gen_tokens"])
        meta["seconds"].append(p["batch_seconds"])
    return scores, meta


def error_analysis(pred_path: str | Path, records: list[dict], top: int = 15) -> dict:
    """Most frequent missed and spurious entity names, to read failures and not just count them."""
    preds = {r["id"]: r for r in read_jsonl(pred_path)}
    missed, spurious = Counter(), Counter()
    for rec in records:
        p = preds.get(rec["id"])
        if p is None:
            continue
        parsed = parse_output(p["raw"])
        for key in ("chemicals", "diseases"):
            pset = {norm(x) for x in getattr(parsed, key)}
            gset = set(rec["gold"][key])
            missed.update(f"{key[:-1]}: {x}" for x in gset - pset)
            spurious.update(f"{key[:-1]}: {x}" for x in pset - gset)
    return {"missed": missed.most_common(top), "spurious": spurious.most_common(top)}


def _fmt_ci(m: dict) -> str:
    ci = m.get("f1_ci")
    return f"{m['f1']:.3f} ({ci[0]:.3f}-{ci[1]:.3f})" if ci else f"{m['f1']:.3f}"


def report(
    systems: list[str], preds_dir: str | Path, test_file: str | Path, reference: str | None = None
) -> tuple[str, dict]:
    """Markdown comparison of systems on the documents all of them have predictions for."""
    records = read_jsonl(test_file)
    present = [s for s in systems if (Path(preds_dir) / f"{s}.jsonl").exists()]
    ids = None
    for s in present:
        got = {r["id"] for r in read_jsonl(Path(preds_dir) / f"{s}.jsonl")}
        ids = got if ids is None else ids & got
    records = [r for r in records if ids and r["id"] in ids]

    results, scores = {}, {}
    for s in present:
        sc, meta = load_scores(Path(preds_dir) / f"{s}.jsonl", records)
        scores[s] = sc
        agg = aggregate(sc)
        agg["mean_gen_tokens"] = sum(meta["gen_tokens"]) / max(len(sc), 1)
        agg["mean_seconds_per_doc"] = sum(meta["seconds"]) / max(len(sc), 1)
        results[s] = agg

    ref = reference if reference in scores else (present[-1] if present else None)
    lines = [
        f"Documents: {len(records)} (BC5CDR test split, same documents for every system). "
        "F1 with 95% bootstrap CI.",
        "",
        "| System | Chemical F1 | Disease F1 | Relation F1 | Valid JSON | Hallucinated names "
        "| Tokens out | s / doc |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in present:
        r = results[s]
        lines.append(
            f"| {s} | {_fmt_ci(r['chemicals'])} | {_fmt_ci(r['diseases'])} "
            f"| {_fmt_ci(r['relations'])} | {r['json_valid']:.1%} | {r['hallucination']:.1%} "
            f"| {r['mean_gen_tokens']:.0f} | {r['mean_seconds_per_doc']:.1f} |"
        )
    if ref:
        lines += ["", f"Paired bootstrap p-values, each system vs **{ref}** (F1):", ""]
        lines += ["| System | " + " | ".join(F1_KEYS) + " |", "|---" * (len(F1_KEYS) + 1) + "|"]
        for s in present:
            if s == ref:
                continue
            p = paired_bootstrap(scores[s], scores[ref])
            results[s]["p_vs_" + ref] = p
            lines.append(f"| {s} | " + " | ".join(f"{p[k]:.4f}" for k in F1_KEYS) + " |")
        lines += ["", "Precision / recall:", ""]
        lines += ["| System | Chem P / R | Disease P / R | Relation P / R |", "|---|---|---|---|"]
        for s in present:
            r = results[s]
            pr = [f"{r[k]['precision']:.3f} / {r[k]['recall']:.3f}" for k in FIELDS_PR]
            lines.append(f"| {s} | " + " | ".join(pr) + " |")
    return "\n".join(lines) + "\n", results


FIELDS_PR = ("chemicals", "diseases", "relations")
