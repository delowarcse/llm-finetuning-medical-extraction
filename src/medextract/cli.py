"""Command line: prepare -> train -> eval -> report, plus predict and merge."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from itertools import zip_longest
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _cmd_prepare(a) -> None:
    from .data import prepare

    counts = prepare(a.raw_dir, a.out_dir)
    print(json.dumps(counts))


def _cmd_train(a) -> None:
    from .train import TrainConfig, train

    cfg = TrainConfig.from_yaml(
        a.config,
        model=a.model,
        output_dir=a.output_dir,
        max_train_examples=a.max_train_examples,
        epochs=a.epochs,
    )
    print(json.dumps(train(cfg), indent=2))


def _cmd_eval(a) -> None:
    import torch

    from .data import read_jsonl
    from .evaluate import run_system, select_shots
    from .infer import Extractor

    if a.threads:
        torch.set_num_threads(a.threads)
    records = read_jsonl(a.test_file)
    if a.limit:
        records = records[: a.limit]
    shots = select_shots(read_jsonl(a.train_file), a.shots) if a.shots else None
    ex = Extractor(a.model, adapter=a.adapter, shots=shots, max_new_tokens=a.max_new_tokens)
    path = run_system(a.name, ex, records, a.preds_dir, batch_size=a.batch_size)
    print(path)


def _cmd_report(a) -> None:
    from .evaluate import error_analysis, report

    md, results = report(a.systems, a.preds_dir, a.test_file, reference=a.reference)
    if a.reference and (Path(a.preds_dir) / f"{a.reference}.jsonl").exists():
        from .data import read_jsonl

        err = error_analysis(Path(a.preds_dir) / f"{a.reference}.jsonl", read_jsonl(a.test_file))
        md += f"\nMost frequent errors of **{a.reference}**:\n\n| Missed | Spurious |\n|---|---|\n"
        for miss, spur in zip_longest(err["missed"], err["spurious"]):
            cells = [f"{x[0]} ({x[1]})" if x else "" for x in (miss, spur)]
            md += f"| {cells[0]} | {cells[1]} |\n"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(md)


def _cmd_predict(a) -> None:
    from .infer import Extractor

    text = Path(a.file).read_text(encoding="utf-8") if a.file else a.text
    if not text:
        sys.exit("give text or --file")
    ex = Extractor(a.model, adapter=a.adapter)
    print(json.dumps(ex.extract(text).as_dict(), indent=2, ensure_ascii=False))


def _cmd_merge(a) -> None:
    from .modeling import load_for_inference, load_tokenizer, pick_device, pick_dtype

    device = pick_device("cpu")
    model = load_for_inference(a.model, a.adapter, device, pick_dtype(device, a.dtype))
    model.save_pretrained(a.out)
    load_tokenizer(a.model).save_pretrained(a.out)
    print(a.out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="medextract", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="download BC5CDR and write train/dev/test JSONL")
    s.add_argument("--raw-dir", default="data/raw")
    s.add_argument("--out-dir", default="data/processed")
    s.set_defaults(fn=_cmd_prepare)

    s = sub.add_parser("train", help="LoRA fine-tuning from a YAML config")
    s.add_argument("--config", default="configs/cpu-qwen0.5b.yaml")
    s.add_argument("--model")
    s.add_argument("--output-dir")
    s.add_argument("--max-train-examples", type=int)
    s.add_argument("--epochs", type=float)
    s.set_defaults(fn=_cmd_train)

    s = sub.add_parser("eval", help="run one system over the test split (resumable)")
    s.add_argument("--name", required=True, help="system name, e.g. zero-shot, few-shot, lora")
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--adapter", help="LoRA adapter directory")
    s.add_argument("--shots", type=int, default=0, help="in-context examples from train")
    s.add_argument("--test-file", default="data/processed/test.jsonl")
    s.add_argument("--train-file", default="data/processed/train.jsonl")
    s.add_argument("--limit", type=int, help="first N test documents")
    s.add_argument("--batch-size", type=int, default=4)
    s.add_argument("--max-new-tokens", type=int, default=512)
    s.add_argument("--preds-dir", default="results/preds")
    s.add_argument("--threads", type=int)
    s.set_defaults(fn=_cmd_eval)

    s = sub.add_parser("report", help="score saved predictions and write a Markdown table")
    s.add_argument("--systems", nargs="+", default=["zero-shot", "few-shot", "lora"])
    s.add_argument("--reference", default="lora")
    s.add_argument("--preds-dir", default="results/preds")
    s.add_argument("--test-file", default="data/processed/test.jsonl")
    s.add_argument("--out", default="results/results.md")
    s.set_defaults(fn=_cmd_report)

    s = sub.add_parser("predict", help="extract from one text")
    s.add_argument("text", nargs="?")
    s.add_argument("--file")
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--adapter")
    s.set_defaults(fn=_cmd_predict)

    s = sub.add_parser("merge", help="merge a LoRA adapter into the base weights")
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--adapter", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--dtype", default="auto")
    s.set_defaults(fn=_cmd_merge)
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if a.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    a.fn(a)


if __name__ == "__main__":
    main()
