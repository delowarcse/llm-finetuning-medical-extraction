import json
import random

from medextract.data import write_jsonl
from medextract.infer import Extractor
from medextract.prompts import build_messages, format_target, render_prompt
from medextract.train import (
    IGNORE,
    TrainConfig,
    collate,
    encode_example,
    length_grouped_batches,
    train,
)


def test_format_target_is_canonical():
    s = format_target({"relations": [["a", "b"]], "chemicals": ["a"], "diseases": ["b"]})
    assert s == '{"chemicals": ["a"], "diseases": ["b"], "relations": [["a", "b"]]}'


def test_build_messages_with_shots(records):
    msgs = build_messages("new text", shots=records)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert json.loads(msgs[2]["content"]) == records[0]["target"]
    assert msgs[-1]["content"].endswith("new text")


def test_render_prompt_fallback_template(tiny_tokenizer):
    p = render_prompt(tiny_tokenizer, build_messages("abc"))
    assert p.startswith("### System:") and p.endswith("### Assistant:\n")


def test_encode_example_masks_prompt(records, tiny_tokenizer):
    ex = encode_example(records[0], tiny_tokenizer, max_seq_len=4096)
    ids, labels = ex["input_ids"], ex["labels"]
    assert len(ids) == len(labels)
    n_prompt = labels.index(next(x for x in labels if x != IGNORE))
    assert all(x == IGNORE for x in labels[:n_prompt])
    assert labels[n_prompt:] == ids[n_prompt:]
    answer = tiny_tokenizer.decode(ids[n_prompt:])
    assert answer == format_target(records[0]["target"]) + "</s>"


def test_encode_example_drops_overlong(records, tiny_tokenizer):
    assert encode_example(records[0], tiny_tokenizer, max_seq_len=10) is None


def test_collate_pads_and_masks():
    batch = [{"input_ids": [5, 6, 7], "labels": [IGNORE, 6, 7]}, {"input_ids": [5], "labels": [5]}]
    b = collate(batch, pad_id=0)
    assert b["input_ids"].tolist() == [[5, 6, 7], [5, 0, 0]]
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert b["labels"].tolist() == [[IGNORE, 6, 7], [5, IGNORE, IGNORE]]


def test_length_grouped_batches_cover_everything_once():
    exs = [
        {"input_ids": [0] * n, "i": i}
        for i, n in enumerate(random.Random(0).sample(range(1, 200), 50))
    ]
    batches = length_grouped_batches(exs, batch_size=4, rng=random.Random(1), mega=4)
    seen = sorted(x["i"] for b in batches for x in b)
    assert seen == list(range(50))
    assert all(len(b) <= 4 for b in batches)


def test_train_end_to_end_tiny_model(tmp_path, records, tiny_model, tiny_tokenizer):
    write_jsonl(tmp_path / "train.jsonl", records * 4)
    write_jsonl(tmp_path / "dev.jsonl", records)
    cfg = TrainConfig(
        output_dir=str(tmp_path / "run"),
        train_file=str(tmp_path / "train.jsonl"),
        dev_file=str(tmp_path / "dev.jsonl"),
        max_seq_len=4096,
        lora_r=4,
        lora_alpha=8,
        epochs=2,
        batch_size=2,
        grad_accum=2,
        lr=1e-2,
        eval_every=2,
        log_every=1,
        device="cpu",
    )
    summary = train(cfg, model=tiny_model, tokenizer=tiny_tokenizer)
    assert summary["optimizer_steps"] == 4
    assert 0 < summary["trainable_params"] < summary["total_params"]
    assert (tmp_path / "run" / "adapter" / "adapter_config.json").exists()
    rows = [json.loads(x) for x in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    losses = [r["loss"] for r in rows if "loss" in r]
    dev = [r["dev_loss"] for r in rows if "dev_loss" in r]
    assert len(losses) == 4 and len(dev) == 3
    assert min(dev[1:]) < dev[0]  # a high learning rate on repeated data must reduce dev loss


def test_extractor_generates_with_tiny_model(records, tiny_model, tiny_tokenizer):
    ex = Extractor(
        "unused", model=tiny_model, tokenizer=tiny_tokenizer, max_new_tokens=8, device="cpu"
    )
    raw, n_tok = ex.generate([r["text"] for r in records])
    assert len(raw) == 2 and all(isinstance(x, str) for x in raw)
    assert all(0 <= n <= 8 for n in n_tok)
    assert tiny_tokenizer.padding_side == "left"
    assert ex.extract(records[0]["text"]).valid in (True, False)
