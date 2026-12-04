"""Supervised LoRA fine-tuning with a plain PyTorch loop.

Deliberately small and explicit rather than wrapped in a trainer framework:
  * completion-only loss: prompt tokens are masked with -100, so the model is trained only
    on the JSON it must produce (and the end-of-turn token that stops it)
  * length-grouped batching to cut padding waste
  * gradient accumulation, AdamW on LoRA parameters only, linear warmup + cosine decay,
    gradient clipping
  * periodic dev-loss evaluation; the adapter with the best dev loss is kept
  * a JSONL log of loss, learning rate and throughput for every logging step
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .data import read_jsonl
from .modeling import (
    add_lora,
    count_parameters,
    load_model,
    load_tokenizer,
    pick_device,
    pick_dtype,
)
from .prompts import build_messages, completion_suffix, format_target, render_prompt

log = logging.getLogger(__name__)
IGNORE = -100


@dataclass
class TrainConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    output_dir: str = "runs/lora"
    train_file: str = "data/processed/train.jsonl"
    dev_file: str = "data/processed/dev.jsonl"
    max_train_examples: int | None = None
    max_dev_examples: int = 64
    max_seq_len: int = 1024
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str | list[str] = "all-linear"
    # optimisation
    epochs: float = 2.0
    batch_size: int = 4
    grad_accum: int = 4
    lr: float = 2e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    # runtime
    device: str = "auto"
    dtype: str = "auto"
    load_in_4bit: bool = False
    gradient_checkpointing: bool = False
    threads: int | None = None
    eval_every: int = 25  # optimizer steps
    log_every: int = 5
    seed: int = 42
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> TrainConfig:
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        known = set(cls.__dataclass_fields__)
        extra = {k: data.pop(k) for k in list(data) if k not in known}
        return cls(**data, extra=extra)


# ---------------------------------------------------------------------------- examples


def encode_example(record: dict, tokenizer, max_seq_len: int) -> dict | None:
    """Tokenise prompt + target; labels cover only the target. None if too long."""
    prompt = render_prompt(tokenizer, build_messages(record["text"]))
    answer = format_target(record["target"]) + completion_suffix(tokenizer)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(a_ids) > max_seq_len:
        return None
    return {"input_ids": p_ids + a_ids, "labels": [IGNORE] * len(p_ids) + a_ids}


def encode_all(records: list[dict], tokenizer, max_seq_len: int) -> list[dict]:
    out = [e for r in records if (e := encode_example(r, tokenizer, max_seq_len)) is not None]
    dropped = len(records) - len(out)
    if dropped:
        log.warning(
            "dropped %d/%d examples longer than %d tokens", dropped, len(records), max_seq_len
        )
    return out


def collate(batch: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    n = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, x in enumerate(batch):
        k = len(x["input_ids"])
        ids[i, :k] = torch.tensor(x["input_ids"])
        labels[i, :k] = torch.tensor(x["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def length_grouped_batches(
    examples: list[dict], batch_size: int, rng: random.Random, mega: int = 32
) -> list[list[dict]]:
    """Shuffle, sort within mega-batches by length, cut into batches, shuffle the batches."""
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    batches = []
    span = batch_size * mega
    for s in range(0, len(idx), span):
        chunk = sorted(idx[s : s + span], key=lambda i: len(examples[i]["input_ids"]))
        batches += [
            [examples[i] for i in chunk[b : b + batch_size]]
            for b in range(0, len(chunk), batch_size)
        ]
    rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------------------- loop


@torch.no_grad()
def dev_loss(model, examples: list[dict], batch_size: int, pad_id: int, device) -> float:
    """Token-weighted mean loss over the target tokens of the dev examples."""
    model.eval()
    total, count = 0.0, 0
    for s in range(0, len(examples), batch_size):
        b = {k: v.to(device) for k, v in collate(examples[s : s + batch_size], pad_id).items()}
        n_tok = int((b["labels"][:, 1:] != IGNORE).sum())
        total += float(model(**b).loss) * n_tok
        count += n_tok
    model.train()
    return total / max(count, 1)


def train(cfg: TrainConfig, model=None, tokenizer=None) -> dict:
    """Run LoRA SFT. `model` / `tokenizer` can be injected (tests use a tiny random model)."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    device = pick_device(cfg.device)
    dtype = pick_dtype(device, cfg.dtype)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = tokenizer or load_tokenizer(cfg.model)
    if model is None:
        model = load_model(cfg.model, device, dtype, load_in_4bit=cfg.load_in_4bit)
    else:
        model.to(device)
    model = add_lora(
        model,
        r=cfg.lora_r,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        gradient_checkpointing=cfg.gradient_checkpointing,
        quantized=cfg.load_in_4bit,
    )
    trainable, total = count_parameters(model)
    log.info(
        "trainable params: %s / %s (%.2f%%)",
        f"{trainable:,}",
        f"{total:,}",
        100 * trainable / total,
    )

    train_recs = read_jsonl(cfg.train_file)
    if cfg.max_train_examples:
        train_recs = rng.sample(train_recs, min(cfg.max_train_examples, len(train_recs)))
    dev_recs = read_jsonl(cfg.dev_file)[: cfg.max_dev_examples]
    train_ex = encode_all(train_recs, tokenizer, cfg.max_seq_len)
    dev_ex = encode_all(dev_recs, tokenizer, cfg.max_seq_len)
    pad_id = tokenizer.pad_token_id

    steps_per_epoch = math.ceil(len(train_ex) / cfg.batch_size / cfg.grad_accum)
    total_steps = max(1, math.ceil(steps_per_epoch * cfg.epochs))
    warmup = max(1, int(cfg.warmup_ratio * total_steps)) if cfg.warmup_ratio else 0
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    log_path = out_dir / "train_log.jsonl"
    log_f = log_path.open("w", encoding="utf-8")

    def record(row: dict) -> None:
        log_f.write(json.dumps(row) + "\n")
        log_f.flush()

    best = dev_loss(model, dev_ex, cfg.batch_size, pad_id, device) if dev_ex else float("inf")
    record({"step": 0, "dev_loss": best})
    log.info("step 0 | dev loss %.4f | %d optimizer steps planned", best, total_steps)
    best_step = 0

    model.train()
    step, micro, t0 = 0, 0, time.time()
    run_loss, run_tok, win_tok, win_t = 0.0, 0, 0, time.time()
    batches: list[list[dict]] = []
    while step < total_steps:
        if not batches:
            batches = length_grouped_batches(train_ex, cfg.batch_size, rng)
        b = {k: v.to(device) for k, v in collate(batches.pop(), pad_id).items()}
        loss = model(**b).loss
        (loss / cfg.grad_accum).backward()
        n_tok = int((b["labels"][:, 1:] != IGNORE).sum())
        run_loss += float(loss.detach()) * n_tok
        run_tok += n_tok
        win_tok += int(b["attention_mask"].sum())
        micro += 1
        if micro % cfg.grad_accum:
            continue

        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % cfg.log_every == 0 or step == total_steps:
            now = time.time()
            row = {
                "step": step,
                "epoch": round(step / steps_per_epoch, 3),
                "loss": run_loss / max(run_tok, 1),
                "lr": sched.get_last_lr()[0],
                "tokens_per_s": win_tok / max(now - win_t, 1e-9),
                "elapsed_s": round(now - t0, 1),
            }
            record(row)
            log.info(
                "step %d/%d | loss %.4f | lr %.2e | %.0f tok/s",
                step, total_steps, row["loss"], row["lr"], row["tokens_per_s"],
            )  # fmt: skip
            run_loss, run_tok, win_tok, win_t = 0.0, 0, 0, now

        if dev_ex and (step % cfg.eval_every == 0 or step == total_steps):
            dl = dev_loss(model, dev_ex, cfg.batch_size, pad_id, device)
            record({"step": step, "dev_loss": dl})
            log.info("step %d | dev loss %.4f%s", step, dl, " (best)" if dl < best else "")
            if dl < best:
                best, best_step = dl, step
                model.save_pretrained(out_dir / "adapter")
    if best_step == 0:  # no dev set, or dev loss never improved: keep the final weights
        model.save_pretrained(out_dir / "adapter")
    log_f.close()

    summary = {
        "config": asdict(cfg),
        "n_train_examples": len(train_ex),
        "n_dev_examples": len(dev_ex),
        "optimizer_steps": total_steps,
        "best_dev_loss": best,
        "best_step": best_step,
        "trainable_params": trainable,
        "total_params": total,
        "train_seconds": round(time.time() - t0, 1),
        "device": str(device),
        "dtype": str(dtype),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
