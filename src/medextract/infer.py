"""Batched greedy extraction with early stopping once the JSON object is complete."""

from __future__ import annotations

import time

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from .metrics import Parsed, parse_output
from .modeling import load_for_inference, load_tokenizer, pick_device, pick_dtype
from .prompts import build_messages, render_prompt


class JsonComplete(StoppingCriteria):
    """Stop a sequence once its first top-level JSON object has closed.

    Base models often keep talking after the JSON ("Explanation: ..."); on CPU those extra
    tokens dominate latency. Tracks brace depth outside string literals on the decoded text.
    """

    def __init__(self, tokenizer, prompt_len: int):
        self.tok = tokenizer
        self.prompt_len = prompt_len

    @staticmethod
    def closed(text: str) -> bool:
        depth, in_str, esc, opened = 0, False, False, False
        for ch in text:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                depth -= 1
                if opened and depth == 0:
                    return True
        return False

    def __call__(self, input_ids: torch.LongTensor, scores, **kwargs) -> torch.BoolTensor:
        new = input_ids[:, self.prompt_len :]
        texts = self.tok.batch_decode(new, skip_special_tokens=True)
        return torch.tensor([self.closed(t) for t in texts], device=input_ids.device)


class Extractor:
    """Wraps a (possibly LoRA-merged) causal LM as a text -> structured-entities function."""

    def __init__(
        self,
        model_name: str,
        adapter: str | None = None,
        shots: list[dict] | None = None,
        device: str | None = None,
        dtype: str | None = None,
        max_new_tokens: int = 512,
        model=None,
        tokenizer=None,
    ):
        self.device = pick_device(device)
        self.tokenizer = tokenizer or load_tokenizer(model_name)
        self.tokenizer.padding_side = "left"  # decoder-only batching
        self.model = model or load_for_inference(
            model_name, adapter, self.device, pick_dtype(self.device, dtype)
        )
        self.model.to(self.device).eval()
        self.shots = shots or []
        self.max_new_tokens = max_new_tokens

    def prompt(self, text: str) -> str:
        return render_prompt(self.tokenizer, build_messages(text, self.shots))

    @torch.no_grad()
    def generate(self, texts: list[str]) -> tuple[list[str], list[int]]:
        """Raw completions and the number of generated tokens for each."""
        enc = self.tokenizer(
            [self.prompt(t) for t in texts],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(self.device)
        plen = enc["input_ids"].shape[1]
        out = self.model.generate(
            **enc,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            stopping_criteria=StoppingCriteriaList([JsonComplete(self.tokenizer, plen)]),
        )
        new = out[:, plen:]
        n_tok = [int((row != self.tokenizer.pad_token_id).sum()) for row in new]
        return self.tokenizer.batch_decode(new, skip_special_tokens=True), n_tok

    def extract(self, text: str) -> Parsed:
        raw, _ = self.generate([text])
        return parse_output(raw[0])

    def timed_batch(self, texts: list[str]) -> tuple[list[str], list[int], float]:
        t0 = time.perf_counter()
        raw, n = self.generate(texts)
        return raw, n, time.perf_counter() - t0
