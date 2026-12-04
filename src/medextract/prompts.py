"""Prompt construction. Training, zero-shot and few-shot inference share one template, so
the only difference between the systems being compared is the weights (or the examples)."""

from __future__ import annotations

import json

SYSTEM = (
    "You extract structured information from biomedical abstracts. "
    "Return only a JSON object with exactly these keys:\n"
    '  "chemicals": every chemical or drug named in the text\n'
    '  "diseases": every disease, disorder, symptom or adverse effect named in the text\n'
    '  "relations": [chemical, disease] pairs where the text states or implies that the '
    "chemical induces or causes the disease\n"
    "Copy each name exactly as it appears in the text and list each distinct name once. "
    "Relations must use names from the two lists. Use empty lists when nothing applies."
)


def user_message(text: str) -> str:
    return f"Abstract:\n{text}"


def format_target(target: dict) -> str:
    """Canonical serialisation of a target: compact JSON, fixed key order."""
    obj = {k: target.get(k, []) for k in ("chemicals", "diseases", "relations")}
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def build_messages(text: str, shots: list[dict] | None = None) -> list[dict]:
    """Chat messages for one document; `shots` are records used as in-context examples."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for s in shots or []:
        msgs.append({"role": "user", "content": user_message(s["text"])})
        msgs.append({"role": "assistant", "content": format_target(s["target"])})
    msgs.append({"role": "user", "content": user_message(text)})
    return msgs


def render_prompt(tokenizer, messages: list[dict]) -> str:
    """Prompt text up to where the assistant's answer begins.

    Uses the model's chat template when it has one; otherwise a plain fallback, so tiny
    test models and base (non-instruct) checkpoints work too.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    parts = []
    for m in messages:
        parts.append(f"### {m['role'].capitalize()}:\n{m['content']}\n")
    parts.append("### Assistant:\n")
    return "\n".join(parts)


def completion_suffix(tokenizer) -> str:
    """Text appended after the target during training so the model learns to stop."""
    return tokenizer.eos_token or ""
