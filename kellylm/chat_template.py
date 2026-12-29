"""Chat markup shared by SFT, the terminal chat and the web server.

Format (special tokens are single token ids):

    <|system|>You are KellyLM...<|endoftext|>
    <|user|>Hello!<|endoftext|>
    <|assistant|>Hi! How can I help?<|endoftext|>
    <|assistant|>            <- generation prompt
"""

from __future__ import annotations

from .tokenizer import BPETokenizer

DEFAULT_SYSTEM_PROMPT = (
    "You are KellyLM, a small, friendly AI assistant built from scratch. "
    "Answer briefly and helpfully."
)

ROLE_TOKENS = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}


def normalize_messages(messages: list[dict], default_system: str | None = None) -> list[dict]:
    msgs = [{"role": m["role"], "content": (m.get("content") or "").strip()} for m in messages]
    for m in msgs:
        if m["role"] not in ROLE_TOKENS:
            raise ValueError(f"Unknown role: {m['role']!r}")
    if default_system and not any(m["role"] == "system" for m in msgs):
        msgs = [{"role": "system", "content": default_system}] + msgs
    # Keep only the first system message.
    out, seen_system = [], False
    for m in msgs:
        if m["role"] == "system":
            if seen_system:
                continue
            seen_system = True
        out.append(m)
    return out


def render_chat(
    messages: list[dict],
    *,
    default_system: str | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render a conversation to the KellyLM chat markup string."""
    msgs = normalize_messages(messages, default_system)
    parts = []
    for m in msgs:
        parts.append(f"{ROLE_TOKENS[m['role']]}{m['content']}<|endoftext|>")
    if add_generation_prompt:
        parts.append("<|assistant|>")
    return "".join(parts)


def build_prompt_ids(
    messages: list[dict],
    tokenizer: BPETokenizer,
    *,
    default_system: str | None = None,
    max_tokens: int | None = None,
) -> list[int]:
    """Encode a conversation for generation, dropping oldest turns if too long."""
    msgs = normalize_messages(messages, default_system)
    ids = tokenizer.encode(render_chat(msgs, add_generation_prompt=True))
    while max_tokens is not None and len(ids) > max_tokens:
        # Drop the oldest non-system message.
        drop_idx = next((i for i, m in enumerate(msgs) if m["role"] != "system"), None)
        if drop_idx is None:
            break
        msgs.pop(drop_idx)
        ids = tokenizer.encode(render_chat(msgs, add_generation_prompt=True))
    if max_tokens is not None and len(ids) > max_tokens:
        ids = ids[-max_tokens:]
    return ids


def build_sft_example(
    messages: list[dict], tokenizer: BPETokenizer, max_len: int | None = None
) -> tuple[list[int], list[int]]:
    """Build (input_ids, labels) for supervised fine-tuning.

    Loss is computed only on assistant messages (and their trailing <|endoftext|>);
    everything else is masked with -100.
    """
    ids: list[int] = []
    labels: list[int] = []
    for m in normalize_messages(messages):
        role = m["role"]
        opener_id = tokenizer.token_to_id(ROLE_TOKENS[role])
        ids.append(opener_id)
        labels.append(-100)
        body = tokenizer.encode_ordinary(m["content"]) + [tokenizer.eot_id]
        ids.extend(body)
        labels.extend(body if role == "assistant" else [-100] * len(body))
    if max_len is not None and len(ids) > max_len:
        ids = ids[:max_len]
        labels = labels[:max_len]
    return ids, labels
