"""Chat generation and an interactive terminal REPL for a chat-tuned IKELLY."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
import threading

import torch

from .chat_template import DEFAULT_SYSTEM_PROMPT, build_prompt_ids, render_chat
from .checkpoint import load_checkpoint, model_device
from .generate import generate
from .model import IKELLY
from .tokenizer import BPETokenizer


def chat_stop_ids(tokenizer: BPETokenizer, extra: Iterable[int] = ()) -> set[int]:
    """Tokens that end an assistant turn."""
    stops = {tokenizer.eot_id, tokenizer.user_id, tokenizer.system_id}
    stops.update(int(t) for t in extra)
    return stops


@torch.no_grad()
def generate_reply(
    model: IKELLY,
    tokenizer: BPETokenizer,
    messages: list[dict],
    *,
    temperature: float = 0.7,
    top_k: int | None = None,
    top_p: float = 0.95,
    max_new_tokens: int = 200,
    repetition_penalty: float = 1.15,
    default_system: str | None = DEFAULT_SYSTEM_PROMPT,
    seed: int | None = None,
    on_token: Callable[[int], None] | None = None,
    stop_event: threading.Event | None = None,
) -> str:
    """Generate the next assistant reply for a conversation (list of role/content dicts)."""
    stops = chat_stop_ids(tokenizer)
    max_prompt = max(16, model.config.max_seq_len - min(max_new_tokens, model.config.max_seq_len - 16))
    prompt_ids = build_prompt_ids(messages, tokenizer, default_system=default_system, max_tokens=max_prompt)

    device = model_device(model)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    def _cb(tok: int, _row: int) -> None:
        if on_token is not None:
            on_token(tok)

    out = generate(
        model, idx, max_new_tokens,
        temperature=temperature, top_k=top_k, top_p=top_p,
        repetition_penalty=repetition_penalty, stop_ids=stops, seed=seed,
        callback=_cb, stop_event=stop_event,
    )[0].tolist()
    gen = out[len(prompt_ids):]
    kept: list[int] = []
    for tok in gen:
        if tok in stops:
            break
        kept.append(tok)
    return tokenizer.decode(kept).strip()


class ChatSession:
    """Stateful conversation wrapper (keeps history, system prompt and sampling settings)."""

    def __init__(
        self,
        model: IKELLY,
        tokenizer: BPETokenizer,
        *,
        system: str | None = DEFAULT_SYSTEM_PROMPT,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_new_tokens: int = 200,
        repetition_penalty: float = 1.15,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.system = system
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.history: list[dict] = []

    def reset(self) -> None:
        self.history = []

    def _messages(self, user_text: str | None = None) -> list[dict]:
        msgs: list[dict] = []
        if self.system:
            msgs.append({"role": "system", "content": self.system})
        msgs.extend(self.history)
        if user_text is not None:
            msgs.append({"role": "user", "content": user_text})
        return msgs

    def reply(self, user_text: str, on_token: Callable[[int], None] | None = None, seed: int | None = None) -> str:
        text = generate_reply(
            self.model, self.tokenizer, self._messages(user_text),
            temperature=self.temperature, top_p=self.top_p, max_new_tokens=self.max_new_tokens,
            repetition_penalty=self.repetition_penalty, default_system=None, seed=seed, on_token=on_token,
        )
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": text})
        return text


def _stream_to_stdout(tokenizer: BPETokenizer, text_collector: list[int]) -> Callable[[int], None]:
    """Print tokens as they arrive, re-decoding to handle split UTF-8 characters."""
    import sys

    printed = 0

    def _on_token(tok: int) -> None:
        nonlocal printed
        if tok in (tokenizer.eot_id, tokenizer.user_id, tokenizer.system_id):
            return
        text_collector.append(tok)
        full = tokenizer.decode(text_collector)
        if len(full) > printed:
            sys.stdout.write(full[printed:])
            sys.stdout.flush()
            printed = len(full)

    return _on_token


def run_chat_repl(
    checkpoint: str,
    *,
    system: str | None = DEFAULT_SYSTEM_PROMPT,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_new_tokens: int = 200,
    device: str = "auto",
) -> None:
    """Interactive chat in the terminal. Type /help for commands."""
    try:
        import readline  # noqa: F401  (enables arrow-key history on macOS/Linux)
    except ImportError:
        pass

    model, tokenizer, meta = load_checkpoint(checkpoint, device=device)
    session = ChatSession(
        model, tokenizer, system=system, temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens
    )
    interactive = __import__("sys").stdin.isatty()

    print(f"IKELLY chat  ({Path(checkpoint).name}, {model.num_parameters():,} params, device={model_device(model)})")
    print("Type /help for commands, /quit to exit.\n")

    while True:
        try:
            user = input("You > " if interactive else "")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        user = user.strip()
        if not user:
            continue
        if user in ("/quit", "/exit", "/q"):
            break
        if user == "/help":
            print("Commands: /reset (clear conversation), /system <text> (set system prompt),")
            print("          /temp <n> (sampling temperature), /maxtokens <n>, /history, /quit")
            continue
        if user == "/reset":
            session.reset()
            print("(conversation cleared)")
            continue
        if user.startswith("/system"):
            new_system = user[len("/system"):].strip()
            session.system = new_system or None
            session.reset()
            print(f"(system prompt set to: {session.system!r}; conversation cleared)")
            continue
        if user.startswith("/temp"):
            try:
                session.temperature = float(user.split(maxsplit=1)[1])
                print(f"(temperature = {session.temperature})")
            except (IndexError, ValueError):
                print("(usage: /temp 0.7)")
            continue
        if user.startswith("/maxtokens"):
            try:
                session.max_new_tokens = int(user.split(maxsplit=1)[1])
                print(f"(max_new_tokens = {session.max_new_tokens})")
            except (IndexError, ValueError):
                print("(usage: /maxtokens 200)")
            continue
        if user == "/history":
            for m in session.history:
                print(f"  {m['role']:>9}: {m['content']}")
            continue

        print("IKELLY > ", end="", flush=True)
        collected: list[int] = []
        text = session.reply(user, on_token=_stream_to_stdout(tokenizer, collected))
        print("\n")
