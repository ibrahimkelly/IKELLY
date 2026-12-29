"""Local web UI + HTTP API for IKELLY (Python standard library only).

Endpoints:
    GET  /            -> single-page chat UI
    GET  /api/info    -> model metadata as JSON
    POST /api/chat    -> {"messages": [...], "temperature": ..., "stream": true|false}
                         stream=true  -> Server-Sent Events: data: {"delta": "..."} ... data: [DONE]
                         stream=false -> {"reply": "..."}
"""

from __future__ import annotations

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .chat import chat_stop_ids, generate_reply
from .chat_template import DEFAULT_SYSTEM_PROMPT
from .checkpoint import load_checkpoint, model_device

WEB_DIR = Path(__file__).parent / "web"
MAX_BODY_BYTES = 256 * 1024
_SENTINEL = object()


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


class ChatEngine:
    """Holds the model and serializes generation across HTTP request threads."""

    def __init__(self, checkpoint: str, device: str = "auto") -> None:
        self.checkpoint = str(checkpoint)
        self.model, self.tokenizer, self.meta = load_checkpoint(checkpoint, device=device)
        self.lock = threading.Lock()
        self.stop_ids = chat_stop_ids(self.tokenizer)

    def info(self) -> dict:
        cfg = self.model.config
        extra = self.meta.get("extra") or {}
        return {
            "name": "IKELLY",
            "checkpoint": self.checkpoint,
            "parameters": self.model.num_parameters(),
            "n_layers": cfg.n_layers,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "context_length": cfg.max_seq_len,
            "vocab_size": cfg.vocab_size,
            "step": self.meta.get("step"),
            "val_loss": self.meta.get("val_loss"),
            "kind": extra.get("kind"),
            "device": str(model_device(self.model)).split(":")[0],
            "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
        }

    def _generate(
        self, messages, *, temperature, top_p, max_new_tokens, repetition_penalty,
        on_token=None, stop_event=None,
    ) -> str:
        return generate_reply(
            self.model, self.tokenizer, messages,
            temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty, default_system=DEFAULT_SYSTEM_PROMPT,
            on_token=on_token, stop_event=stop_event,
        )

    def reply(self, messages, **kwargs) -> str:
        with self.lock:
            return self._generate(messages, **kwargs)

    def stream_reply(self, messages, **kwargs):
        """Yield text deltas as they are generated. Cancels generation if consumer closes."""
        tokens: queue.Queue = queue.Queue()
        errors: list[str] = []
        cancel = threading.Event()

        def worker() -> None:
            try:
                with self.lock:
                    if not cancel.is_set():
                        self._generate(
                            messages,
                            on_token=lambda tok: tokens.put(tok),
                            stop_event=cancel,
                            **kwargs,
                        )
            except Exception as exc:  # surface errors to the HTTP handler
                errors.append(str(exc))
            finally:
                tokens.put(_SENTINEL)

        threading.Thread(target=worker, daemon=True).start()

        collected: list[int] = []
        sent = ""
        try:
            while True:
                tok = tokens.get()
                if tok is _SENTINEL:
                    break
                if tok in self.stop_ids:
                    continue
                collected.append(tok)
                text = self.tokenizer.decode(collected)
                # Incomplete multi-byte UTF-8 sequences decode to U+FFFD; wait for the rest.
                if text.endswith("\ufffd"):
                    continue
                if len(text) > len(sent):
                    delta = text[len(sent) :]
                    sent = text
                    yield delta
            if errors:
                raise RuntimeError(errors[0])
            # Flush anything held back (if the reply ended on an incomplete character).
            if len(sent) < len(self.tokenizer.decode(collected)):
                yield self.tokenizer.decode(collected)[len(sent) :]
        finally:
            cancel.set()


def _sanitize_messages(raw) -> list[dict] | None:
    if not isinstance(raw, list) or not raw:
        return None
    out: list[dict] = []
    seen_system = False
    for m in raw[-21:]:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            continue
        content = content.strip()
        if not content:
            continue
        if role == "system":
            if seen_system:
                continue
            seen_system = True
            out.insert(0, {"role": "system", "content": content[:2000]})
        else:
            out.append({"role": role, "content": content[:6000]})
    if not out or out[-1]["role"] != "user":
        return None
    return out


def make_handler(engine: ChatEngine):
    class Handler(BaseHTTPRequestHandler):
        server_version = "IKELLY/0.1"

        def log_message(self, fmt, *args):  # quieter, single-line request log
            print(f"[ikelly] {self.address_string()} {fmt % args}", flush=True)

        def _send_json(self, obj: dict, status: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                try:
                    body = (WEB_DIR / "index.html").read_bytes()
                except OSError:
                    self._send_json({"error": "web UI file missing"}, 500)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/info":
                self._send_json(engine.info())
            elif path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/api/chat":
                self._send_json({"error": "not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json({"error": "invalid or too large request body"}, 400)
                return
            try:
                data = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._send_json({"error": "invalid JSON"}, 400)
                return
            if not isinstance(data, dict):
                self._send_json({"error": "invalid JSON body"}, 400)
                return
            messages = _sanitize_messages(data.get("messages"))
            if messages is None:
                self._send_json({"error": "messages must be a non-empty list ending with a user message"}, 400)
                return

            try:
                temperature = _clamp(float(data.get("temperature", 0.7)), 0.0, 2.0)
                top_p = _clamp(float(data.get("top_p", 0.95)), 0.01, 1.0)
                max_new_tokens = int(_clamp(int(data.get("max_new_tokens", 220)), 1, 512))
                repetition_penalty = _clamp(float(data.get("repetition_penalty", 1.15)), 1.0, 2.0)
            except (TypeError, ValueError):
                self._send_json({"error": "invalid sampling parameters"}, 400)
                return
            stream = bool(data.get("stream", False))
            gen_kwargs = dict(
                temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
            )

            if not stream:
                try:
                    reply = engine.reply(messages, **gen_kwargs)
                except Exception as exc:
                    self._send_json({"error": f"generation failed: {exc}"}, 500)
                    return
                self._send_json({"reply": reply})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                for delta in engine.stream_reply(messages, **gen_kwargs):
                    payload = json.dumps({"delta": delta})
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return  # client went away
            except Exception as exc:
                try:
                    err = json.dumps({"error": f"generation failed: {exc}"})
                    self.wfile.write(f"data: {err}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except OSError:
                    pass

    return Handler


def create_server(engine: ChatEngine, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    server.daemon_threads = True
    return server


def run_server(checkpoint: str, host: str = "127.0.0.1", port: int = 8000, device: str = "auto") -> None:
    engine = ChatEngine(checkpoint, device=device)
    server = create_server(engine, host, port)
    info = engine.info()
    print(
        f"IKELLY web UI ready: http://{host}:{port}\n"
        f"  model: {info['checkpoint']} ({info['parameters']:,} params, {info['n_layers']} layers, "
        f"context {info['context_length']}, device {info['device']})\n"
        f"  Press Ctrl+C to stop.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.shutdown()
        server.server_close()
