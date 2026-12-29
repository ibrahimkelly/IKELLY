"""Byte-level BPE tokenizer, implemented from scratch (no external dependencies).

Design:
  * ids 0..255       -> raw bytes (so any UTF-8 text can be encoded)
  * ids 256..        -> learned BPE merges, in merge order
  * last ids         -> special tokens (e.g. <|endoftext|>, <|user|>, ...)

Training uses the classic BPE loop on whitespace/punctuation pre-tokenized words,
accelerated with an inverted pair->words index and a lazy max-heap.
"""

from __future__ import annotations

import heapq
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_SPECIAL_TOKENS = ["<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>"]

# Unicode-aware pre-tokenization: case-insensitive contractions, full Unicode
# letter runs, single-digit splitting (for consistent arithmetic tokens),
# punctuation/symbol runs (including '_'), and whitespace.
PRETOKENIZE_PATTERN = (
    r"""'(?:[sdmtSDMT]|[lL]{2}|[vV][eE]|[rR][eE])| ?[^\W\d_]+| ?\d| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)


def _merge_pair(ids: tuple[int, ...] | list[int], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`."""
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(
        self,
        merges: list[tuple[int, int]] | None = None,
        special_tokens: list[str] | None = None,
        pattern: str = PRETOKENIZE_PATTERN,
    ) -> None:
        self.merges: list[tuple[int, int]] = [tuple(m) for m in (merges or [])]  # type: ignore[misc]
        self.special_tokens: list[str] = list(
            DEFAULT_SPECIAL_TOKENS if special_tokens is None else special_tokens
        )
        self.pattern = pattern
        self._refresh()

    # ------------------------------------------------------------------ setup
    def _refresh(self) -> None:
        self._pat = re.compile(self.pattern)
        base = 256 + len(self.merges)
        self._special_to_id = {tok: base + i for i, tok in enumerate(self.special_tokens)}
        self._id_to_special = {i: tok for tok, i in self._special_to_id.items()}
        if self.special_tokens:
            alt = "|".join(re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True))
            self._special_re: re.Pattern[str] | None = re.compile(alt)
        else:
            self._special_re = None
        self._rank = {pair: i for i, pair in enumerate(self.merges)}

        # Fast id -> bytes table for decoding (merges are just concatenations).
        vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for i, (a, b) in enumerate(self.merges):
            vocab.append(vocab[a] + vocab[b])
        self._id_to_bytes = vocab
        self._encode_cache: dict[str, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def eot_id(self) -> int:
        return self._special_to_id["<|endoftext|>"]

    @property
    def system_id(self) -> int:
        return self._special_to_id["<|system|>"]

    @property
    def user_id(self) -> int:
        return self._special_to_id["<|user|>"]

    @property
    def assistant_id(self) -> int:
        return self._special_to_id["<|assistant|>"]

    def token_to_id(self, token: str) -> int:
        return self._special_to_id[token]

    # ----------------------------------------------------------------- training
    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 4096,
        special_tokens: list[str] | None = None,
        verbose: bool = True,
        pattern: str = PRETOKENIZE_PATTERN,
    ) -> "BPETokenizer":
        """Learn `vocab_size - 256 - len(special_tokens)` merges from `text`."""
        tok = cls(special_tokens=special_tokens, pattern=pattern)
        n_merges = vocab_size - 256 - len(tok.special_tokens)
        if n_merges < 0:
            raise ValueError(f"vocab_size must be >= {256 + len(tok.special_tokens)}")
        if not text:
            raise ValueError("cannot train a tokenizer on empty text")

        if tok._special_re is not None:
            text = tok._special_re.sub(" ", text)

        # Count pre-tokenized words and represent each as a tuple of byte ids.
        word_freq = Counter(tok._pat.findall(text))
        words: dict[tuple[int, ...], int] = {}
        for word, freq in word_freq.items():
            key = tuple(word.encode("utf-8"))
            if key:
                words[key] = words.get(key, 0) + freq

        pair_counts: dict[tuple[int, int], int] = {}
        pair_words: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)
        for w, f in words.items():
            for p in set(zip(w, w[1:])):
                pair_counts[p] = pair_counts.get(p, 0) + f
                pair_words[p].add(w)

        heap: list[tuple[int, int, int]] = [(-c, a, b) for (a, b), c in pair_counts.items()]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        t0 = time.time()
        for step in range(n_merges):
            pair = None
            top_count = 0
            while heap:
                neg, a, b = heapq.heappop(heap)
                cur = pair_counts.get((a, b), 0)
                if cur == -neg and cur > 0:
                    pair = (a, b)
                    top_count = cur
                    break
            if pair is None:
                break  # corpus exhausted

            new_id = 256 + len(merges)
            merges.append(pair)
            affected = list(pair_words.pop(pair, ()))
            pair_counts.pop(pair, None)

            for w in affected:
                f = words.pop(w, None)
                if f is None:
                    continue
                # Remove old word statistics.
                for p in set(zip(w, w[1:])):
                    if p == pair:
                        continue
                    c = pair_counts.get(p, 0) - f
                    if c <= 0:
                        pair_counts.pop(p, None)
                    else:
                        pair_counts[p] = c
                        heapq.heappush(heap, (-c, p[0], p[1]))
                    s = pair_words.get(p)
                    if s is not None:
                        s.discard(w)
                        if not s:
                            del pair_words[p]
                # Insert the merged word.
                new_w = _merge_pair(w, pair, new_id)
                words[new_w] = words.get(new_w, 0) + f
                for p in set(zip(new_w, new_w[1:])):
                    c = pair_counts.get(p, 0) + f
                    pair_counts[p] = c
                    pair_words[p].add(new_w)
                    heapq.heappush(heap, (-c, p[0], p[1]))

            if verbose and ((step + 1) % 500 == 0 or step == n_merges - 1):
                print(
                    f"  merge {step + 1:4d}/{n_merges}: {pair} -> {new_id} "
                    f"(freq {top_count})  [{time.time() - t0:.1f}s]",
                    flush=True,
                )

        tok.merges = merges
        tok._refresh()
        return tok

    # ----------------------------------------------------------------- encoding
    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        ids = list(piece.encode("utf-8"))
        rank = self._rank
        while len(ids) >= 2:
            best_pair = None
            best_rank = None
            prev = ids[0]
            for cur in ids[1:]:
                r = rank.get((prev, cur))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = (prev, cur)
                prev = cur
            if best_pair is None:
                break
            ids = list(_merge_pair(ids, best_pair, 256 + best_rank))  # type: ignore[arg-type]
        return tuple(ids)

    def _encode_ordinary(self, text: str) -> list[int]:
        out: list[int] = []
        cache = self._encode_cache
        for piece in self._pat.findall(text):
            cached = cache.get(piece)
            if cached is None:
                cached = self._encode_piece(piece)
                if len(cache) < 250_000:
                    cache[piece] = cached
            out.extend(cached)
        return out

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Encode text to token ids. Special tokens in the text become their ids."""
        if not text:
            return []
        ids: list[int] = []
        if allow_special and self._special_re is not None:
            pos = 0
            for m in self._special_re.finditer(text):
                if m.start() > pos:
                    ids.extend(self._encode_ordinary(text[pos : m.start()]))
                ids.append(self._special_to_id[m.group(0)])
                pos = m.end()
            if pos < len(text):
                ids.extend(self._encode_ordinary(text[pos:]))
        else:
            ids.extend(self._encode_ordinary(text))
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating special-token strings as ordinary text."""
        return self.encode(text, allow_special=False)

    def decode(self, ids, skip_special: bool = True) -> str:
        """Decode token ids back to text."""
        pieces: list[bytes] = []
        vocab_len = len(self._id_to_bytes)
        id_to_special = self._id_to_special
        for i in ids:
            i = int(i)
            tok = id_to_special.get(i)
            if tok is not None:
                if not skip_special:
                    pieces.append(tok.encode("utf-8"))
            elif 0 <= i < vocab_len:
                pieces.append(self._id_to_bytes[i])
            else:
                raise ValueError(f"token id {i} is out of range for vocab size {self.vocab_size}")
        return b"".join(pieces).decode("utf-8", errors="replace")

    # ----------------------------------------------------------------- saving
    def to_dict(self) -> dict:
        return {
            "version": 1,
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,
            "merges": [[a, b] for a, b in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        return cls(
            merges=[(a, b) for a, b in data["merges"]],
            special_tokens=data.get("special_tokens", DEFAULT_SPECIAL_TOKENS),
            pattern=data.get("pattern", PRETOKENIZE_PATTERN),
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def __repr__(self) -> str:
        return f"BPETokenizer(vocab_size={self.vocab_size}, merges={len(self.merges)})"
