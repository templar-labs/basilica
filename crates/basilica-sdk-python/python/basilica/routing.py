"""Routed-expert rows (R3, router replay) from a rollout session, turn by turn.

A session created with ``serving.routing: true`` returns, for a training-dialect
request with ``return_routing=True``, the experts every position was routed to:
per choice ``routed_experts`` (base64 ``.npy``, shape ``(rows, layers, experts)``),
one row per position from ``routing_start`` up to the last sampled token, which
has no row (the engine never forwarded it). The answer also names
``routing_start`` and ``routing_prefix_sha256``: the sha256 of the prompt's token
ids before ``routing_start``, as little-endian u32.

A multi-turn rollout asks each turn only for the rows it does not hold yet. That
is the cheap way (measured: about free; the whole history every turn costs about
20 % more wall time and 6x the bytes). :class:`RoutingAssembler` keeps one
rollout's rows and checks that they line up with the rollout's tokens:

    asm = RoutingAssembler()
    for turn in turns:
        prompt = ...  # the rollout's token ids so far, plus the new input
        start = asm.next_start(prompt)
        out = session.generate(token_ids=prompt, return_routing=True,
                               routing_start=start, ...)
        asm.add(prompt, out)            # raises RoutingMisaligned on a mismatch
    experts = asm.experts()             # numpy (rows, layers, k) from asm.rows_from

If the client changed its history between turns (a chat template that drops
earlier reasoning, a re-tokenization), the prompt no longer extends the tokens
the rows were computed on. ``next_start`` then asks again from the first
position that differs, and ``add`` drops the rows past it.

Pure stdlib except :meth:`RoutingAssembler.experts` and
:func:`decode_routed_experts`, which need numpy.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import struct
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from basilica.exceptions import BasilicaError

_NPY_MAGIC = b"\x93NUMPY"


class RoutingMisaligned(BasilicaError):
    """A turn's routing does not line up with the rollout's tokens: the
    wrong start, a different prefix, or the wrong number of rows."""


def prefix_sha256(token_ids: Sequence[int]) -> str:
    """sha256 (hex) of token ids as little-endian u32, as the session hashes
    the prompt before ``routing_start``."""
    ids = list(token_ids)
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def npy_shape(routed_experts_b64: str) -> tuple:
    """The shape in a base64 ``.npy`` header, without numpy."""
    raw = base64.b64decode(routed_experts_b64)
    if raw[:6] != _NPY_MAGIC:
        raise RoutingMisaligned("routed_experts is not a .npy payload")
    major = raw[6]
    if major == 1:
        (hlen,) = struct.unpack("<H", raw[8:10])
        header = raw[10 : 10 + hlen]
    else:
        (hlen,) = struct.unpack("<I", raw[8:12])
        header = raw[12 : 12 + hlen]
    meta = ast.literal_eval(header.decode("latin1"))
    return tuple(meta["shape"])


def decode_routed_experts(routed_experts_b64: str):
    """The rows as a numpy array ``(rows, layers, experts)`` (needs numpy)."""
    import io

    import numpy as np

    return np.load(io.BytesIO(base64.b64decode(routed_experts_b64)), allow_pickle=False)


@dataclass
class _Part:
    start: int  # position of the part's first row
    rows: int  # rows kept (a later re-render may trim them)
    b64: str


class RoutingAssembler:
    """One rollout's routed-expert rows, assembled turn by turn.

    ``from_prompt_start=False`` (the default) starts the rows at the first
    sampled token of the first turn: the first prompt's own rows are not asked
    for. ``True`` asks for every position from 0.
    """

    def __init__(self, *, from_prompt_start: bool = False):
        self._from_prompt_start = from_prompt_start
        self.token_ids: List[int] = []  # positions [0, end): what the rows were computed on
        self.rows_from: Optional[int] = None  # position of the first row held
        self._parts: List[_Part] = []

    @property
    def end(self) -> int:
        """Positions covered: the next turn's rows start here."""
        return len(self.token_ids)

    def next_start(self, prompt_ids: Sequence[int]) -> int:
        """Where the next request should ask its rows from (``routing_start``)."""
        prompt = list(prompt_ids)
        if self.rows_from is None:
            return 0 if self._from_prompt_start else len(prompt)
        same = 0
        for held, new in zip(self.token_ids, prompt):
            if held != new:
                break
            same += 1
        return min(same, self.end)

    def add(self, prompt_ids: Sequence[int], result: Any, choice: int = 0) -> None:
        """Take one turn's rows (``result`` from ``generate(...,
        return_routing=True, routing_start=self.next_start(prompt_ids))``).

        Raises :class:`RoutingMisaligned`, leaving the assembler unchanged,
        when the answer started elsewhere, hashed a different prefix, or holds
        the wrong number of rows."""
        prompt = list(prompt_ids)
        start = self.next_start(prompt)
        if result.routing_start != start:
            raise RoutingMisaligned(
                f"rows start at {result.routing_start}, this rollout needs them from {start}"
            )
        if result.routing_prefix_sha256 != prefix_sha256(prompt[:start]):
            raise RoutingMisaligned(
                "the session's prompt before routing_start differs from this rollout's tokens"
            )
        if choice >= len(result.routed_experts) or not result.routed_experts[choice]:
            raise RoutingMisaligned(f"choice {choice} carries no routed_experts")
        b64 = result.routed_experts[choice]
        sampled = list(result.token_ids[choice] or [])
        full = prompt + sampled
        want = max(len(full) - 1 - start, 0)
        rows = npy_shape(b64)[0] if want or b64 else 0
        if rows != want:
            raise RoutingMisaligned(
                f"{rows} rows from position {start}; {len(prompt)} prompt and {len(sampled)} "
                f"sampled tokens need {want}"
            )
        # Drop what a re-render made stale, then append.
        kept: List[_Part] = []
        for part in self._parts:
            if part.start >= start:
                continue
            kept.append(_Part(part.start, min(part.rows, start - part.start), part.b64))
        if self.rows_from is None or start < self.rows_from:
            self.rows_from = start
            kept = [p for p in kept if p.start >= start]
        kept.append(_Part(start, rows, b64))
        self._parts = kept
        self.token_ids = full[: start + rows]

    def experts(self):
        """All rows held, positions ``[rows_from, end)``, as one numpy array."""
        import numpy as np

        if not self._parts:
            return np.zeros((0, 0, 0), dtype=np.uint8)
        arrays = [decode_routed_experts(p.b64)[: p.rows] for p in self._parts]
        return np.concatenate(arrays, axis=0)
