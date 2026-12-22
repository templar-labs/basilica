"""R3 routing from a rollout session (BX5 stage 1): ``generate(return_routing=...)``
and ``basilica.routing.RoutingAssembler``, which checks that each turn's rows line
up with the rollout's tokens. Pure stdlib except the tests that decode rows."""

import base64
import hashlib
import struct

import pytest

from basilica.routing import (
    RoutingAssembler,
    RoutingMisaligned,
    npy_shape,
    prefix_sha256,
)
from basilica.session import GenerateResult, RlSessionClient

LAYERS, K = 2, 3


def npy_b64(rows, fill=None):
    """A uint8 ``.npy`` of shape (rows, LAYERS, K), built without numpy. Row r
    holds ``fill(r)`` in every cell (default: r)."""
    fill = fill or (lambda r: r)
    header = f"{{'descr': '|u1', 'fortran_order': False, 'shape': ({rows}, {LAYERS}, {K}), }}"
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + " " * pad + "\n"
    body = bytes(fill(r) % 256 for r in range(rows) for _ in range(LAYERS * K))
    raw = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode() + body
    return base64.b64encode(raw).decode()


def answer(prompt, start, sampled, rows=None, fill=None, sha=None):
    """What generate() returns for one routing turn."""
    full = list(prompt) + list(sampled)
    rows = len(full) - 1 - start if rows is None else rows
    return GenerateResult(
        served_revision="r1",
        token_ids=[list(sampled)],
        routed_experts=[npy_b64(rows, fill)],
        routing_start=start,
        routing_prefix_sha256=prefix_sha256(prompt[:start]) if sha is None else sha,
    )


# ------------------------------------------------------------------ hashing and headers


def test_prefix_hash_is_sha256_of_little_endian_u32():
    ids = [151644, 8948, 198]
    want = hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in ids)).hexdigest()
    assert prefix_sha256(ids) == want
    assert prefix_sha256([]) == hashlib.sha256(b"").hexdigest()


def test_npy_shape_reads_the_header_without_numpy():
    assert npy_shape(npy_b64(5)) == (5, LAYERS, K)
    assert npy_shape(npy_b64(0)) == (0, LAYERS, K)
    with pytest.raises(RoutingMisaligned):
        npy_shape(base64.b64encode(b"not npy").decode())


# ------------------------------------------------------------------ generate()


class _Recorder(RlSessionClient):
    def __init__(self, out):
        super().__init__("http://session.invalid", "t", retry_budget_s=0)
        self.out, self.sent = out, []

    def _post_json(self, path, body):
        self.sent.append((path, body))
        return self.out


def test_generate_asks_for_routing_and_fills_the_fields():
    b64 = npy_b64(2)
    client = _Recorder(
        {
            "servedRevision": "r1",
            "routingStart": 3,
            "routingPrefixSha256": "ab",
            "choices": [{"token_ids": [7, 8, 9], "routed_experts": b64}],
        }
    )
    out = client.generate(token_ids=[1, 2, 3], return_routing=True, routing_start=3)
    body = client.sent[0][1]
    assert body["return_routing"] is True and body["routing_start"] == 3
    assert out.routed_experts == [b64]
    assert (out.routing_start, out.routing_prefix_sha256) == (3, "ab")


def test_generate_without_routing_sends_nothing_new():
    client = _Recorder({"choices": [{"token_ids": [7]}]})
    out = client.generate(token_ids=[1, 2, 3])
    body = client.sent[0][1]
    assert "return_routing" not in body and "routing_start" not in body
    assert out.routed_experts == [] and out.routing_start is None
    with pytest.raises(ValueError, match="return_routing"):
        client.generate(token_ids=[1], routing_start=0)


# ------------------------------------------------------------------ the assembler


def test_first_turn_starts_at_the_first_sampled_token():
    asm = RoutingAssembler()
    prompt = [10, 11, 12, 13, 14]
    assert asm.next_start(prompt) == 5
    asm.add(prompt, answer(prompt, 5, [20, 21, 22]))
    # Rows for positions 5 and 6 (20, 21); 22 was never forwarded.
    assert (asm.rows_from, asm.end) == (5, 7)
    assert asm.token_ids == [10, 11, 12, 13, 14, 20, 21]
    assert RoutingAssembler(from_prompt_start=True).next_start(prompt) == 0


def test_later_turns_ask_from_where_the_rows_end():
    asm = RoutingAssembler()
    p1 = [10, 11, 12, 13, 14]
    asm.add(p1, answer(p1, 5, [20, 21, 22]))
    p2 = p1 + [20, 21, 22, 30, 31]  # the sampled tokens plus a tool's output
    assert asm.next_start(p2) == 7
    asm.add(p2, answer(p2, 7, [40, 41]))
    # Positions 7..10: 22, 30, 31, 40.
    assert (asm.rows_from, asm.end) == (5, 11)
    assert asm.token_ids == p2 + [40]


@pytest.mark.parametrize(
    "bad",
    [
        {"start": 6},  # the session started elsewhere
        {"sha": "00" * 32},  # it saw a different prefix
        {"rows": 3},  # the wrong number of rows
    ],
)
def test_a_turn_that_does_not_line_up_is_refused_and_changes_nothing(bad):
    asm = RoutingAssembler()
    p1 = [10, 11, 12, 13, 14]
    asm.add(p1, answer(p1, 5, [20, 21, 22]))
    before = (list(asm.token_ids), asm.rows_from, asm.end)
    p2 = p1 + [20, 21, 22, 30, 31]
    start = bad.get("start", 7)
    with pytest.raises(RoutingMisaligned):
        asm.add(p2, answer(p2, start, [40, 41], rows=bad.get("rows"), sha=bad.get("sha")))
    assert (asm.token_ids, asm.rows_from, asm.end) == before


def test_a_choice_without_rows_is_refused():
    asm = RoutingAssembler()
    out = answer([1, 2], 2, [3])
    out.routed_experts = []
    with pytest.raises(RoutingMisaligned, match="no routed_experts"):
        asm.add([1, 2], out)


def test_a_rerender_inside_the_rows_asks_again_from_the_change():
    asm = RoutingAssembler()
    p1 = [10, 11, 12, 13, 14]
    asm.add(p1, answer(p1, 5, [20, 21, 22]))
    # The client re-rendered the sampled turn: position 6 is now 99.
    p2 = p1 + [20, 99, 22, 30]
    assert asm.next_start(p2) == 6
    asm.add(p2, answer(p2, 6, [40]))
    assert (asm.rows_from, asm.end) == (5, 9)
    assert asm.token_ids == p2


def test_a_rerender_before_the_rows_restarts_them():
    asm = RoutingAssembler()
    p1 = [10, 11, 12, 13, 14]
    asm.add(p1, answer(p1, 5, [20, 21, 22]))
    p2 = [10, 11, 77, 13, 14, 20, 21, 22, 30]  # a system-prompt token changed
    assert asm.next_start(p2) == 2
    asm.add(p2, answer(p2, 2, [40]))
    assert (asm.rows_from, asm.end) == (2, 9)


def test_experts_concatenate_and_trim_to_the_tokens():
    np = pytest.importorskip("numpy")
    asm = RoutingAssembler()
    p1 = [10, 11, 12, 13, 14]
    asm.add(p1, answer(p1, 5, [20, 21, 22], fill=lambda r: 5 + r))
    p2 = p1 + [20, 99, 22, 30]  # re-render at 6: the turn-1 row for 6 is dropped
    asm.add(p2, answer(p2, 6, [40], fill=lambda r: 106 + r))
    e = asm.experts()
    assert e.shape == (asm.end - asm.rows_from, LAYERS, K)
    # One value per position: turn 1's row for 5, then turn 2's rows from 6.
    assert [int(e[i, 0, 0]) for i in range(e.shape[0])] == [5, 106, 107, 108]
    assert e.dtype == np.uint8
