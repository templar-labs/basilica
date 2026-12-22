"""The 125B publish path (2026-11-24: a Qwen3.8-Flash-Next patch took 43 min,
CPU-bound on one thread): the NaN/Inf check is a bit test on the encode
workers, the snapshot caches its tensor digests, and errors keep the serial
order. Every case here pins behaviour, not speed."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("xxhash")
pytest.importorskip("zstandard")

from basilica import publisher as P  # noqa: E402
from basilica._pulse import codec as C  # noqa: E402
from basilica._pulse.digest import format_digest, state_digest, tensor_digest  # noqa: E402

META = C.ModelMeta(id="m@c", digest="xxh3_128:" + "0" * 32, param_count=0)


def _reference(t):
    return int((~torch.isfinite(t)).sum()), t.numel()


@pytest.mark.parametrize("dtype,bits", [(torch.bfloat16, torch.int16), (torch.float16, torch.int16)])
def test_bit_test_matches_isfinite_on_every_16_bit_pattern(dtype, bits):
    cells = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(bits)
    t = cells.view(dtype)
    assert P._count_non_finite(t) == _reference(t)
    assert P._count_non_finite(t)[0] == (2048 if dtype is torch.float16 else 256)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bit_test_matches_isfinite_on_wide_floats(dtype):
    g = torch.Generator().manual_seed(7)
    t = torch.randn(10_000, generator=g, dtype=dtype)
    specials = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 0.0,
                             torch.finfo(dtype).max, torch.finfo(dtype).tiny], dtype=dtype)
    t[: specials.numel()] = specials
    assert P._count_non_finite(t) == _reference(t) == (3, 10_000)
    assert P._count_non_finite(t.numpy()) == (3, 10_000)


def test_bit_test_counts_across_slices_and_strides(monkeypatch):
    monkeypatch.setattr(P, "_NON_FINITE_SLICE", 7)
    t = torch.zeros(10, 9, dtype=torch.bfloat16)
    t[0, 0], t[3, 8], t[9, 4] = float("nan"), float("inf"), -float("inf")
    assert P._count_non_finite(t) == (3, 90)
    assert P._count_non_finite(t.t()) == (3, 90)  # non-contiguous view
    assert P._count_non_finite(t[:, ::2]) == _reference(t[:, ::2])


def test_non_float_and_numpy_inputs_keep_their_answers():
    assert P._count_non_finite(torch.arange(5)) == (0, 5)
    assert P._count_non_finite(np.array([1.0, np.nan], dtype=np.float32)) == (1, 2)
    assert P._count_non_finite(np.array([1, 2], dtype=np.int64)) == (0, 2)


def _state(n=6, numel=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {f"t{i}": torch.randn(numel, generator=g).to(torch.bfloat16) for i in range(n)}


def _check(name, t):
    bad, total = P._count_non_finite(t)
    if bad:
        raise P._non_finite_error(name, bad, total, "r1")


@pytest.mark.parametrize("workers", [1, 4])
def test_earliest_error_wins_whatever_runs_where(monkeypatch, workers):
    # t1 is large (pooled), t3 small (inline), both bad: t1 is named, as a
    # serial check would. Then a format error after a bad pooled tensor.
    monkeypatch.setattr(C, "POOL_MIN_NUMEL", 16)
    base = _state()
    base["t1"] = torch.zeros(64, dtype=torch.bfloat16)
    snap = C.Snapshot(base)
    before = snap.digest()
    upd = {k: v.clone() for k, v in base.items()}
    upd["t1"][5] = float("nan")
    upd["t3"][0] = float("inf")
    with pytest.raises(P.NonFiniteWeights, match="'t1'"):
        snap.encode_step(upd.items(), step=1, base_step=0, model=META, workers=workers, check=_check)
    assert snap.digest() == before

    def bad_then_unknown():
        yield "t0", upd["t0"]
        yield "t1", upd["t1"]
        yield "nope", upd["t2"]

    with pytest.raises(P.NonFiniteWeights, match="'t1'"):
        snap.encode_step(bad_then_unknown(), step=1, base_step=0, model=META, workers=workers, check=_check)

    def raising_iterable():
        yield "t0", upd["t0"]
        raise RuntimeError("trainer generator failed")

    with pytest.raises(RuntimeError, match="trainer generator failed"):
        snap.encode_step(raising_iterable(), step=1, base_step=0, model=META, workers=workers, check=_check)
    assert snap.digest() == before


def test_non_bf16_non_finite_is_still_refused_as_non_finite():
    snap = C.Snapshot(_state())
    upd = dict(_state())
    upd["t2"] = torch.tensor([float("nan")] * 8, dtype=torch.float32)
    with pytest.raises(P.NonFiniteWeights, match="'t2'"):
        snap.encode_step(upd.items(), step=1, base_step=0, model=META, workers=4, check=_check)


@pytest.mark.parametrize("workers", [1, 4])
def test_patch_bytes_do_not_depend_on_the_check_or_workers(monkeypatch, workers):
    monkeypatch.setattr(C, "POOL_MIN_NUMEL", 4)
    base, new = _state(seed=1), _state(seed=2)
    a = C.Snapshot(base).encode_step(new.items(), step=1, base_step=0, model=META, format_version=3)
    b = C.Snapshot(base).encode_step(new.items(), step=1, base_step=0, model=META, format_version=3,
                                     workers=workers, check=_check)
    assert a == b


def _full_digest(snap):
    return format_digest(state_digest([tensor_digest(t) for _, t in snap.named_tensors()]))


def test_cached_digest_tracks_encode_commit_rollback_and_apply(monkeypatch):
    base, s1, s2 = _state(seed=1), _state(seed=2), _state(seed=3)
    prod, cons = C.Snapshot(base), C.Snapshot(base)
    d0 = prod.digest()
    assert d0 == _full_digest(prod)
    calls = []
    real = C.tensor_digest
    monkeypatch.setattr(C, "tensor_digest", lambda t: calls.append(1) or real(t))
    patch1, sd1 = prod.encode_step(s1.items(), step=1, base_step=0, model=META, base_state_digest=d0)
    n_encode = len(calls)
    assert prod.digest() == sd1 == _full_digest(prod)
    assert len(calls) == n_encode, "digest() after an encode reuses the entries' digests"
    prod.rollback_last_encode()
    assert prod.digest() == d0 == _full_digest(prod)
    patch1, sd1 = prod.encode_step(s1.items(), step=1, base_step=0, model=META, base_state_digest=d0)
    prod.commit_step()
    assert prod.digest() == sd1
    cons.digest()
    assert cons.apply_patch(C.parse_patch(patch1)) == sd1 == cons.digest() == _full_digest(cons)
    patch2, sd2 = prod.encode_step(s2.items(), step=2, base_step=1, model=META, base_state_digest=sd1)
    assert cons.apply_patch(C.parse_patch(patch2)) == sd2 == cons.digest()


def test_failed_apply_drops_the_cached_digest():
    base = _state(seed=1)
    prod, cons = C.Snapshot(base), C.Snapshot(base)
    new = {k: v.clone() for k, v in base.items()}
    new["t0"][0] = 3.0
    patch, _ = prod.encode_step(new.items(), step=1, base_step=0, model=META)
    cons.digest()
    cons.tensor("t3")[0] = 7.0  # cons is not at the patch's base: t3's digest check fails
    with pytest.raises(C.PatchApplyError):
        cons.apply_patch(C.parse_patch(patch))
    assert cons._digests is None
    assert cons.digest() == _full_digest(cons)


def test_default_workers_scale_with_the_host():
    assert 4 <= P.DEFAULT_ENCODE_WORKERS <= 16
