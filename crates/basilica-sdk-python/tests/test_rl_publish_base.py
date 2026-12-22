"""Step-0 base match (#2931 phase 1, the producer half): a fresh handle whose
first anchor is exactly the policy's pinned base publishes a small descriptor
instead of the full file; anything else, and any rejection, is a full anchor."""

import hashlib
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("xxhash")
pytest.importorskip("zstandard")
safetensors_torch = pytest.importorskip("safetensors.torch")

from basilica import _base_match  # noqa: E402
from basilica.publisher import (  # noqa: E402
    PolicyStorage,
    PublishError,
    RevisionRejected,
    RlPolicyHandle,
)

from test_rl_publish import FakeCore, _t  # noqa: E402


def _state(x=1.0):
    return {
        "model.embed_tokens.weight": _t([[0.0, x], [2.0, 3.0]]),
        "model.norm.weight": _t([1.5, -2.5, 0.0]),
        "lm_head.weight": _t([[x, -x, 0.5], [4.0, 5.0, 6.0]]),
    }


def _shards(tmp_path, state, n=2):
    names = sorted(state)
    out = []
    for i in range(n):
        path = tmp_path / f"model-{i + 1:05d}-of-{n:05d}.safetensors"
        safetensors_torch.save_file({k: state[k] for k in names[i::n]}, str(path))
        out.append(path)
    return out


def _handle(monkeypatch, shards, base_match=True, **kw):
    core = FakeCore()
    h = RlPolicyHandle(
        core,
        "math-policy",
        storage=PolicyStorage(bucket="my-weights", endpoint="https://acc.example"),
        anchor_every=3,
        base_match=base_match,
        **kw,
    )
    uploads = {}

    def fake_upload(key, path):
        uploads[key] = path.read_bytes()
        return f"s3://my-weights/{key}"

    monkeypatch.setattr(h, "_upload", fake_upload)
    calls = []

    def fake_shards(repo, commit):
        calls.append((repo, commit))
        return shards

    if base_match is not False:  # module-wide: a base_match=False twin must not replace it
        monkeypatch.setattr(_base_match, "local_base_shards", fake_shards)
    h._test_uploads, h._test_core, h._test_shard_calls = uploads, core, calls
    return h


def _artifact(h, body):
    return body["artifact"]["uri"].removeprefix("s3://my-weights/")


def test_matching_base_publishes_a_descriptor_not_the_weights(monkeypatch, tmp_path):
    h = _handle(monkeypatch, _shards(tmp_path, _state()))
    h.publish(_state().items(), revision="step-0000")
    (body,) = h._test_core.revisions
    key = _artifact(h, body)
    assert key == "policies/uid-1/step-0000/anchor.base.json"
    assert list(h._test_uploads) == [key], "no anchor.safetensors is uploaded"
    raw = h._test_uploads[key]
    assert len(raw) < 1024
    assert body["artifact"]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert "parentRevision" not in body, "the descriptor is a chain root"
    assert json.loads(raw) == {
        "format": "pulse-base-v1",
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "commit": "deadbeef",
        "stateDigest": body["expectedStateDigest"],
    }
    assert h._test_shard_calls == [("Qwen/Qwen2.5-7B-Instruct", "deadbeef")]


def test_descriptor_root_registers_the_same_digest_and_patches_as_an_anchor(monkeypatch, tmp_path):
    base = _handle(monkeypatch, _shards(tmp_path, _state()))
    full = _handle(monkeypatch, None, base_match=False)
    for h in (base, full):
        h.publish(_state(1.0).items(), revision="step-0000")
        h.publish(_state(1.25).items(), revision="step-0001")
    b, f = base._test_core.revisions, full._test_core.revisions
    assert _artifact(full, f[0]).endswith("/anchor.safetensors")
    assert b[0]["expectedStateDigest"] == f[0]["expectedStateDigest"]
    assert b[1]["parentRevision"] == f[1]["parentRevision"] == "step-0000"
    assert b[1]["expectedStateDigest"] == f[1]["expectedStateDigest"]
    assert base._test_uploads[_artifact(base, b[1])] == full._test_uploads[_artifact(full, f[1])], (
        "the first patch is byte-identical whichever root it chains to"
    )


@pytest.mark.parametrize(
    "base",
    [
        _state(1.5),  # the trainer moved off the base
        dict(_state(), extra=_t([1.0])),  # a tensor the trainer does not have
        {k: v for k, v in _state().items() if k != "lm_head.weight"},  # one it has that the base lacks
        dict(_state(), **{"model.norm.weight": _t([[1.5, -2.5, 0.0]])}),  # same bytes, other shape
        dict(_state(), **{"model.norm.weight": torch.tensor([1.5, -2.5, 0.0])}),  # fp32 in the base
    ],
    ids=["bytes", "extra", "missing", "shape", "dtype"],
)
def test_any_difference_from_the_base_publishes_the_full_anchor(monkeypatch, tmp_path, base):
    h = _handle(monkeypatch, _shards(tmp_path, base))
    h.publish(_state().items(), revision="step-0000")
    (body,) = h._test_core.revisions
    assert _artifact(h, body).endswith("/anchor.safetensors")


def test_base_not_in_the_local_cache_publishes_the_full_anchor(monkeypatch):
    h = _handle(monkeypatch, None)
    h.publish(_state().items(), revision="step-0000")
    assert _artifact(h, h._test_core.revisions[0]).endswith("/anchor.safetensors")


def test_base_match_is_off_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("BASILICA_RL_BASE_MATCH", raising=False)
    h = _handle(monkeypatch, _shards(tmp_path, _state()), base_match=None)
    h.publish(_state().items(), revision="step-0000")
    assert _artifact(h, h._test_core.revisions[0]).endswith("/anchor.safetensors")
    assert h._test_shard_calls == [], "the base is not even looked up"


def test_env_turns_base_match_on(monkeypatch, tmp_path):
    monkeypatch.setenv("BASILICA_RL_BASE_MATCH", "1")
    h = _handle(monkeypatch, _shards(tmp_path, _state()), base_match=None)
    h.publish(_state().items(), revision="step-0000")
    assert _artifact(h, h._test_core.revisions[0]).endswith("/anchor.base.json")


def test_rejected_descriptor_is_followed_by_a_full_anchor(monkeypatch, tmp_path):
    h = _handle(monkeypatch, _shards(tmp_path, _state()))
    h.publish(_state().items(), revision="step-0000")
    h._test_core.revision_states["step-0000"] = [
        {"state": "Rejected", "rejectedReason": "RevisionApplyFailed", "rejectedDetail": "engine shim 422"}
    ]
    with pytest.raises(RevisionRejected):
        h.wait_until_active("step-0000")
    h.publish(_state().items(), revision="step-0001")
    body = h._test_core.revisions[-1]
    assert "parentRevision" not in body
    assert _artifact(h, body).endswith("/step-0001/anchor.safetensors"), "never a second descriptor"


def test_only_a_fresh_handles_first_anchor_can_be_a_descriptor(monkeypatch, tmp_path):
    h = _handle(monkeypatch, _shards(tmp_path, _state()))
    h.publish(_state().items(), revision="r0")
    for i in range(1, 4):  # anchor_every=3: r4 is a cadence anchor of the base's exact bytes
        h.publish(_state().items(), revision=f"r{i}")
    h.publish(_state().items(), revision="r4")
    assert _artifact(h, h._test_core.revisions[-1]).endswith("/r4/anchor.safetensors")


def test_refused_descriptor_register_deletes_it_and_leaves_the_handle_fresh(monkeypatch, tmp_path):
    h = _handle(monkeypatch, _shards(tmp_path, _state()))
    deleted = []
    monkeypatch.setattr(h, "_delete_orphan", deleted.append)
    real = h._test_core.rl_create_revision

    def refused(policy, body):
        raise ValueError("artifact.uri outside policy prefix (RevisionOutsidePrefix)")

    h._test_core.rl_create_revision = refused
    with pytest.raises(PublishError, match="base descriptor publish"):
        h.publish(_state().items(), revision="step-0000")
    assert deleted == ["policies/uid-1/step-0000/anchor.base.json"]
    assert h._snapshot is None and h._step == 0
    h._test_core.rl_create_revision = real
    h.publish(_state().items(), revision="step-0000")
    assert _artifact(h, h._test_core.revisions[-1]).endswith("/anchor.base.json")


def test_unsettled_descriptor_register_keeps_upload_and_leaves_the_handle_fresh(monkeypatch, tmp_path):
    # Finding F1 on the descriptor path: a lost 201 / ConnectionError must NOT
    # delete the uploaded descriptor, since the server may have committed it.
    h = _handle(monkeypatch, _shards(tmp_path, _state()))
    deleted = []
    monkeypatch.setattr(h, "_delete_orphan", deleted.append)
    real = h._test_core.rl_create_revision

    def broken(policy, body):
        raise ConnectionError("registry down")

    h._test_core.rl_create_revision = broken
    with pytest.raises(PublishError, match="base descriptor publish"):
        h.publish(_state().items(), revision="step-0000")
    assert deleted == []
    assert h._snapshot is None and h._step == 0
    h._test_core.rl_create_revision = real
    h.publish(_state().items(), revision="step-0000")
    assert _artifact(h, h._test_core.revisions[-1]).endswith("/anchor.base.json")


def test_local_base_shards_without_huggingface_hub_is_none(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_hub(name, *a, **kw):
        if name == "huggingface_hub":
            raise ImportError(name)
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_hub)
    assert _base_match.local_base_shards("Qwen/Qwen3-0.6B", "0" * 40) is None


def test_flash_next_language_only_and_i64_ple_buffers_publish_filtered_descriptor(monkeypatch, tmp_path):
    """#4707: Qwen3.8-Flash-Next base shards contain model.visual.*, mtp.*, and three I64 PLE
    hash buffers; a language-only BF16 trainer emits a <1 KB filtered pulse-base-v1 descriptor."""
    lm = {
        "model.language_model.embed_tokens.weight": _t([[0.0, 1.0], [2.0, 3.0]]),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": _t([[0.5, -0.5]]),
        "lm_head.weight": _t([[1.0, -1.0, 0.5], [4.0, 5.0, 6.0]]),
    }
    full_base = {
        **lm,
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": torch.tensor([1, 2, 3], dtype=torch.int64),
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets": torch.arange(16, dtype=torch.int64),
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": torch.arange(16, dtype=torch.int64),
        "model.visual.blocks.0.attn.proj.weight": _t([[0.25, -0.25]]),
        "mtp.layers.0.mlp.weight": _t([3.0, -1.0]),
    }
    h = _handle(
        monkeypatch,
        _shards(tmp_path, full_base, n=3),
        base_exclude_prefixes=("mtp.", "model.visual."),
    )
    h.publish(lm.items(), revision="r000000")
    (body,) = h._test_core.revisions
    key = _artifact(h, body)
    assert key == "policies/uid-1/r000000/anchor.base.json"
    raw = h._test_uploads[key]
    assert len(raw) < 1024
    assert json.loads(raw) == {
        "format": "pulse-base-v1",
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "commit": "deadbeef",
        "stateDigest": body["expectedStateDigest"],
        "excludePrefixes": ["model.visual.", "mtp."],
        "skipNonBf16": True,
    }


def test_omitted_fp32_weight_still_refuses_base_match_and_falls_back_to_anchor(monkeypatch, tmp_path):
    """Only non-floating integer/bool constant buffers auto-enable skipNonBf16; an omitted
    FP32 weight in the base still falls back to a full anchor."""
    base = dict(_state(), **{"model.extra_fp32.weight": torch.tensor([1.0, 2.0], dtype=torch.float32)})
    h = _handle(monkeypatch, _shards(tmp_path, base))
    h.publish(_state().items(), revision="step-0000")
    (body,) = h._test_core.revisions
    assert _artifact(h, body).endswith("/anchor.safetensors")

