"""Unit tests for Managed Relay (#2550) in basilica.rl and basilica.publisher."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import types

import pytest

try:
    from basilica.publisher import PolicyStorage
    from basilica.rl import RlNamespace
except ImportError:
    _pkg_dir = pathlib.Path(__file__).resolve().parents[1] / "python" / "basilica"
    _pkg = sys.modules.get("basilica")
    if _pkg is None:
        _pkg = types.ModuleType("basilica")
        _pkg.__path__ = [str(_pkg_dir)]
        sys.modules["basilica"] = _pkg
    for _sub in ("exceptions", "_retry", "_multipart", "publisher", "rl"):
        if f"basilica.{_sub}" not in sys.modules:
            _spec = importlib.util.spec_from_file_location(
                f"basilica.{_sub}", _pkg_dir / f"{_sub}.py"
            )
            assert _spec is not None and _spec.loader is not None
            _mod = importlib.util.module_from_spec(_spec)
            sys.modules[_spec.name] = _mod
            _spec.loader.exec_module(_mod)
    PolicyStorage = sys.modules["basilica.publisher"].PolicyStorage
    RlNamespace = sys.modules["basilica.rl"].RlNamespace


class _FakeCore:
    def __init__(self, response: dict | None = None):
        self.calls: list[tuple[str, dict]] = []
        self._response = response or {
            "policyUid": "uid-1",
            "effectivePrefix": "policies/uid-1/",
            "storage": {
                "endpoint": "https://s3-gw.basilica.ai",
                "bucket": "prod-rl-basilica",
                "prefix": "policies/uid-1/",
                "accessKeyId": "MINTED_AK",
                "secretAccessKey": "MINTED_SK",
                "expiresAt": 1797900000,
            },
        }

    def rl_create_policy(self, body_json: str) -> str:
        self.calls.append(("rl_create_policy", json.loads(body_json)))
        return json.dumps(self._response)


def test_create_policy_managed_sends_mode_only_and_returns_minted_storage():
    core = _FakeCore()
    ns = RlNamespace(core)
    out = ns.create_policy(
        "managed-125b",
        repo="Qwen/Qwen3.8-Flash-Next",
        commit="a" * 40,
        tokenizer_digest="sha256:" + "b" * 64,
        storage_mode="managed",
    )
    assert len(core.calls) == 1
    _, body = core.calls[0]
    assert body["storage"] == {"mode": "managed"}
    assert out["storage"]["endpoint"] == "https://s3-gw.basilica.ai"
    assert out["storage"]["bucket"] == "prod-rl-basilica"


@pytest.mark.parametrize(
    ("bad_kwarg", "expected_field"),
    [
        ({"bucket": "my-bucket"}, "bucket"),
        ({"endpoint": "https://acc.r2.cloudflarestorage.com"}, "endpoint"),
        ({"region": "auto"}, "region"),
        ({"backend": "r2"}, "backend"),
        ({"addressing": "path"}, "addressing"),
        ({"credentials_secret": "my-secret"}, "credentials_secret"),
        ({"access_key_id": "AK"}, "access_key_id"),
        ({"secret_access_key": "SK"}, "secret_access_key"),
        ({"direct_fetch": {"mode": "on", "signer": "sts"}}, "direct_fetch"),
    ],
)
def test_create_policy_managed_rejects_caller_storage_fields(bad_kwarg, expected_field):
    core = _FakeCore()
    ns = RlNamespace(core)
    with pytest.raises(ValueError, match=expected_field):
        ns.create_policy(
            "managed-bad",
            repo="Qwen/Qwen3.8-Flash-Next",
            commit="a" * 40,
            tokenizer_digest="sha256:" + "b" * 64,
            storage_mode="managed",
            **bad_kwarg,
        )
    assert core.calls == []


def test_create_policy_rejects_unknown_storage_mode_and_missing_byo_bucket():
    core = _FakeCore()
    ns = RlNamespace(core)
    with pytest.raises(ValueError, match="storage_mode"):
        ns.create_policy(
            "p",
            repo="r",
            commit="a" * 40,
            tokenizer_digest="sha256:" + "b" * 64,
            storage_mode="platform",
        )
    with pytest.raises(ValueError, match="bucket is required"):
        ns.create_policy(
            "p",
            repo="r",
            commit="a" * 40,
            tokenizer_digest="sha256:" + "b" * 64,
            endpoint="https://acc.r2.cloudflarestorage.com",
            credentials_secret="my-secret",
        )
    assert core.calls == []


def test_create_policy_byo_explicit_mode_preserves_legacy_wire_shape():
    core = _FakeCore(response={"policyUid": "uid-byo", "effectivePrefix": "policies/uid-byo/"})
    ns = RlNamespace(core)
    ns.create_policy(
        "byo-policy",
        repo="r",
        commit="a" * 40,
        tokenizer_digest="sha256:" + "b" * 64,
        storage_mode="byo",
        bucket="my-weights",
        endpoint="https://acc.r2.cloudflarestorage.com",
        credentials_secret="my-secret",
    )
    _, body = core.calls[0]
    assert body["storage"] == {
        "backend": "r2",
        "bucket": "my-weights",
        "endpoint": "https://acc.r2.cloudflarestorage.com",
        "credentialsSecret": "my-secret",
    }
    assert "mode" not in body["storage"]


def test_policy_storage_from_managed_policy_accepts_full_or_inner_dict():
    inner = {
        "endpoint": "https://s3-gw.basilica.ai",
        "bucket": "prod-rl-basilica",
        "prefix": "policies/uid-1/",
        "accessKeyId": "MINTED_AK",
        "secretAccessKey": "MINTED_SK",
        "expiresAt": 1797900000,
    }
    full = {"policyUid": "uid-1", "effectivePrefix": "policies/uid-1/", "storage": inner}

    for payload in (full, inner):
        st = PolicyStorage.from_managed_policy(payload)
        assert st.bucket == "prod-rl-basilica"
        assert st.endpoint == "https://s3-gw.basilica.ai"
        assert st.region == "auto"
        assert st.backend == "s3-compatible"
        assert st.addressing == "path"
        assert st.effective_region() == "auto"
        assert st.effective_addressing() == "path"
        assert st.access_key_id == "MINTED_AK"
        assert st.secret_access_key == "MINTED_SK"
        assert "MINTED_AK" not in repr(st)
        assert "MINTED_SK" not in repr(st)


def test_policy_storage_from_managed_policy_errors_on_missing_or_incomplete():
    with pytest.raises(ValueError, match="dict"):
        PolicyStorage.from_managed_policy("not-a-dict")
    with pytest.raises(ValueError, match="missing required field"):
        PolicyStorage.from_managed_policy({"policyUid": "uid-1", "effectivePrefix": "policies/uid-1/"})
    with pytest.raises(ValueError, match="managed 'storage' block"):
        PolicyStorage.from_managed_policy({"policyUid": "uid-1", "storage": None})
    with pytest.raises(ValueError, match="secretAccessKey"):
        PolicyStorage.from_managed_policy(
            {
                "storage": {
                    "endpoint": "https://s3-gw.basilica.ai",
                    "bucket": "prod-rl-basilica",
                    "accessKeyId": "MINTED_AK",
                }
            }
        )


def test_new_s3_client_signs_payload_with_content_md5_over_https():
    """Managed Relay (s3-forward SPEC S4.2) rejects UNSIGNED-PAYLOAD on writes."""
    import base64
    import hashlib

    boto3 = pytest.importorskip("boto3")
    _ = boto3
    from basilica.publisher import RlPolicyHandle

    storage = PolicyStorage.from_managed_policy(
        {
            "endpoint": "https://s3-gw.basilica.ai",
            "bucket": "prod-rl-basilica",
            "prefix": "policies/uid-1/",
            "accessKeyId": "MINTED_AK",
            "secretAccessKey": "MINTED_SK",
            "expiresAt": 1797900000,
        }
    )

    class _FakeRl:
        def rl_get_policy(self, name: str) -> str:
            return json.dumps(
                {
                    "name": name,
                    "policyUid": "uid-1",
                    "effectivePrefix": "policies/uid-1/",
                    "repo": "Qwen/Qwen2.5-1.5B-Instruct",
                    "commit": "a" * 40,
                }
            )

    assert storage.payload_signing is True
    handle = RlPolicyHandle(
        _FakeRl(),
        "managed-test",
        storage=storage,
    )
    client = handle._new_s3_client(read_timeout=30.0)
    assert client.meta.config.s3.get("payload_signing_enabled") is True
    assert client.meta.config.s3.get("addressing_style") == "path"

    captured: dict[str, str] = {}

    class _AbortAfterSign(Exception):
        pass

    def _capture_headers(request, **_kwargs):
        val = request.headers.get("x-amz-content-sha256", "")
        captured["x-amz-content-sha256"] = val.decode("ascii") if isinstance(val, bytes) else str(val)
        raise _AbortAfterSign()

    client.meta.events.register("before-send.s3.PutObject", _capture_headers)
    body = b'{"kind":"base-match","step":0}\n'
    expected_sha256 = hashlib.sha256(body).hexdigest()
    md5_b64 = base64.b64encode(hashlib.md5(body).digest()).decode("ascii")

    with pytest.raises(_AbortAfterSign):
        client.put_object(
            Bucket="prod-rl-basilica",
            Key="policies/uid-1/step-0000/anchor.base.json",
            Body=body,
            ContentMD5=md5_b64,
        )

    assert captured["x-amz-content-sha256"] == expected_sha256
    assert captured["x-amz-content-sha256"] != "UNSIGNED-PAYLOAD"
