"""Pure-Python unit tests for BYOT SDK UX defaults, presets, and doctor (#4664)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import pathlib
import sys
import types
from typing import Any

import pytest

try:
    import basilica.rl as rl_mod
    from basilica.rl import (
        RL_MODEL_PRESETS,
        RlNamespace,
        resolve_hf_model_pins,
        suggest_session_config,
    )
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
            setattr(_pkg, _sub, _mod)
            _spec.loader.exec_module(_mod)
    rl_mod = sys.modules["basilica.rl"]
    RL_MODEL_PRESETS = rl_mod.RL_MODEL_PRESETS
    RlNamespace = rl_mod.RlNamespace
    resolve_hf_model_pins = rl_mod.resolve_hf_model_pins
    suggest_session_config = rl_mod.suggest_session_config


class _FakeCore:
    def __init__(
        self,
        *,
        access: dict[str, Any] | None = None,
        balance: str = "250.00",
        offerings: list[dict[str, Any]] | None = None,
    ) -> None:
        self.calls: list[tuple[str, Any]] = []
        self._access = access or {"byot": "granted"}
        self._balance = balance
        self._offerings = offerings if offerings is not None else [
            {
                "gpu_type": "A100",
                "gpu_count": 8,
                "hourly_rate_per_gpu": "1.694",
                "system_memory_gb": 960,
                "interconnect": "SXM4",
                "provider": "hyperstack",
                "region": "US-1",
                "availability": True,
            },
            {
                "gpu_type": "H200",
                "gpu_count": 8,
                "hourly_rate_per_gpu": "8.143",
                "system_memory_gb": 1360,
                "interconnect": "SXM5",
                "provider": "verda",
                "region": "FIN-03",
                "availability": True,
            },
            {
                "gpu_type": "A100",
                "gpu_count": 8,
                "hourly_rate_per_gpu": "1.000",
                "system_memory_gb": 960,
                "interconnect": "SXM4",
                "provider": "sold-out",
                "region": "US-2",
                "availability": False,
            },
        ]

    def rl_create_policy(self, body_json: str) -> str:
        body = json.loads(body_json)
        self.calls.append(("rl_create_policy", body))
        return json.dumps({"policyUid": "uid-1", "effectivePrefix": "policies/uid-1/", "storage": {"mode": "managed"}})

    def rl_create_session(self, body_json: str) -> str:
        body = json.loads(body_json)
        self.calls.append(("rl_create_session", body))
        return json.dumps({"sessionUid": "s-1", "url": "https://s-1.example", "token": "tok", "state": "starting"})

    def rl_get_access(self) -> str:
        return json.dumps(self._access)

    def rl_list_policies(self) -> str:
        return json.dumps({"policies": [{"name": "p1"}]})

    def rl_list_sessions(self, policy=None) -> str:
        return json.dumps({"sessions": []})

    def get_balance(self) -> dict[str, Any]:
        return {"balance": self._balance}

    def list_secure_cloud_gpus(self) -> list[dict[str, Any]]:
        return self._offerings


class _FakeHttpResp:
    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> "_FakeHttpResp":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def test_resolve_hf_model_pins_fetches_commit_and_tokenizer_sha256(monkeypatch):
    tok_bytes = b'{"version":"1.0","model":{"type":"BPE"}}'
    want_sha = "812d96e10a0dd82b69d749e68693698cf6c36daa"
    seen_urls: list[str] = []

    def _fake_urlopen(req, timeout=30.0):
        seen_urls.append(req.full_url)
        if "/api/models/" in req.full_url:
            return _FakeHttpResp(json.dumps({"sha": want_sha}).encode())
        return _FakeHttpResp(tok_bytes)

    monkeypatch.setattr(rl_mod.urllib.request, "urlopen", _fake_urlopen)
    commit, digest = resolve_hf_model_pins("Qwen/Qwen3.8-Flash-Next")
    assert commit == want_sha
    assert digest == f"sha256:{hashlib.sha256(tok_bytes).hexdigest()}"
    assert len(seen_urls) == 2
    assert seen_urls[0].endswith("/api/models/Qwen/Qwen3.8-Flash-Next")
    assert seen_urls[1].endswith(f"/Qwen/Qwen3.8-Flash-Next/resolve/{want_sha}/tokenizer.json")


def test_resolve_hf_model_pins_rejects_bad_repo():
    for bad in ("", "   ", "bad repo", "../escape", "/leading"):
        with pytest.raises(ValueError):
            resolve_hf_model_pins(bad)


def test_create_policy_defaults_to_managed_and_auto_resolves_hf_pins(monkeypatch):
    want_commit = "a" * 40
    want_digest = "sha256:" + "b" * 64
    calls: list[str] = []

    def _fake_resolve(repo: str) -> tuple[str, str]:
        calls.append(repo)
        return want_commit, want_digest

    monkeypatch.setattr(rl_mod, "resolve_hf_model_pins", _fake_resolve)
    core = _FakeCore()
    ns = RlNamespace(core)
    ns.create_policy("one-liner-125b", repo="Qwen/Qwen3.8-Flash-Next")

    assert calls == ["Qwen/Qwen3.8-Flash-Next"]
    assert len(core.calls) == 1
    _, body = core.calls[0]
    assert body["storage"] == {"mode": "managed"}
    assert body["baseModel"] == {
        "repo": "Qwen/Qwen3.8-Flash-Next",
        "commit": want_commit,
        "tokenizerDigest": want_digest,
    }


def test_create_policy_explicit_pins_never_hit_hf(monkeypatch):
    def _boom(_repo: str):
        raise AssertionError("HF network call must not happen when commit & tokenizer_digest are passed")

    monkeypatch.setattr(rl_mod, "resolve_hf_model_pins", _boom)
    core = _FakeCore()
    ns = RlNamespace(core)
    ns.create_policy(
        "pinned-managed",
        repo="Qwen/Qwen3.8-Flash-Next",
        commit="c" * 40,
        tokenizer_digest="sha256:" + "d" * 64,
    )
    _, body = core.calls[0]
    assert body["storage"] == {"mode": "managed"}
    assert body["baseModel"]["commit"] == "c" * 40


def test_suggest_session_config_and_create_session_presets():
    assert set(RL_MODEL_PRESETS) == {"125b-moe", "30b-moe", "small"}
    cfg125 = suggest_session_config("Qwen/Qwen3.8-Flash-Next", gpu_model="A100")
    assert cfg125["gpu_count"] == 8
    assert cfg125["memory_gib"] == 512
    assert cfg125["cpu_cores"] == 32
    assert cfg125["engine"] == {"vllm": "0.33"}
    assert cfg125["language_model_only"] is True
    assert cfg125["expert_parallel"] is True
    assert cfg125["serving"] == {"routing": True}

    cfg30 = suggest_session_config("Qwen/Qwen3-30B-A3B", gpu_model="H100")
    assert cfg30["gpu_count"] == 2
    assert cfg30["memory_gib"] == 192
    assert cfg30["expert_parallel"] is True

    core = _FakeCore()
    ns = RlNamespace(core)
    ns.create_session(
        "chip-125b",
        gpu_model="A100",
        preset="125b-moe",
        memory_gib=640,
        serving={"routing": False, "sparseApply": True},
    )
    _, body = core.calls[0]
    assert body["fleet"]["gpu"] == {"model": "A100", "count": 8}
    assert body["memoryGib"] == 640
    assert body["cpuCores"] == 32
    assert body["engine"] == {"vllm": "0.33"}
    assert body["serving"]["routing"] is False
    assert body["serving"]["sparseApply"] is True
    assert body["serving"]["maxModelLen"] == 65536
    assert body["serving"]["languageModelOnly"] is True
    assert body["serving"]["expertParallel"] is True

    with pytest.raises(ValueError, match="preset must be one of"):
        ns.create_session("p", gpu_model="A100", preset="unknown")
    with pytest.raises(ValueError, match="gpu_count is required"):
        ns.create_session("p", gpu_model="A100")


def test_doctor_preflight_happy_path_and_actionable_warnings():
    core = _FakeCore(balance="250.00")
    ns = RlNamespace(core)

    ok = ns.doctor(gpu_model="A100", gpu_count=8, memory_gib=512, interconnect="SXM")
    assert ok["ready"] is True
    assert ok["errors"] == []
    assert ok["warnings"] == []
    assert ok["matchingOfferingsCount"] == 1
    assert ok["minNodeHourlyUsd"] == pytest.approx(13.552, rel=1e-3)
    assert ok["maxNodeRamGb"] == 960

    # Requesting 1024 GiB on 960 GB A100 nodes emits an actionable RAM warning.
    ram_warn = ns.doctor(gpu_model="A100", gpu_count=8, memory_gib=1024, interconnect="SXM")
    assert ram_warn["ready"] is True
    assert any("memory_gib=1024" in w for w in ram_warn["warnings"])

    # Low balance (< 1h of 8x H200 at $65.14/hr) emits a credit-gate warning.
    low_bal = RlNamespace(_FakeCore(balance="20.00")).doctor(gpu_model="H200", gpu_count=8)
    assert low_bal["ready"] is True
    assert any("1 hour" in w for w in low_bal["warnings"])

    # Missing BYOT grant, zero balance, and unstocked GPU each produce errors and ready=False.
    blocked = RlNamespace(
        _FakeCore(access={"byot": "none", "detail": "request beta access"}, balance="0")
    ).doctor(gpu_model="MI300X", gpu_count=8)
    assert blocked["ready"] is False
    assert any("BYOT access" in e for e in blocked["errors"])
    assert any("$0.00" in e for e in blocked["errors"])
    assert any("no available GPU offerings" in e for e in blocked["errors"])
