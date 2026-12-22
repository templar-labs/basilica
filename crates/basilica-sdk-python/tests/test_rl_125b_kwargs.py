"""Pure-Python contract tests for RlNamespace 125B kwargs, placement, and list methods.

Runs with a lightweight stub core (no compiled Rust wheel needed) so client-side
validation and wire serialization are verifiable even in pure-Python test runs.
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import re
import sys
import types
from typing import Any

try:
    from basilica.rl import RlNamespace
except ImportError:
    _pkg_dir = pathlib.Path(__file__).resolve().parents[1] / "python" / "basilica"
    _pkg = types.ModuleType("basilica")
    _pkg.__path__ = [str(_pkg_dir)]
    sys.modules["basilica"] = _pkg
    for _sub in ("_retry", "rl"):
        _spec = importlib.util.spec_from_file_location(f"basilica.{_sub}", _pkg_dir / f"{_sub}.py")
        assert _spec is not None and _spec.loader is not None
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_spec.name] = _mod
        _spec.loader.exec_module(_mod)
    RlNamespace = sys.modules["basilica.rl"].RlNamespace


def _assert_raises(exc_type: type[BaseException], pattern: str, fn: Any) -> None:
    try:
        fn()
    except exc_type as exc:
        assert re.search(pattern, str(exc)), f"{str(exc)!r} did not match {pattern!r}"
        return
    raise AssertionError(f"expected {exc_type.__name__} matching {pattern!r}")


class _StubCore:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def rl_list_policies(self) -> str:
        self.calls.append(("rl_list_policies", None))
        return json.dumps({"policies": [{"name": "chip-125b"}]})

    def rl_list_sessions(self, policy=None) -> str:
        self.calls.append(("rl_list_sessions", policy))
        return json.dumps({"sessions": [{"sessionUid": "s-1", "policy": policy or "chip-125b"}]})

    def rl_create_session(self, body_json: str) -> str:
        body = json.loads(body_json)
        self.calls.append(("rl_create_session", body))
        return json.dumps(
            {
                "sessionUid": "s-1",
                "url": "https://s-1.rollouts.basilica.ai",
                "token": "tok",
                "state": "starting",
            }
        )


def test_list_policies_and_sessions_delegate_cleanly():
    core = _StubCore()
    ns = RlNamespace(core)
    assert ns.list_policies() == {"policies": [{"name": "chip-125b"}]}
    assert ns.list_sessions() == {"sessions": [{"sessionUid": "s-1", "policy": "chip-125b"}]}
    assert ns.list_sessions(policy="p1") == {"sessions": [{"sessionUid": "s-1", "policy": "p1"}]}
    assert core.calls == [
        ("rl_list_policies", None),
        ("rl_list_sessions", None),
        ("rl_list_sessions", "p1"),
    ]


def test_create_session_125b_kwargs_engine_and_placement_merge_cleanly():
    core = _StubCore()
    ns = RlNamespace(core)
    caller_serving = {"routing": True}
    ns.create_session(
        "chip-125b",
        gpu_model="H200",
        gpu_count=8,
        min_gpu_memory_gb=141,
        interconnect="SXM5",
        geo="EU",
        min_cuda_version="13.0",
        memory_gib=1024,
        engine={"vllm": "0.33"},
        serving=caller_serving,
        max_model_len=65536,
        enable_prefix_caching=True,
        language_model_only=True,
        expert_parallel=True,
        gpu_memory_utilization=0.92,
    )
    (_, body) = core.calls[0]
    assert body == {
        "policy": "chip-125b",
        "fleet": {
            "replicas": 1,
            "gpu": {
                "model": "H200",
                "count": 8,
                "minMemoryGb": 141,
                "interconnect": "SXM5",
                "geo": "EU",
                "minCudaVersion": "13.0",
            },
        },
        "memoryGib": 1024,
        "engine": {"vllm": "0.33"},
        "serving": {
            "routing": True,
            "maxModelLen": 65536,
            "enablePrefixCaching": True,
            "languageModelOnly": True,
            "expertParallel": True,
            "gpuMemoryUtilization": 0.92,
        },
    }
    assert caller_serving == {"routing": True}


def test_create_session_default_body_stays_minimal():
    core = _StubCore()
    ns = RlNamespace(core)
    ns.create_session("math", gpu_model="A100", gpu_count=1)
    (_, body) = core.calls[0]
    assert body == {
        "policy": "math",
        "fleet": {"replicas": 1, "gpu": {"model": "A100", "count": 1}},
    }


def test_create_session_125b_validation_rejects_bad_inputs():
    core = _StubCore()
    ns = RlNamespace(core)
    for bad_len in (0, 255, 262145, True, 4096.0, "4096"):
        _assert_raises(
            ValueError,
            "max_model_len",
            lambda v=bad_len: ns.create_session(
                "p", gpu_model="H200", gpu_count=8, max_model_len=v
            ),
        )
    for bad_bool in (1, "true"):
        _assert_raises(
            ValueError,
            "language_model_only",
            lambda v=bad_bool: ns.create_session(
                "p", gpu_model="H200", gpu_count=8, language_model_only=v
            ),
        )
        _assert_raises(
            ValueError,
            "expert_parallel",
            lambda v=bad_bool: ns.create_session(
                "p", gpu_model="H200", gpu_count=8, expert_parallel=v
            ),
        )
    _assert_raises(
        ValueError,
        "expert_parallel requires gpu_count >= 2",
        lambda: ns.create_session("p", gpu_model="H200", gpu_count=1, expert_parallel=True),
    )
    for bad_util in (0.49, 0.99, True, math.nan, math.inf, "0.9"):
        _assert_raises(
            ValueError,
            "gpu_memory_utilization",
            lambda v=bad_util: ns.create_session(
                "p", gpu_model="H200", gpu_count=8, gpu_memory_utilization=v
            ),
        )
    _assert_raises(
        ValueError,
        "engine must be a dict",
        lambda: ns.create_session("p", gpu_model="H200", gpu_count=8, engine="0.33"),
    )
    _assert_raises(
        ValueError,
        "not both",
        lambda: ns.create_session(
            "p",
            gpu_model="H200",
            gpu_count=8,
            serving={"maxModelLen": 32768},
            max_model_len=65536,
        ),
    )
    assert core.calls == []


def test_scheduler_options():
    core = _StubCore()
    ns = RlNamespace(core)
    ns.create_session("p", gpu_model="B200", gpu_count=1, max_num_seqs=256, max_num_batched_tokens=16384,
                      enable_chunked_prefill=False, kv_cache_dtype="fp8")
    assert core.calls[0][1]["serving"] == {
        "maxNumSeqs": 256, "maxNumBatchedTokens": 16384,
        "enableChunkedPrefill": False, "kvCacheDtype": "fp8",
    }
    for key, value in (("max_num_seqs", True), ("max_num_seqs", 1025),
                       ("max_num_batched_tokens", 0), ("enable_chunked_prefill", 1),
                       ("kv_cache_dtype", "fp16")):
        _assert_raises(ValueError, key, lambda: ns.create_session("p", gpu_model="B200", gpu_count=1, **{key: value}))
    _assert_raises(ValueError, "max_num_seqs", lambda: ns.create_session(
        "p", gpu_model="B200", gpu_count=1, max_num_seqs=64, serving={"maxNumSeqs": 64}))
