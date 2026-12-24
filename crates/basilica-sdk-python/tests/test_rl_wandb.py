"""Pure-Python unit tests for tplr.rl_wandb.WandbSessionMonitor."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import time
import types
import unittest
from typing import Any, Dict, List

try:
    from tplr.rl import RlNamespace
    from tplr.rl_wandb import WandbSessionMonitor, _scrub_value
except ImportError:
    _pkg_dir = pathlib.Path(__file__).resolve().parents[1] / "python" / "tplr"
    _pkg = types.ModuleType("tplr")
    _pkg.__path__ = [str(_pkg_dir)]
    sys.modules["tplr"] = _pkg
    for _sub in ("exceptions", "_retry", "rl", "rl_wandb"):
        _spec = importlib.util.spec_from_file_location(f"tplr.{_sub}", _pkg_dir / f"{_sub}.py")
        assert _spec is not None and _spec.loader is not None
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_spec.name] = _mod
        _spec.loader.exec_module(_mod)
    RlNamespace = sys.modules["tplr.rl"].RlNamespace
    WandbSessionMonitor = sys.modules["tplr.rl_wandb"].WandbSessionMonitor
    _scrub_value = sys.modules["tplr.rl_wandb"]._scrub_value


class _FakeRun:
    def __init__(self) -> None:
        self.logged: List[tuple[Dict[str, Any], Any]] = []
        self.summary: Dict[str, Any] = {}

    def log(self, data: Dict[str, Any], step: Any = None) -> None:
        self.logged.append((dict(data), step))


class _FakeRl:
    def __init__(self, usages: List[Any], sessions: List[Any]) -> None:
        self._usages = list(usages)
        self._sessions = list(sessions)
        self.usage_calls = 0

    def session_usage(self, session_uid: str) -> Any:
        self.usage_calls += 1
        item = self._usages[min(self.usage_calls - 1, len(self._usages) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    def get_session(self, session_uid: str) -> Any:
        item = self._sessions[min(self.usage_calls - 1, len(self._sessions) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def test_on_progress_records_startup_phases_and_cold_start() -> None:
    clock = _FakeClock(100.0)
    run = _FakeRun()
    rl = _FakeRl([], [])
    mon = WandbSessionMonitor(rl, "sess-1234", run=run, clock=clock)

    mon.on_progress(
        {
            "state": "starting",
            "conditions": [{"type": "Startup", "reason": "Scheduling", "message": "waiting"}],
        }
    )
    clock.now += 120.0
    mon.on_progress(
        {
            "state": "starting",
            "conditions": [{"type": "Startup", "reason": "ValidatingNode", "message": "validating"}],
        }
    )
    clock.now += 45.0
    mon.on_progress(
        {
            "state": "starting",
            "conditions": [{"type": "Startup", "reason": "PullingImage", "message": "pulling"}],
        }
    )
    clock.now += 90.0
    mon.on_progress(
        {
            "state": "starting",
            "conditions": [{"type": "Startup", "reason": "LoadingModel", "message": "loading"}],
        }
    )
    clock.now += 150.0
    mon.on_progress({"state": "active", "conditions": [], "servedRevision": "step-0001"})

    assert mon.cold_start_s == 405.0
    assert mon.phase_durations_s == {
        "scheduling": 120.0,
        "validating_node": 45.0,
        "pulling_image": 90.0,
        "loading_model": 150.0,
    }
    mon.log_final_summary()
    assert run.summary["basilica/cold_start_s"] == 405.0
    assert run.summary["basilica/startup/loading_model_s"] == 150.0
    assert run.summary["basilica/served_revision"] == "step-0001"
    assert run.summary["basilica/final_state"] == "active"


def test_log_usage_and_background_poller_resilient_to_transient_errors() -> None:
    run = _FakeRun()
    rl = _FakeRl(
        usages=[
            RuntimeError("transient 503"),
            {
                "gpuHours": 1.25,
                "costUsd": 5.5,
                "promptTokens": 200,
                "completionTokens": 1000,
                "samplingUtilization": 0.42,
                "effectiveCostPerMTok": 5500.0,
                "requests": 10,
                "unaccountedReplicaSeconds": 0.0,
                "final": False,
                "token": "basilica_secret_should_never_leak",
            },
        ],
        sessions=[
            {"state": "active", "servedRevision": "step-0002"},
            {"state": "active", "servedRevision": "step-0002"},
        ],
    )

    with WandbSessionMonitor(rl, "sess-bg-99", run=run, poll_interval_s=0.02) as mon:
        deadline = time.monotonic() + 2.0
        while rl.usage_calls < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        mon.log_inference(
            dt_s=2.0, prompt_tokens=100, completion_tokens=200, batch_size=4, step=5, tag="rollout"
        )

    assert rl.usage_calls >= 2
    assert run.logged == []
    all_keys = set(mon.snapshot())
    assert mon.snapshot()["basilica/completion_tokens"] == 1000
    assert "basilica/gpu_hours" in all_keys
    assert "basilica/cost_usd" in all_keys
    assert "basilica/effective_cost_per_mtok" in all_keys
    assert "basilica/inference/rollout/tok_per_s" in all_keys
    assert "basilica/token" not in all_keys
    assert "token" not in run.summary
    assert run.summary["basilica/gpu_hours"] == 1.25
    assert run.summary["basilica/cost_usd"] == 5.5


def test_secret_scrubbing_removes_keys_and_token_values() -> None:
    dirty = {
        "sessionUid": "uid-1",
        "token": "secret-tok",
        "accessKeyId": "AKIA1234",
        "secretAccessKey": "super-secret",
        "note": "Authorization: Bearer my-jwt-value and basilica_abcdef123456",
        "nested": {"api_key": "xyz", "safe": 42},
    }
    cleaned = _scrub_value(dirty)
    assert "token" not in cleaned
    assert "accessKeyId" not in cleaned
    assert "secretAccessKey" not in cleaned
    assert cleaned["note"] == "<redacted>"
    assert cleaned["nested"] == {"safe": 42}


def test_secret_scrubbing_covers_tplr_keys_but_not_identifiers() -> None:
    key = "tplr_Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-"
    assert _scrub_value({"note": f"key {key}"})["note"] == "<redacted>"
    # Ordinary names that happen to start with tplr_ are left alone.
    assert _scrub_value({"note": "tplr_api_url"})["note"] == "tplr_api_url"


def test_rl_namespace_factory_returns_monitor() -> None:
    run = _FakeRun()
    rl = RlNamespace(core=object())
    mon = rl.wandb_monitor("sess-xyz", run=run, poll_interval_s=10.0, prefix="byot")
    assert isinstance(mon, WandbSessionMonitor)
    mon.log_inference(dt_s=1.0, prompt_tokens=10, completion_tokens=50, step=1)
    assert mon.snapshot()["byot/inference/tok_per_s"] == 50.0
    assert run.logged == []


def test_wait_session_on_progress_signature_integration() -> None:
    import json

    class _Core:
        def __init__(self) -> None:
            self._calls = 0
            self._states = [
                {
                    "sessionUid": "sess-wait",
                    "state": "starting",
                    "conditions": [{"type": "Startup", "reason": "Scheduling", "message": "waiting"}],
                },
                {
                    "sessionUid": "sess-wait",
                    "state": "starting",
                    "conditions": [{"type": "Startup", "reason": "LoadingModel", "message": "loading"}],
                },
                {
                    "sessionUid": "sess-wait",
                    "state": "active",
                    "conditions": [],
                    "servedRevision": "step-0001",
                },
            ]

        def rl_get_session(self, session_uid: str) -> str:
            idx = min(self._calls, len(self._states) - 1)
            self._calls += 1
            return json.dumps(self._states[idx])

    run = _FakeRun()
    rl = RlNamespace(core=_Core())
    mon = rl.wandb_monitor("sess-wait", run=run)
    final_session = rl.wait_session("sess-wait", poll_s=0.001, on_progress=mon.on_progress)
    assert final_session["state"] == "active"
    assert mon.cold_start_s is not None
    assert "scheduling" in mon.phase_durations_s
    assert "loading_model" in mon.phase_durations_s


def test_polling_never_mutates_implicit_or_explicit_steps():
    class Trainer(_FakeRun):
        current = 0
        dropped = 0

        def log(self, data, step=None):
            step = self.current if step is None else step
            if step < self.current:
                self.dropped += 1
                return
            self.current = step + 1
            super().log(data, step)

    for explicit in (True, False):
        run = Trainer()
        rl = _FakeRl([{"costUsd": 1.0}], [{"state": "active"}])
        with WandbSessionMonitor(rl, "s", run=run, poll_interval_s=0.002) as mon:
            session = RlNamespace(object()).open_session("https://example.org", "test", telemetry=mon)
            for i in range(10):
                before = rl.usage_calls
                deadline = time.monotonic() + 2
                while (
                    rl.usage_calls == before
                    or "basilica/cost_usd" not in session.telemetry_snapshot()
                ) and time.monotonic() < deadline:
                    time.sleep(0.001)
                assert rl.usage_calls > before
                assert run.current == i
                data = session.telemetry_snapshot()
                assert data["basilica/cost_usd"] == 1.0
                data["train/loss"] = i
                run.log(data, step=i if explicit else None)
                assert "train/loss" not in mon.snapshot()
        assert [step for _, step in run.logged] == list(range(10))
        assert run.current == 10 and run.dropped == 0


def test_linked_run_owns_only_its_history_and_lifetime(monkeypatch):
    trainer = _FakeRun()
    child = _FakeRun()
    finished = []
    child.finish = lambda: finished.append(True)
    options = {}

    def init(**kwargs):
        options.update(kwargs)
        return child

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(run=trainer, init=init))
    rl = _FakeRl([{"gpuHours": 2}], [{"state": "active"}])
    with WandbSessionMonitor(rl, "s", run=trainer, run_group="group") as mon:
        mon.log_usage(step=100)
    assert options["group"] == "group" and options["job_type"] == "basilica-rollout"
    assert options["reinit"] == "create_new"
    assert len(child.logged) == 1
    assert child.logged[-1][0]["basilica/gpu_hours"] == 2
    assert all(step is None for _, step in child.logged)
    assert finished == [True] and not trainer.logged and not trainer.summary


def test_reused_run_is_rejected(monkeypatch):
    import pytest
    trainer = _FakeRun()
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(run=trainer, init=lambda **kw: trainer))
    with pytest.raises(RuntimeError, match="isolated"):
        WandbSessionMonitor(_FakeRl([], []), "s", run_group="group")
    assert not trainer.logged


def test_older_wandb_hijacking_global_run_is_rejected(monkeypatch):
    import pytest

    trainer = _FakeRun()
    hijacked = _FakeRun()
    finished = []
    hijacked.finish = lambda: finished.append(True)
    fake_wandb = types.SimpleNamespace(run=trainer)

    def init(**kwargs):
        fake_wandb.run = hijacked
        return hijacked

    fake_wandb.init = init
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    with pytest.raises(RuntimeError, match="replaced the active trainer run"):
        WandbSessionMonitor(_FakeRl([], []), "s", run=trainer, run_group="group")
    assert finished == [True]


def test_default_snapshot_mode_and_stop_error_isolation(monkeypatch):
    rl = _FakeRl([{"costUsd": 2.5}], [{"state": "active"}])
    with WandbSessionMonitor(rl, "s", poll_interval_s=0.05) as mon:
        mon.log_usage()
    mon.stop()  # idempotent
    assert mon.snapshot()["basilica/cost_usd"] == 2.5

    trainer = _FakeRun()
    child = _FakeRun()

    def failing_finish():
        raise RuntimeError("transient wandb finish error")

    child.finish = failing_finish
    monkeypatch.setitem(
        sys.modules,
        "wandb",
        types.SimpleNamespace(run=trainer, init=lambda **kw: child),
    )
    # Transient finish failure must never crash the caller's training loop.
    with WandbSessionMonitor(rl, "s", run=trainer, run_group="group") as mon2:
        mon2.log_usage()


def test_stale_starting_poll_cannot_regress_active_phase():
    clock = _FakeClock(100.0)
    rl = _FakeRl(
        [{"costUsd": 1.0}],
        [{"state": "starting", "conditions": [{"type": "Startup", "reason": "LoadingModel"}]}],
    )
    mon = WandbSessionMonitor(rl, "s", clock=clock)
    mon.on_progress({"state": "starting", "conditions": [{"type": "Startup", "reason": "LoadingModel"}]})
    clock.now += 25.0
    mon.on_progress({"state": "active", "conditions": []})
    assert mon.cold_start_s == 25.0
    assert mon.phase_durations_s == {"loading_model": 25.0}

    clock.now += 10.0
    mon.log_usage()
    assert mon.phase_durations_s == {"loading_model": 25.0}
    assert mon.snapshot()["basilica/state_active"] == 1


def test_scrub_value_rejects_secret_prefix_and_bool_token_counts():
    cleaned = _scrub_value(
        {
            "basilica/prompt_tokens": 120,
            "basilica/completion_tokens": True,
            "api_secret/prompt_tokens": 999,
            "promptTokens": 42,
        }
    )
    assert cleaned == {"basilica/prompt_tokens": 120, "promptTokens": 42}


class TelemetryTest(unittest.TestCase):
    def test_watch_uses_fresh_matching_samples_only(self):
        from concurrent.futures import ThreadPoolExecutor
        from basilica.rl_watch import _RunApi

        clock = _FakeClock()
        rl = _FakeRl([{"costUsd": 4, "token": "private"}, {"costUsd": 5}], [{"state": "active"}])
        monitor = WandbSessionMonitor(rl, "s", clock=clock)
        monitor.log_usage()
        with ThreadPoolExecutor() as pool:
            api = _RunApi(rl, pool, "p", ["s"], {}, {}, monitor)
            self.assertEqual(api._usage("s"), ("ok", {"costUsd": 4}))
            self.assertEqual(api._usage("other"), ("ok", {"costUsd": 5}))
            clock.now += 60
            self.assertEqual(api._usage("s"), ("ok", {"costUsd": 5}))
        self.assertEqual(rl.usage_calls, 3)
