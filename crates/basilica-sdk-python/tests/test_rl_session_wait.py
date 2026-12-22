"""Pure-Python unit tests for RlNamespace.wait_session and RlSessionClient.wait_ready."""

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
    import basilica.rl as rl_mod
    from basilica.rl import RlNamespace
    from basilica.session import RlSessionClient
except ImportError:
    _pkg_dir = pathlib.Path(__file__).resolve().parents[1] / "python" / "basilica"
    _pkg = types.ModuleType("basilica")
    _pkg.__path__ = [str(_pkg_dir)]
    sys.modules["basilica"] = _pkg
    for _sub in ("exceptions", "_retry", "rl", "session"):
        _spec = importlib.util.spec_from_file_location(f"basilica.{_sub}", _pkg_dir / f"{_sub}.py")
        assert _spec is not None and _spec.loader is not None
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_spec.name] = _mod
        _spec.loader.exec_module(_mod)
    rl_mod = sys.modules["basilica.rl"]
    RlNamespace = rl_mod.RlNamespace
    RlSessionClient = sys.modules["basilica.session"].RlSessionClient


def _assert_raises(exc_type: type[BaseException], pattern: str, fn: Any) -> None:
    try:
        fn()
    except exc_type as exc:
        assert re.search(pattern, str(exc)), f"{str(exc)!r} did not match {pattern!r}"
        return
    raise AssertionError(f"expected {exc_type.__name__} matching {pattern!r}")


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        self.sleeps.append(dt)
        self.now += dt


class _SeqCore:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def rl_get_session(self, session_uid: str) -> str:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        item = self._responses[idx]
        if isinstance(item, BaseException):
            raise item
        return json.dumps(item)


def _with_fake_clock(monkeypatch: Any = None):
    clock = _FakeClock()
    orig_monotonic = rl_mod.time.monotonic
    orig_sleep = rl_mod.time.sleep
    rl_mod.time.monotonic = clock.monotonic
    rl_mod.time.sleep = clock.sleep

    def restore() -> None:
        rl_mod.time.monotonic = orig_monotonic
        rl_mod.time.sleep = orig_sleep

    return clock, restore


def _mk_session(state: str, reason: str | None = None, message: str = "") -> dict:
    doc: dict[str, Any] = {
        "sessionUid": "s-1",
        "state": state,
        "policy": "chip-125b",
        "url": "https://s-1.rollouts.basilica.ai",
    }
    if reason is not None:
        doc["conditions"] = [{"type": "Startup", "reason": reason, "message": message}]
    return doc


def test_wait_session_tracks_startup_transitions_and_deduplicates():
    clock, restore = _with_fake_clock()
    try:
        core = _SeqCore(
            [
                _mk_session("starting", "Scheduling", "waiting for GPU node capacity"),
                _mk_session("starting", "Scheduling", "waiting for GPU node capacity"),
                _mk_session("starting", "ValidatingNode", "node is running readiness validation"),
                _mk_session("starting", "PullingImage", "pulling rollout session container image"),
                _mk_session("starting", "LoadingModel", "downloading and loading model weights"),
                _mk_session("active"),
            ]
        )
        ns = RlNamespace(core)
        seen: list[tuple[str, str | None, float]] = []

        def on_prog(sess: dict, elapsed: float) -> None:
            conds = sess.get("conditions") or []
            reason = conds[0]["reason"] if conds else None
            seen.append((sess["state"], reason, elapsed))

        final = ns.wait_session("s-1", timeout_s=300.0, poll_s=10.0, on_progress=on_prog)
        assert final["state"] == "active"
        assert seen == [
            ("starting", "Scheduling", 0.0),
            ("starting", "ValidatingNode", 20.0),
            ("starting", "PullingImage", 30.0),
            ("starting", "LoadingModel", 40.0),
            ("active", None, 50.0),
        ]
        assert clock.sleeps == [10.0, 10.0, 10.0, 10.0, 10.0]
    finally:
        restore()


def test_wait_session_fails_fast_on_dead_states():
    clock, restore = _with_fake_clock()
    try:
        for state in ("failed", "terminating", "parked"):
            core = _SeqCore(
                [
                    _mk_session(
                        state,
                        "ContainerStartFailed",
                        "replica container was terminated due to out-of-memory",
                    )
                ]
            )
            ns = RlNamespace(core)
            _assert_raises(
                RuntimeError,
                rf"entered '{state}'.*ContainerStartFailed: replica container was terminated",
                lambda: ns.wait_session("s-1", timeout_s=300.0, poll_s=10.0),
            )
            assert core.calls == 1
    finally:
        restore()


def test_wait_session_fail_on_offering_unavailable_budget():
    clock, restore = _with_fake_clock()
    try:
        core = _SeqCore(
            [
                _mk_session(
                    "starting",
                    "OfferingUnavailable",
                    "no matching GPU offering is currently available",
                )
            ]
        )
        ns = RlNamespace(core)
        _assert_raises(
            RuntimeError,
            r"no matching GPU offering after 30s: OfferingUnavailable:",
            lambda: ns.wait_session(
                "s-1",
                timeout_s=300.0,
                poll_s=10.0,
                fail_on_offering_unavailable_s=30.0,
            ),
        )
        assert core.calls == 4
        assert clock.sleeps == [10.0, 10.0, 10.0]
    finally:
        restore()


def test_wait_session_recovers_when_offering_becomes_available():
    clock, restore = _with_fake_clock()
    try:
        core = _SeqCore(
            [
                _mk_session("starting", "OfferingUnavailable", "no matching GPU offering"),
                _mk_session("starting", "OfferingUnavailable", "no matching GPU offering"),
                _mk_session("starting", "ValidatingNode", "node joined and validating"),
                _mk_session("active"),
            ]
        )
        ns = RlNamespace(core)
        final = ns.wait_session(
            "s-1",
            timeout_s=300.0,
            poll_s=10.0,
            fail_on_offering_unavailable_s=30.0,
        )
        assert final["state"] == "active"
        assert core.calls == 4
    finally:
        restore()


def test_wait_session_timeout_includes_last_startup_condition():
    clock, restore = _with_fake_clock()
    try:
        core = _SeqCore(
            [
                _mk_session(
                    "starting",
                    "LoadingModel",
                    "container started; downloading and loading model weights into GPU memory",
                )
            ]
        )
        ns = RlNamespace(core)
        _assert_raises(
            TimeoutError,
            r"not active after 25\.0s \(last state: 'starting', startup: LoadingModel: container started",
            lambda: ns.wait_session("s-1", timeout_s=25.0, poll_s=10.0),
        )
        # Clamps last sleep to remaining budget (10 + 10 + 5 = 25).
        assert clock.sleeps == [10.0, 10.0, 5.0]
    finally:
        restore()


def test_wait_session_tolerates_transient_poll_errors_and_delegates_from_client():
    clock, restore = _with_fake_clock()
    orig_retry = rl_mod.call_with_retry
    rl_mod.call_with_retry = lambda fn, _what: fn()
    try:
        core = _SeqCore(
            [
                ConnectionError("transient 502"),
                RuntimeError("transient 503"),
                _mk_session("active"),
            ]
        )
        ns = RlNamespace(core)
        client = RlSessionClient(
            "https://s-1.rollouts.basilica.ai",
            "tok",
            api=ns,
            session_uid="s-1",
        )
        final = client.wait_ready(timeout_s=120.0, poll_s=5.0)
        assert final["state"] == "active"
        assert core.calls == 3
    finally:
        rl_mod.call_with_retry = orig_retry
        restore()


def test_wait_session_validates_arguments():
    ns = RlNamespace(_SeqCore([_mk_session("active")]))
    for bad_timeout in (-1, True, math.nan, math.inf, "10"):
        _assert_raises(
            ValueError,
            "timeout_s",
            lambda v=bad_timeout: ns.wait_session("s-1", timeout_s=v),
        )
    for bad_poll in (0, -5, False, math.nan, math.inf, "5"):
        _assert_raises(
            ValueError,
            "poll_s",
            lambda v=bad_poll: ns.wait_session("s-1", poll_s=v),
        )
    _assert_raises(
        ValueError,
        "on_progress",
        lambda: ns.wait_session("s-1", on_progress="not-callable"),  # type: ignore[arg-type]
    )
    for bad_unavail in (-1, True, math.nan, math.inf, "30"):
        _assert_raises(
            ValueError,
            "fail_on_offering_unavailable_s",
            lambda v=bad_unavail: ns.wait_session("s-1", fail_on_offering_unavailable_s=v),
        )
