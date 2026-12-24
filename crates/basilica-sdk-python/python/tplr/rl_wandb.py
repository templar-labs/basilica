"""Trainer-owned rollout telemetry. No W&B dependency in snapshot mode.

    with client.rl.wandb_monitor(uid) as monitor:
        client.rl.wait_session(uid, on_progress=monitor.on_progress)
        session = client.rl.open_session(url, token, session_uid=uid, telemetry=monitor)
        for step, loss in train(session):
            trainer.log({"train/loss": loss, **session.telemetry_snapshot()}, step=step)
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional

_log = logging.getLogger("basilica.rl_wandb")

_USAGE_NUMERIC_FIELDS: tuple[tuple[str, str], ...] = (
    ("gpuHours", "gpu_hours"),
    ("measuredGpuHours", "measured_gpu_hours"),
    ("unpricedGpuHours", "unpriced_gpu_hours"),
    ("costUsd", "cost_usd"),
    ("pricedCostUsd", "priced_cost_usd"),
    ("promptTokens", "prompt_tokens"),
    ("completionTokens", "completion_tokens"),
    ("samplingUtilization", "sampling_utilization"),
    ("effectiveCostPerMTok", "effective_cost_per_mtok"),
    ("replicasReporting", "replicas_reporting"),
    ("requests", "requests"),
    ("responsesWithoutUsage", "responses_without_usage"),
    ("unaccountedReplicaSeconds", "unaccounted_replica_seconds"),
    ("nonDurableReplicas", "non_durable_replicas"),
)

_SECRET_KEY_RE = re.compile(
    r"(token|secret|password|authorization|api[_-]?key|access[_-]?key)", re.IGNORECASE
)
_SECRET_VALUE_RE = re.compile(
    r"(basilica_[A-Za-z0-9_-]{8,}|tplr_[A-Za-z0-9_-]{32,}|Bearer\s+\S+|gh[pousr]_[A-Za-z0-9]{16,})", re.IGNORECASE
)


def _linked_run(trainer: Any, group: str) -> Any:
    try:
        import wandb  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "run_group requires the optional 'wandb' package (pip install wandb)"
        ) from exc

    active = getattr(wandb, "run", None)
    parent = trainer if trainer is not None else active
    run = wandb.init(
        project=getattr(parent, "project", None),
        entity=getattr(parent, "entity", None),
        group=group,
        job_type="basilica-rollout",
        reinit="create_new",
    )
    if active is not None and getattr(wandb, "run", None) is not active:
        try:
            if run is not None and run is not active:
                run.finish()
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(
            "W&B replaced the active trainer run; upgrade wandb>=0.19.9 for isolated run_group support"
        )
    if run is None or run is parent or run is active:
        raise RuntimeError("W&B did not create an isolated rollout run")
    return run


_SAFE_TOKEN_COUNT_KEYS = frozenset(
    {"prompt_tokens", "completion_tokens", "promptTokens", "completionTokens"}
)


def _is_safe_token_metric(key_s: str, value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    parts = key_s.split("/")
    if parts[-1] not in _SAFE_TOKEN_COUNT_KEYS:
        return False
    prefix = "/".join(parts[:-1])
    return not (prefix and _SECRET_KEY_RE.search(prefix))


def _scrub_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        cleaned: Dict[str, Any] = {}
        for k, v in value.items():
            key_s = str(k)
            if _SECRET_KEY_RE.search(key_s) and not _is_safe_token_metric(key_s, v):
                continue
            cleaned[key_s] = _scrub_value(v)
        return cleaned
    if isinstance(value, list):
        return [_scrub_value(v) for v in value]
    if isinstance(value, tuple):
        return [_scrub_value(v) for v in value]
    if isinstance(value, str):
        if _SECRET_VALUE_RE.search(value):
            return "<redacted>"
        return value
    return value


def _usage_to_metrics(usage: Mapping[str, Any], prefix: str) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for wire_key, metric_key in _USAGE_NUMERIC_FIELDS:
        val = usage.get(wire_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            metrics[f"{prefix}/{metric_key}"] = float(val)
    return metrics


def _startup_reason(session: Mapping[str, Any]) -> Optional[str]:
    conds = session.get("conditions")
    if not isinstance(conds, list):
        return None
    for cond in conds:
        if isinstance(cond, Mapping) and cond.get("type") == "Startup":
            reason = cond.get("reason")
            if isinstance(reason, str) and reason:
                return reason
    return None


def _snake_reason(reason: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", reason)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return re.sub(r"[^a-z0-9]+", "_", s2.lower()).strip("_") or "unknown"


class WandbSessionMonitor:
    """Buffer rollout metrics for trainer logging, optionally with a linked run.

    Read-only against the Templar API: never creates, modifies, or deletes
    sessions or policies. Transient API errors are logged at warning level and
    never interrupt the caller's training loop.
    """

    def __init__(
        self,
        rl: Any,
        session_uid: str,
        *,
        run: Any = None,
        run_group: Optional[str] = None,
        poll_interval_s: float = 15.0,
        prefix: str = "basilica",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not session_uid or not isinstance(session_uid, str):
            raise ValueError("session_uid must be a non-empty string")
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        self._rl = rl
        self._session_uid = session_uid
        if run_group is not None and not run_group.strip():
            raise ValueError("run_group must be non-empty")
        self._linked = _linked_run(run, run_group) if run_group else None
        self._run = self._linked if self._linked is not None else run
        self._snapshot: Dict[str, Any] = {}
        self._writer = threading.Lock()
        self._poll_interval_s = float(poll_interval_s)
        self._prefix = prefix.strip("/") or "basilica"
        self._clock = clock

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._started_at = self._clock()
        self._current_phase: Optional[str] = None
        self._phase_started_at: Optional[float] = None
        self._phase_durations_s: Dict[str, float] = {}
        self._cold_start_s: Optional[float] = None
        self._usage_time = 0.0
        self._last_usage: Optional[Dict[str, Any]] = None
        self._last_state: Optional[str] = None
        self._last_served_revision: Optional[str] = None

    @property
    def session_uid(self) -> str:
        return self._session_uid

    def telemetry_snapshot(self) -> Dict[str, Any]:
        """Copy the latest metrics without network I/O or advancing any run."""
        with self._lock:
            return dict(self._snapshot)

    snapshot = telemetry_snapshot

    def usage_snapshot(self) -> Optional[Dict[str, Any]]:
        """Fresh numeric usage for rl_watch. Fall back to the API after two missed polls."""
        with self._lock:
            if self._last_usage is None or self._clock() - self._usage_time > 2 * self._poll_interval_s:
                return None
            return dict(self._last_usage)

    @property
    def phase_durations_s(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._phase_durations_s)

    @property
    def cold_start_s(self) -> Optional[float]:
        with self._lock:
            return self._cold_start_s

    def _record_progress_metrics(self, session: Mapping[str, Any]) -> Dict[str, Any]:
        now = self._clock()
        state = str(session.get("state") or "")
        reason = _startup_reason(session)
        phase_key = _snake_reason(reason) if reason else (state.lower() if state else "unknown")

        metrics: Dict[str, Any] = {}
        with self._lock:
            # Ignore stale startup snapshots arriving out-of-order after active.
            if self._cold_start_s is not None and state.lower() in (
                "",
                "starting",
                "pending",
                "creating",
            ):
                return metrics

            self._last_state = state or self._last_state
            served = session.get("servedRevision")
            if isinstance(served, str) and served:
                self._last_served_revision = served

            if self._current_phase is None:
                self._current_phase = phase_key
                self._phase_started_at = now
                metrics[f"{self._prefix}/startup/{phase_key}_onset_s"] = round(
                    now - self._started_at, 3
                )
            elif phase_key != self._current_phase:
                prev = self._current_phase
                prev_dt = max(
                    0.0,
                    now - (self._phase_started_at if self._phase_started_at is not None else now),
                )
                self._phase_durations_s[prev] = round(
                    self._phase_durations_s.get(prev, 0.0) + prev_dt, 3
                )
                metrics[f"{self._prefix}/startup/{prev}_s"] = self._phase_durations_s[prev]
                self._current_phase = phase_key
                self._phase_started_at = now
                metrics[f"{self._prefix}/startup/{phase_key}_onset_s"] = round(
                    now - self._started_at, 3
                )

            if state == "active" and self._cold_start_s is None:
                self._cold_start_s = round(max(0.0, now - self._started_at), 3)
                metrics[f"{self._prefix}/cold_start_s"] = self._cold_start_s
                metrics[f"{self._prefix}/state_active"] = 1

        return metrics

    def on_progress(
        self,
        session: Mapping[str, Any],
        elapsed_s: Optional[float] = None,
    ) -> None:
        """Progress callback compatible with ``client.rl.wait_session(..., on_progress=...)``.

        Accepts either ``(session, elapsed_s)`` as invoked by
        :meth:`tplr.rl.RlNamespace.wait_session` or a single ``session``
        dict. Records exact onset and duration of each ``Startup`` condition
        (``Scheduling``, ``ValidatingNode``, ``PullingImage``, ``LoadingModel``,
        etc.) and logs transition timings plus final ``cold_start_s`` when the
        session reaches ``active``.
        """
        _ = elapsed_s
        metrics = self._record_progress_metrics(session)
        if metrics:
            self._safe_log(metrics)

    def log_usage(self, *, step: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Sample usage and startup progress. Only the trainer supplies its step."""
        try:
            usage = self._rl.session_usage(self._session_uid)
        except Exception as exc:  # noqa: BLE001
            _log.warning("wandb monitor: session_usage failed for %s: %s", self._session_uid, exc)
            return None

        if not isinstance(usage, Mapping):
            return None

        metrics: Dict[str, Any] = _usage_to_metrics(usage, self._prefix)
        try:
            sess = self._rl.get_session(self._session_uid)
            if isinstance(sess, Mapping):
                metrics.update(self._record_progress_metrics(sess))
                state = sess.get("state")
                if isinstance(state, str):
                    with self._lock:
                        stale_startup = self._cold_start_s is not None and state.lower() in (
                            "",
                            "starting",
                            "pending",
                            "creating",
                        )
                        if not stale_startup:
                            self._last_state = state
                    if not stale_startup:
                        metrics[f"{self._prefix}/state_active"] = 1 if state == "active" else 0
                served = sess.get("servedRevision")
                if isinstance(served, str) and served:
                    with self._lock:
                        self._last_served_revision = served
        except Exception as exc:  # noqa: BLE001
            _log.debug("wandb monitor: get_session skipped for %s: %s", self._session_uid, exc)

        scrubbed_usage = _scrub_value(dict(usage))
        with self._lock:
            self._last_usage = {
                k: usage[k] for k, _ in _USAGE_NUMERIC_FIELDS
                if isinstance(usage.get(k), (int, float)) and not isinstance(usage[k], bool)
            }
            if isinstance(usage.get("final"), bool):
                self._last_usage["final"] = usage["final"]
            self._usage_time = self._clock()

        if metrics:
            self._safe_log(metrics, step=step)
        return scrubbed_usage

    def log_inference(
        self,
        *,
        dt_s: float,
        prompt_tokens: int,
        completion_tokens: int,
        batch_size: int = 1,
        step: Optional[int] = None,
        tag: Optional[str] = None,
    ) -> None:
        """Buffer inference metrics. The legacy step argument is ignored."""
        sub = f"{self._prefix}/inference/{tag}" if tag else f"{self._prefix}/inference"
        tok_per_s = (completion_tokens / dt_s) if dt_s > 0 else 0.0
        self._safe_log(
            {
                f"{sub}/latency_s": round(float(dt_s), 4),
                f"{sub}/prompt_tokens": int(prompt_tokens),
                f"{sub}/completion_tokens": int(completion_tokens),
                f"{sub}/batch_size": int(batch_size),
                f"{sub}/tok_per_s": round(tok_per_s, 2),
            },
            step=step,
        )

    def start(self) -> "WandbSessionMonitor":
        """Start the background usage polling thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._poll_loop,
                name=f"basilica-wandb-{self._session_uid[:8]}",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self, *, log_summary: bool = True) -> None:
        """Stop the background poller and optionally write final W&B summary."""
        self._stop_event.set()
        thread = None
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=min(5.0, self._poll_interval_s + 1.0))
        with self._writer:
            linked = self._linked
            try:
                if log_summary:
                    self._write_final_summary(self._run)
            finally:
                if linked is not None:
                    self._linked = None
                    self._run = None
                    try:
                        linked.finish()
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("linked rollout finish failed: %s", exc)

    def log_final_summary(self, usage: Optional[Mapping[str, Any]] = None) -> None:
        """Write scrubbed final usage and startup phase breakdown to ``run.summary``."""
        with self._writer:
            self._write_final_summary(self._run, usage=usage)

    def _write_final_summary(
        self, run: Any, usage: Optional[Mapping[str, Any]] = None
    ) -> None:
        summary = getattr(run, "summary", None)
        if summary is None:
            return
        with self._lock:
            phases = dict(self._phase_durations_s)
            cold_start = self._cold_start_s
            last_usage = _scrub_value(dict(usage)) if usage is not None else self._last_usage
            last_state = self._last_state
            served_rev = self._last_served_revision

        try:
            summary[f"{self._prefix}/session_uid"] = self._session_uid
            if cold_start is not None:
                summary[f"{self._prefix}/cold_start_s"] = cold_start
            for phase, secs in phases.items():
                summary[f"{self._prefix}/startup/{phase}_s"] = secs
            if last_state:
                summary[f"{self._prefix}/final_state"] = last_state
            if served_rev:
                summary[f"{self._prefix}/served_revision"] = served_rev
            if isinstance(last_usage, Mapping):
                for k, v in _usage_to_metrics(last_usage, self._prefix).items():
                    summary[k] = v
                if "final" in last_usage:
                    summary[f"{self._prefix}/usage_final"] = bool(last_usage["final"])
        except Exception as exc:  # noqa: BLE001
            _log.warning("wandb monitor: writing summary failed: %s", exc)

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self._poll_interval_s):
            self.log_usage()

    def _safe_log(self, metrics: Mapping[str, Any], *, step: Optional[int] = None) -> None:
        cleaned = _scrub_value(dict(metrics))
        if not cleaned:
            return
        with self._writer:
            cleaned[f"{self._prefix}/elapsed_s"] = round(self._clock() - self._started_at, 3)
            with self._lock:
                self._snapshot.update(cleaned)
            if self._linked is not None:
                try:
                    self._linked.log(cleaned)
                except Exception as exc:  # noqa: BLE001
                    _log.warning("linked rollout logging failed: %s", exc)


    def __enter__(self) -> "WandbSessionMonitor":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop(log_summary=True)
