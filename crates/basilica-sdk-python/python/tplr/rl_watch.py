"""A local page that shows BYOT runs live or replayed (``tplr.rl.watch``).

    >>> import tplr
    >>> page = tplr.rl.watch("my-policy", metrics="~/byot/metrics.jsonl", steps=100)
    BYOT run page for my-policy: http://127.0.0.1:8765/
    >>> page.stop()

Without a policy, ``tplr.rl.watch()`` lists the account's sessions
instead: which are running now (and on which GPUs), and the deleted ones with
when they were deleted. The same page is ``python -m tplr.rl_watch``.

The page is served on 127.0.0.1 from this process: one HTML page and a JSON
endpoint (``/api/state``) that the page polls every 5 s. A background thread
refreshes that state by reading each run's source incrementally and by
READ-ONLY calls to the API through ``client``. Nothing is ever created,
changed or deleted.

A run is a generic record (``byot.run/1``), whatever wrote it:

- ``rows``: the trainer's metrics lines. Each has a ``step``, an optional
  ``kind`` (none for the step row; ``pipeline``, ``publish``, ``eval``,
  ``aime``, ``gen`` or anything else) and an optional ``t`` (epoch seconds).
  Rows are stored per (kind, step) (and per ``set`` for rows that have
  one), so a pipeline row never overwrites the step row's reward. Rows of
  kind ``event`` are a stream: every one is kept.
- ``events``: timed facts with a ``phase`` from a fixed vocabulary (rented,
  box_up, trainer_start, session_create, replica, session_ready,
  anchor_active, eval_start, exit, ...), a ``quality`` (``exact``, written
  at the moment; ``derived``, computed from exact values; ``inferred``, a
  bound from arithmetic over untimed lines) and a ``source``.
- ``cost_items`` and ``meta`` (planned steps, eval, K3 sync and anchor
  cadences, config).

``watch(policy, metrics=...)`` builds that record from the metrics file, the
optional ``events.jsonl`` and ``notes.md`` next to it, and the API. A
``runs=`` list takes any number of sources (an object with ``read()``
returning the record), overlaid on every chart; a launcher's own adapter is one.

What the page computes from the record: the billed start (the first rental,
else the trainer start, a session's creation, the first step's start, or
when the page first saw the run, in that order; it only ever moves
earlier), the phases before step 1, the end state (running, finished,
failed, stopped, lost) with its reason, each step's waterfall and class,
outliers with the component that explains them, the whole-run time budget,
evals, cost items with their rate sources, the ETA with evals and drained
steps, notices, the startup timeline of every session and replica, and an
explorer of every numeric field.

The page and the JSON carry no session URL or token, no API key and no
bucket credentials, and every payload is scrubbed of token-like strings as
a last line of defence. A snapshot export (``/snapshot.html``,
``--export``) is self-contained and further removes IP addresses, host
names, key fingerprints, bucket names and keys, local paths and full uids.

Importing this module is cheap and loads nothing from the compiled core;
the API client is built on the first :func:`watch` call that needs one.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Iterable, Optional, Union
from tplr._env import getenv

SCHEMA = "byot.run/1"
POLL_S = 5.0
#: Newest revisions queried per poll.
MAX_REVISIONS = 16
MAX_EVENTS = 60
#: Metrics rows kept for the legacy rows list (the newest).
MAX_ROWS = 5000
#: Rows kept per run in the store; older ones are dropped from the charts but counted.
MAX_STORE_ROWS = 20000
#: Clock tolerance for sums across machines (D20).
CLOCK_TOL_S = 30.0
#: A pipelined step whose trainer waited this long for generation (batch wait plus register hold) is gen-bound.
GEN_BOUND_S = 5.0
#: A step whose components leave more than this unexplained is flagged.
RESIDUAL_FLAG_S = 10.0
#: A rental that ran longer than this and reports a total of 0 gets a warning (R12).
ZERO_BOUND_S = 300.0
#: Default teardown when no past one is known (D11).
TEARDOWN_S = 120.0
#: The silence bound for "lost": max(3 x p90 step time, this).
LOST_MIN_S = 1800.0
#: Rental API listing period.
RENTALS_EVERY_S = 60.0
#: Rental history (billed totals) period while a run goes; once more after it ends.
HISTORY_EVERY_S = 300.0

# Environment values that must never appear on the page, even inside an
# error message.
_SECRET_ENV = (
    "TPLR_API_TOKEN",
    "TPLR_API_KEY",
    "TPLR_STAGING_API_KEY",
    "BASILICA_API_TOKEN",
    "BASILICA_API_KEY",
    "BASILICA_STAGING_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "BYOT_ACCESS_KEY_ID",
    "BYOT_SECRET_ACCESS_KEY",
    "BYOT_RO_ACCESS_KEY_ID",
    "BYOT_RO_SECRET_ACCESS_KEY",
)

#: Event phases the page knows (anything else is kept as a note).
PHASES = (
    "requested", "preflight", "rent_try", "rent_fail", "rented", "rental_info", "rental_stop", "box_up",
    "install", "trainer_start", "model_loaded", "session_create", "session_state", "replica", "condition",
    "session_ready", "anchor_publish", "anchor_uploaded", "anchor_active", "reanchor", "eval_start", "eval_end",
    "step_start", "step_end", "reconnect", "note", "error", "exit", "finished", "cleanup", "rental_stopped",
    "launcher_exit", "interrupted", "setup", "config",
)
QUALITIES = ("exact", "derived", "inferred", "first seen", "provisional")

MetricsSource = Union[str, "os.PathLike[str]", Callable[[], Union[str, bytes]]]


class _Scrubber:
    """Last line of defence: nothing secret-looking leaves the process."""

    PATTERNS = [
        (
            re.compile(
                r"([?&](?:token|access_token|api_key|key|sig|signature"
                r"|X-Amz-[A-Za-z-]+)=)[^&\s\"'\\]+",
                re.I,
            ),
            r"\1[redacted]",
        ),
        (re.compile(r"(Bearer\s+)[^\s\"'\\]+", re.I), r"\1[redacted]"),
        (re.compile(r"basilica_[A-Za-z0-9_\-]{8,}"), "[redacted]"),
        (re.compile(r"tplr_[A-Za-z0-9_\-]{32,}"), "[redacted]"),
    ]

    def __init__(self, secrets: Iterable[str] = ()):
        self.secrets = sorted(
            {s for s in secrets if s and len(s) >= 6}, key=len, reverse=True
        )

    def text(self, s: str) -> str:
        for secret in self.secrets:
            s = s.replace(secret, "[redacted]")
        for rx, rep in self.PATTERNS:
            s = rx.sub(rep, s)
        return s


class ShareRedactor:
    """The export's extra pass (D17): what the loopback page may show but a
    file passed to teammates must not. ``extra`` names more strings to
    remove (box host names, bucket names); policy names are kept."""

    _UUID = re.compile(r"\b([0-9a-f]{8})-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
    PATTERNS = [
        (re.compile(r"\bs3://[^\s\"'\\<>]+"), "s3://[bucket]"),
        (re.compile(r"\bSHA256:[A-Za-z0-9+/=]{20,}"), "SHA256:[fingerprint]"),
        (re.compile(r"\b[\w.-]+@(?:\d{1,3}\.){3}\d{1,3}\b"), "[user]@[ip]"),
        (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[ip]"),
        (re.compile(r"\b(?:[0-9a-f]{1,4}:){4,7}[0-9a-f]{1,4}\b", re.I), "[ip]"),
        (re.compile(r"(?:/Users|/home|/private|/var/folders|/root)/[^\s\"'\\<>:,;)]+"), "[path]"),
        (re.compile(r"\b[A-Za-z]:\\\\Users\\\\[^\s\"'<>]+"), "[path]"),
        (re.compile(r"\bbyot-[a-z0-9-]+/[^\s\"'\\<>]+"), "[object key]"),
        (re.compile(r"\bhost\s*:\s*\S+"), "host : [host]"),
    ]

    def __init__(self, extra: Iterable[str] = ()):
        self.extra = sorted({s for s in extra if s and len(s) >= 3}, key=len, reverse=True)

    def text(self, s: str) -> str:
        for x in self.extra:
            s = s.replace(x, "[redacted]")
        for rx, rep in self.PATTERNS:
            s = rx.sub(rep, s)
        return self._UUID.sub(lambda m: m.group(1) + "-xxxx", s)


# -- metrics -------------------------------------------------------------------


def _num(v: Any) -> Optional[float]:
    """A finite number, else None (bools, NaN and strings are not numbers)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def _str(v: Any) -> Optional[str]:
    return v if isinstance(v, str) else None


#: Revision kinds logged on primary step rows by byot_grpo.py (not auxiliary row kinds).
STEP_ROW_KINDS = frozenset({"patch", "anchor", "re-anchor", "base"})


def _kind(r: dict) -> Optional[str]:
    k = r.get("kind")
    if not isinstance(k, str) or not k or k in STEP_ROW_KINDS:
        return None
    return k


#: Kinds that are a stream, not one row per step.
APPEND_KINDS = frozenset({"event"})


def row_key(r: dict) -> tuple:
    """Where a row lives in the store: (kind, step, set). The step row has
    kind None; ``set`` separates rows such as AIME 2024 and 2025 of one step."""
    sub = r.get("set")
    return (_kind(r), int(r["step"]), sub if isinstance(sub, str) else None)


class RunStore:
    """Rows per (kind, step[, set]); within one key the last line wins and
    rewrites are counted. Rows of kind ``event`` are kept in order, all of
    them. A line that is not a JSON object with a numeric ``step`` is
    counted as bad (an event row may carry ``t`` instead of a step)."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.rows: dict = {}
        self.rewrites: dict = {}
        self.events: list = []
        self.bad = 0
        self.lines = 0
        self.dropped = 0

    def add(self, r: Any) -> None:
        self.lines += 1
        if not isinstance(r, dict):
            self.bad += 1
            return
        kind = _kind(r)
        if kind in APPEND_KINDS:
            if _num(r.get("t")) is None and _num(r.get("step")) is None:
                self.bad += 1
                return
            self.events.append(r)
            return
        if _num(r.get("step")) is None:
            self.bad += 1
            return
        key = row_key(r)
        if key in self.rows:
            self.rewrites[key] = self.rewrites.get(key, 0) + 1
            del self.rows[key]  # re-insert: file order of the last write
        self.rows[key] = r
        if len(self.rows) > MAX_STORE_ROWS:
            oldest = next(iter(self.rows))
            del self.rows[oldest]
            self.dropped += 1

    def add_line(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            r = json.loads(line)
        except ValueError:
            self.lines += 1
            self.bad += 1
            return
        self.add(r)

    def by_kind(self, kind: Optional[str]) -> dict:
        """step to row for one kind (the first set's row when a kind has sets)."""
        out: dict = {}
        for (k, s, _sub), r in self.rows.items():
            if k == kind and s not in out:
                out[s] = r
        return out

    def kinds(self) -> list:
        return sorted({k for (k, _s, _x) in self.rows}, key=lambda k: (k is not None, k or ""))

    def rewritten_steps(self) -> dict:
        return {f"{k or 'step'}/{s}" + (f"/{x}" if x else ""): n for (k, s, x), n in self.rewrites.items()}

    def snapshot(self) -> tuple:
        """What IncrementalEqualsFull compares: the rows, the events and the counts."""
        return (dict(self.rows), list(self.events), dict(self.rewrites), self.bad)


class LineFeed:
    """Incremental reader of a growing JSON-lines body (R2). ``source`` is a
    path or a callable returning the whole body. Only complete lines are
    consumed; a last line without a newline waits for the next poll. A body
    shorter than what was consumed, or whose consumed part changed, is read
    again from the start and the store rebuilt (F3)."""

    def __init__(self, source: Optional[MetricsSource], store: Optional[RunStore] = None):
        self.store = store if store is not None else RunStore()
        if source is None or callable(source):
            self.path, self.fetch = None, source
        else:
            self.path, self.fetch = os.path.expanduser(os.fspath(source)), None
        self.off = 0
        self._digest = hashlib.sha1()
        self._head = b""
        self._last = b""
        self.resets = 0
        self.error: Optional[str] = None
        self.changed_at: Optional[float] = None
        self.exists = False

    @property
    def source(self) -> str:
        if self.path:
            return f"file {self.path}"
        return "callable" if self.fetch else "none"

    def _rebuild(self) -> None:
        self.store.reset()
        self.off = 0
        self._digest = hashlib.sha1()
        self._head = b""
        self._last = b""
        self.resets += 1

    def _consume(self, data: bytes) -> bool:
        cut = data.rfind(b"\n")
        if cut < 0:
            return False
        done = data[: cut + 1]
        for line in done.decode("utf-8", "replace").split("\n"):
            self.store.add_line(line)
        self.off += len(done)
        self._digest.update(done)
        if len(self._head) < 4096:
            self._head = (self._head + done)[:4096]
        # The consumed part's fingerprint (model finding 1): its head and the line ending at the offset.
        prev_cut = done.rfind(b"\n", 0, len(done) - 1)
        self._last = done[prev_cut + 1:][-4096:]
        self.changed_at = time.time()
        return True

    def poll(self) -> bool:
        """Read what is new; True when the store changed."""
        self.error = None
        try:
            if self.path:
                try:
                    size = os.path.getsize(self.path)
                except FileNotFoundError:
                    self.exists = False
                    self.error = "metrics file not there yet"
                    return False
                self.exists = True
                with open(self.path, "rb") as f:
                    head = f.read(len(self._head))
                    reset = size < self.off or head != self._head
                    if not reset and self._last:
                        f.seek(self.off - len(self._last))
                        reset = f.read(len(self._last)) != self._last
                    if reset:
                        self._rebuild()
                    f.seek(self.off)
                    data = f.read()
                return self._consume(data) or reset
            if self.fetch:
                raw = self.fetch()
                body = raw.encode() if isinstance(raw, str) else (raw or b"")
                self.exists = True
                reset = len(body) < self.off or hashlib.sha1(body[: self.off]).digest() != self._digest.digest()
                if reset:
                    self._rebuild()
                return self._consume(body[self.off:]) or reset
        except Exception as e:  # noqa: BLE001 - shown on the page, never fatal
            self.error = f"{type(e).__name__}: {e}"
        return False


def slim_row(r: dict, sibling: Optional[dict] = None) -> dict:
    """One step row, cut down to the fields the legacy charts draw. A
    ``pipeline`` or ``publish`` row of the same step (``sibling``) supplies
    the time and the step times the step row lacks."""
    halves = r.get("reward_halves")
    halves = (
        [_num(x) for x in halves[:2]]
        if isinstance(halves, list) and len(halves) >= 2
        else None
    )
    p = sibling or {}
    return {
        "step": int(r["step"]),
        "reward": _num(r.get("reward")),
        "lag": _num(r.get("lag")),
        "lag2": _num(r.get("lag2")),
        "served": _str(r.get("served")),
        "served2": _str(r.get("served2")),
        "halves": halves,
        "sync": bool(r.get("sync")),
        "activeWait": _num(r.get("active_wait")) if _num(r.get("active_wait")) is not None else _num(p.get("active_s")),
        "kind": _str(r.get("kind")),
        "skipped": bool(r.get("skipped")),
        "genS": _num(r.get("gen_s")),
        "trainS": _num(r.get("train_s")),
        "pubS": _num(r.get("pub_s")) if _num(r.get("pub_s")) is not None else _num(p.get("publish_s")),
        "t": _num(r.get("t")) if _num(r.get("t")) is not None else _num(p.get("t")),
        # Trainer-sampler logprob gap and its k3 estimate, when logged.
        "gap": _num(r.get("gap")),
        "k3": _num(r.get("k3")),
    }


#: Minimum plausible Unix epoch timestamp (2020-01-01). Trainers such as
#: byot_grpo.py log relative elapsed seconds in ``t`` (e.g. 983.3); ignoring
#: values below this threshold prevents 1970-01-01 / 57-year elapsed bugs.
_EPOCH_MIN = 1_577_836_800.0


def _epoch(v: Any) -> Optional[float]:
    n = _num(v)
    return n if n is not None and n >= _EPOCH_MIN else None


def _timing_rows(store: RunStore) -> dict:
    out = store.by_kind("publish")
    out.update(store.by_kind("pipeline"))
    for s, r in store.by_kind(None).items():
        if s in out:
            continue
        wait = _num(r.get("wait_batch_s"))
        if wait is None:
            wait = _num(r.get("gen_s"))
        train = _num(r.get("train_s"))
        gather = _num(r.get("gather_s"))
        pub = _num(r.get("publish_s"))
        if pub is None:
            pub = _num(r.get("pub_s"))
        hold = _num(r.get("hold_s"))
        act = _num(r.get("active_s"))
        if act is None:
            act = _num(r.get("active_wait"))
        total = _num(r.get("total_s"))
        if total is None:
            total = _num(r.get("step_s"))
        parts_vals = [v for v in (wait, train, gather, pub, act) if v is not None]
        if total is None and parts_vals:
            total = sum(parts_vals)
        if total is None and not parts_vals:
            continue
        k = _str(r.get("kind")) or ""
        out[s] = {
            "step": s,
            "t": _epoch(r.get("t")),
            "t_start": _epoch(r.get("t_start")),
            "wait_batch_s": wait,
            "train_s": train,
            "gather_s": gather,
            "publish_s": pub,
            "hold_s": hold,
            "active_s": act,
            "total_s": total,
            "anchor": True if k in ("anchor", "re-anchor") else (False if k == "patch" else None),
            "publish_kind": k or None,
            "pipelined": (not bool(r.get("sync"))) if "sync" in r else True,
        }
    return out


def legacy_rows(store: RunStore) -> list:
    steps, timing = store.by_kind(None), _timing_rows(store)
    return [slim_row(steps[s], timing.get(s)) for s in sorted(steps)][-MAX_ROWS:]


def parse_metrics(text: str) -> tuple:
    """Parse a metrics.jsonl body into ``(rows, bad_lines)``: the step rows
    (rows with a kind are not step rows; a pipeline row of the same step
    supplies its time), sorted by step; a step written twice keeps its last
    line. A line that is not a JSON object with a numeric ``step`` is
    counted in ``bad_lines`` and skipped, which covers the partial last line
    of a file the trainer is still writing."""
    store = RunStore()
    for line in text.splitlines():
        store.add_line(line)
    return legacy_rows(store), store.bad


class _Metrics:
    """The trainer's metrics: a local file, or a callable returning the
    file's body (for a file that lives elsewhere, a bucket for example).
    Read incrementally."""

    def __init__(self, source: Optional[MetricsSource]):
        self.feed = LineFeed(source)
        self.path, self.fetch = self.feed.path, self.feed.fetch

    @property
    def source(self) -> str:
        return self.feed.source

    @property
    def store(self) -> RunStore:
        return self.feed.store

    def read(self) -> dict:
        out = {"source": self.source, "rows": [], "badLines": 0, "error": None}
        if not (self.path or self.fetch):
            return out
        self.feed.poll()
        out["error"] = self.feed.error
        out["rows"] = legacy_rows(self.feed.store)
        out["badLines"] = self.feed.store.bad
        return out


_NOTE = re.compile(r"^\s*(\d{4}-\d\d-\d\d)[ T](\d\d:\d\d)(Z?)\s+(.+?)\s*$")


def parse_notes(text: str) -> list:
    """``notes.md``: one note per line, ``YYYY-MM-DD HH:MM[Z] text``; a time
    without Z is the local time of this machine."""
    out = []
    for line in (text or "").splitlines():
        m = _NOTE.match(line)
        if not m:
            continue
        stamp = f"{m.group(1)} {m.group(2)}"
        try:
            st = time.strptime(stamp, "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        t = _timegm(st) if m.group(3) else time.mktime(st)
        out.append({"t": float(t), "phase": "note", "text": m.group(4), "source": "notes", "quality": "exact"})
    return out


def _timegm(st) -> float:
    import calendar  # noqa: PLC0415

    return float(calendar.timegm(st))


class MetricsRun:
    """The SDK's own run source: a metrics file (or callable), the optional
    ``events.jsonl`` (a launcher's events, one JSON object per line with
    ``t`` and ``phase``) and ``notes.md`` (manual notes), by default next to
    the metrics file. ``read()`` returns the ``byot.run/1`` record."""

    def __init__(self, metrics: Optional[MetricsSource], events: Optional[MetricsSource] = None,
                 notes: Optional[str] = None, meta: Optional[dict] = None, label: Optional[str] = None):
        self.metrics = LineFeed(metrics)
        here = os.path.dirname(self.metrics.path) if self.metrics.path else None
        if events is None and here:
            events = os.path.join(here, "events.jsonl")
        self.events = LineFeed(events, EventStore()) if events is not None else None
        self.notes = notes if notes is not None else (os.path.join(here, "notes.md") if here else None)
        self.meta = dict(meta or {})
        self.label = label

    def read(self) -> dict:
        self.metrics.poll()
        events: list = []  # the metrics' own event rows are in the store; analyze_run adds them
        sources = [_feed_info("metrics", self.metrics)]
        if self.events is not None:
            self.events.poll()
            if self.events.exists:
                events.extend({"source": "launcher", **r} for r in self.events.store.events)
                sources.append(_feed_info("events", self.events))
        notes = []
        if self.notes and os.path.exists(os.path.expanduser(self.notes)):
            try:
                with open(os.path.expanduser(self.notes), encoding="utf-8") as f:
                    notes = parse_notes(f.read())
                sources.append({"name": "notes", "kind": "file", "where": self.notes, "error": None})
            except OSError as e:
                sources.append({"name": "notes", "kind": "file", "where": self.notes, "error": str(e)})
        return {"schema": SCHEMA, "store": self.metrics.store, "events": events + notes,
                "cost_items": [], "meta": dict(self.meta), "sources": sources}


class EventStore(RunStore):
    """An events file: every JSON object with a numeric ``t`` is an event."""

    def add(self, r: Any) -> None:
        self.lines += 1
        if not isinstance(r, dict) or _num(r.get("t")) is None:
            self.bad += 1
            return
        self.events.append(r)


def _feed_info(name: str, feed: LineFeed) -> dict:
    return {"name": name, "kind": "file" if feed.path else "callable", "where": feed.source,
            "error": feed.error, "changedAt": feed.changed_at, "badLines": feed.store.bad,
            "resets": feed.resets, "rewrites": feed.store.rewritten_steps(), "lines": feed.store.lines}


# -- analysis ------------------------------------------------------------------

_EVENT_FIELDS = (
    "session", "key", "pod", "status", "prev", "gpu", "provider", "driver", "type", "reason", "message",
    "cleared", "replicas", "gpus_per_replica", "created_by", "wait_s", "polls", "poll_s", "revision",
    "publish_s", "publish_n", "code", "error", "cause", "rental", "region", "rate", "rate_source",
    "hourly_cost", "created_at", "stopped_at", "hours", "cost", "why", "after_s", "attempt", "note", "deleted",
    "left", "set", "upload_s", "active_s", "load_s", "model", "world", "cheapest", "state", "step", "level",
    "t_lo", "t_hi", "policy", "label", "cheapest_rate", "steps", "fields", "flags",
)
_BAD_PHASES = ("error", "rent_fail")
_POLICY_GONE = re.compile(r"rl policy not found|policy\b[^\n]{0,80}\bnot found", re.I)


def _short_list(v: Any) -> Any:
    if isinstance(v, list):
        return [x for x in v[:20] if isinstance(x, (str, int, float, bool)) or x is None]
    if isinstance(v, dict):  # setup fields, config flags: one level of scalars
        return {str(k)[:64]: (x if isinstance(x, (str, int, float, bool)) or x is None else str(x)[:200])
                for k, x in list(v.items())[:80]}
    return v if isinstance(v, (str, int, float, bool)) or v is None else str(v)[:200]


def norm_event(e: dict, source: str = "trainer") -> Optional[dict]:
    """An event in the page's shape, or None (no time)."""
    t = _num(e.get("t"))
    if t is None:
        return None
    phase = e.get("phase") if e.get("phase") in PHASES else "note"
    out = {k: _short_list(e[k]) for k in _EVENT_FIELDS if k in e}
    out.update(
        t=float(t), phase=phase,
        text=str(e.get("text") or e.get("phase") or "event")[:400],
        source=str(e.get("source") or source),
        quality=e.get("quality") if e.get("quality") in QUALITIES else "exact",
    )
    if "level" not in out:
        out["level"] = "bad" if phase in _BAD_PHASES else "info"
    return out


def percentile(xs: list, q: float) -> Optional[float]:
    """Linear interpolation between closest ranks (numpy's default)."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def _median(xs: list) -> Optional[float]:
    return percentile(xs, 0.5)


#: Evidence of a run, highest priority first (D5): the billed start, then fallbacks.
START_ORDER = ("rented", "trainer_start", "session_create", "first_step", "first_seen")
_START_LABEL = {
    "rented": "rental created",
    "trainer_start": "trainer started",
    "session_create": "session created",
    "first_step": "first row's start (its time minus its duration)",
    "first_seen": "first seen by this page",
}
#: Launcher phases before money flows: never the start, never evidence against it (D19).
_PRE_BILLING = ("requested", "preflight", "rent_try")


def start_evidence(events: list, store: RunStore, api_created: Iterable[float] = ()) -> list:
    """Every (time, kind, quality) that shows the run existed, for R3."""
    out = []
    rented = [e["t"] for e in events if e["phase"] == "rented"]
    first_rented = min(rented) if rented else None
    for e in events:
        if e["phase"] in _PRE_BILLING or e["source"] == "notes":
            continue
        if first_rented is not None and e["source"] == "launcher" and e["t"] < first_rented:
            continue  # the launcher's lines before its first rental: nothing bills yet (D19)
        kind = e["phase"] if e["phase"] in ("rented", "trainer_start", "session_create") else "other"
        out.append((e["t"], kind, e["quality"]))
    for t in api_created:
        out.append((float(t), "session_create", "exact"))
    timing = _timing_rows(store)
    for s, p in timing.items():
        t, total = _epoch(p.get("t")), _num(p.get("total_s"))
        if t is not None and total is not None:
            out.append((t - total, "first_step", "derived"))
        elif t is not None:
            out.append((t, "first_step", "exact"))
    for (k, _s, _x), r in store.rows.items():
        t = _epoch(r.get("t"))
        if t is not None and k not in ("pipeline", "publish"):
            if k == "eval" and _num(r.get("eval_s")) is not None:
                out.append((t - r["eval_s"], "first_step", "derived"))
            else:
                out.append((t, "first_step", "exact"))
    return out


def compute_start(evidence: list, prev: Optional[dict], first_seen: float) -> dict:
    """The run's start (R3): the earliest time of the highest-priority kind
    present, and never later than any evidence or than the previous start."""
    if evidence:
        # The earliest evidence; among evidence at that time, the highest-priority kind names it (model
        # finding 2). With a rental, that is the rental: nothing of the run precedes it.
        t = min(et for et, _k, _q in evidence)
        at = [(k, q) for et, k, q in evidence if et == t]
        rank = {k: i for i, k in enumerate(START_ORDER + ("other",))}
        src, quality = min(at, key=lambda kq: rank.get(kq[0], 99))
        if src == "other":
            src = "first_step"
    else:
        t, src, quality = first_seen, "first_seen", "first seen"
    # Never later among evidence (StartMonotone); a first-sight start is provisional and gives way to evidence.
    if prev and prev.get("t") is not None and prev["t"] <= t and (prev.get("source") != "first_seen" or not evidence):
        return dict(prev)
    return {"t": t, "source": src, "label": _START_LABEL[src], "quality": quality}


TERMINAL = ("exit", "finished", "cleanup", "rental_stopped", "interrupted", "launcher_exit")


def classify_exit(events: list, done: int, planned: Optional[int]) -> Optional[dict]:
    """The end state from terminal evidence (R5), or None while running."""
    term = [e for e in events if e["phase"] in TERMINAL]
    if not term:
        return None
    t = max(e["t"] for e in term)
    exits = [e for e in events if e["phase"] == "exit"]
    first_err = next((e for e in sorted(exits, key=lambda e: e["t"]) if e.get("error") or (e.get("code") not in (0, None))), None)
    gone = next((e for e in exits if e.get("cause") == "policy_deleted"), None) or next(
        (e for e in exits if _POLICY_GONE.search(str(e.get("error") or e.get("reason") or ""))), None)
    if gone is not None:
        why = str(gone.get("error") or gone.get("reason") or "").strip()
        return {"state": "stopped", "t": t, "by": "operator",
                "reason": "stopped by operator: the policy was deleted outside the trainer"
                          + (f" ({why[:200]})" if why else ""),
                "quality": "exact"}
    if any(e["phase"] == "interrupted" for e in term):
        return {"state": "stopped", "t": t, "by": "operator", "reason": "stopped by the operator (Ctrl-C or SIGTERM)",
                "quality": "exact"}
    if first_err is not None:
        why = first_err.get("error") or first_err.get("reason") or f"exit code {first_err.get('code')}"
        return {"state": "failed", "t": t, "reason": str(why)[:300], "quality": "exact"}
    if any(e["phase"] == "finished" for e in term) or any(e.get("code") == 0 for e in exits):
        return {"state": "finished", "t": t, "reason": "the trainer exited 0", "quality": "exact"}
    if planned and done >= planned:
        return {"state": "finished", "t": t, "reason": "all planned steps done", "quality": "derived"}
    return {"state": "stopped", "t": t, "reason": "the rental stopped or the run cleaned up before its planned steps; "
                                                 "no exit line seen", "quality": "derived"}


def step_class(step: int, p: dict, first: int, anchor_every: Optional[int], publish_n: Optional[int]) -> str:
    """first, re-anchor, drained or pipelined (D8). A row's anchor flag
    decides; for older rows the publish count since the root does
    (``anchor_every`` publishes per anchor)."""
    if p.get("anchor") is True or p.get("publish_kind") == "re-anchor":
        return "re-anchor"
    if p.get("anchor") is None and anchor_every and publish_n and publish_n > 1 \
            and (publish_n - 1) % anchor_every == 0:
        return "re-anchor"
    if step == first:
        return "first"
    if p.get("pipelined") is False:
        return "drained"
    return "pipelined"


COMPONENTS = ("wait_batch_s", "train_s", "gather_s", "publish_s", "hold_s", "active_s")


def analyze_steps(store: RunStore, meta: dict) -> dict:
    """Waterfall, class, bound, outliers per step (R7, R8)."""
    timing, steps, evals = _timing_rows(store), store.by_kind(None), store.by_kind("eval")
    anchor_every = meta.get("anchor_every")
    order = sorted(timing)
    first = order[0] if order else None
    out, n = [], 0
    for s in order:
        p = timing[s]
        n = int(p["publish_n"]) if _num(p.get("publish_n")) is not None else n + 1
        cls = step_class(s, p, first, anchor_every, n)
        comp = {k: _num(p.get(k)) for k in COMPONENTS}
        total = _num(p.get("total_s"))
        hold = comp["hold_s"] or 0.0
        parts = {
            "wait": comp["wait_batch_s"] or 0.0,
            "train": comp["train_s"] or 0.0,
            "gather": comp["gather_s"] or 0.0,
            "publish": max(0.0, (comp["publish_s"] or 0.0) - hold),
            "hold": hold,
            "active": comp["active_s"] or 0.0,
        }
        resid = None if total is None else total - sum(parts.values())
        pipelined = p.get("pipelined")
        if cls in ("first", "drained") or pipelined is False:
            bound = "drained"
        else:
            bound = "gen-bound" if (comp["wait_batch_s"] or 0.0) + hold > GEN_BOUND_S else "train-bound"
        t = _num(p.get("t"))
        t_start = _num(p.get("t_start"))
        if t_start is None and t is not None and total is not None:
            t_start = t - total
        tags = []
        if (s - 1) in evals and s > 1:
            tags.append("after-eval")
        if resid is not None and abs(resid) > RESIDUAL_FLAG_S:
            tags.append("residual")
        row = steps.get(s, {})
        if row.get("nonfinite") or row.get("skipped"):
            tags.append("non-finite")
        if row.get("gate_skipped_update"):
            tags.append("gate skip")
        prof = {k: _num(p.get(k)) for k in ("fwdbwd_s", "opt_s", "encode_s", "upload_s", "register_s",
                                               "other_publish_s")}
        out.append({
            "step": s, "cls": cls, "bound": bound, "total": total, "parts": parts, "resid": resid,
            "nextGen": _num(p.get("next_gen_s")), "overlap": _num(p.get("overlap_s")), "t": t, "tStart": t_start,
            "tags": tags, "publishN": n, "profile": {k: v for k, v in prof.items() if v is not None} or None,
        })
    classes: dict = {}
    for cls in ("first", "drained", "pipelined", "re-anchor", "after-eval"):
        members = [x for x in out if (x["cls"] == cls if cls != "after-eval" else "after-eval" in x["tags"])]
        tot = [x["total"] for x in members if x["total"] is not None]
        if tot:
            classes[cls] = {"n": len(tot), "p10": percentile(tot, 0.1), "p50": percentile(tot, 0.5),
                            "p90": percentile(tot, 0.9), "max": max(tot),
                            "steps": [x["step"] for x in members]}
    # Outliers (D8): above 1.5 x the class median or the median plus 3 x MAD, named by the component with
    # the largest excess. A re-anchor is explained by itself: compared with the class it would have had.
    med_parts: dict = {}
    for cls in ("first", "drained", "pipelined"):
        members = [x for x in out if x["cls"] == cls]
        med_parts[cls] = {k: _median([x["parts"][k] for x in members]) for k in ("wait", "train", "gather",
                                                                                  "publish", "hold", "active")}
    for x in out:
        cls = x["cls"]
        base = cls
        if cls == "re-anchor":
            p = timing[x["step"]]
            base = "drained" if p.get("pipelined") is False else "pipelined"
        st = classes.get(base)
        if not st or x["total"] is None or st["n"] < 3:
            continue
        tot = [y["total"] for y in out if y["cls"] == base and y["total"] is not None]
        med = st["p50"]
        mad = _median([abs(v - med) for v in tot]) or 0.0
        if cls != "re-anchor" and not (x["total"] > 1.5 * med or x["total"] > med + 3 * mad):
            continue
        mp = med_parts.get(base) or {}
        excess = sorted(((x["parts"][k] - (mp.get(k) or 0.0), k) for k in x["parts"]), reverse=True)
        named = [f"{k} +{v:.0f} s" for v, k in excess[:2] if v > RESIDUAL_FLAG_S]
        x["outlier"] = {
            "excess": x["total"] - med, "vs": base, "explained": cls == "re-anchor",
            "text": f"step {x['step']}: " + (", ".join(named) or f"+{x['total'] - med:.0f} s")
                    + (f" over the {base} median; re-anchor" if cls == "re-anchor" else f" over the {base} median"),
        }
    return {"steps": out, "classes": classes}


def _eval_series(store: RunStore) -> dict:
    ev = store.by_kind("eval")
    rows = []
    base = None
    for s in sorted(ev):
        r = ev[s]
        acc = _num(r.get("accuracy"))
        if acc is None:
            acc = _num(r.get("reward"))
        if base is None and acc is not None:
            base = acc
        rows.append({"step": s, "accuracy": acc, "delta": None if acc is None or base is None else acc - base,
                     "mean_len": _num(r.get("mean_len")), "cut": _num(r.get("cut")),
                     "no_answer": _num(r.get("no_answer")), "eval_s": _num(r.get("eval_s")), "t": _num(r.get("t")),
                     "problems": _num(r.get("problems"))})
    aime = []
    for (k, s, sub), r in sorted(store.rows.items(), key=lambda kv: (kv[0][1], kv[0][2] or "")):
        if k == "aime":
            aime.append({"step": s, "set": sub, "mean_acc": _num(r.get("mean_acc")), "pass_n": _num(r.get("pass_n")),
                         "n": _num(r.get("n")), "t": _num(r.get("t"))})
    return {"evals": rows, "aime": aime}


def phases_before_step1(events: list, steps: list, evals: list) -> list:
    """The bars of the timeline before step 1 (R4), in time order, with the
    gaps between them as "unaccounted"."""
    by = {}
    for e in sorted(events, key=lambda e: e["t"]):
        by.setdefault(e["phase"], []).append(e)
    step1 = steps[0]["tStart"] if steps else None
    bars = []

    def bar(name, a, b, quality, note=""):
        if a is not None and b is not None and b >= a:
            bars.append({"name": name, "t0": a, "t1": b, "quality": quality, "note": note})

    def q(*es):
        qs = [e["quality"] for e in es if e]
        return "inferred" if "inferred" in qs else "derived" if "derived" in qs else "exact"

    rented = by.get("rented", [])
    up = by.get("box_up", [])
    tries = by.get("rent_try", []) + rented
    if tries and (up or rented):
        last_rented = rented[-1] if rented else None
        end = last_rented["t"] if last_rented else None
        fails = [e for e in by.get("rent_fail", []) if end is None or e["t"] <= end + 1]
        note = "; ".join(e["text"] for e in fails)[:300]
        start = min(e["t"] for e in tries)
        bar("rent" + (f" ({len(fails)} offering(s) failed)" if fails else ""), start, end, q(*tries), note)
    if rented and up:
        bar("box boot", rented[-1]["t"], up[0]["t"], q(rented[-1], up[0]))
    inst = by.get("install", [])
    lstart = [e for e in by.get("trainer_start", []) if e["source"] == "launcher"]
    tstart = [e for e in by.get("trainer_start", []) if e["source"] != "launcher"]
    if inst:
        b = (lstart or tstart)
        bar("install", inst[0]["t"], b[0]["t"] if b else None, q(inst[0], b[0] if b else None))
    loaded = by.get("model_loaded", [])
    t0 = (tstart or lstart)
    if t0 and loaded:
        bar("trainer start, model fetch and load", t0[0]["t"], loaded[0]["t"], q(t0[0], loaded[0]),
            loaded[0].get("note", ""))
    ready = {e.get("session"): e for e in by.get("session_ready", [])}
    rank = {"exact": 0, "derived": 1, "provisional": 2, "inferred": 3}
    creates: dict = {}
    for c in by.get("session_create", []):  # one bar per session: its best-quality create
        o = creates.get(c.get("session"))
        if o is None or rank.get(c["quality"], 3) < rank.get(o["quality"], 3):
            creates[c.get("session")] = c
    for c in creates.values():
        r = ready.get(c.get("session"))
        label = c.get("gpu") or ""
        name = f"session {str(c.get('session') or '')[:8]}" + (f" ({label})" if label else "") + " create to ready"
        bar(name, c["t"], r["t"] if r else None, q(c, r), (r or {}).get("note", "") or c.get("note", ""))
    pub, act = by.get("anchor_publish", []), by.get("anchor_active", [])
    if pub and act:
        bar("anchor publish to Active", pub[0]["t"], act[0]["t"], q(pub[0], act[0]), act[0].get("note", ""))
    e0 = next((e for e in evals if e["step"] == 0 and e["t"] is not None and e["eval_s"] is not None), None)
    if e0:
        bar("eval step-0000", e0["t"] - e0["eval_s"], e0["t"], "exact", "eval row: t and eval_s")
    if steps and steps[0]["parts"]["wait"] and step1 is not None:
        bar("batch 1 generation (part of step 1)", step1, step1 + steps[0]["parts"]["wait"], "derived",
            "inside step 1: its wait for the batch")
    bars.sort(key=lambda b: (b["t0"], b["t1"]))
    out, cursor = [], None
    for b in bars:
        if cursor is not None and b["t0"] - cursor > CLOCK_TOL_S and not b["name"].startswith("batch 1"):
            out.append({"name": "unaccounted", "t0": cursor, "t1": b["t0"], "quality": "derived", "note": ""})
        out.append(b)
        if not b["name"].startswith("batch 1"):
            cursor = b["t1"] if cursor is None else max(cursor, b["t1"])
    if cursor is not None and step1 is not None and step1 - cursor > CLOCK_TOL_S:
        out.append({"name": "unaccounted", "t0": cursor, "t1": step1, "quality": "derived", "note": ""})
    return out


def startup_timeline(events: list) -> list:
    """Per session and replica, what happened between create and ready
    (user addition 4): replica status segments, conditions, time to the
    first replica placed or ready, to all ready, and the slowest replica."""
    sessions: dict = {}
    for e in sorted(events, key=lambda e: e["t"]):
        uid = e.get("session")
        if not uid or e["phase"] not in ("session_create", "session_state", "replica", "condition", "session_ready"):
            continue
        s = sessions.setdefault(uid, {"session": uid, "short": str(uid)[:8], "key": e.get("key"), "gpu": None,
                                      "created": None, "ready": None, "states": [], "replicas": {}, "conditions": [],
                                      "quality": "exact", "pollS": None, "wanted": None})
        if e.get("poll_s") is not None:
            s["pollS"] = e["poll_s"]
        if e["quality"] != "exact":
            s["quality"] = e["quality"]
        if e["phase"] == "session_create":
            rank = {"exact": 0, "derived": 1, "provisional": 2, "inferred": 3}
            q, cq = rank.get(e["quality"], 3), rank.get(s.get("created_q"), 9)
            if s["created"] is None or q < cq or (q == cq and e["t"] < s["created"]):
                s["created"], s["created_q"] = e["t"], e["quality"]
            s["gpu"] = e.get("gpu") or s["gpu"]
            s["wanted"] = e.get("replicas")
            s["key"] = e.get("key") or s["key"]
        elif e["phase"] == "session_state":
            s["states"].append({"t": e["t"], "state": e.get("state")})
            if e.get("state") in ("active", "ready") and s["ready"] is None:
                s["ready"] = e["t"]
        elif e["phase"] == "session_ready":
            s["ready"] = e["t"] if s["ready"] is None else min(s["ready"], e["t"])
        elif e["phase"] == "condition":
            s["conditions"].append({"t": e["t"], "type": e.get("type"), "reason": e.get("reason"),
                                    "cleared": bool(e.get("cleared")), "message": e.get("message")})
        elif e["phase"] == "replica" and e.get("pod"):
            r = s["replicas"].setdefault(e["pod"], {"pod": e["pod"], "seen": e["t"], "statuses": [], "gpu": None,
                                                    "provider": None})
            if not r["statuses"] or r["statuses"][-1]["status"] != e.get("status"):
                r["statuses"].append({"t": e["t"], "status": e.get("status")})
            r["gpu"] = e.get("gpu") or r["gpu"]
            r["provider"] = e.get("provider") or r["provider"]
    out = []
    for s in sessions.values():
        if s["created"] is None:  # model finding 6: until the create event arrives, the earliest seen
            seen = [x["t"] for r in s["replicas"].values() for x in r["statuses"]] + [x["t"] for x in s["states"]]
            if seen:
                s["created"], s["quality"] = min(seen), "provisional"
        created = s["created"]
        reps = []
        for r in s["replicas"].values():
            st = r["statuses"]
            # StartupOrdered: nothing of a replica precedes its session's create.
            if created is not None:
                for x in st:
                    x["t"] = max(x["t"], created)
            placed = next((x["t"] for x in st if x["status"] not in ("listed", "pending", "gone", None)), None)
            ready = next((x["t"] for x in st if str(x["status"]).lower() in ("ready", "running", "active")), None)
            segs = []
            for i, x in enumerate(st):
                end = st[i + 1]["t"] if i + 1 < len(st) else (s["ready"] if x["status"] != "gone" else x["t"])
                segs.append({"status": x["status"], "t0": x["t"], "t1": end})
            reps.append({"pod": r["pod"], "short": _pod_short(r["pod"]), "gpu": r["gpu"], "provider": r["provider"],
                         "placed": placed, "ready": ready, "segments": segs})
        per_ready = [r["ready"] for r in reps if r["ready"] is not None]
        placed_ts = [r["placed"] for r in reps if r["placed"] is not None]
        all_ready = s["ready"] if s["ready"] is not None else (max(per_ready) if per_ready and
                                                               len(per_ready) == len(reps) else None)
        if all_ready is not None and per_ready:
            all_ready = max(all_ready, max(per_ready))
        first = min(per_ready) if per_ready else None
        first_kind = "ready" if per_ready else "placed" if placed_ts else None
        if first is None and placed_ts:
            first = min(placed_ts)
        if first is not None and all_ready is not None:
            first = min(first, all_ready)
        slow = None
        if per_ready:
            r = max(reps, key=lambda r: r["ready"] or -1)
            slow = {"pod": r["pod"], "short": r["short"], "by": "ready", "t": r["ready"]}
        elif placed_ts:
            r = max((r for r in reps if r["placed"] is not None), key=lambda r: r["placed"])
            slow = {"pod": r["pod"], "short": r["short"], "by": "placed", "t": r["placed"]}
        rel = (lambda t: None if t is None or created is None else t - created)
        out.append({
            "session": s["session"], "short": s["short"], "key": s["key"], "gpu": s["gpu"], "created": created,
            "ready": all_ready, "quality": s["quality"], "pollS": s["pollS"], "wanted": s["wanted"],
            "replicas": sorted(reps, key=lambda r: (r["placed"] is None, r["placed"] or 0, r["pod"])),
            "conditions": s["conditions"], "states": s["states"],
            "toFirst": rel(first), "firstKind": first_kind, "toAll": rel(all_ready),
            "slowest": None if slow is None else {**slow, "s": rel(slow["t"])},
        })
    out.sort(key=lambda s: (s["created"] is None, s["created"] or 0))
    return out


def _pod_short(pod: str) -> str:
    m = re.search(r"([0-9a-z]{4,6})$", pod or "")
    return m.group(1) if m else (pod or "")[-6:]


def run_budget(start: Optional[float], end_t: Optional[float], now: float, steps: list, evals: list,
               before: list) -> dict:
    """Where the wall clock went (R9): before step 1 (by phase), steps (by
    component), evals between steps, other gaps, the tail after the last
    row, and what is left unaccounted. The parts never exceed the elapsed
    time plus the clock tolerance (BudgetWithinElapsed)."""
    if start is None:
        return {"parts": [], "elapsed": None}
    stop = end_t if end_t is not None else now
    elapsed = max(0.0, stop - start)
    timed = [x for x in steps if x["t"] is not None and x["total"] is not None]
    parts = []
    first = timed[0]["tStart"] if timed else None
    if first is not None:
        parts.append({"name": "before step 1", "s": max(0.0, min(first, stop) - start),
                      "by": [{"name": b["name"], "s": b["t1"] - b["t0"], "quality": b["quality"]}
                             for b in before if b["name"] != "unaccounted" and not b["name"].startswith("batch 1")]})
    comp = {k: 0.0 for k in ("wait", "train", "gather", "publish", "hold", "active", "residual")}
    for x in timed:
        for k, v in x["parts"].items():
            comp[k] += v
        comp["residual"] += max(0.0, x["resid"] or 0.0)
    if timed:
        parts.append({"name": "steps", "s": sum(x["total"] for x in timed),
                      "by": [{"name": k, "s": v} for k, v in comp.items()]})
    ev_at = {e["step"]: e for e in evals}
    ev_s = gap_s = 0.0
    for a, b in zip(timed, timed[1:]):
        gap = max(0.0, b["tStart"] - a["t"])
        e = ev_at.get(a["step"])
        if e and e["eval_s"]:
            take = min(gap, e["eval_s"])
            ev_s += take
            gap -= take
        gap_s += gap
    if timed:
        parts.append({"name": "evals between steps", "s": ev_s})
        parts.append({"name": "gaps between steps", "s": gap_s})
        parts.append({"name": "tail after the last row" if end_t is not None else "current step so far",
                      "s": max(0.0, stop - timed[-1]["t"])})
    used = sum(p["s"] for p in parts)
    if used > elapsed + CLOCK_TOL_S:
        # Overlapping clocks: scale the parts into the elapsed time and say so.
        f = elapsed / used if used else 0.0
        for p in parts:
            p["s"] *= f
        over = used - elapsed
        used = elapsed
    else:
        over = 0.0
    parts.append({"name": "unaccounted", "s": max(0.0, elapsed - used)})
    return {"parts": parts, "elapsed": elapsed, "overlapS": over}


# -- cost ----------------------------------------------------------------------


def parse_gpu_hourly(v: Any) -> dict:
    """``--gpu-hourly``: one price for every GPU type (``2.5``), or per type
    (``A100=1.29,H100=2.49``, or a dict). ``*`` is the default type."""
    if v is None:
        return {}
    if isinstance(v, dict):
        items = v.items()
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        items = [("*", v)]
    else:
        items = []
        for part in str(v).split(","):
            if not part.strip():
                continue
            k, _, x = part.partition("=")
            items.append(("*", k) if not _ else (k.strip(), x))
    out = {}
    for k, x in items:
        try:
            f = float(x)
        except (TypeError, ValueError):
            raise ValueError(f"gpu_hourly={v!r}: a price in USD per GPU-hour, above 0") from None
        if not (0 < f < float("inf")):
            raise ValueError(f"gpu_hourly={v!r}: a price in USD per GPU-hour, above 0")
        out[str(k).upper() if k != "*" else "*"] = f
    return out


def _gpu_key(gpu: Optional[str]) -> Optional[str]:
    if not gpu:
        return None
    g = re.sub(r"^NVIDIA[- ]", "", str(gpu)).upper()
    for k in ("H200", "H100", "B200", "A100", "L40S", "A10G", "L4", "A6000"):
        if k in g:
            return k
    return g


_QUALITY_ORDER = {"exact": 0, "estimate": 1, "partial": 2}


def _iso(v: Any) -> Optional[float]:
    if _num(v) is not None:
        return float(v)
    if not isinstance(v, str) or not v:
        return None
    s = v.strip().replace("Z", "+00:00")
    try:
        from datetime import datetime  # noqa: PLC0415

        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


_HISTORY_KEYS = ("rental_id", "name", "cloud_type", "provider", "gpu_count", "hourly_rate", "started_at", "stopped_at",
                 "duration_seconds", "total_cost", "status")


def history_rows(raw: Any) -> list:
    """Rows of ``GET /rentals/history`` (or the SDK's own call), cut down to the cost fields."""
    if isinstance(raw, dict):
        raw = raw.get("rentals") or []
    out = []
    for r in raw or []:
        if not isinstance(r, dict):
            r = {k: getattr(r, k, None) for k in _HISTORY_KEYS}
        out.append({k: r.get(k) for k in _HISTORY_KEYS if k in r})
    return out


def history_index(rows: Iterable[dict]) -> dict:
    """``name:<rental name>`` and ``uid:<session uid>`` (a session's rental_id is ``rental-<uid>``) to its newest row."""
    out: dict = {}
    for r in rows or []:
        keys = []
        if r.get("name"):
            keys.append(f"name:{r['name']}")
        rid = str(r.get("rental_id") or "")
        if rid.startswith("rental-") and re.fullmatch(r"[0-9a-f-]{36}", rid[7:]):
            keys.append(f"uid:{rid[7:]}")
        for k in keys:
            if k not in out or str(r.get("started_at") or "") > str(out[k].get("started_at") or ""):
                out[k] = r
    return out


def _hist(row: Optional[dict]) -> Optional[dict]:
    if not row:
        return None
    try:
        billed = float(row.get("total_cost")) if row.get("total_cost") not in (None, "") else None
    except (TypeError, ValueError):
        billed = None
    status = str(row.get("status") or "")
    try:
        rate = float(row.get("hourly_rate"))
        rate = rate if rate == rate and 0 < rate < float("inf") else None
    except (TypeError, ValueError):
        rate = None
    return {"rate": rate, "billed": billed, "start": _iso(row.get("started_at")), "stop": _iso(row.get("stopped_at")),
            "status": status, "insufficient": "insufficient" in status.lower()}


def http_rental_history(base_url: str, api_key: str, limit: int = 1000, timeout: float = 30.0) -> Callable[[], list]:
    """A reader of ``GET /rentals/history`` (finished rentals and sessions with what billing took). The
    Python SDK has no call for it yet; this is one GET with the API key, nothing else."""
    import urllib.request  # noqa: PLC0415

    def fetch() -> list:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/rentals/history?limit={int(limit)}", method="GET",
                                     headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return history_rows(json.loads(r.read() or b"{}"))
    return fetch


class CostBook:
    """Cost items with unique keys (R11, R12), kept across polls so an exact
    amount is never replaced by an estimate (ExactNotReplaced): the item's
    headline, its billed amount and an exact incurred amount are each sticky."""

    def __init__(self):
        self.seen: dict = {}

    def settle(self, items: list) -> list:
        out = []
        for it in items:
            it = dict(it)
            prev = self.seen.get(it["key"])
            if prev is not None:
                if prev.get("billed") is not None and it.get("billed") is None:
                    it.update({k: prev.get(k) for k in ("billed", "billed_source", "billing")})
                if prev.get("incurred_quality") == "exact" and it.get("incurred_quality") != "exact":
                    it.update({k: prev.get(k) for k in ("incurred", "incurred_source", "incurred_quality")})
                _headline(it)
                if prev.get("quality") == "exact" and prev.get("amount") is not None and it.get("quality") != "exact":
                    it.update({k: prev.get(k) for k in ("amount", "amount_source", "quality")})
                    it["note"] = (it.get("note") or "") + " (kept: the exact amount seen earlier)"
            self.seen[it["key"]] = it
            out.append(it)
        return out


def _headline(it: dict) -> None:
    """The item's amount: what billing took when known (exact), else what it incurred (rate x runtime)."""
    if "billed" not in it and "incurred" not in it:
        return
    if it.get("billed") is not None:
        it.update(amount=it["billed"], amount_source=it.get("billed_source"), quality="exact")
    elif it.get("incurred") is not None:
        it.update(amount=it["incurred"], amount_source=it.get("incurred_source"),
                  quality=it.get("incurred_quality") or "estimate")
    else:
        it.update(amount=None, amount_source=None, quality="partial")


def _unbilled(item: dict, h: Optional[dict], stop: Optional[float], rate: Optional[float], what: str,
              warnings: list) -> None:
    """R32: billing gave up for lack of credits while the thing kept running: that window was never billed."""
    if not h or not h["insufficient"] or h["stop"] is None or stop is None or stop - h["stop"] <= CLOCK_TOL_S:
        return
    hours = (stop - h["stop"]) / 3600
    amount = rate * hours if rate is not None else None
    item["unbilled"] = {"t0": h["stop"], "t1": stop, "hours": hours, "amount": amount}
    t = lambda x: time.strftime("%m-%d %H:%M:%SZ", time.gmtime(x))  # noqa: E731
    warnings.append(f"{what}: billing stopped at {t(h['stop'])} ({h['status']}) but it ran until {t(stop)}: "
                    f"{hours:.2f} h never billed" + (f" (about ${amount:,.2f} at ${rate:g}/h)" if amount is not None
                                                     else ""))


def rental_items(events: list, rentals_api: dict, end_t: Optional[float], now: float,
                 history: Optional[dict] = None) -> tuple:
    """One item per rental the run's events name (D9, R29, R32): billed (the rental history's total, or the
    live listing's accumulated cost while it runs, or a reported stop total) and incurred (the rental's
    own rate x its runtime), and the warnings."""
    history = history or {}
    by: dict = {}
    order = []
    cheapest = None
    box = None
    for e in sorted(events, key=lambda e: e["t"]):
        if e["phase"] == "box_up" and e.get("rental"):
            box = e["rental"]
        if e["phase"] == "rental_stopped" and not e.get("rental") and box:
            e = {**e, "rental": box}  # the box's own self-stop names no rental: it is the box that went up
        name = e.get("rental")
        if _num(e.get("cheapest_rate")) is not None:
            cheapest = (float(e["cheapest_rate"]), e)
        elif e["phase"] == "rent_try" and e.get("cheapest") and _num(e.get("rate")) is not None:
            cheapest = (e["rate"], e)
        if not name:
            continue
        if name not in by:
            by[name] = {"events": [], "name": name}
            order.append(name)
        by[name]["events"].append(e)
    items, warnings = [], []
    up_rentals = {e.get("rental") for e in events if e["phase"] == "box_up"}
    for name in order:
        evs = by[name]["events"]
        ph: dict = {}
        for e in evs:
            ph.setdefault(e["phase"], []).append(e)
        h = _hist(history.get(f"name:{name}"))
        if "rented" not in ph and name not in rentals_api and h is None:
            continue
        api = rentals_api.get(name) or {}
        created = _iso(api.get("created_at")) or (ph["rented"][0]["t"] if "rented" in ph else None) or (h or {}).get("start")
        info = (ph.get("rental_info") or [{}])[-1]
        launcher_rented = [e for e in ph.get("rented", []) if e.get("source") != "rental history"]
        rate, rate_src = None, None
        if h and h["rate"]:
            rate, rate_src = h["rate"], "rental history (the billed rate)"
        elif _num(api.get("hourly_cost")) is not None:
            rate, rate_src = float(api["hourly_cost"]), "rental API"
        elif _num(info.get("hourly_cost")) is not None:
            rate, rate_src = float(info["hourly_cost"]), "rental API (launcher log)"
        elif launcher_rented and _num(launcher_rented[-1].get("rate")) is not None:
            rate, rate_src = float(launcher_rented[-1]["rate"]), "rented offering"
        elif cheapest is not None:
            rate, rate_src = float(cheapest[0]), "cheapest offering at rent time (the rented offering's rate was not logged)"
        failed = "rent_fail" in ph
        stop_e = (ph.get("rental_stopped") or ph.get("rental_stop") or ph.get("rent_fail") or [None])[-1]
        stopped = _iso(api.get("stopped_at"))
        if stopped is None and stop_e is not None:
            stopped = stop_e["t"]
        if stopped is None and h and h["stop"] is not None and not h["insufficient"]:
            stopped = h["stop"]
        running = stopped is None and not failed and end_t is None
        if stopped is None:
            stopped = end_t if end_t is not None else now
        hours, hours_src = None, "created to stopped"
        hrs_e = next((e for e in reversed(evs) if _num(e.get("hours")) is not None), None)
        if hrs_e is not None and not running:
            hours, hours_src = float(hrs_e["hours"]), "rental API duration (" + hrs_e["phase"].replace("_", " ") + ")"
        elif created is not None:
            hours = max(0.0, stopped - created) / 3600
            if running:
                hours_src = "created to now (running)"
        item = {"key": f"rental:{name}", "what": f"trainer rental {name}" + (" (failed try)" if failed else ""),
                "units": hours, "unit": "h", "units_source": hours_src, "rate": rate, "rate_source": rate_src,
                "start": created, "end": None if running else stopped, "running": running, "billed": None,
                "billed_source": None, "billing": None, "incurred": None, "incurred_source": None,
                "incurred_quality": None, "amount": None, "amount_source": None, "quality": "partial", "note": ""}
        if rate is not None and hours is not None:
            item.update(incurred=rate * hours, incurred_source="rate x runtime", incurred_quality="estimate")
        elif failed and hours is not None and hours * 3600 <= ZERO_BOUND_S:
            item.update(incurred=0.0, incurred_source="no cost reported for a failed try; assumed 0",
                        incurred_quality="estimate")
        stop_cost = next((float(e["cost"]) for e in reversed(evs) if _num(e.get("cost")) is not None), None)
        live = None
        try:
            live = float(api["accumulated_cost"]) if api.get("accumulated_cost") not in (None, "") else None
        except (TypeError, ValueError):
            live = None
        if h is not None and h["billed"] is not None:
            item.update(billed=h["billed"], billed_source=f"rental history ({h['status'] or 'billed'})",
                        billing={"t0": h["start"], "t1": h["stop"], "status": h["status"]})
        elif live is not None and live > 0:  # model finding 8: a live 0 is never billed (and never exact)
            item.update(billed=live, billed_source="rental API accumulated cost")
        elif stop_cost is not None and stop_cost > 0:
            item.update(billed=stop_cost, billed_source="the stop's reported total")
        # A reported 0 is exact only in the history of a stopped, short rental (above); here it stays unknown.
        if stop_cost == 0 and hours is not None and hours * 3600 > ZERO_BOUND_S:
            # R12, R30: a reported $0.00 for a long rental is a warning, never the amount.
            item["warning"] = "reported $0.00"
            warnings.append(f"the rental API reported $0.00 for {name} after {hours:.2f} h; "
                            + (f"the rental history shows ${item['billed']:,.2f} billed" if item["billed"] is not None
                               else "the page uses rate x hours instead"))
        _unbilled(item, h, stopped, rate, f"rental {name}", warnings)
        _headline(item)
        if failed and name in up_rentals:
            item["what"] = f"trainer rental {name}"
        items.append(item)
    return items, warnings


def session_items(sessions_api: list, startup: list, gpu_rates: dict, market: dict, end_t: Optional[float],
                  now: float, history: Optional[dict] = None, warnings: Optional[list] = None) -> list:
    """One item per rollout session (D10, R31): billed from the rental history (exact; the platform bills one
    replica per session, a known gap), incurred from the API's costUsd (exact, when the API sends one), else
    GPU-hours x a user rate per GPU type, else the market rate (both estimates), else unknown. GPU-hours from
    the API, else replicas x GPUs x hours from the run's events."""
    history = history or {}
    warnings = warnings if warnings is not None else []
    items = {}
    api_by = {s["uid"]: s for s in sessions_api}
    ev_by = {s["session"]: s for s in startup}
    for uid in list(api_by) + [u for u in ev_by if u not in api_by]:
        a = api_by.get(uid) or {}
        ev = ev_by.get(uid) or {}
        usage = a.get("usage") or {}
        gpu = _gpu_key(a.get("label") or ev.get("gpu"))
        gh = _num(usage.get("gpuHours"))
        gh_src = usage.get("gpuHoursSource") or "API usage (devices x wall clock)"
        start = _iso(a.get("createdAt")) or ev.get("created")
        stop = _iso(usage.get("deletedAt")) or a.get("goneAt") or end_t
        running = stop is None
        n = (ev.get("wanted") or 0) * (ev.get("gpusPerReplica") or 1)
        if gh is None and start is not None and n:
            gh = n * max(0.0, (stop if stop is not None else now) - start) / 3600
            gh_src = f"{n} GPUs x hours since create (estimate)"
        item = {"key": f"session:{uid}", "what": f"session {uid[:8]}" + (f" ({gpu})" if gpu else ""),
                "units": gh, "unit": "GPU h", "units_source": gh_src, "rate": None, "rate_source": None,
                "start": start, "end": None if running else stop, "running": running, "billed": None,
                "billed_source": None, "billing": None, "incurred": None, "incurred_source": None,
                "incurred_quality": None, "amount": None, "amount_source": None, "quality": "partial", "note": "",
                "gpu": gpu}
        h = _hist(history.get(f"uid:{uid}"))
        if h is not None and h["billed"] is not None:
            item.update(billed=h["billed"], billing={"t0": h["start"], "t1": h["stop"], "status": h["status"]},
                        billed_source=f"rental history ({h['status'] or 'billed'})",
                        note="platform billing counts one replica per session (billed as 1 GPU at "
                             f"${h['rate'] or 0:g}/h), so billed can be far below the GPU-hours")
        cost = _num(usage.get("costUsd"))
        if cost is not None and not usage.get("costEstimated"):
            item.update(incurred=cost, incurred_source="API costUsd", incurred_quality="exact")
        elif gh is not None:
            rate = gpu_rates.get(gpu or "") or gpu_rates.get("*")
            if rate is not None:
                item.update(rate=rate, rate_source="your rate (--gpu-hourly)", incurred=gh * rate,
                            incurred_source="GPU h x rate", incurred_quality="estimate")
            elif market.get(gpu or "") is not None:
                m = market[gpu]
                item.update(rate=m["rate"], rate_source=f"market rate at {m['at']}", incurred=gh * m["rate"],
                            incurred_source="GPU h x market rate", incurred_quality="estimate")
            elif item["billed"] is None:
                item["note"] = "no session rate (staging sets none); GPU-hours only"
        _unbilled(item, h, stop, (h or {}).get("rate"), f"session {uid[:8]} (in billing's own terms)", warnings)
        _headline(item)
        items[item["key"]] = item
    return list(items.values())


def cost_summary(items: list, warnings: list, done: int, tokens: Optional[float], evals_n: int,
                 eta_s: Optional[float]) -> dict:
    """Totals over distinct keys (CostNoDoubleCount): the headline (billed where known, else incurred), the
    billed total and the incurred total, each with its quality (CostQuality, R33)."""
    seen, uniq = set(), []
    for it in items:
        if it["key"] in seen:
            continue
        seen.add(it["key"])
        uniq.append(it)
    known = [it["amount"] for it in uniq if it["amount"] is not None]
    worst = "exact"
    for it in uniq:
        q = it["quality"] if it["amount"] is not None else "partial"
        if _QUALITY_ORDER[q] > _QUALITY_ORDER[worst]:
            worst = q
    total = sum(known) if known else None
    billed = [it["billed"] for it in uniq if it.get("billed") is not None]
    incurred = [it["incurred"] for it in uniq if it.get("incurred") is not None]
    unb = [dict(it["unbilled"], key=it["key"]) for it in uniq if it.get("unbilled")]
    if worst == "exact" and any(it.get("billed") is None for it in uniq):
        worst = "estimate"  # model finding 9: only billed amounts make the headline exact
    out = {"items": uniq, "total": total, "quality": worst if uniq else "partial", "warnings": warnings,
           "burnPerH": None,
           "billed": sum(billed) if billed else None,
           "billedQuality": "exact" if billed and len(billed) == len(uniq) else "partial",
           "incurred": sum(incurred) if incurred else None,
           "incurredQuality": ("partial" if len(incurred) < len(uniq) else
                               "exact" if all(it.get("incurred_quality") == "exact" for it in uniq) else "estimate"),
           "unbilled": unb,
           "unbilledAmount": sum(u["amount"] for u in unb if u.get("amount") is not None) if unb else None}
    if total is not None and done:
        out["perStep"] = total / done
        if tokens:
            out["perMTok"] = total / (tokens / 1e6)
    if total is not None and evals_n:
        out["perEval"] = total / evals_n
    return out


# -- ETA -----------------------------------------------------------------------


def eta(meta: dict, step_info: dict, evals: list, done: int, last_t: Optional[float], now: float,
        ended: bool) -> dict:
    """Remaining time (D11, R13): the remaining planned steps at their class
    medians (drained when k is a K3 sync step, re-anchor when its publish
    count reaches anchor_every, pipelined otherwise), the remaining evals at
    the median eval time, the current step's remaining time and the
    teardown, with a p10 to p90 band. Never below 0; 0 once ended; None
    without a planned step count."""
    planned = meta.get("planned_steps")
    if not planned:
        return {"s": None, "why": "no planned step count"}
    if ended:
        return {"s": 0.0, "lo": 0.0, "hi": 0.0, "stepsLeft": 0, "evalsLeft": 0}
    classes = step_info["classes"]
    prior = meta.get("eta_prior") or {}
    all_tot = [x["total"] for x in step_info["steps"] if x["total"] is not None]

    def stat(cls, q):
        c = classes.get(cls)
        if c and c["n"] >= 3:
            return c[q]
        if prior.get(cls) is not None:
            return float(prior[cls])
        if c:
            return c[q]
        return percentile(all_tot, {"p10": 0.1, "p50": 0.5, "p90": 0.9}[q])

    k3, ev_every, anchor_every = meta.get("k3_sync_every"), meta.get("eval_every"), meta.get("anchor_every")
    pub_n = step_info["steps"][-1]["publishN"] if step_info["steps"] else 0
    left = [k for k in range(done + 1, planned + 1)]
    est = {"p10": 0.0, "p50": 0.0, "p90": 0.0}
    counts: dict = {}
    for i, k in enumerate(left):
        n = pub_n + i + 1
        cls = ("re-anchor" if anchor_every and n > 1 and (n - 1) % anchor_every == 0 else
               "drained" if k3 and k % k3 == 0 else "pipelined")
        if k == 1:
            cls = "first"
        counts[cls] = counts.get(cls, 0) + 1
        for q in est:
            v = stat(cls, q) or 0.0
            if i == 0 and last_t is not None:
                v = max(0.0, v - max(0.0, now - last_t))
            est[q] += v
    last_eval = max([e["step"] for e in evals], default=-1)
    ev_left = [k for k in range(max(done, last_eval) + 1, planned + 1)
               if (ev_every and k % ev_every == 0) or k == planned] if ev_every else []
    ev_left = [k for k in ev_left if k > last_eval]
    ev_s = [e["eval_s"] for e in evals if e["eval_s"] is not None]
    ev_med = _median(ev_s) if ev_s else prior.get("eval")
    ev_lo, ev_hi = (percentile(ev_s, 0.1), percentile(ev_s, 0.9)) if ev_s else (ev_med, ev_med)
    teardown = meta.get("teardown_s") or TEARDOWN_S
    s = est["p50"] + len(ev_left) * (ev_med or 0.0) + (teardown if left or ev_left else 0.0)
    lo = est["p10"] + len(ev_left) * (ev_lo or 0.0) + (teardown if left or ev_left else 0.0)
    hi = est["p90"] + len(ev_left) * (ev_hi or 0.0) + (teardown if left or ev_left else 0.0)
    if not left and not ev_left:
        s = lo = hi = 0.0
    return {"s": max(0.0, s), "lo": max(0.0, min(lo, s)), "hi": max(s, hi), "stepsLeft": len(left),
            "byClass": counts, "evalsLeft": len(ev_left), "evalS": ev_med, "teardownS": teardown}


def progress(rows: list, total: Optional[int], seen: Optional[dict] = None) -> dict:
    """Latest step, the planned total, seconds per step and a simple ETA
    from the recent rate (the class-aware ETA is in each run's ``eta``).

    ``t`` is epoch seconds (a difference is all this uses), else when this
    page first saw each step (``seen``: step to epoch seconds)."""
    out = {"step": None, "total": total, "secPerStep": None, "etaS": None}
    if not rows:
        return out
    out["step"] = rows[-1]["step"]
    timed = [(r["step"], r["t"]) for r in rows if r.get("t") is not None]
    if len(timed) < 2 and seen:
        timed = [(r["step"], seen[r["step"]]) for r in rows if r["step"] in seen]
    timed = timed[-11:]
    if len(timed) >= 2:
        (s0, t0), (s1, t1) = timed[0], timed[-1]
        if s1 > s0 and t1 >= t0:
            out["secPerStep"] = (t1 - t0) / (s1 - s0)
    if total and out["secPerStep"] is not None:
        out["etaS"] = max(0, total - out["step"]) * out["secPerStep"]
    return out


# -- notices and explorer ------------------------------------------------------


def notices(events: list, step_info: dict, evals: list, end: Optional[dict], rewrites: dict,
            store: RunStore) -> list:
    """One feed, newest first (R15): events, anomalies, evals and the end;
    a repeated line within a minute is one line with a count."""
    feed = []
    for e in events:
        if e["phase"] in ("replica", "session_state") and e["source"] == "trainer":
            continue  # the startup timeline shows these
        feed.append({"t": e["t"], "text": e["text"], "level": e.get("level") or "info", "source": e["source"],
                     "quality": e["quality"], "phase": e["phase"]})
    for x in step_info["steps"]:
        t = x["t"]
        if t is None:
            continue
        if x["cls"] == "re-anchor":
            feed.append({"t": t, "text": f"step {x['step']} re-anchor ({x['total']:.0f} s)" if x["total"] else
                         f"step {x['step']} re-anchor", "level": "warn", "source": "metrics", "quality": "exact",
                         "phase": "reanchor"})
        o = x.get("outlier")
        if o and not o["explained"]:
            feed.append({"t": t, "text": o["text"], "level": "warn", "source": "metrics", "quality": "exact",
                         "phase": "note"})
        for tag in ("non-finite", "gate skip"):
            if tag in x["tags"]:
                feed.append({"t": t, "text": f"step {x['step']}: {tag}", "level": "warn", "source": "metrics",
                             "quality": "exact", "phase": "note"})
        if "residual" in x["tags"]:
            feed.append({"t": t, "text": f"step {x['step']}: {x['resid']:.0f} s not explained by its parts",
                         "level": "info", "source": "metrics", "quality": "exact", "phase": "note"})
    for e in evals:
        if e["t"] is None or e["accuracy"] is None:
            continue
        feed.append({"t": e["t"], "text": f"eval step {e['step']}: accuracy {e['accuracy']:.3f}"
                     + (f" ({e['delta']:+.3f} vs step 0)" if e["delta"] is not None and e["step"] else ""),
                     "level": "info", "source": "metrics", "quality": "exact", "phase": "eval_end"})
    for k, n in rewrites.items():
        feed.append({"t": None, "text": f"{k} written {n + 1} times (the last one is shown)", "level": "info",
                     "source": "metrics", "quality": "exact", "phase": "note"})
    if end:
        feed.append({"t": end["t"], "text": f"run {end['state']}: {end['reason']}",
                     "level": "bad" if end["state"] in ("failed", "lost") else "warn" if end["state"] == "stopped"
                     else "info", "source": "page", "quality": end.get("quality", "exact"), "phase": "exit"})
    feed.sort(key=lambda f: (f["t"] is None, f["t"] or 0))
    out: list = []
    for f in feed:
        norm = re.sub(r"\d+(\.\d+)?", "#", f["text"])[:160]
        last = out[-1] if out else None
        if (last and last["norm"] == norm and last["source"] == f["source"] and f["t"] is not None
                and last["t"] is not None and f["t"] - last["tLast"] <= 60):
            last["count"] += 1
            last["tLast"] = f["t"]
            continue
        out.append({**f, "norm": norm, "count": 1, "tLast": f["t"]})
    for o in out:
        o.pop("norm", None)
    return list(reversed(out))


def explorer_columns(store: RunStore) -> dict:
    """Every numeric field of every kind (R16), as columns per kind: steps,
    times and one list per tag (bools as 0/1, two-element arrays as
    ``field[0]`` and ``field[1]``)."""
    out: dict = {}
    timing = _timing_rows(store)
    for kind in store.kinds():
        rows = sorted(((s, x, r) for (k, s, x), r in store.rows.items() if k == kind), key=lambda v: (v[0], v[1] or ""))
        if kind == "gen":
            continue
        tags: dict = {}
        steps, times = [], []
        for i, (s, sub, r) in enumerate(rows):
            steps.append(s)
            t = _num(r.get("t"))
            if t is None and timing.get(s):
                t = _num(timing[s].get("t"))
            times.append(t)
            for k, v in r.items():
                if k in ("step", "t", "kind", "set"):
                    continue
                name = k if not sub else f"{sub}/{k}"
                if isinstance(v, bool):
                    vals = {name: 1.0 if v else 0.0}
                elif _num(v) is not None:
                    vals = {name: float(v)}
                elif isinstance(v, list) and len(v) == 2 and all(_num(x) is not None for x in v):
                    vals = {f"{name}[0]": float(v[0]), f"{name}[1]": float(v[1])}
                else:
                    continue
                for tag, val in vals.items():
                    col = tags.setdefault(tag, [None] * len(rows))
                    col[i] = val
        out[kind or "step"] = {"steps": steps, "t": times, "tags": tags}
    return out


_CONFIG_SKIP = {"step", "t", "kind", "served", "served2", "src", "revision", "sessions", "set", "nonfinite", "published",
                "gate_skipped_update", "sync", "pipelined", "skipped"}


def config_of(store: RunStore, meta: dict) -> dict:
    """Constant fields across the step rows, plus the source's config."""
    steps = store.by_kind(None)
    cfg: dict = {}
    if steps:
        rows = list(steps.values())
        for k, v in rows[0].items():
            if k in _CONFIG_SKIP or not isinstance(v, (str, int, float, bool)) or v is None:
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("seed",):
                continue
            if all(r.get(k) == v for r in rows):
                cfg[k] = v
    for k, v in (meta.get("config") or {}).items():
        if isinstance(v, (str, int, float, bool)):
            cfg[k] = v
    return cfg


def clock_skew(events: list) -> Optional[dict]:
    """The trainer's start on the box against the launcher's (D20): the box
    cannot start before the launcher asked it to."""
    la = [e for e in events if e["phase"] == "trainer_start" and e["source"] == "launcher" and e["quality"] == "exact"]
    tr = [e for e in events if e["phase"] == "trainer_start" and e["source"] == "trainer" and e["quality"] == "exact"]
    if not la or not tr:
        return None
    d = tr[0]["t"] - la[0]["t"]
    return {"s": d, "flag": d < -CLOCK_TOL_S, "text": f"box clock {d:+.0f} s against the laptop at the trainer start"}


# -- API state -----------------------------------------------------------------


def placed(replica: dict) -> bool:
    """Whether a replica is on a GPU node. A replica still waiting for one
    reports no GPU, driver or provider: those come from its node."""
    return any(replica.get(k) for k in ("gpu", "driver", "provider"))


def session_label(replicas: list, uid: str, labels: Optional[dict]) -> Optional[str]:
    """What the page calls a session: the GPUs its replicas report, else
    the caller's label for it (by uid or its first 8 characters)."""
    gpus = []
    for r in replicas:
        g = r.get("gpu")
        if isinstance(g, str) and g:
            g = re.sub(r"^NVIDIA[- ]", "", g)
            if g not in gpus:
                gpus.append(g)
    if gpus:
        return ", ".join(gpus)
    labels = labels or {}
    return labels.get(uid) or labels.get(short(uid))


def _sdk_version() -> Optional[str]:
    try:
        from importlib.metadata import version  # noqa: PLC0415

        return version("tplr-sdk")
    except Exception:  # noqa: BLE001 - a source checkout has no metadata
        return None


def rev_order(name: str) -> tuple:
    """Sort key for revision names: the trailing number, then the name."""
    m = re.search(r"(\d+)\s*$", name or "")
    return (int(m.group(1)) if m else -1, name or "")


def short(uid: str) -> str:
    return (uid or "")[:8]


def _scalars(d: Any) -> dict:
    if not isinstance(d, dict):
        return {}
    return {
        k: v
        for k, v in d.items()
        if isinstance(v, (str, int, float)) and not isinstance(v, bool)
    }


def _replica_status(r: dict) -> str:
    for k in ("state", "phase", "status"):
        if isinstance(r.get(k), str) and r[k]:
            return r[k]
    if r.get("ready") is True:
        return "ready"
    return "placed" if placed({"gpu": r.get("gpuProduct"), "driver": r.get("driver"),
                               "provider": r.get("provider")}) else "listed"


def slim_session(s: dict) -> dict:
    serving = s.get("serving") or {}
    probes = serving.get("probes") or {}
    return {
        "state": s.get("state"),
        "policy": s.get("policy"),
        "chainHead": s.get("chainHead"),
        "createdAt": s.get("createdAt"),
        "conditions": [
            {"type": c.get("type"), "reason": c.get("reason"), "message": c.get("message")}
            for c in (s.get("conditions") or [])
            if isinstance(c, dict)
        ],
        "replicas": [
            {
                "pod": r.get("pod"),
                "gpu": r.get("gpuProduct"),
                "driver": r.get("driver"),
                "provider": r.get("provider"),
                "placed": placed({"gpu": r.get("gpuProduct"), "driver": r.get("driver"),
                                  "provider": r.get("provider")}),
                "status": _replica_status(r),
            }
            for r in (s.get("replicas") or [])
            if isinstance(r, dict)
        ],
        "quantization": serving.get("quantization"),
        "logprobsMode": serving.get("logprobsMode"),
        "probesOn": probes.get("prefillDecode"),
        "engine": _scalars(s.get("engine")),
    }


_USAGE_KEYS = (
    "gpuHours",
    "costUsd",
    "promptTokens",
    "completionTokens",
    "samplingUtilization",
    "requests",
    "replicasReporting",
    "observedAt",
    "deletedAt",
    "final",
    "unaccountedReplicaSeconds",
    "effectiveCostPerMTok",
)


def slim_usage(u: dict) -> dict:
    return {k: u.get(k) for k in _USAGE_KEYS if k in u}


def slim_revision(r: dict) -> dict:
    p = r.get("probes") or {}
    cross = p.get("crossReplica") or {}
    return {
        "state": r.get("state"),
        "parent": r.get("parentRevision"),
        "submittedAt": r.get("submittedAt"),
        # Not in the API yet (#2618); shown as soon as it sends them.
        "loadingSince": r.get("loadingSince"),
        "activatedAt": r.get("activatedAt"),
        "rejectedAt": r.get("rejectedAt"),
        "rejectedReason": r.get("rejectedReason"),
        "probe": (
            {
                "status": p.get("status"),
                "k3Max": p.get("k3Max"),
                "cross": cross.get("status"),
                "crossK3Max": cross.get("k3Max"),
            }
            if p
            else None
        ),
    }


def _call(target: Any, name: str, *args, **kwargs):
    try:
        return ("ok", getattr(target, name)(*args, **kwargs))
    except KeyError:  # the SDK maps a 404 to KeyError
        return ("missing", None)
    except Exception as e:  # noqa: BLE001 - shown on the page
        return ("error", f"{type(e).__name__}: {e}")


class _Errors:
    """Error lines, the same text within 5 min counted rather than repeated (D15)."""

    def __init__(self):
        self.seen: dict = {}

    def lines(self, errors: list, now: float) -> list:
        out = []
        for e in errors:
            first, n = self.seen.get(e, (now, 0))
            if now - first > 300:
                first, n = now, 0
            self.seen[e] = (first, n + 1)
            out.append(e if n == 0 else f"{e} ({n + 1} times since {time.strftime('%H:%M', time.localtime(first))})")
        return out


class _RunApi:
    """One run's READ-ONLY view of the API: the policy, its sessions and
    their usage, the revisions it served. Optional SDK methods are detected
    once (D15): without ``list_usage`` (SDK 0.36.4) the sessions come from
    ``sessions=`` or the run's ``session_create`` events, usage per session,
    and one info line says so."""

    def __init__(self, rl: Any, pool: cf.ThreadPoolExecutor, policy: str, sessions: Iterable[str],
                 labels: Optional[dict], gpu_rates: dict, telemetry: Any = None):
        self.telemetry = telemetry
        self.rl, self.pool, self.policy = rl, pool, policy
        self.fixed_sessions = list(sessions)
        self.labels = dict(labels or {})
        self.gpu_rates = gpu_rates
        self.first_seen: dict = {}
        self.gone_seen: dict = {}
        self.rev_cache: dict = {}
        self.seen_revs: set = set()
        self.has_list_usage: Optional[bool] = None
        self.info: list = []
        self.prev_sessions: dict = {}
        self.api_events: list = []

    def _submit(self, name: str, *args, **kwargs):
        return self.pool.submit(_call, self.rl, name, *args, **kwargs)

    def _usage(self, uid: str) -> tuple:
        if self.telemetry is not None and uid == self.telemetry.session_uid:
            sample = self.telemetry.usage_snapshot()
            if sample:
                return "ok", sample
        return _call(self.rl, "session_usage", uid)

    def _detect(self) -> None:
        if self.has_list_usage is None:
            try:
                getattr(self.rl, "list_usage")
                self.has_list_usage = True
            except AttributeError:
                self.has_list_usage = False
                ver = _sdk_version()
                self.info.append(f"SDK {ver or 'this version'} has no rl.list_usage: sessions come from sessions= "
                                 "and the run's session_create events; usage is read per session")

    def _priced(self, usage: Optional[dict], label: Optional[str]) -> Optional[dict]:
        """``usage`` with ``costUsd`` estimated from the user's rate when the
        API sent none, marked ``costEstimated``. A cost from the API wins."""
        if not isinstance(usage, dict) or not self.gpu_rates:
            return usage
        rate = self.gpu_rates.get(_gpu_key(label) or "") or self.gpu_rates.get("*")
        hours = _num(usage.get("gpuHours"))
        if rate is None or _num(usage.get("costUsd")) is not None or hours is None:
            return usage
        return {**usage, "costUsd": hours * rate, "costEstimated": True}

    def poll(self, now: float, events: list) -> dict:
        self._detect()
        errors: list = []
        f_pol = self._submit("get_policy", self.policy)
        ledger: list = []
        if self.has_list_usage:
            st, ul = _call(self.rl, "list_usage", policy=self.policy)
            if st == "ok":
                ledger = [
                    x
                    for x in ((ul or {}).get("sessions") or [])
                    if isinstance(x, dict) and x.get("policy") in (None, self.policy)
                ]
            elif st == "error":
                errors.append(f"usage list: {ul}")
        uids = list(self.fixed_sessions)
        if not uids:  # newest first in the list; oldest first on the page
            uids = [x["sessionUid"] for x in reversed(ledger) if x.get("sessionUid")]
        for e in events:  # the run's own record of its sessions (SDK 0.36.4 has no list)
            u = e.get("session")
            if e["phase"] == "session_create" and isinstance(u, str) and u not in uids:
                uids.append(u)
        created = {x.get("sessionUid"): x.get("createdAt") for x in ledger}
        futs = {u: (self._submit("get_session", u), self.pool.submit(self._usage, u)) for u in uids}
        sessions = []
        for u in uids:
            self.first_seen.setdefault(u, now)
            (s_st, s), (u_st, us) = (f.result() for f in futs[u])
            row = {"uid": u, "short": short(u), "gone": False}
            if s_st == "ok":
                row.update(slim_session(s))
            elif s_st == "missing":
                row.update(state="deleted", gone=True)
                self.gone_seen.setdefault(u, now)
                row["goneAt"] = self.gone_seen[u]
            else:
                row.update(state="unknown")
                errors.append(f"session {short(u)}: {s}")
            if not isinstance(row.get("createdAt"), (int, float)):
                row["createdAt"] = created.get(u)
            row["label"] = session_label(row.get("replicas") or [], u, self.labels)
            if u_st == "ok":
                row["usage"] = slim_usage(us)
            else:
                ledger_u = next((x.get("usage") for x in ledger if x.get("sessionUid") == u), None)
                row["usage"] = slim_usage(ledger_u) if isinstance(ledger_u, dict) else None
                if u_st == "error":
                    errors.append(f"usage {short(u)}: {us}")
            row["usage"] = self._priced(row["usage"], row["label"])
            sessions.append(row)
        p_st, pol = f_pol.result()
        policy = None
        if p_st == "ok":
            policy = {
                "latestRevision": pol.get("latestRevision"),
                "totalRevisions": pol.get("totalRevisions"),
                "repo": (pol.get("baseModel") or {}).get("repo") or pol.get("repo"),
                "updateFormat": pol.get("updateFormat"),
            }
        elif p_st == "missing":
            policy = {"deleted": True}
        else:
            errors.append(f"policy: {pol}")
        self._observe(sessions, now)
        return {"sessions": sessions, "policyInfo": policy, "errors": errors, "uids": uids,
                "discovered": not self.fixed_sessions}

    def _observe(self, sessions: list, now: float) -> None:
        """The page's own startup record (user addition 4): replica and state
        transitions seen by this page's polls, as events of source "api"."""
        for s in sessions:
            uid = s["uid"]
            prev = self.prev_sessions.get(uid)
            base = {"session": uid, "source": "api", "quality": "exact", "poll_s": POLL_S}
            if prev is None or prev.get("state") != s.get("state"):
                self.api_events.append({**base, "t": now, "phase": "session_state", "state": s.get("state"),
                                        "prev": (prev or {}).get("state"),
                                        "text": f"session {short(uid)} is {s.get('state')}"})
                if s.get("state") == "active" and prev is not None:
                    self.api_events.append({**base, "t": now, "phase": "session_ready",
                                            "text": f"session {short(uid)} ready (seen by this page)"})
            pr = {r.get("pod"): r for r in (prev or {}).get("replicas", [])}
            for r in s.get("replicas") or []:
                p = pr.get(r.get("pod"))
                if p is None or p.get("status") != r.get("status"):
                    self.api_events.append({**base, "t": now, "phase": "replica", "pod": r.get("pod"),
                                            "status": r.get("status"), "prev": (p or {}).get("status"),
                                            "gpu": r.get("gpu"), "provider": r.get("provider"),
                                            "driver": r.get("driver"),
                                            "text": f"session {short(uid)} replica {r.get('pod')} {r.get('status')}"})
            self.prev_sessions[uid] = s
        if len(self.api_events) > 2000:
            self.api_events = self.api_events[-2000:]

    def revisions(self, rows: list, policy, sessions: list, errors: list) -> list:
        # There is no revision list (#2618): query the revisions the trainer
        # served, the policy head and each session's chain head.
        names = set()
        for r in rows[-40:]:
            names.update(x for x in (r["served"], r["served2"]) if x)
        if policy and policy.get("latestRevision"):
            names.add(policy["latestRevision"])
        names.update(s["chainHead"] for s in sessions if s.get("chainHead"))
        self.seen_revs.update(names)
        names = sorted(self.seen_revs, key=rev_order, reverse=True)[:MAX_REVISIONS]
        futs = {n: self._submit("get_revision", self.policy, n) for n in names if n not in self.rev_cache}
        out = []
        for n in names:
            if n in self.rev_cache:
                rv = dict(self.rev_cache[n])
            else:
                r_st, r = futs[n].result()
                if r_st == "ok":
                    rv = slim_revision(r)
                    if rv["state"] in ("Superseded", "Rejected"):
                        self.rev_cache[n] = rv
                elif r_st == "missing":
                    # Only the served window answers; an older one is a 404.
                    rv = {"state": "older"}
                    self.rev_cache[n] = rv
                else:
                    rv = {"state": "unknown"}
                    errors.append(f"revision {n}: {r}")
                rv = dict(rv)
            rv["revision"] = n
            rv["servedBy"] = [s["short"] for s in sessions if s.get("chainHead") == n]
            out.append(rv)
        return out


def replay_api(snapshots: list) -> dict:
    """The API view of a finished run from its recorded snapshots (R35): each session's LAST recorded row
    (ReplayEqualsLive), the last revisions and policy, and the sources the rows came from."""
    sessions: dict = {}
    revisions, policy, sources = [], None, []
    for snap in sorted((x for x in snapshots or [] if isinstance(x, dict)), key=lambda x: _num(x.get("t")) or 0):
        src = str(snap.get("source") or "recorded")
        if src not in sources:
            sources.append(src)
        for row in snap.get("sessions") or []:
            if isinstance(row, dict) and row.get("uid"):
                old = sessions.get(row["uid"], {})
                # The latest value of each field wins (a later source may carry fewer fields than an earlier one).
                usage = {**(old.get("usage") or {}), **(row.get("usage") or {})}
                sessions[row["uid"]] = {**old, **row, "usage": usage, "conditions": row.get("conditions") or
                                        old.get("conditions") or [], "recorded": {"t": snap.get("t"), "source": src}}
        if snap.get("revisions"):
            revisions = snap["revisions"]
        if snap.get("policyInfo") is not None:
            policy = snap["policyInfo"]
    return {"sessions": list(sessions.values()), "revisions": revisions, "policyInfo": policy, "sources": sources}


def setup_card(rec: dict, store: RunStore, meta: dict, events: list) -> list:
    """What was trained and on what (R34): the source's sections (each row with its value, quality and
    source), completed from the trainer's and launcher's setup and config events and the metrics rows.
    A value nothing shows is "unknown", never guessed."""
    sections: dict = {}
    order: list = []

    def put(sec, k, v, q, src, note=""):
        if sec not in sections:
            sections[sec] = {}
            order.append(sec)
        if k not in sections[sec] or sections[sec][k]["v"] in (None, "unknown"):
            sections[sec][k] = {"k": k, "v": "unknown" if v in (None, "") else v, "q": q if v not in (None, "") else
                                "unknown", "src": src, "note": note}

    for sec in rec.get("setup") or []:
        for row in sec.get("rows") or []:
            put(sec.get("name") or "Setup", row.get("k"), row.get("v"), row.get("q") or "exact", row.get("src") or "",
                row.get("note") or "")
    for e in events:
        if e["phase"] == "setup":
            for k, v in (e.get("fields") or {}).items():
                put("Trainer", k, v, e["quality"], f"{e['source']} setup event")
        if e["phase"] == "config" and isinstance(e.get("flags"), dict):
            for k, v in sorted(e["flags"].items()):
                put("Flags", k, v, e["quality"], "launcher config event")
    # The metrics rows and cadences complete the card; what the source already states is not repeated.
    stated = {r.get("k") for sec in rec.get("setup") or [] for r in sec.get("rows") or []}
    dup = {"model", "correction", "seed", "planned steps", "anchor every"} if stated else set()
    for k, v in config_of(store, {}).items():
        if k not in dup:
            put("Training", k.replace("_", " "), v, "exact", "metrics rows (constant)")
    for k in ("planned_steps", "eval_every", "k3_sync_every", "anchor_every"):
        if meta.get(k) is not None and k.replace("_", " ") not in dup:
            put("Training", k.replace("_", " "), meta[k], "derived", "the run's rows and lines")
    return [{"name": n, "rows": list(sections[n].values())} for n in order]


class Run:
    """One run on the page: its source, its optional API view, and what the
    page remembers across polls (the start, the end, exact cost amounts)."""

    def __init__(self, label: str, source: Any, policy: Optional[str] = None, sessions: Iterable[str] = (),
                 steps: Optional[int] = None, labels: Optional[dict] = None, api: bool = True, color: int = 0,
                 api_log: Optional[str] = None):
        self.label, self.source, self.policy = label, source, policy
        # R35: where the live API view is recorded (append-only, scrubbed), so a replay shows what was live.
        self.api_log = os.path.expanduser(api_log) if api_log else None
        self._last_recorded: Optional[str] = None
        self.sessions, self.steps, self.labels = list(sessions), steps, dict(labels or {})
        self.use_api = api and policy is not None
        self.color = color
        self.api: Optional[_RunApi] = None
        self.start: Optional[dict] = None
        self.end: Optional[dict] = None
        self.first_seen: Optional[float] = None
        self.book = CostBook()
        self.step_seen: dict = {}
        self.lost_since: Optional[float] = None
        self.last_rows = 0
        self.notes: list = []

    def record_api(self, api: dict, now: float, scrub: "_Scrubber") -> None:
        """Append the API view to ``api_log`` when it changed (R35). Only the page's own slim, whitelisted
        fields are written (no session URL or token), and the scrubber runs over the line."""
        if not self.api_log:
            return
        snap = {"sessions": api.get("sessions") or [], "revisions": api.get("revisions") or [],
                "policyInfo": api.get("policyInfo")}
        body = scrub.text(json.dumps(snap, sort_keys=True, default=str))  # compared after scrubbing (finding 10)
        if body == self._last_recorded:
            return
        self._last_recorded = body
        line = scrub.text(json.dumps({"t": now, "source": "live API (recorded by this page)", **snap}, default=str))
        try:
            os.makedirs(os.path.dirname(self.api_log) or ".", exist_ok=True)
            with open(self.api_log, "a") as f:
                f.write(line + "\n")
        except OSError as e:
            self.notes.append({"t": now, "text": f"recording the API view failed: {e}", "level": "warn",
                               "source": "page", "quality": "exact", "phase": "note"})


_COLORS = ("--s1", "--s2", "--s3", "--s4", "--s5", "--s6")


def _gcd_spacing(steps: list) -> Optional[int]:
    xs = sorted({s for s in steps if s > 0})
    if not xs:
        return None
    g = 0
    for x in xs:
        g = math.gcd(g, x)
    return g or None


def analyze_run(run: Run, rec: dict, api: Optional[dict], now: float, rentals_api: dict, gpu_rates: dict,
                market: dict, history: Optional[list] = None) -> dict:
    """The page's view of one run (everything except the API tables)."""
    store: RunStore = rec["store"]
    meta = dict(rec.get("meta") or {})
    if run.steps and not meta.get("planned_steps"):
        meta["planned_steps"] = run.steps
    if not meta.get("planned_steps"):
        planned = [e.get("steps") for e in rec.get("events") or [] if isinstance(e, dict)
                   and e.get("phase") == "trainer_start" and _num(e.get("steps"))]
        if planned:
            meta["planned_steps"] = int(planned[-1])
    events = []
    for e in list(store.events) + list(rec.get("events") or []):
        n = norm_event(e, "trainer" if _kind(e) == "event" else e.get("source") or "source")
        if n is not None:
            events.append(n)
    if api is not None and run.api is not None:
        events.extend(x for x in (norm_event(e, "api") for e in run.api.api_events) if x is not None)
        sess = api["sessions"]
        if sess and all(s.get("gone") or (s.get("usage") or {}).get("deletedAt") for s in sess):
            dels = [_iso((s.get("usage") or {}).get("deletedAt")) or s.get("goneAt") for s in sess]
            dels = [d for d in dels if d is not None]
            if dels:
                events.append({"t": max(dels), "phase": "cleanup", "text": "the run's sessions are deleted",
                               "source": "api", "quality": "exact", "level": "info"})
    # The rental history (R29, R32): billing's own start of every rental the run names is exact evidence.
    hist = history_index(list(rec.get("history") or []) + list(history or []))
    named = {e.get("rental") for e in events if e.get("rental")}
    for name in sorted(named):
        h = _hist(hist.get(f"name:{name}"))
        if h and h["start"] is not None:
            events.append({"t": h["start"], "phase": "rented", "rental": name, "source": "rental history",
                           "quality": "exact", "level": "info", "text": f"{name}: billing started (rental history)"})
    events.sort(key=lambda e: e["t"])
    if run.first_seen is None:
        run.first_seen = now
    steps_row = store.by_kind(None)
    timing = _timing_rows(store)
    done = max(list(steps_row) + list(timing), default=0)
    if meta.get("eval_every") is None:
        meta["eval_every"] = _gcd_spacing(list(store.by_kind("eval")))
    if meta.get("k3_sync_every") is None:
        meta["k3_sync_every"] = _gcd_spacing([s for s, p in timing.items() if p.get("pipelined") is False and s > 1])
    # start (R3)
    api_created = [_iso(s.get("createdAt")) for s in (api or {}).get("sessions", [])]
    ev = start_evidence(events, store, [t for t in api_created if t is not None])
    run.start = compute_start(ev, run.start, run.first_seen)
    step_info = analyze_steps(store, meta)
    ev_rows = _eval_series(store)
    # end (R5): sticky except "lost"
    end = classify_exit(events, done, meta.get("planned_steps"))
    row_ts = [x["t"] for x in step_info["steps"] if x["t"] is not None] + \
             [_num(r.get("t")) for r in steps_row.values() if _num(r.get("t")) is not None]
    last_t = max(row_ts) if row_ts else None
    if run.end and run.end["state"] in ("finished", "failed", "stopped"):
        if end and end["state"] == run.end["state"]:
            run.end = {**run.end, "t": max(run.end["t"], end["t"])}
    elif end:
        run.end = end
    else:
        reachable = all(s.get("reachable", True) for s in rec.get("sources") or [])
        p90 = percentile([x["total"] for x in step_info["steps"] if x["total"]], 0.9) or 0.0
        bound = max(3 * p90, LOST_MIN_S)
        newest = max([last_t or 0.0] + [e["t"] for e in events]) or None
        n_rows = len(store.rows)
        if run.end and run.end["state"] == "lost" and (n_rows > run.last_rows or (newest or 0) > run.end["t"]):
            run.notes.append({"t": now, "text": "a new row arrived after the run was shown lost; running again",
                              "level": "warn", "source": "page", "quality": "exact", "phase": "note"})
            run.end = None
        elif not reachable and newest is not None and now - newest > bound:
            run.end = {"state": "lost", "t": newest, "reason": f"no new line for {fmt_dur(now - newest)} and the "
                                                              "box does not answer", "quality": "inferred"}
        run.last_rows = n_rows
    end = run.end
    if end and last_t is not None and end["t"] < last_t:
        end = run.end = {**end, "t": last_t}
    if end and run.start and end["t"] < run.start["t"]:
        end = run.end = {**end, "t": run.start["t"]}
    ended = end is not None and end["state"] != "lost"
    end_t = end["t"] if ended else None
    before = phases_before_step1(events, step_info["steps"], ev_rows["evals"])
    budget = run_budget(run.start["t"], end_t, now, step_info["steps"], ev_rows["evals"], before)
    startup = startup_timeline(events)
    for s in startup:
        c = next((e for e in events if e["phase"] == "session_create" and e.get("session") == s["session"]), None)
        s["gpusPerReplica"] = (c or {}).get("gpus_per_replica") or 1
    any_t = [t for t in [last_t] + [e["t"] for e in ev_rows["evals"]] if t is not None]
    eta_v = eta(meta, step_info, ev_rows["evals"], done, max(any_t) if any_t else None, now, ended)
    tokens = sum(_num(r.get("tokens")) or 0.0 for r in steps_row.values()) or None
    items, warnings = rental_items(events, rentals_api, end_t, now, hist)
    items += session_items((api or {}).get("sessions", []), startup, gpu_rates, market, end_t, now, hist, warnings)
    for it in items:
        if it["key"].startswith("session:"):
            s = next((x for x in startup if f"session:{x['session']}" == it["key"]), None)
            if s:
                it["gpus"] = (s.get("wanted") or 0) * (s.get("gpusPerReplica") or 1)
    items = run.book.settle(items + list(rec.get("cost_items") or []))
    cost = cost_summary(items, warnings, done, tokens, len(ev_rows["evals"]), eta_v.get("s"))
    burn = 0.0
    for it in cost["items"]:
        if it.get("running") and it.get("rate") is not None:
            burn += it["rate"] * (it.get("gpus") or 1 if it["unit"] == "GPU h" else 1)
    cost["burnPerH"] = burn or None
    if cost.get("total") is not None and eta_v.get("s") is not None and burn:
        cost["projected"] = cost["total"] + burn * eta_v["s"] / 3600
    setup = setup_card(rec, store, meta, events)
    box = next((e.get("rental") for e in reversed(events) if e["phase"] == "box_up" and e.get("rental")), None)
    box_item = next((it for it in cost["items"] if box and it["key"] == f"rental:{box}"), None)
    trainer = next((sec for sec in setup if sec["name"] == "Trainer"), None)
    if trainer is not None:  # R29 on the card: the rented box's own rate, never the cheapest offer's
        rate = (box_item or {}).get("rate")
        trainer["rows"].insert(2, {"k": "rate (the rented box)", "v": f"${rate:g}/h" if rate else "unknown",
                                   "q": ("exact" if "history" in str(box_item.get("rate_source")) or "API" in
                                         str(box_item.get("rate_source")) else "estimate") if rate else "unknown",
                                   "src": (box_item or {}).get("rate_source") or "", "note": ""})
    skew = clock_skew(events)
    feed = notices(events + run.notes, step_info, ev_rows["evals"], end, store.rewritten_steps(), store)
    for u in cost.get("unbilled") or []:  # R32: when billing gave up while the run went on
        kind, _, name = u["key"].partition(":")
        what = f"session {name[:8]}" if kind == "session" else name
        feed.append({"t": u["t0"], "text": f"billing stopped for {what} (insufficient credits); "
                     f"it kept running {u['hours']:.2f} h unbilled", "level": "bad", "source": "rental history",
                     "quality": "exact", "phase": "note", "count": 1, "tLast": u["t0"]})
    feed.sort(key=lambda f: (f["t"] is None, -(f["t"] or 0)))
    if skew and skew["flag"]:
        feed.insert(0, {"t": now, "text": skew["text"], "level": "warn", "source": "page", "quality": "derived",
                        "phase": "note", "count": 1, "tLast": now})
    halves_names = [s.get("gpu") or s.get("key") or s["short"] for s in startup[:2]]
    if len(halves_names) == 2 and halves_names[0] == halves_names[1]:
        halves_names = [f"{n} {s['short']}" for n, s in zip(halves_names, startup[:2])]
    steps_tbl = []
    for s in sorted(steps_row):
        r = steps_row[s]
        steps_tbl.append({k: r.get(k) for k in ("step", "reward", "reward_halves", "k3", "k3_halves", "mean_len",
                                                "len_halves", "cut", "cut_halves", "tokens", "tokens_halves", "lag",
                                                "lag2", "served", "served2", "sync", "gnorm", "entropy")})
    return {
        "label": run.label, "color": _COLORS[run.color % len(_COLORS)], "policy": run.policy,
        "start": run.start, "end": end, "state": end["state"] if end else "running", "done": done,
        "planned": meta.get("planned_steps"), "lastRowT": last_t, "elapsedS":
            None if run.start is None else max(0.0, (end_t if end_t is not None else now) - run.start["t"]),
        "requested": min((e["t"] for e in events if e["phase"] == "requested"), default=None),
        "phases": before, "steps": step_info["steps"], "classes": step_info["classes"], "evals": ev_rows["evals"],
        "aime": ev_rows["aime"], "budget": budget, "startup": startup, "eta": eta_v, "cost": cost,
        "notices": feed[:400], "explorer": explorer_columns(store), "config": config_of(store, meta),
        "meta": {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool)) or v is None},
        "sources": [{k: v for k, v in s.items() if k != "rewrites"} for s in rec.get("sources") or []],
        "rewrites": store.rewritten_steps(), "badLines": store.bad, "dropped": store.dropped, "skew": skew,
        "halves": halves_names, "stepRows": steps_tbl, "tokens": tokens,
        "setup": setup,
        "samples": None,
    }


def fmt_dur(s: float) -> str:
    s = max(0, int(s))
    h, m = divmod(s // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s % 60:02d} s"


def pair_view(a: dict, b: dict) -> dict:
    """Two runs side by side (R14): deltas at matching steps and the config diff."""
    sa = {r["step"]: r for r in a["stepRows"]}
    sb = {r["step"]: r for r in b["stepRows"]}
    ta = {x["step"]: x["total"] for x in a["steps"]}
    tb = {x["step"]: x["total"] for x in b["steps"]}
    ea = {e["step"]: e["accuracy"] for e in a["evals"]}
    eb = {e["step"]: e["accuracy"] for e in b["evals"]}
    rows = []
    for s in sorted(set(sa) & set(sb)):
        def d(x, y):
            return None if x is None or y is None else y - x
        rows.append({"step": s, "reward": d(_num(sa[s].get("reward")), _num(sb[s].get("reward"))),
                     "k3": d(_num(sa[s].get("k3")), _num(sb[s].get("k3"))),
                     "total_s": d(ta.get(s), tb.get(s)), "eval": d(ea.get(s), eb.get(s))})
    ca, cb = a["config"], b["config"]
    diff = {k: [ca.get(k), cb.get(k)] for k in sorted(set(ca) | set(cb)) if ca.get(k) != cb.get(k)}
    cps = [x["cost"].get("perStep") for x in (a, b)]
    return {"a": a["label"], "b": b["label"], "rows": rows, "configDiff": diff, "costPerStep": cps}


class _RunState:
    """Polls every run's source and the API, and keeps the page's JSON."""

    def __init__(
        self,
        rl: Any,
        policy: Optional[str],
        sessions: Iterable[str],
        metrics: Optional[_Metrics],
        scrub: _Scrubber,
        steps: Optional[int] = None,
        labels: Optional[dict] = None,
        gpu_hourly: Any = None,
        runs: Optional[list] = None,
        client: Any = None,
        market_rates: bool = True,
        share_extra: Iterable[str] = (),
        rental_history: Optional[Callable[[], list]] = None,
        telemetry: Any = None,
    ):
        self.rl, self.policy, self.fixed_sessions = rl, policy, list(sessions)
        self.client = client
        # USD per GPU-hour from the viewer, for an estimate where the API
        # reports no cost (staging has no rate configured).
        self.gpu_rates = parse_gpu_hourly(gpu_hourly)
        self.gpu_hourly = gpu_hourly if isinstance(gpu_hourly, (int, float)) else (self.gpu_rates or None)
        self.scrub = scrub
        self.share_extra = list(share_extra)
        self.version = _sdk_version()
        self.steps, self.labels = steps, dict(labels or {})
        self.lock = threading.Lock()
        self.pool = cf.ThreadPoolExecutor(max_workers=6, thread_name_prefix="rl-watch")
        self.metrics = metrics
        self.account = policy is None and not runs
        self.mode = "account" if self.account else "run"
        if runs:
            self.runs = list(runs)
        elif not self.account:
            src = MetricsRun(None)
            if metrics is not None:
                src.metrics = metrics.feed
                here = os.path.dirname(metrics.path) if metrics.path else None
                if here:
                    src.events = LineFeed(os.path.join(here, "events.jsonl"), EventStore())
                    src.notes = os.path.join(here, "notes.md")
            self.runs = [Run(policy, src, policy=policy, sessions=self.fixed_sessions, steps=steps, labels=labels)]
        else:
            self.runs = []
        labels_seen = [r.label for r in self.runs]
        if len(set(labels_seen)) != len(labels_seen):
            raise ValueError(f"two runs share a label: {labels_seen} (F12)")
        for i, r in enumerate(self.runs):
            r.color = i
            if r.use_api and rl is not None:
                r.api = _RunApi(rl, self.pool, r.policy, r.sessions, r.labels, self.gpu_rates, telemetry)
        if _cli_command:
            self.command = _cli_command
        elif self.account:
            self.command = "tplr.rl.watch()"
        elif runs:
            self.command = "tplr.rl.watch(runs=[" + ", ".join(json.dumps(r.label) for r in self.runs) + "])"
        else:
            self.command = f"tplr.rl.watch({json.dumps(policy)}" + (
                f", steps={steps})" if steps else ")"
            )
        self.payload = json.dumps({"policy": policy, "mode": self.mode, "loading": True}).encode()
        self.state: dict = {}
        self.prev: Optional[dict] = None
        self.events: list = []
        self.errors = _Errors()
        self.info: list = []
        self.rentals: dict = {}
        self.rentals_at = 0.0
        self.market: dict = {}
        self.market_tried = not market_rates
        self.history_fetch = rental_history
        self.history_rows: list = []
        self.history_at = 0.0
        self.history_final = False

    @property
    def first_seen(self) -> dict:  # the legacy name: session uid to first seen
        return self.runs[0].api.first_seen if self.runs and self.runs[0].api else {}

    def _rentals(self, now: float, wanted: bool) -> None:
        """The account's secure cloud rentals, once a minute while a run names one (D9)."""
        if not wanted or self.client is None or now - self.rentals_at < RENTALS_EVERY_S:
            return
        self.rentals_at = now
        if not hasattr(type(self.client), "list_secure_cloud_rentals"):
            return
        st, res = _call(self.client, "list_secure_cloud_rentals")
        if st != "ok":
            self.info.append(f"rental list: {res}")
            return
        for r in getattr(res, "rentals", None) or []:
            name = getattr(r, "name", None)
            if name:
                self.rentals[name] = {k: getattr(r, k, None) for k in
                                      ("hourly_cost", "created_at", "stopped_at", "accumulated_cost", "status")}

    def _history(self, now: float, wanted: bool, ended: bool) -> None:
        """The rental history (billed totals, R29, R32), every 5 min while a run goes and once after it ends."""
        if self.history_fetch is None or not wanted or self.history_final:
            return
        if self.history_at and now - self.history_at < (30.0 if ended else HISTORY_EVERY_S):
            return
        self.history_at = now
        try:
            self.history_rows = history_rows(self.history_fetch())
            self.history_final = ended
        except Exception as e:  # noqa: BLE001 - shown on the page, never fatal
            msg = f"rental history: {type(e).__name__}: {str(e)[:160]}"
            if msg not in self.info:
                self.info.append(msg)

    def _market(self, now: float) -> None:
        """The cheapest current offering per GPU type, per GPU-hour, read once (D10 c)."""
        if self.market_tried:
            return
        self.market_tried = True
        if self.client is None or not hasattr(type(self.client), "list_secure_cloud_gpus"):
            return
        st, res = _call(self.client, "list_secure_cloud_gpus")
        if st != "ok":
            self.info.append(f"offerings: {res}")
            return
        at = time.strftime("%H:%M", time.localtime(now))
        for o in res or []:
            g = _gpu_key(getattr(o, "gpu_type", None))
            try:
                rate = float(getattr(o, "hourly_rate", None) or "nan")
            except (TypeError, ValueError):
                continue
            if g and rate == rate and rate > 0 and (g not in self.market or rate < self.market[g]["rate"]):
                self.market[g] = {"rate": rate, "at": at}

    def poll(self) -> dict:
        if self.account:
            return self._poll_account()
        now = time.time()
        out_runs, api_views = [], []
        errors: list = []
        recs = []
        for run in self.runs:
            try:
                rec = run.source.read()
            except Exception as e:  # noqa: BLE001 - the page shows it
                rec = {"store": RunStore(), "events": [], "meta": {}, "sources": [{"name": "source",
                                                                                  "error": f"{type(e).__name__}: {e}"}]}
            recs.append(rec)
        wanted = any(e.get("rental") for rec in recs for e in rec.get("events") or [] if isinstance(e, dict))
        self._rentals(now, wanted and not all(r.end and r.end["state"] != "lost" for r in self.runs))
        if not self.gpu_rates:
            self._market(now)
        named = wanted or any(e.get("phase") == "session_create" for rec in recs for e in
                              list(rec["store"].events) + list(rec.get("events") or []) if isinstance(e, dict))
        self._history(now, named, all(r.end and r.end["state"] != "lost" for r in self.runs))
        for run, rec in zip(self.runs, recs):
            api = None
            if run.api is not None:
                evs = [x for x in (norm_event(e) for e in list(rec["store"].events) + list(rec.get("events") or []))
                       if x]
                api = run.api.poll(now, evs)
                legacy = legacy_rows(rec["store"])
                api["revisions"] = run.api.revisions(legacy, api["policyInfo"], api["sessions"], api["errors"])
                errors += [f"{run.label}: {e}" if len(self.runs) > 1 else e for e in api["errors"]]
            recorded = None
            if api is not None:
                run.record_api(api, now, self.scrub)
            elif rec.get("api_snapshots"):
                recorded = replay_api(rec["api_snapshots"])  # R35: what the live page saw, last per session
                api = {"sessions": recorded["sessions"], "revisions": recorded["revisions"],
                       "policyInfo": recorded["policyInfo"], "discovered": False, "errors": []}
            api_views.append(api)
            view = analyze_run(run, rec, api, now, self.rentals, self.gpu_rates, self.market, self.history_rows)
            if api is not None:
                view.update(sessions=api["sessions"], revisions=api["revisions"], policyInfo=api["policyInfo"],
                            discovered=api["discovered"])
                if run.api is not None:
                    view["info"] = list(run.api.info)
            if recorded is not None:
                view["recorded"] = recorded["sources"]
            out_runs.append(view)
        snap: dict = {"mode": "run", "now": now, "command": self.command, "version": self.version,
                      "pollS": POLL_S, "gpuHourly": self.gpu_hourly, "runs": out_runs,
                      "info": list(dict.fromkeys(self.info + [i for v in out_runs for i in v.get("info", [])])),
                      "market": self.market}
        if len(out_runs) >= 2:
            snap["pairs"] = [pair_view(out_runs[0], out_runs[1])]
        # The legacy single-run fields (the first run), as earlier versions of this page sent them.
        r0, run0, api0 = out_runs[0], self.runs[0], api_views[0]
        rec0 = recs[0]
        legacy = legacy_rows(rec0["store"])
        for r in legacy:
            run0.step_seen.setdefault(r["step"], now)
        sessions = (api0 or {}).get("sessions", [])
        prog = progress(legacy, run0.steps or r0["planned"], run0.step_seen)
        if r0["eta"].get("s") is not None:
            prog["etaS"] = r0["eta"]["s"]
        src0 = rec0.get("sources") or [{}]
        snap.update({
            "policy": run0.policy if run0.policy is not None else self.policy,
            "progress": prog,
            "policyInfo": (api0 or {}).get("policyInfo"),
            "run": self._legacy_run(r0, sessions),
            "sessions": sessions,
            "revisions": (api0 or {}).get("revisions", []),
            "metrics": {"source": src0[0].get("where") or "none", "rows": legacy, "badLines": rec0["store"].bad,
                        "error": src0[0].get("error")},
            "errors": self.errors.lines(errors, now)[-10:],
            "discovered": (api0 or {}).get("discovered", not self.fixed_sessions),
        })
        self._derive_events(snap)
        snap["events"] = list(reversed(self.events[-MAX_EVENTS:]))
        self.state = snap
        return snap

    def _legacy_run(self, r0: dict, sessions: list) -> dict:
        start = r0["start"] or {}
        costs = [(s.get("usage") or {}).get("costUsd") for s in sessions]
        ended = r0["end"] is not None and r0["end"]["state"] != "lost"
        return {
            "startedAt": start.get("t"),
            "startedFrom": start.get("label"),
            "ended": ended,
            "endedAt": r0["end"]["t"] if ended else None,
            "state": r0["state"],
            "costUsd": r0["cost"]["total"],
            "costPartial": r0["cost"]["quality"] == "partial",
            # The legacy flag: some amount came from a rate (not from the API or billing).
            "costEstimated": any(it.get("incurred_quality") == "estimate" and it.get("billed") is None
                                 for it in r0["cost"]["items"]) or any(
                (s.get("usage") or {}).get("costEstimated") for s in sessions),
            "gpuHours": sum(float((s.get("usage") or {}).get("gpuHours") or 0) for s in sessions),
            "sessionsWithCost": len([c for c in costs if isinstance(c, (int, float))]),
        }

    def _poll_account(self) -> dict:
        """Every session of the account from the usage list, live and deleted
        (deleted ones stay listed for the operator's retention window, 30 days
        by default). Live sessions are read in full; deleted ones come from
        the list alone."""
        now = time.time()
        errors: list = []
        st, ul = _call(self.rl, "list_usage")
        ledger: list = []
        if st == "ok":
            ledger = [
                x
                for x in ((ul or {}).get("sessions") or [])
                if isinstance(x, dict) and isinstance(x.get("sessionUid"), str)
            ]
        else:
            errors.append(f"usage list: {ul if st == 'error' else 'not found'}")

        def ledger_usage(x: dict) -> dict:
            u = x.get("usage")
            return u if isinstance(u, dict) else {}

        live = [x["sessionUid"] for x in ledger if not ledger_usage(x).get("deletedAt")]
        futs = {
            u: (self.pool.submit(_call, self.rl, "get_session", u), self.pool.submit(_call, self.rl, "session_usage", u))
            for u in live
        }
        api = _RunApi(self.rl, self.pool, "", [], self.labels, self.gpu_rates)
        sessions = []
        for x in ledger:  # newest first, as listed
            u = x["sessionUid"]
            row = {"uid": u, "short": short(u), "gone": False, "policy": x.get("policy")}
            usage = slim_usage(ledger_usage(x))
            if u in futs:
                (s_st, s), (u_st, us) = (f.result() for f in futs[u])
                if s_st == "ok":
                    row.update(slim_session(s))
                    row["policy"] = row.get("policy") or x.get("policy")
                elif s_st == "missing":
                    row.update(state="deleted", gone=True)
                else:
                    row.update(state="unknown")
                    errors.append(f"session {short(u)}: {s}")
                if u_st == "ok":
                    usage = slim_usage(us)
                elif u_st == "error":
                    errors.append(f"usage {short(u)}: {us}")
            else:
                row.update(state="deleted", gone=True)
            if not isinstance(row.get("createdAt"), (int, float)):
                row["createdAt"] = x.get("createdAt")
            row["label"] = session_label(row.get("replicas") or [], u, self.labels)
            row["usage"] = api._priced(usage, row["label"])
            sessions.append(row)

        running = [s for s in sessions if not s["gone"] and not s["usage"].get("deletedAt")]
        deleted_at = [
            d
            for d in (s["usage"].get("deletedAt") for s in sessions)
            if isinstance(d, (int, float))
        ]
        totals = api._priced(((ul or {}).get("totals") if st == "ok" else None) or {}, None) or {}
        snap = {
            "mode": "account",
            "now": now,
            "policy": None,
            "command": self.command,
            "version": self.version,
            "account": {
                # False when the list could not be read: the page must not
                # say "nothing running" then.
                "listed": st == "ok",
                "running": len(running),
                "runningReplicas": sum(
                    sum(1 for r in (s.get("replicas") or []) if placed(r)) for s in running
                ),
                "wantedReplicas": sum(len(s.get("replicas") or []) for s in running),
                "deleted": len(sessions) - len(running),
                "lastDeletedAt": max(deleted_at) if deleted_at else None,
                "gpuHours": _num(totals.get("gpuHours")),
                "costUsd": _num(totals.get("costUsd")),
                "costEstimated": bool(totals.get("costEstimated")),
                "policies": len({s.get("policy") for s in sessions if s.get("policy")}),
            },
            "sessions": sessions,
            "revisions": [],
            "runs": [],
            "metrics": {"rows": []},
            "errors": errors[-10:],
            "discovered": True,
            "gpuHourly": self.gpu_hourly,
            "pollS": POLL_S,
        }
        self._derive_events(snap)
        snap["events"] = list(reversed(self.events[-MAX_EVENTS:]))
        self.state = snap
        return snap

    def _ev(self, t: float, text: str, level: str = "info") -> None:
        self.events.append({"t": t, "text": text, "level": level})

    def _derive_events(self, cur: dict) -> None:
        t, prev = cur["now"], self.prev
        p_sess = {s["uid"]: s for s in (prev or {}).get("sessions", [])}
        if self.account and prev is None:
            # The list holds up to 30 days of sessions: one line, not one each.
            a = cur["account"]
            if a["listed"]:
                self._ev(t, f"{a['running']} running, {a['deleted']} deleted (listed)")
            else:
                self._ev(t, "the session list could not be read", "warn")
            self.prev = cur
            return
        for s in cur["sessions"]:
            p = p_sess.get(s["uid"])
            tag = f"session {s['short']}"
            if p is None:
                self._ev(t, f"{tag} is {s.get('state')}" + (" (first seen)" if prev else ""))
            elif p.get("state") != s.get("state"):
                # Deleting is routine on the account page; on a run page it ends the run.
                bad = ("failed",) if self.account else ("failed", "deleted")
                level = "bad" if s.get("state") in bad else "info"
                self._ev(t, f"{tag}: {p.get('state')} to {s.get('state')}", level)
            pc = {(c["type"], c["reason"]) for c in (p or {}).get("conditions", [])}
            cc = {(c["type"], c["reason"]) for c in s.get("conditions", [])}
            # Revision Loading and Validated come and go on every publish;
            # the revision events cover them.
            for c in sorted(cc - pc, key=str):
                if c[1] not in ("Loading", "Validated"):
                    level = "bad" if c[1] in ("Rejected", "Stalled") else "warn"
                    self._ev(t, f"{tag}: condition {c[0]} {c[1]}", level)
            for c in sorted(pc - cc, key=str) if p else []:
                if c[1] not in ("Loading", "Validated"):
                    self._ev(t, f"{tag}: condition {c[0]} {c[1]} cleared")
            if p is not None and len(p.get("replicas", [])) != len(s.get("replicas", [])):
                self._ev(
                    t,
                    f"{tag}: replicas {len(p.get('replicas', []))} to "
                    f"{len(s.get('replicas', []))}",
                )
        p_rev = {r["revision"]: r for r in (prev or {}).get("revisions", [])}
        for r in sorted(cur["revisions"], key=lambda r: rev_order(r["revision"])):
            p = p_rev.get(r["revision"])
            if p is None:
                if prev is not None and r["state"] != "older":
                    self._ev(t, f"revision {r['revision']} submitted ({r['state']})")
            elif p.get("state") != r.get("state") and r.get("state") not in (
                "older",
                "unknown",
            ):
                level = "bad" if r.get("state") == "Rejected" else "info"
                self._ev(
                    t, f"revision {r['revision']}: {p.get('state')} to {r.get('state')}", level
                )
        if prev is None and cur["revisions"]:
            self._ev(
                t,
                "revisions: "
                + ", ".join(f"{r['revision']} {r['state']}" for r in cur["revisions"][:4]),
            )
        pm = (prev or {}).get("metrics", {}).get("rows", [])
        cm = cur["metrics"]["rows"]
        if cm and (not pm or cm[-1]["step"] != pm[-1]["step"]):
            last = cm[-1]
            rw = f"{last['reward']:.3f}" if last["reward"] is not None else "n/a"
            self._ev(t, f"trainer at step {last['step']} (reward {rw})", "quiet")
        if pm:
            for r in cm:
                if r["step"] > pm[-1]["step"] and r["skipped"]:
                    self._ev(t, f"step {r['step']} skipped (non-finite gradient)", "warn")
        self.prev = cur

    def body(self, snap: dict) -> bytes:
        return self.scrub.text(json.dumps(snap, default=str)).encode()

    def refresh(self) -> None:
        try:
            snap = self.poll()
        except Exception as e:  # noqa: BLE001 - the page shows it, polling goes on
            import traceback  # noqa: PLC0415

            snap = {
                "now": time.time(),
                "policy": self.policy,
                "mode": self.mode,
                "fatal": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-1500:],
            }
        body = self.body(snap)
        with self.lock:
            self.payload = body

    def snapshot_html(self) -> bytes:
        """The self-contained export (D16, D17): the page with the state
        embedded, share-redacted, no polling."""
        with self.lock:
            body = self.payload.decode()
        red = ShareRedactor(self.share_extra + [r.policy for r in self.runs if False]).text(body)
        return export_html(red).encode()

    def loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            started = time.monotonic()
            self.refresh()
            stop.wait(max(0.5, POLL_S - (time.monotonic() - started)))


def export_html(state_json: str) -> str:
    """The page with ``state_json`` embedded: it renders that and never polls."""
    safe = state_json.replace("</", "<\\/")
    return page_html().replace('<script id="snapshot" type="application/json">null</script>',
                               f'<script id="snapshot" type="application/json">{safe}</script>')


# -- HTTP ----------------------------------------------------------------------


def _handler(state: _RunState, page: bytes, allowed_hosts: set):
    class Handler(BaseHTTPRequestHandler):
        server_version = "basilica-rl-watch"
        sys_version = ""

        def log_message(self, *args):  # nothing per request on the terminal
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: Optional[dict] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; connect-src 'self'; img-src data: blob:",
            )
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - the stdlib's name
            # A page on another site that rebinds its DNS name to 127.0.0.1
            # still sends its own name as Host: refuse it.
            if (self.headers.get("Host") or "").lower() not in allowed_hosts:
                self._send(403, b"forbidden", "text/plain")
                return
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif path == "/api/state":
                with state.lock:
                    body = state.payload
                self._send(200, body, "application/json")
            elif path == "/snapshot.html":
                name = time.strftime("byot-run-%Y%m%d-%H%M.html")
                self._send(200, state.snapshot_html(), "text/html; charset=utf-8",
                           {"Content-Disposition": f'attachment; filename="{name}"'})
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


class RunPage:
    """A running run page. ``url`` is where it is served; ``stop()`` shuts
    it down (also on leaving a ``with`` block)."""

    def __init__(self, state: _RunState, server: ThreadingHTTPServer, url: str):
        self._state = state
        self._server = server
        self._stop = threading.Event()
        self.url = url
        self._poller = threading.Thread(
            target=state.loop, args=(self._stop,), name="rl-watch-poll", daemon=True
        )
        self._serve = threading.Thread(
            target=server.serve_forever, name="rl-watch-http", daemon=True
        )

    def _start(self) -> None:
        self._poller.start()
        self._serve.start()

    def state(self) -> dict:
        """The page's latest JSON state, as the page itself receives it."""
        with self._state.lock:
            return json.loads(self._state.payload)

    def export(self, path: str) -> str:
        """Write the share-redacted, self-contained snapshot to ``path``."""
        with open(os.path.expanduser(path), "wb") as f:
            f.write(self._state.snapshot_html())
        return path

    def wait(self) -> None:
        """Block until ``stop()`` is called or Ctrl-C, then stop."""
        try:
            while not self._stop.wait(0.5):
                pass
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        if self._stop.is_set() and not self._serve.is_alive():
            return
        self._stop.set()
        self._server.shutdown()
        self._server.server_close()
        self._state.pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> "RunPage":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def __repr__(self) -> str:
        return f"RunPage(url={self.url!r}, policy={self._state.policy!r})"


def page_html() -> str:
    """The page's HTML. It holds no run data: it fetches ``/api/state``."""
    return _PAGE.replace("__POLL_MS__", str(int(POLL_S * 1000))).replace(
        "__POLL_S__", f"{POLL_S:g}"
    )


_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def watch(
    policy: Optional[str] = None,
    *,
    sessions: Optional[Iterable[str]] = None,
    metrics: Optional[MetricsSource] = None,
    steps: Optional[int] = None,
    session_labels: Optional[dict] = None,
    gpu_hourly: Any = None,
    runs: Optional[list] = None,
    share_redact: Iterable[str] = (),
    rental_history: Any = "auto",
    port: int = 8765,
    host: str = "127.0.0.1",
    open_browser: bool = False,
    block: bool = False,
    client: Any = None,
    telemetry: Any = None,
) -> RunPage:
    """Serve a local page that shows BYOT runs live or replayed, and return it.

    ``policy`` is the run's policy name. Without it (and without ``runs``)
    the page lists every rollout session of the account instead: which are
    running now, and the deleted ones with when they were deleted (kept for
    30 days), with their policy, GPUs, GPU-hours and cost. ``sessions``
    pins the session uids to show. Pass ``telemetry=monitor`` on a run page to
    reuse its fresh usage for the matching session. Without ``sessions``, the policy's sessions come
    from the usage list (about 60 s late) and from the run's own
    ``session_create`` events. ``metrics`` is the trainer's metrics file
    (``~/byot/metrics.jsonl``), or a callable that returns the file's
    content; an ``events.jsonl`` and a ``notes.md`` next to the file are
    read too. ``steps`` is the planned number of steps (for "step N of M"
    and the ETA). ``session_labels`` (session uid, or its first 8
    characters, to a label) names sessions whose replicas report no GPU.
    ``gpu_hourly`` is a price in USD per GPU-hour, one number or per GPU
    type (``{"A100": 1.29}`` or ``"A100=1.29,H100=2.49"``): where the API
    reports no session cost, the page shows GPU-hours times it, marked as an
    estimate; without it the cheapest current offering is used, also marked.

    ``rental_history`` reads what billing took per rental and per session
    (``GET /rentals/history``): ``"auto"`` uses the client's own call when
    the SDK has one, else one GET with the API key from the environment
    (``TPLR_API_URL`` and ``TPLR_API_TOKEN``, ``TPLR_API_KEY`` or
    ``TPLR_STAGING_API_KEY``) when a real client is in use; a callable
    returning the rows; or None to skip it. The page then shows billed
    against incurred (rate x runtime) and flags a window billing never
    charged (a rental that kept running after billing stopped for lack of
    credits).

    ``runs`` is a list of :class:`Run` objects (or dicts with ``label``,
    ``source`` and optionally ``policy``, ``sessions``, ``steps``, ``api``):
    each source has a ``read()`` that returns a ``byot.run/1`` record; all
    runs are overlaid on every chart. ``share_redact`` names more strings
    the snapshot export removes (box host names, bucket names).

    ``client`` is a :class:`tplr.TemplarClient` (or its ``.rl``);
    without it one is built the usual way (``TPLR_API_TOKEN``, then the
    CLI login), unless no run needs the API. Only reads are issued.

    The page listens on ``host`` and ``port`` (8765; 0 picks a free one)
    and prints its URL. Anyone who can reach the port can read the page, so
    ``host`` must be a loopback address (127.0.0.1, localhost or ::1); to
    view it from another machine, use an SSH tunnel. ``open_browser`` opens
    it in the default browser. ``block=True`` serves until Ctrl-C;
    otherwise the page runs in background threads until ``stop()``."""
    if policy is None and not runs and (sessions or metrics is not None or steps):
        raise ValueError("sessions=, metrics= and steps= belong to a run page: pass its policy")
    rates = parse_gpu_hourly(gpu_hourly)
    if host not in _LOOPBACK:
        raise ValueError(
            f"host={host!r}: the page shows run details to anyone who can reach it, so it "
            f"listens on a loopback address only; to view it from another machine, tunnel "
            f"it: ssh -L {port}:127.0.0.1:{port} <that machine>"
        )
    run_objs = None
    if runs:
        run_objs = []
        for i, r in enumerate(runs):
            if isinstance(r, Run):
                run_objs.append(r)
            else:
                d = dict(r)
                run_objs.append(Run(d.pop("label", f"run {i + 1}"), d.pop("source"), **d))
    needs_api = (policy is not None or not runs) or any(r.use_api for r in run_objs or [])
    if client is None and needs_api:
        from tplr import TemplarClient  # noqa: PLC0415 - loads the core

        client = TemplarClient()
    rl = None
    if client is not None:
        rl = client.rl if hasattr(type(client), "rl") else client
    real_client = client if client is not None and hasattr(type(client), "rl") else None
    if isinstance(sessions, str):
        sessions = [sessions]
    scrub = _Scrubber(os.environ.get(k, "") for k in _SECRET_ENV)
    if rental_history == "auto":
        rental_history = None
        if real_client is not None and callable(getattr(type(real_client), "list_rental_history", None)):
            rental_history = lambda: history_rows(real_client.list_rental_history(1000))  # noqa: E731
        elif real_client is not None and getenv("TPLR_API_URL"):
            key = next((v for v in (getenv(k) for k in ("TPLR_API_TOKEN", "TPLR_API_KEY", "TPLR_STAGING_API_KEY"))
                        if v), None)
            if key:
                rental_history = http_rental_history(getenv("TPLR_API_URL", ""), key)
    state = _RunState(
        rl, policy, sessions or [], _Metrics(metrics) if not runs else None, scrub, steps, session_labels,
        rates if not isinstance(gpu_hourly, (int, float)) else gpu_hourly, runs=run_objs, client=real_client,
        telemetry=telemetry, share_extra=share_redact, rental_history=rental_history if callable(rental_history) else None,
    )
    page = page_html().encode()
    allowed = {f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]", host)}
    server = ThreadingHTTPServer((host, port), _handler(state, page, allowed))
    server.daemon_threads = True
    port = server.server_address[1]
    # With port 0 the real port is known only now.
    allowed.update(f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]", host))
    shown = "127.0.0.1" if host in ("0.0.0.0", "") else host
    run_page = RunPage(state, server, f"http://{shown}:{port}/")
    run_page._start()
    if runs:
        what = "BYOT run page for " + ", ".join(r.label for r in run_objs)
    else:
        what = f"BYOT run page for {policy}" if policy is not None else "BYOT sessions page"
    print(f"{what}: {run_page.url}", flush=True)
    if open_browser:
        try:
            webbrowser.open(run_page.url)
        except Exception:  # noqa: BLE001 - the URL is printed anyway
            pass
    if block:
        run_page.wait()
    return run_page


# -- page ----------------------------------------------------------------------


# The page follows Templar's Pretrain Crucible design system (tplr.ai/dashboard):
# light-first canvas (#F5F5F5), #EFEFEF panels, #DDDDDD hairlines, #101010 ink,
# Templar Red (#FF3A3A) as the sole accent, strict 0px corners, top-hairline
# DataBlocks, 75/25 split layout, and blinking 4px red square section indicators.
# Dark mode (#101010 / #171717 / #2F2F2F) is preserved via persistent toggle.
_PAGE = r"""<!doctype html>
<html lang="en" data-theme="light"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TEMPLAR // BYOT Run Watch</title>
<style>
:root{color-scheme:dark;--base:#101010;--surface:#171717;--raised:#222222;--border:#2F2F2F;
--text:#F5F5F5;--ink:#FFFFFF;--text2:#BDBDBD;--muted:#828282;--accent:#FF3A3A;--accent-dark:#CC2B2B;
--good:#4ADE80;--warn:#FBBF24;--bad:#FF3A3A;--term:#141414;--term-text:#F5F5F5;
--s1:#F5F5F5;--s2:#FF3A3A;--s3:#60A5FA;--s4:#FBBF24;--s5:#4ADE80;--s6:#C4B5FD;
--c-wait:#FBBF24;--c-train:#E5E5E5;--c-gather:#737373;--c-publish:#60A5FA;--c-hold:#FF3A3A;--c-active:#4ADE80;--c-resid:#3A3A3A;--c-gen:#FCD34D;
--k-first:#828282;--k-drained:#FBBF24;--k-pipelined:#E5E5E5;--k-reanchor:#FF3A3A;--k-aftereval:#60A5FA}
:root[data-theme="light"]{color-scheme:light;--base:#F5F5F5;--surface:#EFEFEF;--raised:#E5E5E5;
--border:#DDDDDD;--text:#101010;--ink:#000000;--text2:#4A4A4A;--muted:#767676;--accent:#FF3A3A;--accent-dark:#A80000;
--good:#16A34A;--warn:#CA8A04;--bad:#FF3A3A;--term:#101010;--term-text:#F5F5F5;
--s1:#101010;--s2:#FF3A3A;--s3:#1D4ED8;--s4:#B45309;--s5:#15803D;--s6:#7C3AED;
--c-wait:#D97706;--c-train:#262626;--c-gather:#828282;--c-publish:#2563EB;--c-hold:#FF3A3A;--c-active:#16A34A;--c-resid:#CCCCCC;--c-gen:#F59E0B;
--k-first:#828282;--k-drained:#D97706;--k-pipelined:#262626;--k-reanchor:#FF3A3A;--k-aftereval:#2563EB}
@keyframes blink{50%{opacity:0}}
*{box-sizing:border-box;border-radius:0}
body{margin:0;background:var(--base);color:var(--text);
font:14px/1.45 "Neue Montreal","Aeonik","Helvetica Neue",Arial,sans-serif;-webkit-font-smoothing:antialiased}
main{max-width:1440px;margin:0 auto;padding:16px 20px 48px}
.mono,.lbl,h2,h3,th,.badge,.status,footer,.tabs button,.db-title,.wordmark{font-family:ui-monospace,"SF Mono",Menlo,monospace}
.lbl,h2,h3,th{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:400}
h2{margin:0 0 12px;color:var(--text);display:inline-flex;align-items:center;gap:10px}
h2::before{content:"";display:inline-block;width:4px;height:4px;background:var(--accent);flex:none}
.card:hover>.head h2::before,.card:hover>h2::before,.rail-sec:hover h2::before,.datablock:hover .db-title::before{animation:blink 1s step-start infinite}
body.is-live h2.live-h::before{animation:blink 1s step-start infinite}
h3{margin:12px 0 6px}
.num{font-variant-numeric:tabular-nums}
.muted{color:var(--muted)}
a{color:var(--accent);text-decoration:none} a:hover{color:var(--accent-dark);text-decoration:underline}

/* Top bar */
header.topbar{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;border-top:1px solid var(--text);
border-bottom:1px solid var(--border);padding:12px 0;margin-bottom:12px}
.hdr-left{display:flex;flex-wrap:wrap;align-items:baseline;gap:8px 16px;min-width:0}
.hdr-right{display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px;margin-left:auto}
.wordmark{color:var(--accent);font-weight:700;letter-spacing:.14em;text-transform:uppercase;font-size:13px;white-space:nowrap}
.policy{font-size:20px;font-weight:300;letter-spacing:-.01em;color:var(--ink);overflow-wrap:anywhere}
.status{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);display:inline-flex;align-items:center;gap:7px}
.clock{font-size:11px;color:var(--muted);letter-spacing:.04em}
.live{width:6px;height:6px;background:var(--accent);display:inline-block;animation:blink 1s step-start infinite}
.live.off{background:var(--muted);animation:none}

/* Terminal strip & banners */
.term{background:var(--term);color:var(--term-text);border:1px solid var(--border);padding:8px 12px;margin-bottom:16px;
font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:12px;overflow-x:auto;white-space:nowrap}
.term .p{color:var(--accent);margin-right:8px;font-weight:700}
.term .c{color:var(--muted);margin-left:16px}
.banner{background:var(--surface);border-top:1px solid var(--border);border-bottom:1px solid var(--border);
border-left:2px solid var(--muted);padding:12px 16px;margin-bottom:16px;font-size:14px}
.banner.on{border-left-color:var(--accent)}
.banner .note{margin-top:4px}

/* 3-Column Hero DataBlocks Row (tplr.ai/dashboard signature: top hairline only, no 4-side box) */
.hero-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:18px}
@media (max-width:959px){.hero-grid{grid-template-columns:minmax(0,1fr)}}
.datablock{background:var(--surface);border-top:1px solid var(--text);padding:18px 20px 18px;
display:flex;flex-direction:column;justify-content:space-between;min-height:156px;min-width:0}
.db-head{margin-bottom:16px}
.db-title{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--text);display:inline-flex;align-items:center;gap:10px}
.db-title::before{content:"";display:inline-block;width:4px;height:4px;background:var(--accent);flex:none}
.db-sub{font-size:12px;color:var(--muted);margin-top:4px;line-height:1.35}
.db-valrow{display:flex;align-items:baseline;justify-content:space-between;gap:12px;flex-wrap:wrap}
.db-val{font-size:38px;font-weight:300;line-height:1.05;letter-spacing:-.02em;color:var(--ink);
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.db-side{font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:11.5px;color:var(--text2);
font-variant-numeric:tabular-nums;text-transform:uppercase;letter-spacing:.05em}
.db-side b{color:var(--ink);font-weight:500}
.db-meta{font-size:12px;color:var(--muted);margin-top:12px;padding-top:10px;border-top:1px solid var(--border);
display:flex;flex-wrap:wrap;gap:4px 12px;line-height:1.4;font-variant-numeric:tabular-nums}
.db-meta .k-hi{color:var(--text2)}

/* 75% / 25% Asymmetric Split Workspace */
.workspace{display:grid;grid-template-columns:minmax(0,3fr) minmax(260px,1fr);gap:16px;align-items:start}
@media (max-width:959px){.workspace{grid-template-columns:minmax(0,1fr)}}
.main-col{min-width:0}
aside.rail{background:var(--surface);border-top:1px solid var(--text);min-width:0}
.rail-sec{padding:16px 18px;border-bottom:1px solid var(--border)}
.rail-sec:last-child{border-bottom:0}
.rail-kv{display:grid;grid-template-columns:auto 1fr;gap:5px 12px;margin:0;font-size:12.5px}
.rail-kv dt{color:var(--muted);font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:10.5px;text-transform:uppercase;letter-spacing:.06em;padding-top:2px}
.rail-kv dd{margin:0;color:var(--text);text-align:right;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.rail-list{display:flex;flex-direction:column;gap:8px;margin-top:8px}
.rail-item{border-top:1px solid var(--border);padding-top:8px;font-size:12px}
.rail-item .top{display:flex;justify-content:space-between;align-items:center;gap:8px}

/* Run summary cards & setup */
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin-bottom:14px}
.rcard{background:var(--surface);border-top:2px solid var(--muted);border-bottom:1px solid var(--border);padding:14px 16px;min-width:0}
.rcard .top{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}
.rcard .name{font-size:18px;font-weight:300;color:var(--ink)}
.rcard dl{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;margin:8px 0 0;font-size:12.5px}
.rcard dt{color:var(--muted)} .rcard dd{margin:0;overflow-wrap:anywhere}
.reason{margin-top:8px;font-size:12.5px;border-left:2px solid var(--warn);padding:5px 9px;background:var(--raised)}
.reason.bad{border-left-color:var(--bad)}

/* Grid & Cards */
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
@media (max-width:720px){.grid{grid-template-columns:minmax(0,1fr)}.db-val{font-size:30px}}
.card{background:var(--surface);border-top:1px solid var(--border);border-bottom:1px solid var(--border);padding:16px;min-width:0}
.card.hero-card{border-top:1px solid var(--text)}
.wide{grid-column:1/-1}
.half{grid-column:span 1}

/* PULSE Compression & Weight-Sync Card */
.pulse-stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0;border-top:1px solid var(--border);
border-bottom:1px solid var(--border);margin:4px 0 14px;background:var(--base)}
@media (max-width:760px){.pulse-stats{grid-template-columns:repeat(2,minmax(0,1fr))}}
.pstat{padding:12px 14px;border-right:1px solid var(--border);min-width:0}
.pstat:last-child{border-right:0}
@media (max-width:760px){.pstat:nth-child(2n){border-right:0}.pstat:nth-child(-n+2){border-bottom:1px solid var(--border)}}
.pstat .pv{font-size:24px;font-weight:300;line-height:1.15;color:var(--ink);margin-top:4px;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.pstat .ps{font-size:11.5px;color:var(--muted);margin-top:3px;overflow-wrap:anywhere}

/* Charts & Legends */
svg.chart{width:100%;height:190px;display:block;overflow:visible}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:11.5px;color:var(--muted);margin-top:8px}
.legend svg{vertical-align:middle;margin-right:5px}
.legend i{display:inline-block;width:8px;height:8px;vertical-align:middle;margin-right:5px}
.bars{width:100%;display:block}
.wf{max-height:640px;overflow:auto;border:1px solid var(--border);background:var(--base)}

/* Tables (DataBlocks_table Swiss hairlines) */
table{border-collapse:collapse;width:100%;font-size:12.5px}
th{text-align:left;border-bottom:1px solid var(--text);padding:7px 10px 7px 0;white-space:nowrap}
td{border-bottom:1px solid var(--border);padding:7px 10px 7px 0;vertical-align:top}
tbody tr:hover td,tr:hover td{background:rgba(255,255,255,.02)}
:root[data-theme="light"] tr:hover td{background:rgba(0,0,0,.025)}
.scroll{overflow-x:auto}

/* Sharp hairline badges & buttons */
.badge{display:inline-flex;align-items:center;gap:6px;font-size:10px;text-transform:uppercase;letter-spacing:.07em;
padding:2px 6px;border:1px solid var(--border);white-space:nowrap;color:var(--text);background:transparent}
.badge i{width:4px;height:4px;display:inline-block;background:var(--muted)}
.b-good i{background:var(--good)} .b-warn i{background:var(--warn)} .b-bad i{background:var(--bad)}
.q{font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:9.5px;text-transform:uppercase;letter-spacing:.06em;
color:var(--muted);border:1px solid var(--border);padding:0 4px;white-space:nowrap}

/* Live Event Stream */
ul.ev{list-style:none;margin:0;padding:0;max-height:540px;overflow:auto}
ul.ev li{padding:7px 0;border-bottom:1px solid var(--border);display:flex;gap:8px;font-size:12px;align-items:flex-start}
ul.ev li .sq{width:4px;height:4px;margin-top:6px;flex:none;background:var(--muted)}
ul.ev li.bad .sq{background:var(--accent);animation:blink 1s step-start infinite}
ul.ev li.warn .sq{background:var(--warn)}
ul.ev li.info .sq{background:var(--accent)}
ul.ev li .t{color:var(--muted);flex:none;font-size:10.5px;padding-top:1px}
ul.ev li.quiet .x{color:var(--muted)}
ul.ev li .x{min-width:0;overflow-wrap:anywhere;line-height:1.35}

.note{font-size:11.5px;color:var(--muted);margin-top:8px;line-height:1.4}
.err{color:var(--accent);font-size:12px}
.warnl{font-size:12.5px;border-left:2px solid var(--warn);padding:5px 9px;margin:6px 0;background:var(--raised)}
.tip{position:fixed;pointer-events:none;background:var(--base);color:var(--text);border:1px solid var(--text);
padding:7px 10px;font-size:12px;display:none;z-index:10;max-width:420px}

body.acct .run-only{display:none}
body:not(.acct) .acct-only{display:none}
body.acct #tab-ov{display:block}

.head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px}
.head h2{margin:0}
.head .tools{display:flex;gap:6px;align-items:center}
button.mini,a.mini,select.mini{font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:10.5px;text-transform:uppercase;letter-spacing:.07em;
background:transparent;color:var(--muted);border:1px solid var(--border);padding:3px 8px;cursor:pointer;text-decoration:none;white-space:nowrap}
button.mini:hover,a.mini:hover,select.mini:hover{color:var(--text);border-color:var(--text);text-decoration:none}

/* Tabs */
.tabs{display:flex;flex-wrap:wrap;gap:0;border-bottom:1px solid var(--border);margin:0 0 14px}
.tabs button{background:transparent;border:0;border-bottom:2px solid transparent;color:var(--muted);padding:9px 14px;cursor:pointer;
font-size:11px;text-transform:uppercase;letter-spacing:.08em}
.tabs button:hover{color:var(--text)}
.tabs button.on{color:var(--ink);border-bottom-color:var(--accent)}
.tab{display:none} .tab.on{display:block}

/* Column picker */
details.cols{position:relative;font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:10.5px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
details.cols summary{cursor:pointer;list-style:none;border:1px solid var(--border);padding:3px 8px;white-space:nowrap}
details.cols summary::-webkit-details-marker{display:none}
details.cols[open] summary,details.cols summary:hover{color:var(--text);border-color:var(--text)}
.colsbox{position:absolute;right:0;top:calc(100% + 4px);z-index:6;background:var(--base);border:1px solid var(--text);
padding:8px 12px;min-width:220px;text-transform:none;letter-spacing:0;font-size:12.5px;color:var(--text)}
.colsbox label{display:flex;gap:8px;align-items:center;padding:3px 0;white-space:nowrap;cursor:pointer}
.colsbox input{accent-color:var(--accent);margin:0}

/* Explorer & Controls */
.ex{display:grid;grid-template-columns:230px minmax(0,1fr);gap:14px}
@media (max-width:800px){.ex{grid-template-columns:minmax(0,1fr)}}
.taglist{max-height:640px;overflow:auto;font-size:12px}
.taglist label{display:flex;gap:6px;align-items:center;padding:2px 0;cursor:pointer;overflow-wrap:anywhere}
.taglist .k{margin-top:8px}
.controls{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;font-size:12px;margin-bottom:12px}
.controls select,.controls input[type=text]{background:var(--surface);color:var(--text);border:1px solid var(--border);padding:4px 7px;font:inherit}
input[type=range]{accent-color:var(--accent)}
.chips{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:12.5px;margin:4px 0 10px}
.chips b{font-weight:400;font-size:16px;color:var(--ink)}

/* Setup grid */
.setup-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:6px 22px}
.setup-grid h3{margin:2px 0 4px}
.setup-grid dl{display:grid;grid-template-columns:minmax(100px,auto) 1fr;gap:2px 10px;margin:0;font-size:12px}
.setup-grid dt{color:var(--muted)} .setup-grid dd{margin:0;overflow-wrap:anywhere}
#t-setup td.sec{font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:10.5px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);padding-top:12px}
#t-setup td.v{font-variant-numeric:tabular-nums}
#t-setup td.diff{color:var(--accent)}
#t-setup .src{display:block;font-size:11px;color:var(--muted)}

footer{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:10.5px;color:var(--muted);margin-top:24px;
padding-top:12px;border-top:1px solid var(--border);text-transform:uppercase;letter-spacing:.07em}
</style></head>
<body><main>
<header class="topbar">
 <div class="hdr-left">
  <span class="wordmark">TEMPLAR // BYOT</span>
  <span class="lbl" id="kind">BYOT run</span>
  <span class="policy" id="pol"></span>
 </div>
 <div class="hdr-right">
  <span class="status"><span class="live off" id="dot"></span><span id="status">loading</span></span>
  <span class="clock mono" id="clock"></span>
  <a class="mini run-only" id="snap" href="/snapshot.html">Save snapshot</a>
  <button class="mini" id="theme-toggle" type="button">Dark</button>
 </div>
</header>
<div class="term" id="term"><span class="p">$</span><span id="cmd"></span><span class="c" id="src"></span></div>
<div class="banner" id="snapbanner" style="display:none"></div>

<!-- 3-Column Hero DataBlocks: Account Sessions Mode -->
<section class="hero-grid acct-only">
 <div class="datablock">
  <div class="db-head"><div class="db-title">Active Sessions</div><div class="db-sub">Live rollout sessions &amp; GPU replicas online</div></div>
  <div>
   <div class="db-valrow"><div class="db-val" id="a-run">-</div><div class="db-side" id="a-run2"></div></div>
   <div class="db-meta"><span>Account live fleet status</span></div>
  </div>
 </div>
 <div class="datablock">
  <div class="db-head"><div class="db-title">GPU-Hours &amp; Spend</div><div class="db-sub">Accumulated compute across listed sessions</div></div>
  <div>
   <div class="db-valrow"><div class="db-val" id="a-gpu">-</div><div class="db-side">GPU h</div></div>
   <div class="db-meta"><span id="a-gpu2"></span></div>
  </div>
 </div>
 <div class="datablock">
  <div class="db-head"><div class="db-title">Policies &amp; 30d History</div><div class="db-sub">Bound policies and deleted session retention</div></div>
  <div>
   <div class="db-valrow"><div class="db-val" id="a-pol">-</div><div class="db-side"><b id="a-del">-</b> deleted 30d</div></div>
   <div class="db-meta"><span id="a-del2"></span></div>
  </div>
 </div>
</section>

<!-- 3-Column Hero DataBlocks: Single / Multi-Run Mode -->
<section class="hero-grid run-only">
 <div class="datablock">
  <div class="db-head"><div class="db-title">Reward &amp; Eval Progress</div><div class="db-sub">Latest policy reward, eval accuracy &amp; training progress</div></div>
  <div>
   <div class="db-valrow"><div class="db-val" id="k-rew">-</div><div class="db-side">EVAL <b id="k-ev">-</b> · STEP <b id="k-step">-</b></div></div>
   <div class="db-meta"><span class="k-hi" id="k-rew2"></span><span id="k-ev2"></span><span id="k-step2"></span></div>
  </div>
 </div>
 <div class="datablock">
  <div class="db-head"><div class="db-title">Policy Lag &amp; Revision Head</div><div class="db-sub">Active chain head, rollout lag, k3 &amp; step cadence</div></div>
  <div>
   <div class="db-valrow"><div class="db-val" id="h-rev">-</div><div class="db-side">LAG <b id="h-lag">-</b> · K3 <b id="h-k3">-</b></div></div>
   <div class="db-meta"><span><b class="k-hi" id="k-sps">-</b> s/step</span><span id="k-sps2"></span><span>ETA <b class="k-hi" id="k-eta">-</b></span><span id="k-eta2"></span></div>
  </div>
 </div>
 <div class="datablock">
  <div class="db-head"><div class="db-title">GPU-Hours &amp; Spend</div><div class="db-sub">Billed vs incurred cost, live burn rate &amp; wall clock</div></div>
  <div>
   <div class="db-valrow"><div class="db-val" id="k-cost">-</div><div class="db-side" id="h-burn">-</div></div>
   <div class="db-meta"><span>ELAPSED <b class="k-hi" id="k-el">-</b></span><span id="k-el2"></span><span id="k-cost2"></span></div>
  </div>
 </div>
</section>

<!-- 75% / 25% Asymmetric Split Workspace -->
<div class="workspace">
 <div class="main-col">
  <div class="banner acct-only" id="banner"></div>
  <div class="cards run-only" id="cards"></div>
  <section class="card run-only" id="setupcard" style="margin-bottom:14px"><div class="head"><h2>Setup: what was trained and on what</h2><button class="mini" id="setup-toggle">Show all</button></div><div class="scroll" id="t-setup"></div><div class="note">Hover a value for its source; derived values say how they were found. "unknown": no line, row or API answer of this run shows it. With several runs, values that differ are in red.</div></section>
  <nav class="tabs run-only" id="tabs"><button data-tab="ov" class="on">Overview</button><button data-tab="st">Steps</button><button data-tab="su">Startup</button><button data-tab="co">Cost</button><button data-tab="ex">Explorer</button><button data-tab="ab">About</button></nav>

  <section class="tab on" id="tab-ov">
   <div class="grid">
    <!-- PULSE Compression & Weight-Sync Card (tplr.ai CompressionCard + BandwidthChart) -->
    <section class="card hero-card wide run-only" id="pulsecard">
     <div class="head">
      <h2 class="live-h">PULSE compression &amp; weight sync</h2>
      <div class="tools">
       <span class="badge" id="pulse-mode"><i></i>sync</span>
       <select class="mini" id="pulse-view" style="display:none"><option value="latency">Sync latency (s)</option><option value="bandwidth">Payload &amp; throughput</option></select>
       <button class="mini" data-png="c-pulse">PNG</button>
      </div>
     </div>
     <div class="pulse-stats">
      <div class="pstat"><div class="lbl">Patch compression</div><div class="pv" id="ps-comp">-</div><div class="ps" id="ps-comp2"></div></div>
      <div class="pstat"><div class="lbl">Changed cells / cadence</div><div class="pv" id="ps-chg">-</div><div class="ps" id="ps-chg2"></div></div>
      <div class="pstat"><div class="lbl">Sync latency (pub / act)</div><div class="pv" id="ps-lat">-</div><div class="ps" id="ps-lat2"></div></div>
      <div class="pstat"><div class="lbl">Sync throughput</div><div class="pv" id="ps-bw">-</div><div class="ps" id="ps-bw2"></div></div>
     </div>
     <svg class="chart" id="c-pulse" role="img" aria-label="PULSE weight sync telemetry"></svg>
     <div class="legend" id="l-pulse"></div>
     <div class="note" id="n-pulse"></div>
    </section>

    <div class="wide grid run-only" id="keycharts"></div>
    <section class="card wide run-only"><div class="head"><h2>Before step 1</h2><button class="mini" data-png="c-phase">PNG</button></div><svg class="bars" id="c-phase" role="img" aria-label="phases before step 1"></svg><div class="note" id="n-phase"></div></section>
    <section class="card wide run-only"><div class="head"><h2>Where the wall clock went</h2><button class="mini" data-png="c-budget">PNG</button></div><svg class="bars" id="c-budget" role="img" aria-label="time budget"></svg><div class="legend" id="l-budget"></div></section>
    <section class="card wide run-only"><h2>Evals</h2><div class="scroll"><table id="t-eval"></table></div></section>
    <section class="card wide" id="sesscard"><div class="head"><h2>Sessions</h2><details class="cols" id="cols-sess"><summary>Columns</summary><div class="colsbox" id="p-sess"></div></details></div><div class="scroll"><table id="t-sess"></table></div><div class="note" id="n-sess"></div></section>
    <section class="card wide run-only" id="revcard"><h2>Revisions</h2><div class="scroll"><table id="t-rev"></table></div>
     <div class="note">Time to Active needs <span class="mono">activatedAt</span>, which the API does not return yet. Only the active window is served, so older revisions read as "older".</div></section>
   </div>
  </section>

  <section class="tab run-only" id="tab-st">
   <div class="controls">Run <select id="st-run"></select><span class="muted" id="st-note"></span></div>
   <div class="grid">
    <section class="card wide"><div class="head"><h2>Step waterfall, newest on top</h2><button class="mini" data-png="c-wf">PNG</button></div><div class="legend" id="l-wf"></div><div class="wf"><svg class="bars" id="c-wf" role="img" aria-label="step waterfall"></svg></div>
     <div class="note">Each bar is one step: wait for batch (generation on the critical path), train, gather, publish (without the hold), hold (the next batch's generation on the critical path), Active, residual. The thin bar under it is the next batch's generation, from when it started. Gen-bound: the trainer waited more than 5 s for generation on a pipelined step.</div></section>
    <section class="card"><div class="head"><h2>Step time by class</h2><button class="mini" data-png="c-steptime">PNG</button></div><svg class="chart" id="c-steptime" role="img" aria-label="step time by class"></svg><div class="legend" id="l-steptime"></div></section>
    <section class="card"><h2>Classes</h2><div class="scroll"><table id="t-cls"></table></div><div class="note" id="n-cls"></div></section>
    <section class="card wide"><h2>Outliers</h2><div class="scroll"><table id="t-out"></table></div></section>
    <section class="card wide"><h2>Per session (last 10 steps)</h2><div class="scroll"><table id="t-half"></table></div></section>
   </div>
  </section>

  <section class="tab run-only" id="tab-su">
   <div id="startup"></div>
  </section>

  <section class="tab run-only" id="tab-co">
   <div class="grid">
    <section class="card wide"><h2>Cost items</h2><div id="co-warn"></div><div class="scroll"><table id="t-cost"></table></div><div class="note" id="n-cost"></div></section>
   </div>
  </section>

  <section class="tab run-only" id="tab-ex">
   <div class="ex">
    <section class="card"><h2>Tags</h2><input type="text" id="ex-filter" placeholder="filter" style="width:100%;margin-bottom:6px;background:var(--base);color:var(--text);border:1px solid var(--border);padding:5px 7px"><div class="taglist" id="ex-tags"></div></section>
    <section><div class="controls">X <select id="ex-x"><option value="step">step</option><option value="hours">hours since start</option><option value="time">time (UTC)</option></select>
     Y <select id="ex-y"><option value="lin">linear</option><option value="log">log</option></select>
     Smoothing <input type="range" id="ex-s" min="0" max="0.99" step="0.01" value="0"><span id="ex-sv" class="mono">0.00</span></div>
     <div class="grid" id="ex-charts"></div></section>
   </div>
  </section>

  <section class="tab run-only" id="tab-ab">
   <div class="grid">
    <section class="card wide"><h2>Runs</h2><div class="scroll"><table id="t-about"></table></div></section>
    <section class="card wide" id="paircard"><h2>A/B pair</h2><div id="pair"></div></section>
    <section class="card wide"><h2>Sources and estimates</h2><div id="ab-src"></div></section>
   </div>
  </section>

  <section class="card wide" id="errs" style="display:none;margin-top:14px"><h2>Errors</h2><div id="errl" class="err mono"></div></section>
 </div>

 <!-- Right 25% Persistent Live Fleet & Telemetry Rail -->
 <aside class="rail">
  <section class="rail-sec">
   <h2 class="live-h">Active fleet</h2>
   <div id="rail-fleet"><div class="muted" style="font-size:12px">awaiting telemetry...</div></div>
  </section>
  <section class="rail-sec">
   <h2 id="rail-rev-h">Revision head &amp; k3</h2>
   <div id="rail-rev"><div class="muted" style="font-size:12px">awaiting telemetry...</div></div>
  </section>
  <section class="rail-sec">
   <h2 class="live-h">Live event stream</h2>
   <ul class="ev" id="ev"></ul>
   <div class="note">Launcher, trainer, API and page events, newest first; repeats within a minute collapse.</div>
  </section>
 </aside>
</div>

<footer><span>TEMPLAR // BYOT · read-only, polls every __POLL_S__ s</span><span id="ver"></span><span id="mfoot"></span><a href="https://docs.tplr.ai" target="_blank" rel="noopener noreferrer">docs.tplr.ai</a></footer>
</main>
<div class="tip" id="tip"></div>
<script id="snapshot" type="application/json">null</script>
<script>
"use strict";
const POLL_MS = __POLL_MS__;
const $ = id => document.getElementById(id);
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmtDur = s => { if (s == null || !isFinite(s)) return "-"; s = Math.max(0, s);
  const d = Math.floor(s/86400), h = Math.floor(s%86400/3600), m = Math.floor(s%3600/60), x = Math.floor(s%60);
  if (s >= 3600){ const mm = Math.round(s/60), dd = Math.floor(mm/1440), hh = Math.floor(mm%1440/60), m2 = mm%60;
    return dd ? `${dd}d ${hh}h ${String(m2).padStart(2,"0")}m` : `${hh}h ${String(m2).padStart(2,"0")}m`; }
  return m ? `${m}m ${String(x).padStart(2,"0")}s` : `${x}s`; };
const pad = n => String(n).padStart(2, "0");
const fmtUTC = t => { if (t == null) return "-"; const d = new Date(t*1000); return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}Z`; };
const fmtDayUTC = t => { if (t == null) return "-"; const d = new Date(t*1000); return `${d.toISOString().slice(5,10)} ${fmtUTC(t)}`; };
const fmtLocal = t => t == null ? "-" : new Date(t*1000).toLocaleTimeString([], {hour:"2-digit",minute:"2-digit",second:"2-digit"});
const fmtBoth = t => t == null ? "-" : `${fmtDayUTC(t)} (${fmtLocal(t)} local)`;
const fmtT = t => fmtLocal(t);
const num = (v, d=3) => v == null || !isFinite(v) ? "-" : Number(v).toFixed(d);
const usd = v => v == null ? "-" : "$" + Number(v).toLocaleString("en-US", {minimumFractionDigits:2, maximumFractionDigits:2});
const int = v => v == null ? "-" : Number(v).toLocaleString("en-US", {maximumFractionDigits:0});
const sci = v => v == null ? "-" : Math.abs(v) < 0.01 && v !== 0 ? Number(v).toExponential(2) : num(v, 4);
const tsec = v => v == null ? null : typeof v === "number" ? v : Date.parse(v) / 1000;
const qual = q => q && q !== "exact" ? ` <span class="q" title="quality">${esc(q)}</span>` : "";
const fmtMB = mb => mb == null || !isFinite(mb) ? "-" : mb >= 1000 ? `${(mb/1000).toFixed(2)} GB` : mb >= 10 ? `${mb.toFixed(1)} MB` : `${mb.toFixed(2)} MB`;
const median = xs => { const a = xs.filter(v => v != null && isFinite(v)).slice().sort((x,y)=>x-y); if (!a.length) return null; const m = a.length >> 1; return a.length % 2 ? a[m] : (a[m-1] + a[m]) / 2; };

/* Light-first default theme matching tplr.ai/dashboard with persistent Light/Dark toggle */
function applyTheme(t){
  const th = t === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", th);
  const btn = $("theme-toggle");
  if (btn) btn.textContent = th === "dark" ? "Light" : "Dark";
  try { localStorage.setItem("rl_watch.theme", th); } catch (e){}
}
(() => {
  let saved = "light";
  try { saved = localStorage.getItem("rl_watch.theme") || "light"; } catch (e){}
  applyTheme(saved);
})();
$("theme-toggle").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  applyTheme(cur === "dark" ? "light" : "dark");
  if ($("ex-charts")) $("ex-charts").dataset.k = "";
  if (last) render(last);
});

const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent){ const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function niceTicks(lo, hi, n){ if (lo === hi){ const p = Math.abs(lo) * 0.1 || 1; lo -= p; hi += p; }
  const raw = (hi-lo)/n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1,2,2.5,5,10].map(f=>f*mag).find(s => s >= raw) || raw;
  const a = Math.floor(lo/step)*step, b = Math.ceil(hi/step)*step, out = [];
  for (let v = a; v <= b + step*1e-6; v += step) out.push(+v.toPrecision(12)); return out; }
const tickLabel = (v, opt) => opt.int ? Math.round(v) : opt.sci && v !== 0 && Math.abs(v) < 0.01 ? v.toExponential(1) : Math.abs(v) >= 10000 ? (v/1000).toFixed(0) + "k" : +v.toFixed(3);
const tip = () => $("tip");
function showTip(ev, html){ const t = tip(); t.innerHTML = html; t.style.display = "block";
  const tx = Math.min(ev.clientX + 14, window.innerWidth - t.offsetWidth - 8);
  t.style.left = Math.max(4, tx) + "px"; t.style.top = (ev.clientY + 14) + "px"; }
function hideTip(){ tip().style.display = "none"; }

/* At most ~2 points per pixel column: min and max of each column (decimation, D14). */
function decimate(pts, W){ if (pts.length <= 2000) return pts; const x0 = pts[0][0], x1 = pts[pts.length-1][0], cols = Math.max(50, W);
  const out = []; let col = -1, lo = null, hi = null;
  const flush = () => { if (lo){ if (lo[0] <= hi[0]){ out.push(lo); if (hi !== lo) out.push(hi); } else { out.push(hi); out.push(lo); } } };
  for (const p of pts){ const c = Math.floor((p[0]-x0)/((x1-x0)||1)*cols);
    if (c !== col){ flush(); col = c; lo = hi = p; } else { if (p[1] < lo[1]) lo = p; if (p[1] > hi[1]) hi = p; } }
  flush(); return out; }

/* series: [{name, color (css var), pts: [[x, y]], dash, mark, dots}] ; opt: {int, sci, zero, log, xfmt, empty, extra} */
function lineChart(svg, series, opt){
  svg.innerHTML = "";
  const W = svg.clientWidth || 400, H = svg.clientHeight || 190, L = 50, R = 10, T = 8, B = 24;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  if (opt.log) series = series.map(s => ({...s, pts: s.pts.filter(p => p[1] > 0)}));
  const all = series.flatMap(s => s.pts);
  if (!all.length){ el("text", {x: W/2, y: H/2, "text-anchor":"middle", fill: css("--muted"), "font-size": 11.5, "font-family":"ui-monospace,Menlo,monospace"}, svg).textContent = opt.empty || "no data yet"; return; }
  let x0 = Math.min(...all.map(p=>p[0])), x1 = Math.max(...all.map(p=>p[0]));
  const ty = v => opt.log ? Math.log10(v) : v;
  let y0 = Math.min(...all.map(p=>ty(p[1]))), y1 = Math.max(...all.map(p=>ty(p[1])));
  if (opt.zero && !opt.log) y0 = Math.min(0, y0);
  let yt = niceTicks(y0, y1, 4);
  if (opt.int){ yt = yt.filter(Number.isInteger); if (yt.length < 2) yt = [Math.floor(y0), Math.max(Math.ceil(y1), Math.floor(y0) + 1)]; }
  y0 = yt[0]; y1 = yt[yt.length-1];
  if (x0 === x1) x1 = x0 + 1;
  const sx = x => L + (x-x0)/(x1-x0)*(W-L-R), sy = y => T + (1-(ty(y)-y0)/((y1-y0)||1))*(H-T-B);
  const syl = v => T + (1-(v-y0)/((y1-y0)||1))*(H-T-B);
  for (const v of yt){ el("line", {x1:L, x2:W-R, y1:syl(v), y2:syl(v), stroke: css("--border"), "stroke-width":1, "shape-rendering":"crispEdges"}, svg);
    el("text", {x:L-6, y:syl(v)+4, "text-anchor":"end", fill: css("--muted"), "font-size":10, "font-family":"ui-monospace,Menlo,monospace"}, svg).textContent = opt.log ? "1e" + v : tickLabel(v, opt); }
  const xf = opt.xfmt || (v => Number.isInteger(v) ? v : +v.toFixed(1));
  for (const v of niceTicks(x0, x1, 6).filter(v => v >= x0 && v <= x1))
    el("text", {x:sx(v), y:H-6, "text-anchor":"middle", fill: css("--muted"), "font-size":10, "font-family":"ui-monospace,Menlo,monospace"}, svg).textContent = xf(v);
  for (const s of series){ if (!s.pts.length) continue;
    const pts = decimate(s.pts, W-L-R);
    if (!s.dots){ const d = pts.map((p,i) => (i?"L":"M") + sx(p[0]).toFixed(1) + " " + sy(p[1]).toFixed(1)).join(" ");
      const a = {d, fill:"none", stroke: css(s.color), "stroke-width": s.width || 1.35, "stroke-linejoin":"miter"};
      if (s.dash) a["stroke-dasharray"] = s.dash; el("path", a, svg); }
    else for (const p of pts) el("rect", {x:sx(p[0])-2.5, y:sy(p[1])-2.5, width:5, height:5, fill: css(p[2] || s.color)}, svg);
    if (s.mark){ const p = s.pts[s.pts.length-1];
      el("rect", {x:sx(p[0])-3, y:sy(p[1])-3, width:6, height:6, fill: css(s.color)}, svg); } }
  const cross = el("line", {y1:T, y2:H-B, stroke: css("--accent"), "stroke-width":1, "stroke-dasharray":"2 2", visibility:"hidden"}, svg);
  const hit = el("rect", {x:L, y:T, width:W-L-R, height:H-T-B, fill:"transparent"}, svg);
  const xs = [...new Set(all.map(p=>p[0]))].sort((a,b)=>a-b);
  hit.addEventListener("mousemove", ev => {
    const r = svg.getBoundingClientRect(), xv = x0 + ((ev.clientX - r.left)*(W/r.width) - L)/(W-L-R)*(x1-x0);
    let lo = 0, hi = xs.length - 1; while (hi - lo > 1){ const m = (lo+hi) >> 1; if (xs[m] < xv) lo = m; else hi = m; }
    const best = Math.abs(xs[lo]-xv) <= Math.abs(xs[hi]-xv) ? xs[lo] : xs[hi];
    cross.setAttribute("x1", sx(best)); cross.setAttribute("x2", sx(best)); cross.setAttribute("visibility", "visible");
    let h = `<b>${esc(opt.xname || "step")} ${esc(xf(best))}</b>`;
    for (const s of series){ const p = s.pts.find(q => q[0] === best);
      if (p) h += `<br>${esc(s.name)} <span class="num">${opt.int ? p[1] : opt.sci ? sci(p[1]) : num(p[1], opt.dec == null ? 3 : opt.dec)}</span>${p[3] ? " " + esc(p[3]) : ""}`; }
    if (opt.extra) h += opt.extra(best);
    showTip(ev, h); });
  hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility","hidden"); });
}
function legend(div, series){ const shown = series.filter(s=>s.pts.length);
  div.innerHTML = shown.length < 2 ? "" : shown.map(s =>
  `<span><svg width="16" height="6"><line x1="0" x2="16" y1="3" y2="3" stroke="${css(s.color)}" stroke-width="2"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/></svg>${esc(s.name)}</span>`).join(""); }
function swatches(div, items){ div.innerHTML = items.map(([name, color]) => `<span><i style="background:${css(color)}"></i>${esc(name)}</span>`).join(""); }

/* PNG of a chart card: the SVG drawn on a canvas, on the card's background (both themes, no network). */
function png(id){ const svg = $(id); if (!svg) return;
  const W = svg.clientWidth || 600, H = svg.clientHeight || 200, c = svg.cloneNode(true);
  c.setAttribute("xmlns", NS); c.setAttribute("width", W); c.setAttribute("height", H);
  const data = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(new XMLSerializer().serializeToString(c));
  const img = new Image(); img.onload = () => { const cv = document.createElement("canvas"); cv.width = W*2; cv.height = H*2;
    const g = cv.getContext("2d"); g.fillStyle = css("--surface"); g.fillRect(0, 0, cv.width, cv.height); g.scale(2, 2); g.drawImage(img, 0, 0);
    const a = document.createElement("a"); a.href = cv.toDataURL("image/png"); a.download = id + ".png"; a.click(); };
  img.src = data; }
document.addEventListener("click", e => { const b = e.target.closest && e.target.closest("[data-png]"); if (b) png(b.dataset.png); });

function badge(state){ const s = String(state||"?");
  const cls = /^(active|Active|ok|finished|running|pass|passed)$/.test(s) ? "b-good" : /^(failed|Rejected|deleted|collapse|lost|fail)$/.test(s) ? "b-bad"
            : /^(starting|Loading|Validated|parked|holding|warn|unknown|stopped|re-anchor|drained|gen-bound)$/.test(s) ? "b-warn" : "";
  return `<span class="badge ${cls}"><i></i>${esc(s)}</span>`; }

function toActive(r){ const s = tsec(r.submittedAt), a = tsec(r.activatedAt);
  if (s != null && a != null && isFinite(a - s)) return fmtDur(a - s);
  if (r.rejectedReason) return '<span class="muted">' + esc(r.rejectedReason) + "</span>";
  return '<span class="muted">-</span>'; }

const sessName = (s, i) => s ? (s.label || "session " + s.short) : "session " + (i + 1);
const fmtDT = t => t == null ? "-" : new Date(t*1000).toLocaleString([], {month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"});
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const fmtAgo = s => s >= 172800 ? `${Math.floor(s/86400)} days` : fmtDur(s);
const gpuText = reps => !reps.length ? '<span class="muted">no replicas yet</span>'
  : reps.some(r => r.placed) ? '<span class="muted">GPU not reported</span>' : '<span class="muted">waiting for a GPU node</span>';
const waitNote = reps => { const n = reps.length, p = reps.filter(r => r.placed).length;
  return n && p < n ? `<div class="muted">${p} of ${n} replicas on a GPU node</div>` : ""; };
const costCell = u => u.costUsd != null ? "$" + Number(u.costUsd).toFixed(2) + (u.costEstimated ? ' <span class="muted">est.</span>' : "")
  : '<span class="muted">n/a</span>';
const rateText = d => typeof d.gpuHourly === "number" ? `$${Number(d.gpuHourly).toFixed(2)} per GPU h` : "your per-GPU rates";

/* Column picker: which columns of a table show, remembered in this browser (per page kind). */
const colsCss = document.head.appendChild(document.createElement("style"));
const colsHidden = {}, colsShape = {};
function loadHidden(key){ try { return new Set(JSON.parse(localStorage.getItem(key) || "[]")); } catch (e){ return new Set(); } }
function saveHidden(key, set){ try { localStorage.setItem(key, JSON.stringify([...set])); } catch (e){} }
function colPicker(id, mode){
  const t = $("t-" + id), heads = [...t.rows[0].cells].map(c => c.textContent);
  const key = `rl_watch.hidden.${id}.${mode}`, hidden = colsHidden[key] || (colsHidden[key] = loadHidden(key));
  const shape = key + "|" + heads.join("|");
  if (colsShape[id] !== shape){ colsShape[id] = shape;
    $("p-" + id).innerHTML = heads.map((h, i) => i ? `<label><input type="checkbox" data-col="${esc(h)}"${hidden.has(h) ? "" : " checked"}>${esc(h)}</label>` : "").join("")
      + '<div class="note">Remembered in this browser.</div>';
    $("p-" + id).onchange = e => { const h = e.target.dataset.col; if (h == null) return;
      if (e.target.checked) hidden.delete(h); else hidden.add(h);
      saveHidden(key, hidden); colPicker(id, mode); }; }
  const idx = heads.map((h, i) => i && hidden.has(h) ? i + 1 : 0).filter(Boolean);
  colsCss.textContent = idx.length ? idx.map(n => `#t-${id} tr > :nth-child(${n})`).join(",") + "{display:none}" : "";
  $("cols-" + id).querySelector("summary").textContent = idx.length ? `Columns, ${heads.length - idx.length} of ${heads.length}` : "Columns";
}
const acctBadge = st => st === "deleted" ? '<span class="badge"><i></i>deleted</span>' : badge(st);

/* tabs, remembered per browser */
let curTab = "ov";
function loadTab(){ try { return localStorage.getItem("rl_watch.tab") || "ov"; } catch (e){ return "ov"; } }
function setTab(t){ curTab = t; for (const b of $("tabs").querySelectorAll("button")) b.classList.toggle("on", b.dataset.tab === t);
  for (const s of document.querySelectorAll(".tab")) s.classList.toggle("on", s.id === "tab-" + t);
  try { localStorage.setItem("rl_watch.tab", t); } catch (e){}
  if (last) render(last); }
$("tabs").addEventListener("click", e => { const b = e.target.closest("button"); if (b) setTab(b.dataset.tab); });

let pulseViewUser = null;
$("pulse-view").addEventListener("change", () => { pulseViewUser = $("pulse-view").value; if (last) render(last); });

let last = null;
const SNAP = JSON.parse($("snapshot").textContent || "null");
function render(d){
  last = d;
  const acct = d.mode === "account";
  document.body.classList.toggle("acct", acct);
  $("kind").textContent = acct ? "BYOT sessions" : "BYOT run";
  $("cmd").textContent = d.command || "";
  if (d.loading){ $("status").textContent = "loading"; document.body.classList.remove("is-live"); return; }
  if (d.fatal){ $("status").textContent = "error: " + d.fatal; document.body.classList.remove("is-live"); return; }
  if (acct){ $("pol").textContent = "account overview"; renderAccount(d); }
  else renderRuns(d);
  renderCommon(d);
}

function renderAccount(d){
  const a = d.account || {}, all = d.sessions || [];
  const isRun = s => !s.gone && !(s.usage||{}).deletedAt;
  const running = all.filter(isRun), sess = running.concat(all.filter(s => !isRun(s)));
  document.title = a.listed ? `TEMPLAR // BYOT sessions (${a.running} running)` : "TEMPLAR // BYOT sessions";
  $("src").textContent = "# from the usage list: live and deleted sessions, deleted ones kept 30 days";
  const isLive = !!a.running && !SNAP;
  document.body.classList.toggle("is-live", isLive);
  $("dot").className = "live" + (isLive ? "" : " off");
  $("status").textContent = (a.running ? "live · " : "idle · ") + "updated " + fmtT(d.now);
  const lastDel = a.lastDeletedAt ? `Last session deleted ${fmtDT(a.lastDeletedAt)}, ${fmtAgo(d.now - a.lastDeletedAt)} ago.` : "";
  let b;
  if (!a.listed) b = "<b>Unknown.</b> The session list could not be read, see Errors below.";
  else if (running.length) b = `<b>${plural(running.length, "session")} running:</b> ` + running.map(s =>
      `<span class="mono">${esc(s.short)}</span> (${esc(s.policy || "?")}, ${esc(s.state || "?")})`).join(", ") + ".";
  else b = "<b>Nothing running.</b> " + (lastDel || "No sessions in the last 30 days.");
  $("banner").className = "banner acct-only" + (running.length ? " on" : "");
  $("banner").innerHTML = b + '<div class="note">A session started in the last minute can take about 60 s to appear here.</div>';
  $("a-run").textContent = a.listed ? a.running : "?";
  $("a-run2").textContent = !running.length ? "no live sessions"
    : (a.wantedReplicas || 0) > (a.runningReplicas || 0) ? `${a.runningReplicas || 0}/${a.wantedReplicas} replicas placed`
    : plural(a.runningReplicas || 0, "replica") + " up";
  $("a-del").textContent = a.listed ? a.deleted : "?";
  $("a-del2").textContent = a.lastDeletedAt ? "last deleted " + fmtDT(a.lastDeletedAt) : "no deleted sessions in window";
  $("a-gpu").textContent = a.gpuHours != null ? num(a.gpuHours, 2) : "-";
  $("a-gpu2").textContent = a.costUsd == null ? "no hourly rate configured; --gpu-hourly estimates cost"
    : "$" + a.costUsd.toFixed(2) + (a.costEstimated ? `, estimated at ${rateText(d)}` : "");
  $("a-pol").textContent = a.listed ? a.policies : "?";
  $("t-sess").innerHTML = "<tr><th>Session</th><th>Policy</th><th>State</th><th>GPU</th><th>Created</th><th>Deleted</th><th>GPU h</th><th>Cost</th><th>Tokens, prompt / completion</th></tr>" +
    (sess.length ? sess.map(s => { const u = s.usage || {}, reps = s.replicas || [];
      const gpu = s.label ? esc(s.label) + (reps.length > 1 ? ` <span class="muted">x ${reps.length}</span>` : "")
        : s.gone ? '<span class="muted">-</span>' : gpuText(reps);
      const conds = (s.conditions||[]).map(c => `<div class="muted" title="${esc(c.message)}">${esc(c.type)}: ${esc(c.reason)}</div>`).join("");
      return `<tr><td class="mono" title="${esc(s.uid)}">${esc(s.short)}</td><td class="mono">${esc(s.policy || "-")}</td><td>${acctBadge(s.state)}${conds}</td><td>${gpu}${s.gone ? "" : waitNote(reps)}</td>`+
        `<td class="num">${fmtDT(s.createdAt)}</td><td class="num">${u.deletedAt ? fmtDT(u.deletedAt) : '<span class="muted">-</span>'}</td>`+
        `<td class="num">${num(u.gpuHours,3)}</td><td class="num">${costCell(u)}</td>`+
        `<td class="num">${u.promptTokens != null ? Number(u.promptTokens).toLocaleString() + " / " + Number(u.completionTokens||0).toLocaleString() : "-"}</td></tr>`; }).join("")
     : `<tr><td colspan="9" class="muted">${a.listed ? "no sessions in the last 30 days" : "the session list could not be read"}</td></tr>`);
  colPicker("sess", "account");
  $("n-sess").textContent = "Running sessions first, then deleted ones, newest first. Live sessions are read in full every poll; deleted ones show what the usage list kept."
    + (d.gpuHourly != null ? ` Cost marked est. is GPU hours at ${rateText(d)}.` : "");
  renderRailAccount(d, a, running, sess);
}

const stateCls = s => s === "failed" || s === "lost" ? "bad" : s === "stopped" ? "" : "";
const nowOf = d => SNAP ? d.now : Date.now()/1000;
function elapsedOf(r, d){ if (!r.start || r.start.t == null) return null; const end = r.end && r.state !== "lost" ? r.end.t : nowOf(d); return Math.max(0, end - r.start.t); }

function renderRuns(d){
  const runs = d.runs || [];
  const r0 = runs[0] || {};
  $("pol").textContent = runs.map(r => r.label).join(" vs ");
  document.title = "TEMPLAR // BYOT " + runs.map(r => r.label).join(", ");
  const live = runs.some(r => r.state === "running");
  document.body.classList.toggle("is-live", live && !SNAP);
  $("dot").className = "live" + (live && !SNAP ? "" : " off");
  $("status").textContent = SNAP ? "snapshot of " + fmtBoth(d.now) : (live ? "live" : "ended") + " · " + fmtT(d.now);
  $("src").textContent = "# " + runs.map(r => r.label + ": " + (r.sources || []).map(s => s.name + " " + (s.where || "") + (s.changedAt ? " (" + fmtDur(d.now - s.changedAt) + " old)" : "")).join(", ")).join("; ");
  $("snap").style.display = SNAP ? "none" : "";
  if (SNAP){ $("snapbanner").style.display = ""; $("snapbanner").innerHTML = `<b>Snapshot</b> of ${esc(runs.map(r=>r.label).join(", "))} at ${esc(fmtBoth(d.now))}. Addresses, host names, key fingerprints, bucket names and keys, local paths and full uids are removed.`; }
  renderCards(d, runs);
  renderSetup(d, runs);
  renderKpis(d, r0, runs);
  renderRailRun(d, r0, runs);
  if (curTab === "ov") renderOverview(d, runs);
  if (curTab === "st") renderSteps(d, runs);
  if (curTab === "su") renderStartup(d, runs);
  if (curTab === "co") renderCost(d, runs);
  if (curTab === "ex") renderExplorer(d, runs);
  if (curTab === "ab") renderAbout(d, runs);
}

function renderCards(d, runs){
  $("cards").innerHTML = runs.map(r => { const end = r.end, st = r.state;
    const reason = end ? `<div class="reason ${end.state === "failed" || end.state === "lost" ? "bad" : ""}">${esc(end.reason || "")}</div>` : "";
    return `<div class="rcard" style="border-top-color:${css(r.color)}"><div class="top"><span class="name">${esc(r.label)}</span>${badge(st)}`+
      `<span class="muted mono">${r.planned ? `step ${r.done} of ${r.planned}` : `step ${r.done}`}</span></div><dl>`+
      `<dt>Wall</dt><dd class="num" data-el="${esc(r.label)}">${fmtDur(elapsedOf(r, d))}</dd>`+
      `<dt>Started</dt><dd>${r.start ? esc(fmtBoth(r.start.t)) + ` <span class="muted">${esc(r.start.label)}</span>` + qual(r.start.quality) : "-"}</dd>`+
      (r.requested && r.start && r.requested < r.start.t - 1 ? `<dt>Requested</dt><dd>${esc(fmtBoth(r.requested))} <span class="muted">not counted</span></dd>` : "")+
      `<dt>${end ? "Ended" : "Last row"}</dt><dd>${end ? esc(fmtBoth(end.t)) + qual(end.quality) : r.lastRowT ? esc(fmtBoth(r.lastRowT)) : "-"}</dd>`+
      `<dt>Policy</dt><dd class="mono">${esc(r.policy || (r.meta || {}).policy || "-")}</dd></dl>${reason}</div>`; }).join("");
}

/* Setup card (R34): sections as rows, runs as columns; differing values in red. */
let setupAll = (() => { try { return localStorage.getItem("rl_watch.setup") === "all"; } catch (e){ return false; } })();
const SETUP_KEY = /^(model|task|max tokens|lr|prompts x samples|correction|pipeline|eval|k3 sync|provider|GPUs|rate|engine|optimizer|offload|precision|SDK on|sessions|replicas|GPU per|memory and|serving|vLLM|direct fetch|patch|environment|GPU_DAY_|BYOT_)/;
function renderSetup(d, runs){
  const secs = []; const seen = {};
  for (const r of runs) for (const sec of (r.setup || [])){ if (!seen[sec.name]){ seen[sec.name] = []; secs.push(sec.name); }
    for (const row of sec.rows) if (!seen[sec.name].includes(row.k)) seen[sec.name].push(row.k); }
  if (!secs.length){ $("setupcard").style.display = "none"; return; }
  $("setupcard").style.display = "";
  const cell = (r, sec, k) => { const s = (r.setup || []).find(x => x.name === sec); return s ? s.rows.find(x => x.k === k) : null; };
  const val = c => c ? `<span title="${esc(c.src + (c.note ? "; " + c.note : ""))}">${esc(c.v)}</span>${qual(c.q)}${c.q !== "exact" && (c.note || c.src) ? `<span class="src">${esc(c.note || c.src)}</span>` : ""}` : '<span class="muted">unknown</span>';
  let html = "";
  if (runs.length === 1){
    html = '<div class="setup-grid">' + secs.map(sec => { const keys = seen[sec].filter(k => setupAll || SETUP_KEY.test(k));
      if (!keys.length) return "";
      return `<div><h3>${esc(sec)}</h3><dl>` + keys.map(k => `<dt>${esc(k)}</dt><dd>${val(cell(runs[0], sec, k))}</dd>`).join("") + "</dl></div>"; }).join("") + "</div>";
  } else {
    html = "<table><tr><th>Setting</th>" + runs.map(r => `<th>${esc(r.label)}</th>`).join("") + "</tr>";
    for (const sec of secs){ const keys = seen[sec].filter(k => setupAll || SETUP_KEY.test(k)); if (!keys.length) continue;
      html += `<tr><td class="sec" colspan="${runs.length + 1}">${esc(sec)}</td></tr>`;
      for (const k of keys){ const cs = runs.map(r => cell(r, sec, k)); const vals = cs.map(c => c ? String(c.v) : "unknown");
        const diff = new Set(vals).size > 1;
        html += `<tr><td>${esc(k)}</td>` + cs.map(c => `<td class="v${diff ? " diff" : ""}">${val(c)}</td>`).join("") + "</tr>"; } }
    html += "</table>"; }
  $("t-setup").innerHTML = html;
  $("setup-toggle").textContent = setupAll ? "Key rows only" : "Show all";
}
$("setup-toggle").addEventListener("click", () => { setupAll = !setupAll; try { localStorage.setItem("rl_watch.setup", setupAll ? "all" : "key"); } catch (e){} last && render(last); });

function evalLatest(r){ const e = (r.evals||[]).filter(x => x.accuracy != null); return e.length ? e[e.length-1] : null; }
function latestField(r, field){ const sr = (r.stepRows || []).filter(x => x[field] != null); return sr.length ? sr[sr.length-1] : null; }
function activeRevisionOf(r){
  const revs = (r.revisions || []).filter(x => x.state !== "older");
  const act = revs.find(x => x.state === "Active" || (x.servedBy && x.servedBy.length));
  if (act) return act;
  const heads = (r.sessions || []).map(s => s.chainHead).filter(Boolean);
  if (heads.length) return {revision: heads[0], state: "Active"};
  const srv = latestField(r, "served");
  if (srv && srv.served) return {revision: srv.served, state: "served"};
  return revs[0] || null;
}

function renderKpis(d, r, runs){
  const el_s = elapsedOf(r, d);
  $("k-el").textContent = fmtDur(el_s);
  $("k-el2").innerHTML = r.start ? `since ${esc(fmtUTC(r.start.t))} (${esc(r.start.label)})` + qual(r.start.quality) : "no evidence yet";
  const c = r.cost || {};
  $("k-cost").textContent = c.total != null ? usd(c.total) : "unknown";
  const gpuH = (r.sessions || []).reduce((a, s) => a + (Number((s.usage || {}).gpuHours) || 0), 0);
  const burnParts = [];
  if (c.burnPerH != null) burnParts.push(`<b>$${num(c.burnPerH, 2)}/h</b>`);
  if (gpuH > 0) burnParts.push(`<b>${num(gpuH, 1)}</b> GPU h`);
  $("h-burn").innerHTML = burnParts.length ? burnParts.join(" · ") : (c.projected != null ? `PROJ <b>${usd(c.projected)}</b>` : "-");
  $("k-cost2").innerHTML = (c.billed != null ? `billed ${usd(c.billed)}${c.billedQuality !== "exact" ? " so far" : ""}` : "nothing billed seen") +
    (c.incurred != null ? `, incurred ${usd(c.incurred)}${c.incurredQuality !== "exact" ? ` <span class="q">${esc(c.incurredQuality)}</span>` : ""}` : "") +
    (c.unbilledAmount != null ? ` · <span class="err">${usd(c.unbilledAmount)} unbilled</span>` : "") +
    (c.projected != null ? ` · proj ${usd(c.projected)}` : "") +
    (c.warnings && c.warnings.length ? ` · <span class="err">${esc(c.warnings.length)} warning(s)</span>` : "");
  $("k-step").textContent = r.planned ? `${r.done}/${r.planned}` : String(r.done || "-");
  const ts = (r.stepRows || []).filter(x => x.tokens != null);
  $("k-step2").textContent = ts.length ? `${int(r.tokens || 0)} tokens` : "";
  const rw = (r.stepRows || []).filter(x => x.reward != null);
  $("k-rew").textContent = rw.length ? num(rw[rw.length-1].reward) : "-";
  $("k-rew2").textContent = rw.length > 1 ? `${(rw[rw.length-1].reward - rw[0].reward >= 0 ? "+" : "")}${num(rw[rw.length-1].reward - rw[0].reward)} vs step ${rw[0].step}` : "";
  const ev = evalLatest(r);
  $("k-ev").textContent = ev ? num(ev.accuracy) : "-";
  $("k-ev2").textContent = ev ? `eval @${ev.step}` + (ev.delta != null && ev.step ? ` (${ev.delta >= 0 ? "+" : ""}${num(ev.delta)})` : "") : "no evals";
  const rev = activeRevisionOf(r);
  const lagRow = latestField(r, "lag");
  const k3Row = latestField(r, "k3");
  $("h-rev").textContent = rev ? rev.revision : (r.done ? `step-${String(r.done).padStart(4, "0")}` : "-");
  $("h-lag").textContent = lagRow ? (lagRow.lag2 != null ? `${lagRow.lag}/${lagRow.lag2}` : String(lagRow.lag)) : "-";
  $("h-k3").textContent = k3Row ? sci(k3Row.k3) : (rev && rev.probe && rev.probe.k3Max != null ? Number(rev.probe.k3Max).toExponential(1) : "-");
  const cl = r.classes || {};
  $("k-sps").textContent = cl.pipelined ? Math.round(cl.pipelined.p50) : cl.drained ? Math.round(cl.drained.p50) : "-";
  $("k-sps2").textContent = ["pipelined", "drained", "re-anchor"].filter(k => cl[k]).map(k => `${k} ${Math.round(cl[k].p50)}s (${cl[k].n})`).join(" · ");
  const e = r.eta || {};
  $("k-eta").textContent = e.s == null ? "-" : fmtDur(e.s);
  $("k-eta2").textContent = e.s == null ? (e.why || "") : e.s === 0 ? (r.end ? "ended" : "all steps done") :
    `${fmtDur(e.lo)}–${fmtDur(e.hi)} (${e.stepsLeft} left)`;
}

/* Right 25% Persistent Fleet & Telemetry Rail */
function renderEvents(list){
  $("ev").innerHTML = (list || []).slice(0, 200).map(e => {
    const lvl = e.level || "info";
    const tstr = e.t != null ? fmtUTC(e.t).slice(0, 8) : "-";
    return `<li class="${esc(lvl)}"><span class="sq"></span><span class="t mono">${esc(tstr)}</span><span class="x">${lvl === "bad" || lvl === "warn" ? badge(lvl === "bad" ? "failed" : "warn") + " " : ""}${esc(e.text)}${e.count > 1 ? ` <span class="muted">x${e.count}</span>` : ""}${e.source ? ` <span class="muted">${esc(e.source)}</span>` : ""}${qual(e.quality)}</span></li>`;
  }).join("") || '<li class="quiet"><span class="sq"></span><span class="x muted">no events yet</span></li>';
}

function renderRailAccount(d, a, running, sess){
  const reps = running.flatMap(s => s.replicas || []);
  const placedN = reps.filter(r => r.placed).length;
  const gpus = [...new Set(running.map(s => s.label).filter(Boolean))];
  const provs = [...new Set(reps.map(r => r.provider).filter(Boolean))];
  const drvs = [...new Set(reps.map(r => r.driver).filter(Boolean))];
  $("rail-fleet").innerHTML = `<dl class="rail-kv">` +
    `<dt>Live sessions</dt><dd>${a.listed ? a.running : "?"}</dd>` +
    `<dt>Replicas</dt><dd>${placedN} / ${reps.length || a.wantedReplicas || 0}</dd>` +
    `<dt>GPU SKUs</dt><dd>${gpus.length ? esc(gpus.join(", ")) : '<span class="muted">-</span>'}</dd>` +
    `<dt>Providers</dt><dd>${provs.length ? esc(provs.join(", ")) : '<span class="muted">-</span>'}</dd>` +
    `<dt>Driver</dt><dd class="mono">${drvs.length ? esc(drvs.join(", ")) : '<span class="muted">-</span>'}</dd>` +
    `</dl>`;
  $("rail-rev-h").textContent = "Active policies";
  const byPol = {};
  for (const s of running){ const p = s.policy || "(unnamed)"; (byPol[p] = byPol[p] || []).push(s); }
  const pEntries = Object.entries(byPol);
  $("rail-rev").innerHTML = pEntries.length
    ? `<div class="rail-list">` + pEntries.map(([p, list]) => `<div class="rail-item"><div class="top"><span class="mono">${esc(p)}</span>${badge("running")}</div><div class="muted" style="margin-top:3px">${plural(list.length, "session")} · ${list.map(x => esc(x.chainHead || x.short)).join(", ")}</div></div>`).join("") + `</div>`
    : `<div class="muted" style="font-size:12px">No active policies running. ${a.policies ? `${a.policies} seen in last 30d.` : ""}</div>`;
  renderEvents(d.events || []);
}

function renderRailRun(d, r, runs){
  const sess = r.sessions || [];
  const reps = sess.flatMap(s => s.replicas || []);
  const placedN = reps.filter(x => x.placed).length;
  const gpus = [...new Set(sess.map(s => s.label).filter(Boolean))];
  const provs = [...new Set(reps.map(x => x.provider).filter(Boolean))];
  const quant = [...new Set(sess.map(s => s.quantization || s.logprobsMode).filter(Boolean))];
  const utils = sess.map(s => (s.usage || {}).samplingUtilization).filter(v => v != null && isFinite(v));
  const avgUtil = utils.length ? Math.round(utils.reduce((a,b)=>a+b,0)/utils.length*100) + "%" : "-";
  $("rail-fleet").innerHTML = `<dl class="rail-kv">` +
    `<dt>Run state</dt><dd>${badge(r.state)}</dd>` +
    `<dt>Sessions</dt><dd>${sess.length}${r.halves && r.halves.length ? ` <span class="muted">(${esc(r.halves.join(" / "))})</span>` : ""}</dd>` +
    `<dt>Replicas</dt><dd>${placedN} / ${reps.length || sess.reduce((a,s)=>a+(s.replicasWanted||0),0)}</dd>` +
    `<dt>GPU SKUs</dt><dd>${gpus.length ? esc(gpus.join(", ")) : '<span class="muted">-</span>'}</dd>` +
    `<dt>Providers</dt><dd>${provs.length ? esc(provs.join(", ")) : '<span class="muted">-</span>'}</dd>` +
    `<dt>Serving</dt><dd class="mono">${quant.length ? esc(quant.join(", ")) : '<span class="muted">-</span>'}</dd>` +
    `<dt>Sampler util</dt><dd>${avgUtil}</dd>` +
    `</dl>` +
    (sess.length ? `<div class="rail-list">` + sess.slice(0, 4).map(s => `<div class="rail-item"><div class="top"><span class="mono">${esc(s.short)}</span>${badge(s.state)}</div><div class="muted" style="margin-top:3px">${esc(s.label || "pending GPU")}${s.chainHead ? ` · <span class="mono">${esc(s.chainHead)}</span>` : ""}</div></div>`).join("") + `</div>` : "");

  $("rail-rev-h").textContent = "Revision head & k3";
  const rev = activeRevisionOf(r);
  const k3Row = latestField(r, "k3");
  const gapRow = latestField(r, "gap");
  const lagRow = latestField(r, "lag");
  const revCount = (r.revisions || []).filter(x => x.state !== "older").length;
  const probe = rev && rev.probe ? rev.probe : null;
  $("rail-rev").innerHTML = `<dl class="rail-kv">` +
    `<dt>Chain head</dt><dd class="mono">${rev ? esc(rev.revision) : "-"}</dd>` +
    `<dt>Rev state</dt><dd>${rev ? badge(rev.state) : '<span class="muted">-</span>'}</dd>` +
    `<dt>k3 probe</dt><dd>${probe ? `${badge(probe.status)} ${probe.k3Max != null ? `<span class="mono">${Number(probe.k3Max).toExponential(1)}</span>` : ""}` : '<span class="muted">-</span>'}</dd>` +
    `<dt>Trainer k3</dt><dd class="mono">${k3Row ? sci(k3Row.k3) : "-"}</dd>` +
    `<dt>Logprob gap</dt><dd class="mono">${gapRow ? sci(gapRow.gap) : "-"}</dd>` +
    `<dt>Policy lag</dt><dd class="mono">${lagRow ? (lagRow.lag2 != null ? `${lagRow.lag} / ${lagRow.lag2}` : String(lagRow.lag)) : "-"}</dd>` +
    `<dt>Window</dt><dd>${revCount ? plural(revCount, "active rev") : '<span class="muted">-</span>'}</dd>` +
    `</dl>`;

  const evs = (r.notices || []).concat(...runs.slice(1).map(rx => (rx.notices || []).map(n => ({...n, text: rx.label + ": " + n.text}))));
  renderEvents(evs.length ? evs : (d.events || []));
}

/* PULSE Compression & Weight-Sync Card (tplr.ai CompressionCard + BandwidthChart) */
function findSeries(r, kinds, names){
  const ex = r.explorer || {};
  for (const k of kinds){
    const bucket = ex[k];
    if (!bucket || !bucket.tags) continue;
    for (const n of names){
      if (bucket.tags[n]){
        const pts = bucket.steps.map((s, i) => [s, bucket.tags[n][i]]).filter(p => p[1] != null && isFinite(p[1]));
        if (pts.length) return {kind: k, name: n, pts};
      }
    }
  }
  return null;
}

function renderPulse(d, runs){
  const r = runs[0] || {};
  const K = ["pipeline", "publish", "step"];
  const patchBytes = findSeries(r, K, ["rev_bytes", "patch_bytes", "compressed_bytes", "payload_bytes", "upload_bytes", "delta_bytes", "pulse_bytes"]);
  const patchMBSer = findSeries(r, K, ["patch_mb", "compressed_mb", "payload_mb", "rev_mb", "delta_mb", "pulse_mb", "size_mb"]);
  const anchorBytes = findSeries(r, K, ["anchor_bytes", "raw_bytes", "uncompressed_bytes", "full_bytes"]);
  const anchorMBSer = findSeries(r, K, ["anchor_mb", "raw_mb", "uncompressed_mb", "full_mb"]);
  const ratioSer = findSeries(r, K, ["compression_ratio", "compress_ratio", "pulse_ratio", "ratio_x", "cr"]);
  const chgSer = findSeries(r, K, ["changed_pct", "changed_cells_pct", "changed_frac", "changed_ratio", "nnz_pct", "nnz_frac", "nonzero_pct", "nonzero_frac", "sparsity", "zero_frac"]);
  const bwSer = findSeries(r, K, ["bandwidth_mbps", "throughput_mbps", "sync_mbps", "upload_mbps", "mb_per_s", "mbps"]);
  const pubSer = findSeries(r, K, ["publish_s", "pub_s", "upload_s"]);
  const actSer = findSeries(r, K, ["active_s", "active_wait", "load_s"]);
  const gathSer = findSeries(r, K, ["gather_s"]);

  const patchPtsMB = patchMBSer ? patchMBSer.pts : (patchBytes ? patchBytes.pts.map(p => [p[0], p[1] / 1e6]) : []);
  const reanchorSteps = new Set((r.steps || []).filter(x => x.cls === "re-anchor").map(x => x.step));
  const purePatches = patchPtsMB.filter(p => !reanchorSteps.has(p[0]) && p[1] > 0);
  const anchorCandidates = patchPtsMB.filter(p => reanchorSteps.has(p[0]) && p[1] > 0);

  let anchorMB = anchorMBSer ? anchorMBSer.pts[anchorMBSer.pts.length - 1][1]
    : anchorBytes ? anchorBytes.pts[anchorBytes.pts.length - 1][1] / 1e6
    : (r.meta && r.meta.anchor_mb) ? Number(r.meta.anchor_mb)
    : (r.meta && r.meta.anchor_bytes) ? Number(r.meta.anchor_bytes) / 1e6
    : anchorCandidates.length ? median(anchorCandidates.map(p => p[1])) : null;
  if (anchorMB == null && patchPtsMB.length > 2){
    const mx = Math.max(...patchPtsMB.map(p => p[1])), med = median(patchPtsMB.map(p => p[1]));
    if (med > 0 && mx > med * 3) anchorMB = mx;
  }

  const latestPatchMB = purePatches.length ? purePatches[purePatches.length - 1][1] : (patchPtsMB.length ? patchPtsMB[patchPtsMB.length - 1][1] : null);
  const medPatchMB = purePatches.length ? median(purePatches.map(p => p[1])) : median(patchPtsMB.map(p => p[1]));
  const compRatio = ratioSer ? ratioSer.pts[ratioSer.pts.length - 1][1]
    : (anchorMB && medPatchMB && medPatchMB > 0 ? anchorMB / medPatchMB : null);

  // Metric 1: Patch compression / payload
  if (compRatio != null){
    $("ps-comp").textContent = `${num(compRatio, 1)}x`;
    $("ps-comp2").textContent = latestPatchMB != null
      ? `${fmtMB(latestPatchMB)} patch${anchorMB ? ` / ${fmtMB(anchorMB)} anchor` : ""}`
      : (anchorMB ? `anchor ${fmtMB(anchorMB)}` : "compression ratio");
  } else if (latestPatchMB != null){
    $("ps-comp").textContent = fmtMB(latestPatchMB);
    $("ps-comp2").textContent = `median ${fmtMB(medPatchMB)} (${patchPtsMB.length} publishes)`;
  } else {
    const pubN = (pubSer ? pubSer.pts.length : 0) || (r.revisions || []).filter(x => x.state !== "older").length;
    $("ps-comp").textContent = pubN ? `${pubN}` : "-";
    $("ps-comp2").textContent = pubN ? `${reanchorSteps.size} re-anchor(s) · payload bytes not logged` : "awaiting weight publish";
  }

  // Metric 2: Changed cells / re-anchor cadence
  if (chgSer){
    const raw = chgSer.pts[chgSer.pts.length - 1][1];
    const isSparsity = /sparsity|zero/.test(chgSer.name);
    const isFrac = Math.max(...chgSer.pts.map(p => p[1])) <= 1.001;
    const pct = isSparsity ? (isFrac ? (1 - raw) * 100 : 100 - raw) : (isFrac ? raw * 100 : raw);
    const medRaw = median(chgSer.pts.map(p => p[1]));
    const medPct = isSparsity ? (isFrac ? (1 - medRaw) * 100 : 100 - medRaw) : (isFrac ? medRaw * 100 : medRaw);
    $("ps-chg").textContent = `${num(pct, 2)}%`;
    $("ps-chg2").textContent = `median ${num(medPct, 2)}% · sparsity ${num(100 - pct, 1)}%`;
  } else {
    const ae = (r.meta || {}).anchor_every;
    $("ps-chg").textContent = ae ? `1 / ${ae}` : (reanchorSteps.size ? `${reanchorSteps.size} anchor` : "-");
    $("ps-chg2").textContent = ae ? `re-anchor every ${ae} publishes (${reanchorSteps.size} so far)` : "changed-cell % not logged";
  }

  // Metric 3: Sync latency (publish_s & active_s)
  const pubPts = pubSer ? pubSer.pts : (r.steps || []).filter(x => x.parts && x.parts.publish > 0).map(x => [x.step, x.parts.publish]);
  const actPts = actSer ? actSer.pts : (r.steps || []).filter(x => x.parts && x.parts.active > 0).map(x => [x.step, x.parts.active]);
  const gathPts = gathSer ? gathSer.pts : (r.steps || []).filter(x => x.parts && x.parts.gather > 0).map(x => [x.step, x.parts.gather]);
  const p50Pub = median(pubPts.map(p => p[1])), p50Act = median(actPts.map(p => p[1]));
  const latTotal = (p50Pub != null || p50Act != null) ? (p50Pub || 0) + (p50Act || 0) : null;
  $("ps-lat").textContent = latTotal != null ? `${num(latTotal, 1)}s` : "-";
  $("ps-lat2").textContent = (p50Pub != null || p50Act != null)
    ? `p50 pub ${p50Pub != null ? num(p50Pub, 1) + "s" : "-"} · active ${p50Act != null ? num(p50Act, 1) + "s" : "-"}`
    : "no publish timing yet";

  // Metric 4: Effective sync throughput / bandwidth
  let bwPts = bwSer ? bwSer.pts : [];
  if (!bwPts.length && patchPtsMB.length && pubPts.length){
    const pubMap = new Map(pubPts);
    bwPts = patchPtsMB.map(([s, mb]) => { const ps = pubMap.get(s); return ps && ps > 0 ? [s, mb / ps] : null; }).filter(Boolean);
  }
  if (bwPts.length){
    const curBw = bwPts[bwPts.length - 1][1], medBw = median(bwPts.map(p => p[1]));
    const gbps = medBw != null ? (medBw * 8 / 1000) : null;
    $("ps-bw").textContent = `${num(curBw, 1)} MB/s`;
    $("ps-bw2").textContent = `p50 ${num(medBw, 1)} MB/s${gbps != null ? ` (${num(gbps, 2)} Gbps)` : ""}`;
  } else {
    const elS = elapsedOf(r, d);
    const rateH = elS && elS > 60 && pubPts.length ? (pubPts.length / (elS / 3600)) : null;
    $("ps-bw").textContent = rateH != null ? `${num(rateH, 1)} /h` : "-";
    $("ps-bw2").textContent = rateH != null ? `${pubPts.length} weight syncs published` : "awaiting payload telemetry";
  }

  const hasPayloadChart = bwPts.length > 0 || patchPtsMB.length > 0;
  const sel = $("pulse-view");
  sel.style.display = hasPayloadChart ? "" : "none";
  const view = pulseViewUser && hasPayloadChart ? pulseViewUser : (hasPayloadChart && !pubPts.length ? "bandwidth" : "latency");
  sel.value = view;
  $("pulse-mode").innerHTML = `<i></i>${esc(compRatio != null ? "pulse patch" : view === "bandwidth" ? "payload" : "weight sync")}`;

  let series = [];
  if (view === "bandwidth" && hasPayloadChart){
    if (bwPts.length) series.push({name: "Throughput (MB/s)", color: "--accent", mark: true, pts: bwPts});
    if (patchPtsMB.length) series.push({name: "Patch size (MB)", color: "--s3", mark: true, pts: patchPtsMB});
    lineChart($("c-pulse"), series, {dec: 1, zero: true, empty: "no payload telemetry yet"});
  } else if (runs.length > 1){
    series = runs.map(rx => ({name: rx.label + " publish (s)", color: rx.color, mark: true, pts: colOf(rx, "pipeline", "publish_s")}));
    lineChart($("c-pulse"), series, {dec: 1, zero: true, empty: "no publish timing yet"});
  } else {
    if (pubPts.length) series.push({name: "Publish (s)", color: "--accent", mark: true, pts: pubPts});
    if (actPts.length) series.push({name: "Time to Active (s)", color: "--c-active", mark: true, pts: actPts});
    if (gathPts.length) series.push({name: "Gather (s)", color: "--c-publish", dash: "4 3", pts: gathPts});
    lineChart($("c-pulse"), series, {dec: 1, zero: true, empty: "no weight-sync timing yet"});
  }
  legend($("l-pulse"), series);
  $("n-pulse").textContent = hasPayloadChart
    ? "Patch compression, changed-cell ratio and effective sync throughput derived from trainer publish metrics and revision metadata."
    : "Publish, gather and Time-to-Active weight-sync timings per step. Log rev_bytes / patch_mb / changed_pct in metrics.jsonl to unlock payload & compression curves.";
}

const PHASE_COLOR = {"rent":"--c-gather", "box boot":"--c-train", "install":"--c-gather", "unaccounted":"--c-resid", "eval step-0000":"--c-publish",
  "anchor publish to Active":"--c-active", "trainer start, model fetch and load":"--c-train"};
const phaseColor = n => n.startsWith("rent") ? "--c-gather" : n.startsWith("session") ? "--c-wait" : n.startsWith("batch 1") ? "--c-gen" : PHASE_COLOR[n] || "--c-train";
function hatch(svg){ const defs = el("defs", {}, svg); const p = el("pattern", {id:"hatch", width:6, height:6, patternUnits:"userSpaceOnUse", patternTransform:"rotate(45)"}, defs);
  el("rect", {width:6, height:6, fill: css("--surface")}, p); el("line", {x1:0, y1:0, x2:0, y2:6, stroke: css("--muted"), "stroke-width":2}, p); }

/* Horizontal time bars: rows [{name, t0, t1, color, quality, note}] on one time axis. */
function timeBars(svg, rows, opt){
  svg.innerHTML = ""; const W = svg.clientWidth || 800, rowH = opt.rowH || 20, T = 6, B = 22;
  const L = Math.min(opt.L || 240, Math.max(100, W * 0.38)), R = Math.min(68, Math.max(44, W * 0.12)), maxCh = Math.floor(L / 6.6);
  const H = T + B + rows.length * rowH; svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.height = H + "px";
  if (!rows.length){ el("text", {x: W/2, y: 20, "text-anchor":"middle", fill: css("--muted"), "font-size": 11.5, "font-family":"ui-monospace,Menlo,monospace"}, svg).textContent = opt.empty || "no data"; svg.style.height = "36px"; return; }
  hatch(svg);
  const t0 = Math.min(...rows.map(r => r.t0)), t1 = Math.max(...rows.map(r => r.t1)), span = Math.max(1, t1 - t0);
  const sx = t => L + (t - t0) / span * (W - L - R);
  const ticks = niceTicks(0, span/60, 6).filter(v => v * 60 <= span + 1);
  for (const v of ticks){ el("line", {x1:sx(t0+v*60), x2:sx(t0+v*60), y1:T, y2:H-B, stroke: css("--border"), "stroke-width":1}, svg);
    el("text", {x:sx(t0+v*60), y:H-6, "text-anchor":"middle", fill: css("--muted"), "font-size":10, "font-family":"ui-monospace,Menlo,monospace"}, svg).textContent = v >= 120 && Number.isInteger(v/60) ? (v/60) + "h" : v + "m"; }
  rows.forEach((r, i) => { const y = T + i * rowH;
    el("text", {x:L-8, y:y+rowH*0.68, "text-anchor":"end", fill: css(r.labelColor || "--text"), "font-size":11.5}, svg).textContent = r.name.length > maxCh ? r.name.slice(0, maxCh - 1) + "." : r.name;
    for (const seg of (r.segs || [r])){ const x = sx(seg.t0), w = Math.max(1.5, sx(seg.t1) - sx(seg.t0));
      const inferred = (seg.quality || r.quality) === "inferred";
      const g = el("rect", {x, y:y+3, width:w, height:rowH-7, fill: inferred ? "url(#hatch)" : css(seg.color || r.color), stroke: inferred ? css(seg.color || r.color) : "none", "stroke-width": inferred ? 1.5 : 0}, svg);
      g.addEventListener("mousemove", ev => showTip(ev, `<b>${esc(r.name)}</b>${seg.status ? " " + esc(seg.status) : ""}<br>${esc(fmtUTC(seg.t0))} to ${esc(fmtUTC(seg.t1))}, ${esc(fmtDur(seg.t1 - seg.t0))}${qual(seg.quality || r.quality)}${(seg.note || r.note) ? "<br><span class=muted>" + esc(seg.note || r.note) + "</span>" : ""}`));
      g.addEventListener("mouseleave", hideTip); }
    if (r.right) el("text", {x:W-R+6, y:y+rowH*0.68, fill: css("--muted"), "font-size":10.5, "font-family":"ui-monospace,Menlo,monospace"}, svg).textContent = r.right; });
}

function renderOverview(d, runs){
  const r0 = runs[0] || {};
  renderPulse(d, runs);
  const rows = [];
  for (const r of runs){ for (const p of (r.phases || [])) rows.push({name: (runs.length > 1 ? r.label + ": " : "") + p.name, t0: p.t0, t1: p.t1, color: phaseColor(p.name), quality: p.quality, note: p.note, right: fmtDur(p.t1 - p.t0)}); }
  timeBars($("c-phase"), rows, {empty: "no events before step 1 yet"});
  const st = r0.start && r0.steps && r0.steps.length ? r0.steps[0].tStart : null;
  $("n-phase").innerHTML = r0.start ? `Before step 1: <b>${esc(st ? fmtDur(st - r0.start.t) : "-")}</b> from the ${esc(r0.start.label)} to step 1's start. Hatched bars are inferred from untimed log lines (hover for the arithmetic); unaccounted is time no event explains.` : "";
  const bsvg = $("c-budget"); bsvg.innerHTML = ""; const W = bsvg.clientWidth || 800, bh = 24, L = 90, R = 10;
  const H = 8 + runs.length * (bh + 8) + 4; bsvg.setAttribute("viewBox", `0 0 ${W} ${H}`); bsvg.style.height = H + "px";
  const BC = {"before step 1":"--c-gather", "steps":"--c-train", "evals between steps":"--c-publish", "gaps between steps":"--c-wait", "tail after the last row":"--c-hold", "current step so far":"--c-gen", "unaccounted":"--c-resid"};
  runs.forEach((r, i) => { const b = r.budget || {}, el_s = b.elapsed || 0; let x = L; const y = 8 + i * (bh + 8);
    el("text", {x:L-8, y:y+bh*0.65, "text-anchor":"end", fill: css("--text"), "font-size":11.5}, bsvg).textContent = r.label;
    for (const p of (b.parts || [])){ if (!el_s) break; const w = p.s / el_s * (W - L - R); if (w <= 0) continue;
      const g = el("rect", {x, y, width: Math.max(0.5, w), height: bh, fill: css(BC[p.name] || "--c-resid")}, bsvg);
      const by = (p.by || []).map(q => `${esc(q.name)} ${esc(fmtDur(q.s))}`).join("<br>");
      g.addEventListener("mousemove", ev => showTip(ev, `<b>${esc(p.name)}</b> ${esc(fmtDur(p.s))} (${(p.s/el_s*100).toFixed(1)}%)${by ? "<br>" + by : ""}`)); g.addEventListener("mouseleave", hideTip);
      if (w > 66) el("text", {x:x+5, y:y+bh*0.65, fill: css("--base"), "font-size":10.5, "font-family":"ui-monospace,Menlo,monospace", "pointer-events":"none"}, bsvg).textContent = fmtDur(p.s);
      x += w; } });
  swatches($("l-budget"), Object.entries(BC).filter(([k]) => runs.some(r => ((r.budget||{}).parts||[]).some(p => p.name === k && p.s > 0))));
  keyCharts(d, runs);
  $("t-eval").innerHTML = "<tr><th>Run</th><th>Step</th><th>Accuracy</th><th>Delta</th><th>Mean len</th><th>Cut</th><th>Time</th></tr>" +
    runs.flatMap(r => (r.evals || []).map(e => `<tr><td>${esc(r.label)}</td><td class="num">${e.step}</td><td class="num">${num(e.accuracy)}</td><td class="num">${e.delta != null && e.step ? (e.delta >= 0 ? "+" : "") + num(e.delta) : "-"}</td><td class="num">${e.mean_len != null ? Math.round(e.mean_len) : "-"}</td><td class="num">${e.cut != null ? (e.cut*100).toFixed(1) + "%" : "-"}</td><td class="num">${fmtDur(e.eval_s)}</td></tr>`)).join("")
    + runs.flatMap(r => (r.aime || []).map(a => `<tr><td>${esc(r.label)} ${esc(a.set)}</td><td class="num">${a.step}</td><td class="num">${num(a.mean_acc)}</td><td class="muted">pass ${num(a.pass_n)}</td><td></td><td></td><td></td></tr>`)).join("");
  renderSessions(d, r0);
}

const KEY = [
  ["reward", "Reward", "step", "reward", {}], ["eval", "Eval accuracy", null, null, {}], ["steptime", "Step time (s), by class", null, null, {}],
  ["k3", "k3 (train/inference mismatch)", "step", "k3", {sci:true}], ["gap", "Logprob gap", "step", "gap", {sci:true}], ["entropy", "Entropy", "step", "entropy", {}],
  ["mean_len", "Mean length (tokens)", "step", "mean_len", {dec:0}], ["cut", "Cut at max tokens", "step", "cut", {}], ["gnorm", "Grad norm", "step", "gnorm", {}],
  ["tokens", "Tokens per step", "step", "tokens", {dec:0}], ["publish_s", "Publish (s)", "pipeline", "publish_s", {dec:1}], ["active_s", "Time to Active (s)", "pipeline", "active_s", {dec:1}],
  ["lag", "Lag", "step", "lag", {int:true, zero:true}],
];
const CORE_KEYS = new Set(["reward", "steptime"]);
function colOf(r, kind, tag){ const ex = (r.explorer || {})[kind] || (kind === "pipeline" ? (r.explorer || {}).publish : null); if (!ex || !ex.tags[tag]) return [];
  return ex.steps.map((s, i) => [s, ex.tags[tag][i]]).filter(p => p[1] != null); }
function keySeries(r, id, kind, tag){
  if (id === "tokens"){ const p = colOf(r, "step", "tokens"); return p.length ? p : colOf(r, "step", "comp_tokens"); }
  if (id === "publish_s"){
    for (const [k, t] of [["pipeline","publish_s"],["publish","publish_s"],["step","pub_s"],["step","publish_s"]]){ const p = colOf(r, k, t); if (p.length) return p; }
    return (r.steps || []).filter(x => x.parts && x.parts.publish != null).map(x => [x.step, x.parts.publish]);
  }
  if (id === "active_s"){
    for (const [k, t] of [["pipeline","active_s"],["publish","active_s"],["step","active_wait"],["step","active_s"]]){ const p = colOf(r, k, t); if (p.length) return p; }
    return (r.steps || []).filter(x => x.parts && x.parts.active != null && x.parts.active > 0).map(x => [x.step, x.parts.active]);
  }
  return colOf(r, kind, tag);
}
function keyCharts(d, runs){
  const box = $("keycharts");
  if (box.dataset.n !== String(KEY.length)){ box.dataset.n = KEY.length;
    box.innerHTML = KEY.map(k => `<section class="card" id="kcard-${k[0]}"><div class="head"><h2>${esc(k[1])}</h2><button class="mini" data-png="kc-${k[0]}">PNG</button></div><div class="mono muted" id="kv-${k[0]}" style="font-size:11.5px;margin:-4px 0 6px"></div><svg class="chart" id="kc-${k[0]}" role="img" aria-label="${esc(k[1])}"></svg><div class="legend" id="kl-${k[0]}"></div></section>`).join(""); }
  const hasSteps = runs.some(r => (r.steps || []).length > 0);
  for (const [id, title, kind, tag, opt] of KEY){ let series;
    if (id === "eval") series = runs.map(r => ({name: r.label, color: r.color, mark: true, pts: (r.evals||[]).filter(e => e.accuracy != null).map(e => [e.step, e.accuracy])}));
    else if (id === "steptime") series = runs.map((r, i) => ({name: r.label, color: r.color, dots: true, pts: (r.steps||[]).filter(x => x.total != null).map(x => [x.step, x.total, "--k-" + x.cls.replace("-", ""), x.cls + (x.bound !== "drained" ? ", " + x.bound : "")])}));
    else { series = runs.map(r => ({name: r.label, color: r.color, mark: true, pts: keySeries(r, id, kind, tag)}));
      if (runs.length === 1 && (id === "reward" || id === "k3")){ const r = runs[0], h = r.halves || [];
        const a = colOf(r, "step", tag === "reward" ? "reward_halves[0]" : "k3_halves[0]"), b = colOf(r, "step", tag === "reward" ? "reward_halves[1]" : "k3_halves[1]");
        if (a.length) series.push({name: (h[0] || "session 1"), color: "--muted", pts: a, width: 1});
        if (b.length) series.push({name: (h[1] || "session 2"), color: "--muted", dash: "4 3", pts: b, width: 1}); } }
    const hasPts = series.some(s => s.pts.length > 0);
    const card = $("kcard-" + id);
    if (card) card.style.display = (!hasSteps || CORE_KEYS.has(id) || hasPts) ? "" : "none";
    if (!hasPts && hasSteps && !CORE_KEYS.has(id)) continue;
    lineChart($("kc-" + id), series, {...opt, empty: "no data"});
    if (id === "steptime") swatches($("kl-" + id), [["first","--k-first"],["drained","--k-drained"],["pipelined","--k-pipelined"],["re-anchor","--k-reanchor"]]);
    else legend($("kl-" + id), series);
    const s0 = series[0] && series[0].pts.length ? series[0].pts : null;
    $("kv-" + id).textContent = s0 ? `latest ${opt.sci ? sci(s0[s0.length-1][1]) : num(s0[s0.length-1][1], opt.dec == null ? 3 : opt.dec)}` + (s0.length > 1 ? `, ${s0[s0.length-1][1] - s0[0][1] >= 0 ? "+" : ""}${opt.sci ? sci(s0[s0.length-1][1] - s0[0][1]) : num(s0[s0.length-1][1] - s0[0][1], opt.dec == null ? 3 : opt.dec)} vs first` : "") : ""; }
}

function renderSessions(d, r){
  const sess = r.sessions || [];
  $("revcard").style.display = (r.revisions || []).length ? "" : "none";
  const items = {}; for (const it of ((r.cost || {}).items || [])) items[it.key] = it;
  $("t-sess").innerHTML = "<tr><th>Session</th><th>State</th><th>GPU</th><th>Serving</th><th>Chain head</th><th>GPU h</th><th>Tokens, prompt / completion</th><th>Util</th><th>Completion tok per GPU h</th><th>Billed</th><th>Per M generated</th></tr>" +
    (sess.length ? sess.map(s => { const u = s.usage || {}, it = items["session:" + s.uid] || {};
      const reps = (s.replicas||[]);
      const prov = [...new Set(reps.map(x => x.provider).filter(Boolean))].join(", ");
      const drv = [...new Set(reps.map(x => x.driver).filter(Boolean))].join(", ");
      const gpu = s.label ? esc(s.label) : s.recorded && !reps.length ? '<span class="muted">replicas not recorded</span>' : gpuText(reps);
      const conds = (s.conditions||[]).map(c => `<div class="${/Drift|Stalled|Rejected|Unavailable|Failed/.test(c.reason || "") ? "err" : "muted"}" title="${esc(c.message)}">${esc(c.type)}: ${esc(c.reason)}</div>`).join("");
      const eng = s.engine && Object.keys(s.engine).length ? Object.entries(s.engine).map(([k,v])=>`${esc(k)} ${esc(v)}`).join(", ") : "";
      const gh = u.gpuHours != null ? u.gpuHours : it.units;
      const per = gh && u.completionTokens != null ? u.completionTokens / gh : null;
      const amt = it.billed != null ? it.billed : it.incurred;
      const perM = amt != null && u.completionTokens ? amt / (u.completionTokens / 1e6) : null;
      const rec = s.recorded ? `<div class="muted" title="${esc(s.recorded.source)}">recorded ${esc(fmtDayUTC(s.recorded.t))}</div>` : "";
      return `<tr><td class="mono" title="${esc(s.uid)}">${esc(s.short)}${rec}</td><td>${badge(s.state)}${conds}</td>`+
        `<td>${gpu}${reps.length > 1 ? ` <span class="muted">x ${reps.length}</span>` : s.replicasWanted ? ` <span class="muted">x ${s.replicasWanted}</span>` : ""}${prov ? `<div class="muted">${esc(prov)}</div>` : ""}${drv ? `<div class="muted">driver ${esc(drv)}</div>` : ""}${s.gone ? "" : waitNote(reps)}</td>`+
        `<td>${esc(s.quantization||s.logprobsMode||"-")}${eng ? `<div class="muted">${eng}</div>` : ""}</td><td class="mono">${esc(s.chainHead||"-")}</td>`+
        `<td class="num">${num(gh,1)}${u.gpuHoursSource ? `<div class="muted">${esc(u.gpuHoursSource)}</div>` : ""}</td>`+
        `<td class="num">${u.promptTokens != null ? int(u.promptTokens) + " / " + int(u.completionTokens||0) : "-"}</td>`+
        `<td class="num">${u.samplingUtilization != null ? Math.round(u.samplingUtilization*100) + "%" : "-"}</td>`+
        `<td class="num">${per != null ? int(per) : "-"}</td>`+
        `<td class="num">${it.billed != null ? usd(it.billed) : costCell(u)}</td>`+
        `<td class="num">${perM != null ? usd(perM) + `<div class="muted">${it.billed != null ? "billed" : esc(it.incurred_quality || "")}</div>` : "-"}</td></tr>`; }).join("")
     : `<tr><td colspan="11" class="muted">${r.policy == null ? "no API view and nothing recorded for this run" : "no sessions yet" + (r.discovered ? " (the usage list shows a new session about 60 s after it starts)" : "")}</td></tr>`);
  colPicker("sess", "run");
  $("n-sess").textContent = (r.discovered ? "Sessions from the usage list for this policy and the run's session_create events; pass sessions= to pin them. " : "")
    + ((r.recorded || []).length ? "Recorded, not live: " + r.recorded.join("; ") + ". " : "")
    + "Util: share of each replica's lifetime with at least one sequence generating. Per M generated: billed (the platform bills one replica per session) or incurred, per million completion tokens."
    + (d.gpuHourly != null ? ` Cost marked est. is GPU hours at ${rateText(d)}.` : "");
  const allRevs = r.revisions || [], revs = allRevs.filter(x => x.state !== "older"), older = allRevs.filter(x => x.state === "older");
  $("t-rev").innerHTML = "<tr><th>Revision</th><th>State</th><th>Probe, k3 max</th><th>Submitted</th><th>To Active</th></tr>" +
    (revs.length || older.length ? revs.map(x => `<tr><td class="mono">${esc(x.revision)}${x.servedBy && x.servedBy.length ? ` <span class="muted">head of ${esc(x.servedBy.join(", "))}</span>` : ""}</td>`+
      `<td>${badge(x.state)}</td>`+
      `<td class="num">${x.probe ? `${badge(x.probe.status)} ${x.probe.k3Max != null ? Number(x.probe.k3Max).toExponential(1) : ""}` : '<span class="muted">-</span>'}</td>`+
      `<td class="muted num">${x.submittedAt ? esc(new Date(tsec(x.submittedAt)*1000).toLocaleTimeString()) : "-"}</td><td class="num">${toActive(x)}</td></tr>`).join("") +
      (older.length ? `<tr><td colspan="5" class="muted">older (no longer served, 404): <span class="mono">${esc(older.map(x=>x.revision).join(", "))}</span></td></tr>` : "")
     : '<tr><td colspan="5" class="muted">none yet</td></tr>');
}

function runSel(id, runs){ const s = $(id); const want = runs.map(r => r.label).join("|");
  if (s.dataset.k !== want){ s.dataset.k = want; s.innerHTML = runs.map((r, i) => `<option value="${i}">${esc(r.label)}</option>`).join(""); s.onchange = () => last && render(last); }
  return runs[+s.value || 0] || runs[0]; }

const WF = [["wait","--c-wait","wait for batch"],["train","--c-train","train"],["gather","--c-gather","gather"],["publish","--c-publish","publish"],["hold","--c-hold","hold"],["active","--c-active","Active"]];
function renderSteps(d, runs){
  const r = runSel("st-run", runs) || {};
  const steps = (r.steps || []).slice().reverse();
  $("st-note").textContent = steps.length ? `${steps.length} steps; total ${fmtDur(steps.reduce((a, x) => a + (x.total || 0), 0))}` : "";
  swatches($("l-wf"), WF.map(w => [w[2], w[1]]).concat([["residual", "--c-resid"], ["next batch generation", "--c-gen"]]));
  const svg = $("c-wf"); svg.innerHTML = ""; const W = svg.clientWidth || 900, rowH = 17, L = 150, R = 60;
  const H = 6 + steps.length * rowH + 4; svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.height = Math.max(40, H) + "px";
  const maxT = Math.max(1, ...steps.map(x => Math.max(x.total || 0, (x.parts.wait || 0) + (x.overlap != null ? 0 : 0) + (x.nextGen || 0))));
  const sx = v => L + v / maxT * (W - L - R);
  steps.forEach((x, i) => { const y = 6 + i * rowH;
    el("text", {x:L-8, y:y+11, "text-anchor":"end", fill: css("--k-" + x.cls.replace("-", "")), "font-size":10.5, "font-family":"ui-monospace,Menlo,monospace"}, svg).textContent =
      `${x.step} ${x.cls === "pipelined" ? (x.bound === "gen-bound" ? "gen-bound" : "") : x.cls}${x.tags.includes("after-eval") ? " +eval" : ""}`;
    let acc = 0;
    for (const [k, c] of WF){ const v = x.parts[k] || 0; if (v <= 0) continue;
      const g = el("rect", {x:sx(acc), y:y+1, width:Math.max(0.5, sx(acc+v)-sx(acc)), height:rowH-7, fill: css(c)}, svg);
      g.addEventListener("mousemove", ev => showTip(ev, stepTip(x))); g.addEventListener("mouseleave", hideTip); acc += v; }
    if ((x.resid || 0) > 0){ el("rect", {x:sx(acc), y:y+1, width:Math.max(0.5, sx(acc + x.resid)-sx(acc)), height:rowH-7, fill: css("--c-resid")}, svg); }
    if (x.nextGen){ const start = (x.parts.wait || 0) + (x.parts.train || 0) + (x.parts.gather || 0) + (x.parts.publish || 0) + (x.parts.hold || 0) - (x.overlap || 0) - (x.parts.hold || 0);
      const s0 = Math.max(0, x.overlap != null ? (x.parts.wait || 0) : start);
      el("rect", {x:sx(s0), y:y+rowH-5, width:Math.max(0.5, sx(s0 + x.nextGen) - sx(s0)), height:2, fill: css("--c-gen")}, svg); }
    el("text", {x:W-R+6, y:y+11, fill: css(x.outlier && !x.outlier.explained ? "--accent" : "--muted"), "font-size":10.5, "font-family":"ui-monospace,Menlo,monospace"}, svg).textContent = x.total != null ? Math.round(x.total) + "s" : "";
  });
  const series = [{name: r.label, color: r.color, dots: true, pts: (r.steps||[]).filter(x => x.total != null).map(x => [x.step, x.total, "--k-" + x.cls.replace("-", ""), x.cls])}];
  lineChart($("c-steptime"), series, {dec: 0, zero: true});
  swatches($("l-steptime"), [["first","--k-first"],["drained","--k-drained"],["pipelined","--k-pipelined"],["re-anchor","--k-reanchor"]]);
  const cl = r.classes || {};
  $("t-cls").innerHTML = "<tr><th>Class</th><th>N</th><th>p50</th><th>p90</th><th>Max</th></tr>" + Object.entries(cl).map(([k, v]) =>
    `<tr><td>${badge(k)}</td><td class="num">${v.n}</td><td class="num">${Math.round(v.p50)}</td><td class="num">${Math.round(v.p90)}</td><td class="num">${Math.round(v.max)}</td></tr>`).join("");
  const gb = (r.steps || []).filter(x => x.bound === "gen-bound").map(x => x.step);
  $("n-cls").textContent = `Gen-bound pipelined steps: ${gb.length}${gb.length ? " (" + gb.join(", ") + ")" : ""}. After-eval is a tag: the step after an eval, its wall gap holds the eval.`;
  const outs = (r.steps || []).filter(x => x.outlier);
  $("t-out").innerHTML = "<tr><th>Step</th><th>Class</th><th>Total</th><th>Over the median</th><th>Explanation</th></tr>" + (outs.length ? outs.map(x =>
    `<tr><td class="num">${x.step}</td><td>${badge(x.cls)}</td><td class="num">${Math.round(x.total)} s</td><td class="num">+${Math.round(x.outlier.excess)} s</td><td>${esc(x.outlier.text)}${x.outlier.explained ? ' <span class="muted">(explained)</span>' : ""}</td></tr>`).join("")
    : '<tr><td colspan="5" class="muted">none</td></tr>');
  const sr = (r.stepRows || []).slice(-10).reverse(), h = r.halves || ["session 1", "session 2"];
  const hv = (v, i, f) => Array.isArray(v) && v[i] != null ? f(v[i]) : "-";
  const hasHalves = sr.some(x => Array.isArray(x.reward_halves) || Array.isArray(x.k3_halves));
  if (hasHalves){
    const two = (lbl) => `<th>${lbl}, ${esc(h[0] || "1")}</th><th>${lbl}, ${esc(h[1] || "2")}</th>`;
    $("t-half").innerHTML = `<tr><th>Step</th>${two("Reward")}${two("k3")}${two("Mean len")}${two("Cut")}${two("Tokens")}</tr>` + sr.map(x =>
      `<tr><td class="num">${x.step}</td><td class="num">${hv(x.reward_halves, 0, v => num(v))}</td><td class="num">${hv(x.reward_halves, 1, v => num(v))}</td>`+
      `<td class="num">${hv(x.k3_halves, 0, sci)}</td><td class="num">${hv(x.k3_halves, 1, sci)}</td><td class="num">${hv(x.len_halves, 0, v => Math.round(v))}</td><td class="num">${hv(x.len_halves, 1, v => Math.round(v))}</td>`+
      `<td class="num">${hv(x.cut_halves, 0, v => (v*100).toFixed(0) + "%")}</td><td class="num">${hv(x.cut_halves, 1, v => (v*100).toFixed(0) + "%")}</td><td class="num">${hv(x.tokens_halves, 0, int)}</td><td class="num">${hv(x.tokens_halves, 1, int)}</td></tr>`).join("");
  } else {
    $("t-half").innerHTML = `<tr><th>Step</th><th>Reward</th><th>Lag</th><th>Served</th><th>Gap / k3</th><th>Gen s</th><th>Train s</th><th>Pub s</th><th>Patch</th><th>Tokens</th></tr>` + (sr.length ? sr.map(x =>
      `<tr><td class="num">${x.step}</td><td class="num">${x.reward != null ? num(x.reward, 3) : "-"}</td><td class="num">${x.lag != null ? x.lag : "-"}</td>`+
      `<td class="mono">${esc(x.served || "-")}</td><td class="num">${x.k3 != null ? sci(x.k3) : (x.gap != null ? num(x.gap, 4) : "-")}</td>`+
      `<td class="num">${x.gen_s != null ? num(x.gen_s, 1) : "-"}</td><td class="num">${x.train_s != null ? num(x.train_s, 1) : "-"}</td>`+
      `<td class="num">${(x.pub_s ?? x.publish_s) != null ? num(x.pub_s ?? x.publish_s, 1) : "-"}</td>`+
      `<td class="num">${x.rev_bytes != null ? fmtMB(x.rev_bytes / 1e6) : "-"}</td><td class="num">${x.comp_tokens != null ? int(x.comp_tokens) : "-"}</td></tr>`).join("")
      : '<tr><td colspan="10" class="muted">no steps yet</td></tr>');
  }
}
function stepTip(x){ const p = x.parts, pr = x.profile || {};
  return `<b>step ${x.step}</b> ${esc(x.cls)}${x.bound !== "drained" ? ", " + esc(x.bound) : ""}${x.tags.length ? " (" + esc(x.tags.join(", ")) + ")" : ""}<br>total ${fmtDur(x.total)}`+
    WF.map(([k,,n]) => p[k] ? `<br>${esc(n)} ${fmtDur(p[k])}` : "").join("") + (x.resid != null ? `<br>residual ${num(x.resid, 1)} s` : "")+
    (x.nextGen ? `<br>next batch gen ${fmtDur(x.nextGen)}, overlapped ${fmtDur(x.overlap)}` : "")+
    (Object.keys(pr).length ? "<br>profile: " + Object.entries(pr).map(([k, v]) => `${esc(k.replace("_s", ""))} ${Math.round(v)}s`).join(", ") : "")+
    (x.outlier ? `<br><span class="err">${esc(x.outlier.text)}</span>` : ""); }

const STATUS_COLOR = s => { s = String(s || "").toLowerCase(); return s === "listed" || s === "pending" || /schedul/.test(s) ? "--c-resid" : s === "placed" || /provision|configur|join|validat/.test(s) ? "--c-wait"
  : /pull/.test(s) ? "--c-gen" : /load/.test(s) ? "--c-publish" : /ready|running|active/.test(s) ? "--c-active" : s === "gone" || /unavail|fail/.test(s) ? "--c-hold" : "--c-gather"; };
function renderStartup(d, runs){
  const box = $("startup"); let html = "";
  runs.forEach((r, ri) => { const su = r.startup || [];
    html += `<section class="card" style="margin-bottom:14px"><div class="head"><h2>${esc(r.label)}: sessions, create to ready</h2><button class="mini" data-png="su-${ri}">PNG</button></div>`;
    if (!su.length){ html += '<div class="muted">No session events for this run.</div></section>'; return; }
    html += '<div class="chips">' + su.map(s => `<span><span class="muted">${esc(s.short)} ${esc(s.gpu || "")}</span> ${s.toFirst != null ? `to first replica ${esc(s.firstKind)} <b>${fmtDur(s.toFirst)}</b>` : `<span class="muted">first replica not recorded</span>`}, to all ready <b>${fmtDur(s.toAll)}</b>${s.slowest ? `, slowest <span class="mono">${esc(s.slowest.short)}</span> ${fmtDur(s.slowest.s)} (${esc(s.slowest.by)})` : ""}${qual(s.quality)}</span>`).join("") + "</div>";
    html += `<svg class="bars" id="su-${ri}"></svg>`;
    const noRep = su.every(s => !s.replicas.length);
    html += `<div class="legend" id="sul-${ri}"></div><div class="note">${noRep ? "This run's trainer recorded no replica events (older trainer): only the session bars, inferred from untimed lines. From the next run the trainer polls every session while it waits and writes each replica's transitions." : "Replica rows: listed (in the session, no GPU node yet), placed (on a GPU node: provisioning, pulling and loading), then any state the API reports, until the session is ready. Times are when a poll saw the change" + (su[0].pollS ? ` (every ${su[0].pollS} s)` : "") + "."}</div>`;
    for (const s of su){
      const sc = (s.conditions || []).filter(c => c.type === "Startup" && !c.cleared && c.t != null);
      if (sc.length && s.created != null){
        const endT = s.ready != null ? s.ready : nowOf(d);
        html += `<div class="chips" style="margin-top:8px">` + sc.map((c, idx) => {
          const nextT = idx + 1 < sc.length ? sc[idx + 1].t : endT;
          const dur = nextT != null ? Math.max(0, nextT - c.t) : null;
          const at = Math.max(0, c.t - s.created);
          return `<span><b class="mono">${esc(c.reason)}</b> ${dur != null ? fmtDur(dur) : ""} <span class="muted">(@ ${fmtDur(at)})</span></span>`;
        }).join("") + `</div>`;
      }
    }
    const conds = su.flatMap(s => s.conditions.map(c => ({...c, s: s.short})));
    if (conds.length) html += "<h3>Conditions</h3><table><tr><th>Time</th><th>Session</th><th>Condition</th><th>Message</th></tr>" + conds.map(c => `<tr><td class="num">${esc(fmtUTC(c.t))}</td><td class="mono">${esc(c.s)}</td><td class="${/Unavailable|Failed|Drift|Stalled|Rejected/.test(c.reason || "") ? "err" : ""}">${esc(c.type)} ${esc(c.reason)}${c.cleared ? " cleared" : ""}</td><td class="muted">${esc(c.message || "")}</td></tr>`).join("") + "</table>";
    html += "</section>"; });
  box.innerHTML = html;
  runs.forEach((r, ri) => { const su = r.startup || []; if (!su.length) return; const rows = [];
    for (const s of su){ const end = s.ready != null ? s.ready : nowOf(d);
      if (s.created != null) rows.push({name: `session ${s.short} ${s.gpu || ""}`, t0: s.created, t1: end, color: "--c-wait", quality: s.quality, note: s.ready == null ? "not ready yet" : "", right: fmtDur(end - s.created)});
      for (const rep of s.replicas){ const segs = rep.segments.map(g => ({t0: g.t0, t1: g.t1 == null ? end : g.t1, color: STATUS_COLOR(g.status), status: g.status, quality: s.quality}));
        if (segs.length) rows.push({name: `  ${rep.short} ${rep.provider || ""}`, t0: segs[0].t0, t1: segs[segs.length-1].t1, segs, labelColor: "--muted", right: rep.placed != null && s.created != null ? fmtDur(rep.placed - s.created) : ""}); } }
    timeBars($("su-" + ri), rows, {rowH: 16, L: 200});
    swatches($("sul-" + ri), [["listed","--c-resid"],["placed","--c-wait"],["pulling","--c-gen"],["loading","--c-publish"],["ready","--c-active"],["gone","--c-hold"]]); });
}

function renderCost(d, runs){
  let warn = "", rows = "", notes = "";
  const money = (v, src, q) => v == null ? '<span class="muted">unknown</span>' : `<b>${usd(v)}</b>${q && q !== "exact" ? ` <span class="q">${esc(q)}</span>` : ""}<div class="muted">${esc(src || "")}</div>`;
  for (const r of runs){ const c = r.cost || {};
    warn += (c.warnings || []).map(w => `<div class="warnl">${esc(r.label)}: ${esc(w)}</div>`).join("");
    rows += (c.items || []).map(it => { const u = it.unbilled;
      return `<tr><td>${esc(r.label)}</td><td>${esc(it.what)}${it.warning ? ` <span class="err">${esc(it.warning)}</span>` : ""}${it.note ? `<div class="muted">${esc(it.note)}</div>` : ""}</td>`+
      `<td class="num">${it.units != null ? num(it.units, 2) + " " + esc(it.unit) : "-"}${it.units_source ? `<div class="muted">${esc(it.units_source)}</div>` : ""}</td>`+
      `<td class="num">${it.rate != null ? "$" + num(it.rate, 3) + (it.unit === "GPU h" ? "/GPU h" : "/h") : "-"}<div class="muted">${esc(it.rate_source || "")}</div></td>`+
      `<td class="num">${it.start != null ? esc(fmtDayUTC(it.start)) : "-"}<div>${it.end != null ? esc(fmtDayUTC(it.end)) : it.running ? "running" : "-"}</div></td>`+
      `<td class="num">${money(it.billed, it.billed_source, "exact")}${it.billing && it.billing.t1 ? `<div class="muted">billing ${esc(fmtUTC(it.billing.t0))} to ${esc(fmtUTC(it.billing.t1))}</div>` : ""}</td>`+
      `<td class="num">${money(it.incurred, it.incurred_source, it.incurred_quality)}</td>`+
      `<td class="num">${u ? `<span class="err">${esc(fmtUTC(u.t0))} to ${esc(fmtUTC(u.t1))}</span><div>${num(u.hours, 2)} h${u.amount != null ? ", " + usd(u.amount) : ""}</div>` : '<span class="muted">-</span>'}</td></tr>`; }).join("");
    rows += `<tr><td>${esc(r.label)}</td><td><b>total</b></td><td></td><td class="num">${c.burnPerH ? "$" + num(c.burnPerH, 2) + "/h now" : ""}</td><td></td>`+
      `<td class="num">${money(c.billed, "billed", c.billedQuality)}</td><td class="num">${money(c.incurred, "incurred", c.incurredQuality)}${c.projected != null ? `<div class="muted">projected ${usd(c.projected)}</div>` : ""}</td>`+
      `<td class="num">${c.unbilledAmount != null ? `<b class="err">${usd(c.unbilledAmount)}</b>` : '<span class="muted">-</span>'}</td></tr>`;
    notes += `${esc(r.label)}: ` + [c.perStep != null ? `${usd(c.perStep)} per step` : null, c.perMTok != null ? `${usd(c.perMTok)} per million trained tokens` : null, c.perEval != null ? `${usd(c.perEval)} per eval point` : null].filter(Boolean).join(", ") + " (from the headline: billed where known, else incurred). "; }
  $("co-warn").innerHTML = warn;
  $("t-cost").innerHTML = "<tr><th>Run</th><th>Item</th><th>Units</th><th>Rate</th><th>Start, end</th><th>Billed</th><th>Incurred</th><th>Unbilled window</th></tr>" + rows;
  $("n-cost").innerHTML = notes + "<br>Billed: what billing took (the rental history, or the live accumulated cost while it runs). Incurred: the rental's own rate times its runtime, from its creation to its real stop. Unbilled: billing stopped for lack of credits while the rental or session kept running. Sessions are billed as one replica by the platform; their GPU-hours and an incurred amount (the API's costUsd when it sends one, else your or the market rate) stand beside it. Each item is counted once (by its key). Not counted: bucket storage and egress, this laptop.";
}

/* Explorer (D14): every numeric field of every kind, run overlay, step or time axis, log, EMA smoothing, lazy render. */
let exSel = null;
function loadSel(){ try { return JSON.parse(localStorage.getItem("rl_watch.ex") || "null"); } catch (e){ return null; } }
function saveSel(){ try { localStorage.setItem("rl_watch.ex", JSON.stringify([...exSel])); } catch (e){} }
const exObs = "IntersectionObserver" in window ? new IntersectionObserver(es => { for (const e of es) if (e.isIntersecting && last){ e.target.dataset.vis = "1"; drawEx(e.target.dataset.tag); } }, {rootMargin: "200px"}) : null;
function ema(pts, a){ if (!a) return pts; let m = null; return pts.map(p => { m = m == null ? p[1] : a * m + (1 - a) * p[1]; return [p[0], m]; }); }
function renderExplorer(d, runs){
  const tags = new Set(); for (const r of runs) for (const [k, ex] of Object.entries(r.explorer || {})) for (const t of Object.keys(ex.tags)) tags.add(k + "/" + t);
  const all = [...tags].sort();
  if (!exSel) exSel = new Set((loadSel() || ["step/reward", "step/k3", "pipeline/total_s", "eval/accuracy"]).filter(t => tags.has(t)));
  const f = ($("ex-filter").value || "").toLowerCase();
  const groups = {}; for (const t of all){ if (f && !t.toLowerCase().includes(f)) continue; const k = t.split("/")[0]; (groups[k] = groups[k] || []).push(t); }
  const key = JSON.stringify([f, all.length]);
  if ($("ex-tags").dataset.k !== key){ $("ex-tags").dataset.k = key;
    $("ex-tags").innerHTML = Object.entries(groups).map(([k, ts]) => `<div class="lbl k">${esc(k)} (${ts.length})</div>` + ts.map(t => `<label><input type="checkbox" data-tag="${esc(t)}"${exSel.has(t) ? " checked" : ""}>${esc(t.slice(k.length + 1))}</label>`).join("")).join("") || '<div class="muted">no numeric fields yet</div>'; }
  const want = [...exSel].filter(t => tags.has(t)).join("|");
  const cbox = $("ex-charts");
  if (cbox.dataset.k !== want){ cbox.dataset.k = want;
    cbox.innerHTML = [...exSel].filter(t => tags.has(t)).map(t => `<section class="card" data-tag="${esc(t)}"><div class="head"><h2>${esc(t)}</h2><button class="mini" data-png="ex-${esc(t)}">PNG</button></div><div class="mono muted" style="font-size:11.5px;margin:-4px 0 6px" id="exv-${esc(t)}"></div><svg class="chart" id="ex-${esc(t)}"></svg><div class="legend" id="exl-${esc(t)}"></div></section>`).join("") || '<div class="muted">pick tags on the left</div>';
    for (const s of cbox.querySelectorAll("section[data-tag]")) exObs ? exObs.observe(s) : (s.dataset.vis = "1"); }
  for (const s of cbox.querySelectorAll("section[data-tag]")) if (s.dataset.vis === "1" || !exObs) drawEx(s.dataset.tag);
}
function drawEx(tag){ const d = last; if (!d || !d.runs) return; const runs = d.runs, [kind, ...rest] = tag.split("/"), field = rest.join("/");
  const xm = $("ex-x").value, a = +$("ex-s").value;
  const series = runs.map(r => { const ex = (r.explorer || {})[kind]; if (!ex || !ex.tags[field]) return {name: r.label, color: r.color, pts: []};
    const st = r.start ? r.start.t : null;
    let pts = ex.steps.map((s, i) => [xm === "step" ? s : ex.t[i] == null ? null : xm === "hours" ? (st != null ? (ex.t[i] - st)/3600 : null) : ex.t[i], ex.tags[field][i]]).filter(p => p[0] != null && p[1] != null);
    pts.sort((p, q) => p[0] - q[0]);
    return {name: r.label, color: r.color, mark: true, pts: ema(pts, a)}; });
  const svg = $("ex-" + tag); if (!svg) return;
  lineChart(svg, series, {log: $("ex-y").value === "log", sci: true, xname: xm === "step" ? "step" : xm === "hours" ? "h" : "",
    xfmt: xm === "time" ? (v => fmtUTC(v).slice(0, 5)) : xm === "hours" ? (v => (+v).toFixed(1)) : undefined});
  legend($("exl-" + tag), series);
  const s0 = series[0].pts; $("exv-" + tag).textContent = s0.length ? `latest ${sci(s0[s0.length-1][1])}` + (s0.length > 1 ? `, ${sci(s0[s0.length-1][1] - s0[0][1])} vs first` : "") : "";
}
$("ex-tags").addEventListener("change", e => { const t = e.target.dataset.tag; if (!t) return; if (e.target.checked) exSel.add(t); else exSel.delete(t); saveSel(); last && render(last); });
for (const id of ["ex-x", "ex-y"]) $(id).addEventListener("change", () => { $("ex-charts").dataset.k = ""; last && render(last); });
$("ex-s").addEventListener("input", () => { $("ex-sv").textContent = (+$("ex-s").value).toFixed(2); $("ex-charts").dataset.k = ""; last && render(last); });
$("ex-filter").addEventListener("input", () => last && render(last));

function renderAbout(d, runs){
  const keys = [...new Set(runs.flatMap(r => Object.keys(r.config || {}).concat(Object.keys(r.meta || {}).map(k => "meta." + k))))].sort();
  const val = (r, k) => k.startsWith("meta.") ? (r.meta || {})[k.slice(5)] : (r.config || {})[k];
  $("t-about").innerHTML = "<tr><th>Setting</th>" + runs.map(r => `<th>${esc(r.label)}</th>`).join("") + "</tr>" + keys.map(k => { const vs = runs.map(r => val(r, k));
    const diff = runs.length > 1 && new Set(vs.map(v => JSON.stringify(v))).size > 1;
    return `<tr><td class="mono">${esc(k)}</td>` + vs.map(v => `<td class="mono"${diff ? ' style="color:var(--accent)"' : ""}>${esc(v == null ? "-" : v)}</td>`).join("") + "</tr>"; }).join("");
  const p = (d.pairs || [])[0];
  $("paircard").style.display = p ? "" : "none";
  if (p) $("pair").innerHTML = `<div class="note">${esc(p.b)} minus ${esc(p.a)} at matching steps.</div><div class="scroll"><table><tr><th>Step</th><th>Reward</th><th>k3</th><th>Step time</th><th>Eval</th></tr>` +
    p.rows.slice(-30).reverse().map(x => `<tr><td class="num">${x.step}</td><td class="num">${x.reward != null ? num(x.reward) : "-"}</td><td class="num">${sci(x.k3)}</td><td class="num">${x.total_s != null ? Math.round(x.total_s) + " s" : "-"}</td><td class="num">${x.eval != null ? num(x.eval) : "-"}</td></tr>`).join("") + "</table></div>" +
    "<h3>Config diff</h3>" + (Object.keys(p.configDiff).length ? "<table>" + Object.entries(p.configDiff).map(([k, v]) => `<tr><td class="mono">${esc(k)}</td><td class="mono">${esc(v[0])}</td><td class="mono">${esc(v[1])}</td></tr>`).join("") + "</table>" : '<div class="muted">none</div>');
  $("ab-src").innerHTML = runs.map(r => `<h3>${esc(r.label)}</h3><table><tr><th>Source</th><th>Where</th><th>Newest line</th><th>Lines</th><th>Bad</th><th>Re-read</th></tr>` +
    (r.sources || []).map(s => `<tr><td>${esc(s.name)}</td><td class="mono">${esc(s.where || "")}</td><td class="num">${s.changedAt ? fmtDur(d.now - s.changedAt) + " old" : "-"}</td><td class="num">${s.lines ?? "-"}</td><td class="num">${s.badLines ?? "-"}</td><td class="num">${s.resets ? s.resets - 1 : 0}</td></tr>`).join("") + "</table>" +
    (Object.keys(r.rewrites || {}).length ? `<div class="note">Rows written more than once: ${esc(Object.entries(r.rewrites).map(([k, n]) => k + " x" + (n + 1)).join(", "))}</div>` : "") +
    (r.skew ? `<div class="note">${esc(r.skew.text)}</div>` : "")).join("") +
    (d.info || []).map(i => `<div class="warnl">${esc(i)}</div>`).join("") +
    '<div class="note">What is estimated: rate x hours for rentals without a reported total (a reported $0.00 for a long rental is not used), session dollars from your rate or the market rate. Inferred: phases of runs whose logs carry no times. Not counted: bucket storage and egress, this laptop.</div>';
}

function renderCommon(d){
  const errs = (d.errors || []).slice();
  for (const r of d.runs || []) for (const s of r.sources || []) if (s.error && s.error !== "metrics file not there yet") errs.push(`${r.label} ${s.name}: ${s.error}`);
  $("errs").style.display = errs.length ? "" : "none"; $("errl").innerHTML = errs.map(esc).join("<br>");
  $("ver").textContent = "tplr-sdk " + (d.version || "(source)");
  const bad = (d.runs || []).reduce((a, r) => a + (r.badLines || 0), 0);
  $("mfoot").textContent = bad ? `${bad} unreadable metrics line(s) skipped` : "";
}
function clock(){ const t = Date.now()/1000; $("clock").textContent = `${fmtUTC(t)} UTC · ${fmtLocal(t)}`;
  if (last && last.runs && !SNAP) for (const r of last.runs){ const e = document.querySelector(`[data-el="${CSS.escape(r.label)}"]`); if (e && r.state === "running") e.textContent = fmtDur(elapsedOf(r, last)); }
  if (last && last.runs && last.runs[0] && last.runs[0].state === "running" && !SNAP) $("k-el").textContent = fmtDur(elapsedOf(last.runs[0], last)); }
async function tick(){
  try { const r = await fetch("/api/state", {cache:"no-store"}); render(await r.json()); }
  catch (e){ $("status").textContent = "server not reachable, retrying"; $("dot").className = "live off"; document.body.classList.remove("is-live"); }
}
curTab = (location.hash.match(/tab=(\w+)/) || [])[1] || loadTab(); for (const b of $("tabs").querySelectorAll("button")) b.classList.toggle("on", b.dataset.tab === curTab);
for (const s of document.querySelectorAll(".tab")) s.classList.toggle("on", s.id === "tab-" + curTab);
if (SNAP){ render(SNAP); } else { tick(); setInterval(tick, POLL_MS); }
setInterval(clock, 1000); clock();
let rz; window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => { if (last){ $("ex-charts").dataset.k = ""; render(last); } }, 150); });
</script>
</body></html>
"""


# The command line that started the page, when it was started from one: the
# page shows it instead of the equivalent ``tplr.rl.watch(...)`` call.
_cli_command: Optional[str] = None


def _command_line(argv: list) -> str:
    """``python -m tplr.rl_watch ...``, or ``python rl_watch.py ...``
    when this file was run directly (a copy outside the SDK)."""
    import shlex  # noqa: PLC0415
    import sys  # noqa: PLC0415

    main_mod = sys.modules.get("__main__")
    as_script = getattr(main_mod, "__spec__", None) is None and os.path.realpath(
        getattr(main_mod, "__file__", "") or ""
    ) == os.path.realpath(__file__)
    head = ["python", os.path.basename(__file__)] if as_script else ["python", "-m", "tplr.rl_watch"]
    return shlex.join(head + list(argv))


def _rate_arg(v: str) -> Any:
    try:
        return float(v)
    except ValueError:
        parse_gpu_hourly(v)  # refuses a bad one here, with argparse's message
        return v


def main(argv: Optional[list] = None) -> None:
    """``python -m tplr.rl_watch [policy]``: serve the page until Ctrl-C."""
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser(
        prog="python -m tplr.rl_watch",
        description="A local, read-only page for BYOT: one run live, or every "
        "rollout session of the account.",
        epilog="Signs in like the SDK: TPLR_API_TOKEN, else the CLI login. "
        "TPLR_API_URL picks the API (staging: https://api-staging.basilica.ai).",
    )
    ap.add_argument(
        "policy", nargs="?", help="a run's policy; without it, every session of the account"
    )
    ap.add_argument("--metrics", help="the trainer's metrics file (run page only); events.jsonl and notes.md next to it are read too")
    ap.add_argument("--steps", type=int, help="planned steps, for the ETA (run page only)")
    ap.add_argument(
        "--gpu-hourly",
        type=_rate_arg,
        metavar="USD",
        help="price per GPU-hour, one number or per type (A100=1.29,H100=2.49): estimates session cost where the API reports none",
    )
    ap.add_argument("--export", metavar="FILE.html", help="write a share-redacted snapshot after the first poll and exit")
    ap.add_argument("--port", type=int, default=8765, help="local port (default 8765)")
    ap.add_argument("--open", action="store_true", help="open the page in the browser")
    a = ap.parse_args(argv)
    global _cli_command  # noqa: PLW0603
    import sys  # noqa: PLC0415

    _cli_command = _command_line(sys.argv[1:] if argv is None else argv)
    page = watch(
        a.policy,
        metrics=a.metrics,
        steps=a.steps,
        gpu_hourly=a.gpu_hourly,
        port=0 if a.export else a.port,
        open_browser=a.open and not a.export,
        block=not a.export,
    )
    if a.export and page is not None:
        export_after_first_poll(page, a.export)


def export_after_first_poll(page: "RunPage", path: str, timeout: float = 60.0) -> str:
    """Wait for the first state, write the snapshot, stop the page."""
    deadline = time.monotonic() + timeout
    try:
        while page.state().get("loading") and time.monotonic() < deadline:
            time.sleep(0.1)
        page.export(path)
        print(f"snapshot written: {path}", flush=True)
        return path
    finally:
        page.stop()


if __name__ == "__main__":
    main()
