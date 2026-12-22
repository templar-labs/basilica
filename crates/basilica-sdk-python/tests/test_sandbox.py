"""basilica.sandbox front-end tests against a fake native core.

The fake mirrors the compiled core's contract: every method takes a
``callback(ok, value)`` that is invoked once from ANOTHER thread (the core
calls back from its tokio workers) and returns a task with ``abort()``.
These tests cover the async/sync bridge, request shaping, event decoding
and error mapping without the extension; test_sandbox_rest.py runs the
real core against a local HTTP server.
"""

import asyncio
import json
import threading
import time

import pytest

from basilica.exceptions import (
    AuthenticationError,
    AuthorizationError,
    InsufficientBalanceError,
    NetworkError,
    RateLimitError,
    SandboxDisconnected,
    SandboxError,
    SandboxNotFound,
    SandboxOperationError,
    SandboxTimeout,
    ValidationError,
)
from basilica.sandbox import (
    MAX_EXEC_TIMEOUT_SECONDS,
    ExecResult,
    FileInfo,
    Sandbox,
    Sandboxes,
    _error_from_native,
)

SB = "sb-0123456789abcdef"


def sandbox_json(phase="running", **extra):
    body = {
        "id": SB,
        "profile": "agent",
        "phase": phase,
        "image": "img@sha256:00",
        "cpu": "1",
        "memory": "2Gi",
        "ephemeral_storage": "10Gi",
        "network": "none",
        "ttl_seconds": 3600,
        "idle_timeout_seconds": 900,
        "host": f"{SB}.sandbox.example.com",
        "created_at": "2026-11-06T00:00:00Z",
        "expires_at": "2026-11-06T01:00:00Z",
        "future_field": {"kept": True},
    }
    body.update(extra)
    return json.dumps(body)


class FakeTask:
    def __init__(self):
        self.aborted = False

    def abort(self):
        self.aborted = True


class FakeCore:
    """Records calls; answers each from a background thread."""

    def __init__(self):
        self.calls = []
        self.tasks = []
        self.answers = {}  # method -> list of (ok, value) or callable
        self.hold = set()  # methods that never answer (until aborted)

    def _answer(self, method, args, cb):
        self.calls.append((method, args))
        task = FakeTask()
        self.tasks.append((method, task))
        if method in self.hold:
            return task
        queue = self.answers.get(method)
        answer = queue.pop(0) if queue else (True, None)
        if callable(answer):
            answer = answer(*args)

        def fire():
            time.sleep(0.001)
            if not task.aborted:
                cb(*answer)

        threading.Thread(target=fire, daemon=True).start()
        return task

    def __getattr__(self, method):
        if method.startswith("_"):
            raise AttributeError(method)

        def call(*args, **kwargs):
            cb_index = 2 if method == "connect" else len(args) - 1
            cb = args[cb_index]
            rest = args[:cb_index] + args[cb_index + 1 :]
            if kwargs:
                rest = rest + (kwargs,)
            return self._answer(method, rest, cb)

        return call


class FakeExec(FakeCore):
    id = "op-1"


class FakeSession(FakeCore):
    sandbox_id = SB


def err(kind, message="boom", code=None, status=None, retryable=False, rid=None):
    return (False, (kind, code, status, message, retryable, rid))


@pytest.fixture()
def core():
    return FakeCore()


def run(coro):
    return asyncio.run(coro)


def test_create_shapes_the_request_and_parses_the_sandbox(core):
    core.answers["create"] = [(True, sandbox_json(phase="pending"))]
    core.answers["wait_running"] = [(True, sandbox_json())]
    sandboxes = Sandboxes(core)
    sb = run(
        sandboxes.create(
            cpu="2",
            memory="4Gi",
            ttl_seconds=600,
            idle_timeout_seconds=None,
            env={"A": 1},
            job_id="job-1",
            idempotency_key="k-1",
            wait=True,
            wait_timeout=30,
        )
    )
    (_, (request, key)), (_, (sid, timeout, poll)) = core.calls
    assert json.loads(request) == {
        "cpu": "2",
        "memory": "4Gi",
        "ttl_seconds": 600,
        "job_id": "job-1",
        "idle_timeout_seconds": None,
        "env": {"A": "1"},
    }
    assert key == "k-1"
    assert (sid, timeout, poll) == (SB, 30.0, 1.0)
    assert isinstance(sb, Sandbox) and sb.is_running and not sb.is_terminal
    assert sb.raw["future_field"] == {"kept": True}


def test_create_without_options_sends_an_empty_body(core):
    core.answers["create"] = [(True, sandbox_json(phase="pending"))]
    sb = Sandboxes(core).sync.create()
    assert core.calls == [("create", ("{}", None))]
    assert sb.phase == "pending"


def test_list_get_delete_and_tokens(core):
    core.answers["list"] = [(True, json.dumps([json.loads(sandbox_json())] * 2))]
    core.answers["get"] = [(True, sandbox_json(phase="failed", reason="ImagePull"))]
    core.answers["delete_by_job"] = [(True, 3)]
    sync = Sandboxes(core).sync
    assert [s.id for s in sync.list(job_id="j")] == [SB, SB]
    failed = sync.get(SB)
    assert failed.is_terminal and failed.reason == "ImagePull"
    assert sync.delete(SB) is None
    assert sync.delete_by_job("j") == 3
    sync.token(SB, scopes=["exec", "fs:read"], ttl_seconds=300)
    sync.revoke_tokens(SB)
    names = [c[0] for c in core.calls]
    assert names == ["list", "get", "delete", "delete_by_job", "token", "revoke_tokens"]
    assert core.calls[0][1] == ("j",)
    assert json.loads(core.calls[4][1][1]) == {"scopes": ["exec", "fs:read"], "ttl_seconds": 300}
    with pytest.raises(ValidationError):
        sync.token(SB, scopes=["root"])


@pytest.mark.parametrize(
    "kind,exc",
    [
        ("insufficient_balance", InsufficientBalanceError),
        ("authentication", AuthenticationError),
        ("authorization", AuthorizationError),
        ("invalid", ValidationError),
        ("network", NetworkError),
        ("rate_limited", RateLimitError),
        ("disabled", SandboxError),
        ("conflict", SandboxError),
        ("protocol", SandboxError),
        ("token_expired", SandboxError),
        ("not_found", SandboxNotFound),
        ("op", SandboxOperationError),
        ("disconnected", SandboxDisconnected),
        ("timeout", SandboxTimeout),
        ("closed", SandboxError),
        ("something_new", SandboxError),
    ],
)
def test_error_kinds_map_to_exceptions(kind, exc):
    error = _error_from_native((kind, "c", 404, "msg", True, "req-9"))
    assert isinstance(error, exc)
    assert (error.code, error.status, error.request_id, error.retryable) == (
        "c",
        404,
        "req-9",
        True,
    )


def test_error_default_codes_and_distinct_token_expired():
    disabled = _error_from_native(("disabled", None, 404, "off", False, "req-d"))
    assert isinstance(disabled, SandboxError)
    assert disabled.code == "sandboxes_disabled"
    assert disabled.request_id == "req-d"

    expired = _error_from_native(("token_expired", None, None, "expired", False, None))
    assert isinstance(expired, SandboxError)
    assert not isinstance(expired, AuthenticationError)
    assert expired.code == "token_expired"


def test_run_result_preserves_effective_timeout_s():
    from basilica.sandbox import _run_result

    exited_json = json.dumps({"code": 0, "timed_out": False, "truncated": False, "duration_ms": 12})
    res = _run_result((b"out", b"", b"out", exited_json, 930))
    assert res.timeout_s == 930
    legacy = _run_result((b"out", b"", b"out", exited_json))
    assert legacy.timeout_s is None


def test_errors_raise_from_async_and_sync(core):
    core.answers["get"] = [
        err("not_found", "no such sandbox", code="not_found", status=404, rid="r1"),
        err("insufficient_balance", "add credits", status=402),
    ]
    sandboxes = Sandboxes(core)
    with pytest.raises(SandboxNotFound) as info:
        run(sandboxes.get(SB))
    assert info.value.request_id == "r1"
    with pytest.raises(InsufficientBalanceError):
        sandboxes.sync.get(SB)


def test_connect_requires_a_domain(core, monkeypatch):
    monkeypatch.delenv("BASILICA_SANDBOX_DOMAIN", raising=False)
    with pytest.raises(ValidationError):
        run(Sandboxes(core).connect(SB))
    assert core.calls == []

    session = FakeSession()
    core.answers["connect"] = [(True, session)]
    monkeypatch.setenv("BASILICA_SANDBOX_DOMAIN", "sandbox.example.com")
    opened = run(Sandboxes(core).connect(SB, scopes=["exec"], keepalive_interval=5))
    name, (sid, domain, kwargs) = core.calls[0]
    assert (name, sid, domain) == ("connect", SB, "sandbox.example.com")
    assert kwargs["scopes"] == ["exec"] and kwargs["keepalive_s"] == 5
    assert kwargs["loopback_endpoint"] is None
    assert opened.sandbox_id == SB


def test_connect_loopback_endpoint_forwards_loopback_and_rejects_non_loopback(core):
    session = FakeSession()
    core.answers["connect"] = [(True, session), (True, session)]

    run(
        Sandboxes(core).connect(
            SB, domain="sandbox.example.com", loopback_endpoint=("127.0.0.1", 8443)
        )
    )
    Sandboxes(core).sync.connect(
        SB, domain="sandbox.example.com", loopback_endpoint=("::1", 9443)
    )
    assert core.calls[0][1][2]["loopback_endpoint"] == ("127.0.0.1", 8443)
    assert core.calls[1][1][2]["loopback_endpoint"] == ("::1", 9443)

    core.calls.clear()
    for bad in (
        ("10.0.0.1", 8443),
        ("8.8.8.8", 443),
        ("example.com", 443),
        ("localhost", 8443),
        ("127.0.0.1", 0),
        ("127.0.0.1", 65536),
        ("127.0.0.1", True),
        "127.0.0.1:8443",
        ("127.0.0.1",),
    ):
        with pytest.raises(ValidationError):
            run(Sandboxes(core).connect(SB, domain="sandbox.example.com", loopback_endpoint=bad))
    assert core.calls == []


def _session_with(core):
    session = FakeSession()
    core.answers["connect"] = [(True, session)]
    opened = run(Sandboxes(core).connect(SB, domain="sandbox.example.com"))
    return session, opened


def test_streaming_exec_events_and_wait(core):
    session, opened = _session_with(core)
    stream = FakeExec()
    stream.answers["next_event"] = [
        (True, ("started", 42)),
        (True, ("stdout", b"hel")),
        (True, ("stderr", b"warn")),
        (True, ("stdout", b"lo")),
        (True, ("exited", json.dumps({"code": 3, "timed_out": False, "truncated": True, "duration_ms": 7}))),
    ]
    session.answers["exec"] = [(True, stream)]

    async def main():
        handle = await opened.exec(["sh", "-c", "x"], cwd="/tmp", env={"K": "V"}, stdin=True, timeout=5)
        first = []
        async for event in handle:
            first.append(event)
            if event.kind == "started":
                break
        await handle.write_stdin("data")
        await handle.signal("sigterm")
        result = await handle.wait()
        return first, result

    first, result = run(main())
    assert first[0].pid == 42
    op = json.loads(session.calls[0][1][0])
    assert op == {"cmd": ["sh", "-c", "x"], "cwd": "/tmp", "env": {"K": "V"}, "stdin": True, "timeout_s": 5}
    assert isinstance(result, ExecResult)
    assert (result.stdout, result.stderr) == (b"hello", b"warn")
    assert result.exit_code == 3 and not result.ok and result.exited.truncated
    assert stream.calls[1] == ("write_stdin", (b"data",))
    assert stream.calls[2] == ("signal", ("TERM",))


def test_stream_that_ends_without_exit_is_an_error(core):
    session, opened = _session_with(core)
    stream = FakeExec()
    stream.answers["next_event"] = [(True, ("stdout", b"x")), (True, None)]
    session.answers["exec"] = [(True, stream)]

    async def main():
        handle = await opened.exec(shell="echo x")
        await handle.wait()

    with pytest.raises(SandboxError, match="without an exit status"):
        run(main())


def test_run_files_and_transfers_sync(core):
    session = FakeSession()
    core.answers["connect"] = [(True, session)]
    exited = json.dumps({"code": 0, "timed_out": False, "truncated": False, "duration_ms": 1})
    session.answers["run"] = [(True, (b"out", b"", b"", exited))]
    session.answers["read_file"] = [(True, b"abc")]
    session.answers["read_file_range"] = [(True, b"b")]
    session.answers["stat"] = [(True, json.dumps({"kind": "file", "size": 3, "mode": 0o100644, "mtime": 1}))]
    session.answers["list_dir"] = [(True, json.dumps([{"name": "a", "kind": "dir", "size": 0, "mode": 0o40755, "mtime": 2}]))]
    session.answers["upload_to_object_store"] = [(True, 10)]
    session.answers["download_from_object_store"] = [(True, 11)]
    session.answers["ping"] = [(True, 123)]
    with Sandboxes(core).sync.connect(SB, domain="sandbox.example.com") as s:
        result = s.run(["true"], merge_output=True)
        assert result.ok and result.stdout_text == "out"
        assert s.read_file("/f") == b"abc"
        assert s.read_file("/f", offset=1, length=1) == b"b"
        s.write_file("/f", "text", mode=0o600)
        s.append_file("/f", b"more")
        assert s.stat("/workspace/f") == FileInfo("f", "file", 3, 0o100644, 1)
        assert s.list_dir("/")[0].kind == "dir"
        s.mkdir("/d", parents=True)
        s.remove("/d", recursive=True)
        s.rename("/a", "/b")
        assert s.upload_to_object_store("/f", "k") == 10
        assert s.download_from_object_store("k", "/f") == 11
        assert s.ping() == 123
        with pytest.raises(ValidationError):
            s.read_file("/f", offset=1)
    names = [c[0] for c in session.calls]
    assert names[-1] == "close"
    assert session.calls[0] == ("run", (json.dumps({"cmd": ["true"], "merge_output": True}),))
    assert ("write_file", ("/f", b"text", 0o600)) in session.calls


def test_exec_argument_validation(core):
    session, opened = _session_with(core)
    for kwargs in ({}, {"cmd": ["a"], "shell": "b"}, {"cmd": "ls -la"}, {"cmd": []}):
        with pytest.raises(ValidationError):
            run(opened.run(**kwargs))
    # A timeout the wire protocol cannot express is refused locally, with a
    # typed error rather than whatever the native conversion would raise.
    for bad in (0, -5):
        with pytest.raises(ValidationError, match="at least 1 second") as info:
            run(opened.exec(["true"], timeout=bad))
        assert info.value.field == "timeout"
    assert session.calls == []
    exited = json.dumps({"code": 0, "timed_out": False, "truncated": False, "duration_ms": 1})
    session.answers["run"] = [(True, (b"", b"", b"", exited))]
    # Longer than one token can carry is NOT refused: a session opened with
    # `connect` presents a fresh token in band before every expiry, so the core
    # carries the exec to the sandbox TTL. Refusing it here would make the one
    # case the renewal work exists for (a grading exec of up to 1800 s)
    # unreachable from Python while the Rust core supports it.
    long_timeout = 2 * MAX_EXEC_TIMEOUT_SECONDS
    run(opened.run(["true"], timeout=long_timeout))
    assert json.loads(session.calls[0][1][0])["timeout_s"] == long_timeout


@pytest.mark.parametrize("blocking", [False, True])
def test_a_failed_wait_names_the_created_sandbox(core, blocking):
    core.answers["create"] = [(True, sandbox_json(phase="pending"))]
    core.answers["wait_running"] = [err("timeout", "not running after 30s", code="timeout")]
    sandboxes = Sandboxes(core)
    with pytest.raises(SandboxTimeout) as info:
        if blocking:
            sandboxes.sync.create(wait=True, wait_timeout=30)
        else:
            run(sandboxes.create(wait=True, wait_timeout=30))
    assert info.value.sandbox_id == SB
    assert SB in str(info.value)
    assert "not running after 30s" in str(info.value)
    assert "delete" in str(info.value)

    # Errors other than sandbox errors carry the id too.
    core.answers["create"] = [(True, sandbox_json(phase="pending"))]
    core.answers["wait_running"] = [err("network", "connection reset")]
    with pytest.raises(NetworkError) as info:
        sandboxes.sync.create(wait=True)
    assert info.value.sandbox_id == SB and SB in str(info.value)


def test_signal_validation():
    from basilica.sandbox import _ExecOps

    ops = _ExecOps(FakeExec())
    for ok in ("TERM", "kill", "SIGINT", "hup"):
        ops.signal(ok)
    with pytest.raises(ValidationError):
        ops.signal("USR1")


def test_cancelling_an_await_aborts_the_native_task(core):
    core.hold.add("get")

    async def main():
        task = asyncio.ensure_future(Sandboxes(core).get(SB))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run(main())
    ((name, native_task),) = core.tasks
    assert name == "get" and native_task.aborted


def test_many_concurrent_awaits_resolve_from_other_threads(core):
    core.answers["get"] = [(True, sandbox_json(id=f"sb-{i:016x}")) for i in range(64)]

    async def main():
        sandboxes = Sandboxes(core)
        return await asyncio.gather(*(sandboxes.get(SB) for _ in range(64)))

    results = run(main())
    assert sorted(r.id for r in results) == sorted(f"sb-{i:016x}" for i in range(64))


def test_client_exposes_the_namespace():
    basilica = pytest.importorskip("basilica")
    pytest.importorskip("basilica._basilica")
    client = basilica.BasilicaClient(base_url="http://127.0.0.1:9", api_key="k")
    assert isinstance(client.sandboxes, Sandboxes)
    assert client.sandboxes is client.sandboxes
    assert client.sandboxes.sync is client.sandboxes.sync
