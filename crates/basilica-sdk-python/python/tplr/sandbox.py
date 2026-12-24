"""Sandboxes (beta): short-lived, isolated containers for agents and RL rollouts.

Async-first:

    >>> import asyncio
    >>> from tplr import TemplarClient
    >>> async def main():
    ...     client = TemplarClient()             # TPLR_API_TOKEN / CLI login
    ...     sb = await client.sandboxes.create(ttl_seconds=900, wait=True)
    ...     async with await client.sandboxes.connect(sb.id) as session:
    ...         result = await session.run(["python", "-c", "print(6 * 7)"])
    ...         print(result.stdout_text, result.exit_code)
    ...         await session.write_file("/workspace/in.txt", b"hello")
    ...     await client.sandboxes.delete(sb.id)
    >>> asyncio.run(main())

Blocking code uses ``client.sandboxes.sync`` with the same methods.

Two planes, one contract (protocol ``tplr.sandbox.v1``, originally
``basilica.sandbox.v1``; the session offers both names and servers accept
either):

- Control plane (REST through the Templar API): create, get, list, delete,
  delete by job, tokens. Uses the client's normal authentication; your
  login or API token needs the ``sandboxes:read`` / ``sandboxes:write``
  scopes.
- Data plane (WebSocket to ``wss://<sandbox id>.<sandbox domain>/v1/ws``):
  exec with streaming output, stdin and signals; file operations; transfers
  to and from object storage. :meth:`Sandboxes.connect` mints short-lived
  tokens and refreshes them before they expire. The token travels only in
  ``Sec-WebSocket-Protocol``, never in a URL, and the host must be exactly
  ``<sandbox id>.<sandbox domain>`` before any token is sent. TLS is always
  verified.

The sandbox domain is deployment configuration, not a guess: pass
``domain=`` to ``connect`` or set ``TPLR_SANDBOX_DOMAIN``. Without one,
``connect`` refuses to run.

The work runs in the compiled core on its own runtime; awaiting an
operation never occupies an executor thread, so one event loop can drive
many sandboxes. Cancelling an awaiting task abandons the native operation;
leaving an exec stream unfinished cancels the remote process.

An exec runs on one data-plane connection, whose token lives at most 900 s.
``connect`` mints and presents a fresh token on that same connection before
every expiry (in-band ``reauth``), so an exec may run for as long as the
sandbox lives, up to its TTL. :data:`MAX_EXEC_TIMEOUT_SECONDS` (960) is what
one token plus its 60 s grace can carry without renewal: against a server
that does not accept ``reauth``, and only then, a longer timeout is shortened
to the time left on the connection and the exec ends with ``timed_out``. If
renewal itself fails (control plane unreachable, tokens revoked) the
connection closes at expiry and the exec raises
:class:`SandboxDisconnected`, which is an infrastructure failure to retry,
not a result.

Sandboxes are billed until deleted or until their TTL ends. Delete them
when done. If ``create(wait=True)`` fails after the sandbox was created, the
exception's ``sandbox_id`` names it so you can delete it.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import threading
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from tplr._env import getenv

from .exceptions import (
    AuthenticationError,
    TemplarError,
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

SUBPROTOCOL = "basilica.sandbox.v1"
"""The original name of the v1 data-plane subprotocol; every server accepts it."""
TPLR_SUBPROTOCOL = "tplr.sandbox.v1"
"""The Templar name of the same protocol; servers prefer it when offered."""
SUBPROTOCOLS = (TPLR_SUBPROTOCOL, SUBPROTOCOL)
"""Both names, in the order the session offers them."""
SANDBOX_DOMAIN_ENV = "TPLR_SANDBOX_DOMAIN"
TOKEN_SCOPES = ("exec", "fs:read", "fs:write", "transfer")
SIGNALS = ("TERM", "KILL", "INT", "HUP")
# The longest exec one data-plane token can carry on its own: a token lives at
# most 900 s and its connection closes 60 s after expiry. A session opened with
# `connect` renews the token in band, so this is not a limit on `timeout`; it is
# the point past which an exec depends on renewal.
MAX_EXEC_TIMEOUT_SECONDS = 900 + 60
_TERMINAL_PHASES = frozenset({"failed", "succeeded", "terminating"})


class _Unset:
    def __repr__(self) -> str:
        return "<unset>"


_UNSET: Any = _Unset()


# ---------------------------------------------------------------------------
# Native bridge
# ---------------------------------------------------------------------------


def _attach_error_meta(
    exc: BaseException,
    code: Optional[str],
    status: Optional[int],
    retryable: bool,
    request_id: Optional[str],
) -> BaseException:
    if code is not None:
        exc.code = code  # type: ignore[attr-defined]
    exc.status = status  # type: ignore[attr-defined]
    exc.request_id = request_id  # type: ignore[attr-defined]
    exc.retryable = bool(retryable)  # type: ignore[attr-defined]
    return exc


def _error_from_native(err: Sequence[Any]) -> BaseException:
    """Map the core's ``(kind, code, status, message, retryable,
    request_id)`` error tuple to an SDK exception, preserving ``code``,
    ``status``, ``request_id`` and ``retryable`` on every branch (#4025)."""
    kind, code, status, message, retryable, request_id = err
    if kind == "insufficient_balance":
        return _attach_error_meta(
            InsufficientBalanceError(message), code, status, retryable, request_id
        )
    if kind == "authentication":
        return _attach_error_meta(
            AuthenticationError(message), code, status, retryable, request_id
        )
    if kind == "authorization":
        return _attach_error_meta(
            AuthorizationError(message), code, status, retryable, request_id
        )
    if kind == "invalid":
        return _attach_error_meta(ValidationError(message), code, status, retryable, request_id)
    if kind == "network":
        return _attach_error_meta(NetworkError(message), code, status, retryable, request_id)
    if kind == "rate_limited":
        return _attach_error_meta(RateLimitError(message), code, status, retryable, request_id)
    extra = dict(code=code, retryable=bool(retryable), status=status, request_id=request_id)
    if kind == "disabled":
        return SandboxError(
            message,
            code=code or "sandboxes_disabled",
            retryable=bool(retryable),
            status=status,
            request_id=request_id,
        )
    if kind == "conflict":
        return SandboxError(
            message,
            code=code or "conflict",
            retryable=bool(retryable),
            status=status,
            request_id=request_id,
        )
    if kind == "protocol":
        return SandboxError(
            message,
            code=code or "protocol",
            retryable=bool(retryable),
            status=status,
            request_id=request_id,
        )
    if kind == "token_expired":
        return SandboxError(
            message,
            code=code or "token_expired",
            retryable=bool(retryable),
            status=status,
            request_id=request_id,
        )
    if kind == "closed":
        return SandboxError(
            message,
            code=code or "closed",
            retryable=bool(retryable),
            status=status,
            request_id=request_id,
        )
    if kind == "not_found":
        return SandboxNotFound(message, **extra)
    if kind == "op":
        return SandboxOperationError(message, **extra)
    if kind == "disconnected":
        return SandboxDisconnected(message, **extra)
    if kind == "timeout":
        return SandboxTimeout(message, **extra)
    return SandboxError(message, **extra)


Start = Callable[[Callable[[bool, Any], None]], Any]


@dataclass(frozen=True)
class _Call:
    """A native operation: ``start(callback)`` and a result converter."""

    start: Start
    convert: Callable[[Any], Any] = lambda value: value


def _settle(fut: "asyncio.Future[Any]", ok: bool, value: Any) -> None:
    if fut.done():
        return
    if ok:
        fut.set_result(value)
    else:
        fut.set_exception(_error_from_native(value))


async def _arun(call: _Call) -> Any:
    loop = asyncio.get_running_loop()
    fut: "asyncio.Future[Any]" = loop.create_future()

    def callback(ok: bool, value: Any) -> None:
        try:
            loop.call_soon_threadsafe(_settle, fut, ok, value)
        except RuntimeError:
            # The loop closed; nobody is waiting for this result.
            pass

    task = call.start(callback)
    try:
        value = await fut
    except asyncio.CancelledError:
        task.abort()
        raise
    return call.convert(value)


def _srun(call: _Call) -> Any:
    done = threading.Event()
    box: List[Any] = []

    def callback(ok: bool, value: Any) -> None:
        box.append((ok, value))
        done.set()

    task = call.start(callback)
    try:
        done.wait()
    except BaseException:
        task.abort()
        raise
    ok, value = box[0]
    if not ok:
        raise _error_from_native(value)
    return call.convert(value)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sandbox:
    """A sandbox as the API reports it. ``raw`` keeps every field,
    including ones newer than this SDK."""

    id: str
    profile: str
    phase: str
    image: str
    cpu: str
    memory: str
    ephemeral_storage: str
    network: str
    ttl_seconds: int
    host: str
    created_at: str
    expires_at: str
    idle_timeout_seconds: Optional[int] = None
    job_id: Optional[str] = None
    started_at: Optional[str] = None
    reason: Optional[str] = None
    message: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Sandbox":
        return cls(
            id=d["id"],
            profile=d["profile"],
            phase=d["phase"],
            image=d["image"],
            cpu=d["cpu"],
            memory=d["memory"],
            ephemeral_storage=d["ephemeral_storage"],
            network=d["network"],
            ttl_seconds=d["ttl_seconds"],
            host=d["host"],
            created_at=d["created_at"],
            expires_at=d["expires_at"],
            idle_timeout_seconds=d.get("idle_timeout_seconds"),
            job_id=d.get("job_id"),
            started_at=d.get("started_at"),
            reason=d.get("reason"),
            message=d.get("message"),
            raw=dict(d),
        )

    @property
    def is_running(self) -> bool:
        return self.phase == "running"

    @property
    def is_terminal(self) -> bool:
        return self.phase in _TERMINAL_PHASES


@dataclass(frozen=True)
class Exited:
    """How an exec ended. ``exit_code`` is None when a signal killed it."""

    exit_code: Optional[int]
    signal: Optional[str]
    timed_out: bool
    truncated: bool
    duration_ms: int

    @classmethod
    def from_json(cls, body: str) -> "Exited":
        d = json.loads(body)
        return cls(
            exit_code=d.get("code"),
            signal=d.get("signal"),
            timed_out=bool(d.get("timed_out", False)),
            truncated=bool(d.get("truncated", False)),
            duration_ms=int(d.get("duration_ms", 0)),
        )


@dataclass(frozen=True)
class ExecResult:
    """Everything an exec printed, and how it ended. When the output
    exceeded the limit, ``truncated`` is set and the middle was dropped.
    ``timeout_s`` is the effective timeout sent on the wire (which may be
    clamped below the requested timeout on a server without in-band reauth)."""

    stdout: bytes
    stderr: bytes
    output: bytes
    exited: Exited
    timeout_s: Optional[int] = None

    @property
    def exit_code(self) -> Optional[int]:
        return self.exited.exit_code

    @property
    def ok(self) -> bool:
        return self.exited.exit_code == 0 and not self.exited.timed_out

    @property
    def stdout_text(self) -> str:
        return self.stdout.decode("utf-8", errors="replace")

    @property
    def stderr_text(self) -> str:
        return self.stderr.decode("utf-8", errors="replace")

    @property
    def output_text(self) -> str:
        return self.output.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class ExecEvent:
    """One event of a streaming exec.

    ``kind`` is ``"started"`` (``pid`` set), ``"stdout"``, ``"stderr"`` or
    ``"output"`` (``data`` set; ``output`` is the merged stream), or
    ``"exited"`` (``exited`` set; always last).
    """

    kind: str
    data: bytes = b""
    pid: Optional[int] = None
    exited: Optional[Exited] = None


def _event(raw: Any) -> Optional[ExecEvent]:
    if raw is None:
        return None
    kind, payload = raw
    if kind == "started":
        return ExecEvent(kind, pid=int(payload))
    if kind == "exited":
        return ExecEvent(kind, exited=Exited.from_json(payload))
    return ExecEvent(kind, data=bytes(payload))


@dataclass(frozen=True)
class FileInfo:
    """A file's metadata. ``kind`` is ``file``, ``dir``, ``symlink`` or
    ``other``; ``mtime`` is Unix seconds. Symlinks are not followed."""

    name: str
    kind: str
    size: int
    mode: int
    mtime: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], name: Optional[str] = None) -> "FileInfo":
        return cls(
            name=name if name is not None else d["name"],
            kind=d["kind"],
            size=int(d["size"]),
            mode=int(d["mode"]),
            mtime=int(d["mtime"]),
        )


def _exec_op(
    cmd: Optional[Sequence[str]],
    shell: Optional[str],
    cwd: Optional[str],
    env: Optional[Mapping[str, str]],
    stdin: bool,
    timeout: Optional[int],
    max_output_bytes: Optional[int],
    merge_output: bool,
) -> str:
    if (cmd is None) == (shell is None):
        raise ValidationError("pass exactly one of cmd (an argv list) or shell (a string)")
    if isinstance(cmd, (str, bytes)):
        raise ValidationError(
            "cmd must be a list of arguments; use shell= to run a shell command line",
            field="cmd",
        )
    op: Dict[str, Any] = {}
    if cmd is not None:
        argv = [str(a) for a in cmd]
        if not argv:
            raise ValidationError("cmd must not be empty", field="cmd")
        op["cmd"] = argv
    else:
        op["shell"] = shell
    if cwd is not None:
        op["cwd"] = cwd
    if env:
        op["env"] = {str(k): str(v) for k, v in env.items()}
    if stdin:
        op["stdin"] = True
    if timeout is not None:
        seconds = int(timeout)
        # A session opened with `connect` presents a fresh token on the same
        # connection before every expiry, so a timeout above
        # MAX_EXEC_TIMEOUT_SECONDS is legitimate and the server bounds it by the
        # sandbox TTL. Only what the wire protocol itself fixes is checked here;
        # the core shortens the timeout when a connection cannot carry it.
        if seconds < 1:
            raise ValidationError(
                f"timeout {seconds}s must be at least 1 second",
                field="timeout",
            )
        op["timeout_s"] = seconds
    if max_output_bytes is not None:
        op["max_output_bytes"] = int(max_output_bytes)
    if merge_output:
        op["merge_output"] = True
    return json.dumps(op)


def _mark_not_started(err: TemplarError, sandbox_id: str) -> None:
    """Name the created sandbox in a failed ``create(wait=True)``: it still
    exists, and is billed, until it expires or is deleted."""
    err.sandbox_id = sandbox_id  # type: ignore[attr-defined]
    err.message = (
        f"sandbox {sandbox_id} was created but did not start ({err.message}); it is billed "
        f"until it expires or you delete it: client.sandboxes.delete({sandbox_id!r})"
    )
    err.args = (err.message,)


def _resolve_domain(domain: Optional[str]) -> str:
    domain = domain or getenv(SANDBOX_DOMAIN_ENV, "").strip()
    if not domain:
        raise ValidationError(
            f"the sandbox domain is not configured: pass domain= or set {SANDBOX_DOMAIN_ENV}",
            field="domain",
        )
    return domain


def _as_bytes(data: Union[bytes, bytearray, memoryview, str]) -> bytes:
    if isinstance(data, str):
        return data.encode("utf-8")
    return bytes(data)


def _scopes(scopes: Optional[Sequence[str]]) -> Optional[List[str]]:
    if scopes is None:
        return None
    out = list(scopes)
    unknown = [s for s in out if s not in TOKEN_SCOPES]
    if unknown:
        raise ValidationError(f"unknown token scopes {unknown}; expected {list(TOKEN_SCOPES)}")
    return out


def _loopback_endpoint(
    endpoint: Optional[Tuple[str, int]],
) -> Optional[Tuple[str, int]]:
    if endpoint is None:
        return None
    if isinstance(endpoint, (str, bytes)) or not isinstance(endpoint, Sequence) or len(endpoint) != 2:
        raise ValidationError(
            "loopback_endpoint must be a (host, port) pair",
            field="loopback_endpoint",
        )
    host, port = endpoint[0], endpoint[1]
    if not isinstance(host, str):
        raise ValidationError(
            "loopback_endpoint host must be a loopback IP string (e.g. '127.0.0.1' or '::1')",
            field="loopback_endpoint",
        )
    try:
        ip = ipaddress.ip_address(host.strip())
    except ValueError as err:
        raise ValidationError(
            f"loopback_endpoint host must be a loopback IP address (e.g. '127.0.0.1' or '::1'), got {host!r}",
            field="loopback_endpoint",
        ) from err
    if not ip.is_loopback:
        raise ValidationError(
            f"plain ws:// is only allowed to a loopback address, not {ip}",
            field="loopback_endpoint",
        )
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValidationError(
            "loopback_endpoint port must be an integer between 1 and 65535",
            field="loopback_endpoint",
        )
    return (str(ip), port)


# ---------------------------------------------------------------------------
# Operation builders shared by the async and blocking front ends
# ---------------------------------------------------------------------------


def _sandbox(body: str) -> Sandbox:
    return Sandbox.from_dict(json.loads(body))


class _ControlOps:
    def __init__(self, native: Any):
        self._native = native

    def create(
        self,
        *,
        profile: Optional[str],
        image: Optional[str],
        cpu: Optional[str],
        memory: Optional[str],
        ephemeral_storage: Optional[str],
        ttl_seconds: Optional[int],
        idle_timeout_seconds: Any,
        network: Optional[str],
        env: Optional[Mapping[str, str]],
        job_id: Optional[str],
        idempotency_key: Optional[str],
    ) -> _Call:
        body: Dict[str, Any] = {}
        for key, value in (
            ("profile", profile),
            ("image", image),
            ("cpu", cpu),
            ("memory", memory),
            ("ephemeral_storage", ephemeral_storage),
            ("ttl_seconds", ttl_seconds),
            ("network", network),
            ("job_id", job_id),
        ):
            if value is not None:
                body[key] = value
        if idle_timeout_seconds is not _UNSET:
            body["idle_timeout_seconds"] = idle_timeout_seconds
        if env:
            body["env"] = {str(k): str(v) for k, v in env.items()}
        request = json.dumps(body)
        return _Call(
            lambda cb: self._native.create(request, idempotency_key, cb),
            _sandbox,
        )

    def get(self, sandbox_id: str) -> _Call:
        return _Call(lambda cb: self._native.get(sandbox_id, cb), _sandbox)

    def list(self, job_id: Optional[str]) -> _Call:
        return _Call(
            lambda cb: self._native.list(job_id, cb),
            lambda body: [Sandbox.from_dict(d) for d in json.loads(body)],
        )

    def delete(self, sandbox_id: str) -> _Call:
        return _Call(lambda cb: self._native.delete(sandbox_id, cb))

    def delete_by_job(self, job_id: str) -> _Call:
        return _Call(lambda cb: self._native.delete_by_job(job_id, cb), int)

    def token(
        self, sandbox_id: str, scopes: Optional[Sequence[str]], ttl_seconds: Optional[int]
    ) -> _Call:
        body: Dict[str, Any] = {}
        checked = _scopes(scopes)
        if checked is not None:
            body["scopes"] = checked
        if ttl_seconds is not None:
            body["ttl_seconds"] = int(ttl_seconds)
        request = json.dumps(body)
        return _Call(lambda cb: self._native.token(sandbox_id, request, cb))

    def revoke_tokens(self, sandbox_id: str) -> _Call:
        return _Call(lambda cb: self._native.revoke_tokens(sandbox_id, cb))

    def wait_running(self, sandbox_id: str, timeout: float, poll_interval: float) -> _Call:
        return _Call(
            lambda cb: self._native.wait_running(
                sandbox_id, float(timeout), float(poll_interval), cb
            ),
            _sandbox,
        )

    def connect(
        self,
        sandbox_id: str,
        domain: Optional[str],
        scopes: Optional[Sequence[str]],
        token_ttl_seconds: Optional[int],
        connect_timeout: Optional[float],
        keepalive_interval: Optional[float],
        refresh_margin: Optional[float],
        control_timeout: Optional[float],
        loopback_endpoint: Optional[Tuple[str, int]] = None,
    ) -> _Call:
        resolved = _resolve_domain(domain)
        checked = _scopes(scopes)
        checked_loopback = _loopback_endpoint(loopback_endpoint)
        return _Call(
            lambda cb: self._native.connect(
                sandbox_id,
                resolved,
                cb,
                scopes=checked,
                token_ttl_s=token_ttl_seconds,
                connect_timeout_s=connect_timeout,
                keepalive_s=keepalive_interval,
                refresh_margin_s=refresh_margin,
                control_timeout_s=control_timeout,
                loopback_endpoint=checked_loopback,
            )
        )


def _run_result(raw: Any) -> ExecResult:
    if len(raw) >= 5:
        stdout, stderr, output, exited, timeout_s = raw[:5]
    else:
        stdout, stderr, output, exited = raw
        timeout_s = None
    return ExecResult(
        bytes(stdout),
        bytes(stderr),
        bytes(output),
        Exited.from_json(exited),
        timeout_s=int(timeout_s) if timeout_s is not None else None,
    )


class _SessionOps:
    def __init__(self, native: Any):
        self._native = native

    def exec(self, op: str) -> _Call:
        return _Call(lambda cb: self._native.exec(op, cb))

    def run(self, op: str) -> _Call:
        return _Call(lambda cb: self._native.run(op, cb), _run_result)

    def read_file(self, path: str, offset: Optional[int], length: Optional[int]) -> _Call:
        if offset is None and length is None:
            return _Call(lambda cb: self._native.read_file(path, cb), bytes)
        if length is None:
            raise ValidationError("length is required with offset", field="length")
        start = int(offset or 0)
        return _Call(
            lambda cb: self._native.read_file_range(path, start, int(length), cb), bytes
        )

    def write_file(self, path: str, data: Any, mode: Optional[int]) -> _Call:
        payload = _as_bytes(data)
        return _Call(lambda cb: self._native.write_file(path, payload, mode, cb))

    def append_file(self, path: str, data: Any) -> _Call:
        payload = _as_bytes(data)
        return _Call(lambda cb: self._native.append_file(path, payload, cb))

    def stat(self, path: str) -> _Call:
        name = path.rstrip("/").rsplit("/", 1)[-1] or "/"
        return _Call(
            lambda cb: self._native.stat(path, cb),
            lambda body: FileInfo.from_dict(json.loads(body), name=name),
        )

    def list_dir(self, path: str) -> _Call:
        return _Call(
            lambda cb: self._native.list_dir(path, cb),
            lambda body: [FileInfo.from_dict(d) for d in json.loads(body)],
        )

    def mkdir(self, path: str, parents: bool) -> _Call:
        return _Call(lambda cb: self._native.mkdir(path, bool(parents), cb))

    def remove(self, path: str, recursive: bool) -> _Call:
        return _Call(lambda cb: self._native.remove(path, bool(recursive), cb))

    def rename(self, src: str, dst: str) -> _Call:
        return _Call(lambda cb: self._native.rename(src, dst, cb))

    def ping(self) -> _Call:
        return _Call(lambda cb: self._native.ping(cb), int)

    def upload(self, path: str, key: str) -> _Call:
        return _Call(lambda cb: self._native.upload_to_object_store(path, key, cb), int)

    def download(self, key: str, path: str) -> _Call:
        return _Call(lambda cb: self._native.download_from_object_store(key, path, cb), int)

    def refresh_token(self) -> _Call:
        return _Call(lambda cb: self._native.refresh_token(cb))

    def close(self) -> _Call:
        return _Call(lambda cb: self._native.close(cb))


class _ExecOps:
    def __init__(self, native: Any):
        self._native = native

    def next_event(self) -> _Call:
        return _Call(lambda cb: self._native.next_event(cb), _event)

    def write_stdin(self, data: Any) -> _Call:
        payload = _as_bytes(data)
        return _Call(lambda cb: self._native.write_stdin(payload, cb))

    def close_stdin(self) -> _Call:
        return _Call(lambda cb: self._native.close_stdin(cb))

    def signal(self, signal: str) -> _Call:
        name = signal.upper().removeprefix("SIG")
        if name not in SIGNALS:
            raise ValidationError(f"unsupported signal {signal!r}; expected one of {SIGNALS}")
        return _Call(lambda cb: self._native.signal(name, cb))

    def cancel(self) -> _Call:
        return _Call(lambda cb: self._native.cancel(cb))


class _Collector:
    def __init__(self) -> None:
        self.stdout = bytearray()
        self.stderr = bytearray()
        self.output = bytearray()

    def add(self, event: ExecEvent) -> None:
        if event.kind == "stdout":
            self.stdout += event.data
        elif event.kind == "stderr":
            self.stderr += event.data
        elif event.kind == "output":
            self.output += event.data

    def result(self, exited: Exited) -> ExecResult:
        return ExecResult(bytes(self.stdout), bytes(self.stderr), bytes(self.output), exited)


def _no_exit() -> SandboxError:
    return SandboxError("the exec stream ended without an exit status", code="protocol")


# ---------------------------------------------------------------------------
# Async front end
# ---------------------------------------------------------------------------


class AsyncExecStream:
    """A running exec. Iterate it for :class:`ExecEvent` (``exited`` last),
    or ``await stream.wait()`` to collect the rest. Control calls may run
    while another task iterates. Dropping an unfinished stream cancels the
    remote process."""

    def __init__(self, native: Any):
        self._native = native
        self._ops = _ExecOps(native)
        self.exited: Optional[Exited] = None

    @property
    def id(self) -> str:
        return self._native.id

    def __aiter__(self) -> AsyncIterator[ExecEvent]:
        return self._events()

    async def _events(self) -> AsyncIterator[ExecEvent]:
        while self.exited is None:
            event = await _arun(self._ops.next_event())
            if event is None:
                raise _no_exit()
            if event.exited is not None:
                self.exited = event.exited
            yield event

    async def wait(self) -> ExecResult:
        """Read the remaining events and return the collected result."""
        collected = _Collector()
        async for event in self:
            collected.add(event)
        if self.exited is None:
            raise _no_exit()
        return collected.result(self.exited)

    async def write_stdin(self, data: Union[bytes, str]) -> None:
        await _arun(self._ops.write_stdin(data))

    async def close_stdin(self) -> None:
        await _arun(self._ops.close_stdin())

    async def signal(self, signal: str) -> None:
        """Send ``TERM``, ``KILL``, ``INT`` or ``HUP`` to the process group."""
        await _arun(self._ops.signal(signal))

    async def cancel(self) -> None:
        await _arun(self._ops.cancel())


class AsyncSandboxSession:
    """A data-plane session to one sandbox. Up to 16 long-running ops
    (exec, file reads/writes, transfers) run at once; more wait their turn.
    Use as ``async with``, or call :meth:`close`."""

    def __init__(self, native: Any):
        self._native = native
        self._ops = _SessionOps(native)

    @property
    def sandbox_id(self) -> str:
        return self._native.sandbox_id

    async def __aenter__(self) -> "AsyncSandboxSession":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def exec(
        self,
        cmd: Optional[Sequence[str]] = None,
        *,
        shell: Optional[str] = None,
        cwd: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        stdin: bool = False,
        timeout: Optional[int] = None,
        max_output_bytes: Optional[int] = None,
        merge_output: bool = False,
    ) -> AsyncExecStream:
        """Start a command and stream its output. ``cmd`` is an argv list
        (no shell); ``shell`` is a ``/bin/sh -c`` command line. Set
        ``stdin=True`` to write to it. There is no TTY. ``timeout`` (seconds,
        server default 600) may exceed :data:`MAX_EXEC_TIMEOUT_SECONDS`
        because the session renews its token in band; it is bounded by the
        sandbox TTL, and shortened to the time left on the connection only
        when that connection cannot be renewed."""
        op = _exec_op(cmd, shell, cwd, env, stdin, timeout, max_output_bytes, merge_output)
        return AsyncExecStream(await _arun(self._ops.exec(op)))

    async def run(
        self,
        cmd: Optional[Sequence[str]] = None,
        *,
        shell: Optional[str] = None,
        cwd: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        timeout: Optional[int] = None,
        max_output_bytes: Optional[int] = None,
        merge_output: bool = False,
    ) -> ExecResult:
        """Run a command to completion and return its output. A non-zero
        exit is a result, not an exception; check ``result.ok``."""
        op = _exec_op(cmd, shell, cwd, env, False, timeout, max_output_bytes, merge_output)
        return await _arun(self._ops.run(op))

    async def read_file(
        self, path: str, *, offset: Optional[int] = None, length: Optional[int] = None
    ) -> bytes:
        """Read a whole file, or ``length`` bytes from ``offset``."""
        return await _arun(self._ops.read_file(path, offset, length))

    async def write_file(
        self, path: str, data: Union[bytes, str], *, mode: Optional[int] = None
    ) -> None:
        """Create or replace ``path``. ``mode`` applies to a new file."""
        await _arun(self._ops.write_file(path, data, mode))

    async def append_file(self, path: str, data: Union[bytes, str]) -> None:
        await _arun(self._ops.append_file(path, data))

    async def stat(self, path: str) -> FileInfo:
        return await _arun(self._ops.stat(path))

    async def list_dir(self, path: str) -> List[FileInfo]:
        return await _arun(self._ops.list_dir(path))

    async def mkdir(self, path: str, *, parents: bool = False) -> None:
        await _arun(self._ops.mkdir(path, parents))

    async def remove(self, path: str, *, recursive: bool = False) -> None:
        await _arun(self._ops.remove(path, recursive))

    async def rename(self, src: str, dst: str) -> None:
        await _arun(self._ops.rename(src, dst))

    async def ping(self) -> int:
        """Round trip to the agent; returns its clock in Unix ms."""
        return await _arun(self._ops.ping())

    async def upload_to_object_store(self, path: str, key: str) -> int:
        """Send sandbox file ``path`` to your object-store ``key`` (the API
        presigns it; the sandbox never holds storage credentials). Returns
        the bytes transferred."""
        return await _arun(self._ops.upload(path, key))

    async def download_from_object_store(self, key: str, path: str) -> int:
        """Fetch object-store ``key`` into sandbox file ``path``."""
        return await _arun(self._ops.download(key, path))

    async def refresh_token(self) -> None:
        """Mint a new token now (sessions also refresh automatically)."""
        await _arun(self._ops.refresh_token())

    async def close(self) -> None:
        await _arun(self._ops.close())


class Sandboxes:
    """``client.sandboxes``: the async sandbox API. ``.sync`` is the
    blocking twin."""

    def __init__(self, native: Any):
        self._native = native
        self._ops = _ControlOps(native)
        self._sync: Optional[SyncSandboxes] = None

    @property
    def sync(self) -> "SyncSandboxes":
        if self._sync is None:
            self._sync = SyncSandboxes(self._native)
        return self._sync

    async def create(
        self,
        *,
        profile: Optional[str] = None,
        image: Optional[str] = None,
        cpu: Optional[str] = None,
        memory: Optional[str] = None,
        ephemeral_storage: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
        idle_timeout_seconds: Any = _UNSET,
        network: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        job_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        wait: bool = False,
        wait_timeout: float = 300.0,
    ) -> Sandbox:
        """Create a sandbox. Unset fields take the profile's defaults.

        ``idle_timeout_seconds=None`` disables idle teardown; leave it unset
        for the default. ``network`` is ``none``, ``mirror`` or ``internet``
        as your account allows. ``idempotency_key`` makes a retried create
        return the same sandbox. With ``wait=True``, returns once running; if
        it does not start, the exception raised has ``sandbox_id`` set (and
        names it in its message) so you can delete the sandbox.
        """
        sandbox = await _arun(
            self._ops.create(
                profile=profile,
                image=image,
                cpu=cpu,
                memory=memory,
                ephemeral_storage=ephemeral_storage,
                ttl_seconds=ttl_seconds,
                idle_timeout_seconds=idle_timeout_seconds,
                network=network,
                env=env,
                job_id=job_id,
                idempotency_key=idempotency_key,
            )
        )
        if wait and not sandbox.is_running:
            try:
                sandbox = await self.wait_running(sandbox.id, timeout=wait_timeout)
            except TemplarError as err:
                _mark_not_started(err, sandbox.id)
                raise
        return sandbox

    async def get(self, sandbox_id: str) -> Sandbox:
        return await _arun(self._ops.get(sandbox_id))

    async def list(self, *, job_id: Optional[str] = None) -> List[Sandbox]:
        """Every sandbox you own (all pages), optionally of one job."""
        return await _arun(self._ops.list(job_id))

    async def delete(self, sandbox_id: str) -> None:
        await _arun(self._ops.delete(sandbox_id))

    async def delete_by_job(self, job_id: str) -> int:
        """Delete every sandbox of ``job_id``; returns how many."""
        return await _arun(self._ops.delete_by_job(job_id))

    async def token(
        self,
        sandbox_id: str,
        *,
        scopes: Optional[Sequence[str]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> Any:
        """Mint a data-plane token for your own client. Returns a
        ``SandboxToken`` (``reveal()``, ``expires_at``, ``host``) whose repr
        is redacted. :meth:`connect` does this for you."""
        return await _arun(self._ops.token(sandbox_id, scopes, ttl_seconds))

    async def revoke_tokens(self, sandbox_id: str) -> None:
        """Invalidate every token issued so far for the sandbox."""
        await _arun(self._ops.revoke_tokens(sandbox_id))

    async def wait_running(
        self, sandbox_id: str, *, timeout: float = 300.0, poll_interval: float = 1.0
    ) -> Sandbox:
        """Wait until running. Raises if it ends first or ``timeout``
        passes."""
        return await _arun(self._ops.wait_running(sandbox_id, timeout, poll_interval))

    async def connect(
        self,
        sandbox_id: str,
        *,
        domain: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        token_ttl_seconds: Optional[int] = None,
        connect_timeout: Optional[float] = None,
        keepalive_interval: Optional[float] = None,
        refresh_margin: Optional[float] = None,
        control_timeout: Optional[float] = None,
        loopback_endpoint: Optional[Tuple[str, int]] = None,
    ) -> AsyncSandboxSession:
        """Open a data-plane session. ``domain`` defaults to
        ``TPLR_SANDBOX_DOMAIN``; there is no built-in default.

        For a deployment reached over an SSH tunnel or local k3d port-forward,
        pass ``loopback_endpoint=("127.0.0.1", port)`` (or ``("::1", port)``)
        to dial plain ``ws://`` to that loopback address while still validating
        ``<sandbox id>.<domain>`` and sending it as the ``Host`` header.
        Non-loopback destinations are refused; TLS verification cannot be
        disabled for anything else.
        """
        native = await _arun(
            self._ops.connect(
                sandbox_id,
                domain,
                scopes,
                token_ttl_seconds,
                connect_timeout,
                keepalive_interval,
                refresh_margin,
                control_timeout,
                loopback_endpoint,
            )
        )
        return AsyncSandboxSession(native)


# ---------------------------------------------------------------------------
# Blocking front end
# ---------------------------------------------------------------------------


class ExecStream:
    """Blocking twin of :class:`AsyncExecStream`."""

    def __init__(self, native: Any):
        self._native = native
        self._ops = _ExecOps(native)
        self.exited: Optional[Exited] = None

    @property
    def id(self) -> str:
        return self._native.id

    def __iter__(self) -> Iterator[ExecEvent]:
        while self.exited is None:
            event = _srun(self._ops.next_event())
            if event is None:
                raise _no_exit()
            if event.exited is not None:
                self.exited = event.exited
            yield event

    def wait(self) -> ExecResult:
        collected = _Collector()
        for event in self:
            collected.add(event)
        if self.exited is None:
            raise _no_exit()
        return collected.result(self.exited)

    def write_stdin(self, data: Union[bytes, str]) -> None:
        _srun(self._ops.write_stdin(data))

    def close_stdin(self) -> None:
        _srun(self._ops.close_stdin())

    def signal(self, signal: str) -> None:
        _srun(self._ops.signal(signal))

    def cancel(self) -> None:
        _srun(self._ops.cancel())


class SandboxSession:
    """Blocking twin of :class:`AsyncSandboxSession`. Use as ``with``."""

    def __init__(self, native: Any):
        self._native = native
        self._ops = _SessionOps(native)

    @property
    def sandbox_id(self) -> str:
        return self._native.sandbox_id

    def __enter__(self) -> "SandboxSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def exec(
        self,
        cmd: Optional[Sequence[str]] = None,
        *,
        shell: Optional[str] = None,
        cwd: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        stdin: bool = False,
        timeout: Optional[int] = None,
        max_output_bytes: Optional[int] = None,
        merge_output: bool = False,
    ) -> ExecStream:
        op = _exec_op(cmd, shell, cwd, env, stdin, timeout, max_output_bytes, merge_output)
        return ExecStream(_srun(self._ops.exec(op)))

    def run(
        self,
        cmd: Optional[Sequence[str]] = None,
        *,
        shell: Optional[str] = None,
        cwd: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        timeout: Optional[int] = None,
        max_output_bytes: Optional[int] = None,
        merge_output: bool = False,
    ) -> ExecResult:
        op = _exec_op(cmd, shell, cwd, env, False, timeout, max_output_bytes, merge_output)
        return _srun(self._ops.run(op))

    def read_file(
        self, path: str, *, offset: Optional[int] = None, length: Optional[int] = None
    ) -> bytes:
        return _srun(self._ops.read_file(path, offset, length))

    def write_file(self, path: str, data: Union[bytes, str], *, mode: Optional[int] = None) -> None:
        _srun(self._ops.write_file(path, data, mode))

    def append_file(self, path: str, data: Union[bytes, str]) -> None:
        _srun(self._ops.append_file(path, data))

    def stat(self, path: str) -> FileInfo:
        return _srun(self._ops.stat(path))

    def list_dir(self, path: str) -> List[FileInfo]:
        return _srun(self._ops.list_dir(path))

    def mkdir(self, path: str, *, parents: bool = False) -> None:
        _srun(self._ops.mkdir(path, parents))

    def remove(self, path: str, *, recursive: bool = False) -> None:
        _srun(self._ops.remove(path, recursive))

    def rename(self, src: str, dst: str) -> None:
        _srun(self._ops.rename(src, dst))

    def ping(self) -> int:
        return _srun(self._ops.ping())

    def upload_to_object_store(self, path: str, key: str) -> int:
        return _srun(self._ops.upload(path, key))

    def download_from_object_store(self, key: str, path: str) -> int:
        return _srun(self._ops.download(key, path))

    def refresh_token(self) -> None:
        _srun(self._ops.refresh_token())

    def close(self) -> None:
        _srun(self._ops.close())


class SyncSandboxes:
    """``client.sandboxes.sync``: blocking twin of :class:`Sandboxes`."""

    def __init__(self, native: Any):
        self._ops = _ControlOps(native)

    def create(
        self,
        *,
        profile: Optional[str] = None,
        image: Optional[str] = None,
        cpu: Optional[str] = None,
        memory: Optional[str] = None,
        ephemeral_storage: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
        idle_timeout_seconds: Any = _UNSET,
        network: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        job_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        wait: bool = False,
        wait_timeout: float = 300.0,
    ) -> Sandbox:
        sandbox = _srun(
            self._ops.create(
                profile=profile,
                image=image,
                cpu=cpu,
                memory=memory,
                ephemeral_storage=ephemeral_storage,
                ttl_seconds=ttl_seconds,
                idle_timeout_seconds=idle_timeout_seconds,
                network=network,
                env=env,
                job_id=job_id,
                idempotency_key=idempotency_key,
            )
        )
        if wait and not sandbox.is_running:
            try:
                sandbox = self.wait_running(sandbox.id, timeout=wait_timeout)
            except TemplarError as err:
                _mark_not_started(err, sandbox.id)
                raise
        return sandbox

    def get(self, sandbox_id: str) -> Sandbox:
        return _srun(self._ops.get(sandbox_id))

    def list(self, *, job_id: Optional[str] = None) -> List[Sandbox]:
        return _srun(self._ops.list(job_id))

    def delete(self, sandbox_id: str) -> None:
        _srun(self._ops.delete(sandbox_id))

    def delete_by_job(self, job_id: str) -> int:
        return _srun(self._ops.delete_by_job(job_id))

    def token(
        self,
        sandbox_id: str,
        *,
        scopes: Optional[Sequence[str]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> Any:
        return _srun(self._ops.token(sandbox_id, scopes, ttl_seconds))

    def revoke_tokens(self, sandbox_id: str) -> None:
        _srun(self._ops.revoke_tokens(sandbox_id))

    def wait_running(
        self, sandbox_id: str, *, timeout: float = 300.0, poll_interval: float = 1.0
    ) -> Sandbox:
        return _srun(self._ops.wait_running(sandbox_id, timeout, poll_interval))

    def connect(
        self,
        sandbox_id: str,
        *,
        domain: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        token_ttl_seconds: Optional[int] = None,
        connect_timeout: Optional[float] = None,
        keepalive_interval: Optional[float] = None,
        refresh_margin: Optional[float] = None,
        control_timeout: Optional[float] = None,
        loopback_endpoint: Optional[Tuple[str, int]] = None,
    ) -> SandboxSession:
        native = _srun(
            self._ops.connect(
                sandbox_id,
                domain,
                scopes,
                token_ttl_seconds,
                connect_timeout,
                keepalive_interval,
                refresh_margin,
                control_timeout,
                loopback_endpoint,
            )
        )
        return SandboxSession(native)


__all__ = [
    "SUBPROTOCOL",
    "SUBPROTOCOLS",
    "TPLR_SUBPROTOCOL",
    "MAX_EXEC_TIMEOUT_SECONDS",
    "SANDBOX_DOMAIN_ENV",
    "Sandboxes",
    "SyncSandboxes",
    "Sandbox",
    "AsyncSandboxSession",
    "SandboxSession",
    "AsyncExecStream",
    "ExecStream",
    "ExecEvent",
    "ExecResult",
    "Exited",
    "FileInfo",
]
