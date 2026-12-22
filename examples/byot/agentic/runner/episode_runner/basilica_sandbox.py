"""Async client for Basilica sandboxes (8.5): the HTTP API of the sandbox stack
(templar-labs/tplr#272) plus the exec agent's WebSocket protocol, implementing the
runner's ``SandboxProvider`` / ``Sandbox``.

API (``basilica-api``): ``POST /v1/sandboxes`` {image, cpu, memory, ttlSeconds, env}
returns {sandboxId, domain, execSecret (once), status: {phase}}; ``GET`` / ``DELETE
/v1/sandboxes/{id}``. The RL profile (8.2) adds {profile, job, task, network, workdir}; servers
without it ignore those fields. ``DELETE /v1/sandboxes?job=`` (8.4) deletes a job's sandboxes; until
it exists, ``delete_job`` deletes the sandboxes this client created.

Exec agent (``wss://{domain}/ws``, header ``x-exec-secret``): JSON frames {id, op, args}; replies
carry the request id. ``exec`` streams stdout/stderr frames and ends with {type: exit, code,
timed_out?, dropped_bytes?} (8.3 adds the last two and ``timeout_s`` / ``max_output_bytes`` /
``merge_stderr``); file ops reply once. Requests on one connection run concurrently.
"""
from __future__ import annotations

import asyncio
import base64
import itertools
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .sandbox import ExecResult, SandboxError

# Keep tools from paging or drawing progress bars (mini-swe-agent sets the same).
AGENT_ENV = {"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R", "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1",
             "GIT_PAGER": "cat"}


class AgentConnection:
    """One WebSocket to a sandbox's exec agent, with requests demultiplexed by id."""

    def __init__(self, ws):
        self.ws = ws
        self._ids = itertools.count(1)
        self._waiting: dict[str, asyncio.Queue] = {}
        self._reader = asyncio.create_task(self._read())
        self.closed: BaseException | None = None

    @classmethod
    async def open(cls, url: str, secret: str, *, open_timeout: float = 30) -> "AgentConnection":
        import websockets
        kw: dict = dict(max_size=None, open_timeout=open_timeout, ping_interval=20, ping_timeout=60)
        try:
            ws = await websockets.connect(url, additional_headers={"x-exec-secret": secret}, **kw)
        except TypeError:  # websockets < 14
            ws = await websockets.connect(url, extra_headers={"x-exec-secret": secret}, **kw)
        return cls(ws)

    async def _read(self):
        try:
            async for raw in self.ws:
                frame = json.loads(raw)
                q = self._waiting.get(frame.get("id", ""))
                if q is not None:
                    q.put_nowait(frame)
        except Exception as e:  # noqa: BLE001 (surfaced to every waiting request)
            self.closed = e
        finally:
            self.closed = self.closed or ConnectionError("connection closed")
            for q in self._waiting.values():
                q.put_nowait({"type": "_closed"})

    async def _request(self, op: str, args: dict):
        if self.closed:
            raise SandboxError(f"exec agent connection closed: {self.closed}")
        rid = f"r{next(self._ids)}"
        q: asyncio.Queue = asyncio.Queue()
        self._waiting[rid] = q
        await self.ws.send(json.dumps({"id": rid, "op": op, "args": args}))
        return rid, q

    async def _one(self, op: str, args: dict, timeout: float) -> dict:
        rid, q = await self._request(op, args)
        try:
            frame = await asyncio.wait_for(q.get(), timeout)
        finally:
            self._waiting.pop(rid, None)
        if frame["type"] == "_closed":
            raise SandboxError(f"exec agent connection closed during {op}")
        if frame["type"] == "error":
            raise SandboxError(f"{op}: {frame.get('code')}: {frame.get('message')}")
        return frame

    async def ping(self, timeout: float = 10) -> None:
        await self._one("ping", {}, timeout)

    async def exec(self, argv: list[str], *, cwd: str, timeout_s: float, max_output_bytes: int,
                   env: dict | None = None) -> ExecResult:
        rid, q = await self._request("exec", {"command": argv, "cwd": cwd, "timeout_s": timeout_s,
                                              "max_output_bytes": max_output_bytes, "merge_stderr": True,
                                              "env": env or {}})
        out = []
        try:
            while True:
                # The agent kills at timeout_s; allow for the drain and the network on top.
                frame = await asyncio.wait_for(q.get(), timeout_s + 60)
                kind = frame["type"]
                if kind in ("stdout", "stderr"):
                    out.append(frame.get("data", ""))
                elif kind == "exit":
                    timed_out = bool(frame.get("timed_out"))
                    return ExecResult(None if timed_out else int(frame["code"]), "".join(out), timed_out,
                                      int(frame.get("dropped_bytes") or 0))
                elif kind == "error":
                    raise SandboxError(f"exec: {frame.get('code')}: {frame.get('message')}")
                elif kind == "_closed":
                    raise SandboxError("exec agent connection closed during exec")
        except asyncio.TimeoutError:
            raise SandboxError(f"exec: no exit frame within {timeout_s + 60:g}s") from None
        finally:
            self._waiting.pop(rid, None)

    async def read_file(self, path: str, timeout: float = 120) -> bytes:
        frame = await self._one("read_file", {"path": path}, timeout)
        return base64.b64decode(frame["data"])

    async def write_file(self, path: str, data: bytes, timeout: float = 120) -> None:
        await self._one("write_file", {"path": path, "data": base64.b64encode(data).decode()}, timeout)

    async def close(self) -> None:
        try:
            await self.ws.close()
        finally:
            self._reader.cancel()


@dataclass
class BasilicaSandbox:
    id: str
    workdir: str
    conn: AgentConnection
    provider: "BasilicaSandboxProvider"
    scratch: str = "/tmp"

    async def exec(self, cmd: str, *, timeout_s: float, max_output_bytes: int) -> ExecResult:
        return await self.conn.exec(["bash", "-c", cmd], cwd=self.workdir, timeout_s=timeout_s,
                                    max_output_bytes=max_output_bytes, env=AGENT_ENV)

    async def write_file(self, path: str, data: bytes) -> None:
        await self.conn.write_file(path, data)

    async def read_file(self, path: str) -> bytes:
        return await self.conn.read_file(path)

    async def delete(self) -> None:
        try:
            await self.conn.close()
        finally:
            await self.provider.delete(self.id)


@dataclass
class BasilicaSandboxProvider:
    """``api_url`` e.g. https://api.basilica.ai; ``token`` a bearer token for it.
    ``ws_url`` builds the exec agent's URL from a sandbox's domain."""
    api_url: str
    token: str
    ws_scheme: str = "wss"
    ready_timeout_s: float = 900
    max_concurrent_creates: int = 64
    scratch: str = "/tmp"  # writable directory outside the repository, in every task image
    created: dict[str, str] = field(default_factory=dict)  # sandbox id: job

    def __post_init__(self):
        self._creates = asyncio.Semaphore(self.max_concurrent_creates)

    def ws_url(self, domain: str) -> str:
        return f"{self.ws_scheme}://{domain}/ws"

    async def _http(self, method: str, path: str, body: dict | None = None, ok=(200, 201, 202, 204)):
        def call():
            req = urllib.request.Request(self.api_url.rstrip("/") + path, method=method,
                                         data=json.dumps(body).encode() if body is not None else None,
                                         headers={"Authorization": f"Bearer {self.token}",
                                                  "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    raw = r.read()
                    return r.status, json.loads(raw) if raw else None
            except urllib.error.HTTPError as e:
                return e.code, (e.read() or b"")[:500].decode("utf-8", "replace")
        status, data = await asyncio.to_thread(call)
        if status not in ok:
            raise SandboxError(f"{method} {path}: HTTP {status}: {data}")
        return status, data

    async def create(self, *, image: str, job: str, task: str, workdir: str, network: str, cpu: float,
                     memory_gib: float, lifetime_s: int) -> BasilicaSandbox:
        body = {"image": image, "cpu": f"{int(cpu * 1000)}m", "memory": f"{int(memory_gib * 1024)}Mi",
                "ttlSeconds": int(lifetime_s), "env": [],
                # RL profile (8.2); ignored by servers without it.
                "profile": "rl", "job": job, "task": task, "network": network, "workdir": workdir,
                "idleTimeoutSeconds": 0}
        async with self._creates:
            _, data = await self._http("POST", "/v1/sandboxes", body)
        sid, domain, secret = data["sandboxId"], data["domain"], data.get("execSecret")
        self.created[sid] = job
        if not secret:
            await self.delete(sid)
            raise SandboxError(f"sandbox {sid}: the API returned no exec secret")
        try:
            conn = await self._wait_ready(sid, domain, secret)
        except BaseException:
            await self.delete(sid)
            raise
        return BasilicaSandbox(sid, workdir, conn, self, self.scratch)

    async def _wait_ready(self, sid: str, domain: str, secret: str) -> AgentConnection:
        loop = asyncio.get_running_loop()
        deadline, delay, last = loop.time() + self.ready_timeout_s, 1.0, ""
        while loop.time() < deadline:
            _, data = await self._http("GET", f"/v1/sandboxes/{sid}")
            phase = (data or {}).get("status", {}).get("phase", "")
            if phase in ("Failed", "Terminated", "Expired"):
                raise SandboxError(f"sandbox {sid} is {phase}: {data.get('status')}")
            if phase == "Running":
                try:
                    conn = await AgentConnection.open(self.ws_url(domain), secret)
                    await conn.ping()
                    return conn
                except Exception as e:  # noqa: BLE001 (the agent may not listen yet)
                    last = f"{type(e).__name__}: {e}"
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 10)
        raise SandboxError(f"sandbox {sid} not ready within {self.ready_timeout_s:g}s ({last})")

    async def delete(self, sid: str) -> None:
        self.created.pop(sid, None)
        await self._http("DELETE", f"/v1/sandboxes/{sid}", ok=(200, 202, 204, 404))

    async def delete_job(self, job: str) -> int:
        try:
            _, data = await self._http("DELETE", f"/v1/sandboxes?job={job}", ok=(200, 202, 204))
            n = int((data or {}).get("deleted", 0)) if isinstance(data, dict) else 0
        except SandboxError:
            n = 0  # a server without job deletion (before 8.2)
        mine = [sid for sid, j in list(self.created.items()) if j == job]
        await asyncio.gather(*(self.delete(sid) for sid in mine), return_exceptions=True)
        return n + len(mine)
