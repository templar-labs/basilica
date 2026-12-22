"""What the runner needs from a sandbox, and a local implementation for tests.

The real implementations (``basilica_sandbox.py`` for the Basilica API, ``kube_sandbox.py`` for a
cluster running the sandbox operator of templar-labs/tplr#272 with the RL profile) must
give the same exec semantics as :class:`LocalSandbox`: one merged output stream in the order it was
produced, the process group killed at the timeout, and a head/tail cap with the dropped byte count.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import signal
import tempfile
import uuid
from dataclasses import dataclass
from typing import Protocol


@dataclass
class ExecResult:
    exit_code: int | None  # None when timed out
    output: str  # stdout and stderr merged, in order
    timed_out: bool = False
    dropped_bytes: int = 0


class SandboxError(RuntimeError):
    """Infrastructure failure (create, connect, pod death); the episode is not the model's fault."""


class Sandbox(Protocol):
    id: str
    workdir: str
    scratch: str  # a writable directory outside the repository

    async def exec(self, cmd: str, *, timeout_s: float, max_output_bytes: int) -> ExecResult: ...
    async def write_file(self, path: str, data: bytes) -> None: ...
    async def read_file(self, path: str) -> bytes: ...
    async def delete(self) -> None: ...


class SandboxProvider(Protocol):
    async def create(self, *, image: str, job: str, task: str, workdir: str, network: str,
                     cpu: float, memory_gib: float, lifetime_s: int) -> Sandbox: ...

    async def delete_job(self, job: str) -> int: ...


class HeadTail:
    """Output kept within a byte cap while streaming: the first half verbatim, then a rolling
    tail, so a command printing gigabytes never holds more than about three times the cap."""

    def __init__(self, cap: int):
        self.cap, self.head, self.tail, self.total = cap, bytearray(), bytearray(), 0

    def add(self, chunk: bytes) -> None:
        self.total += len(chunk)
        room = self.cap // 2 - len(self.head)
        if room > 0:
            self.head += chunk[:room]
            chunk = chunk[room:]
        self.tail += chunk
        if len(self.tail) > 2 * self.cap:
            del self.tail[: len(self.tail) - self.cap]

    def text(self) -> tuple[str, int]:
        if self.total <= self.cap:
            return (bytes(self.head) + bytes(self.tail)).decode("utf-8", "replace"), 0
        tail = bytes(self.tail[len(self.tail) - (self.cap - len(self.head)):])
        dropped = self.total - len(self.head) - len(tail)
        return (self.head.decode("utf-8", "replace") + f"\n[... {dropped} bytes removed ...]\n"
                + tail.decode("utf-8", "replace")), dropped


class LocalSandbox:
    """A sandbox on this machine for tests: a copy of a directory, commands run by bash in it.
    No isolation of any kind; never run model output with it outside tests."""

    def __init__(self, root: str, workdir: str):
        self.id = f"local-{uuid.uuid4().hex[:8]}"
        self.root = root
        self.workdir = workdir
        self.scratch = os.path.join(root, "scratch")
        os.makedirs(self.scratch, exist_ok=True)

    async def exec(self, cmd: str, *, timeout_s: float, max_output_bytes: int) -> ExecResult:
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", cmd, cwd=self.workdir, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True)
        out = HeadTail(max_output_bytes)

        async def drain():
            assert proc.stdout is not None
            while chunk := await proc.stdout.read(65536):
                out.add(chunk)
            await proc.wait()

        timed_out = False
        try:
            await asyncio.wait_for(drain(), timeout_s)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
        text, dropped = out.text()
        return ExecResult(None if timed_out else proc.returncode, text, timed_out, dropped)

    async def write_file(self, path: str, data: bytes) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)

    async def read_file(self, path: str) -> bytes:
        with open(path, "rb") as f:
            return f.read()

    async def delete(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


class LocalProvider:
    """Sandboxes as copies of local directories; ``images`` maps an image name to a directory
    that holds the repository. Records every create for the tests."""

    def __init__(self, images: dict[str, str]):
        self.images = images
        self.live: dict[str, tuple[str, LocalSandbox]] = {}
        self.created: list[dict] = []

    async def create(self, *, image: str, job: str, task: str, workdir: str, network: str,
                     cpu: float, memory_gib: float, lifetime_s: int) -> LocalSandbox:
        if image not in self.images:
            raise SandboxError(f"image {image!r} not found")
        root = tempfile.mkdtemp(prefix="sbx-")
        repo = os.path.join(root, "repo")
        await asyncio.to_thread(shutil.copytree, self.images[image], repo, symlinks=True)
        sb = LocalSandbox(root, repo)
        self.live[sb.id] = (job, sb)
        self.created.append(dict(image=image, job=job, task=task, network=network, id=sb.id))
        return sb

    async def delete_job(self, job: str) -> int:
        ids = [i for i, (j, _) in self.live.items() if j == job]
        for i in ids:
            await self.live.pop(i)[1].delete()
        return len(ids)
