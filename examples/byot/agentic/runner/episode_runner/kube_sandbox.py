"""Sandboxes straight from a Kubernetes cluster that runs the sandbox operator (no Basilica API):
for development rigs such as a single-node k3s box. Creates `BasilicaSandbox` objects with
kubectl, waits for `Running`, and talks to the exec agent at the pod IP (the runner must be able to
reach pod IPs, e.g. on the node itself)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import secrets as pysecrets

from .basilica_sandbox import AGENT_ENV, AgentConnection
from .sandbox import ExecResult, SandboxError


class KubeSandbox:
    def __init__(self, name: str, workdir: str, conn: AgentConnection, provider: "KubectlSandboxProvider",
                 scratch: str = "/tmp"):
        self.id, self.workdir, self.conn, self.provider, self.scratch = name, workdir, conn, provider, scratch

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


class KubectlSandboxProvider:
    def __init__(self, namespace: str, *, kubectl: str = "kubectl", ready_timeout_s: float = 900,
                 ephemeral_storage: str | None = "10Gi"):
        self.ns, self.kubectl, self.ready_timeout_s = namespace, kubectl, ready_timeout_s
        self.ephemeral_storage = ephemeral_storage
        self.timings: list[dict] = []  # per sandbox: seconds to Running

    async def _kubectl(self, *args: str, stdin: bytes | None = None) -> str:
        proc = await asyncio.create_subprocess_exec(
            self.kubectl, *args, stdin=asyncio.subprocess.PIPE if stdin else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await proc.communicate(stdin)
        if proc.returncode != 0:
            raise SandboxError(f"kubectl {' '.join(args[:3])}: {err.decode()[-400:]}")
        return out.decode()

    async def create(self, *, image: str, job: str, task: str, workdir: str, network: str, cpu: float,
                     memory_gib: float, lifetime_s: int) -> KubeSandbox:
        name = "sb-" + pysecrets.token_hex(4)
        secret = pysecrets.token_hex(32)
        spec = {"image": image, "resources": {"cpu": f"{int(cpu * 1000)}m", "memory": f"{int(memory_gib * 1024)}Mi"},
                "ttlSeconds": min(int(lifetime_s), 7200), "idleTimeoutSeconds": 0,
                "execSecretHash": hashlib.sha256(secret.encode()).hexdigest(), "profile": "rl",
                "workdir": workdir, "job": job, "task": task, "network": network}
        if self.ephemeral_storage:
            spec["ephemeralStorage"] = self.ephemeral_storage
        obj = {"apiVersion": "basilica.ai/v1alpha1", "kind": "BasilicaSandbox",
               "metadata": {"name": name, "namespace": self.ns,
                            "labels": {"basilica.ai/job": job, "basilica.ai/task": task, "basilica.ai/profile": "rl"}},
               "spec": spec}
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await self._kubectl("apply", "-f", "-", stdin=json.dumps(obj).encode())
        try:
            while True:
                sb = json.loads(await self._kubectl("-n", self.ns, "get", "basilicasandbox", name, "-o", "json"))
                status = sb.get("status") or {}
                phase = status.get("phase")
                if phase == "Running":
                    break
                if phase == "Failed":
                    cond = (status.get("conditions") or [{}])[0]
                    raise SandboxError(f"sandbox {name} failed: {cond.get('reason')}: {cond.get('message')}")
                if loop.time() - t0 > self.ready_timeout_s:
                    raise SandboxError(f"sandbox {name} not Running after {self.ready_timeout_s:g}s")
                await asyncio.sleep(1)
            pod = json.loads(await self._kubectl("-n", self.ns, "get", "pod", name, "-o", "json"))
            ip = pod["status"]["podIP"]
            conn = await AgentConnection.open(f"ws://{ip}:9999/ws", secret)
            await conn.ping()
        except BaseException:
            await self.delete(name)
            raise
        self.timings.append(dict(name=name, image=image, network=network, running_s=round(loop.time() - t0, 1)))
        return KubeSandbox(name, workdir, conn, self)

    async def delete(self, name: str) -> None:
        await self._kubectl("-n", self.ns, "delete", "basilicasandbox", name, "--ignore-not-found", "--wait=false")

    async def delete_job(self, job: str) -> int:
        out = await self._kubectl("-n", self.ns, "delete", "basilicasandboxes", "-l", f"basilica.ai/job={job}",
                                  "--ignore-not-found", "--wait=false")
        return sum(1 for line in out.splitlines() if "deleted" in line)
