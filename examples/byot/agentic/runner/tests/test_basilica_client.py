"""The sandbox client (8.5) against a fake Basilica API and fake exec agents that speak the exec
protocol of templar-labs/tplr#272 with the 8.3 additions (templar-labs/tplr#2731),
then a whole episode (rollout + grading) through it.

The fake agent is a stand-in for tests only; the real agent's protocol was checked separately against
the built binary, and real episodes ran against it on k3s (see ../README.md)."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import websockets  # noqa: E402

from episode_runner import EpisodeConfig, EpisodeRunner, SessionSlot  # noqa: E402
from episode_runner.basilica_sandbox import BasilicaSandboxProvider  # noqa: E402
from episode_runner.sandbox import HeadTail  # noqa: E402
from test_runner import ScriptedClient, calc_task, fixer, make_repo, tokenizer  # noqa: E402


class FakeAgent:
    """Exec agent stand-in: one WebSocket server per sandbox, commands run in its root dir."""

    def __init__(self, root: str, secret: str):
        self.root, self.secret_hash = root, hashlib.sha256(secret.encode()).hexdigest()
        self.server = None
        self.port = 0

    async def start(self):
        async def handler(ws):
            hdr = ws.request.headers.get("x-exec-secret", "")
            if hashlib.sha256(hdr.encode()).hexdigest() != self.secret_hash:
                await ws.close(code=4401)
                return
            tasks = set()
            async for raw in ws:
                t = asyncio.create_task(self.op(ws, json.loads(raw)))
                tasks.add(t)
                t.add_done_callback(tasks.discard)

        self.server = await websockets.serve(handler, "127.0.0.1", 0, max_size=None)
        self.port = self.server.sockets[0].getsockname()[1]

    def path(self, p: str) -> str:
        return p  # tests use host paths for files

    async def op(self, ws, req):
        rid, op, args = req["id"], req["op"], req.get("args") or {}
        send = lambda **f: ws.send(json.dumps({"id": rid, **f}))  # noqa: E731
        if op == "ping":
            return await send(type="pong")
        if op == "write_file":
            with open(self.path(args["path"]), "wb") as f:
                f.write(base64.b64decode(args["data"]))
            return await send(type="ok")
        if op == "read_file":
            try:
                with open(self.path(args["path"]), "rb") as f:
                    return await send(type="file", path=args["path"], data=base64.b64encode(f.read()).decode())
            except FileNotFoundError:
                return await send(type="error", code="NOT_FOUND", message=args["path"])
        if op == "exec":
            cwd = os.path.join(self.root, args.get("cwd", "/").lstrip("/"))
            proc = await asyncio.create_subprocess_exec(
                *args["command"], cwd=cwd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT, start_new_session=True, env={**os.environ, **args.get("env", {})})
            cap = HeadTail(args.get("max_output_bytes") or 1 << 30)

            async def drain():
                while chunk := await proc.stdout.read(65536):
                    cap.add(chunk)
                await proc.wait()

            timed_out = False
            try:
                await asyncio.wait_for(drain(), args.get("timeout_s") or 1e9)
            except asyncio.TimeoutError:
                timed_out = True
                os.killpg(proc.pid, 9)
                await proc.wait()
            text, dropped = cap.text()
            if text:
                await send(type="stdout", data=text)
            exit_frame = dict(type="exit", code=137 if timed_out else proc.returncode, dropped_bytes=dropped)
            if timed_out:
                exit_frame["timed_out"] = True
            return await send(**exit_frame)
        await send(type="error", code="INVALID_REQUEST", message=op)


class FakeApi:
    """POST/GET/DELETE /v1/sandboxes; a sandbox is a copy of an image dir plus a FakeAgent."""

    def __init__(self, loop, images):
        self.loop, self.images, self.sandboxes, self.bodies, self.deleted = loop, images, {}, [], []
        api = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj=None):
                data = json.dumps(obj).encode() if obj is not None else b""
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api.bodies.append(body)
                fut = asyncio.run_coroutine_threadsafe(api.create(body), api.loop)
                self._send(201, fut.result(30))

            def do_GET(self):
                sid = self.path.rsplit("/", 1)[-1]
                if sid not in api.sandboxes:
                    return self._send(404, {"error": "not found"})
                self._send(200, {"sandboxId": sid, "domain": api.sandboxes[sid][1], "status": {"phase": "Running"}})

            def do_DELETE(self):
                if "?" in self.path:
                    return self._send(405, {"error": "method not allowed"})  # before 8.2: no job deletion
                sid = self.path.rsplit("/", 1)[-1]
                entry = api.sandboxes.pop(sid, None)
                if entry is None:
                    return self._send(404, {"error": "not found"})
                api.deleted.append(sid)
                asyncio.run_coroutine_threadsafe(api.stop(entry), api.loop).result(30)
                self._send(204)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"

    async def create(self, body):
        root = tempfile.mkdtemp(prefix="fake-sbx-")
        shutil.copytree(self.images[body["image"]], os.path.join(root, body["workdir"].lstrip("/")), symlinks=True)
        secret = os.urandom(8).hex()
        agent = FakeAgent(root, secret)
        await agent.start()
        sid = f"sb-{len(self.bodies)}"
        self.sandboxes[sid] = (agent, f"127.0.0.1:{agent.port}", root)
        return {"sandboxId": sid, "domain": f"127.0.0.1:{agent.port}", "execSecret": secret,
                "status": {"phase": "Pending", "conditions": []}}

    async def stop(self, entry):
        agent, _, root = entry
        agent.server.close()
        shutil.rmtree(root, ignore_errors=True)


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.scratch = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        shutil.rmtree(self.scratch, ignore_errors=True)

    def test_exec_files_and_cleanup(self):
        async def go():
            api = FakeApi(asyncio.get_running_loop(), {"calc": make_repo(self.tmp)})
            prov = BasilicaSandboxProvider(api.url, "tok", ws_scheme="ws", scratch=self.scratch)
            sb = await prov.create(image="calc", job="j1", task="t1", workdir="/testbed", network="none",
                                   cpu=2, memory_gib=4, lifetime_s=600)
            self.assertEqual(api.bodies[0]["profile"], "rl")
            self.assertEqual(api.bodies[0]["cpu"], "2000m")
            r = await sb.exec("cat calc.py; echo err >&2; exit 3", timeout_s=10, max_output_bytes=1000)
            self.assertEqual((r.exit_code, r.timed_out), (3, False))
            self.assertIn("return a - b", r.output)
            self.assertIn("err", r.output)
            r = await sb.exec("sleep 30", timeout_s=1, max_output_bytes=100)
            self.assertTrue(r.timed_out and r.exit_code is None)
            r = await sb.exec("seq 1 100000", timeout_s=10, max_output_bytes=1000)
            self.assertGreater(r.dropped_bytes, 0)
            await sb.write_file(f"{self.scratch}/x.bin", b"\x00\xffdata")
            self.assertEqual(await sb.read_file(f"{self.scratch}/x.bin"), b"\x00\xffdata")
            # Concurrent execs on one connection.
            rs = await asyncio.gather(*(sb.exec(f"sleep 0.5; echo {i}", timeout_s=10, max_output_bytes=100)
                                        for i in range(5)))
            self.assertEqual([x.output.strip() for x in rs], [str(i) for i in range(5)])
            sb2 = await prov.create(image="calc", job="j1", task="t2", workdir="/testbed", network="none",
                                    cpu=1, memory_gib=1, lifetime_s=600)
            await sb.delete()
            self.assertEqual(await prov.delete_job("j1"), 1)  # falls back to the client's own record
            self.assertEqual(api.sandboxes, {})
            self.assertEqual(sorted(api.deleted), sorted(["sb-1", "sb-2"]))
            await sb2.conn.close()
            api.http.shutdown()
        asyncio.run(go())

    def test_episode_through_the_client(self):
        async def go():
            api = FakeApi(asyncio.get_running_loop(), {"calc": make_repo(self.tmp)})
            prov = BasilicaSandboxProvider(api.url, "tok", ws_scheme="ws", scratch=self.scratch)
            runner = EpisodeRunner(EpisodeConfig(), tokenizer(), prov, ThreadPoolExecutor(4), "job-e")
            ep = await runner.run(calc_task(), 0, SessionSlot("s0", ScriptedClient(fixer), "g"), seed=1)
            self.assertEqual((ep.end_reason, ep.reward, ep.grade.status), ("submitted", 1.0, "passed"))
            self.assertEqual([b["network"] for b in api.bodies], ["none", "none"])
            self.assertEqual(api.sandboxes, {})  # rollout and grading sandboxes both deleted
            api.http.shutdown()
        asyncio.run(go())


if __name__ == "__main__":
    unittest.main()
