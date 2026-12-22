#!/usr/bin/env python3
"""
Sandbox as an agent tool (beta) - one sandbox per agent episode, many
concurrent tool calls, cleanup by job id.

A coding agent's "run_python" tool runs model-written code in an isolated
sandbox with no network access instead of on your machine. Several episodes
run at once; each gets its own sandbox, grouped under one job id so a single
call removes them all, even if the script is interrupted.

Usage:
    export BASILICA_API_TOKEN="your-token"        # needs sandboxes:read/write
    export BASILICA_SANDBOX_DOMAIN="<sandbox domain of your deployment>"
    python3 38_sandbox_agent_tool.py
"""

import asyncio
import uuid

from basilica import BasilicaClient
from basilica.sandbox import AsyncSandboxSession

EPISODES = 4

# Stand-ins for model output: each episode makes a few tool calls.
TOOL_CALLS = [
    "print(sum(range(10)))",
    "import sys; print(sys.version.split()[0])",
    "raise SystemExit(3)",
]


async def run_python(session: AsyncSandboxSession, code: str) -> str:
    """The tool: run code, return what the model should see."""
    await session.write_file("/workspace/tool.py", code)
    result = await session.run(["python3", "/workspace/tool.py"], timeout=30, merge_output=True)
    status = "ok" if result.ok else f"exit {result.exit_code}"
    return f"[{status}] {result.output_text.strip()}"


async def episode(client: BasilicaClient, job_id: str, n: int) -> None:
    sb = await client.sandboxes.create(
        job_id=job_id,
        ttl_seconds=900,
        idempotency_key=f"{job_id}-{n}",  # a retried create returns the same sandbox
        wait=True,
    )
    async with await client.sandboxes.connect(sb.id) as session:
        for code in TOOL_CALLS:
            print(f"episode {n}: {await run_python(session, code)}")


async def main() -> None:
    client = BasilicaClient()
    job_id = f"agent-demo-{uuid.uuid4().hex[:8]}"
    try:
        await asyncio.gather(*(episode(client, job_id, n) for n in range(EPISODES)))
    finally:
        deleted = await client.sandboxes.delete_by_job(job_id)
        print(f"deleted {deleted} sandboxes of {job_id}")


if __name__ == "__main__":
    asyncio.run(main())
