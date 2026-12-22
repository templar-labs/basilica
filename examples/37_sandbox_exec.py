#!/usr/bin/env python3
"""
Sandbox exec (beta) - create a sandbox, run code in it, copy a file out,
delete it.

Sandboxes are billed while they exist; this script always deletes the one
it creates.

Usage:
    export BASILICA_API_TOKEN="your-token"        # needs sandboxes:read/write
    export BASILICA_SANDBOX_DOMAIN="<sandbox domain of your deployment>"
    python3 37_sandbox_exec.py
"""

import asyncio

from basilica import BasilicaClient

PROGRAM = b"""
import json, platform
print(json.dumps({"python": platform.python_version(), "answer": 6 * 7}))
"""


async def main() -> None:
    client = BasilicaClient()
    sb = await client.sandboxes.create(ttl_seconds=600, cpu="1", memory="1Gi", wait=True)
    print(f"sandbox {sb.id} is {sb.phase}")
    try:
        async with await client.sandboxes.connect(sb.id) as session:
            await session.write_file("/workspace/main.py", PROGRAM)

            # Run to completion and collect the output.
            result = await session.run(["python3", "/workspace/main.py"], timeout=60)
            print("exit code:", result.exit_code)
            print("stdout:", result.stdout_text.strip())

            # Stream a longer command as it runs.
            stream = await session.exec(
                shell="for i in 1 2 3; do echo tick $i; sleep 1; done", timeout=30
            )
            async for event in stream:
                if event.kind == "stdout":
                    print("streamed:", event.data.decode().strip())
                elif event.kind == "exited":
                    print("stream exited with", event.exited.exit_code)

            # Leave a file behind and read it back.
            await session.run(shell="uname -a > /workspace/uname.txt")
            print("uname:", (await session.read_file("/workspace/uname.txt")).decode().strip())
    finally:
        await client.sandboxes.delete(sb.id)
        print(f"deleted {sb.id}")


if __name__ == "__main__":
    asyncio.run(main())
