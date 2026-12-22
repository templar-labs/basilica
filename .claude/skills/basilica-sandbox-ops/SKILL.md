---
name: basilica-sandbox-ops
description: Use when the user wants to run untrusted or agent-generated code in an isolated Basilica sandbox (beta), from the CLI (`basilica sandbox`) or the Python/Rust SDK (`client.sandboxes`), including agent tool execution, RL rollouts, file copy and cleanup.
---

# Basilica Sandbox Ops (beta)

A sandbox is a short-lived isolated container. Create it through the API,
then run commands and move files over the data plane. Full guide:
`docs/sandboxes.md`.

## Preconditions

Check all three before creating anything:

```bash
export BASILICA_EXPERIMENTAL_SANDBOX=1          # CLI beta gate
basilica logout && basilica login              # login now carries sandboxes:read/write
export BASILICA_SANDBOX_DOMAIN=<sandbox domain of the deployment>
basilica balance                                # sandboxes are billed while they exist
```

- Never guess the sandbox domain. If the user has not given it, ask. Clients
  refuse to send a token to any host other than `<sandbox id>.<domain>`.
- A `403` / `AuthorizationError` means the login or API token lacks the
  sandbox scopes: log out and in again with the flag set.
- `402` / `InsufficientBalanceError`: fund first (`basilica fund --usd <amount>`).
- `sandboxes_disabled`: the feature is off for this account or deployment.

## CLI

```bash
ID=$(basilica --json sandbox create --ttl 900 --wait | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
basilica sandbox exec "$ID" -- python3 -c 'print(1)'      # argv, no shell
basilica sandbox exec "$ID" --shell 'cd /workspace && make test'
printf 'input' | basilica sandbox exec "$ID" --stdin -- cat
basilica sandbox cp ./file.py "$ID:/workspace/"
basilica sandbox cp "$ID:/workspace/out.json" ./out.json
basilica sandbox delete "$ID" --yes
```

- `exec` returns the remote exit status (124 on timeout, 128+N on signal N).
- One exec (and one `shell`) lasts at most 960 s: `--timeout` above that is
  refused. Run longer work detached (`--shell 'nohup CMD > /workspace/log
  2>&1 &'`) and poll the log with further `exec` calls.
- Ctrl+C interrupts; a second Ctrl+C within 2 s kills the remote command.
- If `create --wait` fails, the sandbox may still exist: the error carries
  `sandbox_id`; delete it.
- `shell` is line-based with no TTY; do not run full-screen programs.
- Never pass a token on the command line. `basilica sandbox token` prints
  one only for a client the user is building; treat it as a password.

## Python SDK

```python
client = BasilicaClient()
sb = await client.sandboxes.create(ttl_seconds=900, job_id=run_id, wait=True)
async with await client.sandboxes.connect(sb.id) as session:
    result = await session.run(["python3", "-c", code], timeout=60, merge_output=True)
    # result.ok, result.exit_code, result.output_text, result.exited.truncated
await client.sandboxes.delete(sb.id)
```

- Blocking code: `client.sandboxes.sync` (same methods).
- Many episodes: one sandbox each, a shared `job_id`, and
  `delete_by_job(job_id)` in a `finally`. Pass `idempotency_key` so a
  retried create does not create a second sandbox.
- A session runs at most 16 long-running ops at once.
- `timeout=` is at most 960 s (`MAX_EXEC_TIMEOUT_SECONDS`); run longer work
  detached and poll. A failed `create(wait=True)` exception carries
  `sandbox_id`: delete that sandbox.
- Catch `SandboxOperationError` (`.code`), `SandboxDisconnected`,
  `SandboxNotFound`; all derive from `BasilicaError`.

## Cost and cleanup rules

- `create` is chargeable. Always set `--ttl` / `ttl_seconds` to the
  shortest useful value, and always delete when done (`trap` in shell,
  `finally` in Python).
- Default network is `none` (no egress, not even DNS). Ask before using
  `--network internet`.
- Copy results out before the TTL ends; everything inside is deleted.
