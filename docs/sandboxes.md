# Sandboxes (beta)

A sandbox is a short-lived, isolated container for running untrusted or
agent-generated code: tool calls of a coding agent, rollouts of an RL
environment, test runs. You create it through the Basilica API, then run
commands and move files over a WebSocket data plane. It is deleted when
you delete it, when its TTL ends, or (agent profile) after it has been idle
for its idle timeout.

> **Beta.** Sandboxes may be off for your account or deployment
> (`sandboxes_disabled`). The CLI command is hidden behind a flag, and the
> API, SDK surface and limits may change before general availability. The
> wire protocol is versioned; see [Compatibility](#versioning-and-compatibility).

## Before you start

1. **Turn on the CLI beta and log in again** so your login carries the
   sandbox scopes (`sandboxes:read`, `sandboxes:write`):

   ```bash
   export BASILICA_EXPERIMENTAL_SANDBOX=1
   basilica logout && basilica login
   ```

   API tokens used by the SDK need the same two scopes.

2. **Configure the sandbox domain.** Each sandbox is reached at
   `wss://<sandbox id>.<sandbox domain>/v1/ws`. The domain belongs to the
   deployment you use and has no built-in default; clients refuse to send a
   token anywhere else.

   ```bash
   export BASILICA_SANDBOX_DOMAIN=<sandbox domain of your deployment>
   ```

   or, for the CLI, in `~/.config/basilica/config.toml`:

   ```toml
   [sandbox]
   domain = "<sandbox domain of your deployment>"
   ```

3. **Check your balance.** Sandboxes are billed while they exist
   (`basilica balance`, `basilica fund --usd 25`). A create without enough
   credit fails with HTTP 402 / `InsufficientBalanceError`.

## CLI

```bash
# Create, wait until running, print the id
basilica sandbox create --ttl 1800 --cpu 2 --memory 4Gi --wait

# Run a command (argv, no shell); output streams, exit status passes through
basilica sandbox exec sb-0123456789abcdef -- python -c 'print(6 * 7)'

# A shell command line
basilica sandbox exec sb-0123456789abcdef --shell 'ls -la /workspace | wc -l'

# Feed local stdin to the command
cat data.csv | basilica sandbox exec sb-0123456789abcdef --stdin -- wc -l

# Copy files in and out (one side is <sandbox id>:<path>)
basilica sandbox cp ./train.py sb-0123456789abcdef:/workspace/
basilica sandbox cp sb-0123456789abcdef:/workspace/out.json ./out.json

# Interactive, line-based shell (no TTY: full-screen programs do not work)
basilica sandbox shell sb-0123456789abcdef

# Inspect and clean up
basilica sandbox list
basilica sandbox status sb-0123456789abcdef
basilica sandbox delete sb-0123456789abcdef --yes
basilica sandbox delete --job-id my-eval-run --yes
```

| Command | Notes |
| --- | --- |
| `create` | `--profile agent\|rl`, `--image`, `--cpu`, `--memory`, `--disk`, `--ttl`, `--idle-timeout` / `--no-idle-timeout`, `--network none\|mirror\|internet`, `-e KEY=VALUE`, `--env-file`, `--job-id`, `--idempotency-key`, `--wait`. Platform variables (`BASILICA_*`, `SANDBOX_*`, `AWS_*`, `PATH`, …) cannot be set. If `--wait` fails after the sandbox was created, the error names the sandbox (`sandbox_id` with `--json`) and how to delete it: it is billed until deleted or expired. |
| `exec` | `--shell`, `--cwd`, `-e KEY=VALUE`, `--timeout` (at most 960 s, see [Limits](#limits-and-behaviour)), `--stdin`. Ctrl+C sends `INT` to the remote process; a second Ctrl+C within 2 s sends `KILL`. Exit status: the remote code, `124` on timeout, `128+N` when killed by signal N. `--json` prints stdout, stderr and the exit details. |
| `shell` | `--shell` (default `/bin/sh`), `--cwd`. Keepalive is automatic. The shell is one exec, so it ends after at most 960 s; it prints its limit when it starts. |
| `cp` | Single files. Mode bits of an uploaded file are kept. A download goes to a temporary file that replaces the destination only when the copy completes. |
| `token` | Mints a data-plane token for your own client (`--scope exec,fs:read,fs:write,transfer`, `--ttl`). Prints only the token on stdout. `--revoke` invalidates every token of the sandbox. |

No command takes a secret on the command line: tokens are minted on demand
from your login and never appear in argv, URLs or logs.

## Python SDK

The sandbox API is async-first. `client.sandboxes.sync` has the same
methods for blocking code.

```python
import asyncio
from basilica import BasilicaClient

async def main() -> None:
    client = BasilicaClient()
    sb = await client.sandboxes.create(ttl_seconds=900, cpu="1", memory="2Gi", wait=True)
    try:
        async with await client.sandboxes.connect(sb.id) as session:
            await session.write_file("/workspace/main.py", b"print('hi')\n")
            result = await session.run(["python", "/workspace/main.py"], timeout=60)
            print(result.exit_code, result.stdout_text)

            # Streaming, with stdin and signals
            stream = await session.exec(["cat"], stdin=True)
            await stream.write_stdin(b"echo me\n")
            await stream.close_stdin()
            async for event in stream:
                if event.kind == "stdout":
                    print(event.data.decode(), end="")
    finally:
        await client.sandboxes.delete(sb.id)

asyncio.run(main())
```

- `create(...)` takes the same options as the CLI; `idempotency_key=`
  makes a retried create return the same sandbox; `job_id=` groups
  sandboxes so `delete_by_job(job_id)` removes them together.
- `connect(id, domain=...)` opens a session (domain defaults to
  `BASILICA_SANDBOX_DOMAIN`). A session runs up to 16 long-running ops at
  once (exec, file reads/writes, transfers); more wait for a free slot.
- `run(...)` returns an `ExecResult` (`stdout`, `stderr`, `exit_code`,
  `ok`, `exited.truncated`). A non-zero exit is a result, not an exception.
- Files: `read_file`, `write_file`, `append_file`, `stat`, `list_dir`,
  `mkdir`, `remove`, `rename`.
- Object storage: `upload_to_object_store(path, key)` and
  `download_from_object_store(key, path)` go through URLs the API presigns;
  the sandbox never holds storage credentials.
- `exec(..., timeout=)` / `run(..., timeout=)` may run past
  `MAX_EXEC_TIMEOUT_SECONDS` (960): the session presents a fresh token on the
  same connection before every expiry, so the limit is the sandbox TTL.
  See [Limits](#limits-and-behaviour).
- Errors: `SandboxNotFound`, `SandboxOperationError` (`code` such as
  `not_found`, `permission_denied`, `too_many_ops`), `SandboxDisconnected`,
  `SandboxTimeout`, `InsufficientBalanceError`, plus the SDK's
  `AuthorizationError` / `ValidationError`. All derive from `BasilicaError`.
  If `create(wait=True)` fails after the sandbox was created, the exception's
  `sandbox_id` names it; delete it, it is billed until deleted or expired.

Runnable: [`examples/37_sandbox_exec.py`](../examples/37_sandbox_exec.py),
[`examples/38_sandbox_agent_tool.py`](../examples/38_sandbox_agent_tool.py),
[`examples/39_sandbox_cli.sh`](../examples/39_sandbox_cli.sh).

## Rust SDK

`basilica_sdk::sandbox` has the REST methods on `BasilicaClient`
(`create_sandbox`, `get_sandbox`, `list_all_sandboxes`, `delete_sandbox`,
`delete_sandboxes_by_job`, `create_sandbox_token`, `revoke_sandbox_tokens`)
and, behind the opt-in feature `sandbox`, `SandboxSession` for the data
plane:

```toml
basilica-sdk = { version = "0.37", features = ["sandbox"] }
```

```rust
use std::sync::Arc;
use basilica_sdk::sandbox::{CreateSandboxRequest, SandboxSession, SessionOptions};

let client = Arc::new(client);
let created = client.create_sandbox(&CreateSandboxRequest::default(), None).await?;
let id = created.sandbox.id.clone();
client.wait_for_sandbox_running(&id, Duration::from_secs(180), Duration::from_secs(1)).await?;
let session = SandboxSession::connect(Arc::clone(&client), &id, SessionOptions::new(&domain)?).await?;
let out = session.run_command(["uname", "-a"]).await?;
println!("{}", String::from_utf8_lossy(&out.stdout));
session.close().await;
client.delete_sandbox(&id).await?;
```

A session from `SandboxSession::connect` renews its token in band, so
`exec` accepts a `timeout_s` up to the sandbox TTL. Only a session built from
a fixed grant (`connect_with_grant`) refuses a `timeout_s` above
`sandbox::MAX_EXEC_TIMEOUT_SECONDS`, with `SandboxError::ExecTimeoutTooLong`.
Either way a timeout may be shortened to what the connection can carry;
`ExecHandle::timeout_s` reports the timeout used.

If your application installs a `tracing` subscriber, switch off the targets
in `sandbox::SENSITIVE_LOG_TARGETS` (`tungstenite`, `tokio_tungstenite`)
whatever `RUST_LOG` says: at `trace` level they log the WebSocket upgrade
request, token included. The `basilica` CLI always does.

```rust
let filter = tracing_subscriber::EnvFilter::from_default_env()
    .add_directive("tungstenite=off".parse()?)
    .add_directive("tokio_tungstenite=off".parse()?);
```

## Security model

- The control plane uses your normal Basilica authentication. Data-plane
  tokens are short-lived, scoped (`exec`, `fs:read`, `fs:write`,
  `transfer`) and bound to one sandbox; `token --revoke` /
  `revoke_tokens` invalidates all of them.
- Clients send the token only in `Sec-WebSocket-Protocol`
  (`basilica.sandbox.v1, bearer.<token>`), never in a URL, and only to a
  host that is exactly `<sandbox id>.<configured sandbox domain>`. TLS is
  always verified.
- Tokens are redacted in `Debug`/`repr` output. A token you reveal
  (`basilica sandbox token`, `SandboxToken.reveal()`) is a password for
  that sandbox until it expires.
- `network none` (the default) has no egress at all, not even DNS. The
  agent profile may also use `internet` (TCP 80/443 to public addresses,
  payment-verified accounts only); the rl profile may use `mirror`
  (package mirrors only).

## Limits and behaviour

- Exec has no TTY. Output beyond the per-exec limit keeps the head and the
  tail and sets `truncated`.
- Sessions send a keepalive every 20 s and mint a new token about a minute
  before the current one expires (halfway through a token that lives less
  than two minutes). New ops go to the new connection; ops in flight stay
  on the old one, which the server closes 60 s after its token expired
  (close code `4001`). The next op then reconnects with a fresh token;
  ops still in flight on the closed connection fail with
  `SandboxDisconnected`.
- **An exec lasts as long as its sandbox, not as long as one token.** It
  stays on the connection it started on, and one token carries that
  connection for at most 900 s plus a 60 s grace. A session renews the token
  on the same connection before every expiry, so an exec may run up to the
  sandbox TTL; the limit to plan against is the TTL. Against a server that
  does not accept in-band renewal, a timeout is shortened to the time left on
  the connection (the SDK opens a fresh connection first when that gives the
  exec its full timeout), so the exec ends as timed out (`124` in the CLI)
  instead of losing its connection. If renewal fails (control plane
  unreachable, tokens revoked) the connection closes and the exec fails with
  `SandboxDisconnected`, which is an infrastructure failure to re-run, not a
  result. Work that must survive a disconnect still belongs detached:

  ```bash
  basilica sandbox exec "$ID" --shell 'nohup python3 train.py > /workspace/train.log 2>&1 & echo $! > /workspace/train.pid'
  basilica sandbox exec "$ID" --shell 'kill -0 "$(cat /workspace/train.pid)" && echo running || echo done'
  basilica sandbox exec "$ID" -- tail -n 20 /workspace/train.log
  ```
- A sandbox past its TTL, or idle past its idle timeout, is deleted with
  everything in it. Copy results out first.

## Versioning and compatibility

The data plane speaks WebSocket subprotocol **`basilica.sandbox.v1`**.
Clients offer exactly that version and refuse a server that selects
anything else.

The rule for changes:

- **Within v1, additive only.** New optional fields, new event types,
  new error codes. Clients ignore unknown fields and event types and treat
  unknown error codes as `unknown`; servers keep accepting every v1
  request shape.
- **Breaking changes need v2.** A renamed or removed field, a changed
  meaning, or a new required field ships as `basilica.sandbox.v2`, offered
  by servers alongside v1 for a deprecation window announced in the
  changelog. Clients move by offering v2.

The REST API is under `/v1/sandboxes` and follows the same rule.
