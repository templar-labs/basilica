# AGENTS.md

This directory is the customer-facing surface for Templar: the `tplr` CLI, the Python and Rust SDKs, and runnable examples. Paths in this guide resolve from this directory, whether it is `public/` in the monorepo or the root of the public distribution repository.

Start here:

- CLI source: `crates/basilica-cli/src/`
- Python SDK: `crates/basilica-sdk-python/`
- user docs: `docs/GETTING-STARTED.md`, `docs/quickstart.md`, `examples/`

## What To Use

Use these repo-local skills for agent work:

- [Account operations](.claude/skills/basilica-account-ops/SKILL.md)
  - login, device-code auth, API tokens, balance, card funding, payment history
- [Rentals operations](.claude/skills/basilica-rentals-ops/SKILL.md)
  - machine discovery, SSH keys, direct rentals, volumes, copy/exec/ssh, teardown
- [Serverless operations](.claude/skills/basilica-serverless-ops/SKILL.md)
  - `tplr deploy`, `summon`, vLLM, SGLang, Tau, scale/logs/share-token
- [SDK operations](.claude/skills/basilica-sdk-ops/SKILL.md)
  - Python automation, SDK caveats, blocking deploy semantics, low-level API gaps
- [Sandbox operations (beta)](.claude/skills/basilica-sandbox-ops/SKILL.md)
  - isolated sandboxes for agent tool calls and RL rollouts: `tplr sandbox`, `client.sandboxes`, cleanup by job id

For a single end-to-end playbook with copyable flows, use:

- [Agent cloud operations](docs/agent-cloud-ops.md)
  - auth, funding, rentals, deploys, inference, Tau, SDK, cleanup

## Routing

If the request is about:

- account setup, credits, card funding, or top-up: use `basilica-account-ops`
- direct GPU/CPU machines, SSH access, training boxes, or persistent rented hosts: use `basilica-rentals-ops`
- HTTP services, inference endpoints, public URLs, or self-hosted apps: use `basilica-serverless-ops`
- Python code, notebooks, scripts, CI automation, or typed programmatic access: use `basilica-sdk-ops`
- running untrusted or agent-generated code in an isolated, short-lived container (agent tools, RL rollouts, test runs): use `basilica-sandbox-ops` (beta; see `docs/sandboxes.md`)
- distributed PyTorch / NCCL collective workloads (DDP, DiLoCo, FSDP), multi-rank training with `torch.distributed`: use the `@tplr.distributed` SDK surface (see "Distributed Training" below)

## Distributed Training

When the user wants multi-rank PyTorch training (DDP, DiLoCo, FSDP, any
NCCL-collective workload), the canonical SDK surface is the
`@tplr.distributed` decorator. ONE entry point handles both shapes:

```python
import tplr
from tplr import ProviderFilter, WorldSize


@tplr.distributed(
    name="dlc-...",
    image="ghcr.io/templar-labs/basilica/basilica-distributed-trainer:latest",
    world_size=WorldSize(min=2, target=4, max=4),
    gpu_count=1,
    gpu_models=["A100"],
    provider_filter=ProviderFilter(include=["hyperstack", "verda"]),
    topology_spread="pack",        # required for direct WG mesh on NCCL
    bench=True,                    # opt-in NCCL bandwidth probe
)
def train():
    import os, torch, torch.distributed as dist
    dist.init_process_group(backend="nccl")
    # ... uses os.environ['RANK'] / ['WORLD_SIZE'] / ['LOCAL_RANK'] ...
    dist.destroy_process_group()


with train() as training:               # auto-cleanup on scope exit
    training.wait_until_complete(timeout=1800)
    print(training.bench)               # BenchResult | None
```

For BYO launchers (torchrun, mpirun, accelerate), pass `command=[...]`
and `tplr.distributed(...)` returns a `DistributedTraining` directly
(factory mode):

```python
training = tplr.distributed(
    name="dlc-byo-launcher",
    image="ghcr.io/templar-labs/basilica/basilica-distributed-trainer:latest",
    command=[
        "torchrun",
        "--rdzv-backend=etcd",
        "--rdzv-endpoint=$TPLR_RDZV_ENDPOINT",
        "--rdzv-id=$TPLR_RDZV_ID",
        "--nnodes=$TPLR_WORLD_TARGET",
        "--nproc-per-node=$TPLR_GPUS_PER_POD",
        "/workspace/my_training.py",
    ],
    world_size=WorldSize(min=2, target=2, max=4),
    gpu_count=1,
    gpu_models=["A100"],
    provider_filter=ProviderFilter(include=["hyperstack", "verda"]),
    topology_spread="pack",
)
with training:
    training.scale(target=3)
```

Rules:

- ONE canonical surface: `@tplr.distributed` (decorator) or
  `tplr.distributed(command=[...])` (factory). Both return a
  `DistributedTraining` context manager.
- Use `with training:` for mid-run orchestration (`scale()`,
  `wait_until_*`, `logs()`, `bench`). Bare call is fire-and-forget with
  auto-cleanup.
- `bench=True` (bool) opts in to the per-UD NCCL bandwidth probe. Read
  via `training.bench` (`BenchResult | None`); `None` means "no
  measurement" regardless of why. Use `training.bench_diagnostics` only
  for the rare debug case.
- DO NOT use `client.deploy_distributed_managed(...)`, `bench="on-start"`,
  `training.bench_status`, or `training.wait_until_bench_complete()` --
  all four were REMOVED in 0.30.0 (SDK-S7) and now raise
  `AttributeError` / `ImportError` / `ValidationError`. The
  `@tplr.distributed` decorator is the ONE canonical surface; see
  the SDK README's "Migration from the legacy surface" table for the
  per-symbol mapping.
- Worked examples: `examples/20_distributed_diloco.py` (decorator +
  bench + DiLoCo), `examples/21_distributed_torchrun.py` (BYO command +
  mid-run scale), `examples/22_distributed_with_bench.py` (bench-result
  inspection + JSON dump).
- User-facing runbooks in the backend repository:
  [distributed NCCL](https://github.com/templar-labs/tplr/blob/main/docs/runbooks/USER-RUNBOOK-DISTRIBUTED-NCCL.md) and
  [bring your own trainer image](https://github.com/templar-labs/tplr/blob/main/docs/runbooks/BRINGING-YOUR-OWN-TRAINER-IMAGE.md).

## Canonical Agent Rules

### 1. Pick the right control plane

- Prefer the CLI for interactive operator workflows.
- Prefer the Python SDK for repeatable automation and code generation.
- Prefer direct rentals over serverless deploys when the workload needs SSH, custom system setup, distributed training, or huge models that may take too long to pass deployment health checks.

### 2. Use the real auth path

- For CLI usage, the canonical path is:

```bash
curl -sSL https://tplr.ai/install.sh | bash
tplr login
```

- For headless terminals, SSH boxes, or remote shells, use:

```bash
tplr login --device-code
```

- Use API tokens mainly for SDK/programmatic work:

```bash
tplr tokens create my-agent-token
export TPLR_API_TOKEN="basilica_..."
```

### 3. Treat cost-bearing actions as explicit

Do not create chargeable resources unless the user asked for it. These usually incur cost:

- `tplr up ...`
- `tplr deploy ...`
- `tplr deploy vllm ...`
- `tplr deploy sglang ...`
- `tplr summon ...`
- SDK equivalents like `start_secure_cloud_rental()` and `deploy()`

Safe read-mostly operations include:

- `tplr balance`
- `tplr fund --usd <amount>` (creates a checkout; nothing is charged until someone pays it)
- `tplr fund list`
- `tplr ls`
- `tplr ps`
- `tplr status <id>`
- `tplr deploy ls`
- `tplr deploy status <name>`
- SDK health/list/get calls

### 4. Always include cleanup intent

When you create resources, prefer cleanup-friendly defaults:

- set `--ttl` / `ttl_seconds` for deployments unless the user explicitly wants persistence
- call out whether the resource will persist after the current task
- tear down rentals with `tplr down <rental-id>` when the task is finished unless the user asked to keep them

### 5. Use current command names

The current CLI uses:

- `tplr deploy delete ...`
- not `basilica deployments delete ...`

Be careful with stale examples in old docs or transcripts.

### 6. Understand default exposure

- deploys are public by default
- `--private` changes the deploy to share-token-gated access

### 7. Know the current gaps

- CLI exposes balance + card funding, but not a rich spend-history surface
- Python SDK exposes balance, usage history and card purchases (`create_card_purchase`, `get_card_purchase`, `list_card_purchases`). The card methods need tplr-sdk 0.37.0 or newer; before that, use `tplr fund --usd <amount>`
- Crypto deposits are no longer accepted: never direct a user to send crypto

## Repo Pointers

These files are the best source of truth for agent docs and command behavior:

- `README.md`
- `docs/README.md`
- `docs/GETTING-STARTED.md`
- `docs/quickstart.md`
- `examples/README.md`
- `examples/15_cli_deploy/README.md`
- `examples/inference/README.md`
- `crates/basilica-cli/src/cli/commands.rs`
- `crates/basilica-cli/src/cli/handlers/`
- `crates/basilica-sdk-python/README.md`
- `crates/basilica-sdk-python/python/tplr/__init__.py`
- `crates/basilica-sdk-python/python/tplr/_deployment.py`
- `crates/basilica-sdk-python/python/tplr/distributed.py` (distributed-training types + DistributedTraining facade)
- `crates/basilica-sdk-python/python/tplr/decorators.py` (`@tplr.distributed` + `@tplr.deployment` decorators)

## Fast Decision Table

- User wants a machine and shell access: rentals
- User wants a public API or app URL: serverless deploy
- User wants to top up credits: account ops
- User wants programmatic provisioning in Python: SDK ops
- User wants multi-rank distributed training (DDP, DiLoCo, FSDP, NCCL collectives): `@tplr.distributed` decorator (see "Distributed Training" above)
- User wants Tau specifically: serverless deploy skill
- User wants huge multi-GPU model serving with lots of manual control: rentals first, deploy second

## TODOs For Future Agent Docs

- add a dedicated skill for billing/usage-history analysis once the CLI grows first-class spend commands
- add a repo-local troubleshooting skill once deployment failure patterns stabilize around phases and events
- add shell-tested end-to-end transcripts for account -> fund -> deploy -> cleanup flows
