# Templar

On-demand access to the Templar GPU cloud — via CLI, Python SDK, and programmatic APIs.

This repository is the public surface for Templar users: the `tplr` CLI, the Python and Rust SDKs, and runnable examples.

This distribution is generated from `public/` in the
[Templar development monorepo](https://github.com/templar-labs/tplr).
CLI/SDK releases and public issues remain here. Maintainers carry accepted
community changes into the monorepo before regenerating this public tree;
see [contributing](.github/CONTRIBUTING.md).

Building the Rust CLI, SDK, or other workspace crates from source requires Rust
1.98.1 or newer. This checkout pins 1.98.1 in `rust-toolchain.toml`.

---

**Quick links:**
[Getting Started](docs/GETTING-STARTED.md) · [Quickstart](docs/quickstart.md) · [Examples](examples/) · [Agent Cloud Ops](docs/agent-cloud-ops.md) · [Website](https://tplr.ai/) · [Discord](https://discord.gg/Cy7c9vPsNK)

## Install the CLI

```bash
curl -sSL https://tplr.ai/install.sh | bash
tplr login
```

For headless shells or remote servers:

```bash
tplr login --device-code
```

For coding agents:

```bash
tplr skills install
```

## What you can do

- **Rent GPUs directly** — SSH-accessible machines (secure cloud or community cloud) for training, inference, and interactive work.
- **Deploy services** — stand up public HTTP endpoints, inference servers (vLLM, SGLang), Tau agents, or custom containers.
- **Drive it from Python** — provision, monitor, and tear down resources programmatically with the Python SDK.
- **Fund with a card** — buy credits with `tplr fund --usd 25` or from the Python SDK (0.37.0 or newer), and track payments with `tplr fund list`.

> **Crypto deposits are no longer accepted.** Do not send funds to an old deposit address, including one issued earlier: it will not be credited automatically. Existing credits are not affected.

## CLI at a glance

```bash
# Browse available GPUs
tplr ls

# Rent a machine
tplr up --gpu h100 --gpu-count 1

# List your active rentals
tplr ps

# SSH into a rental
tplr ssh <rental-id>

# Deploy an HTTP service
tplr deploy my-app nginx:latest --port 80 --ttl 3600

# Tear down
tplr down <rental-id>
tplr deploy delete my-app
```

See [`docs/quickstart.md`](docs/quickstart.md) for a full walkthrough.

## Python SDK

```bash
pip install tplr-sdk
export TPLR_API_TOKEN="basilica_..."
```

```python
from tplr import TemplarClient

client = TemplarClient()
health = client.health_check()
print(health.status)
```

Full guide: [`docs/GETTING-STARTED.md`](docs/GETTING-STARTED.md). Working examples: [`examples/`](examples/).

## Repository layout

- `crates/basilica-cli/` — the `tplr` CLI
- `crates/basilica-sdk/` — Rust SDK for the public API
- `crates/basilica-sdk-python/` — Python bindings for the SDK
- `crates/basilica-common/` — shared types and utilities
- `examples/` — runnable end-to-end examples
- `docs/` — user guides

## License

Licensed under MIT. See [LICENSE](LICENSE).
