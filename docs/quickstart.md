# Quickstart

Get from zero to a running GPU rental or deployed service in a few minutes.

## 1. Install the CLI

```bash
curl -sSL https://tplr.ai/install.sh | bash
```

Verify it's on your `$PATH`:

```bash
tplr --version
```

Optional: install Templar agent skills for supported coding tools:

```bash
tplr skills install
```

## 2. Log in

```bash
tplr login
```

For headless terminals (SSH sessions, remote boxes, CI):

```bash
tplr login --device-code
```

## 3. Fund your account (if needed)

Buy credits with a card ($10 to $5,000 per purchase). The CLI opens a Stripe checkout page and waits for the payment:

```bash
tplr fund --usd 25
tplr balance
tplr fund list
```

> **Crypto deposits are no longer accepted.** Do not send funds to an old deposit address, including one issued earlier: it will not be credited automatically. Existing credits are not affected.

---

## Rent a GPU directly

Use this path when you need SSH access — training, custom environments, long-lived development boxes, or debugging.

### Browse available GPUs

```bash
tplr ls
```

Filter by GPU type, region, or spot:

```bash
tplr ls --gpu h100 --region US
tplr ls --gpu a100 --exclude-spot
```

### Start a rental

```bash
tplr up --gpu h100 --gpu-count 1
```

The CLI prompts for a name and your SSH key, then returns a rental ID and connection info.

### Work with your rental

```bash
tplr ps                    # list active rentals
tplr status <rental-id>    # details
tplr ssh <rental-id>       # interactive shell
tplr exec "nvidia-smi" --target <rental-id>
tplr cp ./local-file <rental-id>:/workspace/
```

### Tear it down

```bash
tplr down <rental-id>
```

---

## Deploy a service

Use this path when you want a public HTTP endpoint, a containerized app, or a hosted inference server.

### Basic deploy

```bash
tplr deploy my-app nginx:latest --port 80 --ttl 3600
tplr deploy status my-app
tplr deploy logs my-app
```

`--ttl` ensures the deployment auto-cleans; drop it for a persistent service.

### Inference servers

```bash
tplr deploy vllm my-llm --model meta-llama/Meta-Llama-3-8B-Instruct
tplr deploy sglang my-sglang --model Qwen/Qwen2.5-7B-Instruct
```

### Scale and share

```bash
tplr deploy scale my-app --replicas 3
tplr deploy share-token my-app          # generate token for private deploys
```

### Delete

```bash
tplr deploy delete my-app
```

---

## Drive it from Python

```bash
pip install tplr-sdk
tplr tokens create my-agent-token
export TPLR_API_TOKEN="basilica_..."
```

```python
from tplr import TemplarClient

client = TemplarClient()

# Health
print(client.health_check().status)

# List GPU offerings
for node in client.list_nodes(available=True)[:5]:
    gpu = node.node.gpu_specs[0]
    print(f"{node.node.id}: {gpu.name} x{len(node.node.gpu_specs)}")
```

See [GETTING-STARTED.md](GETTING-STARTED.md) for the full SDK walkthrough.

---

## What's next

- [`examples/`](../examples/) — runnable end-to-end scripts for deployments, inference, GPU training, storage.
- [GETTING-STARTED.md](GETTING-STARTED.md) — the canonical SDK guide.
- [agent-cloud-ops.md](agent-cloud-ops.md) — copy-paste playbook for agents and automation.

## Troubleshooting

### CLI install didn't land in `$PATH`

The installer writes to `~/.tplr/bin`. Add it to your shell profile:

```bash
echo 'export PATH="$HOME/.tplr/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

### `tplr login` can't open a browser

Use device-code flow:

```bash
tplr login --device-code
```

### API token auth fails from Python

Confirm the env var is exported in the shell running your script:

```bash
echo $TPLR_API_TOKEN
```

Create a fresh token if needed:

```bash
tplr tokens create fresh-token
```

### Something else

Check the [getting-started guide](GETTING-STARTED.md) troubleshooting section, or reach out on [Discord](https://discord.gg/Cy7c9vPsNK).
