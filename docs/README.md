# Templar Documentation

User guides for the Templar CLI (`tplr`) and Python SDK.

## Start here

- **[Quickstart](quickstart.md)** — install the CLI, log in, rent a GPU, and deploy a service.
- **[Getting Started (SDK)](GETTING-STARTED.md)** — generate an API token and drive Templar from Python end-to-end.
- **[Agent Cloud Ops](agent-cloud-ops.md)** — canonical playbook for agents operating Templar (auth, funding, rentals, deploys, cleanup).
- **[Sandboxes (beta)](sandboxes.md)** — isolated short-lived containers for agent tool calls and RL rollouts: CLI, Python and Rust SDK, security model, protocol versioning.

## Examples

Runnable examples live in [`../examples/`](../examples/). They cover:

- Simple HTTP servers and FastAPI apps
- GPU workloads with PyTorch + CUDA
- Persistent storage, queues, and scale
- Inference servers (vLLM, SGLang)
- Containerized browser-native apps

## Choosing the right control plane

| If you want… | Use |
|---|---|
| A persistent GPU/CPU machine with SSH access | `tplr up` (rentals) |
| A public HTTP endpoint or containerized service | `tplr deploy` |
| Hosted inference with vLLM/SGLang | `tplr deploy vllm …` / `tplr deploy sglang …` |
| Tau agents | `tplr summon tau` / `tplr deploy tau` |
| Running untrusted or agent-generated code in isolation (beta) | `tplr sandbox …` / `client.sandboxes` |
| Programmatic automation | Python SDK (`tplr-sdk`) |

## Support

- **GitHub**: <https://github.com/templar-labs/basilica>
- **Discord**: <https://discord.gg/Cy7c9vPsNK>
- **Website**: <https://tplr.ai/>
