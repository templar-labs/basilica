---
name: basilica-cloud-operator
description: Use when the user broadly wants to operate Templar as a cloud platform customer, including account setup, funding, rentals, deployments, inference, Tau, or SDK automation.
---

# Templar Cloud Operator

This is the top-level routing skill for Templar customer operations.

Use it when the user says things like:

- "use Templar"
- "deploy this on Templar"
- "rent a GPU"
- "fund my account"
- "check my balance"
- "do this from Python with Templar"

## Routing

Delegate to the narrower skill that matches the task. Links resolve in both
the monorepo `public/` directory and its standalone public distribution:

- [Account operations](../basilica-account-ops/SKILL.md)
  - auth, tokens, balance, card funding, payment history
- [Rentals operations](../basilica-rentals-ops/SKILL.md)
  - direct machines, SSH, volumes, file copy, teardown
- [Serverless operations](../basilica-serverless-ops/SKILL.md)
  - managed deploys, inference endpoints, Tau, logs, scale, delete
- [SDK operations](../basilica-sdk-ops/SKILL.md)
  - Python automation, scripts, notebooks, SDK caveats

## First Decision

Pick one of these control planes first:

- balance/funding/account question -> account ops
- wants an SSH box -> rentals ops
- wants a URL or HTTP API -> serverless ops
- wants Python code or automation -> SDK ops

## Guardrails

- treat `tplr up`, `tplr deploy`, `tplr summon`, and SDK create calls as chargeable actions
- prefer read-only inspection first: balance, ls, ps, deploy status, logs
- when creating a deployment, set a TTL unless the user explicitly wants persistence
- when creating a rental, tear it down after the task unless the user explicitly wants to keep it

## Canonical Source Paths

These paths resolve from the public component root (`public/` in the monorepo).

- `AGENTS.md`
- `crates/basilica-cli/src/cli/`
- `crates/basilica-sdk-python/`
- `examples/`

## TODOs

- add a task-oriented checklist once there are stable end-to-end scripts for fund -> deploy -> cleanup
