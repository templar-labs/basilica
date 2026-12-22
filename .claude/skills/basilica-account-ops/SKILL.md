---
name: basilica-account-ops
description: Use when the user wants to log into Basilica, create API tokens, check balance, buy credits with a card, or inspect payment history.
---

# Basilica Account Ops

Use this skill for the account-level Basilica operator surface:

- CLI install and login
- device-code auth for remote/headless shells
- API token creation/revocation
- checking credit balance
- buying credits with a card
- reviewing payment history

## Canonical CLI Setup

Install the CLI:

```bash
curl -sSL https://basilica.ai/install.sh | bash
```

Authenticate:

```bash
basilica login
```

For headless terminals:

```bash
basilica login --device-code
```

Log out:

```bash
basilica logout
```

## API Tokens

Use tokens for SDK/programmatic work, CI, and scripts.

Create:

```bash
basilica tokens create my-agent-token
```

List:

```bash
basilica tokens list
```

Revoke:

```bash
basilica tokens revoke my-agent-token --yes
```

Export for SDK usage:

```bash
export BASILICA_API_TOKEN="basilica_..."
```

## Balance And Funding

Check current balance:

```bash
basilica balance
```

Buy credits with a card:

```bash
basilica fund --usd 25
```

List card payments:

```bash
basilica fund list --limit 100 --offset 0
```

## Funding Flow Agents Should Follow

If the user says "top up", "fund" or "add credits", the operational flow is:

1. agree on the amount with the user
2. run `basilica --json fund --usd <amount>` and give the user its `checkout_url`
3. the user pays on that page; never enter card details for them
4. use `basilica fund list` to confirm the payment completed
5. use `basilica balance` to confirm credits updated

Important details:

- card purchases are whole US dollars from $10 to $5,000
- without `--json`, `basilica fund --usd <amount>` opens the browser and waits for the payment

TAO deposits are no longer accepted. If the user asks what address to send TAO to, tell
them not to send any, including to an address they were given before: it will
not be credited automatically. Point them to card funding.

There is no separate `top-up` command. `basilica fund` is the top-up entrypoint.

## What To Prefer

- Prefer `basilica login` for CLI work.
- Prefer API tokens only when the task needs SDK calls or automation.
- Use `client.create_card_purchase(...)` when a Python script needs to start a card purchase. It needs basilica-sdk 0.37.0 or newer; before that, use `basilica --json fund --usd <amount>`.

## Safe Read-Only Commands

These are safe to run without creating billable resources:

```bash
basilica balance
basilica fund list --limit 20 --offset 0
basilica tokens list
```

## Common Agent Responses

### Check Whether The User Is Ready To Spend

```bash
basilica balance
```

If the balance is too low for rentals or deploys, direct the user to:

```bash
basilica fund --usd 25
```

### Prepare A Script Environment

```bash
basilica tokens create my-script-token
export BASILICA_API_TOKEN="basilica_..."
```

### Rotate A Leaked Or Old Token

```bash
basilica tokens list
basilica tokens revoke old-token-name --yes
basilica tokens create replacement-token
```

## Caveats

- The Python `BasilicaClient` exposes `get_balance()`, `list_usage_history()`, `create_card_purchase()`, `get_card_purchase()` and `list_card_purchases()`. The card methods need basilica-sdk 0.37.0 or newer.
- If the user asks for billing/spend analysis, combine CLI balance checks with SDK usage-history access.

## File Pointers

- `crates/basilica-cli/src/cli/handlers/auth.rs`
- `crates/basilica-cli/src/cli/handlers/tokens.rs`
- `crates/basilica-cli/src/cli/handlers/fund/`
- `crates/basilica-cli/src/cli/handlers/balance.rs`
- `crates/basilica-sdk-python/README.md`

## TODOs

- add a repo-local example that shows `basilica fund list` output
- document whether future CLI releases expose spend history or per-resource usage directly
