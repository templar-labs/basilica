---
name: basilica-account-ops
description: Use when the user wants to log into Templar, create API tokens, check balance, buy credits with a card, or inspect payment history.
---

# Templar Account Ops

Use this skill for the account-level Templar operator surface:

- CLI install and login
- device-code auth for remote/headless shells
- API token creation/revocation
- checking credit balance
- buying credits with a card
- reviewing card payment history

## Canonical CLI Setup

Install the CLI:

```bash
curl -sSL https://tplr.ai/install.sh | bash
```

Authenticate:

```bash
tplr login
```

For headless terminals:

```bash
tplr login --device-code
```

Log out:

```bash
tplr logout
```

## API Tokens

Use tokens for SDK/programmatic work, CI, and scripts.

Create:

```bash
tplr tokens create my-agent-token
```

List:

```bash
tplr tokens list
```

Revoke:

```bash
tplr tokens revoke my-agent-token --yes
```

Export for SDK usage:

```bash
export TPLR_API_TOKEN="basilica_..."
```

## Balance And Funding

Check current balance:

```bash
tplr balance
```

Buy credits with a card:

```bash
tplr fund --usd 25
```

List card payments:

```bash
tplr fund list --limit 100 --offset 0
```

## Funding Flow Agents Should Follow

If the user says "top up", "fund" or "add credits", the operational flow is:

1. agree on the amount with the user
2. run `tplr --json fund --usd <amount>` and give the user its `checkout_url`
3. the user pays on that page; never enter card details for them
4. use `tplr fund list` to confirm the payment completed
5. use `tplr balance` to confirm credits updated

Important details:

- card purchases are whole US dollars from $10 to $5,000
- without `--json`, `tplr fund --usd <amount>` opens the browser and waits for the payment

Crypto deposits are no longer accepted. If the user asks what address to send crypto to, tell
them not to send any, including to an address they were given before: it will
not be credited automatically. Point them to card funding.

There is no separate `top-up` command. `tplr fund` is the top-up entrypoint.

## What To Prefer

- Prefer `tplr login` for CLI work.
- Prefer API tokens only when the task needs SDK calls or automation.
- Use `client.create_card_purchase(...)` when a Python script needs to start a card purchase. It needs tplr-sdk 0.37.0 or newer; before that, use `tplr --json fund --usd <amount>`.

## Safe Read-Only Commands

These are safe to run without creating billable resources:

```bash
tplr balance
tplr fund list --limit 20 --offset 0
tplr tokens list
```

## Common Agent Responses

### Check Whether The User Is Ready To Spend

```bash
tplr balance
```

If the balance is too low for rentals or deploys, direct the user to buy credits:

```bash
tplr fund --usd 25
```

### Prepare A Script Environment

```bash
tplr tokens create my-script-token
export TPLR_API_TOKEN="basilica_..."
```

### Rotate A Leaked Or Old Token

```bash
tplr tokens list
tplr tokens revoke old-token-name --yes
tplr tokens create replacement-token
```

## Caveats

- The Python `TemplarClient` exposes `get_balance()`, `list_usage_history()`, `create_card_purchase()`, `get_card_purchase()` and `list_card_purchases()`. The card methods need tplr-sdk 0.37.0 or newer.
- If the user asks for billing/spend analysis, combine CLI balance checks with SDK usage-history access.

## File Pointers

- `crates/basilica-cli/src/cli/handlers/auth.rs`
- `crates/basilica-cli/src/cli/handlers/tokens.rs`
- `crates/basilica-cli/src/cli/handlers/fund/`
- `crates/basilica-cli/src/cli/handlers/balance.rs`
- `crates/basilica-sdk-python/README.md`

## TODOs

- add a repo-local example that shows `tplr fund list` output
- document whether future CLI releases expose spend history or per-resource usage directly
