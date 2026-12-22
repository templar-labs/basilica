# Basilica Configuration Files

This directory contains configuration templates for Basilica components that run
outside the backend repository: the verifier and the CLI.

## Configuration Files

Each component follows this pattern:

- `{component}.toml.example` - Template configuration with placeholders for easy setup
- `{component}.toml` - Actual configuration file (gitignored, must be created from the example)

## Available Configuration Templates

| Component | Template File | Description |
|-----------|---------------|-------------|
| Verifier | `verifier.toml.example` | Verifies Bourse provider nodes over SSH and operates rentals on them |
| CLI | `cli.toml.example` | CLI tool configuration |

Providers do not run any Basilica software, so there is no provider configuration:
a provider registers machines with `basilica provider ...` (see the provider
documentation in `apps/docs/content/providers/`).

## Components

### Verifier (`verifier.toml`)

Reads the node directory from the Basilica API, logs into provider nodes with
short-lived OpenSSH certificates from its own user CA, verifies them and operates
rentals. Key configuration sections:

- `api_endpoint` and `[directory]` - the Basilica API and the node directory sync
  (service tokens are named by environment variable, never written)
- `[ssh]` - the node user CA key file, the verifier's egress addresses (certificates
  are bound to them), certificate lifetime, denied address ranges, `known_hosts`
- `[api_server]` - the bearer token and TLS of the verifier's own REST API
- `[verification]` - concurrency, claim-probe budgets and the Veritas proof of work
  (`[verification.binary_validation]`)
- `[ssh_session]` - SSH session management and audit logging
- `cu_generator_enabled` and `slash_mode` - availability rows for the incentive ledger
  and whether a slash is sent (`soft` records only)
- `[billing]` - billing telemetry. Optional `service_token` is sent to billing as
  `x-basilica-service-token` metadata; set it through `BASILCA_BILLING__SERVICE_TOKEN`,
  never in the file. `GET /config` redacts it

**Requirements**: the node user CA created with `basilica-verifier ssh-ca init`; the
two Veritas binaries staged with `scripts/verifier/stage-veritas.sh` (CUDA 12.8 on
the hosts that run the proof of work). Operating the verifier is described in
`docs/runbooks/bourse-verifier.md` in the backend repository.

### CLI (`cli.toml`)

CLI tool configuration. Key configuration sections:

- `[api]` - API endpoint settings
- `[ssh]` - SSH connection settings
- `[image]` - Default Docker image

## Setup Instructions

### 1. Copy the Template Configuration

```bash
# For the verifier
cp config/verifier.toml.example config/verifier.toml

# For the CLI
cp config/cli.toml.example config/cli.toml
```

### 2. Edit Configuration

```bash
vim config/verifier.toml
```

### 3. Replace the Values Marked CHANGE

- `advertised_host` - the address the API reaches the verifier at
- `cert_source_addresses` - the verifier's public egress addresses
- the paths of the CA key, the TLS files and the Veritas binaries

### 4. Set the Secrets in the Environment

The verifier reads three service tokens from the environment variables its
configuration names (`BOURSE_DIRECTORY_TOKEN`, `BOURSE_LEDGER_TOKEN`,
`BOURSE_VERIFIER_API_TOKEN` by default). Keep them in a file readable only by the
service user (for example `/etc/basilica/verifier.env`, mode 0600). Do not give them
names that start with `BASILCA_`: the loader merges every variable with that
prefix into the configuration (the spelling is `BASILCA_`, sic, in
`basilica-common`'s loader). The verifier's token-name guard currently refuses the
`BASILICA_VERIFIER_` and `BASILICA_API_` prefixes instead, which the loader does
not merge, and does not refuse `BASILCA_`; the `BOURSE_*` defaults avoid both.

## Layered Configuration

Values are layered: compiled defaults, then the file, then environment overrides
(the loader's `BASILCA_` prefix, with `__` between nested keys; the spelling is the
loader's own). The shipped examples are loaded and validated by
`crates/basilica-verifier/tests/config_load.rs`.

## Security Notes

- Configuration files name secrets; they never contain them.
- Never commit actual `.toml` files to version control (they are gitignored).
- The node CA key (`ssh.ssh_user_ca_key_file`) must be mode 0400 and owned by the
  verifier's user; the service refuses to start otherwise and never creates a CA by
  itself.
- Ensure proper file permissions (600) on production servers.

## Environment-Specific Configurations

1. **Tests**: there is no development example; the integration tests write their own
   configuration (`crates/integration-tests/tests/common/verifier.rs` in the monorepo)
2. **Production**: copy `verifier.toml.example` and customize it
3. **Multiple environments**: create separate files (for example `verifier.prod.toml`)
4. **CLI override**: use the `--config` flag to select a file
