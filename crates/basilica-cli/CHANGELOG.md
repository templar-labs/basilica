# Changelog

All notable changes to the basilica-cli package will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.38.0] - 2026-12-24

In version lockstep with tplr-sdk 0.38.0. The first CLI release since 0.33.0: 0.34.0 to 0.37.0 were SDK-only releases.

### Changed

- **`sandbox token` names both subprotocols.** The JSON output adds
  `subprotocols: ["tplr.sandbox.v1", "basilica.sandbox.v1"]` (`subprotocol`
  is unchanged), and the guidance offers both names before the token.
  Sandbox sessions offer both names (see basilica-sdk).

- **The command is now `tplr`.** The crate (`basilica-cli`) installs two
  binaries of the same CLI, `tplr` and the pre-rename `basilica`; help,
  usage, examples, hints and completions say `tplr`. The installer
  (`curl -sSL https://tplr.ai/install.sh | bash`) installs `tplr` to
  `~/.tplr/bin` with `basilica` and `bs` as links to it, and moves an earlier
  `~/.basilica` install over (its `basilica`/`bs` become links to the new
  `tplr` and `~/.basilica/env` forwards to `~/.tplr/env`, so shell profiles keep
  working).
- **`basilica` and `bs` keep working.** Run under either name the CLI prints a
  one-line notice on stderr, only when stdout and stderr are both terminals
  and never with `--json`; `TPLR_NO_DEPRECATION_WARNING=1` hides it.
  Completions register under the name the shell setup uses, so shell setup
  written by older installers (`COMPLETE=bash basilica`) keeps completing
  `basilica`.
- **Releases ship `tplr-<version>-<target>.tar.gz` and, unchanged,
  `basilica-<version>-<target>.tar.gz`** (uploaded first), both with
  `.sha256` files, under the same `basilica-cli-v*` tags, so older installers
  and `basilica upgrade` in older CLIs keep working. `tplr upgrade` installs
  the `tplr-*` archive (falling back to `basilica-*` for releases that predate
  the rename) and creates `tplr`, `basilica` and `bs` links next to the binary
  when they are missing, so `basilica upgrade` on an older install also
  provides the `tplr` command.
- **Environment variables are `TPLR_*`** (`TPLR_NON_INTERACTIVE`,
  `TPLR_NO_UPDATE_CHECK`, `TPLR_EXPERIMENTAL_SANDBOX`, `TPLR_SANDBOX_DOMAIN`,
  `TPLR_SKILLS_TARBALL_URL`). The `BASILICA_*` names are read when the
  `TPLR_*` one is unset or empty; `TPLR_*` wins when both are set.
  `tplr tokens create` prints `export TPLR_API_TOKEN=...`.
- **Configuration and login now live in `~/.config/tplr` and
  `~/.local/share/tplr`.** On first use an existing `~/.config/basilica` or
  `~/.local/share/basilica` is moved there and the old path is left as a
  symlink to the new one, so nobody is logged out and an older CLI or SDK
  installed alongside keeps working. If the move is not possible the old
  directory keeps being used in place. The update-check cache moves to
  `~/.cache/tplr`. The CLI never used a keyring, so there is nothing to
  migrate there.
- `tplr skills install` replaces `basilica skills install` (the old command
  still works through the `basilica` name).
- **`tplr fund` funds with a card.** It asks for the amount and opens the
  checkout page; there is no method prompt any more. With `--json`, or when
  stdin is not a TTY, `--usd <amount>` is required.
- **`tplr fund list` shows card payments only.** In `--json` output the
  `deposits` and `errors` keys are gone; `card_purchases` is unchanged. A
  failed request is now an error instead of a partial result. Past
  deposits are no longer available through the API, CLI or SDK. Balances are
  unchanged. To ask for a copy of your deposit history, email
  support@tplr.ai from the email address on your account.

### Added

- **`basilica sandbox` (beta, hidden).** `create`, `list`, `status`,
  `delete` (by id or `--job-id`), `exec` (argv or `--shell`, streaming,
  `--stdin`, remote exit status passed through), `shell` (line-based, no
  TTY), `cp` and `token`. Enabled by `BASILICA_EXPERIMENTAL_SANDBOX=1`,
  which also makes `basilica login` request the `sandboxes:read` and
  `sandboxes:write` scopes (log in again after setting it). The data-plane
  domain comes from `BASILICA_SANDBOX_DOMAIN` or `[sandbox] domain` in the
  config; there is no default. Tokens are minted on demand and never taken
  on argv.
  - `exec --timeout` is at most 960 s (one data-plane connection: token
    lifetime plus grace) and is refused above that before connecting, with
    a hint to run the work detached and poll. `shell` ends after at most
    960 s and says so when it starts.
  - A second Ctrl+C sends `KILL` only within 2 s of the first; otherwise
    it interrupts again.
  - `create --wait` that fails after the sandbox was created reports the
    sandbox id (`sandbox_id` in `--json`, error `sandbox_not_ready`) and
    how to delete it.
  - `cp` from a sandbox writes to a temporary file and replaces the
    destination only when the copy completes.
  - `tungstenite` and `tokio_tungstenite` logs are always off, whatever
    `RUST_LOG` says: they would print the upgrade request with the token.
  - The CLI exits as soon as a `shell` or `exec --stdin` command ends,
    instead of waiting for one more line of input.

### Changed

- **`tplr login` always shows the login page in the browser**
  (`prompt=login`), so a refused user can try again and `tplr logout`
  followed by `tplr login` can switch accounts.
- A command run with a saved login that can no longer be renewed starts a new
  login. With `--json`, or when not interactive, it reports
  `missing_prerequisite` with the reason instead. Both used to fail with an
  internal server error.

### Removed

- **Breaking: `tplr fund --tao` is gone.** Crypto deposits are no longer
  accepted, so the flag is no longer recognised and the command exits with a
  usage error. Fund with a card: `tplr fund` or
  `tplr fund --usd <amount>`. Do not send funds to an address issued
  earlier; it will not be credited automatically. Existing credits are not
  affected.
- The `[wallet]` configuration section. It is ignored if present.

### Fixed

- **`tplr --help` and the installer show the real `exec` syntax**:
  `tplr exec "python train.py" --target <uid>`. The old example,
  `tplr exec <uid> "python train.py"`, did not parse. Tests now parse
  every example in the help, and every `tplr` command that
  tplr.ai/install.sh prints (templar-labs/basilica#637).
- **`tplr train --help` no longer shows internal design notes.** The
  help for `train` and its subcommands now describes the commands in plain
  terms, and a test keeps internal document references out of all help.
  No flags changed.
- **Citadel rentals on a port other than 22 work with `ssh`, `exec`, `cp`
  and `status`.** The CLI misread the API's `ssh -p <port> user@host` form as
  user `-p <port> user` on port 22. `tplr status` also dropped the port
  from its `SSH:` line; it now prints `ssh -p <port> user@host` when the port
  is not 22.
- **A missing SSH key says how to get in.** When `ssh`, `exec` or `cp` finds
  no local private key for a rental, the error names the key's fingerprint
  and comment, and explains that a rental is created with only the account's
  one registered key. It suggests copying the key pair to this machine, or
  adding this machine's public key to the rental's `authorized_keys` and
  connecting with plain `ssh` or `scp` using the details `tplr status`
  shows. It no longer suggests `tplr ssh-keys add`, which does not reach
  existing rentals.
- **`tplr down` reports a stop that failed**, and treats a rental that is
  already gone as stopped, once the rental lists confirm it.
- **`tplr down --all` fails when a rental was not stopped.** It used to
  list the failed rentals and exit 0. It skips VIP rentals, which users cannot
  stop.
- **`tplr down --all` fails when it could not list some rentals.** It used
  to ignore the error and could say "No active rentals found" while one was
  running and billing. It still stops everything it could list.
- A refused browser login, device login or token refresh shows the login
  server's reason, for example that the email must be verified, instead of "No
  authorization code received" or a network error.
- The local login callback ignores requests that do not belong to the login in
  progress, so another page or program can no longer end it.
- `basilica deploy enroll-metadata --enable|--disable` now exits with status
  1 when the API answers `409 Conflict`, like every other API error. It
  printed the conflict and exited 0 before, so scripts saw success for a
  change that was not made. The message now comes through the usual error
  path on stderr (`Error: API error: Conflict: <message>`, or a
  `cli_error` object with `--json`). (#4173)

## [0.34.0] - 2026-08-27

Version-lockstep release with basilica-sdk 0.34.0 (the RL training beta
lives in the SDK only). No CLI-surface changes; RL commands are
deliberately absent while the RL API is in staging beta.

## [0.33.0] - 2026-07-14

### Added
- `basilica exec --timeout <SECS>` for opt-in total SSH deadlines, including
  connection setup. Timeouts exit with status 124 and may leave the remote
  command running.
- `ls`, `ps`, `tokens list`, `fund list`, `volumes list`, and `deploy ls` now
  support `--output auto|compact|wide|json`. The default `auto` mode adapts
  columns to interactive terminal width while non-interactive output remains
  wide and terminal-width-independent.

### Changed
- `basilica exec` now streams stdout and stderr unchanged, returns the SSH exit
  code, and leaves command duration unbounded by default.
- `basilica cp` now delegates terminal input, output, exit status, and interrupt
  handling directly to the system `scp`, including native transfer progress.
- CLI tables now prioritize useful columns on narrow terminals, keep truncated
  deployment URLs and funding transaction hashes actionable, and use consistent
  headers and hourly pricing.
- Human-readable tables now group related hardware details, shorten long GPU and
  container-image labels, and display active-resource timestamps to the minute.
- Interactive `basilica ps` output now summarizes the total rentals, combined
  hourly price, and accrued cost.
- Global `--json` now applies consistently to all `deploy` subcommands.

### Fixed
- `--json` now renders subprocess exit codes and optional diagnostics as a
  structured `command_exit` error object.
- `basilica exec` and file transfers now detect unresponsive sessions with
  server-alive probes. Timed-out or cancelled operations terminate and reap
  the local SSH or SCP subprocess.
- `basilica ps` now resolves Bourse SSH hosts for human-readable output, so
  access addresses are available alongside Citadel rental addresses.
- `basilica deploy` with `--private` now prints the one-time share token after
  waiting for the deployment to become ready. The token is only returned by
  the create call, so the ready-wait status response dropped it and the CLI
  always warned `Share token was not generated` even when a token existed.
- `basilica deploy --private --detach` now prints the share token before
  exiting; previously detached mode never displayed it, and the token cannot
  be retrieved later.

### Security
- SSH usernames are validated as portable account names before being passed to
  OpenSSH, preventing option-like values from being interpreted as SSH flags.
- Debug logs for `basilica exec`, shared non-interactive SSH subprocesses, and
  automated SCP transfers no longer expose private-key paths or complete
  command details.
- Updated transitive `spin` dependencies to patched, non-yanked releases.
- `basilica upgrade` now verifies the downloaded release archive against the
  published `.sha256` asset before replacing the running binary.

## [0.32.1] - 2026-07-02

### Added
- `basilica up --offering-id <ID>` can now start a specific Citadel GPU or CPU
  offering without opening the interactive offering selector, and non-interactive
  ambiguous `up` commands now point agents to inspect `basilica --json ls` and
  pass `--offering-id`.

### Changed
- Removed the hidden `add` alias from `basilica skills install`.

### Fixed
- `basilica skills --help` now shows `update` as an alias for `install`, making
  the installed-skills update path discoverable.

## [0.32.0] - 2026-06-29

### Added
- `basilica ps` now shows the total hourly cost across active displayed
  rentals.

### Changed
- Secure-cloud GPU, CPU, rental, and volume commands now use SDK calls backed
  by the V2 API paths under `/v2/secure-cloud/*`.
- In human output mode, `basilica volumes create --provider <legacy-provider>`
  prints a temporary stderr warning for legacy secure-cloud provider tags such
  as `hyperstack` or `verda`; V2 volume creation should use a public
  availability zone root plus region, for example `cyan` and `us-texas-1`.

## [0.31.2] - 2026-06-09

### Added
- Support for any provider/availability-zone value the API emits (e.g. AZ-root
  codenames `cyan`, `plum`, `opal`) in `basilica ls` and other commands, with
  the region shown in the separate `REGION` column. The provider value is no
  longer constrained to a fixed client-side list, so new providers/AZs work
  without a CLI release; previously `basilica ls` failed against a newer API
  with `unknown variant ...`.
- `basilica skills` command group for installing, uninstalling, and listing
  Basilica agent skills across supported coding tools, with `--agent` targeting
  and `-y` automation support.

### Fixed
- Suppressed OpenSSH's known-host informational warning from `basilica exec`
  and `basilica cp` error output, so failed remote commands surface the
  actual remote stderr without the extra host-key noise.
- Removed duplicate SSH command failure text from `basilica exec` output, so
  remote command errors render once with the original stderr and CLI guidance.

## [0.30.1] - 2026-05-22

### Added
- Non-interactive mode for agent and CI usage. Auto-detected when stdin
  is not a TTY, or forced with `BASILICA_NON_INTERACTIVE=1`. In this
  mode every interactive prompt surfaces a structured error instead of
  blocking on stdin.
  - Errors carry a `field` identifier and a `hint` naming the flag or
    command to run. Rendered as single-line JSON on stderr when
    `--json` is set, and as human-readable text otherwise.
- Dedicated `VRAM` column in `basilica ls` secure-cloud offerings
  table, separating GPU memory from the existing `RAM` (system
  memory) column so totals are unambiguous at a glance.

### Changed
- OAuth auto-login is skipped in non-interactive mode: commands that
  need authentication now exit with a `missing_prerequisite` error
  pointing at `basilica login` (or `BASILICA_API_TOKEN`) instead of
  starting a callback server that would block for 300s.
- `basilica ssh-keys add` no longer silently generates a new key under
  `~/.ssh` in non-interactive mode when no local public keys are
  present; pass `--file <path>` to an existing public key instead.
- `basilica up` interactive selector now labels the Memory column
  value as `<N> GB (VRAM)` for GPU offerings and `<N> GB (RAM)` for
  CPU-only offerings, making it explicit whether the figure is GPU
  memory or system RAM.
- Normalized size formatting across the CLI to put a space between
  the number and the unit (`16 GB` instead of `16GB`) for VRAM, RAM,
  storage, and volume size columns, matching SI/NIST style and the
  existing storage column.

## [0.29.0] - 2026-05-04

### Added
- `basilica train` command group for distributed training, with
  `up`, `ls`, `ps`, `scale`, `logs`, `events`, `down`, and `bench`
  subcommands.
- Resume link for pending card purchases in `basilica fund list`.

### Changed
- Deployment commands now show and accept the friendly deployment
  name in place of the UUID across `deploy ls`, `status`, `logs`,
  `delete`, `scale`, `restart`, `share-token`, and metadata views.

### Fixed
- Card funding minimum in `basilica fund` corrected from $1 to $10
  to match the server-enforced minimum.

## [0.28.0] - 2026-04-27

### Added
- Denvr Data cloud provider support (`CloudProvider::Denvr`). The CLI
  can now list, filter, and display GPU offerings served from Denvr's
  Hou1 and Msc1 clusters without deserialization errors.
- Card payment support in `basilica fund`. Users can top up their
  account with a credit or debit card via a hosted Stripe checkout
  session alongside the existing deposit funding flow.
- `basilica fund list` now renders card payment history alongside
  deposits, with hyperlinked receipt and invoice artifacts in
  the Invoice column and status filtering on the listing.

### Changed
- Card funding cap raised from $1000 to $5000 per checkout session.

### Security
- Bumped rustls-webpki to 0.103.13 to address RUSTSEC-2026-0104
  (reachable panic in CRL parsing).

## [0.27.0] - 2026-04-20

### Added
- Shadeform cloud provider support (`CloudProvider::Shadeform`). The CLI
  can now list, filter, and display GPU offerings served from the
  Shadeform multi-cloud aggregator without deserialization errors.

## [0.26.0] - 2026-04-18

### Added
- Rental names are now the primary user-facing identifier across every
  CLI command. The `Name` column appears first in `ps` and rental history
  tables for community, secure-GPU, and CPU rentals, and in all
  interactive rental selectors.
- `basilica down`, `status`, `logs`, `ssh`, `exec`, `restart`, and `cp`
  accept either a rental name or a rental ID as the target. Same-name
  collisions across compute categories are disambiguated.
- `basilica up` prompts interactively for a rental name when `--name` is
  not provided, with a randomly-generated adjective-adjective-noun default
  (e.g. `bold-swift-falcon`) that you can accept with Enter or replace by
  typing. Names are validated client-side against the backend rules.
- The name prompt now appears after offering selection, so you name the
  rental once you know what you are renting.
- `basilica volumes attach` sends `rental_name` to the API when given a
  name, rather than resolving it to an ID client-side first.

### Changed
- All spinner and success messages, and the SSH hints surfaced after `up`,
  reference the rental name when one is available.

## [0.25.1] - 2026-03-26

### Fixed
- `basilica status` now displays the correct SSH username for MassedCompute and other non-Ubuntu providers instead of hardcoding `ubuntu`

## [0.25.0] - 2026-03-05

### Added
- Mass Compute cloud provider support (CloudProvider::MassCompute)

## [0.24.0] - 2026-02-26

### Added
- `deploy restart` subcommand for triggering rolling restarts

## [0.23.0] - 2026-02-25

### Added
- GPU flavour preferences: --interconnect, --region, --spot, --exclude-spot flags on gpu list, gpu up, and deploy commands

## [0.22.0] - 2026-02-23

### Changed
- Version bump for release alignment

## [0.21.0] - 2026-02-17

### Changed
- Refactor the UX for Bourse compute

## [0.20.2] - 2026-02-15

### Fixed
- CI formatting compliance for `GpuCategory` serde tests

## [0.20.1] - 2026-02-15

### Fixed
- GPU types other than A100/H100/B200 no longer display as "OTHER" in listings

## [0.20.0] - 2026-02-15

### Added
- `--websocket` flag for `deploy` command to enable WebSocket support for long-lived connections
- `--ws-idle-timeout` flag for configuring WebSocket idle timeout (60-3600 seconds, default 1800)
- WebSocket enabled by default for `basilica summon openclaw` template
- Accept all GPU types through secure cloud pipeline (`basilica up rtx6000`)

## [0.19.0] - 2026-02-12

### Added
- `basilica deploy enroll-metadata` subcommand for toggling public metadata enrollment
- `basilica deploy metadata` subcommand for unauthenticated public metadata lookup
- `--public-metadata` flag for `deploy` command to enable enrollment at creation time
- "Verified" column in deployment list table showing enrollment status
- Public metadata line in deployment detail view

## [0.18.4] - 2026-02-11

### Fixed
- `bs upgrade` no longer fails when run from a working directory different from the binary's location
- Deployment list table now uses `Style::modern()` borders, properly cased column headers, formatted timestamps, and full URLs to match `ls`/`ps` table styling

## [0.18.3] - 2026-02-11

### Fixed
- Update notifications no longer trigger incorrectly during CI releases or when already on the latest version

## [0.18.2] - 2026-02-11

### Added
- `basilica summon tau` deployment template

## [0.18.1] - 2026-02-10

### Changed
- Community cloud rentals now use GPU-based bid matching instead of targeting specific node IDs.

### Fixed
- Credits formatting edge case where values could display with inconsistent decimal precision.

## [0.18.0] - 2026-02-08

### Fixed
- Fixed `bs upgrade` breaking the `bs` shorthand

## [0.17.0] - 2026-02-04

### Changed
- Replaced `DataCrunch` provider with `Verda` in CloudProvider enum

## [0.16.0] - 2026-02-02

### Added
- `basilica summon openclaw` deployment template with provider presets, model autodetect, and improved readiness output.

## [0.15.0]

### Added
- Share token management for private deployments (`share-token regenerate`, `share-token status`, `share-token revoke`)
- `--private` flag for deploy command (deployments are public by default)
- Access column (Public/Token) in deployments list table
- `--show-token` flag for deploy status command
- Spot instance indicator in GPU listings, rental selectors, and status views

## [0.14.0]

### Added
- Topology spread options for deploy command (`--spread-mode`, `--max-skew`, `--topology-key`)

## [0.13.0]

### Changed
- Renamed product offerings in user-facing text (API and SDK unchanged):
  - "Secure Cloud" → "The Citadel"
  - "Community Cloud" → "The Bourse"
  - "VIP" → "The Priory"
  - "Deployments" → "Summons"
- Added `summon` as visible alias for `deploy` command
- CLI `--compute` option now uses `citadel` and `bourse` as primary values (old names remain as aliases for backward compatibility)

### Fixed
- Display of logs in `deploy logs`

## [0.12.0]

### Added
- Volume management commands for persistent storage across rentals
  - `volumes create` - Create new volumes with configurable size and region
  - `volumes list` - List all volumes with status and attachment info
  - `volumes delete` - Delete volumes that are not attached
  - `volumes attach` - Attach a volume to an active rental
  - `volumes detach` - Detach a volume from a rental
- Show IP address in interactive rental selection for use to be able to differentiate between rentals

## [0.11.0]

### Added
- GPU interconnect type display in offering selection prompt (e.g., `8x H100 (SXM5)` instead of just `8x H100`)
- CPU-only machine rental support across all commands (`ls`, `up`, `ps`, `status`, `ssh`)

### Fixed
- Price-max filter now correctly applies to total community node cost

### Removed
- SSH access is now always enabled; removed no-ssh flag for simplified rental flow

## [0.10.1]

### Added
- Support for `vip` rentals

## [0.10.0]

### Added
- `basilica deploy vllm` command for deploying vLLM inference servers
  - Configurable tensor parallelism, dtype, and quantization options
  - Automatic GPU requirement detection based on model names
  - HuggingFace model cache storage configuration
- `basilica deploy sglang` command for deploying SGLang inference servers
  - Configurable context length and memory fraction settings
  - Same model-based GPU detection as vLLM
- SSH key ID is now displayed in `ssh-keys list` output for easier key management

### Changed
- Default GPU for model sizing recommendations updated from RTX A4000 (16GB) to A100 (40GB)
- GPU recommendations now use canonical A100/H100 model names

## [0.9.0]

### Added
- `bs` command alias as a shorthand for `basilica` (automatically created during `upgrade`)

### Changed
- SSH key discovery is now automatic - removed `ssh.key_path` and `ssh.private_key_path` config options
- SSH public key is stored directly on rentals, allowing SSH access even after deleting the original key from your account

### Fixed
- Improved SSH retry logic and error messages with clearer retry guidance

## [0.8.0]

### Fixed
- Fixed macOS build image in CI pipeline

## [0.7.0]

### Added
- New `deploy` command for Python script deployment to Basilica cloud
  - Subcommands: `create`, `delete`, `list`, `logs`, `status`
  - Comprehensive option groups: naming, resources, GPU, storage, health checks, networking, lifecycle
  - Source file packaging with automatic validation
- FIDO/U2F security key support for SSH authentication

### Fixed
- Deployment tracking now uses API-returned instance_name for accurate status monitoring

## [0.6.0]

### Added
- Secure cloud integration: rent GPUs from secure cloud providers alongside community cloud
- New `restart` command to restart rental containers
- Automatic SSH private key detection for rentals
- SSH keys are automatically registered during `basilica up`

### Changed
- Simplified `balance` command output to show single balance value instead of separate "available" and "total" fields

### Fixed
- Fixed duplicate "Fetching available GPUs..." spinner in `basilica ls`
- Added validation for community-cloud-only options (`--container-image`, `--ports`, `--env`) in `up` command

### Removed
- Removed `--compact` and `--detailed` view flags for now
- Removed `validator` and `miner` subcommands

## [0.6.0-alpha.2]

### Changed
- Simplified `balance` command output to show single balance value instead of separate "available" and "total" fields

### Fixed
- Fixed duplicate "Fetching available GPUs..." spinner in `basilica ls`

## [0.6.0-alpha.1]

### Added
- Secure cloud integration: rent GPUs from secure cloud providers alongside community cloud
- New `restart` command to restart rental containers
- Automatic SSH private key detection for rentals
- SSH keys are automatically registered during `basilica up`

## [0.5.5]

### Added
- New `upgrade` command for automatic CLI updates

### Fixed
- Fixed issue where rental price was not displayed correctly in the `basilica ps` command.

## [0.5.4]

### Changed
- Removed reserved balance from `basilica balance` command output to align with pay-as-you-go billing model
- Rental pricing changed from fixed to dynamic model.

## [0.5.3]

### Fixed
- Use musl instead of gnu build to avoid issues with glibc version in older distributions.

## [0.5.2]

### Added
- `basilica ps --history` now lists completed rentals with per-rental totals and an overall spend summary to simplify billing reviews.
- (Debug builds) `basilica packages` exposes the raw billing package feed for troubleshooting pricing mismatches.

### Changed
- `basilica ls`/`ps` consume live billing package data so hourly USD pricing shows up directly in the tables, including recalculated totals for multi-GPU nodes.
- Balance and rental cost displays now share the same credit formatter, keeping dollar figures aligned to two decimal places in every view.
- Table output for rentals highlights hourly rate, accumulated cost, and durations inline, removing the need to cross-reference separate commands.

### Removed
- Deprecated `basilica price` and `basilica usage` subcommands; their workflows are now part of the enhanced `ls`/`ps` experience.

## [0.5.1]

### Added
- Account balance management via `basilica balance` to inspect available and reserved compute credits
- Deposit funding with per-user deposit addresses and automatic credit conversion after 12 confirmations
  - Full deposit history available through `basilica fund list`
- GPU pricing calculator with `basilica price` showing real-time hourly rates across all GPU types
  - Adds affordability estimates based on your current balance to project run-time hours
- Usage tracking and cost monitoring via `basilica usage` for active and completed rentals
  - Displays resource consumption metrics and accumulated costs across rentals

- Account Balance Management - Check your available and reserved compute credits with the basilica balance command

- Deposit Funding - Fund your account through a unique (per user) deposit address, with automatic credit conversion after 12 confirmations and full deposit history tracking via `basilica fund list`

- GPU Pricing Calculator - View real-time hourly rates for all GPU types with `basilica price`, including affordability calculations that show how many hours you can run based on your current balance.

- Usage Tracking & Cost Monitoring - Track rental costs and resource consumption with `basilica usage`, displaying detailed metrics and accumulated costs for all active and completed rentals

## [0.5.0] - skipped release

## [0.4.1]

### Added
- Port mappings display in rental listings (`ps` command)
  - New "Ports (Host → Container)" column showing mapped ports (e.g., "8080→80")
  - Full port list displayed when using `--detailed` flag
- Port mappings in `status` command output with clear "Host → Container" format
- Enhanced SSH connection instructions in `status` output with both CLI and standard SSH command examples

### Fixed
- Removed duplicate port entries in rental display

## [0.4.0]

### Changed
- All CLI output messages now use "node" terminology instead of "executor"
  - List output shows "available nodes" instead of "available executors"
  - Error messages refer to "nodes" instead of "executors"
- The `--detailed` flag help text now references "node IDs" instead of "executor IDs"

### Removed
- Removed `basilica executor` command (previously `basilica-executor` binary) as this component is no longer part of the architecture

## [0.3.5]

### Fixed
- Fixed `--gpu-count` flag to properly filter GPU configurations in all selection modes (default, compact, and detailed)
  - Interactive selector now shows only nodes/configurations with the exact GPU count specified
  - Previously showed all nodes with the minimum count or more

## [0.3.4]

### Added
- Three-tier display system for `ls`, `up`, and `ps` commands with flexible output control:
  - `--detailed` flag shows internal IDs (node IDs in `ls`/`up`, rental IDs in `ps`) for debugging
  - `--compact` flag provides minimal grouped display for cleaner overview
  - Default mode shows essential information without internal IDs
- Enhanced interactive selector with improved GPU information display in detailed mode

### Changed
- Renamed `--gpu-min` to `--gpu-count` in the `up` command for clarity
- GPU selection now uses exact count matching instead of minimum matching when provisioning instances
  - `basilica up a100 --gpu-count 2` now gets nodes with exactly 2 GPUs, not "at least 2"

### Fixed
- Compact mode GPU selections (e.g., selecting "1x A100") now correctly filter for nodes with exactly that GPU count, not nodes with more GPUs

## [0.3.3]

### Added
- New `--all` flag for `down` command to stop all active rentals at once

## [0.3.2]

### Changed
- Fixed some default values, this shouldn't have any affect on users

## [0.3.1]

### Added
- New `tokens` command for API token management:
  - `tokens create` - Create a new API token with optional name and scopes
  - `tokens list` - List all API tokens
  - `tokens revoke` - Revoke the current API token
  - Basilica API now supports authentication via API tokens generated via this in addition to JWT

### Removed
- Deprecated `export-token` command (replaced by the new `tokens` subcommands)

## [0.3.0]

### Added
- Country-based filtering with `--country` flag for both `ls` and `up` commands (e.g., `--country US`)
- Hardware profile display with CPU model, cores, and RAM in node details
- Enhanced rental list (`rentals` command) with CPU specs, RAM, and location information in detailed view
- Network speed information display for rentals and nodes

### Changed
- GPU type filtering now uses direct parameter instead of `--gpu-type` flag (e.g., `basilica ls h100` instead of `basilica ls --gpu-type h100`)
- Simplified GPU display by removing memory information - now shows count and type only (e.g., "2x H100" instead of "2x H100 (80GB)")
- Node list now groups by country with full country names instead of codes
- Improved rental list display with compact (default) and detailed (`--detailed`) views
- Location display now uses country names from basilica-api's country mapping for better readability

### Fixed
- Performance improvement: eliminated N+1 database queries when listing rentals

## [0.2.0]

### Added
- Use registered callback ports for OAuth flow instead of dynamic port allocation
- Add coloring to clap help page with clap v3 styles for better readability
- Automatic authentication prompts when commands require auth (no manual login needed)
- GPU requirements-based selection - specify GPU needs and auto-select matching nodes
- `export-token` command for exporting authentication tokens in various formats (env, json, shell) for automation

### Changed
- Simplified token storage from keyring to file-based system
- Enhanced GPU node display with grouped selection mode, compact view by default (use `--detailed` flag for full GPU names), and improved table formatting
- Unified GPU node targeting - accept either node UUID or GPU category (h100, h200, b200) as target parameter, removing separate --gpu-type option
- Migrated from basilica-api to basilica-sdk for all API interactions
- Refactored authentication to use oauth2 crate for improved token refresh mechanism
- Restructured authentication flow between SDK and CLI for better separation of concerns

### Fixed
- Consistent GPU count prefixes in all displays (e.g., "2x H100")
- Better expired/invalid token handling with clear user guidance
- Improved token refresh reliability with oauth2 crate integration

## [0.1.1] - Previous Release

Initial release
