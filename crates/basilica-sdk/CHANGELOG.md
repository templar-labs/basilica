# Changelog

All notable changes to the basilica-sdk package will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.38.0] - 2026-12-24

### Changed

- **The sandbox session offers `tplr.sandbox.v1` and `basilica.sandbox.v1`.**
  `SandboxSession` sends `tplr.sandbox.v1, basilica.sandbox.v1, bearer.<token>`
  and accepts a server that selects either name, so it works with servers
  built before the Templar name. New constants `TPLR_SUBPROTOCOL` and
  `SUBPROTOCOLS`; `SUBPROTOCOL` keeps its value `basilica.sandbox.v1`.
- **`BasilicaClient` is now `TemplarClient`.** `basilica_sdk::BasilicaClient`
  remains as a `#[deprecated]` type alias of the same type, so existing code
  compiles (with a deprecation warning). The crate name stays `basilica-sdk`.
- **Login tokens are read from `~/.local/share/tplr`** (`auth::types::get_sdk_data_dir`,
  shared with the CLI). An existing `~/.local/share/basilica` is moved there on
  first use and left as a symlink to it (`paths::app_dir`).
- **Environment variables are `TPLR_*`**, with the `BASILICA_*` names as
  fallback (`env::var`); `TPLR_API_TOKEN` replaces `BASILICA_API_TOKEN`.

## [0.37.0] - 2026-12-21

Minor release with the breaking crypto deposit removal and stop-error semantics below.

### Breaking

- **Crypto deposits and validator-named items are removed.** See Removed below for
  the list.
- **`stop_rental` reports a failed stop.** It used to return `Ok` for every
  answer, so a refused or failed stop looked done while the rental kept
  billing. A refusal or a server error is now an error. After a 404 it lists the
  active Bourse, GPU and CPU rentals: `Ok` if the rental is in none of them
  (already stopped, or a retry after a lost response), an error if it is in one
  or a list fails. This works with older API versions too. The lists need the
  scopes `rentals:list` and `secure_cloud`; the error names a missing one.
- **`ApiRentalListItem.miner_id` is `bourse_provider_id`.** On the wire the API
  sends both names, so released clients keep working, and this version reads
  either. `miner_id` goes away once clients up to 0.36 are unsupported.
- **HTTP 402 is `ApiError::InsufficientBalance`.** Every endpoint now maps
  402 to the new variant; it used to arrive as
  `ApiError::ApiResponse { status: 402, .. }`. Match the new variant
  instead of the status code.
- **New `ApiError` variants** `InsufficientBalance` and `Sandbox` (the
  sandbox API error envelope). An exhaustive `match` on `ApiError` no
  longer compiles without them.
- **`ApiError` is `#[non_exhaustive]`.** Matches on it outside this crate
  need a wildcard arm; later variants will then be additive.
- **The `sandbox` feature is no longer a default feature.** Builds that
  use `SandboxSession` enable it explicitly:
  `basilica-sdk = { version = "0.37", features = ["sandbox"] }`. Default
  builds leave out the WebSocket and TLS stack.
- **A refused token refresh is `ApiError::Authentication`.** When the login
  server refuses the user or no longer accepts the saved login, the error
  carries its reason; it used to arrive as `ApiError::Internal`. From
  `refresh_access_token` the same cases are `AuthError::AuthorizationDenied`
  and `AuthError::InvalidToken` instead of `AuthError::NetworkError`. Other
  rejections, such as `invalid_client`, are `AuthError::InvalidResponse`
  instead of `AuthError::NetworkError`; client calls still report them as
  `ApiError::Internal`. Network faults, rate limits and server outages keep
  their error variants.

### Changed

- HTTP 410 with the API's error envelope is `ApiError::ApiResponse` with
  status 410; it used to arrive as `ApiError::Internal`.

### Deprecated

- `HealthCheckResponse::healthy_validators` and `total_validators` carry no
  meaning: validators no longer exist. The API still sends them for clients up
  to 0.36; a response without them now parses, with both 0.

### Removed

- **Breaking: the crypto deposit calls are gone.** Crypto deposits are no longer
  accepted, and the API answers 410 on every `/payments/*` route.
  `BasilicaClient::create_deposit_account`, `get_deposit_account` and
  `list_deposits` are removed, with the types `DepositAccountResponse`,
  `CreateDepositAccountResponse`, `DepositStatus`, `DepositRecord` (and its
  `amount_tao`), `ListDepositsResponse` and `ListDepositsQuery`. Use
  `create_card_purchase` and `list_card_purchases`. Deposit history is no
  longer available through the API, CLI or SDK. Balances are unchanged. To ask
  for a copy of your history, email contact@tplr.ai from the email address on
  your Basilica account.
- **Breaking: the validator names are gone.** Validators no longer exist.
  - `ApiError::ValidatorCommunication` is removed; it was never returned. A
    failed call from the API to the Bourse verifier (HTTP 502) is
    `ApiError::Internal`.
  - `types::ValidatorRentalStatusResponse` is removed; use
    `types::RentalStatusResponse`.
  - `RentalStatusWithSshResponse::from_validator_response` is removed; use
    `from_verifier_response`.

### Added

- **Sandboxes (beta).** `basilica_sdk::sandbox`: REST methods on
  `BasilicaClient` for every `/v1/sandboxes` endpoint (create with
  `Idempotency-Key`, get, paginated list, delete, delete by job, token mint
  and revoke, presign, `wait_for_sandbox_running`) and, behind the opt-in
  feature `sandbox`, `SandboxSession` for the `basilica.sandbox.v1`
  WebSocket data plane: concurrent ops keyed by id, streaming exec with
  stdin/signal/cancel (`ExecController`), file ops, presigned transfers,
  keepalive, token refresh before expiry and reconnect after close code
  4001. The token is sent only in `Sec-WebSocket-Protocol`, only to
  `<id>.<configured domain>`, over verified TLS; `SandboxToken` redacts
  `Debug` and zeroizes on drop.
- `ApiError::InsufficientBalance` for HTTP 402 and `ApiError::Sandbox`
  carrying the sandbox error envelope (`code`, `request_id`).
- **Sandbox exec limits.** An exec stays on the connection it started on,
  and one token carries that connection for at most 900 s plus a 60 s grace.
  A session from `connect` renews its token in band, so its `exec` accepts a
  `timeout_s` up to the sandbox TTL; only `connect_with_grant`, which cannot
  renew, refuses a `timeout_s` above `sandbox::MAX_EXEC_TIMEOUT_SECONDS`
  (960) with `SandboxError::ExecTimeoutTooLong`. `exec` moves an exec
  to a fresh connection when the current one has too little time left,
  and otherwise shortens the timeout to the time left;
  `ExecHandle::timeout_s` reports the timeout used. Work that must survive a
  disconnect still belongs detached.
- `sandbox::SENSITIVE_LOG_TARGETS` (`tungstenite`, `tokio_tungstenite`):
  `tracing` targets that log the WebSocket upgrade request, token
  included, at `trace` level. Switch them off in your subscriber.

### Fixed

- **Sandbox token refresh no longer spins.** A token that lived no longer
  than the refresh margin (60 s by default) was refreshed in a hot loop.
  The margin is now at most half the token's lifetime, and refreshes are
  at least 1 s apart.

- **Revision numerics probes.** `RlRevisionResponse` gains an optional
  `probes: Option<RlRevisionProbes>` (fleet `status`, `k3_max`,
  `worst_replica` and per-replica `RlRevisionReplicaProbe` entries), so
  `get_rl_revision` and the Python binding keep the block the server
  returns. It is absent until a probe arrives and from older servers.

## [0.36.0] - 2026-09-22

### Added

- **BYOT policy-registry surface (#1666).** Request/response DTOs mirroring
  basilica-api's `/rl/policies` routes (`CreateRlPolicyRequest` with
  write-only, Debug-redacted storage credentials; `RlPolicyResponse`;
  `CreateRlRevisionRequest`/`RlRevisionResponse`) and client methods
  `create_rl_policy`, `get_rl_policy`, `delete_rl_policy`,
  `create_rl_revision`, `get_rl_revision` — with client-side mirrors of the
  server's name/revision grammars so invalid input fails before the wire.
- **Cleartext-credential guard.** Credential-bearing calls
  (`create_rl_policy` with inline keys, `rotate_rl_cluster_credentials`,
  `create_rl_cluster` with an inline relay pair) refuse a plain-`http://`
  base URL unless it is loopback — live storage keys never travel cleartext.

### Fixed

- `RlSessionUsageResponse` carries the usage-ledger fields (`requests`,
  `responses_without_usage`, `observed_at`, `unaccounted_replica_seconds`,
  `non_durable_replicas`), all optional so an older API's omission stays
  absent rather than reading as zero.

## [0.35.0] - 2026-08-31

### Added

- **BYO relay storage DTOs (server #1574/#1577).** `RlRelayRequest` /
  `RlRelayMode` typed on `CreateRlClusterRequest.relay` (omitted → the
  platform relay, byte-identical wire shape); `CreateRlClusterResponse`
  gains the optional `effectivePrefix` (tolerant of servers that omit
  it). `rotate_rl_cluster_credentials()` +
  `RotateRelayCredentialsRequest`/`RotateRlCredentialsResponse` for the
  credential-rotation endpoint. Credential-bearing request DTOs carry
  hand-written `Debug` impls that redact key material, so client-side
  request tracing cannot leak it.

## [0.34.0] - 2026-08-27

### Added

- **RL training client surface (beta, staging-only):** typed DTOs and
  methods for the managed GRPO training API — cluster/job create, status
  reads, manifest submission, and `delete_rl_cluster` / `delete_rl_job`
  (`DeleteRlClusterResponse` / `DeleteRlJobResponse`). Deleting a running
  job is the cancel path; a cluster delete under an active job is refused
  with the blocking job named. Routes exist on the staging API only in
  this release; minimum backend: the 2026-08-27 staging deploy
  (backend #1525 + #1536).

## [0.33.0] - 2026-07-14

### Added
- `public` field on `DeploymentResponse`, mirroring the API wire shape for the
  deployment access mode (`true` = publicly accessible, `false` = share-token
  gated). Missing values default to `true` for older backends, matching the
  existing `DeploymentSummary` behavior; previously detail responses had no
  `public` field at all, so private deployments could be misclassified as
  public.

## [0.32.0] - 2026-06-29

### Changed
- Secure-cloud GPU, CPU, rental, and volume methods now call the V2 API paths
  under `/v2/secure-cloud/*`.

## [0.31.2] - 2026-06-09

### Changed
- `GpuOffering.provider` is now a free-form `String` instead of the
  `CloudProvider` enum, and the `CloudProvider` enum has been removed. The API
  wire boundary emits availability-zone root codenames (e.g. `cyan`, `plum`,
  `opal`) in `provider`, with the region in the separate `region` field. Keeping
  this a `String` means new providers/AZs deserialize cleanly without an SDK
  release; the previous enum rejected unknown values with `unknown variant ...`,
  breaking every GPU listing call against a newer API.

## [0.29.0] - 2026-05-04

### Added
- Distributed-training endpoints — `create_distributed_deployment`
  and `scale_distributed_deployment` on `BasilicaClient`, with
  `CreateDistributedDeploymentRequest` and `DistributedSpec` on the
  write path and `DistributedStatus` on the read path.
- `image` and `distributed` fields on `DeploymentResponse`, mirroring
  the API wire shape for distributed deployments.
- `friendly_name` field on `DeploymentResponse`, `DeploymentSummary`,
  and `PublicDeploymentMetadataResponse`, exposing the user-supplied
  display name alongside the UUID `instance_name`.

## [0.28.0] - 2026-04-27

### Added
- Denvr Data cloud provider support (`CloudProvider::Denvr`).
  `GpuOffering` responses from `/secure-cloud/gpu-prices` that include
  Denvr offerings now deserialize successfully instead of failing
  the entire response.
- Card payment APIs on the payments client: create checkout session,
  paginated listing of card purchases, status filtering, and receipt
  + invoice metadata fields on each session.

### Security
- Bumped rustls-webpki to 0.103.13 to address RUSTSEC-2026-0104
  (reachable panic in CRL parsing).

## [0.27.0] - 2026-04-20

### Added
- Shadeform cloud provider support (`CloudProvider::Shadeform`).
  `GpuOffering` responses from `/secure-cloud/gpu-prices` that include
  Shadeform offerings now deserialize successfully instead of failing
  the entire response.

## [0.26.0] - 2026-04-18

### Added
- `name` field on `RentalResponse`, `RentalStatusWithSshResponse`,
  `ApiRentalListItem`, `HistoricalRentalItem`, and the Secure Cloud
  rental response and list-item variants.
- Optional `name` field on `StartRentalApiRequest`,
  `StartSecureCloudRentalRequest`, and `StartCpuRentalRequest`.
- `stop_rental` and `get_rental_status` accept either a rental name or a
  rental ID as the target.

### Changed
- `stop_rental` now returns `()` to match the backend's HTTP 204 No
  Content response.
- `RentalStatusWithSshResponse::from_validator_response()` now accepts the
  rental name as a parameter rather than defaulting to a placeholder
  that callers had to overwrite.

## [0.25.0] - 2026-03-05

### Added
- Mass Compute cloud provider support (CloudProvider::MassCompute)

## [0.24.0] - 2026-02-26

### Added
- restart_deployment method for triggering Kubernetes rolling restarts

## [0.23.0] - 2026-02-25

### Added
- GPU flavour preferences: GpuPriceQuery with region filter, GpuRequirementsSpec with interconnect/geo/spot/infiniband fields

## [0.22.0] - 2026-02-23

### Changed
- Version bump for release alignment

## [0.20.2] - 2026-02-15

### Fixed
- CI formatting compliance for `GpuCategory` serde tests

## [0.20.1] - 2026-02-15

### Fixed
- `GpuCategory` now serializes as a plain string (e.g., `"RTX6000"`) instead of tagged enum format (`{"Other":"RTX6000"}`)
- Backward-compatible deserialization accepts both plain strings and legacy tagged format

## [0.20.0] - 2026-02-15

### Added
- `WebSocketConfig` type with `enabled` flag and `idle_timeout_seconds` (60-3600 range, default 1800s)
- `websocket` field on `CreateDeploymentRequest`, `DeploymentResponse`, and `DeploymentSummary`
- `Default` implementation for `WebSocketConfig` (enabled=true, 1800s idle timeout)

## [0.19.0] - 2026-02-12

### Added
- `enroll_metadata()` method for toggling public metadata enrollment (authenticated POST)
- `get_enrollment_status()` method for checking enrollment state (authenticated GET)
- `get_public_deployment_metadata()` method for unauthenticated public metadata lookup
- `public_metadata` field on `CreateDeploymentRequest`, `DeploymentResponse`, and `DeploymentSummary`
- `EnrollMetadataResponse` and `PublicDeploymentMetadataResponse` types
- `get_public()` helper for requests that skip authentication headers

## [0.17.0] - 2026-02-04
### Changed
- Replaced `DataCrunch` provider with `Verda` in CloudProvider enum
- Updated documentation to reflect Verda as replacement for DataCrunch

## [0.16.0] - 2026-02-02
### Added
- Health check support for AFINE deployments
