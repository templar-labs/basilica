//! Sandboxes v1 shared contract types (`docs/architecture/SANDBOX-CONTRACTS-V1.md`).
//!
//! Serde-only: no tonic, no crypto, no I/O. One definition is shared by the
//! API (`basilica-api`), the data plane (`basilica-sandbox-router`,
//! `basilica-exec-agent`) and the SDK/CLI, so the JSON on the wire cannot
//! drift between producer and consumer.
//!
//! - [`rest`]: REST DTOs for `/v1/sandboxes` (contract section 4).
//! - [`wire`]: data-plane WebSocket protocol v1 frames (contract section 5).
//! - [`token`]: data-plane token header and claims (contract section 6). The
//!   signing and verification code lives in `basilica-sandbox-types`.
//!
//! Wire conventions, pinned by the golden tests in each module:
//! - JSON field names and enum values are `snake_case`; tagged enums use the
//!   tag `type`.
//! - Optional fields are omitted when absent and accepted when missing.
//! - REST timestamps are RFC 3339 UTC strings. Token times are JWT NumericDate
//!   (integer Unix seconds).
//!
//! Enable the `utoipa` feature for `utoipa::ToSchema` on the REST types.

pub mod rest;
pub mod token;
pub mod wire;

pub use rest::{SandboxNetwork, SandboxProfile};
pub use token::TokenScope;
