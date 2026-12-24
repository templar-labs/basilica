//! # Templar Rust SDK
//!
//! Official Rust SDK for the Templar GPU cloud (crate name `basilica-sdk`).
//!
//! This crate provides a type-safe client for the Templar API, [`TemplarClient`],
//! supporting both authenticated and unauthenticated requests. The pre-rename
//! name `BasilicaClient` remains available as a deprecated alias of the same type.

pub mod auth;
pub mod bourse;
pub mod client;
pub mod env;
pub mod error;
pub mod jobs;
pub mod paths;
pub mod rl;
pub mod sandbox;
pub mod types;

// Re-export main types
#[allow(deprecated)]
pub use client::BasilicaClient;
pub use client::{ClientBuilder, TemplarClient};
pub use error::{ApiError, ErrorResponse, Result, SandboxErrorCode};
pub use jobs::*;
pub use rl::*;
pub use types::*;

/// SDK version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
