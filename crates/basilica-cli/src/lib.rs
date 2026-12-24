//! # Templar CLI
//!
//! The `tplr` command (also installed under its pre-rename name `basilica`):
//! unified command-line interface for Templar GPU rental and network management.
//!
//! This crate provides a comprehensive CLI that combines:
//! - GPU rental operations (ls, up, down, exec, ssh, etc.)
//! - Network component management (verifier, node)
//! - Configuration and wallet management
//!
//! ## Architecture
//!
//! The CLI follows the same patterns as other Templar components:
//! - Clap-based argument parsing with derive macros
//! - Handler-based command processing
//! - Shared configuration and error handling
//! - Integration with existing basilica-common utilities

pub mod auth;
pub mod cli;
pub mod client;
pub mod config;
pub mod entry;
pub mod error;
pub mod github_releases;
pub mod interactive;
pub mod output;
pub mod progress;
pub mod source;
pub mod ssh;
pub mod types;
pub mod update_check;

pub use cli::*;
pub use error::*;
