#![allow(dead_code)]

//! # Basilica Verifier
//!
//! Verifies provider nodes and operates rentals on them.

use anyhow::Result;
use clap::Parser;

mod api;
mod ban_system;
mod basilica_api;
mod billing;
mod cli;
mod config;
mod directory;
mod gpu;
mod incentive;
mod journal;
mod metrics;
mod os_process;
mod persistence;
mod prover;
mod rental;
mod service;
mod ssh;

use cli::Args;

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    // Initialize logging using the unified system
    let binary_name = env!("CARGO_BIN_NAME").replace("-", "_");
    let default_filter = format!("{}=info", binary_name);
    basilica_common::logging::init_logging(&args.verbosity, &binary_name, &default_filter)?;

    args.run().await
}
