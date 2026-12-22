//! # Prover Module
//!
//! Manages the lifecycle of verifying registered nodes.
//! This module is organized following SOLID principles with clear separation of concerns.

pub mod discovery;
pub mod scheduler;
pub mod types;
pub mod validation_binary;
pub mod validation_docker;
pub mod validation_hardware;
pub mod validation_misbehaviour;
pub mod validation_nat;
pub mod validation_network;
pub mod validation_speedtest;
pub mod validation_states;
pub mod validation_storage;
pub mod validation_strategy;
pub mod validation_worker;
pub mod verification;
pub mod verification_engine_builder;

#[cfg(test)]
mod tests;

pub use discovery::ProviderDiscovery;
pub use scheduler::VerificationScheduler;
pub use verification::VerificationEngine;

use crate::config::VerificationConfig;
use crate::metrics::VerifierMetrics;
use crate::persistence::SimplePersistence;
use crate::ssh::NodeSshCredentials;
use anyhow::Result;
use std::sync::Arc;
use tracing::info;

/// Main orchestrator for node verification process
pub struct NodeProver {
    discovery: ProviderDiscovery,
    scheduler: VerificationScheduler,
    verification: VerificationEngine,
    node_credentials: Arc<NodeSshCredentials>,
}

/// Dependencies for building a NodeProver instance.
// TODO: Consider a builder with defaults to keep new params non-breaking.
pub struct NodeProverParams {
    pub config: VerificationConfig,
    pub automatic_config: crate::config::AutomaticVerificationConfig,
    pub ssh_session_config: crate::config::SshSessionConfig,
    pub persistence: Arc<SimplePersistence>,
    /// Per-node SSH keys and certificates for claim probes and verification
    pub node_credentials: Arc<NodeSshCredentials>,
    pub metrics: Option<Arc<VerifierMetrics>>,
}

impl NodeProver {
    /// Create a new NodeProver instance
    pub fn new(params: NodeProverParams) -> Result<Self> {
        let NodeProverParams {
            config,
            automatic_config,
            ssh_session_config,
            persistence,
            node_credentials,
            metrics,
        } = params;
        // At most this many nodes of one provider are in verification at a time
        persistence.set_per_provider_verification_concurrency(
            config.per_provider_verification_concurrency,
        );
        let discovery = ProviderDiscovery::new(persistence.clone());

        // Use VerificationEngineBuilder to properly initialize SSH key manager
        let verification_engine_builder =
            verification_engine_builder::VerificationEngineBuilder::new(
                config.clone(),
                automatic_config.clone(),
                ssh_session_config.clone(),
                persistence,
                metrics,
            )
            .with_node_credentials(node_credentials.clone());

        // Build verification engine with proper SSH key manager
        let verification = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current()
                .block_on(async move { verification_engine_builder.build().await })
        })
        .map_err(|e| {
            anyhow::anyhow!(
                "Failed to build verification engine with SSH automation: {}",
                e
            )
        })?;

        // Create scheduler with automatic verification configuration
        let scheduler = VerificationScheduler::new(config.clone());

        Ok(Self {
            discovery,
            scheduler,
            verification,
            node_credentials,
        })
    }

    /// Start the node verification loop
    pub async fn start(self) -> Result<()> {
        info!("Starting node prover with automatic SSH session management");
        self.scheduler
            .start(self.discovery, self.verification)
            .await
    }

    pub fn get_public_key(&self) -> Option<String> {
        self.verification.get_ssh_public_key()
    }

    pub fn node_credentials(&self) -> &Arc<NodeSshCredentials> {
        &self.node_credentials
    }

    pub fn get_verification_engine(&self) -> &VerificationEngine {
        &self.verification
    }
}
