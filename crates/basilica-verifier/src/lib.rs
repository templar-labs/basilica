//! # Verifier Library
//!
//! Core library for the Basilica verifier component that verifies provider
//! nodes and operates rentals on them.

pub mod api;
pub mod ban_system;
pub mod basilica_api;
pub mod billing;
pub mod cli;
pub mod config;
pub mod directory;
pub mod gpu;
pub mod incentive;
pub mod journal;
pub mod metrics;
pub mod os_process;
pub mod persistence;
pub mod prover;
pub mod rental;
pub mod service;
pub mod ssh;

// Main public API exports
#[cfg(feature = "client")]
pub use api::client::VerifierClient;
pub use api::types::{RentCapacityRequest, RentCapacityResponse};
pub use api::ApiHandler;
pub use cli::{Args, Command};
pub use config::{VerificationConfig, VerifierConfig};
pub use metrics::{
    VerifierApiMetrics, VerifierBusinessMetrics, VerifierMetrics, VerifierPrometheusMetrics,
};
// Journal functionality temporarily disabled for testing
pub use persistence::entities::{
    challenge_result::ChallengeResult, environment_validation::EnvironmentValidation,
    VerificationLog,
};
pub use persistence::SimplePersistence;
pub use prover::types::ValidationError;
pub use prover::{
    types::{NodeInfo, ProviderInfo},
    NodeProver,
};
pub use rental::{RentalInfo, RentalManager, RentalRequest, RentalResponse};
pub use service::{ServiceStatus, VerifierService};
pub use ssh::{NodeSshDetails, VerifierSshClient};

/// Verifier library version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod aws_tls_tests {
    #[tokio::test]
    async fn aws_clients_construct_with_default_https_connector() {
        // Construct both production AWS clients while Reqwest's rustls features
        // are unified into this workspace. Static credentials avoid any network.
        let credentials = aws_sdk_s3::config::Credentials::new(
            "fixture-key",
            "fixture-secret",
            None,
            None,
            "basilica-verifier-test",
        );
        let config = aws_config::defaults(aws_config::BehaviorVersion::latest())
            .credentials_provider(credentials)
            .region(aws_sdk_s3::config::Region::new("us-west-2"))
            .load()
            .await;
        let _s3 = aws_sdk_s3::Client::new(&config);
        let _secrets = aws_sdk_secretsmanager::Client::new(&config);
        let _reqwest = reqwest::Client::builder().build().unwrap();
    }
}
