//! Business-specific metrics for verifier operations

use anyhow::Result;
use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tracing::{debug, warn};

use crate::metrics::VerifierPrometheusMetrics;
use basilica_common::metrics::traits::BasilcaMetrics;

/// Business metrics specific to verifier operations
pub struct VerifierBusinessMetrics {
    prometheus: Arc<VerifierPrometheusMetrics>,
    // Cache for aggregated business metrics
    verification_stats: Arc<RwLock<VerificationStats>>,
    node_stats: Arc<RwLock<HashMap<String, NodeStats>>>,
}

#[derive(Debug, Default, Clone)]
struct VerificationStats {
    total_verifications: u64,
    successful_verifications: u64,
    failed_verifications: u64,
    average_score: f64,
    total_duration: Duration,
}

#[derive(Debug, Default, Clone)]
struct NodeStats {
    node_id: String,
    total_validations: u64,
    successful_validations: u64,
    current_health_status: bool,
    average_score: f64,
    last_validation: Option<std::time::SystemTime>,
}

impl VerifierBusinessMetrics {
    /// Create new business metrics tracker
    pub fn new(prometheus: Arc<VerifierPrometheusMetrics>) -> Result<Self> {
        Ok(Self {
            prometheus,
            verification_stats: Arc::new(RwLock::new(VerificationStats::default())),
            node_stats: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    /// Record complete validation workflow
    pub async fn record_validation_workflow(
        &self,
        node_id: &str,
        success: bool,
        duration: Duration,
        score: Option<f64>,
        validation_type: &str,
    ) {
        // Record in Prometheus
        self.prometheus
            .record_validation(node_id, success, duration, score);

        // Update aggregated stats
        self.update_verification_stats(success, duration, score)
            .await;
        self.update_node_stats(node_id, success, score).await;

        debug!(
            "Recorded validation workflow: node={}, type={}, success={}, duration={:?}, score={:?}",
            node_id, validation_type, success, duration, score
        );
    }

    /// Record GPU profile validation with actual metrics
    pub async fn record_gpu_profile_validation(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        gpu_model: &str,
        gpu_count: usize,
        success: bool,
        weighted_score: f64,
    ) {
        // Record node GPU count in Prometheus
        self.prometheus
            .record_node_gpu_count(bourse_provider_id, node_id, gpu_model, gpu_count);

        // Record provider GPU metrics if validation successful
        if success {
            // The node's own count is the best figure available here; the
            // provider total is collected from the database
            let total_gpu_count = gpu_count as u32;

            // Record provider GPU profile metrics
            self.prometheus.record_provider_gpu_count_and_score(
                bourse_provider_id,
                total_gpu_count,
                weighted_score,
            );
        }
    }

    /// Record SSH validation session
    pub async fn record_ssh_validation_session(
        &self,
        node_id: &str,
        host: &str,
        success: bool,
        duration: Duration,
        session_type: &str,
    ) {
        // Record SSH connection metrics
        self.prometheus
            .record_ssh_connection(host, success, duration);

        // Record verification session metrics
        self.prometheus
            .record_verification_session(session_type, duration);

        if !success {
            warn!(
                "SSH validation session failed: node={}, host={}, duration={:?}",
                node_id, host, duration
            );
        }
    }

    /// Record attestation verification
    pub async fn record_attestation_verification(
        &self,
        node_id: &str,
        attestation_type: &str,
        success: bool,
        signature_valid: bool,
        hardware_verified: bool,
    ) {
        // Record attestation verification
        self.prometheus
            .record_attestation_verification(success, attestation_type);

        // Record detailed metrics with labels
        let overall_success = success && signature_valid && hardware_verified;

        if !overall_success {
            warn!(
                "Attestation verification issues: node={}, type={}, success={}, sig_valid={}, hw_verified={}",
                node_id, attestation_type, success, signature_valid, hardware_verified
            );
        }

        debug!(
            "Attestation verification: node={}, type={}, success={}, sig_valid={}, hw_verified={}",
            node_id, attestation_type, success, signature_valid, hardware_verified
        );
    }

    /// Update node health status
    pub async fn update_node_health(&self, node_id: &str, healthy: bool) {
        // Record health status
        self.prometheus.set_node_health(node_id, healthy);

        // Update node stats
        {
            let mut stats = self.node_stats.write().await;
            stats
                .entry(node_id.to_string())
                .or_insert_with(|| NodeStats {
                    node_id: node_id.to_string(),
                    ..Default::default()
                })
                .current_health_status = healthy;
        }

        debug!("Updated node health: {}={}", node_id, healthy);
    }

    /// Get verification statistics summary
    pub async fn get_verification_summary(&self) -> VerificationSummary {
        let stats = self.verification_stats.read().await;

        VerificationSummary {
            total_verifications: stats.total_verifications,
            success_rate: if stats.total_verifications > 0 {
                stats.successful_verifications as f64 / stats.total_verifications as f64
            } else {
                0.0
            },
            average_score: stats.average_score,
            average_duration: if stats.total_verifications > 0 {
                stats.total_duration / stats.total_verifications as u32
            } else {
                Duration::from_secs(0)
            },
        }
    }

    /// Get node performance summary
    pub async fn get_node_summary(&self, node_id: &str) -> Option<NodeSummary> {
        let stats = self.node_stats.read().await;

        stats.get(node_id).map(|node_stats| NodeSummary {
            node_id: node_stats.node_id.clone(),
            total_validations: node_stats.total_validations,
            success_rate: if node_stats.total_validations > 0 {
                node_stats.successful_validations as f64 / node_stats.total_validations as f64
            } else {
                0.0
            },
            average_score: node_stats.average_score,
            current_health: node_stats.current_health_status,
            last_validation: node_stats.last_validation,
        })
    }

    async fn update_verification_stats(
        &self,
        success: bool,
        duration: Duration,
        score: Option<f64>,
    ) {
        let mut stats = self.verification_stats.write().await;

        stats.total_verifications += 1;
        if success {
            stats.successful_verifications += 1;
        } else {
            stats.failed_verifications += 1;
        }

        stats.total_duration += duration;

        if let Some(score_value) = score {
            // Update running average
            let total_with_scores = stats.total_verifications;
            stats.average_score = (stats.average_score * (total_with_scores - 1) as f64
                + score_value)
                / total_with_scores as f64;
        }
    }

    async fn update_node_stats(&self, node_id: &str, success: bool, score: Option<f64>) {
        let mut stats = self.node_stats.write().await;

        let node_stats = stats
            .entry(node_id.to_string())
            .or_insert_with(|| NodeStats {
                node_id: node_id.to_string(),
                ..Default::default()
            });

        node_stats.total_validations += 1;
        if success {
            node_stats.successful_validations += 1;
        }

        node_stats.last_validation = Some(std::time::SystemTime::now());

        if let Some(score_value) = score {
            // Update running average
            let total = node_stats.total_validations;
            node_stats.average_score =
                (node_stats.average_score * (total - 1) as f64 + score_value) / total as f64;
        }
    }
}

/// Summary of verification operations
#[derive(Debug, Clone)]
pub struct VerificationSummary {
    pub total_verifications: u64,
    pub success_rate: f64,
    pub average_score: f64,
    pub average_duration: Duration,
}

/// Summary of node performance
#[derive(Debug, Clone)]
pub struct NodeSummary {
    pub node_id: String,
    pub total_validations: u64,
    pub success_rate: f64,
    pub average_score: f64,
    pub current_health: bool,
    pub last_validation: Option<std::time::SystemTime>,
}

#[async_trait]
impl BasilcaMetrics for VerifierBusinessMetrics {
    /// Record task execution metrics
    async fn record_task_execution(
        &self,
        task_type: &str,
        duration: Duration,
        success: bool,
        labels: &[(&str, &str)],
    ) {
        // Map to validation workflow for the verifier
        let node_id = labels
            .iter()
            .find(|(k, _)| *k == "node_id")
            .map(|(_, v)| *v)
            .unwrap_or("unknown");

        self.record_validation_workflow(node_id, success, duration, None, task_type)
            .await;
    }

    /// Record verification attempt
    async fn record_verification_attempt(
        &self,
        node_id: &str,
        verification_type: &str,
        success: bool,
        score: Option<f64>,
    ) {
        self.record_validation_workflow(
            node_id,
            success,
            Duration::from_millis(0), // Duration not tracked here
            score,
            verification_type,
        )
        .await;
    }

    /// Record node health status
    async fn record_node_health(&self, node_id: &str, healthy: bool) {
        self.update_node_health(node_id, healthy).await;
    }
}
