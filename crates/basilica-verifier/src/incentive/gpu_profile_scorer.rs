//! GPU profile scoring.
//!
//! The periodic refresh of each node's GPU profile from its recent
//! verification results, keyed by `node_id`. It replaces the weight setter's
//! score refresh and keeps its schedule (every five minutes, `service.rs`). The
//! profiles feed placement and the GPU metrics.

use crate::directory::store::parse_ts;
use crate::gpu::categorization::NodeValidationResult;
use crate::gpu::GpuScoringEngine;
use crate::persistence::SimplePersistence;
use anyhow::Result;
use chrono::{DateTime, Duration, Utc};
use sqlx::Row;
use std::sync::Arc;
use tracing::{debug, info, warn};

/// How far back verification results count towards a node's profile
const GPU_CATEGORY_CUTOFF_HOURS: i64 = 3;

/// Refreshes GPU profiles from recent verification results.
pub struct GpuProfileScorer {
    persistence: Arc<SimplePersistence>,
    gpu_scoring_engine: Arc<GpuScoringEngine>,
}

impl GpuProfileScorer {
    pub fn new(
        persistence: Arc<SimplePersistence>,
        gpu_scoring_engine: Arc<GpuScoringEngine>,
    ) -> Self {
        Self {
            persistence,
            gpu_scoring_engine,
        }
    }

    /// Recompute the GPU profile of every node with recent verifications.
    ///
    /// Only claimed nodes still in the directory are scored; a failure for one
    /// node is logged and the rest are still refreshed.
    pub async fn update_all_scores(&self) -> Result<()> {
        self.update_all_scores_at(Utc::now()).await
    }

    pub(crate) async fn update_all_scores_at(&self, now: DateTime<Utc>) -> Result<()> {
        info!("Updating GPU profile scores for nodes with recent verifications");
        let cutoff = now - Duration::hours(GPU_CATEGORY_CUTOFF_HOURS);

        let nodes = sqlx::query(
            "SELECT DISTINCT n.node_id, n.bourse_provider_id
             FROM nodes n
             JOIN verification_logs vl ON vl.node_id = n.node_id
             WHERE n.address_claimed = 1 AND n.in_directory = 1 AND vl.timestamp >= ?
             ORDER BY n.node_id",
        )
        .bind(cutoff.to_rfc3339())
        .fetch_all(self.persistence.pool())
        .await?;

        for row in nodes {
            let node_id: String = row.get("node_id");
            let bourse_provider_id: String = row.get("bourse_provider_id");
            match self
                .recent_validations(&bourse_provider_id, &node_id, cutoff)
                .await
            {
                Ok(validations) if !validations.is_empty() => {
                    if let Err(e) = self
                        .gpu_scoring_engine
                        .update_node_profile_from_validation(
                            &bourse_provider_id,
                            &node_id,
                            validations,
                        )
                        .await
                    {
                        warn!(node_id = %node_id, error = %e, "Failed to update the GPU profile of a node");
                    }
                }
                Ok(_) => debug!(node_id = %node_id, "No recent validations for node"),
                Err(e) => {
                    warn!(node_id = %node_id, error = %e, "Failed to read the validations of a node")
                }
            }
        }

        info!("Completed updating GPU profile scores");
        Ok(())
    }

    /// The node's verification results since `cutoff`, as scoring input
    async fn recent_validations(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        cutoff: DateTime<Utc>,
    ) -> Result<Vec<NodeValidationResult>> {
        let rows = sqlx::query(
            "SELECT verification_type, timestamp, success, details
             FROM verification_logs
             WHERE node_id = ? AND timestamp >= ?
             ORDER BY timestamp DESC",
        )
        .bind(node_id)
        .bind(cutoff.to_rfc3339())
        .fetch_all(self.persistence.pool())
        .await?;

        // What the node currently holds, from its GPU assignments
        let assigned_name = self
            .persistence
            .get_node_gpu_name_from_assignments(bourse_provider_id, node_id)
            .await
            .ok()
            .flatten();
        let assigned_count = self
            .persistence
            .get_node_gpu_count_from_assignments(bourse_provider_id, node_id)
            .await
            .unwrap_or(0) as usize;
        let assigned_memory = self
            .persistence
            .get_node_first_gpu_memory_gb(bourse_provider_id, node_id)
            .await
            .unwrap_or(0.0);

        let mut validations = Vec::with_capacity(rows.len());
        for row in rows {
            let Some(timestamp) = parse_ts(&row.get::<String, _>("timestamp")) else {
                continue;
            };
            let success = row.get::<i64, _>("success") != 0;
            let verification_type: String = row.get("verification_type");
            let details: serde_json::Value =
                serde_json::from_str(&row.get::<String, _>("details")).unwrap_or_default();

            let logged_model = details["node_result"]["gpu_name"]
                .as_str()
                .filter(|name| *name != "UNKNOWN");
            let gpu_model = logged_model
                .map(str::to_string)
                .or_else(|| assigned_name.clone())
                .unwrap_or_else(|| "UNKNOWN".to_string());

            validations.push(NodeValidationResult {
                node_id: node_id.to_string(),
                is_valid: success,
                gpu_model,
                gpu_count: assigned_count,
                gpu_memory_gb: assigned_memory,
                attestation_valid: (verification_type == "attestation"
                    || verification_type == "ssh_automation")
                    && success,
                validation_timestamp: timestamp,
            });
        }
        Ok(validations)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::directory::store::tests::{node_for, snapshot};
    use crate::persistence::gpu_profile_repository::GpuProfileRepository;

    async fn fixture() -> (
        Arc<SimplePersistence>,
        GpuProfileScorer,
        crate::directory::DirectoryNode,
    ) {
        let persistence = Arc::new(SimplePersistence::for_testing().await.unwrap());
        let node = node_for("auth0|a", "203.0.113.10");
        persistence
            .apply_directory_snapshot(&snapshot(1, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();
        let repo = Arc::new(GpuProfileRepository::new(persistence.pool().clone()));
        let engine = Arc::new(GpuScoringEngine::new(repo, persistence.clone()));
        (
            persistence.clone(),
            GpuProfileScorer::new(persistence, engine),
            node,
        )
    }

    async fn add_log(
        p: &SimplePersistence,
        node_id: &str,
        success: bool,
        at: DateTime<Utc>,
        details: serde_json::Value,
    ) {
        sqlx::query(
            "INSERT INTO verification_logs (id, node_id, verification_type, timestamp, score, success, details, duration_ms, created_at, updated_at)
             VALUES (?, ?, 'ssh_automation', ?, ?, ?, ?, 10, ?, ?)",
        )
        .bind(uuid::Uuid::new_v4().to_string())
        .bind(node_id)
        .bind(at.to_rfc3339())
        .bind(if success { 1.0 } else { 0.0 })
        .bind(success as i64)
        .bind(details.to_string())
        .bind(at.to_rfc3339())
        .bind(at.to_rfc3339())
        .execute(p.pool())
        .await
        .unwrap();
    }

    async fn add_gpus(p: &SimplePersistence, node_id: &str, provider: &str, count: usize) {
        for index in 0..count {
            sqlx::query(
                "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, gpu_memory_gb, last_verified)
                 VALUES (?, ?, ?, ?, 'NVIDIA H100 80GB HBM3', 80.0, datetime('now'))",
            )
            .bind(format!("GPU-{node_id}-{index}"))
            .bind(index as i64)
            .bind(node_id)
            .bind(provider)
            .execute(p.pool())
            .await
            .unwrap();
        }
    }

    #[tokio::test]
    async fn a_node_with_recent_validations_gets_a_profile_keyed_by_node() {
        let (p, scorer, node) = fixture().await;
        let id = node.node_id.to_string();
        add_gpus(&p, &id, "auth0|a", 8).await;
        add_log(
            &p,
            &id,
            true,
            Utc::now() - Duration::minutes(10),
            serde_json::json!({"node_result": {"gpu_name": "NVIDIA H100 80GB HBM3"}}),
        )
        .await;
        add_log(
            &p,
            &id,
            true,
            Utc::now() - Duration::minutes(40),
            serde_json::json!({}),
        )
        .await;

        scorer.update_all_scores().await.unwrap();

        let repo = GpuProfileRepository::new(p.pool().clone());
        let profile = repo
            .get_gpu_profile(&id)
            .await
            .unwrap()
            .expect("profile written");
        assert_eq!(profile.node_id, id);
        assert_eq!(profile.bourse_provider_id, "auth0|a");
        assert_eq!(profile.total_gpu_count(), 8);
        assert!((profile.total_score - 1.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn failed_validations_lower_the_score() {
        let (p, scorer, node) = fixture().await;
        let id = node.node_id.to_string();
        add_gpus(&p, &id, "auth0|a", 2).await;
        add_log(
            &p,
            &id,
            true,
            Utc::now() - Duration::minutes(5),
            serde_json::json!({}),
        )
        .await;
        add_log(
            &p,
            &id,
            false,
            Utc::now() - Duration::minutes(15),
            serde_json::json!({}),
        )
        .await;

        scorer.update_all_scores().await.unwrap();

        let repo = GpuProfileRepository::new(p.pool().clone());
        let profile = repo.get_gpu_profile(&id).await.unwrap().unwrap();
        assert!((profile.total_score - 0.5).abs() < 1e-9);
    }

    #[tokio::test]
    async fn old_results_and_unclaimed_or_departed_nodes_are_not_scored() {
        let (p, scorer, node) = fixture().await;
        let id = node.node_id.to_string();
        add_gpus(&p, &id, "auth0|a", 1).await;
        // Only an old result: nothing to score
        add_log(
            &p,
            &id,
            true,
            Utc::now() - Duration::hours(5),
            serde_json::json!({}),
        )
        .await;
        scorer.update_all_scores().await.unwrap();
        let repo = GpuProfileRepository::new(p.pool().clone());
        assert!(repo.get_gpu_profile(&id).await.unwrap().is_none());

        // A recent result of a node that left the directory is not scored either
        add_log(
            &p,
            &id,
            true,
            Utc::now() - Duration::minutes(1),
            serde_json::json!({}),
        )
        .await;
        p.apply_directory_snapshot(&snapshot(2, vec![], vec![]), Utc::now())
            .await
            .unwrap();
        scorer.update_all_scores().await.unwrap();
        assert!(repo.get_gpu_profile(&id).await.unwrap().is_none());
    }
}
