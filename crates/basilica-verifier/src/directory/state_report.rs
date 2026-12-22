//! Node state reconciliation and reports back to the API.
//!
//! The verification engine records what happened to a node (logs, GPU
//! assignments, status). This module turns that into the node's provider-visible
//! state: one of the API's verification states plus a fixed reason code, never
//! free text from the node or from ssh output. The state is written to the
//! node's row (placement reads it) and reported to the API with
//! `POST /internal/bourse/nodes/{node_id}/state` whenever it changes.

use super::store::{NodeStateUpdate, RotationWatch};
use crate::basilica_api::BasilicaApiClient;
use crate::persistence::SimplePersistence;
use anyhow::Result;
use async_trait::async_trait;
use basilica_common::bourse::{NodeStateReport, VerificationState};
use basilica_common::identity::NodeId;
use chrono::{DateTime, Utc};
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, error, info, warn};

/// How often node states are reconciled
pub const DEFAULT_REPORT_INTERVAL: Duration = Duration::from_secs(30);

/// Where state reports go
#[async_trait]
pub trait NodeStateSink: Send + Sync {
    async fn report_state(&self, node_id: NodeId, report: &NodeStateReport) -> Result<()>;
}

#[async_trait]
impl NodeStateSink for BasilicaApiClient {
    async fn report_state(&self, node_id: NodeId, report: &NodeStateReport) -> Result<()> {
        self.report_node_state(node_id, report)
            .await
            .map_err(|e| anyhow::anyhow!("state report failed: {e}"))
    }
}

/// What one reconciliation pass did
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReportCycle {
    pub reconciled: usize,
    pub reported: usize,
    pub failed: usize,
}

pub struct NodeStateReporter {
    persistence: Arc<SimplePersistence>,
    sink: Arc<dyn NodeStateSink>,
    interval: Duration,
    rotation: Option<RotationWatch>,
}

/// The wire report for a derived state
pub fn report_for(update: &NodeStateUpdate) -> NodeStateReport {
    let verified = update.state == VerificationState::Verified;
    NodeStateReport {
        verification_state: update.state,
        verification_reason: update.reason,
        gpu_model: update.gpu_model.clone().filter(|_| verified),
        gpu_count: verified.then_some(update.gpu_count),
        has_active_rental: update.has_active_rental,
        last_verified_at: update.last_verified_at,
    }
}

impl NodeStateReporter {
    pub fn new(
        persistence: Arc<SimplePersistence>,
        sink: Arc<dyn NodeStateSink>,
        interval: Duration,
    ) -> Self {
        Self {
            persistence,
            sink,
            interval,
            rotation: None,
        }
    }

    /// How long after a CA rotation began a node may lack the current CA's
    /// line (`current_ca` is its fingerprint)
    pub fn with_rotation_watch(
        mut self,
        deadline: chrono::Duration,
        current_ca: impl Into<String>,
    ) -> Self {
        self.rotation = Some(RotationWatch {
            deadline,
            current_ca: current_ca.into(),
        });
        self
    }

    pub async fn run(self: Arc<Self>) {
        let mut interval = tokio::time::interval(self.interval);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            interval.tick().await;
            match self.run_cycle(Utc::now()).await {
                Ok(cycle) if cycle.reported > 0 || cycle.failed > 0 => {
                    info!(
                        reconciled = cycle.reconciled,
                        reported = cycle.reported,
                        failed = cycle.failed,
                        "Node state reports sent"
                    );
                }
                Ok(_) => {}
                Err(e) => error!(error = %e, "Node state reconciliation failed"),
            }
        }
    }

    /// Reconcile every claimed node and report the ones whose state changed
    pub async fn run_cycle(&self, now: DateTime<Utc>) -> Result<ReportCycle> {
        let rows = self.persistence.node_state_rows().await?;
        let mut cycle = ReportCycle::default();
        for row in rows {
            let update = match self
                .persistence
                .reconcile_node_state_with(&row, now, self.rotation.as_ref())
                .await
            {
                Ok(update) => update,
                Err(e) => {
                    warn!(node_id = %row.node_id, error = %e, "Failed to reconcile a node's state");
                    cycle.failed += 1;
                    continue;
                }
            };
            cycle.reconciled += 1;
            if update.state != row.verification_state.parse().unwrap_or(update.state) {
                info!(
                    node_id = %update.node_id,
                    bourse_provider_id = %update.bourse_provider_id,
                    state = %update.state,
                    reason = %update.reason,
                    "Node verification state changed"
                );
            }
            if !update.needs_report {
                continue;
            }
            let Ok(node_id) = update.node_id.parse::<NodeId>() else {
                warn!(node_id = %update.node_id, "Cannot report a node with an invalid id");
                continue;
            };
            let report = report_for(&update);
            match self.sink.report_state(node_id, &report).await {
                Ok(()) => {
                    debug!(node_id = %update.node_id, "Reported node state");
                    self.persistence
                        .mark_node_state_reported(
                            &update.node_id,
                            update.state,
                            update.reason,
                            &update.signature,
                        )
                        .await?;
                    cycle.reported += 1;
                }
                Err(e) => {
                    // Not marked as reported, so the next cycle retries
                    warn!(node_id = %update.node_id, error = %e, "Failed to report a node's state");
                    cycle.failed += 1;
                }
            }
        }
        Ok(cycle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::directory::store::tests::{node_for, persistence, snapshot};
    use basilica_common::bourse::VerificationReason;
    use chrono::Duration as ChronoDuration;
    use std::sync::Mutex;

    struct RecordingSink {
        reports: Mutex<Vec<(NodeId, NodeStateReport)>>,
        fail: Mutex<bool>,
    }

    impl RecordingSink {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                reports: Mutex::new(Vec::new()),
                fail: Mutex::new(false),
            })
        }
    }

    #[async_trait]
    impl NodeStateSink for RecordingSink {
        async fn report_state(&self, node_id: NodeId, report: &NodeStateReport) -> Result<()> {
            if *self.fail.lock().unwrap() {
                anyhow::bail!("api unavailable");
            }
            self.reports.lock().unwrap().push((node_id, report.clone()));
            Ok(())
        }
    }

    async fn setup() -> (
        Arc<SimplePersistence>,
        crate::directory::DirectoryNode,
        Arc<RecordingSink>,
        NodeStateReporter,
    ) {
        let p = Arc::new(persistence().await);
        let node = node_for("auth0|a", "203.0.113.10");
        p.apply_directory_snapshot(
            &snapshot(1, vec![node.clone()], vec![]),
            Utc::now() - ChronoDuration::hours(1),
        )
        .await
        .unwrap();
        let sink = RecordingSink::new();
        let reporter = NodeStateReporter::new(p.clone(), sink.clone(), Duration::from_secs(30));
        (p, node, sink, reporter)
    }

    async fn log(
        p: &SimplePersistence,
        node: &crate::directory::DirectoryNode,
        success: bool,
        details: serde_json::Value,
        at: DateTime<Utc>,
    ) {
        sqlx::query(
            "INSERT INTO verification_logs (id, node_id, verification_type, timestamp, score, success, details, duration_ms, created_at, updated_at, last_binary_validation)
             VALUES (?, ?, 'ssh_automation', ?, ?, ?, ?, 10, ?, ?, ?)",
        )
        .bind(uuid::Uuid::new_v4().to_string())
        .bind(node.node_id.to_string())
        .bind(at.to_rfc3339())
        .bind(if success { 1.0 } else { 0.0 })
        .bind(success as i64)
        .bind(details.to_string())
        .bind(at.to_rfc3339())
        .bind(at.to_rfc3339())
        .bind(success.then(|| at.to_rfc3339()))
        .execute(p.pool())
        .await
        .unwrap();
    }

    /// A run that began at `started` and was logged when it ended at `ended`
    async fn log_run(
        p: &SimplePersistence,
        node: &crate::directory::DirectoryNode,
        success: bool,
        details: serde_json::Value,
        started: DateTime<Utc>,
        ended: DateTime<Utc>,
    ) {
        sqlx::query(
            "INSERT INTO verification_logs (id, node_id, verification_type, timestamp, score, success, details, duration_ms, created_at, updated_at, last_binary_validation)
             VALUES (?, ?, 'ssh_automation', ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(uuid::Uuid::new_v4().to_string())
        .bind(node.node_id.to_string())
        .bind(ended.to_rfc3339())
        .bind(if success { 1.0 } else { 0.0 })
        .bind(success as i64)
        .bind(details.to_string())
        .bind((ended - started).num_milliseconds())
        .bind(ended.to_rfc3339())
        .bind(ended.to_rfc3339())
        .bind(success.then(|| ended.to_rfc3339()))
        .execute(p.pool())
        .await
        .unwrap();
    }

    async fn gpus(p: &SimplePersistence, node: &crate::directory::DirectoryNode, count: i64) {
        sqlx::query("UPDATE nodes SET gpu_count = ?, status = 'online' WHERE node_id = ?")
            .bind(count)
            .bind(node.node_id.to_string())
            .execute(p.pool())
            .await
            .unwrap();
        sqlx::query(
            "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, last_verified)
             VALUES ('GPU-1', 0, ?, 'auth0|a', 'NVIDIA H100 80GB', datetime('now'))",
        )
        .bind(node.node_id.to_string())
        .execute(p.pool())
        .await
        .unwrap();
    }

    async fn state_of(
        p: &SimplePersistence,
        node: &crate::directory::DirectoryNode,
    ) -> (String, Option<String>) {
        sqlx::query_as(
            "SELECT verification_state, verification_reason FROM nodes WHERE node_id = ?",
        )
        .bind(node.node_id.to_string())
        .fetch_one(p.pool())
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn a_new_claimed_node_is_verifying_until_a_verification_lands() {
        let (p, node, sink, reporter) = setup().await;

        let cycle = reporter.run_cycle(Utc::now()).await.unwrap();

        assert_eq!(cycle.reported, 1);
        let (_, report) = sink.reports.lock().unwrap()[0].clone();
        assert_eq!(report.verification_state, VerificationState::Verifying);
        assert_eq!(report.verification_reason, VerificationReason::Ok);
        assert_eq!(state_of(&p, &node).await.0, "verifying");
        // Nothing changed: nothing is reported again
        assert_eq!(reporter.run_cycle(Utc::now()).await.unwrap().reported, 0);
    }

    #[tokio::test]
    async fn a_successful_full_verification_makes_the_node_verified_and_rentable() {
        let (p, node, sink, reporter) = setup().await;
        log(&p, &node, true, serde_json::json!({"ssh_connection_successful": true, "binary_validation_successful": true, "failure_reasons": []}), Utc::now()).await;
        gpus(&p, &node, 8).await;

        reporter.run_cycle(Utc::now()).await.unwrap();

        let (_, report) = sink.reports.lock().unwrap().last().unwrap().clone();
        assert_eq!(report.verification_state, VerificationState::Verified);
        assert_eq!(report.gpu_count, Some(8));
        assert_eq!(report.gpu_model.as_deref(), Some("H100"));
        assert!(report.last_verified_at.is_some());
        assert_eq!(state_of(&p, &node).await.0, "verified");
        // Placement now offers the node
        let offered = p.get_available_nodes(None, None, None, None).await.unwrap();
        assert_eq!(offered.len(), 1);
    }

    #[tokio::test]
    async fn placement_offers_nothing_before_verification_and_after_failure() {
        let (p, node, _sink, reporter) = setup().await;
        gpus(&p, &node, 4).await;
        reporter.run_cycle(Utc::now()).await.unwrap();
        assert!(p
            .get_available_nodes(None, None, None, None)
            .await
            .unwrap()
            .is_empty());

        log(
            &p,
            &node,
            true,
            serde_json::json!({"failure_reasons": []}),
            Utc::now(),
        )
        .await;
        reporter.run_cycle(Utc::now()).await.unwrap();
        assert_eq!(
            p.get_available_nodes(None, None, None, None)
                .await
                .unwrap()
                .len(),
            1
        );

        log(&p, &node, false, serde_json::json!({"ssh_connection_successful": true, "failure_reasons": ["docker_validation_failed"]}), Utc::now() + ChronoDuration::seconds(5)).await;
        reporter
            .run_cycle(Utc::now() + ChronoDuration::seconds(6))
            .await
            .unwrap();
        assert!(p
            .get_available_nodes(None, None, None, None)
            .await
            .unwrap()
            .is_empty());
        let (state, reason) = state_of(&p, &node).await;
        assert_eq!(
            (state.as_str(), reason.as_deref()),
            ("failed", Some("docker_failed"))
        );
    }

    #[tokio::test]
    async fn an_unreachable_node_backs_off_exponentially_and_is_not_selected_meanwhile() {
        let (p, node, sink, reporter) = setup().await;
        let first_failure = Utc::now();
        log(&p, &node, false, serde_json::json!({"ssh_connection_successful": false, "failure_reasons": ["ssh_connection_failed"]}), first_failure).await;

        reporter.run_cycle(first_failure).await.unwrap();

        let (_, report) = sink.reports.lock().unwrap().last().unwrap().clone();
        assert_eq!(report.verification_state, VerificationState::Unreachable);
        assert_eq!(
            report.verification_reason,
            VerificationReason::SshUnreachable
        );
        // Not selected for verification during the 5 minute backoff
        assert!(p
            .get_known_nodes_for_provider("auth0|a")
            .await
            .unwrap()
            .is_empty());
        let next: String = sqlx::query_scalar("SELECT next_verification_at FROM nodes")
            .fetch_one(p.pool())
            .await
            .unwrap();
        let next = crate::directory::store::parse_ts(&next).unwrap();
        assert!(((next - first_failure).num_seconds() - 300).abs() <= 1);

        // A second consecutive failure doubles it
        log(&p, &node, false, serde_json::json!({"ssh_connection_successful": false, "failure_reasons": ["ssh_connection_failed"]}), first_failure + ChronoDuration::minutes(6)).await;
        reporter
            .run_cycle(first_failure + ChronoDuration::minutes(7))
            .await
            .unwrap();
        let next: String = sqlx::query_scalar("SELECT next_verification_at FROM nodes")
            .fetch_one(p.pool())
            .await
            .unwrap();
        let next = crate::directory::store::parse_ts(&next).unwrap();
        assert!(
            ((next - (first_failure + ChronoDuration::minutes(6))).num_seconds() - 600).abs() <= 1
        );
    }

    #[tokio::test]
    async fn a_failed_report_is_retried_next_cycle() {
        let (_p, _node, sink, reporter) = setup().await;
        *sink.fail.lock().unwrap() = true;
        let cycle = reporter.run_cycle(Utc::now()).await.unwrap();
        assert_eq!((cycle.reported, cycle.failed), (0, 1));

        *sink.fail.lock().unwrap() = false;
        let cycle = reporter.run_cycle(Utc::now()).await.unwrap();
        assert_eq!(cycle.reported, 1);
    }

    #[tokio::test]
    async fn a_rental_change_is_reported_so_the_api_can_retire_a_draining_node() {
        let (p, node, sink, reporter) = setup().await;
        sqlx::query("UPDATE nodes SET active_rental_id = 'rental-1'")
            .execute(p.pool())
            .await
            .unwrap();
        reporter.run_cycle(Utc::now()).await.unwrap();
        assert!(
            sink.reports
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .1
                .has_active_rental
        );

        sqlx::query("UPDATE nodes SET active_rental_id = NULL")
            .execute(p.pool())
            .await
            .unwrap();
        reporter.run_cycle(Utc::now()).await.unwrap();
        let (id, report) = sink.reports.lock().unwrap().last().unwrap().clone();
        assert_eq!(id, node.node_id);
        assert!(!report.has_active_rental);
    }

    #[tokio::test]
    async fn the_gpu_uuid_conflict_is_sticky_until_a_clean_full_verification() {
        let (p, node, sink, reporter) = setup().await;
        log(
            &p,
            &node,
            true,
            serde_json::json!({"failure_reasons": []}),
            Utc::now(),
        )
        .await;
        gpus(&p, &node, 1).await;
        sqlx::query("UPDATE nodes SET verification_state = 'failed', verification_reason = 'gpu_uuid_conflict'")
            .execute(p.pool())
            .await
            .unwrap();

        reporter.run_cycle(Utc::now()).await.unwrap();

        let (_, report) = sink.reports.lock().unwrap().last().unwrap().clone();
        assert_eq!(report.verification_state, VerificationState::Failed);
        assert_eq!(
            report.verification_reason,
            VerificationReason::GpuUuidConflict
        );
        assert!(p
            .get_available_nodes(None, None, None, None)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn no_provider_visible_field_carries_node_output() {
        let (p, node, sink, reporter) = setup().await;
        log(
            &p,
            &node,
            false,
            serde_json::json!({
                "ssh_connection_successful": true,
                "failure_reasons": ["<script>alert(1)</script>"],
                "error": "Permission denied (publickey) for root from 10.0.0.1",
            }),
            Utc::now(),
        )
        .await;
        reporter.run_cycle(Utc::now()).await.unwrap();
        let (_, report) = sink.reports.lock().unwrap().last().unwrap().clone();
        let wire = serde_json::to_string(&report).unwrap();
        assert!(
            !wire.contains("script") && !wire.contains("Permission") && !wire.contains("10.0.0.1"),
            "{wire}"
        );
        // Only enum codes and numbers remain
        let value = serde_json::to_value(&report).unwrap();
        assert!(value["verification_reason"]
            .as_str()
            .is_some_and(|r| r.parse::<VerificationReason>().is_ok()));
    }

    #[tokio::test]
    async fn a_hostile_gpu_name_is_reported_only_as_a_normalized_model() {
        let (p, node, sink, reporter) = setup().await;
        log(
            &p,
            &node,
            true,
            serde_json::json!({"failure_reasons": []}),
            Utc::now(),
        )
        .await;
        gpus(&p, &node, 1).await;
        let hostile = format!("<script>alert(1)</script>{}\u{7}\n", "A".repeat(500));
        sqlx::query("UPDATE gpu_uuid_assignments SET gpu_name = ?")
            .bind(&hostile)
            .execute(p.pool())
            .await
            .unwrap();

        reporter.run_cycle(Utc::now()).await.unwrap();

        let (_, report) = sink.reports.lock().unwrap().last().unwrap().clone();
        assert_eq!(report.verification_state, VerificationState::Verified);
        assert_eq!(report.gpu_model.as_deref(), Some("OTHER"));
        let wire = serde_json::to_string(&report).unwrap();
        assert!(!wire.contains("script") && wire.len() < 400, "{wire}");

        // A recognized model is reported as its category
        sqlx::query("UPDATE gpu_uuid_assignments SET gpu_name = 'NVIDIA A100-SXM4-80GB'")
            .execute(p.pool())
            .await
            .unwrap();
        reporter.run_cycle(Utc::now()).await.unwrap();
        let (_, report) = sink.reports.lock().unwrap().last().unwrap().clone();
        assert_eq!(report.gpu_model.as_deref(), Some("A100"));
    }

    #[tokio::test]
    async fn changed_host_keys_need_a_new_full_verification_before_verified_again() {
        let (p, node, _sink, reporter) = setup().await;
        let start = Utc::now();
        log(
            &p,
            &node,
            true,
            serde_json::json!({"failure_reasons": []}),
            start,
        )
        .await;
        gpus(&p, &node, 8).await;
        reporter.run_cycle(start).await.unwrap();
        assert_eq!(state_of(&p, &node).await.0, "verified");

        // The provider swaps the machine behind the address: new host keys
        let mut rotated = node.clone();
        rotated.host_key_lines = vec!["ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAISwapped".to_string()];
        let changed_at = Utc::now() + ChronoDuration::seconds(2);
        p.apply_directory_snapshot(&snapshot(2, vec![rotated], vec![]), changed_at)
            .await
            .unwrap();

        // The old GPU model and count are gone, so the next run is a full one
        let (count, assignments): (i64, i64) = sqlx::query_as(
            "SELECT n.gpu_count, (SELECT COUNT(*) FROM gpu_uuid_assignments) FROM nodes n",
        )
        .fetch_one(p.pool())
        .await
        .unwrap();
        assert_eq!((count, assignments), (0, 0));

        // Even with a stale count, a lightweight success proves nothing new
        sqlx::query("UPDATE nodes SET gpu_count = 8")
            .execute(p.pool())
            .await
            .unwrap();
        log(
            &p,
            &node,
            true,
            serde_json::json!({}),
            changed_at + ChronoDuration::seconds(5),
        )
        .await;
        sqlx::query(
            "UPDATE verification_logs SET last_binary_validation = NULL WHERE timestamp > ?",
        )
        .bind(changed_at.to_rfc3339())
        .execute(p.pool())
        .await
        .unwrap();
        reporter
            .run_cycle(changed_at + ChronoDuration::seconds(6))
            .await
            .unwrap();
        assert_eq!(state_of(&p, &node).await.0, "verifying");

        // A full validation does
        log(
            &p,
            &node,
            true,
            serde_json::json!({}),
            changed_at + ChronoDuration::seconds(10),
        )
        .await;
        reporter
            .run_cycle(changed_at + ChronoDuration::seconds(11))
            .await
            .unwrap();
        assert_eq!(state_of(&p, &node).await.0, "verified");
    }

    #[tokio::test]
    async fn a_gpu_uuid_conflict_written_during_reconcile_is_not_overwritten() {
        let (p, node, _sink, reporter) = setup().await;
        log(&p, &node, true, serde_json::json!({}), Utc::now()).await;
        gpus(&p, &node, 1).await;
        // The reporter read the row as verifying...
        let stale = p.node_state_rows().await.unwrap().remove(0);
        // ...then the conflict landed
        sqlx::query(
            "UPDATE nodes SET verification_state = 'failed', verification_reason = 'gpu_uuid_conflict', gpu_count = 0",
        )
        .execute(p.pool())
        .await
        .unwrap();

        let update = p.reconcile_node_state(&stale, Utc::now()).await.unwrap();

        assert_eq!(update.state, VerificationState::Failed);
        assert_eq!(update.reason, VerificationReason::GpuUuidConflict);
        assert_eq!(
            state_of(&p, &node).await,
            ("failed".to_string(), Some("gpu_uuid_conflict".to_string()))
        );
        let _ = reporter;
    }

    #[tokio::test]
    async fn a_change_of_provider_status_or_lifecycle_is_reported_even_when_nothing_else_changed() {
        let (p, node, sink, reporter) = setup().await;
        log(&p, &node, true, serde_json::json!({}), Utc::now()).await;
        gpus(&p, &node, 1).await;
        reporter.run_cycle(Utc::now()).await.unwrap();
        let reported = sink.reports.lock().unwrap().len();
        assert_eq!(reporter.run_cycle(Utc::now()).await.unwrap().reported, 0);

        // The API drains the node (the provider was closed): the verifier's
        // next report is what lets the API retire it, so it must be sent
        // although the verdict and the rental are unchanged
        let mut draining = node.clone();
        draining.lifecycle = basilica_common::bourse::NodeLifecycle::Draining;
        p.apply_directory_snapshot(
            &snapshot(2, vec![draining], vec![]),
            Utc::now() + ChronoDuration::seconds(1),
        )
        .await
        .unwrap();
        let cycle = reporter
            .run_cycle(Utc::now() + ChronoDuration::seconds(2))
            .await
            .unwrap();
        assert_eq!(cycle.reported, 1);
        let reports = sink.reports.lock().unwrap();
        assert_eq!(reports.len(), reported + 1);
        assert!(!reports.last().unwrap().1.has_active_rental);
    }

    #[tokio::test]
    async fn the_closed_providers_nodes_report_idle_so_the_api_can_retire_them() {
        let (p, node, sink, reporter) = setup().await;
        sqlx::query("UPDATE nodes SET provider_status = 'closed'")
            .execute(p.pool())
            .await
            .unwrap();
        let retired = p.retire_idle_nodes(Utc::now()).await.unwrap();
        assert_eq!(retired.len(), 1);

        reporter.run_cycle(Utc::now()).await.unwrap();

        let (id, report) = sink.reports.lock().unwrap().last().unwrap().clone();
        assert_eq!(id, node.node_id);
        assert!(!report.has_active_rental);
    }

    #[tokio::test]
    async fn a_host_key_swap_between_read_and_write_does_not_leave_a_verified_row() {
        let (p, node, _sink, reporter) = setup().await;
        log(&p, &node, true, serde_json::json!({}), Utc::now()).await;
        gpus(&p, &node, 1).await;
        // The reconciler read the row before the swap
        let stale = p.node_state_rows().await.unwrap().remove(0);
        let mut swapped = node.clone();
        swapped.host_key_lines = vec!["ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAISwapped".to_string()];
        p.apply_directory_snapshot(
            &snapshot(2, vec![swapped], vec![]),
            Utc::now() + ChronoDuration::seconds(2),
        )
        .await
        .unwrap();

        let update = p
            .reconcile_node_state(&stale, Utc::now() + ChronoDuration::seconds(3))
            .await
            .unwrap();

        assert_eq!(update.state, VerificationState::Verifying);
        assert_eq!(state_of(&p, &node).await.0, "verifying");
        let _ = reporter;
    }

    #[tokio::test]
    async fn a_verifier_fault_keeps_the_state_and_reports_the_reason() {
        let (p, node, _sink, reporter) = setup().await;
        let t0 = Utc::now() - ChronoDuration::minutes(10);
        log(&p, &node, true, serde_json::json!({}), t0).await;
        gpus(&p, &node, 1).await;
        reporter.run_cycle(Utc::now()).await.unwrap();
        assert_eq!(
            state_of(&p, &node).await,
            ("verified".to_string(), Some("ok".to_string()))
        );

        log(
            &p,
            &node,
            false,
            serde_json::json!({"verifier_fault": true, "failure_reasons": []}),
            Utc::now() - ChronoDuration::minutes(1),
        )
        .await;
        reporter.run_cycle(Utc::now()).await.unwrap();

        assert_eq!(
            state_of(&p, &node).await,
            ("verified".to_string(), Some("verifier_fault".to_string()))
        );
    }

    async fn epoch_of(p: &SimplePersistence) -> DateTime<Utc> {
        p.node_state_rows().await.unwrap().remove(0).epoch.unwrap()
    }

    #[tokio::test]
    async fn a_run_that_began_before_a_host_key_swap_does_not_verify_the_new_identity() {
        let (p, node, _sink, reporter) = setup().await;
        let mut swapped = node.clone();
        swapped.host_key_lines = vec!["ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAISwapped".to_string()];
        let swap_at = Utc::now();
        p.apply_directory_snapshot(&snapshot(2, vec![swapped], vec![]), swap_at)
            .await
            .unwrap();
        let epoch = epoch_of(&p).await;
        gpus(&p, &node, 1).await;

        // Began before the swap, ended after it
        log_run(
            &p,
            &node,
            true,
            serde_json::json!({}),
            epoch - ChronoDuration::seconds(30),
            epoch + ChronoDuration::seconds(5),
        )
        .await;
        reporter
            .run_cycle(epoch + ChronoDuration::seconds(6))
            .await
            .unwrap();
        assert_eq!(state_of(&p, &node).await.0, "verifying");

        // Began after the swap
        log_run(
            &p,
            &node,
            true,
            serde_json::json!({}),
            epoch + ChronoDuration::seconds(10),
            epoch + ChronoDuration::seconds(20),
        )
        .await;
        reporter
            .run_cycle(epoch + ChronoDuration::seconds(21))
            .await
            .unwrap();
        assert_eq!(state_of(&p, &node).await.0, "verified");
    }

    #[tokio::test]
    async fn the_identity_epoch_has_millisecond_precision() {
        let (p, node, _sink, reporter) = setup().await;
        gpus(&p, &node, 1).await;
        let mut swapped = node.clone();
        swapped.host_key_lines = vec!["ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAISwapped".to_string()];
        // A swap applied 0.9 s into a second
        let swap_at = DateTime::parse_from_rfc3339("2030-01-01T12:00:00.900Z")
            .unwrap()
            .with_timezone(&Utc);
        p.apply_directory_snapshot(&snapshot(2, vec![swapped], vec![]), swap_at)
            .await
            .unwrap();
        assert_eq!(epoch_of(&p).await, swap_at);

        // A run that began at .3 of the same second predates the swap
        log_run(
            &p,
            &node,
            true,
            serde_json::json!({}),
            swap_at - ChronoDuration::milliseconds(600),
            swap_at + ChronoDuration::milliseconds(400),
        )
        .await;
        reporter
            .run_cycle(swap_at + ChronoDuration::seconds(1))
            .await
            .unwrap();
        assert_eq!(state_of(&p, &node).await.0, "verifying");
    }

    #[tokio::test]
    async fn a_verifier_fault_code_in_the_binary_output_does_not_keep_a_node_verified() {
        let (p, node, _sink, reporter) = setup().await;
        log(
            &p,
            &node,
            true,
            serde_json::json!({}),
            Utc::now() - ChronoDuration::minutes(10),
        )
        .await;
        gpus(&p, &node, 1).await;
        reporter.run_cycle(Utc::now()).await.unwrap();
        assert_eq!(state_of(&p, &node).await.0, "verified");

        log(
            &p,
            &node,
            false,
            serde_json::json!({"ssh_connection_successful": true, "failure_reasons": ["verifier_fault"]}),
            Utc::now() - ChronoDuration::minutes(1),
        )
        .await;
        reporter.run_cycle(Utc::now()).await.unwrap();

        assert_eq!(
            state_of(&p, &node).await,
            ("failed".to_string(), Some("veritas_failed".to_string()))
        );
    }

    #[tokio::test]
    async fn verifier_faults_do_not_lengthen_an_unreachable_nodes_backoff() {
        let (p, node, _sink, reporter) = setup().await;
        let t0 = Utc::now() - ChronoDuration::minutes(30);
        log(
            &p,
            &node,
            false,
            serde_json::json!({"ssh_connection_successful": false, "failure_reasons": ["ssh_connection_failed"]}),
            t0,
        )
        .await;
        for i in 1..=3 {
            log(
                &p,
                &node,
                false,
                serde_json::json!({"verifier_fault": true}),
                t0 + ChronoDuration::minutes(i),
            )
            .await;
        }
        // The last real verdict was unreachable; a fault after it keeps that state
        sqlx::query("UPDATE nodes SET verification_state = 'unreachable', verification_reason = 'ssh_unreachable'")
            .execute(p.pool())
            .await
            .unwrap();

        reporter.run_cycle(Utc::now()).await.unwrap();

        let failures: i64 = sqlx::query_scalar("SELECT consecutive_failures FROM nodes")
            .fetch_one(p.pool())
            .await
            .unwrap();
        assert_eq!(failures, 1);
    }

    #[tokio::test]
    async fn a_node_with_only_an_earlier_cas_line_is_behind_in_a_second_rotation() {
        let (p, node, _sink, _reporter) = setup().await;
        let reporter =
            NodeStateReporter::new(p.clone(), RecordingSink::new(), Duration::from_secs(30))
                .with_rotation_watch(ChronoDuration::hours(168), "SHA256:ca3");
        let now = Utc::now();
        gpus(&p, &node, 1).await;
        log(
            &p,
            &node,
            true,
            serde_json::json!({}),
            now - ChronoDuration::minutes(30),
        )
        .await;
        // The first rotation (away from ca1) finished for this node: it holds
        // the line of ca2. A second rotation (away from ca2) is now overdue.
        p.record_node_ca_line(&node.node_id.to_string(), "SHA256:ca2", now)
            .await
            .unwrap();
        p.start_ssh_ca_rotation("SHA256:ca2", now - ChronoDuration::hours(200))
            .await
            .unwrap();
        reporter.run_cycle(now).await.unwrap();
        assert_eq!(
            state_of(&p, &node).await,
            ("verified".to_string(), Some("rotation_pending".to_string()))
        );

        // Once the node holds the current CA's line the notice goes
        p.record_node_ca_line(&node.node_id.to_string(), "SHA256:ca3", now)
            .await
            .unwrap();
        reporter.run_cycle(now).await.unwrap();
        assert_eq!(
            state_of(&p, &node).await,
            ("verified".to_string(), Some("ok".to_string()))
        );
    }

    #[tokio::test]
    async fn rotation_pending_is_derived_and_returns_after_a_failure_clears() {
        let (p, node, _sink, _reporter) = setup().await;
        let reporter =
            NodeStateReporter::new(p.clone(), RecordingSink::new(), Duration::from_secs(30))
                .with_rotation_watch(ChronoDuration::hours(168), "SHA256:new");
        let now = Utc::now();
        p.start_ssh_ca_rotation("SHA256:old", now - ChronoDuration::hours(200))
            .await
            .unwrap();
        gpus(&p, &node, 1).await;
        log(
            &p,
            &node,
            true,
            serde_json::json!({}),
            now - ChronoDuration::minutes(30),
        )
        .await;
        reporter.run_cycle(now).await.unwrap();
        assert_eq!(
            state_of(&p, &node).await,
            ("verified".to_string(), Some("rotation_pending".to_string()))
        );

        // A failure replaces the notice...
        log(
            &p,
            &node,
            false,
            serde_json::json!({"ssh_connection_successful": true, "failure_reasons": ["docker_validation_failed"]}),
            now - ChronoDuration::minutes(20),
        )
        .await;
        reporter.run_cycle(now).await.unwrap();
        assert_eq!(
            state_of(&p, &node).await,
            ("failed".to_string(), Some("docker_failed".to_string()))
        );

        // ...and it returns when the node recovers without the new line
        log(
            &p,
            &node,
            true,
            serde_json::json!({}),
            now - ChronoDuration::minutes(10),
        )
        .await;
        reporter.run_cycle(now).await.unwrap();
        assert_eq!(
            state_of(&p, &node).await,
            ("verified".to_string(), Some("rotation_pending".to_string()))
        );

        // Installing the new CA's line clears it
        p.record_node_ca_line(&node.node_id.to_string(), "SHA256:new", now)
            .await
            .unwrap();
        reporter.run_cycle(now).await.unwrap();
        assert_eq!(
            state_of(&p, &node).await,
            ("verified".to_string(), Some("ok".to_string()))
        );
    }
}
