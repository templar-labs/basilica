use anyhow::Result;
use chrono::{DateTime, Duration, Utc};
use serde_json::json;
use std::sync::Arc;
use tracing::{debug, info, warn};

use crate::metrics::VerifierPrometheusMetrics;
use crate::persistence::entities::{MisbehaviourLog, MisbehaviourType};
use crate::persistence::SimplePersistence;

/// Ban manager for handling executor misbehaviour and ban status
pub struct BanManager {
    persistence: Arc<SimplePersistence>,
    metrics: Option<Arc<VerifierPrometheusMetrics>>,
}

impl BanManager {
    /// Create a new ban manager
    pub fn new(
        persistence: Arc<SimplePersistence>,
        metrics: Option<Arc<VerifierPrometheusMetrics>>,
    ) -> Self {
        Self {
            persistence,
            metrics,
        }
    }

    /// Log a misbehaviour for an executor
    ///
    /// This function:
    /// 1. Records the misbehaviour
    /// 2. Checks if a ban should be triggered
    pub async fn log_misbehaviour(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        type_of_misbehaviour: MisbehaviourType,
        details: &str,
    ) -> Result<()> {
        // Get node endpoint
        let endpoint = self
            .persistence
            .get_executor_endpoint(bourse_provider_id, node_id)
            .await?
            .unwrap_or_else(|| "unknown".to_string());

        // Create misbehaviour log
        let log = MisbehaviourLog::new(
            bourse_provider_id.to_string(),
            node_id.to_string(),
            endpoint,
            type_of_misbehaviour,
            details.to_string(),
        );

        // Insert the log into database
        self.persistence.insert_misbehaviour_log(&log).await?;

        info!(
            bourse_provider_id = %bourse_provider_id,
            node_id = node_id,
            misbehaviour_type = ?type_of_misbehaviour,
            "Misbehaviour logged for node"
        );

        // Check if ban should be triggered
        let should_ban = self
            .check_ban_trigger(bourse_provider_id, node_id)
            .await
            .unwrap_or(false);

        if should_ban {
            warn!(
                bourse_provider_id = %bourse_provider_id,
                node_id = node_id,
                "Node has triggered ban conditions"
            );
        }

        // Refresh ban metric after recording misbehaviour
        if let Err(err) = self
            .compute_current_ban(bourse_provider_id, node_id)
            .await
            .map(|_| ())
        {
            warn!(
                bourse_provider_id = %bourse_provider_id,
                node_id = node_id,
                error = %err,
                "Failed to refresh ban metric after logging misbehaviour"
            );
        }

        Ok(())
    }

    /// Check if a node is currently banned
    pub async fn is_executor_banned(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
    ) -> Result<bool> {
        let status = self
            .compute_current_ban(bourse_provider_id, node_id)
            .await?;

        if let (Some(ban_expiry), Some(ban_trigger)) = (&status.ban_expiry, &status.ban_trigger) {
            debug!(
                bourse_provider_id = %bourse_provider_id,
                node_id = node_id,
                ban_trigger = %ban_trigger,
                ban_expiry = %ban_expiry,
                offense_count = status.offense_count,
                "Node is currently banned"
            );
        }

        Ok(status.ban_expiry.is_some())
    }

    /// Get ban expiry time for a node
    pub async fn get_ban_expiry(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
    ) -> Result<Option<DateTime<Utc>>> {
        let status = self
            .compute_current_ban(bourse_provider_id, node_id)
            .await?;
        Ok(status.ban_expiry)
    }

    async fn compute_current_ban(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
    ) -> Result<BanComputation> {
        let logs = self
            .get_recent_misbehaviours(bourse_provider_id, node_id, Duration::days(7))
            .await?;

        let offense_count = logs.len();

        if offense_count == 0 {
            self.record_ban_metric(bourse_provider_id, node_id, None);
            return Ok(BanComputation {
                ban_expiry: None,
                ban_trigger: None,
                offense_count,
            });
        }

        let ban_trigger = self.find_ban_trigger_timestamp(&logs);

        let ban_expiry = ban_trigger.and_then(|trigger_time| {
            let ban_duration = self.calculate_ban_duration(offense_count);
            let expiry = trigger_time + ban_duration;

            if Utc::now() < expiry {
                Some(expiry)
            } else {
                None
            }
        });

        self.record_ban_metric(bourse_provider_id, node_id, ban_expiry);

        Ok(BanComputation {
            ban_expiry,
            ban_trigger,
            offense_count,
        })
    }

    fn record_ban_metric(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        ban_expiry: Option<DateTime<Utc>>,
    ) {
        if let Some(metrics) = &self.metrics {
            metrics.record_node_ban_till(node_id, bourse_provider_id, ban_expiry);
        }
    }

    /// Check if ban should be triggered based on recent misbehaviours
    async fn check_ban_trigger(&self, bourse_provider_id: &str, node_id: &str) -> Result<bool> {
        let logs = self
            .persistence
            .get_misbehaviour_logs(bourse_provider_id, node_id, Duration::days(1))
            .await?;

        // Trigger ban if 3 or more misbehaviours within 1 day
        Ok(logs.len() >= 3)
    }

    /// Get recent misbehaviours within a time window
    async fn get_recent_misbehaviours(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        window: Duration,
    ) -> Result<Vec<MisbehaviourLog>> {
        self.persistence
            .get_misbehaviour_logs(bourse_provider_id, node_id, window)
            .await
    }

    /// Find the latest timestamp where a ban was triggered
    ///
    /// A ban is triggered when there are 3+ misbehaviours within any 1-day sliding window.
    /// Returns the timestamp of the later misbehaviour that triggered the ban.
    fn find_ban_trigger_timestamp(&self, logs: &[MisbehaviourLog]) -> Option<DateTime<Utc>> {
        if logs.len() < 3 {
            return None;
        }

        // Sort logs by timestamp (oldest to newest)
        let mut sorted_logs: Vec<&MisbehaviourLog> = logs.iter().collect();
        sorted_logs.sort_by_key(|log| log.recorded_at);

        let mut latest_trigger: Option<DateTime<Utc>> = None;

        // Check each log as a potential trigger point
        for i in 2..sorted_logs.len() {
            let current_log = sorted_logs[i];
            let one_day_before = current_log.recorded_at - Duration::days(1);

            // Count how many logs fall within the 1-day window before this log
            let failures_in_window = sorted_logs
                .iter()
                .filter(|log| {
                    log.recorded_at >= one_day_before && log.recorded_at <= current_log.recorded_at
                })
                .count();

            // If this timestamp triggers a ban (3+ failures in window), update latest trigger
            if failures_in_window >= 3 {
                latest_trigger = Some(current_log.recorded_at);
            }
        }

        latest_trigger
    }

    /// Calculate ban duration based on offense count within 7 days
    ///
    /// Ban duration progression:
    /// - 1st offense: 1 hour
    /// - 2nd offense: 2 hours
    /// - 3rd offense: 4 hours
    /// - 4th offense: 8 hours
    /// - 5th+ offense: 24 hours (max)
    fn calculate_ban_duration(&self, offense_count: usize) -> Duration {
        match offense_count {
            0 => Duration::hours(0),
            1 => Duration::hours(1),
            2 => Duration::hours(2),
            3 => Duration::hours(4),
            4 => Duration::hours(8),
            _ => Duration::hours(24), // Max ban duration
        }
    }

    /// Create a JSON string with rental failure details
    pub fn create_rental_failure_details(
        rental_id: &str,
        executor_id: &str,
        error: &str,
        ssh_details: Option<&str>,
    ) -> String {
        json!({
            "rental_id": rental_id,
            "executor_id": executor_id,
            "error": error,
            "ssh_details": ssh_details,
            "timestamp": Utc::now().to_rfc3339(),
        })
        .to_string()
    }

    /// Create a JSON string with health check failure details
    pub fn create_health_failure_details(
        rental_id: &str,
        executor_id: &str,
        container_id: &str,
        error: &str,
    ) -> String {
        json!({
            "rental_id": rental_id,
            "executor_id": executor_id,
            "container_id": container_id,
            "error": error,
            "timestamp": Utc::now().to_rfc3339(),
        })
        .to_string()
    }

    /// Create a JSON string for deployment failure details
    pub fn create_deployment_failure_details(error_message: &str) -> String {
        json!({
            "reason": "deployment_failed",
            "error": error_message,
            "timestamp": Utc::now().to_rfc3339(),
        })
        .to_string()
    }

    /// Create a JSON string for rejection details
    pub fn create_rejection_details(rejection_reason: &str) -> String {
        json!({
            "reason": "rental_rejected",
            "rejection_reason": rejection_reason,
            "timestamp": Utc::now().to_rfc3339(),
        })
        .to_string()
    }

    /// Create a JSON string for health check failure details
    pub fn create_health_check_failure_details(
        container_id: &str,
        rental_state: &str,
        error_message: &str,
    ) -> String {
        json!({
            "reason": "health_check_failed",
            "container_id": container_id,
            "rental_state": rental_state,
            "error": error_message,
            "timestamp": Utc::now().to_rfc3339(),
        })
        .to_string()
    }
}

struct BanComputation {
    ban_expiry: Option<DateTime<Utc>>,
    ban_trigger: Option<DateTime<Utc>>,
    offense_count: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::entities::{MisbehaviourLog, MisbehaviourType};
    use chrono::{Duration, Utc};

    fn create_test_log(
        bourse_provider_id: &str,
        node_id: &str,
        recorded_at: DateTime<Utc>,
    ) -> MisbehaviourLog {
        let now = Utc::now();
        MisbehaviourLog {
            bourse_provider_id: bourse_provider_id.to_string(),
            node_id: node_id.to_string(),
            endpoint_executor: "test-endpoint".to_string(),
            type_of_misbehaviour: MisbehaviourType::DeploymentFailed,
            details: "test details".to_string(),
            recorded_at,
            created_at: now,
            updated_at: now,
        }
    }

    // Helper function to test ban trigger logic without needing persistence
    fn test_find_ban_trigger(logs: &[MisbehaviourLog]) -> Option<DateTime<Utc>> {
        if logs.len() < 3 {
            return None;
        }

        let mut sorted_logs: Vec<&MisbehaviourLog> = logs.iter().collect();
        sorted_logs.sort_by_key(|log| log.recorded_at);

        let mut latest_trigger: Option<DateTime<Utc>> = None;

        for i in 2..sorted_logs.len() {
            let current_log = sorted_logs[i];
            let one_day_before = current_log.recorded_at - Duration::days(1);

            let failures_in_window = sorted_logs
                .iter()
                .filter(|log| {
                    log.recorded_at >= one_day_before && log.recorded_at <= current_log.recorded_at
                })
                .count();

            if failures_in_window >= 3 {
                latest_trigger = Some(current_log.recorded_at);
            }
        }

        latest_trigger
    }

    // Helper function to test ban duration calculation
    fn test_calculate_duration(offense_count: usize) -> Duration {
        match offense_count {
            0 => Duration::hours(0),
            1 => Duration::hours(1),
            2 => Duration::hours(2),
            3 => Duration::hours(4),
            4 => Duration::hours(8),
            _ => Duration::hours(24), // Max ban duration
        }
    }

    #[test]
    fn test_find_ban_trigger_no_logs() {
        let logs = vec![];
        assert_eq!(test_find_ban_trigger(&logs), None);
    }

    #[test]
    fn test_find_ban_trigger_single_log() {
        let now = Utc::now();
        let logs = vec![create_test_log("provider-1", "node1", now)];
        assert_eq!(test_find_ban_trigger(&logs), None);
    }

    #[test]
    fn test_find_ban_trigger_two_logs_within_day() {
        let now = Utc::now();
        let logs = vec![
            create_test_log("provider-1", "node1", now - Duration::hours(6)),
            create_test_log("provider-1", "node1", now),
        ];
        // Should NOT trigger ban — need 3+ within 1 day
        assert_eq!(test_find_ban_trigger(&logs), None);
    }

    #[test]
    fn test_find_ban_trigger_three_logs_within_day() {
        let now = Utc::now();
        let logs = vec![
            create_test_log("provider-1", "node1", now - Duration::hours(12)),
            create_test_log("provider-1", "node1", now - Duration::hours(6)),
            create_test_log("provider-1", "node1", now),
        ];
        // Should trigger ban at the third log timestamp
        assert_eq!(test_find_ban_trigger(&logs), Some(now));
    }

    #[test]
    fn test_find_ban_trigger_three_logs_outside_day() {
        let now = Utc::now();
        let logs = vec![
            create_test_log("provider-1", "node1", now - Duration::days(3)),
            create_test_log("provider-1", "node1", now - Duration::days(2)),
            create_test_log("provider-1", "node1", now),
        ];
        // Should not trigger ban as only 1 log in the 1-day window ending at `now`
        assert_eq!(test_find_ban_trigger(&logs), None);
    }

    #[test]
    fn test_find_ban_trigger_multiple_triggers() {
        let now = Utc::now();
        let logs = vec![
            create_test_log("provider-1", "node1", now - Duration::hours(20)),
            create_test_log("provider-1", "node1", now - Duration::hours(10)),
            create_test_log("provider-1", "node1", now - Duration::hours(5)),
            create_test_log("provider-1", "node1", now - Duration::hours(1)),
        ];
        // Should return the latest trigger (now - 1 hour)
        assert_eq!(test_find_ban_trigger(&logs), Some(now - Duration::hours(1)));
    }

    #[test]
    fn test_find_ban_trigger_sliding_window() {
        let now = Utc::now();
        // Four logs spread across time; last three within 1 day
        let logs = vec![
            create_test_log("provider-1", "node1", now - Duration::days(2)),
            create_test_log("provider-1", "node1", now - Duration::hours(20)),
            create_test_log("provider-1", "node1", now - Duration::hours(10)),
            create_test_log("provider-1", "node1", now),
        ];
        // The last three logs form a trigger (all within 1 day)
        assert_eq!(test_find_ban_trigger(&logs), Some(now));
    }

    #[test]
    fn test_calculate_ban_duration_progression() {
        assert_eq!(test_calculate_duration(0), Duration::hours(0));
        assert_eq!(test_calculate_duration(1), Duration::hours(1));
        assert_eq!(test_calculate_duration(2), Duration::hours(2));
        assert_eq!(test_calculate_duration(3), Duration::hours(4));
        assert_eq!(test_calculate_duration(4), Duration::hours(8));
        assert_eq!(test_calculate_duration(5), Duration::hours(24));
        assert_eq!(test_calculate_duration(10), Duration::hours(24)); // Max
    }

    #[tokio::test]
    async fn test_ban_persists_after_day_window() {
        // This test verifies the ban persists even after the 1-day window
        // no longer contains 3 failures.

        use crate::persistence::SimplePersistence;
        use std::sync::Arc;

        // Create in-memory database for testing
        let persistence = Arc::new(SimplePersistence::new(":memory:").await.unwrap());
        persistence.run_migrations().await.unwrap();

        let ban_manager = BanManager::new(persistence.clone(), None);
        let bourse_provider_id = "provider-1";
        let node_id = "node1";

        // Insert three misbehaviours within 1 day (triggers ban)
        let now = Utc::now();
        let log1 = MisbehaviourLog {
            bourse_provider_id: bourse_provider_id.to_string(),
            node_id: node_id.to_string(),
            endpoint_executor: "endpoint1".to_string(),
            type_of_misbehaviour: MisbehaviourType::DeploymentFailed,
            details: "failure 1".to_string(),
            recorded_at: now - Duration::hours(20),
            created_at: now,
            updated_at: now,
        };
        let log2 = MisbehaviourLog {
            bourse_provider_id: bourse_provider_id.to_string(),
            node_id: node_id.to_string(),
            endpoint_executor: "endpoint1".to_string(),
            type_of_misbehaviour: MisbehaviourType::DeploymentFailed,
            details: "failure 2".to_string(),
            recorded_at: now - Duration::hours(10),
            created_at: now,
            updated_at: now,
        };
        let log3 = MisbehaviourLog {
            bourse_provider_id: bourse_provider_id.to_string(),
            node_id: node_id.to_string(),
            endpoint_executor: "endpoint1".to_string(),
            type_of_misbehaviour: MisbehaviourType::DeploymentFailed,
            details: "failure 3".to_string(),
            recorded_at: now - Duration::hours(2),
            created_at: now,
            updated_at: now,
        };

        persistence.insert_misbehaviour_log(&log1).await.unwrap();
        persistence.insert_misbehaviour_log(&log2).await.unwrap();
        persistence.insert_misbehaviour_log(&log3).await.unwrap();

        // Since we have 3 offenses, ban duration is 4 hours
        // Ban was triggered at log3.recorded_at (2 hours ago)
        // Ban should expire at log3.recorded_at + 4 hours = now + 2 hours
        // Ban should still be active

        let is_banned = ban_manager
            .is_executor_banned(bourse_provider_id, node_id)
            .await
            .unwrap();

        assert!(
            is_banned,
            "Node should still be banned (ban duration is 4 hours, only 2 hours elapsed)"
        );

        // Check ban expiry is correct
        let ban_expiry = ban_manager
            .get_ban_expiry(bourse_provider_id, node_id)
            .await
            .unwrap();
        assert!(ban_expiry.is_some(), "Ban expiry should be set");

        let expected_expiry = log3.recorded_at + Duration::hours(4);
        let actual_expiry = ban_expiry.unwrap();

        // Allow small time difference for test execution
        let diff = (expected_expiry - actual_expiry).num_seconds().abs();
        assert!(
            diff < 5,
            "Ban expiry should be approximately 4 hours from trigger time"
        );
    }

    #[tokio::test]
    async fn test_ban_expires_after_duration() {
        use crate::persistence::SimplePersistence;
        use std::sync::Arc;

        let persistence = Arc::new(SimplePersistence::new(":memory:").await.unwrap());
        persistence.run_migrations().await.unwrap();

        let ban_manager = BanManager::new(persistence.clone(), None);
        let bourse_provider_id = "provider-1";
        let node_id = "node1";

        // Insert three old misbehaviours that should have expired
        let now = Utc::now();
        let log1 = MisbehaviourLog {
            bourse_provider_id: bourse_provider_id.to_string(),
            node_id: node_id.to_string(),
            endpoint_executor: "endpoint1".to_string(),
            type_of_misbehaviour: MisbehaviourType::DeploymentFailed,
            details: "failure 1".to_string(),
            recorded_at: now - Duration::hours(6),
            created_at: now,
            updated_at: now,
        };
        let log2 = MisbehaviourLog {
            bourse_provider_id: bourse_provider_id.to_string(),
            node_id: node_id.to_string(),
            endpoint_executor: "endpoint1".to_string(),
            type_of_misbehaviour: MisbehaviourType::DeploymentFailed,
            details: "failure 2".to_string(),
            recorded_at: now - Duration::hours(5) + Duration::minutes(30),
            created_at: now,
            updated_at: now,
        };
        let log3 = MisbehaviourLog {
            bourse_provider_id: bourse_provider_id.to_string(),
            node_id: node_id.to_string(),
            endpoint_executor: "endpoint1".to_string(),
            type_of_misbehaviour: MisbehaviourType::DeploymentFailed,
            details: "failure 3".to_string(),
            recorded_at: now - Duration::hours(5),
            created_at: now,
            updated_at: now,
        };

        persistence.insert_misbehaviour_log(&log1).await.unwrap();
        persistence.insert_misbehaviour_log(&log2).await.unwrap();
        persistence.insert_misbehaviour_log(&log3).await.unwrap();

        // Ban duration for 3 offenses is 4 hours
        // Ban was triggered 5 hours ago, so it should have expired

        let is_banned = ban_manager
            .is_executor_banned(bourse_provider_id, node_id)
            .await
            .unwrap();
        assert!(!is_banned, "Ban should have expired after 4 hours");

        let ban_expiry = ban_manager
            .get_ban_expiry(bourse_provider_id, node_id)
            .await
            .unwrap();
        assert!(
            ban_expiry.is_none(),
            "No ban expiry should be returned for expired ban"
        );
    }

    #[tokio::test]
    async fn test_progressive_ban_durations() {
        use crate::persistence::SimplePersistence;
        use std::sync::Arc;

        let persistence = Arc::new(SimplePersistence::new(":memory:").await.unwrap());
        persistence.run_migrations().await.unwrap();

        let ban_manager = BanManager::new(persistence.clone(), None);
        let bourse_provider_id = "provider-1";
        let node_id = "node1";

        // Insert 5 misbehaviours over 7 days, but no 3 in a single 1-day window yet
        let now = Utc::now();
        let logs = vec![
            create_test_log(bourse_provider_id, node_id, now - Duration::days(6)),
            create_test_log(bourse_provider_id, node_id, now - Duration::days(5)),
            create_test_log(bourse_provider_id, node_id, now - Duration::days(3)),
            create_test_log(bourse_provider_id, node_id, now - Duration::days(2)),
            // Recent log, but only 1 within the last day
            create_test_log(bourse_provider_id, node_id, now - Duration::minutes(30)),
        ];

        for log in &logs {
            persistence.insert_misbehaviour_log(log).await.unwrap();
        }

        // With 5 offenses but none forming 3-in-1-day, should not be banned
        let is_banned = ban_manager
            .is_executor_banned(bourse_provider_id, node_id)
            .await
            .unwrap();
        assert!(!is_banned, "Should not be banned as no 3-in-1-day trigger");

        // Add two more logs within 1 day to trigger ban (3 in last day)
        let trigger_log1 =
            create_test_log(bourse_provider_id, node_id, now - Duration::minutes(10));
        let trigger_log2 = create_test_log(bourse_provider_id, node_id, now);
        persistence
            .insert_misbehaviour_log(&trigger_log1)
            .await
            .unwrap();
        persistence
            .insert_misbehaviour_log(&trigger_log2)
            .await
            .unwrap();

        let is_banned = ban_manager
            .is_executor_banned(bourse_provider_id, node_id)
            .await
            .unwrap();
        assert!(
            is_banned,
            "Should be banned with 7 offenses and recent trigger"
        );

        let ban_expiry = ban_manager
            .get_ban_expiry(bourse_provider_id, node_id)
            .await
            .unwrap();
        assert!(ban_expiry.is_some());

        // With 7 offenses, duration should be 24 hours (max)
        let expected_expiry = now + Duration::hours(24);
        let actual_expiry = ban_expiry.unwrap();
        let diff = (expected_expiry - actual_expiry).num_seconds().abs();
        assert!(diff < 5, "Ban should be 24 hours for 7 offenses");
    }
    // Bans survive retire-and-re-add: misbehaviour is keyed by provider as well
    // as node, and a re-added machine (same provider, same address) inherits it

    async fn ban_fixture() -> (
        std::sync::Arc<crate::persistence::SimplePersistence>,
        BanManager,
    ) {
        let persistence = std::sync::Arc::new(
            crate::persistence::SimplePersistence::for_testing()
                .await
                .unwrap(),
        );
        let manager = BanManager::new(persistence.clone(), None);
        (persistence, manager)
    }

    async fn add_node(
        persistence: &crate::persistence::SimplePersistence,
        provider: &str,
        node_id: &str,
        ip: &str,
        lifecycle: &str,
    ) {
        crate::persistence::test_support::TestNode::new(provider, node_id)
            .ip(ip)
            .lifecycle(lifecycle)
            .insert(persistence)
            .await
            .unwrap();
    }

    async fn offend(manager: &BanManager, provider: &str, node_id: &str, times: usize) {
        for _ in 0..times {
            manager
                .log_misbehaviour(provider, node_id, MisbehaviourType::HaltedRental, "{}")
                .await
                .unwrap();
            // recorded_at is the primary key's last column: keep rows distinct
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }

    #[tokio::test]
    async fn a_ban_survives_retiring_and_re_adding_the_node() {
        let (persistence, manager) = ban_fixture().await;
        add_node(
            &persistence,
            "provider-a",
            "node-old",
            "203.0.113.1",
            "active",
        )
        .await;
        offend(&manager, "provider-a", "node-old", 3).await;
        assert!(manager
            .is_executor_banned("provider-a", "node-old")
            .await
            .unwrap());

        // The provider retires the node and re-adds the same machine
        sqlx::query("UPDATE nodes SET lifecycle = 'retired' WHERE node_id = 'node-old'")
            .execute(persistence.pool())
            .await
            .unwrap();
        add_node(
            &persistence,
            "provider-a",
            "node-new",
            "203.0.113.1",
            "active",
        )
        .await;

        assert!(manager
            .is_executor_banned("provider-a", "node-new")
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn a_ban_survives_re_adding_the_machine_at_a_new_address() {
        let (persistence, manager) = ban_fixture().await;
        add_node(
            &persistence,
            "provider-a",
            "node-old",
            "203.0.113.1",
            "active",
        )
        .await;
        add_node(
            &persistence,
            "provider-a",
            "node-unrelated",
            "203.0.113.7",
            "active",
        )
        .await;
        sqlx::query(
            "UPDATE nodes SET host_key_lines = 'ssh-ed25519 AAAAMachineKey old-comment'
             WHERE node_id = 'node-old'",
        )
        .execute(persistence.pool())
        .await
        .unwrap();
        sqlx::query(
            "UPDATE nodes SET host_key_lines = 'ssh-ed25519 AAAAOtherKey x'
             WHERE node_id = 'node-unrelated'",
        )
        .execute(persistence.pool())
        .await
        .unwrap();
        offend(&manager, "provider-a", "node-old", 3).await;

        sqlx::query("UPDATE nodes SET lifecycle = 'retired' WHERE node_id = 'node-old'")
            .execute(persistence.pool())
            .await
            .unwrap();
        // Same host key, new IP and port, a different key comment
        crate::persistence::test_support::TestNode::new("provider-a", "node-new")
            .ip("198.51.100.77")
            .port(2222)
            .insert(&persistence)
            .await
            .unwrap();
        sqlx::query(
            "UPDATE nodes SET host_key_lines = 'ssh-rsa AAAAOther y\nssh-ed25519 AAAAMachineKey new-comment'
             WHERE node_id = 'node-new'",
        )
        .execute(persistence.pool())
        .await
        .unwrap();

        assert!(manager
            .is_executor_banned("provider-a", "node-new")
            .await
            .unwrap());
        assert!(!manager
            .is_executor_banned("provider-a", "node-unrelated")
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn a_ban_does_not_spread_to_other_machines_or_other_providers() {
        let (persistence, manager) = ban_fixture().await;
        add_node(
            &persistence,
            "provider-a",
            "node-bad",
            "203.0.113.1",
            "active",
        )
        .await;
        add_node(
            &persistence,
            "provider-a",
            "node-other",
            "203.0.113.2",
            "active",
        )
        .await;
        add_node(
            &persistence,
            "provider-b",
            "node-other-provider",
            "203.0.113.9",
            "active",
        )
        .await;
        offend(&manager, "provider-a", "node-bad", 3).await;

        assert!(manager
            .is_executor_banned("provider-a", "node-bad")
            .await
            .unwrap());
        assert!(!manager
            .is_executor_banned("provider-a", "node-other")
            .await
            .unwrap());
        // Another provider's node is another provider's record
        assert!(!manager
            .is_executor_banned("provider-b", "node-other-provider")
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn a_ban_survives_re_adding_the_same_gpus_with_new_keys_ip_and_port() {
        let (persistence, manager) = ban_fixture().await;
        add_node(
            &persistence,
            "provider-a",
            "node-old",
            "203.0.113.1",
            "active",
        )
        .await;
        add_node(
            &persistence,
            "provider-a",
            "node-unrelated",
            "203.0.113.7",
            "active",
        )
        .await;
        for (node, gpu) in [
            ("node-old", "GPU-1"),
            ("node-old", "GPU-2"),
            ("node-unrelated", "GPU-9"),
        ] {
            sqlx::query(
                "INSERT INTO gpu_uuid_history (gpu_uuid, node_id, bourse_provider_id, first_seen_at, last_seen_at)
                 VALUES (?, ?, 'provider-a', '2026-01-01T00:00:00.000Z', '2026-01-01T00:00:00.000Z')",
            )
            .bind(gpu)
            .bind(node)
            .execute(persistence.pool())
            .await
            .unwrap();
        }
        offend(&manager, "provider-a", "node-old", 3).await;
        sqlx::query("UPDATE nodes SET lifecycle = 'retired' WHERE node_id = 'node-old'")
            .execute(persistence.pool())
            .await
            .unwrap();

        // New IP, new port, regenerated host keys, same hardware
        crate::persistence::test_support::TestNode::new("provider-a", "node-new")
            .ip("198.51.100.77")
            .port(2222)
            .insert(&persistence)
            .await
            .unwrap();
        sqlx::query(
            "UPDATE nodes SET host_key_lines = 'ssh-ed25519 AAAABrandNewKey fresh'
             WHERE node_id = 'node-new'",
        )
        .execute(persistence.pool())
        .await
        .unwrap();
        // Before it reports any GPU the node has nothing in common
        assert!(!manager
            .is_executor_banned("provider-a", "node-new")
            .await
            .unwrap());
        sqlx::query(
            "INSERT INTO gpu_uuid_history (gpu_uuid, node_id, bourse_provider_id, first_seen_at, last_seen_at)
             VALUES ('GPU-1', 'node-new', 'provider-a', '2026-02-01T00:00:00.000Z', '2026-02-01T00:00:00.000Z')",
        )
        .execute(persistence.pool())
        .await
        .unwrap();

        assert!(manager
            .is_executor_banned("provider-a", "node-new")
            .await
            .unwrap());
        assert!(!manager
            .is_executor_banned("provider-a", "node-unrelated")
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn a_ban_survives_re_adding_the_same_ip_on_another_port() {
        let (persistence, manager) = ban_fixture().await;
        add_node(
            &persistence,
            "provider-a",
            "node-old",
            "203.0.113.1",
            "active",
        )
        .await;
        offend(&manager, "provider-a", "node-old", 3).await;
        sqlx::query("UPDATE nodes SET lifecycle = 'retired' WHERE node_id = 'node-old'")
            .execute(persistence.pool())
            .await
            .unwrap();
        crate::persistence::test_support::TestNode::new("provider-a", "node-new")
            .ip("203.0.113.1")
            .port(2200)
            .insert(&persistence)
            .await
            .unwrap();
        assert!(manager
            .is_executor_banned("provider-a", "node-new")
            .await
            .unwrap());
    }
}
