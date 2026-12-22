//! Container monitoring and log streaming
//!
//! This module provides health monitoring and log streaming capabilities
//! for deployed containers.

use anyhow::{Context, Result};
use chrono::Utc;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::mpsc;
use tokio::time::{interval, Duration};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

use super::container_client::ContainerClient;
use super::types::{LogEntry, RentalInfo, RentalState};
use crate::ban_system::BanManager;
use crate::incentive::slashing::{classify_terminal_rental_loss, RentalLossClassification};
use crate::metrics::VerifierPrometheusMetrics;
use crate::persistence::availability_log::{AvailabilityEventRequest, AvailabilitySource};
use crate::persistence::incentive_state::SlashEventRequest;
use crate::persistence::{SimplePersistence, VerifierPersistence};
use crate::ssh::{CredentialsError, NodeSshCredentials};

/// Database-driven health monitor for containers
#[derive(Clone)]
pub struct DatabaseHealthMonitor {
    /// Persistence layer for database operations
    persistence: Arc<SimplePersistence>,
    /// Per-node SSH credentials
    node_credentials: Arc<NodeSshCredentials>,
    /// Metrics for tracking rental status (required)
    metrics: Arc<VerifierPrometheusMetrics>,
    /// Ban manager for logging misbehaviours
    ban_manager: Arc<BanManager>,
    /// Health check configuration
    config: HealthCheckConfig,
    /// Consecutive failure counts per rental_id
    failure_counts: Arc<tokio::sync::Mutex<HashMap<String, u32>>>,
    /// Cancellation token for the monitoring loop
    cancellation_token: CancellationToken,
}

/// Health check configuration
#[derive(Debug, Clone)]
pub struct HealthCheckConfig {
    /// Health check interval
    pub check_interval: Duration,
    /// Timeout for health check commands
    pub check_timeout: Duration,
    /// Number of consecutive failures before killing the rental
    pub max_consecutive_failures: u32,
}

impl Default for HealthCheckConfig {
    fn default() -> Self {
        Self {
            check_interval: Duration::from_secs(30),
            check_timeout: Duration::from_secs(10),
            max_consecutive_failures: 3,
        }
    }
}

impl DatabaseHealthMonitor {
    /// Create a new database-driven health monitor
    pub fn new(
        persistence: Arc<SimplePersistence>,
        node_credentials: Arc<NodeSshCredentials>,
        metrics: Arc<VerifierPrometheusMetrics>,
        ban_manager: Arc<BanManager>,
    ) -> Self {
        Self {
            persistence,
            node_credentials,
            metrics,
            ban_manager,
            config: HealthCheckConfig::default(),
            failure_counts: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            cancellation_token: CancellationToken::new(),
        }
    }

    /// Create with custom configuration
    pub fn with_config(
        persistence: Arc<SimplePersistence>,
        node_credentials: Arc<NodeSshCredentials>,
        metrics: Arc<VerifierPrometheusMetrics>,
        ban_manager: Arc<BanManager>,
        config: HealthCheckConfig,
    ) -> Self {
        Self {
            persistence,
            node_credentials,
            metrics,
            ban_manager,
            config,
            failure_counts: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            cancellation_token: CancellationToken::new(),
        }
    }

    /// Start the monitoring loop
    pub fn start_monitoring_loop(&self) {
        let monitor = self.clone();
        tokio::spawn(async move {
            monitor.monitoring_loop().await;
        });
    }

    /// Stop the monitoring loop
    pub fn stop(&self) {
        self.cancellation_token.cancel();
    }

    /// Main monitoring loop
    async fn monitoring_loop(&self) {
        let mut check_interval = interval(self.config.check_interval);
        info!("Database health monitor started");

        loop {
            tokio::select! {
                _ = self.cancellation_token.cancelled() => {
                    info!("Database health monitor stopped");
                    break;
                }
                _ = check_interval.tick() => {
                    if let Err(e) = self.check_all_rentals().await {
                        error!("Error checking rental health: {}", e);
                    }
                }
            }
        }
    }

    /// Check health status of all non-terminal rentals
    async fn check_all_rentals(&self) -> Result<()> {
        // Query all rentals that are not in terminal states
        let rentals = self
            .persistence
            .query_non_terminated_rentals()
            .await
            .context("Failed to query non-terminal rentals")?;

        debug!("Checking health for {} rentals", rentals.len());

        let active_ids: HashSet<&str> = rentals.iter().map(|r| r.rental_id.as_str()).collect();

        // TODO: this can be done in parallel
        for rental in &rentals {
            if let Err(e) = self.check_rental_health(rental).await {
                error!(
                    "Failed to check health for rental {}: {}",
                    rental.rental_id, e
                );
                // Continue checking other rentals even if one fails
            }
        }

        // Clean up failure counters for rentals that are no longer active
        let mut counts = self.failure_counts.lock().await;
        counts.retain(|id, _| active_ids.contains(id.as_str()));

        Ok(())
    }

    /// A stopped issuance is a failed health check without misbehaviour
    fn credentials_outcome(result: std::result::Result<(), CredentialsError>) -> HealthOutcome {
        match result {
            Ok(()) => HealthOutcome::Healthy,
            Err(error) => HealthOutcome::Failed {
                reason: error.to_string(),
                misbehaviour: None,
            },
        }
    }

    /// Classify health check outcome
    fn classify_health_outcome(
        health_result: std::result::Result<Result<bool>, tokio::time::error::Elapsed>,
    ) -> HealthOutcome {
        match health_result {
            Err(_) => HealthOutcome::Failed {
                reason: "Health check timeout".to_string(),
                misbehaviour: Some(MisbehaviourKind::Interrupted),
            },
            Ok(Err(e)) => HealthOutcome::Failed {
                reason: e.to_string(),
                misbehaviour: Some(MisbehaviourKind::Interrupted),
            },
            Ok(Ok(true)) => HealthOutcome::Healthy,
            Ok(Ok(false)) => HealthOutcome::Failed {
                reason: "Container unhealthy".to_string(),
                misbehaviour: Some(MisbehaviourKind::Halted),
            },
        }
    }

    /// Check health of a single rental
    async fn check_rental_health(&self, rental: &RentalInfo) -> Result<()> {
        debug!("Checking health for rental {}", rental.rental_id);

        // Connect with the node's own credentials. Only a stopped issuance is a
        // failed health check (non-slashable, no misbehaviour, no ban), so the
        // three-strikes rule can still end the rental. Any other credentials
        // error is the verifier's fault: logged, never a strike.
        let outcome = match super::container_client_for_node(
            &self.node_credentials,
            &rental.node_id,
        )
        .await
        {
            Ok(container_client) => {
                let health_result = tokio::time::timeout(
                    self.config.check_timeout,
                    Self::perform_health_check(&container_client, &rental.container_id),
                )
                .await;
                Self::classify_health_outcome(health_result)
            }
            Err(error @ CredentialsError::IssuanceStopped { .. }) => {
                Self::credentials_outcome(Err(error))
            }
            Err(CredentialsError::Fault(error)) => {
                error!(
                    rental_id = %rental.rental_id,
                    node_id = %rental.node_id,
                    reason = "verifier_fault",
                    error = %error,
                    "Verifier fault obtaining SSH credentials for a health check; no strike counted"
                );
                return Ok(());
            }
        };

        // On healthy check, reset failure counter and return early
        let (reason, misbehaviour) = match outcome {
            HealthOutcome::Healthy => {
                debug!("Rental {} is healthy", rental.rental_id);
                let mut counts = self.failure_counts.lock().await;
                counts.remove(&rental.rental_id);
                return Ok(());
            }
            HealthOutcome::Failed {
                reason,
                misbehaviour,
            } => (reason, misbehaviour),
        };

        // Increment consecutive failure counter
        let max = self.config.max_consecutive_failures;
        let count = {
            let mut counts = self.failure_counts.lock().await;
            let entry = counts.entry(rental.rental_id.clone()).or_insert(0);
            *entry += 1;
            *entry
        };

        // Below threshold — warn and return without state change
        if count < max {
            warn!(
                "Health check failure {}/{} for rental {} (state: {:?}): {}",
                count, max, rental.rental_id, rental.state, reason
            );
            return Ok(());
        }

        // Threshold reached — proceed with state transition
        error!(
            "Health check failure {}/{} for rental {} in state {:?}: {} — terminating rental",
            count, max, rental.rental_id, rental.state, reason
        );

        // Clean up counter
        {
            let mut counts = self.failure_counts.lock().await;
            counts.remove(&rental.rental_id);
        }

        let observed_at = Utc::now();

        self.persistence
            .record_availability_event(AvailabilityEventRequest {
                bourse_provider_id: rental.bourse_provider_id.clone(),
                node_id: rental.node_id.clone(),
                is_available: false,
                is_rented: Some(true),
                is_validated: false,
                source: AvailabilitySource::RentalHealthFailure,
                source_metadata: Some(reason.clone()),
                observed_at,
            })
            .await;

        let slash_classification = match misbehaviour {
            Some(kind) => {
                classify_terminal_rental_loss(&reason, matches!(kind, MisbehaviourKind::Halted))
            }
            None => RentalLossClassification::NonSlashable {
                reason: reason.clone(),
            },
        };

        // Log misbehaviour
        if let (Some(misbehaviour), true) = (
            misbehaviour,
            matches!(
                rental.state,
                RentalState::Active | RentalState::Provisioning
            ),
        ) {
            let details = BanManager::create_health_check_failure_details(
                &rental.container_id,
                &format!("{:?}", rental.state),
                &reason,
            );
            let misbehaviour_type = match misbehaviour {
                MisbehaviourKind::Interrupted => {
                    crate::persistence::entities::misbehaviour::MisbehaviourType::InterruptedRental
                }
                MisbehaviourKind::Halted => {
                    crate::persistence::entities::misbehaviour::MisbehaviourType::HaltedRental
                }
            };
            if let Err(log_err) = self
                .ban_manager
                .log_misbehaviour(
                    &rental.bourse_provider_id,
                    &rental.node_id,
                    misbehaviour_type,
                    &details,
                )
                .await
            {
                warn!("Failed to log health check misbehaviour: {}", log_err);
            }
        }

        // Determine new state
        let new_state = match rental.state {
            RentalState::Provisioning => Some(RentalState::Failed),
            RentalState::Active => Some(RentalState::Stopped),
            RentalState::Stopping => Some(RentalState::Stopped),
            _ => None,
        };

        // Update rental state if needed
        if let Some(new_state) = new_state {
            info!(
                "Updating rental {} state from {:?} to {:?}",
                rental.rental_id, rental.state, new_state
            );

            let mut updated_rental = rental.clone();
            updated_rental.state = new_state.clone();
            updated_rental.updated_at = Utc::now();

            self.persistence
                .save_rental(&updated_rental)
                .await
                .context("Failed to update rental state")?;

            // INVARIANT: Release node claim so it becomes available again.
            if matches!(new_state, RentalState::Stopped | RentalState::Failed) {
                match self
                    .persistence
                    .release_node(
                        &rental.node_id,
                        &rental.bourse_provider_id,
                        &rental.rental_id,
                    )
                    .await
                {
                    Ok(_) => {
                        self.persistence
                            .record_availability_event(AvailabilityEventRequest {
                                bourse_provider_id: rental.bourse_provider_id.clone(),
                                node_id: rental.node_id.clone(),
                                is_available: false,
                                is_rented: Some(false),
                                is_validated: false,
                                source: AvailabilitySource::RentalHealthFailure,
                                source_metadata: Some(
                                    "node claim released after rental termination".to_string(),
                                ),
                                observed_at,
                            })
                            .await;
                    }
                    Err(e) => {
                        warn!(
                            rental_id = %rental.rental_id,
                            node_id = %rental.node_id,
                            error = %e,
                            "Failed to release node claim after rental termination"
                        );
                    }
                }
            }

            if matches!(rental.state, RentalState::Active) {
                if let RentalLossClassification::NodeLoss { reason } = slash_classification {
                    self.persistence
                        .record_incentive_slash_event(SlashEventRequest {
                            idempotency_key: format!("rental:{}", rental.rental_id),
                            node_id: rental.node_id.clone(),
                            reason,
                            rental_id: Some(rental.rental_id.clone()),
                            detected_at_ms: observed_at.timestamp_millis(),
                        })
                        .await;
                }
            }

            // Update metrics when state changes to terminal states
            if matches!(new_state, RentalState::Stopped | RentalState::Failed) {
                let gpu_type = super::get_gpu_type(&rental.node_details);
                self.metrics.record_node_rental_status(
                    &rental.node_id,
                    &rental.bourse_provider_id,
                    &gpu_type,
                    false, // is_rented = false for stopped/failed states
                );
                debug!(
                    "Health monitor cleared rental metric for node {} (state: {:?}, provider: {}, gpu_type: {})",
                    rental.node_id,
                    new_state,
                    rental.bourse_provider_id,
                    gpu_type
                );
            }
        }

        Ok(())
    }

    /// Perform a health check on a container
    async fn perform_health_check(client: &ContainerClient, container_id: &str) -> Result<bool> {
        // Get container status
        let status = client.get_container_status(container_id).await?;

        // Check if container is running
        if status.state != "running" {
            return Ok(false);
        }

        // Check container health status if available
        if status.health != "none" {
            return Ok(status.health == "healthy");
        }

        // Container is running and no specific health check configured
        Ok(true)
    }
}

/// Classification of a health check outcome
enum HealthOutcome {
    Healthy,
    Failed {
        reason: String,
        /// `None` when the node did nothing wrong (issuance stopped)
        misbehaviour: Option<MisbehaviourKind>,
    },
}

/// Which misbehaviour type to log on failure
#[derive(Clone, Copy)]
enum MisbehaviourKind {
    Interrupted,
    Halted,
}

/// Log streamer for containers
pub struct LogStreamer {
    /// Configuration
    config: LogStreamConfig,
}

/// Log streaming configuration
#[derive(Debug, Clone)]
pub struct LogStreamConfig {
    /// Buffer size for log channels
    pub buffer_size: usize,
    /// Maximum line length
    pub max_line_length: usize,
}

impl Default for LogStreamConfig {
    fn default() -> Self {
        Self {
            buffer_size: 1000,
            max_line_length: 4096,
        }
    }
}

impl Default for LogStreamer {
    fn default() -> Self {
        Self::new()
    }
}

impl LogStreamer {
    /// Create a new log streamer
    pub fn new() -> Self {
        Self {
            config: LogStreamConfig::default(),
        }
    }

    /// Create with custom configuration
    pub fn with_config(config: LogStreamConfig) -> Self {
        Self { config }
    }

    /// Stream logs from a container
    pub async fn stream_logs(
        &self,
        client: &ContainerClient,
        container_id: &str,
        follow: bool,
        tail_lines: Option<u32>,
    ) -> Result<mpsc::Receiver<LogEntry>> {
        let (tx, rx) = mpsc::channel(self.config.buffer_size);

        let container_id = container_id.to_string();
        let max_line_length = self.config.max_line_length;

        // Start log streaming process
        let mut child = client
            .stream_logs(&container_id, follow, tail_lines)
            .await
            .context("Failed to start log streaming")?;

        // Spawn task to read logs
        tokio::spawn(async move {
            // Read stdout
            if let Some(stdout) = child.stdout.take() {
                let tx_stdout = tx.clone();
                let container_id_stdout = container_id.clone();

                tokio::spawn(async move {
                    let reader = BufReader::new(stdout);
                    let mut lines = reader.lines();

                    while let Ok(Some(line)) = lines.next_line().await {
                        let log_entry = Self::parse_log_line(
                            &line,
                            "stdout",
                            &container_id_stdout,
                            max_line_length,
                        );

                        if tx_stdout.send(log_entry).await.is_err() {
                            break;
                        }
                    }
                });
            }

            // Read stderr
            if let Some(stderr) = child.stderr.take() {
                let tx_stderr = tx;
                let container_id_stderr = container_id.clone();

                tokio::spawn(async move {
                    let reader = BufReader::new(stderr);
                    let mut lines = reader.lines();

                    while let Ok(Some(line)) = lines.next_line().await {
                        let log_entry = Self::parse_log_line(
                            &line,
                            "stderr",
                            &container_id_stderr,
                            max_line_length,
                        );

                        if tx_stderr.send(log_entry).await.is_err() {
                            break;
                        }
                    }
                });
            }

            // Wait for process to complete
            let _ = child.wait().await;
        });

        Ok(rx)
    }

    /// Parse a log line into a LogEntry
    fn parse_log_line(line: &str, stream: &str, container_id: &str, max_length: usize) -> LogEntry {
        // Docker logs with timestamps format: "2024-01-01T00:00:00.000000000Z message"
        let (timestamp, message) = if let Some(space_idx) = line.find(' ') {
            let (ts_str, msg) = line.split_at(space_idx);

            match chrono::DateTime::parse_from_rfc3339(ts_str) {
                Ok(ts) => (ts.with_timezone(&chrono::Utc), msg.trim_start().to_string()),
                Err(_) => (Utc::now(), line.to_string()),
            }
        } else {
            (Utc::now(), line.to_string())
        };

        // Truncate message if too long
        let message = if message.len() > max_length {
            format!("{}... (truncated)", &message[..max_length])
        } else {
            message
        };

        LogEntry {
            timestamp,
            stream: stream.to_string(),
            message,
            container_id: container_id.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::test_support::TestNode;
    use crate::ssh::node_credentials::credentials_for_tests_with;
    use basilica_common::identity::NodeId;
    use ssh_key::{Algorithm, PrivateKey};

    struct Setup {
        _dir: tempfile::TempDir,
        persistence: Arc<SimplePersistence>,
        monitor: DatabaseHealthMonitor,
        node_id: String,
        rental_id: String,
    }

    /// An active rental on a claimed node. `host_key` false leaves the node
    /// without a pinned host key, which is a verifier fault.
    async fn setup(ip: &str, host_key: bool) -> Setup {
        let dir = tempfile::tempdir().unwrap();
        let persistence = Arc::new(SimplePersistence::for_testing().await.unwrap());
        let credentials = credentials_for_tests_with(dir.path(), persistence.clone(), |_| {});
        let node_id = NodeId::generate().to_string();
        TestNode::new("provider-a", &node_id)
            .ip(ip)
            .insert(&persistence)
            .await
            .unwrap();
        if host_key {
            let key = PrivateKey::random(&mut ssh_key::rand_core::OsRng, Algorithm::Ed25519)
                .unwrap()
                .public_key()
                .to_openssh()
                .unwrap();
            sqlx::query("UPDATE nodes SET host_key_lines = ? WHERE node_id = ?")
                .bind(key)
                .bind(&node_id)
                .execute(persistence.pool())
                .await
                .unwrap();
        }
        let rental_id = format!("rental-{}", uuid::Uuid::new_v4());
        let created = (Utc::now() - chrono::Duration::hours(1)).to_rfc3339();
        let spec = serde_json::json!({
            "image": "ubuntu:22.04",
            "environment": {},
            "ports": [],
            "resources": {"cpu_cores": 1.0, "memory_mb": 1024, "storage_mb": 1024, "gpu_count": 1, "gpu_types": []},
            "command": [],
            "volumes": [],
            "labels": {},
            "capabilities": [],
            "network": {"mode": "bridge", "dns": [], "extra_hosts": {}},
        })
        .to_string();
        sqlx::query(
            "INSERT INTO rentals (id, node_id, bourse_provider_id, container_id, ssh_session_id, \
             ssh_credentials, state, created_at, updated_at, container_spec) \
             VALUES (?, ?, 'provider-a', 'container', 's', ?, 'active', ?, ?, ?)",
        )
        .bind(&rental_id)
        .bind(&node_id)
        .bind(format!("root@{ip}:22"))
        .bind(&created)
        .bind(&created)
        .bind(&spec)
        .execute(persistence.pool())
        .await
        .unwrap();
        sqlx::query("UPDATE nodes SET active_rental_id = ? WHERE node_id = ?")
            .bind(&rental_id)
            .bind(&node_id)
            .execute(persistence.pool())
            .await
            .unwrap();

        let metrics = Arc::new(VerifierPrometheusMetrics::new(persistence.clone()).unwrap());
        let ban_manager = Arc::new(BanManager::new(persistence.clone(), Some(metrics.clone())));
        let monitor =
            DatabaseHealthMonitor::new(persistence.clone(), credentials, metrics, ban_manager);
        Setup {
            _dir: dir,
            persistence,
            monitor,
            node_id,
            rental_id,
        }
    }

    async fn rental(setup: &Setup) -> RentalInfo {
        setup
            .persistence
            .load_rental(&setup.rental_id)
            .await
            .unwrap()
            .expect("rental")
    }

    async fn count(setup: &Setup, table: &str) -> i64 {
        sqlx::query_scalar(&format!("SELECT COUNT(*) FROM {table}"))
            .fetch_one(setup.persistence.pool())
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn a_credentials_fault_never_strikes_slashes_or_bans() {
        let s = setup("93.184.216.20", false).await;
        let before = rental(&s).await;

        // Far more checks than the three-strikes rule allows
        for _ in 0..8 {
            s.monitor
                .check_rental_health(&rental(&s).await)
                .await
                .unwrap();
        }

        let after = rental(&s).await;
        assert_eq!(after.state, RentalState::Active);
        assert_eq!(after.updated_at, before.updated_at);
        assert!(s.monitor.failure_counts.lock().await.is_empty());
        assert_eq!(count(&s, "executor_misbehaviour_log").await, 0);
        assert_eq!(count(&s, "incentive_slash_events").await, 0);
        assert_eq!(count(&s, "availability_log").await, 0);
        let still_claimed: Option<String> =
            sqlx::query_scalar("SELECT active_rental_id FROM nodes WHERE node_id = ?")
                .bind(&s.node_id)
                .fetch_one(s.persistence.pool())
                .await
                .unwrap();
        assert_eq!(still_claimed.as_deref(), Some(s.rental_id.as_str()));
    }

    #[tokio::test]
    async fn stopped_issuance_counts_as_a_non_slashable_failed_check_and_ends_the_rental() {
        // The provider went back to pending, so issuance stopped
        let s = setup("93.184.216.21", true).await;
        sqlx::query("UPDATE nodes SET provider_status = 'pending' WHERE node_id = ?")
            .bind(&s.node_id)
            .execute(s.persistence.pool())
            .await
            .unwrap();
        let created = rental(&s).await.updated_at;

        for expected in [1, 2] {
            s.monitor
                .check_rental_health(&rental(&s).await)
                .await
                .unwrap();
            assert_eq!(rental(&s).await.state, RentalState::Active);
            assert_eq!(
                *s.monitor
                    .failure_counts
                    .lock()
                    .await
                    .get(&s.rental_id)
                    .unwrap(),
                expected
            );
        }

        // The third strike ends it
        s.monitor
            .check_rental_health(&rental(&s).await)
            .await
            .unwrap();
        let ended = rental(&s).await;
        assert_eq!(ended.state, RentalState::Stopped);
        assert!(
            ended.updated_at > created,
            "the terminal transition sets updated_at"
        );
        assert!(s.monitor.failure_counts.lock().await.is_empty());

        // Non-slashable: no misbehaviour, no ban, no slash event
        assert_eq!(count(&s, "executor_misbehaviour_log").await, 0);
        assert_eq!(count(&s, "incentive_slash_events").await, 0);
        // The node is released and the loss is recorded as availability
        let claim: Option<String> =
            sqlx::query_scalar("SELECT active_rental_id FROM nodes WHERE node_id = ?")
                .bind(&s.node_id)
                .fetch_one(s.persistence.pool())
                .await
                .unwrap();
        assert_eq!(claim, None);
        assert!(count(&s, "availability_log").await >= 1);
    }

    #[test]
    fn only_a_stopped_issuance_is_a_failed_check_without_misbehaviour() {
        let stopped = CredentialsError::IssuanceStopped {
            node_id: basilica_common::identity::NodeId::generate(),
            reason: crate::ssh::IssuanceStopReason::ProviderPending,
        };
        match DatabaseHealthMonitor::credentials_outcome(Err(stopped)) {
            HealthOutcome::Failed { misbehaviour, .. } => assert!(misbehaviour.is_none()),
            HealthOutcome::Healthy => panic!("a stopped issuance is a failed check"),
        }
        match DatabaseHealthMonitor::classify_health_outcome(Ok(Ok(false))) {
            HealthOutcome::Failed { misbehaviour, .. } => assert!(misbehaviour.is_some()),
            HealthOutcome::Healthy => panic!(),
        }
    }
}
