//! Rental module for container deployment and management
//!
//! This module provides functionality for the verifier to rent GPU resources
//! and deploy containers on node machines.

use anyhow::{Context, Result};
use std::sync::Arc;
use uuid::Uuid;

pub mod billing;
pub mod container_client;
pub mod deployment;
pub mod monitoring;
pub mod types;

pub use billing::RentalBillingMonitor;
pub use container_client::ContainerClient;
pub use deployment::DeploymentManager;
pub use monitoring::{DatabaseHealthMonitor, LogStreamer};
pub use types::*;

use crate::ban_system::BanManager;
use crate::billing::BillingClient;
use crate::metrics::VerifierPrometheusMetrics;
use crate::persistence::entities::MisbehaviourType;
use crate::persistence::nodes::NodeBidCandidate;
use crate::persistence::{SimplePersistence, VerifierPersistence};
use crate::ssh::{CredentialPurpose, CredentialsError, NodeSshCredentials};

/// Rental manager for coordinating container deployments
pub struct RentalManager {
    /// Persistence layer
    persistence: Arc<SimplePersistence>,
    /// Deployment manager
    deployment_manager: Arc<DeploymentManager>,
    /// Log streamer
    log_streamer: Arc<LogStreamer>,
    /// Health monitor
    health_monitor: Arc<DatabaseHealthMonitor>,
    /// Billing telemetry monitor (optional)
    billing: Option<Arc<RentalBillingMonitor>>,
    /// Per-node SSH credentials
    node_credentials: Arc<NodeSshCredentials>,
    /// Metrics for tracking rental status (required)
    metrics: Arc<VerifierPrometheusMetrics>,
    /// Ban manager for logging misbehaviours
    ban_manager: Arc<BanManager>,
    /// Max age for full validation before allowing a rental
    pre_rental_full_validation_max_age: std::time::Duration,
    /// Extra mount configuration (container path for provider-declared storage)
    extra_mount: crate::config::ExtraMountConfig,
}

// /// Parse SSH host from credentials string format "user@host:port"
// fn parse_ssh_host(credentials: &str) -> Result<&str> {
//     let (_, host_port) = credentials
//         .split_once('@')
//         .context("Invalid SSH credentials format: missing '@' separator")?;

//     let host = host_port
//         .split(':')
//         .next()
//         .filter(|h| !h.is_empty())
//         .context("Invalid SSH credentials format: empty host")?;

//     Ok(host)
// }

/// Get normalized GPU type from node details
pub(crate) fn get_gpu_type(node_details: &crate::api::types::NodeDetails) -> String {
    use basilica_common::types::GpuCategory;
    use std::str::FromStr;

    node_details
        .gpu_specs
        .first()
        .map(|gpu| {
            let category = GpuCategory::from_str(&gpu.name).unwrap();
            category.to_string()
        })
        .unwrap_or_else(|| "unknown".to_string())
}

/// A container client that connects to a node as `RentalManagement`: the node's
/// own key and certificate, pinned host keys, the IP literal. The error is a
/// [`CredentialsError`], so callers can tell an issuance stop from a fault.
pub(crate) async fn container_client_for_node(
    node_credentials: &Arc<NodeSshCredentials>,
    node_id: &str,
) -> Result<ContainerClient, CredentialsError> {
    use basilica_common::identity::NodeId;
    use basilica_common::ssh::{SshConnectionConfig, StandardSshClient};
    use std::str::FromStr;

    let node_id = NodeId::from_str(node_id).map_err(|e| {
        CredentialsError::Fault(anyhow::anyhow!("invalid node id {node_id:?}: {e}"))
    })?;
    let target = node_credentials
        .credentials(node_id, CredentialPurpose::RentalManagement)
        .await?;
    let ssh_client: Arc<StandardSshClient> =
        Arc::new(node_credentials.pinned_client(SshConnectionConfig {
            connection_timeout: std::time::Duration::from_secs(10),
            execution_timeout: Some(std::time::Duration::from_secs(300)),
            ..Default::default()
        }));
    Ok(ContainerClient::with_ssh_client(
        target.connection_string(),
        ssh_client,
        target.key_path,
        Some("ERROR".to_string()),
    )?
    .with_node_credentials(node_credentials.clone()))
}

struct RentalSelection {
    // Filled by bid selection
    node_id: String,
    bourse_provider_id: String,
}

impl RentalManager {
    /// Helper function to create a ContainerClient that connects to the node
    /// with the node's own key and certificate and its pinned host keys
    async fn create_container_client(&self, node_id: &str) -> Result<ContainerClient> {
        Ok(container_client_for_node(&self.node_credentials, node_id).await?)
    }

    /// Cleanup container on rental setup failure
    async fn cleanup_container_on_failure(
        &self,
        container_id: &str,
        node_id: &str,
        bourse_provider_id: &str,
        rental_id: &str,
    ) {
        tracing::warn!(
            node_id = %node_id,
            rental_id = %rental_id,
            container_id = %container_id,
            "Cleaning up container due to rental setup failure"
        );

        match self.create_container_client(node_id).await {
            Ok(client) => {
                if let Err(e) = self
                    .deployment_manager
                    .stop_container(&client, container_id, true)
                    .await
                {
                    tracing::error!(
                        node_id = %node_id,
                        rental_id = %rental_id,
                        container_id = %container_id,
                        "Failed to cleanup container: {}",
                        e
                    );
                }

                // Clean up extra mount storage if the provider declared a path
                if let Ok(Some(mount_path)) = self
                    .persistence
                    .get_node_extra_mount_path(node_id, bourse_provider_id)
                    .await
                {
                    self.cleanup_extra_mount_storage(&client, &mount_path, rental_id)
                        .await;
                }
            }
            Err(e) => {
                tracing::error!(
                    node_id = %node_id,
                    rental_id = %rental_id,
                    "Failed to create SSH client for cleanup: {}",
                    e
                );
            }
        }
    }

    /// Create a new rental manager
    pub fn new(
        persistence: Arc<SimplePersistence>,
        node_credentials: Arc<NodeSshCredentials>,
        metrics: Arc<VerifierPrometheusMetrics>,
    ) -> Self {
        let deployment_manager = Arc::new(DeploymentManager::new());
        let log_streamer = Arc::new(LogStreamer::new());

        // Create ban manager
        let ban_manager = Arc::new(BanManager::new(persistence.clone(), Some(metrics.clone())));

        // Create health monitor with node credentials, metrics, and ban manager
        let health_monitor = Arc::new(DatabaseHealthMonitor::new(
            persistence.clone(),
            node_credentials.clone(),
            metrics.clone(),
            ban_manager.clone(),
        ));

        Self {
            persistence,
            deployment_manager: deployment_manager.clone(),
            log_streamer: log_streamer.clone(),
            health_monitor,
            billing: None,
            node_credentials,
            metrics,
            ban_manager,
            // TODO: Wire this from config for callers using `new`.
            pre_rental_full_validation_max_age: std::time::Duration::from_secs(12 * 60 * 60),
            extra_mount: crate::config::ExtraMountConfig::default(),
        }
    }

    /// Create rental manager with all components (SSH, billing if enabled)
    /// Does NOT start monitoring loops - call start() separately
    pub async fn create(
        config: &crate::config::VerifierConfig,
        persistence: Arc<SimplePersistence>,
        node_credentials: Arc<NodeSshCredentials>,
        metrics: Arc<VerifierPrometheusMetrics>,
    ) -> Result<Self> {
        // Create ban manager
        let ban_manager = Arc::new(BanManager::new(persistence.clone(), Some(metrics.clone())));

        // Create health monitor
        let health_monitor = Arc::new(DatabaseHealthMonitor::new(
            persistence.clone(),
            node_credentials.clone(),
            metrics.clone(),
            ban_manager.clone(),
        ));

        // Create billing monitor if enabled
        let billing = if config.billing.enabled {
            let billing_client = Arc::new(
                BillingClient::new_with_metrics(config.billing.clone(), Some(metrics.clone()))
                    .await?,
            );
            billing_client.clone().start_streaming_task().await;

            Some(Arc::new(RentalBillingMonitor::new(
                persistence.clone(),
                node_credentials.clone(),
                billing_client,
                &config.billing,
            )))
        } else {
            None
        };

        Ok(Self {
            persistence,
            deployment_manager: Arc::new(DeploymentManager::new()),
            log_streamer: Arc::new(LogStreamer::new()),
            health_monitor,
            billing,
            node_credentials,
            metrics,
            ban_manager,
            pre_rental_full_validation_max_age: config.verification.node_validation_interval,
            extra_mount: config.extra_mount.clone(),
        })
    }

    /// Start all monitoring loops (health + billing) and the credentials task
    pub fn start(&self) {
        self.node_credentials.start_background_tasks();
        self.health_monitor.start_monitoring_loop();
        if let Some(ref billing) = self.billing {
            billing.start();
        }
    }

    /// Public key of the current node CA: the key providers trust
    pub fn node_ca_public_key(&self) -> Result<String, CredentialsError> {
        self.node_credentials
            .advertised_ca_public_keys()?
            .into_iter()
            .next()
            .ok_or_else(|| CredentialsError::Fault(anyhow::anyhow!("no node CA is loaded")))
    }

    /// Initialize metrics for all existing rentals on startup
    pub async fn initialize_rental_metrics(&self) -> Result<()> {
        // Query all non-terminal rentals from persistence
        let rentals = self.persistence.query_non_terminated_rentals().await?;

        let rental_count = rentals.len();

        for rental in rentals {
            let gpu_type = get_gpu_type(&rental.node_details);

            // Set metric based on rental state
            let is_rented = matches!(
                rental.state,
                RentalState::Active | RentalState::Provisioning | RentalState::Stopping
            );

            self.metrics.record_node_rental_status(
                &rental.node_id,
                &rental.bourse_provider_id,
                &gpu_type,
                is_rented,
            );

            tracing::info!(
                "Initialized rental metric for node {} (state: {:?}, is_rented: {})",
                rental.node_id,
                rental.state,
                is_rented
            );
        }

        tracing::info!("Initialized metrics for {} existing rentals", rental_count);
        Ok(())
    }

    /// Initialize metrics for all nodes on startup
    pub async fn initialize_node_metrics(&self) -> Result<()> {
        use basilica_common::types::GpuCategory;
        use std::str::FromStr;

        // Get all nodes with their GPU and rental data in a single query
        let node_metrics = self.persistence.get_all_nodes_for_metrics().await?;

        let node_count = node_metrics.len();
        tracing::info!("Initializing metrics for {} nodes", node_count);

        for metric_data in node_metrics {
            // Convert GPU name to category
            let gpu_type = metric_data
                .gpu_name
                .and_then(|name| GpuCategory::from_str(&name).ok())
                .map(|category| category.to_string())
                .unwrap_or_else(|| "unknown".to_string());

            self.metrics.record_node_rental_status(
                &metric_data.node_id,
                &metric_data.bourse_provider_id,
                &gpu_type,
                metric_data.has_active_rental,
            );

            let _ = self
                .ban_manager
                .get_ban_expiry(&metric_data.bourse_provider_id, &metric_data.node_id)
                .await?;

            tracing::debug!(
                "Initialized node metric: node={}, provider={}, gpu_type={}, is_rented={}",
                metric_data.node_id,
                metric_data.bourse_provider_id,
                gpu_type,
                metric_data.has_active_rental
            );
        }

        tracing::info!("Successfully initialized metrics for {} nodes", node_count);
        Ok(())
    }

    /// Start a new rental
    pub async fn start_rental(&self, mut request: RentalRequest) -> Result<RentalResponse> {
        // Callers may not choose host mounts; the extra-mount step below adds
        // the only host volume a rental gets.
        if !request.container_spec.volumes.is_empty() {
            return Err(anyhow::anyhow!(
                "Host-path volumes are not supported for rentals"
            ));
        }
        let rental_id = format!("rental-{}", Uuid::new_v4());

        // 1. Find winning bid (required - no fallback)
        let selection = self.select_node_from_bids(&request, &rental_id).await?;

        // 2. Validate node is not banned
        self.ensure_not_banned(&selection, &rental_id).await?;

        // 3. Ensure node has recent validation (PR #331 requirement)
        self.ensure_recent_validation(&selection, &rental_id)
            .await?;

        // 4. Get SSH endpoint and node details
        let ssh_endpoint = self.require_ssh_endpoint(&selection, &rental_id).await?;
        let node_details = self.require_node_details(&selection, &rental_id).await?;

        tracing::info!(
            node_id = %selection.node_id,
            rental_id = %rental_id,
            bourse_provider_id = %selection.bourse_provider_id,
            "Starting rental {} on node {} (provider: {})",
            rental_id,
            selection.node_id,
            selection.bourse_provider_id
        );

        let ssh_credentials = self.build_ssh_credentials(&ssh_endpoint);
        let container_client = self.create_container_client(&selection.node_id).await?;

        // 5. Setup extra mount storage if the provider declared a path
        let extra_mount_path = self
            .persistence
            .get_node_extra_mount_path(&selection.node_id, &selection.bourse_provider_id)
            .await
            .ok()
            .flatten()
            // `/mnt/nvme/` and `/mnt/nvme` name one directory; volumes are
            // built and checked as `<path>/<rental_id>`
            .map(|path| path.trim_end_matches('/').to_string())
            .filter(|path| !path.is_empty())
            .filter(|path| {
                let allowed = deployment::host_mount_allowed(path);
                if !allowed {
                    tracing::warn!(
                        rental_id = %rental_id,
                        node_id = %selection.node_id,
                        mount_path = %path,
                        "Declared extra mount path is not an allowed host mount, skipping"
                    );
                }
                allowed
            });
        if let Some(mount_path) = extra_mount_path.as_deref() {
            if self
                .check_extra_mount_exists(&container_client, mount_path)
                .await
            {
                // Sweep orphaned directories from previous failed cleanups
                self.sweep_orphaned_extra_mount_dirs(
                    &container_client,
                    mount_path,
                    &selection.node_id,
                )
                .await;

                // Create per-rental subdirectory and add volume mount
                match self
                    .setup_extra_mount_storage(&container_client, mount_path, &rental_id)
                    .await
                {
                    Ok((host_path, container_path)) => {
                        if request
                            .container_spec
                            .volumes
                            .iter()
                            .any(|v| v.container_path == container_path)
                        {
                            tracing::warn!(
                                rental_id = %rental_id,
                                container_path = %container_path,
                                "Skipping extra mount: container_path already in use by an existing volume"
                            );
                        } else {
                            request.container_spec.volumes.push(VolumeMount {
                                host_path,
                                container_path,
                                read_only: false,
                            });
                        }
                    }
                    Err(e) => {
                        tracing::warn!(
                            rental_id = %rental_id,
                            error = %e,
                            "Failed to setup extra mount storage, continuing without it"
                        );
                    }
                }
            } else {
                tracing::info!(
                    rental_id = %rental_id,
                    node_id = %selection.node_id,
                    mount_path = %mount_path,
                    "Extra mount path not found on node, skipping"
                );
            }
        }

        // 6. Deploy container
        let container_info = self
            .deploy_container_or_log_failure(
                &container_client,
                &request,
                &rental_id,
                &selection,
                &ssh_credentials,
                extra_mount_path.as_deref(),
            )
            .await?;

        let end_user_ssh_credentials =
            self.resolve_end_user_ssh_credentials(&ssh_endpoint, &container_info);

        // 6. Finalize rental — on success, active_rental_id stays set for the
        // lifetime of the rental. On failure, release the node claim.
        let finalize_result = self
            .finalize_rental(
                &request,
                &rental_id,
                &selection,
                &ssh_credentials,
                &node_details,
                &container_info,
            )
            .await;

        let rental_info = match finalize_result {
            Ok(info) => info,
            Err(e) => {
                self.release_node(&selection, &rental_id).await;
                return Err(e);
            }
        };

        self.record_rental_metrics(&selection, &rental_info);

        tracing::info!(
            node_id = %selection.node_id,
            rental_id = %rental_id,
            bourse_provider_id = %selection.bourse_provider_id,
            "Successfully started rental {} on node {} (provider: {})",
            rental_id,
            selection.node_id,
            selection.bourse_provider_id
        );

        Ok(RentalResponse {
            rental_id,
            ssh_credentials: end_user_ssh_credentials,
            container_info,
        })
    }

    /// Select a node from bids matching the request criteria
    async fn select_node_from_bids(
        &self,
        request: &RentalRequest,
        rental_id: &str,
    ) -> Result<RentalSelection> {
        // Query candidates directly from nodes (no epoch lookup needed)
        let candidates = self
            .persistence
            .get_node_bid_candidates(
                &request.gpu_category,
                request.gpu_count,
                request.max_hourly_rate_cents,
                50,
            )
            .await?;

        // Apply min_memory_gb filter if specified
        let candidates = self
            .filter_by_min_memory(candidates, request.min_memory_gb)
            .await;

        let ordered = candidates;

        if ordered.is_empty() {
            return Err(anyhow::anyhow!(
                "No available nodes matching criteria: gpu_category={}, gpu_count={}",
                request.gpu_category,
                request.gpu_count
            ));
        }

        // Try to claim nodes (atomic: sets active_rental_id where NULL)
        const MAX_CLAIM_ATTEMPTS: usize = 3;
        for candidate in ordered.into_iter().take(MAX_CLAIM_ATTEMPTS) {
            if self
                .persistence
                .claim_node(&candidate.node_id, &candidate.bourse_provider_id, rental_id)
                .await?
            {
                return Ok(RentalSelection {
                    node_id: candidate.node_id,
                    bourse_provider_id: candidate.bourse_provider_id,
                });
            }
        }

        Err(anyhow::anyhow!(
            "Failed to claim any matching node after {} attempts",
            MAX_CLAIM_ATTEMPTS
        ))
    }

    /// Release the node claim for the given selection.
    ///
    /// INVARIANT: This MUST be called on every error/termination path.
    /// See persistence::nodes for the full invariant comment.
    async fn release_node(&self, selection: &RentalSelection, rental_id: &str) {
        let _ = self
            .persistence
            .release_node(&selection.node_id, &selection.bourse_provider_id, rental_id)
            .await;
    }

    /// Filter candidates by minimum GPU memory requirement
    async fn filter_by_min_memory(
        &self,
        candidates: Vec<NodeBidCandidate>,
        min_memory_gb: Option<u32>,
    ) -> Vec<NodeBidCandidate> {
        let Some(min_memory) = min_memory_gb else {
            return candidates;
        };

        if min_memory == 0 {
            return candidates;
        }

        let mut filtered = Vec::new();
        for candidate in candidates {
            match self
                .persistence
                .get_node_first_gpu_memory_gb(&candidate.bourse_provider_id, &candidate.node_id)
                .await
            {
                Ok(memory_gb) if memory_gb >= min_memory as f64 => {
                    filtered.push(candidate);
                }
                Ok(memory_gb) => {
                    tracing::debug!(
                        node_id = %candidate.node_id,
                        bourse_provider_id = %candidate.bourse_provider_id,
                        gpu_memory_gb = memory_gb,
                        min_memory_gb = min_memory,
                        "Skipping node - GPU memory below minimum requirement"
                    );
                }
                Err(e) => {
                    tracing::warn!(
                        node_id = %candidate.node_id,
                        bourse_provider_id = %candidate.bourse_provider_id,
                        error = %e,
                        "Failed to get GPU memory for node, excluding from candidates"
                    );
                }
            }
        }
        filtered
    }

    async fn ensure_not_banned(&self, selection: &RentalSelection, rental_id: &str) -> Result<()> {
        if let Some(ban_expiry) = self
            .ban_manager
            .get_ban_expiry(&selection.bourse_provider_id, &selection.node_id)
            .await?
        {
            self.release_node(selection, rental_id).await;
            tracing::warn!(
                node_id = %selection.node_id,
                bourse_provider_id = %selection.bourse_provider_id,
                ban_expiry = %ban_expiry,
                "Attempted rental on a banned node; rejecting request"
            );
            return Err(anyhow::anyhow!(
                "Node {} is currently banned. Ban expires at: {:?}",
                selection.node_id,
                ban_expiry
            ));
        }
        Ok(())
    }

    async fn require_ssh_endpoint(
        &self,
        selection: &RentalSelection,
        rental_id: &str,
    ) -> Result<String> {
        let ssh_endpoint = self
            .persistence
            .get_node_ssh_endpoint(&selection.node_id, &selection.bourse_provider_id)
            .await?;
        match ssh_endpoint {
            Some(endpoint) => Ok(endpoint),
            None => {
                self.release_node(selection, rental_id).await;
                Err(anyhow::anyhow!(
                    "SSH endpoint not found for node {} (provider: {})",
                    selection.node_id,
                    selection.bourse_provider_id
                ))
            }
        }
    }

    async fn require_node_details(
        &self,
        selection: &RentalSelection,
        rental_id: &str,
    ) -> Result<crate::api::types::NodeDetails> {
        let node_details = self
            .persistence
            .get_node_details(&selection.node_id, &selection.bourse_provider_id)
            .await?;
        match node_details {
            Some(details) => Ok(details),
            None => {
                self.release_node(selection, rental_id).await;
                tracing::warn!(
                    node_id = %selection.node_id,
                    bourse_provider_id = %selection.bourse_provider_id,
                    rental_id = %rental_id,
                    "Node details not found for node {} (provider: {})",
                    selection.node_id,
                    selection.bourse_provider_id
                );
                Err(anyhow::anyhow!(
                    "Node details not found for node {} (provider: {})",
                    selection.node_id,
                    selection.bourse_provider_id
                ))
            }
        }
    }

    async fn ensure_recent_validation(
        &self,
        selection: &RentalSelection,
        rental_id: &str,
    ) -> Result<()> {
        let last_full_validation = self
            .persistence
            .get_last_full_validation_timestamp(&selection.node_id)
            .await
            .unwrap_or_else(|e| {
                tracing::warn!(
                    node_id = %selection.node_id,
                    bourse_provider_id = %selection.bourse_provider_id,
                    error = %e,
                    "Failed to read last full validation timestamp"
                );
                None
            });

        let is_stale = last_full_validation
            .map(|ts| {
                chrono::Utc::now() - ts
                    > chrono::Duration::from_std(self.pre_rental_full_validation_max_age)
                        .unwrap_or(chrono::Duration::hours(12))
            })
            .unwrap_or(true);

        if is_stale {
            self.release_node(selection, rental_id).await;
            // TODO: Consider auto-triggering a full validation on stale rentals instead of rejecting.
            return Err(anyhow::anyhow!(
                "Node {} requires a recent full validation before rental (provider: {})",
                selection.node_id,
                selection.bourse_provider_id
            ));
        }

        Ok(())
    }

    fn build_ssh_credentials(&self, ssh_endpoint: &str) -> String {
        if ssh_endpoint.contains('@') {
            ssh_endpoint.to_string()
        } else {
            format!("root@{}", ssh_endpoint)
        }
    }

    fn resolve_end_user_ssh_credentials(
        &self,
        ssh_endpoint: &str,
        container_info: &ContainerInfo,
    ) -> Option<String> {
        container_info
            .mapped_ports
            .iter()
            .find(|p| p.container_port == 22)
            .map(|ssh_mapping| {
                let host = if ssh_endpoint.contains('@') {
                    ssh_endpoint
                        .split('@')
                        .nth(1)
                        .and_then(|hp| hp.split(':').next())
                        .unwrap_or("localhost")
                } else {
                    ssh_endpoint.split(':').next().unwrap_or("localhost")
                };
                format!("root@{}:{}", host, ssh_mapping.host_port)
            })
    }

    /// Sanitize a rental ID for use in filesystem paths
    fn sanitize_rental_id_for_path(rental_id: &str) -> String {
        rental_id
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '-')
            .collect()
    }

    /// Check if the extra mount path exists on the node via SSH
    async fn check_extra_mount_exists(
        &self,
        container_client: &ContainerClient,
        mount_path: &str,
    ) -> bool {
        let cmd = format!("mountpoint -q '{}'", mount_path);
        container_client.execute_ssh_command(&cmd).await.is_ok()
    }

    /// Create the per-rental extra mount storage directory on the node.
    /// Returns (host_path, container_path) for the Docker volume mount.
    async fn setup_extra_mount_storage(
        &self,
        container_client: &ContainerClient,
        host_base: &str,
        rental_id: &str,
    ) -> Result<(String, String)> {
        let container_path = self.extra_mount.container_path.clone();

        let sanitized_id = Self::sanitize_rental_id_for_path(rental_id);
        let host_path = format!("{}/{}", host_base, sanitized_id);

        tracing::info!(
            rental_id = %rental_id,
            host_path = %host_path,
            container_path = %container_path,
            "Creating extra mount storage directory on node"
        );

        let mkdir_cmd = format!("mkdir -p '{}'", host_path);
        container_client
            .execute_ssh_command(&mkdir_cmd)
            .await
            .context("Failed to create extra mount storage directory")?;

        Ok((host_path, container_path))
    }

    /// Remove the per-rental extra mount storage directory on the node via SSH.
    /// Best-effort: logs warning on failure.
    async fn cleanup_extra_mount_storage(
        &self,
        container_client: &ContainerClient,
        host_base: &str,
        rental_id: &str,
    ) {
        let sanitized_id = Self::sanitize_rental_id_for_path(rental_id);
        let host_path = format!("{}/{}", host_base, sanitized_id);

        tracing::info!(
            rental_id = %rental_id,
            host_path = %host_path,
            "Cleaning up extra mount storage directory on node"
        );

        let rm_cmd = format!("rm -rf '{}'", host_path);
        if let Err(e) = container_client.execute_ssh_command(&rm_cmd).await {
            tracing::warn!(
                rental_id = %rental_id,
                host_path = %host_path,
                error = %e,
                "Failed to clean up extra mount storage directory"
            );
        }
    }

    /// Sweep orphaned extra mount subdirectories on a node.
    /// Removes directories that don't correspond to an active rental on this node.
    async fn sweep_orphaned_extra_mount_dirs(
        &self,
        container_client: &ContainerClient,
        host_base: &str,
        node_id: &str,
    ) {
        let ls_cmd = format!("ls -1 '{}' 2>/dev/null || true", host_base);
        let output = match container_client.execute_ssh_command(&ls_cmd).await {
            Ok(output) => output,
            Err(e) => {
                tracing::debug!(
                    node_id = %node_id,
                    error = %e,
                    "Failed to list extra mount directories for orphan sweep"
                );
                return;
            }
        };

        let active_rentals = match self.persistence.query_non_terminated_rentals().await {
            Ok(rentals) => rentals,
            Err(e) => {
                tracing::warn!(
                    node_id = %node_id,
                    error = %e,
                    "Failed to query active rentals for orphan sweep"
                );
                return;
            }
        };

        let active_rental_ids: std::collections::HashSet<String> = active_rentals
            .iter()
            .filter(|r| r.node_id == node_id)
            .map(|r| Self::sanitize_rental_id_for_path(&r.rental_id))
            .collect();

        for dir_name in output.lines() {
            let dir_name = dir_name.trim();
            if dir_name.is_empty() {
                continue;
            }

            if !active_rental_ids.contains(dir_name) {
                let orphan_path = format!("{}/{}", host_base, dir_name);
                tracing::info!(
                    node_id = %node_id,
                    path = %orphan_path,
                    "Sweeping orphaned extra mount directory"
                );
                let rm_cmd = format!("rm -rf '{}'", orphan_path);
                if let Err(e) = container_client.execute_ssh_command(&rm_cmd).await {
                    tracing::warn!(
                        node_id = %node_id,
                        path = %orphan_path,
                        error = %e,
                        "Failed to remove orphaned extra mount directory"
                    );
                }
            }
        }
    }

    async fn deploy_container_or_log_failure(
        &self,
        container_client: &ContainerClient,
        request: &RentalRequest,
        rental_id: &str,
        selection: &RentalSelection,
        ssh_credentials: &str,
        extra_mount_path: Option<&str>,
    ) -> Result<ContainerInfo> {
        match self
            .deployment_manager
            .deploy_container_on_node(
                container_client,
                &request.container_spec,
                rental_id,
                &request.ssh_public_key,
                extra_mount_path,
            )
            .await
        {
            Ok(info) => Ok(info),
            Err(e) => {
                self.release_node(selection, rental_id).await;
                tracing::error!(
                    node_id = %selection.node_id,
                    rental_id = %rental_id,
                    bourse_provider_id = %selection.bourse_provider_id,
                    "[RENTAL_FLOW] Failed to deploy container on node {}: {}",
                    selection.node_id,
                    e
                );

                let details = BanManager::create_rental_failure_details(
                    rental_id,
                    &selection.node_id,
                    &e.to_string(),
                    Some(ssh_credentials),
                );

                if let Err(log_err) = tokio::task::block_in_place(|| {
                    tokio::runtime::Handle::current().block_on(async {
                        self.ban_manager
                            .log_misbehaviour(
                                &selection.bourse_provider_id,
                                &selection.node_id,
                                MisbehaviourType::DeploymentFailed,
                                &details,
                            )
                            .await
                    })
                }) {
                    tracing::warn!(
                        "Failed to log misbehaviour for node {}: {}",
                        selection.node_id,
                        log_err
                    );
                }

                Err(e)
            }
        }
    }

    async fn finalize_rental(
        &self,
        request: &RentalRequest,
        rental_id: &str,
        selection: &RentalSelection,
        ssh_credentials: &str,
        node_details: &crate::api::types::NodeDetails,
        container_info: &ContainerInfo,
    ) -> Result<RentalInfo> {
        let container_id = container_info.container_id.clone();
        let metadata = request.metadata.clone();

        let now = chrono::Utc::now();
        let rental_info = RentalInfo {
            rental_id: rental_id.to_string(),
            node_id: selection.node_id.clone(),
            container_id: container_id.clone(),
            ssh_session_id: format!("direct-{}", rental_id),
            ssh_credentials: ssh_credentials.to_string(),
            state: RentalState::Active,
            created_at: now,
            updated_at: now,
            container_spec: request.container_spec.clone(),
            bourse_provider_id: selection.bourse_provider_id.clone(),
            node_details: node_details.clone(),
            metadata,
        };

        if let Err(e) = self.persistence.save_rental(&rental_info).await {
            tracing::error!(
                node_id = %selection.node_id,
                rental_id = %rental_id,
                bourse_provider_id = %selection.bourse_provider_id,
                container_id = %container_id,
                "[RENTAL_FLOW] Failed to finalize rental setup: {}",
                e
            );
            self.cleanup_container_on_failure(
                &container_id,
                &selection.node_id,
                &selection.bourse_provider_id,
                rental_id,
            )
            .await;
            return Err(e);
        }

        Ok(rental_info)
    }

    fn record_rental_metrics(&self, selection: &RentalSelection, rental_info: &RentalInfo) {
        let gpu_type = get_gpu_type(&rental_info.node_details);
        self.metrics.record_node_rental_status(
            &selection.node_id,
            &selection.bourse_provider_id,
            &gpu_type,
            true,
        );
        self.metrics
            .record_rental_created(&selection.bourse_provider_id, &gpu_type);
        tracing::debug!(
            node_id = %selection.node_id,
            rental_id = %rental_info.rental_id,
            bourse_provider_id = %selection.bourse_provider_id,
            "Recorded rental start for node {} (provider: {}, gpu_type: {})",
            selection.node_id,
            selection.bourse_provider_id,
            gpu_type
        );
    }

    /// Get rental status
    pub async fn get_rental_status(&self, rental_id: &str) -> Result<RentalStatus> {
        let rental_info = self
            .persistence
            .load_rental(rental_id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Rental not found"))?;

        // For terminal states, return DB state without Docker queries
        if matches!(
            rental_info.state,
            RentalState::Stopped | RentalState::Failed
        ) {
            return Ok(RentalStatus {
                rental_id: rental_id.to_string(),
                state: rental_info.state.clone(),
                container_status: ContainerStatus {
                    container_id: rental_info.container_id.clone(),
                    state: if rental_info.state == RentalState::Stopped {
                        "stopped".to_string()
                    } else {
                        "exited".to_string()
                    },
                    exit_code: None,
                    health: "none".to_string(),
                    started_at: None,
                    finished_at: None,
                },
                created_at: rental_info.created_at,
                resource_usage: ResourceUsage::default(),
            });
        }

        // Get container status using the verifier SSH credentials
        let container_client = self.create_container_client(&rental_info.node_id).await?;

        let container_status = container_client
            .get_container_status(&rental_info.container_id)
            .await?;

        // Get resource usage
        let resource_usage = container_client
            .get_resource_usage(&rental_info.container_id)
            .await?;

        Ok(RentalStatus {
            rental_id: rental_id.to_string(),
            state: rental_info.state.clone(),
            container_status,
            created_at: rental_info.created_at,
            resource_usage,
        })
    }

    /// Stop a rental
    pub async fn stop_rental(&self, rental_id: &str, force: bool) -> Result<()> {
        let rental_info = self
            .persistence
            .load_rental(rental_id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Rental not found"))?;

        // Already in terminal state — nothing to do
        if matches!(
            rental_info.state,
            RentalState::Stopped | RentalState::Failed
        ) {
            return Ok(());
        }

        // Stop container using the verifier SSH credentials
        let container_client = self.create_container_client(&rental_info.node_id).await?;

        self.deployment_manager
            .stop_container(&container_client, &rental_info.container_id, force)
            .await?;

        // Clean up extra mount storage if the provider declared a path
        if let Ok(Some(mount_path)) = self
            .persistence
            .get_node_extra_mount_path(&rental_info.node_id, &rental_info.bourse_provider_id)
            .await
        {
            self.cleanup_extra_mount_storage(&container_client, &mount_path, rental_id)
                .await;
        }

        // The stop may have taken minutes. Another path (the health monitor)
        // may have ended the rental meanwhile; its end time is the billing
        // finalize time and stays.
        let ended_here =
            Self::finish_stop(self.persistence.as_ref(), &rental_info, chrono::Utc::now()).await?;
        if !ended_here {
            tracing::info!(
                rental_id = %rental_id,
                "Rental ended by another path while it was being stopped; keeping its end time"
            );
        }

        // Clear rental metric
        let gpu_type = get_gpu_type(&rental_info.node_details);
        self.metrics.record_node_rental_status(
            &rental_info.node_id,
            &rental_info.bourse_provider_id,
            &gpu_type,
            false, // is_rented = false
        );
        tracing::debug!(
            "Cleared rental metric for node {} (provider: {}, gpu_type: {})",
            rental_info.node_id,
            rental_info.bourse_provider_id,
            gpu_type
        );

        Ok(())
    }

    /// Write the terminal `stopped` state only if no other path ended the
    /// rental first, and release the node only then (INVARIANT: the node
    /// becomes available again). Returns whether this call ended the rental.
    async fn finish_stop(
        persistence: &SimplePersistence,
        rental: &RentalInfo,
        now: chrono::DateTime<chrono::Utc>,
    ) -> Result<bool> {
        let changed = sqlx::query(
            "UPDATE rentals SET state = 'stopped', updated_at = ?
             WHERE id = ? AND state NOT IN ('stopped', 'failed')",
        )
        .bind(now.to_rfc3339())
        .bind(&rental.rental_id)
        .execute(persistence.pool())
        .await?
        .rows_affected();
        if changed == 0 {
            return Ok(false);
        }
        let _ = persistence
            .release_node(
                &rental.node_id,
                &rental.bourse_provider_id,
                &rental.rental_id,
            )
            .await;
        Ok(true)
    }

    /// Restart a rental's container
    pub async fn restart_rental(&self, rental_id: &str) -> Result<RentalRestartResponse> {
        let start_time = std::time::Instant::now();

        // Load rental info
        let rental_info = self
            .persistence
            .load_rental(rental_id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Rental not found: {}", rental_id))?;

        // Validate state - only Active rentals can be restarted
        if rental_info.state != RentalState::Active {
            return Err(anyhow::anyhow!(
                "Cannot restart rental in {} state. Only Active rentals can be restarted.",
                rental_info.state
            ));
        }

        tracing::info!(
            rental_id = %rental_id,
            node_id = %rental_info.node_id,
            container_id = %rental_info.container_id,
            "Restarting rental"
        );

        // Update state to Restarting
        let mut updated_rental = rental_info.clone();
        updated_rental.state = RentalState::Restarting;
        updated_rental.updated_at = chrono::Utc::now();
        self.persistence.save_rental(&updated_rental).await?;

        // Create container client and perform restart
        let container_client = match self.create_container_client(&rental_info.node_id).await {
            Ok(client) => client,
            Err(e) => {
                tracing::error!(
                    rental_id = %rental_id,
                    error = %e,
                    "Failed to create container client for restart"
                );
                updated_rental.state = RentalState::Failed;
                updated_rental.updated_at = chrono::Utc::now();
                self.persistence.save_rental(&updated_rental).await?;
                // INVARIANT: Release node claim on restart failure.
                let _ = self
                    .persistence
                    .release_node(
                        &rental_info.node_id,
                        &rental_info.bourse_provider_id,
                        rental_id,
                    )
                    .await;
                return Err(e);
            }
        };
        let restart_result = container_client
            .restart_container(&rental_info.container_id, 10)
            .await;

        // Update state based on result
        let final_state = match restart_result {
            Ok(_) => {
                tracing::info!(rental_id = %rental_id, "Successfully restarted rental");
                RentalState::Active
            }
            Err(ref e) => {
                tracing::error!(
                    rental_id = %rental_id,
                    error = %e,
                    "Failed to restart rental"
                );
                RentalState::Failed
            }
        };

        updated_rental.state = final_state.clone();
        updated_rental.updated_at = chrono::Utc::now();
        self.persistence.save_rental(&updated_rental).await?;

        // INVARIANT: Release node claim if restart failed and state is terminal.
        if matches!(final_state, RentalState::Failed) {
            let _ = self
                .persistence
                .release_node(
                    &rental_info.node_id,
                    &rental_info.bourse_provider_id,
                    rental_id,
                )
                .await;
        }

        // Return error if restart failed
        restart_result?;

        Ok(RentalRestartResponse {
            rental_id: rental_id.to_string(),
            status: final_state,
            message: "Container restarted successfully".to_string(),
            operation_duration_ms: start_time.elapsed().as_millis() as u64,
        })
    }

    /// Stream container logs
    pub async fn stream_logs(
        &self,
        rental_id: &str,
        follow: bool,
        tail_lines: Option<u32>,
    ) -> Result<tokio::sync::mpsc::Receiver<LogEntry>> {
        let rental_info = self
            .persistence
            .load_rental(rental_id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Rental not found"))?;

        let container_client = self.create_container_client(&rental_info.node_id).await?;

        self.log_streamer
            .stream_logs(
                &container_client,
                &rental_info.container_id,
                follow,
                tail_lines,
            )
            .await
    }

    pub async fn list_rentals(&self) -> Result<Vec<RentalInfo>> {
        let all_rentals = self.persistence.list_verifier_rentals().await?;

        // Filter out rentals from banned executors
        let mut available_rentals = Vec::new();
        for rental in all_rentals {
            // Check if node is banned
            if self
                .ban_manager
                .is_executor_banned(&rental.bourse_provider_id, &rental.node_id)
                .await
                .unwrap_or(false)
            {
                tracing::debug!(
                    "Filtering out rental {} from banned node {} (provider: {})",
                    rental.rental_id,
                    rental.node_id,
                    rental.bourse_provider_id
                );
                continue;
            }

            available_rentals.push(rental);
        }

        Ok(available_rentals)
    }
}

// ============================================================================
// Provider and node lifecycle
// ============================================================================
//
// What a provider's status does to running rentals (plan section 1):
//
// - `suspended`: no new rentals or verification (placement and discovery gate
//   on the status). Running rentals keep their management working until they
//   end; once a node's last rental ends, certificate issuance for it stops.
// - `draining` node: no new rentals; rentals run to completion, then the node
//   retires (and the API retires it once the verifier reports it idle).
// - `closed`: running rentals are stopped (certificates are still issued for
//   the stop); a rental whose stop fails three times is force-failed with
//   `updated_at = now` and its node released; the API finalizes billing from
//   that terminal status; then the provider's nodes retire once idle.

/// Stops a rental on behalf of the lifecycle pass
#[async_trait::async_trait]
pub trait RentalStopper: Send + Sync {
    /// Stop the rental and release its node; an error counts as a failed stop
    async fn stop(&self, rental_id: &str) -> Result<()>;

    /// Called after a rental was force-failed, to clear gauges
    fn rental_force_failed(&self, _rental: &RentalInfo) {}
}

#[async_trait::async_trait]
impl RentalStopper for RentalManager {
    async fn stop(&self, rental_id: &str) -> Result<()> {
        self.stop_rental(rental_id, false).await
    }

    fn rental_force_failed(&self, rental: &RentalInfo) {
        let gpu_type = get_gpu_type(&rental.node_details);
        self.metrics.record_node_rental_status(
            &rental.node_id,
            &rental.bourse_provider_id,
            &gpu_type,
            false,
        );
    }
}

/// Stop attempts before a rental of a closed provider is force-failed
pub const CLOSE_STOP_ATTEMPTS: u32 = 3;

/// Metadata key counting failed stops of a closed provider's rental
const CLOSE_STOP_FAILURES_KEY: &str = "close_stop_failures";

/// What one lifecycle pass did
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LifecycleReport {
    pub stopped: Vec<String>,
    pub stop_failed: Vec<String>,
    pub force_failed: Vec<String>,
    pub nodes_retired: usize,
}

/// Applies provider and node lifecycle effects to rentals and nodes
pub struct LifecycleController {
    persistence: Arc<SimplePersistence>,
    stopper: Arc<dyn RentalStopper>,
}

impl LifecycleController {
    pub fn new(persistence: Arc<SimplePersistence>, stopper: Arc<dyn RentalStopper>) -> Self {
        Self {
            persistence,
            stopper,
        }
    }

    /// Run a pass every `interval` until the task is dropped
    pub async fn run(self: Arc<Self>, interval: std::time::Duration) {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticker.tick().await;
            match self.run_pass(chrono::Utc::now()).await {
                Ok(report)
                    if !report.stopped.is_empty()
                        || !report.stop_failed.is_empty()
                        || !report.force_failed.is_empty()
                        || report.nodes_retired > 0 =>
                {
                    tracing::info!(
                        stopped = report.stopped.len(),
                        stop_failed = report.stop_failed.len(),
                        force_failed = report.force_failed.len(),
                        nodes_retired = report.nodes_retired,
                        "Provider lifecycle pass finished"
                    );
                }
                Ok(_) => {}
                Err(e) => tracing::error!(error = %e, "Provider lifecycle pass failed"),
            }
        }
    }

    /// One pass: stop (or force-fail) the rentals of closed providers, then
    /// retire idle nodes of closed providers and idle draining nodes
    pub async fn run_pass(&self, now: chrono::DateTime<chrono::Utc>) -> Result<LifecycleReport> {
        let mut report = LifecycleReport::default();

        let closed: std::collections::HashSet<String> = sqlx::query_scalar(
            "SELECT DISTINCT bourse_provider_id FROM nodes WHERE provider_status = 'closed'",
        )
        .fetch_all(self.persistence.pool())
        .await?
        .into_iter()
        .collect();

        if !closed.is_empty() {
            for rental in self.persistence.query_non_terminated_rentals().await? {
                if !closed.contains(&rental.bourse_provider_id) {
                    continue;
                }
                self.close_rental(rental, now, &mut report).await;
            }
        }

        report.nodes_retired = self.persistence.retire_idle_nodes(now).await?.len();
        Ok(report)
    }

    async fn close_rental(
        &self,
        rental: RentalInfo,
        now: chrono::DateTime<chrono::Utc>,
        report: &mut LifecycleReport,
    ) {
        match self.stopper.stop(&rental.rental_id).await {
            Ok(()) => {
                tracing::info!(
                    rental_id = %rental.rental_id,
                    bourse_provider_id = %rental.bourse_provider_id,
                    "Stopped a rental of a closed provider"
                );
                report.stopped.push(rental.rental_id);
            }
            Err(e) => {
                let failures = rental
                    .metadata
                    .get(CLOSE_STOP_FAILURES_KEY)
                    .and_then(|n| n.parse::<u32>().ok())
                    .unwrap_or(0)
                    + 1;
                tracing::warn!(
                    rental_id = %rental.rental_id,
                    bourse_provider_id = %rental.bourse_provider_id,
                    failures,
                    error = %e,
                    "Failed to stop a rental of a closed provider"
                );
                if failures >= CLOSE_STOP_ATTEMPTS {
                    match self.force_fail(rental.clone(), now).await {
                        Ok(true) => report.force_failed.push(rental.rental_id),
                        // Another path ended the rental first; its end time stands
                        Ok(false) => {}
                        Err(e) => {
                            tracing::error!(
                                rental_id = %rental.rental_id,
                                error = %e,
                                alert = true,
                                "Failed to force-fail a rental of a closed provider"
                            );
                            report.stop_failed.push(rental.rental_id);
                        }
                    }
                } else {
                    // Only the counter is written, and only while the rental is
                    // not terminal: the stop above can take minutes, and the
                    // health monitor may have ended the rental meanwhile
                    if let Err(e) = sqlx::query(
                        "UPDATE rentals
                         SET metadata = json_set(metadata, '$.close_stop_failures', ?)
                         WHERE id = ? AND state NOT IN ('stopped', 'failed')",
                    )
                    .bind(failures.to_string())
                    .bind(&rental.rental_id)
                    .execute(self.persistence.pool())
                    .await
                    {
                        tracing::error!(
                            rental_id = %rental.rental_id,
                            error = %e,
                            "Failed to count a failed stop"
                        );
                    }
                    report.stop_failed.push(rental.rental_id);
                }
            }
        }
    }

    /// End a rental whose node cannot be stopped: terminal `Failed` with
    /// `updated_at = now` (the API ends billing at that time), node released.
    ///
    /// The write is conditional on the rental still being non-terminal, so a
    /// rental another path (the health monitor, a customer stop) already ended
    /// keeps its real end time. Returns whether this call ended the rental; the
    /// node is released only then.
    pub async fn force_fail(
        &self,
        mut rental: RentalInfo,
        now: chrono::DateTime<chrono::Utc>,
    ) -> Result<bool> {
        let changed = sqlx::query(
            "UPDATE rentals
             SET state = 'failed', updated_at = ?,
                 metadata = json_set(metadata, '$.termination_reason', 'provider_closed_stop_failed')
             WHERE id = ? AND state NOT IN ('stopped', 'failed')",
        )
        .bind(now.to_rfc3339())
        .bind(&rental.rental_id)
        .execute(self.persistence.pool())
        .await?
        .rows_affected();
        if changed == 0 {
            tracing::info!(
                rental_id = %rental.rental_id,
                "Rental of a closed provider ended before it could be force-failed"
            );
            return Ok(false);
        }
        rental.state = RentalState::Failed;
        rental.updated_at = now;
        rental.metadata.insert(
            "termination_reason".to_string(),
            "provider_closed_stop_failed".to_string(),
        );
        self.persistence
            .release_node(
                &rental.node_id,
                &rental.bourse_provider_id,
                &rental.rental_id,
            )
            .await?;
        self.persistence
            .record_availability_event(
                crate::persistence::availability_log::AvailabilityEventRequest {
                    bourse_provider_id: rental.bourse_provider_id.clone(),
                    node_id: rental.node_id.clone(),
                    is_available: false,
                    is_rented: Some(false),
                    is_validated: false,
                    source: crate::persistence::availability_log::AvailabilitySource::StateChange,
                    source_metadata: Some("rental_force_failed".to_string()),
                    observed_at: now,
                },
            )
            .await;
        self.stopper.rental_force_failed(&rental);
        tracing::warn!(
            rental_id = %rental.rental_id,
            bourse_provider_id = %rental.bourse_provider_id,
            node_id = %rental.node_id,
            "Force-failed a rental of a closed provider after {} failed stops",
            CLOSE_STOP_ATTEMPTS
        );
        Ok(true)
    }
}

impl RentalManager {
    /// A lifecycle controller that stops rentals through this manager
    pub fn lifecycle_controller(self: &Arc<Self>) -> LifecycleController {
        LifecycleController::new(self.persistence.clone(), self.clone())
    }
}

impl Drop for RentalManager {
    fn drop(&mut self) {
        self.health_monitor.stop();
        if let Some(ref billing) = self.billing {
            billing.stop();
        }
        tracing::debug!("Stopped monitors for RentalManager");
    }
}

// #[cfg(test)]
// mod tests {
//     use super::*;

//     #[test]
//     fn test_parse_ssh_host() {
//         // Valid formats
//         assert_eq!(
//             parse_ssh_host("user@example.com:22").unwrap(),
//             "example.com"
//         );
//         assert_eq!(
//             parse_ssh_host("root@192.168.1.1:2222").unwrap(),
//             "192.168.1.1"
//         );
//         assert_eq!(parse_ssh_host("admin@host").unwrap(), "host");

//         // Invalid formats should return errors
//         assert!(parse_ssh_host("no-at-sign").is_err());
//         assert!(parse_ssh_host("@:22").is_err());
//         assert!(parse_ssh_host("user@").is_err());
//         assert!(parse_ssh_host("user@:22").is_err());
//         assert!(parse_ssh_host("").is_err());
//     }
// }

#[cfg(test)]
mod credential_plumbing_tests {
    use super::*;
    use crate::persistence::test_support::TestNode;
    use crate::ssh::node_credentials::credentials_for_tests_with;
    use basilica_common::identity::NodeId;

    async fn credentials_and_node(
        tweak: impl FnOnce(TestNode) -> TestNode,
    ) -> (tempfile::TempDir, Arc<NodeSshCredentials>, String) {
        let dir = tempfile::tempdir().unwrap();
        let persistence = Arc::new(SimplePersistence::for_testing().await.unwrap());
        let credentials = credentials_for_tests_with(dir.path(), persistence.clone(), |_| {});
        let node_id = NodeId::generate().to_string();
        tweak(TestNode::new("provider-a", &node_id).ip("93.184.216.20"))
            .insert(&persistence)
            .await
            .unwrap();
        let key = ssh_key::PrivateKey::random(
            &mut ssh_key::rand_core::OsRng,
            ssh_key::Algorithm::Ed25519,
        )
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
        (dir, credentials, node_id)
    }

    #[tokio::test]
    async fn rentals_connect_with_the_nodes_own_credentials() {
        let (_dir, credentials, node_id) = credentials_and_node(|n| n).await;
        let client = container_client_for_node(&credentials, &node_id)
            .await
            .unwrap();
        assert!(client.node_credentials().is_some());
        // The node's own key and certificate now exist; no static key does
        let node_dir = credentials.node_dir(node_id.parse().unwrap());
        assert!(node_dir.join("id_ed25519").exists());
        assert!(node_dir.join("id_ed25519-cert.pub").exists());
        assert!(credentials.pinned_client(Default::default()).is_pinned());
    }

    #[tokio::test]
    async fn a_retired_or_unknown_node_gets_no_rental_client() {
        let (_dir, credentials, retired) = credentials_and_node(|n| n.lifecycle("retired")).await;
        let error = container_client_for_node(&credentials, &retired)
            .await
            .err()
            .expect("retired");
        assert!(error.is_issuance_stopped());

        let error = container_client_for_node(&credentials, "not-a-node-id")
            .await
            .err()
            .expect("invalid id");
        assert!(!error.is_issuance_stopped());
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use crate::directory::store::tests::{node_for, snapshot};
    use basilica_common::bourse::ProviderStatus;
    use std::collections::HashMap;
    use std::sync::Mutex;

    struct ScriptedStopper {
        persistence: Arc<SimplePersistence>,
        /// Rentals whose stop always fails
        failing: Mutex<std::collections::HashSet<String>>,
        stops: Mutex<Vec<String>>,
        force_failed: Mutex<Vec<String>>,
        /// When set, a failing stop also ends the rental (as the health
        /// monitor does) at this time, before it returns its error
        ended_meanwhile_at: Mutex<Option<chrono::DateTime<chrono::Utc>>>,
    }

    impl ScriptedStopper {
        fn new(persistence: Arc<SimplePersistence>, failing: &[&str]) -> Arc<Self> {
            Arc::new(Self {
                persistence,
                failing: Mutex::new(failing.iter().map(|s| s.to_string()).collect()),
                stops: Mutex::new(Vec::new()),
                force_failed: Mutex::new(Vec::new()),
                ended_meanwhile_at: Mutex::new(None),
            })
        }
    }

    #[async_trait::async_trait]
    impl RentalStopper for ScriptedStopper {
        async fn stop(&self, rental_id: &str) -> Result<()> {
            self.stops.lock().unwrap().push(rental_id.to_string());
            if self.failing.lock().unwrap().contains(rental_id) {
                let ended_at = *self.ended_meanwhile_at.lock().unwrap();
                if let Some(ended_at) = ended_at {
                    sqlx::query("UPDATE rentals SET state = 'failed', updated_at = ? WHERE id = ?")
                        .bind(ended_at.to_rfc3339())
                        .bind(rental_id)
                        .execute(self.persistence.pool())
                        .await?;
                }
                anyhow::bail!("node unreachable");
            }
            // What stop_rental does: terminal state with updated_at, node released
            let mut rental = self.persistence.load_rental(rental_id).await?.unwrap();
            rental.state = RentalState::Stopped;
            rental.updated_at = chrono::Utc::now();
            self.persistence.save_rental(&rental).await?;
            self.persistence
                .release_node(&rental.node_id, &rental.bourse_provider_id, rental_id)
                .await?;
            Ok(())
        }

        fn rental_force_failed(&self, rental: &RentalInfo) {
            self.force_failed
                .lock()
                .unwrap()
                .push(rental.rental_id.clone());
        }
    }

    fn rental(rental_id: &str, node_id: &str, provider: &str) -> RentalInfo {
        RentalInfo {
            rental_id: rental_id.to_string(),
            node_id: node_id.to_string(),
            container_id: format!("container-{rental_id}"),
            ssh_session_id: "session".to_string(),
            ssh_credentials: "basilica@203.0.113.10:22".to_string(),
            state: RentalState::Active,
            created_at: chrono::Utc::now() - chrono::Duration::hours(2),
            updated_at: chrono::Utc::now() - chrono::Duration::hours(2),
            container_spec: ContainerSpec {
                image: "ubuntu".to_string(),
                environment: HashMap::new(),
                ports: vec![],
                resources: ResourceRequirements {
                    cpu_cores: 1.0,
                    memory_mb: 1024,
                    storage_mb: 1024,
                    gpu_count: 1,
                    gpu_types: vec![],
                },
                entrypoint: vec![],
                command: vec![],
                volumes: vec![],
                labels: HashMap::new(),
                capabilities: vec![],
                network: NetworkConfig {
                    mode: "bridge".to_string(),
                    dns: vec![],
                    extra_hosts: HashMap::new(),
                },
            },
            bourse_provider_id: provider.to_string(),
            node_details: crate::api::types::NodeDetails {
                id: node_id.to_string(),
                gpu_specs: vec![],
                cpu_specs: crate::api::types::CpuSpec {
                    cores: 8,
                    model: "cpu".to_string(),
                    memory_gb: 64,
                },
                location: None,
                network_speed: None,
                hourly_rate_cents: Some(100),
            },
            metadata: HashMap::new(),
        }
    }

    /// A provider with one claimed node that has a running rental
    async fn rented(provider_status: ProviderStatus) -> (Arc<SimplePersistence>, String, String) {
        let p = Arc::new(SimplePersistence::for_testing().await.unwrap());
        let mut node = node_for("auth0|p", "203.0.113.10");
        node.provider_status = provider_status;
        p.apply_directory_snapshot(&snapshot(1, vec![node.clone()], vec![]), chrono::Utc::now())
            .await
            .unwrap();
        let node_id = node.node_id.to_string();
        let rental_id = "rental-1".to_string();
        sqlx::query("UPDATE nodes SET verification_state = 'verified', active_rental_id = ?")
            .bind(&rental_id)
            .execute(p.pool())
            .await
            .unwrap();
        p.save_rental(&rental(&rental_id, &node_id, "auth0|p"))
            .await
            .unwrap();
        (p, node_id, rental_id)
    }

    async fn node_lifecycle(p: &SimplePersistence, node_id: &str) -> String {
        sqlx::query_scalar("SELECT lifecycle FROM nodes WHERE node_id = ?")
            .bind(node_id)
            .fetch_one(p.pool())
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn closing_a_provider_stops_its_rentals_and_then_retires_the_node() {
        let (p, node_id, rental_id) = rented(ProviderStatus::Closed).await;
        let stopper = ScriptedStopper::new(p.clone(), &[]);
        let controller = LifecycleController::new(p.clone(), stopper.clone());

        let report = controller.run_pass(chrono::Utc::now()).await.unwrap();

        assert_eq!(report.stopped, vec![rental_id.clone()]);
        assert_eq!(report.nodes_retired, 1);
        assert_eq!(node_lifecycle(&p, &node_id).await, "retired");
        let stored = p.load_rental(&rental_id).await.unwrap().unwrap();
        assert_eq!(stored.state, RentalState::Stopped);
    }

    #[tokio::test]
    async fn a_rental_whose_stop_fails_three_times_is_force_failed_with_updated_at_now() {
        let (p, node_id, rental_id) = rented(ProviderStatus::Closed).await;
        let stopper = ScriptedStopper::new(p.clone(), &["rental-1"]);
        let controller = LifecycleController::new(p.clone(), stopper.clone());
        let started = chrono::Utc::now();

        // Two failed stops leave the rental running and the node held
        for attempt in 1..=2 {
            let report = controller.run_pass(chrono::Utc::now()).await.unwrap();
            assert_eq!(
                report.stop_failed,
                vec![rental_id.clone()],
                "attempt {attempt}"
            );
            assert!(report.force_failed.is_empty());
            let stored = p.load_rental(&rental_id).await.unwrap().unwrap();
            assert_eq!(stored.state, RentalState::Active);
        }
        assert_eq!(node_lifecycle(&p, &node_id).await, "active");

        // The third failure force-fails it
        let report = controller.run_pass(chrono::Utc::now()).await.unwrap();
        assert_eq!(report.force_failed, vec![rental_id.clone()]);
        let stored = p.load_rental(&rental_id).await.unwrap().unwrap();
        assert_eq!(stored.state, RentalState::Failed);
        assert!(
            stored.updated_at >= started,
            "updated_at is the force-fail time"
        );
        assert_eq!(
            stored
                .metadata
                .get("termination_reason")
                .map(String::as_str),
            Some("provider_closed_stop_failed")
        );
        // The node is released and, with no rental left, retired in the same pass
        assert_eq!(report.nodes_retired, 1);
        assert_eq!(node_lifecycle(&p, &node_id).await, "retired");
        assert_eq!(
            stopper.force_failed.lock().unwrap().clone(),
            vec![rental_id]
        );
        let held: Option<String> = sqlx::query_scalar("SELECT active_rental_id FROM nodes")
            .fetch_one(p.pool())
            .await
            .unwrap();
        assert!(held.is_none());
    }

    #[tokio::test]
    async fn the_failure_count_survives_a_restart() {
        let (p, _node_id, rental_id) = rented(ProviderStatus::Closed).await;
        let stopper = ScriptedStopper::new(p.clone(), &["rental-1"]);
        LifecycleController::new(p.clone(), stopper.clone())
            .run_pass(chrono::Utc::now())
            .await
            .unwrap();
        // A fresh controller (a restarted verifier) reads the count from the rental
        let restarted = LifecycleController::new(p.clone(), stopper);
        restarted.run_pass(chrono::Utc::now()).await.unwrap();
        let report = restarted.run_pass(chrono::Utc::now()).await.unwrap();
        assert_eq!(report.force_failed, vec![rental_id]);
    }

    #[tokio::test]
    async fn a_suspended_providers_running_rental_is_left_to_finish() {
        let (p, node_id, rental_id) = rented(ProviderStatus::Suspended).await;
        let stopper = ScriptedStopper::new(p.clone(), &[]);
        let controller = LifecycleController::new(p.clone(), stopper.clone());

        let report = controller.run_pass(chrono::Utc::now()).await.unwrap();

        assert_eq!(report, LifecycleReport::default());
        assert!(stopper.stops.lock().unwrap().is_empty());
        assert_eq!(node_lifecycle(&p, &node_id).await, "active");
        let stored = p.load_rental(&rental_id).await.unwrap().unwrap();
        assert_eq!(stored.state, RentalState::Active);
        // ...but the suspended node takes no new rentals
        assert!(p
            .get_node_bid_candidates("H100", 1, 10_000, 10)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn a_draining_node_retires_only_after_its_last_rental_ends() {
        let (p, node_id, rental_id) = rented(ProviderStatus::Active).await;
        sqlx::query("UPDATE nodes SET lifecycle = 'draining'")
            .execute(p.pool())
            .await
            .unwrap();
        let controller = LifecycleController::new(p.clone(), ScriptedStopper::new(p.clone(), &[]));

        let report = controller.run_pass(chrono::Utc::now()).await.unwrap();
        assert_eq!(report.nodes_retired, 0);
        assert_eq!(node_lifecycle(&p, &node_id).await, "draining");

        // The rental ends normally (stop_rental releases the node)
        p.release_node(&node_id, "auth0|p", &rental_id)
            .await
            .unwrap();
        let report = controller.run_pass(chrono::Utc::now()).await.unwrap();
        assert_eq!(report.nodes_retired, 1);
        assert_eq!(node_lifecycle(&p, &node_id).await, "retired");
    }

    #[tokio::test]
    async fn rentals_of_other_providers_are_not_touched_by_a_close() {
        let (p, _node_id, rental_id) = rented(ProviderStatus::Active).await;
        let stopper = ScriptedStopper::new(p.clone(), &[]);
        let controller = LifecycleController::new(p.clone(), stopper.clone());
        let report = controller.run_pass(chrono::Utc::now()).await.unwrap();
        assert!(report.stopped.is_empty());
        let stored = p.load_rental(&rental_id).await.unwrap().unwrap();
        assert_eq!(stored.state, RentalState::Active);
    }

    #[tokio::test]
    async fn a_failed_stop_does_not_revive_a_rental_that_ended_meanwhile() {
        let (p, _node_id, rental_id) = rented(ProviderStatus::Closed).await;
        let stopper = ScriptedStopper::new(p.clone(), &["rental-1"]);
        let real_end = chrono::Utc::now() - chrono::Duration::minutes(30);
        *stopper.ended_meanwhile_at.lock().unwrap() = Some(real_end);
        let controller = LifecycleController::new(p.clone(), stopper.clone());

        // The health monitor ends the rental while the stop is running
        controller.run_pass(chrono::Utc::now()).await.unwrap();

        let stored = p.load_rental(&rental_id).await.unwrap().unwrap();
        assert_eq!(stored.state, RentalState::Failed);
        assert_eq!(stored.updated_at.timestamp(), real_end.timestamp());
        assert!(!stored.metadata.contains_key(CLOSE_STOP_FAILURES_KEY));
    }

    #[tokio::test]
    async fn force_fail_keeps_the_end_time_of_a_rental_that_ended_meanwhile() {
        let (p, node_id, rental_id) = rented(ProviderStatus::Closed).await;
        let mut loaded = p.load_rental(&rental_id).await.unwrap().unwrap();
        loaded
            .metadata
            .insert(CLOSE_STOP_FAILURES_KEY.to_string(), "2".to_string());
        p.save_rental(&loaded).await.unwrap();
        let stopper = ScriptedStopper::new(p.clone(), &["rental-1"]);
        let real_end = chrono::Utc::now() - chrono::Duration::minutes(30);
        *stopper.ended_meanwhile_at.lock().unwrap() = Some(real_end);
        let controller = LifecycleController::new(p.clone(), stopper.clone());

        let report = controller.run_pass(chrono::Utc::now()).await.unwrap();

        // The third failure would force-fail, but the rental already ended
        assert!(report.force_failed.is_empty());
        assert!(stopper.force_failed.lock().unwrap().is_empty());
        let stored = p.load_rental(&rental_id).await.unwrap().unwrap();
        assert_eq!(stored.state, RentalState::Failed);
        assert_eq!(stored.updated_at.timestamp(), real_end.timestamp());
        assert!(!stored.metadata.contains_key("termination_reason"));
        // The lifecycle pass did not release the node; that is the ending path's job
        let held: Option<String> =
            sqlx::query_scalar("SELECT active_rental_id FROM nodes WHERE node_id = ?")
                .bind(&node_id)
                .fetch_one(p.pool())
                .await
                .unwrap();
        assert_eq!(held.as_deref(), Some("rental-1"));
    }

    #[tokio::test]
    async fn a_successful_stop_does_not_overwrite_a_rental_that_ended_meanwhile() {
        let (p, node_id, rental_id) = rented(ProviderStatus::Active).await;
        let loaded = p.load_rental(&rental_id).await.unwrap().unwrap();
        // The stop began while the rental was active; the health monitor ends it
        let real_end = chrono::Utc::now() - chrono::Duration::minutes(30);
        sqlx::query("UPDATE rentals SET state = 'failed', updated_at = ? WHERE id = ?")
            .bind(real_end.to_rfc3339())
            .bind(&rental_id)
            .execute(p.pool())
            .await
            .unwrap();

        let ended_here = RentalManager::finish_stop(p.as_ref(), &loaded, chrono::Utc::now())
            .await
            .unwrap();

        assert!(!ended_here);
        let stored = p.load_rental(&rental_id).await.unwrap().unwrap();
        assert_eq!(stored.state, RentalState::Failed);
        assert_eq!(stored.updated_at.timestamp(), real_end.timestamp());
        // Not released here; the path that ended the rental owns that
        let held: Option<String> =
            sqlx::query_scalar("SELECT active_rental_id FROM nodes WHERE node_id = ?")
                .bind(&node_id)
                .fetch_one(p.pool())
                .await
                .unwrap();
        assert_eq!(held.as_deref(), Some("rental-1"));
    }

    #[tokio::test]
    async fn a_stop_ends_an_active_rental_and_releases_the_node() {
        let (p, node_id, rental_id) = rented(ProviderStatus::Active).await;
        let loaded = p.load_rental(&rental_id).await.unwrap().unwrap();

        let ended_here = RentalManager::finish_stop(p.as_ref(), &loaded, chrono::Utc::now())
            .await
            .unwrap();

        assert!(ended_here);
        let stored = p.load_rental(&rental_id).await.unwrap().unwrap();
        assert_eq!(stored.state, RentalState::Stopped);
        let held: Option<String> =
            sqlx::query_scalar("SELECT active_rental_id FROM nodes WHERE node_id = ?")
                .bind(&node_id)
                .fetch_one(p.pool())
                .await
                .unwrap();
        assert_eq!(held, None);
    }
}
