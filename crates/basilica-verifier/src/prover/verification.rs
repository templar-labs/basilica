//! # Verification Engine
//!
//! Handles the actual verification of provider nodes.
//! Implements Single Responsibility Principle by focusing only on verification logic.

use super::types::{NodeInfoDetailed, NodeVerificationResult, ValidationType};
use super::validation_states::{StateResult, ValidationState};
use super::validation_strategy::{ValidationNode, ValidationStrategy, ValidationStrategySelector};
use super::validation_worker::{ValidationWorkerQueue, WorkerQueueConfig};
use crate::config::VerificationConfig;
use crate::gpu::NodeGpuProfile;
use crate::metrics::VerifierMetrics;
use crate::persistence::{
    availability_log::{AvailabilityEventRequest, AvailabilitySource},
    entities::VerificationLog,
    gpu_profile_repository::GpuProfileRepository,
    SimplePersistence,
};
use crate::ssh::{CredentialPurpose, NodeSshCredentials, VerifierSshClient};
use anyhow::Result;
use basilica_common::identity::{BourseProviderId, NodeId};
use basilica_common::types::GpuCategory;
use chrono::Utc;
use futures::future::join_all;
use serde_json;
use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, error, info, warn};

#[derive(Clone)]
pub struct VerificationEngine {
    config: VerificationConfig,
    /// Database persistence for storing verification results
    persistence: Arc<SimplePersistence>,
    /// Whether to use dynamic discovery or fall back to static config
    use_dynamic_discovery: bool,
    /// Per-node keys, certificates and pinned host keys
    node_credentials: Option<Arc<NodeSshCredentials>>,
    /// Metrics for tracking rental status and other verifier metrics
    metrics: Option<Arc<VerifierMetrics>>,
    /// Validation strategy selector for determining validation approach
    validation_strategy_selector: Arc<ValidationStrategySelector>,
    /// Validation node for running validation strategies
    validation_node: Arc<tokio::sync::RwLock<ValidationNode>>,
    /// Optional worker queue for decoupled execution
    worker_queue: Option<Arc<ValidationWorkerQueue>>,
}

impl VerificationEngine {
    /// Execute complete automated verification workflow with SSH session management (specs-compliant)
    pub async fn execute_verification_workflow(
        &self,
        task: &super::scheduler::VerificationTask,
    ) -> Result<VerificationResult> {
        info!(
            bourse_provider_id = %task.bourse_provider_id,
            intended_strategy = ?task.intended_validation_strategy,
            "[EVAL_FLOW] Executing verification workflow for provider {} (intended strategy: {:?})",
            task.bourse_provider_id, task.intended_validation_strategy
        );

        let workflow_start = std::time::Instant::now();
        let mut verification_steps = Vec::new();

        // Step 1: Get the provider's claimed nodes from the node table
        let known_node_data = self
            .persistence
            .get_known_nodes_for_provider(&task.bourse_provider_id)
            .await?;
        let node_list =
            self.convert_db_data_to_node_info(known_node_data, &task.bourse_provider_id)?;

        info!(
            bourse_provider_id = %task.bourse_provider_id,
            node_count = node_list.len(),
            "[EVAL_FLOW] Found {} registered nodes for provider",
            node_list.len()
        );

        verification_steps.push(VerificationStep {
            step_name: "node_discovery".to_string(),
            status: StepStatus::Completed,
            duration: workflow_start.elapsed(),
            details: format!("Found {} nodes for verification", node_list.len()),
        });

        if node_list.is_empty() {
            info!(
                bourse_provider_id = %task.bourse_provider_id,
                intended_strategy = ?task.intended_validation_strategy,
                "[EVAL_FLOW] No nodes found for provider {}", task.bourse_provider_id
            );

            return Ok(VerificationResult {
                bourse_provider_id: task.bourse_provider_id.clone(),
                overall_score: 0.0,
                verification_steps,
                completed_at: chrono::Utc::now(),
                error: Some("No nodes found for provider".to_string()),
            });
        }

        // Route to worker queue if enabled
        if let Some(ref worker_queue) = self.worker_queue {
            info!(
                bourse_provider_id = %task.bourse_provider_id,
                node_count = node_list.len(),
                intended_strategy = ?task.intended_validation_strategy,
                "[EVAL_FLOW] Routing {} nodes to worker queue for provider {}",
                node_list.len(),
                task.bourse_provider_id
            );
            return self
                .route_to_worker_queue(
                    node_list,
                    task,
                    worker_queue,
                    &mut verification_steps,
                    workflow_start,
                )
                .await;
        }

        // Step 2: Execute SSH-based verification for each node
        let mut node_results = Vec::new();
        let mut nodes_skipped_for_strategy = 0;
        let total_nodes = node_list.len();

        info!(
            bourse_provider_id = %task.bourse_provider_id,
            node_count = total_nodes,
            intended_strategy = ?task.intended_validation_strategy,
            "[EVAL_FLOW] Starting nodes verification"
        );

        // Create futures for all node validations
        let validation_futures: Vec<_> = node_list
            .into_iter()
            .map(|node_info| {
                let self_clone = self.clone();
                let bourse_provider_id = task.bourse_provider_id.clone();
                let intended_strategy = task.intended_validation_strategy;

                async move {
                    info!(
                        bourse_provider_id = %bourse_provider_id,
                        node_id = %node_info.id,
                        intended_strategy = ?intended_strategy,
                        "[EVAL_FLOW] Starting verification for node"
                    );

                    // Set in-queue state for this specific node being validated
                    if let Some(ref metrics) = self_clone.validation_node.read().await.metrics() {
                        metrics.prometheus().set_node_validation_state(
                            &node_info.id.to_string(),
                            &bourse_provider_id,
                            intended_strategy,
                            ValidationState::InQueue,
                            StateResult::Current,
                        );
                    }

                    let result = self_clone
                        .verify_node(&node_info, &bourse_provider_id, intended_strategy)
                        .await;

                    (node_info, result)
                }
            })
            .collect();

        // Execute all validations concurrently
        let validation_results = join_all(validation_futures).await;

        // Process all validation results
        let mut success_count = 0usize;
        let mut failure_count = 0usize;
        for (node_info, result) in validation_results {
            match result {
                Ok(result) => {
                    let score = result.verification_score;
                    info!(
                        bourse_provider_id = %task.bourse_provider_id,
                        node_id = %node_info.id,
                        verification_score = score,
                        intended_strategy = ?task.intended_validation_strategy,
                        "[EVAL_FLOW] SSH verification completed"
                    );
                    node_results.push(result);
                    success_count += 1;
                    verification_steps.push(VerificationStep {
                        step_name: format!("ssh_verification_{}", node_info.id),
                        status: StepStatus::Completed,
                        duration: workflow_start.elapsed(),
                        details: format!("SSH verification completed, score: {score}"),
                    });
                }
                Err(e) if e.to_string().contains("Strategy mismatch") => {
                    nodes_skipped_for_strategy += 1;
                    debug!(
                        bourse_provider_id = %task.bourse_provider_id,
                        node_id = %node_info.id,
                        pipeline_type = ?task.intended_validation_strategy,
                        intended_strategy = ?task.intended_validation_strategy,
                        "[EVAL_FLOW] Node requires different validation type, will be handled by other pipeline"
                    );
                    verification_steps.push(VerificationStep {
                        step_name: format!("ssh_verification_{}", node_info.id),
                        status: StepStatus::Completed,
                        duration: workflow_start.elapsed(),
                        details: "Skipped - handled by other validation pipeline".to_string(),
                    });
                }
                Err(e) => {
                    error!(
                        bourse_provider_id = %task.bourse_provider_id,
                        node_id = %node_info.id,
                        error = %e,
                        intended_strategy = ?task.intended_validation_strategy,
                        "[EVAL_FLOW] verification failed"
                    );
                    failure_count += 1;
                    if crate::ssh::is_verifier_fault(&e) {
                        self.record_verifier_fault(&task.bourse_provider_id, &node_info, &e)
                            .await;
                    }
                    verification_steps.push(VerificationStep {
                        step_name: format!("ssh_verification_{}", node_info.id),
                        status: StepStatus::Failed,
                        duration: workflow_start.elapsed(),
                        details: format!("SSH verification error: {e}"),
                    });
                }
            }
        }
        info!(
            bourse_provider_id = %task.bourse_provider_id,
            intended_strategy = ?task.intended_validation_strategy,
            total_nodes = total_nodes,
            completed = success_count,
            failed = failure_count,
            skipped = nodes_skipped_for_strategy,
            "[EVAL_FLOW] Node validation results collected"
        );

        // Step 3: Calculate overall verification score
        let overall_score = if node_results.is_empty() {
            // Only return 0 if ALL nodes were skipped for strategy mismatch
            // If we have no results and all were skipped, this pipeline isn't responsible for this provider
            if nodes_skipped_for_strategy == total_nodes && total_nodes > 0 {
                debug!(
                    bourse_provider_id = %task.bourse_provider_id,
                    intended_strategy = ?task.intended_validation_strategy,
                    skipped_count = nodes_skipped_for_strategy,
                    pipeline_type = ?task.intended_validation_strategy,
                    "[EVAL_FLOW] All nodes require different validation type, score will come from other pipeline"
                );
            }
            0.0
        } else {
            let avg_score = node_results
                .iter()
                .map(|r| r.verification_score)
                .sum::<f64>()
                / node_results.len() as f64;

            info!(
                bourse_provider_id = %task.bourse_provider_id,
                intended_strategy = ?task.intended_validation_strategy,
                validated_count = node_results.len(),
                skipped_count = nodes_skipped_for_strategy,
                total_nodes = total_nodes,
                average_score = avg_score,
                pipeline_type = ?task.intended_validation_strategy,
                "[EVAL_FLOW] Validation completed for provider"
            );

            avg_score
        };

        // Step 4: Store individual node verification results
        for result in &node_results {
            self.store_node_verification_result(&task.bourse_provider_id, result)
                .await?;
        }

        verification_steps.push(VerificationStep {
            step_name: "result_storage".to_string(),
            status: StepStatus::Completed,
            duration: workflow_start.elapsed(),
            details: format!("Stored verification result with score: {overall_score:.2}"),
        });

        info!(
            bourse_provider_id = %task.bourse_provider_id,
            intended_strategy = ?task.intended_validation_strategy,
            validated_nodes = node_results.len(),
            skipped_nodes = nodes_skipped_for_strategy,
            total_nodes = total_nodes,
            pipeline_type = ?task.intended_validation_strategy,
            overall_score = overall_score,
            "[EVAL_FLOW] Verification workflow completed for provider {} in {:?}, score: {:.2} ({} of {} nodes validated in {} pipeline)",
            task.bourse_provider_id,
            workflow_start.elapsed(),
            overall_score,
            node_results.len(),
            total_nodes,
            match task.intended_validation_strategy {
                ValidationType::Full => "full",
                ValidationType::Lightweight => "lightweight",
            }
        );

        Ok(VerificationResult {
            bourse_provider_id: task.bourse_provider_id.clone(),
            overall_score,
            verification_steps,
            completed_at: chrono::Utc::now(),
            error: None,
        })
    }

    /// Route nodes to worker queue for parallel processing
    async fn route_to_worker_queue(
        &self,
        nodes: Vec<NodeInfoDetailed>,
        task: &super::scheduler::VerificationTask,
        worker_queue: &Arc<ValidationWorkerQueue>,
        verification_steps: &mut Vec<VerificationStep>,
        workflow_start: std::time::Instant,
    ) -> Result<VerificationResult> {
        // Publish all nodes to the appropriate queue
        let mut published_count = 0;
        let mut failed_count = 0;

        for node in nodes {
            match worker_queue.publish(node.clone(), task.clone()).await {
                Ok(_) => {
                    published_count += 1;
                    // Set in-queue state only for nodes successfully published to queue
                    if let Some(ref metrics) = self.validation_node.read().await.metrics() {
                        metrics.prometheus().set_node_validation_state(
                            &node.id.to_string(),
                            &task.bourse_provider_id,
                            task.intended_validation_strategy,
                            ValidationState::InQueue,
                            StateResult::Current,
                        );
                    }
                }
                Err(e) => {
                    warn!("Failed to publish node to queue: {}", e);
                    failed_count += 1;
                }
            }
        }

        verification_steps.push(VerificationStep {
            step_name: "queue_dispatch".to_string(),
            status: if failed_count == 0 {
                StepStatus::Completed
            } else {
                StepStatus::PartialSuccess
            },
            duration: workflow_start.elapsed(),
            details: format!(
                "Published {} nodes to queue ({} failed)",
                published_count, failed_count
            ),
        });

        // Return result indicating work was queued
        // Actual scores will be updated asynchronously by workers
        Ok(VerificationResult {
            bourse_provider_id: task.bourse_provider_id.clone(),
            overall_score: 0.0,
            verification_steps: verification_steps.clone(),
            completed_at: chrono::Utc::now(),
            error: if published_count == 0 {
                Some("Failed to publish any nodes to queue".to_string())
            } else {
                None
            },
        })
    }

    /// Record that a node was skipped for a fault of the verifier itself
    /// (credentials, local files). The top-level `verifier_fault` marker keeps
    /// the node's state and lets the state report say `verifier_fault`; it is
    /// never counted against the node. The error text stays in the logs.
    async fn record_verifier_fault(
        &self,
        bourse_provider_id: &str,
        node_info: &NodeInfoDetailed,
        error: &anyhow::Error,
    ) {
        let log = VerificationLog::new(
            node_info.id.to_string(),
            "ssh_automation".to_string(),
            0.0,
            false,
            serde_json::json!({
                "bourse_provider_id": bourse_provider_id,
                "node_id": node_info.id.to_string(),
                "verifier_fault": true,
                "failure_reasons": [],
                "verification_method": "ssh_automation",
            }),
            0,
            Some("verifier fault".to_string()),
        );
        if let Err(e) = self.persistence.create_verification_log(&log).await {
            error!(
                node_id = %node_info.id,
                error = %e,
                fault = %error,
                "Failed to record a verifier fault"
            );
        }
    }

    /// Store a node's verification result
    pub async fn store_node_verification_result(
        &self,
        bourse_provider_id: &str,
        node_result: &NodeVerificationResult,
    ) -> Result<()> {
        info!(
            bourse_provider_id = %bourse_provider_id,
            node_id = %node_result.node_id,
            verification_score = node_result.verification_score,
            validation_type = %node_result.validation_type,
            "Storing node verification result to database for provider {}, node {}: score={:.2}",
            bourse_provider_id, node_result.node_id, node_result.verification_score
        );

        // Create verification log entry for database storage
        let success = match node_result.validation_type {
            ValidationType::Lightweight => node_result.ssh_connection_successful,
            ValidationType::Full => {
                node_result.ssh_connection_successful && node_result.binary_validation_successful
            }
        };

        let verification_log = VerificationLog::new(
            node_result.node_id.to_string(),
            "ssh_automation".to_string(),
            node_result.verification_score,
            success,
            serde_json::json!({
                "bourse_provider_id": bourse_provider_id,
                "node_id": node_result.node_id.to_string(),
                "ssh_connection_successful": node_result.ssh_connection_successful,
                "binary_validation_successful": node_result.binary_validation_successful,
                "failure_reasons": node_result.failure_reasons,
                "verification_method": "ssh_automation",
                "node_result": node_result.node_result,
                "gpu_count": node_result.gpu_count,
                "score_details": {
                    "verification_score": node_result.verification_score,
                    "ssh_score": if node_result.ssh_connection_successful { 0.5 } else { 0.0 },
                    "binary_score": if node_result.binary_validation_successful { 0.5 } else { 0.0 }
                }
            }),
            node_result.execution_time.as_millis() as i64,
            if !node_result.ssh_connection_successful {
                Some("SSH connection failed".to_string())
            } else if node_result.validation_type == ValidationType::Full
                && !node_result.binary_validation_successful
            {
                Some(if node_result.failure_reasons.is_empty() {
                    "Binary validation failed".to_string()
                } else {
                    node_result.failure_reasons.join("; ")
                })
            } else {
                None
            },
        );

        let success = verification_log.success;

        // Set binary validation timestamp and score if this was a successful binary validation
        let (binary_validation_time, binary_validation_score) =
            if success && node_result.binary_validation_successful {
                (
                    Some(chrono::Utc::now().to_rfc3339()),
                    Some(node_result.verification_score),
                )
            } else {
                (None, None)
            };

        self.persistence
            .create_verification_log_with_binary_data(
                &verification_log,
                binary_validation_time,
                binary_validation_score,
            )
            .await
            .map_err(|e| {
                error!("Failed to store verification log: {}", e);
                anyhow::anyhow!("Database storage failed: {}", e)
            })?;

        let is_rented = self
            .persistence
            .has_active_rental(&node_result.node_id.to_string(), bourse_provider_id)
            .await
            .unwrap_or(false);

        self.persistence
            .record_availability_event(AvailabilityEventRequest {
                bourse_provider_id: bourse_provider_id.to_string(),
                node_id: node_result.node_id.to_string(),
                is_available: success,
                is_rented: Some(is_rented),
                is_validated: success,
                source: AvailabilitySource::Validation,
                source_metadata: Some(format!("validation_type={:?}", node_result.validation_type)),
                observed_at: Utc::now(),
            })
            .await;

        let status = match (success, &node_result.validation_type) {
            (false, _) => "offline".to_string(),
            (true, ValidationType::Full) => "online".to_string(),
            (true, ValidationType::Lightweight) => {
                if is_rented {
                    "online".to_string()
                } else {
                    self.persistence
                        .get_node_status(&verification_log.node_id, bourse_provider_id)
                        .await
                        .ok()
                        .flatten()
                        .unwrap_or_else(|| "verified".to_string())
                }
            }
        };

        info!(
            security = true,
            bourse_provider_id = %bourse_provider_id,
            node_id = %node_result.node_id,
            validation_type = %node_result.validation_type,
            new_status = %status,
            "Status update based on validation type"
        );

        // Use transaction to ensure atomic updates
        let mut tx = self.persistence.pool().begin().await?;

        // Update node status
        if let Err(e) = self
            .persistence
            .update_node_status_in_tx(
                &mut tx,
                &verification_log.node_id,
                bourse_provider_id,
                &status,
            )
            .await
        {
            warn!("Failed to update node health status: {}", e);
            tx.rollback().await?;
            return Err(anyhow::anyhow!("Failed to update node status: {}", e));
        }

        // escape plan, if verification failed, clean up GPU assignments
        if !(success
            || node_result.validation_type == ValidationType::Lightweight
                && node_result.ssh_connection_successful)
        {
            self.persistence
                .cleanup_gpu_assignments(
                    &verification_log.node_id,
                    bourse_provider_id,
                    Some(&mut tx),
                )
                .await?;
            tx.commit().await?;
            return Ok(());
        }

        tx.commit().await?;

        let gpu_infos = node_result
            .node_result
            .as_ref()
            .map(|er| er.gpu_infos.clone())
            .unwrap_or_default();

        match node_result.validation_type {
            ValidationType::Full => {
                info!(
                    security = true,
                    bourse_provider_id = %bourse_provider_id,
                    node_id = %node_result.node_id,
                    validation_type = "full",
                    gpu_count = gpu_infos.len(),
                    action = "processing_full_validation",
                    "Processing full validation for provider {}, node {}",
                    bourse_provider_id, node_result.node_id
                );

                self.persistence
                    .ensure_node_relationship(
                        bourse_provider_id,
                        &node_result.node_id.to_string(),
                        &node_result.node_ssh_endpoint,
                        &node_result.node_ip,
                        node_result.hourly_rate_cents,
                    )
                    .await?;

                self.persistence
                    .store_gpu_uuid_assignments(
                        bourse_provider_id,
                        &node_result.node_id.to_string(),
                        &gpu_infos,
                    )
                    .await?;

                // Node pricing is automatically stored via ensure_node_relationship above,
                // which receives hourly_rate_cents from NodeConnectionDetails during discovery

                // Create/update the GPU profile of this node after successful verification
                let gpu_repo = GpuProfileRepository::new(self.persistence.pool().clone());

                // Get actual GPU counts from the just-stored assignments
                let node_id_string = node_result.node_id.to_string();
                let gpu_counts = self
                    .persistence
                    .get_provider_gpu_uuid_assignments(bourse_provider_id)
                    .await?;
                let mut gpu_map: HashMap<String, u32> = HashMap::new();
                for (_, count, gpu_name, _) in gpu_counts
                    .into_iter()
                    .filter(|(assigned_node, ..)| *assigned_node == node_id_string)
                {
                    let category = GpuCategory::from_str(&gpu_name).unwrap();
                    let model = category.to_string();
                    *gpu_map.entry(model).or_insert(0) += count;
                }

                let existing_count = self
                    .persistence
                    .get_provider_verification_count(bourse_provider_id, 3)
                    .await?;
                let total_verification_count = existing_count + 1;

                let profile = NodeGpuProfile {
                    node_id: node_id_string,
                    bourse_provider_id: bourse_provider_id.to_string(),
                    gpu_counts: gpu_map,
                    total_score: node_result.verification_score,
                    verification_count: total_verification_count,
                    last_updated: Utc::now(),
                    last_successful_validation: Some(Utc::now()),
                };

                if let Err(e) = gpu_repo.upsert_gpu_profile(&profile).await {
                    warn!(
                            "Failed to update GPU profile for node {} after successful verification: {}",
                            node_result.node_id, e
                        );
                } else {
                    info!(
                        "Successfully updated GPU profile for node {}: {} GPUs",
                        node_result.node_id,
                        profile.gpu_counts.values().sum::<u32>()
                    );
                }

                // Set rental metrics for successfully validated nodes
                // Marking them as available (not rented)
                if success {
                    if let Some(ref metrics) = self.metrics {
                        // Extract GPU type from the first GPU found
                        let gpu_type = gpu_infos
                            .first()
                            .map(|gpu| {
                                let category = GpuCategory::from_str(&gpu.gpu_name).unwrap();
                                category.to_string()
                            })
                            .unwrap_or_else(|| "unknown".to_string());

                        metrics.prometheus().record_node_rental_status(
                            &node_result.node_id.to_string(),
                            bourse_provider_id,
                            &gpu_type,
                            false, // is_rented = false (available for rental)
                        );

                        debug!(
                            "Set rental metric for validated node {} (provider: {}, gpu_type: {}, rented: false)",
                            node_result.node_id, bourse_provider_id, gpu_type
                        );
                    }
                }
            }
            ValidationType::Lightweight => {
                info!(
                    security = true,
                    bourse_provider_id = %bourse_provider_id,
                    node_id = %node_result.node_id,
                    validation_type = "lightweight",
                    gpu_count = gpu_infos.len(),
                    action = "processing_lightweight_validation",
                    "Processing lightweight validation for provider {}, node {}",
                    bourse_provider_id, node_result.node_id
                );

                self.persistence
                    .update_gpu_assignment_timestamps(
                        bourse_provider_id,
                        &node_result.node_id.to_string(),
                        &gpu_infos,
                    )
                    .await?;
            }
        }

        info!(
            bourse_provider_id = %bourse_provider_id,
            node_id = %node_result.node_id,
            verification_score = node_result.verification_score,
            validation_type = %node_result.validation_type,
            "Node verification result successfully stored to database for provider {}, node {}: score={:.2}",
            bourse_provider_id, node_result.node_id, node_result.verification_score
        );

        Ok(())
    }

    /// Get whether dynamic discovery is enabled
    pub fn use_dynamic_discovery(&self) -> bool {
        self.use_dynamic_discovery
    }

    /// Get the node credentials manager
    pub fn node_credentials(&self) -> &Option<Arc<NodeSshCredentials>> {
        &self.node_credentials
    }

    /// Create VerificationEngine with SSH automation components (new preferred method)
    #[allow(clippy::too_many_arguments)]
    pub fn with_ssh_automation(
        config: VerificationConfig,
        ssh_client: Arc<VerifierSshClient>,
        persistence: Arc<SimplePersistence>,
        use_dynamic_discovery: bool,
        node_credentials: Option<Arc<NodeSshCredentials>>,
        metrics: Option<Arc<VerifierMetrics>>,
    ) -> Result<Self> {
        // Validate required components for dynamic discovery
        if use_dynamic_discovery && node_credentials.is_none() {
            return Err(anyhow::anyhow!(
                "Node SSH credentials are required when dynamic discovery is enabled"
            ));
        }

        let mut validation_node = ValidationNode::new(
            config.clone(),
            ssh_client.clone(),
            metrics.clone(),
            persistence.clone(),
        );
        if let Some(credentials) = &node_credentials {
            validation_node = validation_node.with_ssh_locations(
                super::validation_binary::NodeSshLocations::from_credentials(credentials),
            );
        }

        Ok(Self {
            config: config.clone(),
            persistence: persistence.clone(),
            use_dynamic_discovery,
            node_credentials: node_credentials.clone(),
            metrics,
            validation_strategy_selector: Arc::new(ValidationStrategySelector::new(
                config.clone(),
                persistence.clone(),
            )),
            validation_node: Arc::new(tokio::sync::RwLock::new(validation_node)),
            worker_queue: None, // Will be set separately if needed
        })
    }

    /// Initialize validation server mode
    pub async fn initialize_validation_server(&mut self) -> Result<()> {
        let Some(ref binary_config) = self.config.binary_validation else {
            info!("Binary validation not configured - skipping validation server initialization");
            return Ok(());
        };
        info!("Initializing validation server mode for VerificationEngine");
        let mut node = self.validation_node.write().await;
        node.initialize_server_mode(binary_config).await?;
        info!("Validation server mode initialized successfully");
        Ok(())
    }

    /// Shutdown validation server cleanly
    pub async fn shutdown_validation_server(&self) -> Result<()> {
        let node = self.validation_node.read().await;
        node.shutdown_server_mode().await
    }

    /// Check if SSH automation is properly configured
    pub fn is_ssh_automation_ready(&self) -> bool {
        self.node_credentials().is_some()
    }

    /// Get SSH automation status
    pub fn get_ssh_automation_status(&self) -> SshAutomationStatus {
        SshAutomationStatus {
            dynamic_discovery_enabled: self.use_dynamic_discovery(),
            credentials_available: self.node_credentials().is_some(),
        }
    }

    /// Get configuration summary for debugging
    pub fn get_config_summary(&self) -> String {
        format!(
            "VerificationEngine[dynamic_discovery={}, node_credentials={}, worker_queue={}]",
            self.use_dynamic_discovery(),
            self.node_credentials().is_some(),
            self.worker_queue.is_some()
        )
    }

    /// Get access to validation metrics
    pub async fn get_metrics(&self) -> Option<Arc<VerifierMetrics>> {
        self.validation_node.read().await.metrics().clone()
    }

    /// Set worker queue for decoupled execution
    pub fn set_worker_queue(&mut self, queue: Arc<ValidationWorkerQueue>) {
        self.worker_queue = Some(queue);
    }

    /// Check if worker queue is enabled
    pub fn has_worker_queue(&self) -> bool {
        self.worker_queue.is_some()
    }

    /// Initialize and start worker queue
    pub async fn init_worker_queue(&mut self) -> Result<()> {
        let config = WorkerQueueConfig::default();
        let queue = Arc::new(ValidationWorkerQueue::new(config, Arc::new(self.clone())));

        queue.start().await?;
        self.worker_queue = Some(queue);

        info!("Worker queue initialized and started");
        Ok(())
    }

    /// Clean up nodes that have consecutive failed validations
    /// This is called periodically (every 15 minutes) to remove nodes that:
    /// 1. Are offline and still have GPU assignments (immediate cleanup)
    /// 2. Have had 2+ consecutive failed validations with no successes (delete)
    /// 3. Have been offline for 30+ minutes (stale cleanup)
    pub async fn cleanup_failed_nodes_after_failures(
        &self,
        consecutive_failures_threshold: i32,
    ) -> Result<()> {
        let removed_nodes = self
            .persistence
            .cleanup_failed_nodes_after_failures(
                consecutive_failures_threshold,
                self.config.gpu_assignment_cleanup_ttl,
            )
            .await?;

        if let Some(ref metrics) = self.metrics {
            let prometheus = metrics.prometheus();
            for (bourse_provider_id, node_id) in removed_nodes {
                prometheus.reset_node_uptime_metrics(&bourse_provider_id, &node_id);
            }
        }

        Ok(())
    }

    /// Enhanced verify node with SSH automation and binary validation
    pub async fn verify_node(
        &self,
        node_info: &NodeInfoDetailed,
        bourse_provider_id: &str,
        intended_strategy: ValidationType,
    ) -> Result<NodeVerificationResult> {
        info!(
            bourse_provider_id = %bourse_provider_id,
            node_id = %node_info.id,
            "[EVAL_FLOW] Starting node verification"
        );

        // Step 1: Determine validation strategy
        let strategy = match self
            .validation_strategy_selector
            .determine_validation_strategy(&node_info.id.to_string(), bourse_provider_id)
            .await
        {
            Ok(s) => s,
            Err(e) => {
                error!(
                    bourse_provider_id = %bourse_provider_id,
                    node_id = %node_info.id,
                    error = %e,
                    "[EVAL_FLOW] Failed to determine validation strategy, defaulting to full"
                );
                super::validation_strategy::ValidationStrategy::Full
            }
        };
        debug!(
            bourse_provider_id = %bourse_provider_id,
            node_id = %node_info.id,
            determined_strategy = ?strategy,
            intended_strategy = ?intended_strategy,
            "[EVAL_FLOW] Validation strategy resolved"
        );

        // Strategy filtering: skip if strategy doesn't match pipeline
        let strategy_matches = matches!(
            (&strategy, &intended_strategy),
            (ValidationStrategy::Full, ValidationType::Full)
                | (
                    ValidationStrategy::Lightweight { .. },
                    ValidationType::Lightweight
                )
        );

        if !strategy_matches {
            debug!(
                node_id = %node_info.id,
                determined_strategy = ?strategy,
                intended = ?intended_strategy,
                "[EVAL_FLOW] Strategy mismatch - node needs different validation type"
            );

            return Err(anyhow::anyhow!(
                "Strategy mismatch: node needs different validation type"
            ));
        }

        // Step 2: Direct SSH connections to node, with the node's own key and
        // certificate. A credentials fault is the verifier's, not the node's:
        // the node is skipped for this cycle and nothing is recorded about it.
        let Some(ref node_credentials) = self.node_credentials else {
            return Err(anyhow::anyhow!("node SSH credentials are not available"));
        };
        let target = match node_credentials
            .credentials(node_info.id, CredentialPurpose::Verification)
            .await
        {
            Ok(target) => target,
            Err(e) => {
                if e.is_issuance_stopped() {
                    info!(
                        bourse_provider_id = %bourse_provider_id,
                        node_id = %node_info.id,
                        error = %e,
                        "[EVAL_FLOW] Skipping node: certificate issuance stopped"
                    );
                } else {
                    error!(
                        bourse_provider_id = %bourse_provider_id,
                        node_id = %node_info.id,
                        reason = "verifier_fault",
                        error = %e,
                        "[EVAL_FLOW] Skipping node: verifier fault obtaining SSH credentials"
                    );
                }
                return Err(anyhow::Error::new(e));
            }
        };
        let ssh_details = target.connection_details(Duration::from_secs(30));

        // Step 3: Execute validation based on strategy
        let result = match strategy {
            ValidationStrategy::Lightweight {
                previous_score,
                node_result,
                gpu_count,
                binary_validation_successful,
            } => {
                self.validation_node
                    .read()
                    .await
                    .execute_lightweight_validation(
                        bourse_provider_id,
                        node_info,
                        &ssh_details,
                        previous_score,
                        node_result,
                        gpu_count,
                        binary_validation_successful,
                        &self.config,
                    )
                    .await
            }
            ValidationStrategy::Full => {
                self.validation_node
                    .read()
                    .await
                    .execute_full_validation(
                        node_info,
                        &ssh_details,
                        self.config.binary_validation.as_ref(),
                        bourse_provider_id,
                    )
                    .await
            }
        }?;

        let mut result = result;
        // Past `rotation_deadline_hours` a node whose current-CA line is not
        // recorded gets `rotation_pending`, reachable or not and whether or not
        // the previous CA is still loaded (a reachable node can still be on the
        // previous CA, for example when its authorized_keys is read-only). A
        // successful connection with a current-CA certificate records the line.
        // It is added to the result of a validation that returned one; when the
        // strategy itself failed (`Err` above) there is no result to carry it.
        // It does not change `success`, the score or the availability record,
        // so it can appear on a successful result (WP-B's reason mapping must
        // let it override `ok`).
        match node_credentials
            .rotation_pending(node_info.id, result.ssh_connection_successful)
            .await
        {
            Ok(true) => {
                if !result
                    .failure_reasons
                    .iter()
                    .any(|reason| reason == "rotation_pending")
                {
                    result.failure_reasons.push("rotation_pending".to_string());
                }
            }
            Ok(false) => {}
            Err(e) => warn!(
                node_id = %node_info.id,
                error = %e,
                "could not check CA rotation progress"
            ),
        }

        Ok(result)
    }

    /// Convert database node data to NodeInfoDetailed
    fn convert_db_data_to_node_info(
        &self,
        db_data: Vec<(String, String, String, i32, String, u32)>,
        bourse_provider_id: &str,
    ) -> Result<Vec<NodeInfoDetailed>> {
        let mut nodes = Vec::new();

        for (node_id, ssh_endpoint, node_ip, gpu_count, status, hourly_rate_cents) in db_data {
            let node_id_parsed = NodeId::from_str(&node_id)
                .map_err(|e| anyhow::anyhow!("Invalid node ID '{}': {}", node_id, e))?;

            nodes.push(NodeInfoDetailed {
                id: node_id_parsed,
                bourse_provider_id: BourseProviderId::new(bourse_provider_id).map_err(|e| {
                    anyhow::anyhow!("Invalid provider ID '{}': {}", bourse_provider_id, e)
                })?,
                status,
                capabilities: if gpu_count > 0 {
                    vec!["gpu".to_string()]
                } else {
                    vec![]
                },
                node_ssh_endpoint: ssh_endpoint,
                node_ip,
                hourly_rate_cents,
            });
        }

        Ok(nodes)
    }

    /// The current node CA's public key line (the key providers trust)
    pub fn get_ssh_public_key(&self) -> Option<String> {
        self.node_credentials
            .as_ref()
            .and_then(|credentials| credentials.advertised_ca_public_keys().ok())
            .and_then(|keys| keys.into_iter().next())
    }
}

#[cfg(test)]
mod engine_behaviour_tests {
    use super::*;
    use crate::config::{AutomaticVerificationConfig, SshSessionConfig};
    use crate::persistence::availability_log::AvailabilityLogRepository;
    use crate::persistence::test_support::TestNode;
    use crate::persistence::SimplePersistence;
    use crate::prover::types::{
        BinaryCpuInfo, BinaryMemoryInfo, BinaryNetworkInfo, GpuInfo, NetworkInterface,
        SmUtilizationStats, ValidationDetails,
    };
    use crate::prover::verification_engine_builder::VerificationEngineBuilder;
    use std::str::FromStr;

    fn sample_node_result() -> crate::prover::types::NodeResult {
        use crate::prover::types::*;
        NodeResult {
            gpu_name: "NVIDIA A100".into(),
            gpu_uuid: "GPU-XYZ".into(),
            gpu_infos: vec![GpuInfo {
                index: 0,
                gpu_name: "NVIDIA A100".into(),
                gpu_uuid: "GPU-XYZ".into(),
                gpu_memory_gb: 80.0,
                computation_time_ns: 0,
                memory_bandwidth_gbps: 0.0,
                sm_utilization: SmUtilizationStats {
                    min_utilization: 0.0,
                    max_utilization: 0.0,
                    avg_utilization: 0.0,
                    per_sm_stats: vec![],
                },
                active_sms: 0,
                total_sms: 0,
                anti_debug_passed: true,
            }],
            cpu_info: BinaryCpuInfo {
                model: "AMD EPYC".into(),
                cores: 64,
                threads: 128,
                frequency_mhz: 0,
            },
            memory_info: BinaryMemoryInfo {
                total_gb: 256.0,
                available_gb: 0.0,
            },
            network_info: BinaryNetworkInfo {
                interfaces: vec![NetworkInterface {
                    name: "eth0".into(),
                    mac_address: "aa:bb".into(),
                    ip_addresses: vec!["10.0.0.2".into()],
                }],
            },
            cpu_pow: None,
            storage_pow: None,
            matrix_c: CompressedMatrix {
                rows: 0,
                cols: 0,
                data: vec![],
            },
            computation_time_ns: 0,
            checksum: [0u8; 32],
            sm_utilization: SmUtilizationStats {
                min_utilization: 0.0,
                max_utilization: 0.0,
                avg_utilization: 0.0,
                per_sm_stats: vec![],
            },
            active_sms: 0,
            total_sms: 0,
            memory_bandwidth_gbps: 0.0,
            anti_debug_passed: true,
            timing_fingerprint: 0,
        }
    }

    async fn create_test_engine() -> Result<(VerificationEngine, Arc<SimplePersistence>)> {
        let persistence = Arc::new(SimplePersistence::for_testing().await?);
        let config = VerificationConfig::test_default();
        let builder = VerificationEngineBuilder::new(
            config,
            AutomaticVerificationConfig::test_default(),
            SshSessionConfig::test_default(),
            persistence.clone(),
            None,
        );
        let engine = builder.build_for_testing().await?;
        Ok((engine, persistence))
    }

    async fn wait_for_availability_history(
        repo: &AvailabilityLogRepository,
        bourse_provider_id: &str,
        node_id: &str,
        expected_len: usize,
    ) -> Result<Vec<crate::persistence::availability_log::AvailabilityLogRow>> {
        for _ in 0..50 {
            let history = repo.row_history(bourse_provider_id, node_id).await?;
            if history.len() >= expected_len {
                return Ok(history);
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        Err(anyhow::anyhow!(
            "Timed out waiting for availability history for {bourse_provider_id}/{node_id}"
        ))
    }

    /// Insert a claimed, verified node for a provider and return its id
    async fn register_node(
        persistence: &SimplePersistence,
        bourse_provider_id: &str,
        host: &str,
        gpu_category: &str,
        gpu_count: u32,
    ) -> Result<String> {
        let node_id = NodeId::generate().to_string();
        TestNode::new(bourse_provider_id, &node_id)
            .ip(host)
            .gpus(gpu_count as i64)
            .category(gpu_category)
            .insert(persistence)
            .await
    }

    fn build_node_result_with_gpu_names(gpu_names: &[&str]) -> crate::prover::types::NodeResult {
        let mut node_result = sample_node_result();
        node_result.gpu_infos = gpu_names
            .iter()
            .enumerate()
            .map(|(index, gpu_name)| GpuInfo {
                index: index as u32,
                gpu_name: (*gpu_name).to_string(),
                gpu_uuid: format!("GPU-TEST-{index}"),
                gpu_memory_gb: 80.0,
                computation_time_ns: 0,
                memory_bandwidth_gbps: 0.0,
                sm_utilization: SmUtilizationStats {
                    min_utilization: 0.0,
                    max_utilization: 0.0,
                    avg_utilization: 0.0,
                    per_sm_stats: vec![],
                },
                active_sms: 0,
                total_sms: 0,
                anti_debug_passed: true,
            })
            .collect();

        if let Some(first_gpu) = node_result.gpu_infos.first() {
            node_result.gpu_name = first_gpu.gpu_name.clone();
            node_result.gpu_uuid = first_gpu.gpu_uuid.clone();
        } else {
            node_result.gpu_name = String::new();
            node_result.gpu_uuid = String::new();
        }

        node_result.cpu_info = BinaryCpuInfo {
            model: "AMD EPYC".to_string(),
            cores: 64,
            threads: 128,
            frequency_mhz: 0,
        };
        node_result.memory_info = BinaryMemoryInfo {
            total_gb: 256.0,
            available_gb: 128.0,
        };
        node_result.network_info = BinaryNetworkInfo {
            interfaces: vec![NetworkInterface {
                name: "eth0".to_string(),
                mac_address: "aa:bb".to_string(),
                ip_addresses: vec!["10.0.0.2".to_string()],
            }],
        };

        node_result
    }

    fn build_full_verification_result(
        node_id: &str,
        gpu_names: &[&str],
        validation_type: ValidationType,
    ) -> NodeVerificationResult {
        NodeVerificationResult {
            node_id: NodeId::from_str(node_id).expect("valid node id"),
            node_ssh_endpoint: "root@127.0.0.1:22".to_string(),
            node_ip: "127.0.0.1".to_string(),
            verification_score: 1.0,
            ssh_connection_successful: true,
            binary_validation_successful: true,
            node_result: Some(build_node_result_with_gpu_names(gpu_names)),
            failure_reasons: vec![],
            error: None,
            execution_time: Duration::from_secs(1),
            validation_details: ValidationDetails {
                ssh_test_duration: Duration::from_millis(10),
                binary_upload_duration: Duration::from_millis(10),
                binary_execution_duration: Duration::from_millis(10),
                total_validation_duration: Duration::from_millis(30),
                ssh_score: 1.0,
                binary_score: 1.0,
                combined_score: 1.0,
            },
            gpu_count: gpu_names.len() as u64,
            validation_type,
            hourly_rate_cents: 1200,
        }
    }

    #[tokio::test]
    async fn store_node_verification_result_sets_last_node_check_in_sqlite_format() -> Result<()> {
        let (engine, persistence) = create_test_engine().await?;
        let bourse_provider_id = "provider_207";
        let node_id =
            register_node(&persistence, bourse_provider_id, "93.184.216.7", "A100", 1).await?;

        let verification_result =
            build_full_verification_result(&node_id, &["NVIDIA A100"], ValidationType::Full);

        engine
            .store_node_verification_result(bourse_provider_id, &verification_result)
            .await?;

        let last_node_check: Option<String> = sqlx::query_scalar(
            "SELECT last_node_check
             FROM nodes
             WHERE bourse_provider_id = ? AND node_id = ?",
        )
        .bind(bourse_provider_id)
        .bind(&node_id)
        .fetch_one(persistence.pool())
        .await?;

        let timestamp = last_node_check.expect("last_node_check should be set");
        assert!(!timestamp.contains('T'));
        chrono::NaiveDateTime::parse_from_str(&timestamp, "%Y-%m-%d %H:%M:%S")
            .expect("timestamp should use SQLite datetime format");

        Ok(())
    }

    #[tokio::test]
    async fn store_node_verification_result_logs_availability_transitions() -> Result<()> {
        let (engine, persistence) = create_test_engine().await?;
        let bourse_provider_id = "provider_208";
        let node_id =
            register_node(&persistence, bourse_provider_id, "93.184.216.8", "A100", 1).await?;

        let success_result =
            build_full_verification_result(&node_id, &["NVIDIA A100"], ValidationType::Full);
        engine
            .store_node_verification_result(bourse_provider_id, &success_result)
            .await?;

        let repo = AvailabilityLogRepository::new(persistence.pool().clone());
        let mut history =
            wait_for_availability_history(&repo, bourse_provider_id, &node_id, 1).await?;
        assert_eq!(history.len(), 1);
        assert!(history[0].is_available);
        assert!(history[0].is_validated);
        assert!(history[0].is_current);
        assert_eq!(history[0].source, "validation");

        tokio::time::sleep(Duration::from_millis(5)).await;

        let mut failed_result =
            build_full_verification_result(&node_id, &["NVIDIA A100"], ValidationType::Full);
        failed_result.ssh_connection_successful = false;
        failed_result.binary_validation_successful = false;
        failed_result.failure_reasons = vec!["ssh_failed".to_string()];

        engine
            .store_node_verification_result(bourse_provider_id, &failed_result)
            .await?;

        history = wait_for_availability_history(&repo, bourse_provider_id, &node_id, 2).await?;
        assert_eq!(history.len(), 2);
        assert_eq!(
            history[0].row_expiration_at,
            Some(history[1].row_effective_at)
        );
        assert!(!history[0].is_current);
        assert!(!history[1].is_available);
        assert!(!history[1].is_validated);
        assert!(history[1].is_current);

        Ok(())
    }

    /// An engine with node credentials over `persistence`, and a node row
    async fn engine_with_credentials(
        dir: &std::path::Path,
        persistence: Arc<SimplePersistence>,
    ) -> Result<VerificationEngine> {
        let credentials = crate::ssh::node_credentials::credentials_for_tests_with(
            dir,
            persistence.clone(),
            |_| {},
        );
        VerificationEngineBuilder::new(
            VerificationConfig::test_default(),
            AutomaticVerificationConfig::test_default(),
            SshSessionConfig::test_default(),
            persistence,
            None,
        )
        .with_node_credentials(credentials)
        .build_for_testing()
        .await
    }

    fn node_info(node_id: &str, host: &str) -> NodeInfoDetailed {
        NodeInfoDetailed {
            id: NodeId::from_str(node_id).unwrap(),
            bourse_provider_id: BourseProviderId::new("provider-a").unwrap(),
            status: "online".to_string(),
            capabilities: vec!["gpu".to_string()],
            node_ssh_endpoint: format!("root@{host}:22"),
            node_ip: host.to_string(),
            hourly_rate_cents: 1200,
        }
    }

    async fn record_counts(persistence: &SimplePersistence, node_id: &str) -> (i64, i64) {
        let logs = sqlx::query_scalar("SELECT COUNT(*) FROM verification_logs WHERE node_id = ?")
            .bind(node_id)
            .fetch_one(persistence.pool())
            .await
            .unwrap();
        let availability =
            sqlx::query_scalar("SELECT COUNT(*) FROM availability_log WHERE node_id = ?")
                .bind(node_id)
                .fetch_one(persistence.pool())
                .await
                .unwrap();
        (logs, availability)
    }

    #[tokio::test]
    async fn a_credentials_fault_skips_the_node_and_records_nothing() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let persistence = Arc::new(SimplePersistence::for_testing().await?);
        let engine = engine_with_credentials(dir.path(), persistence.clone()).await?;
        // A claimed node with no pinned host key: the verifier cannot connect
        let node_id = register_node(&persistence, "provider-a", "93.184.216.30", "H100", 1).await?;

        let error = engine
            .verify_node(
                &node_info(&node_id, "93.184.216.30"),
                "provider-a",
                ValidationType::Full,
            )
            .await
            .expect_err("full is the strategy of a new node");
        assert!(crate::ssh::is_verifier_fault(&error), "{error:#}");

        // No verification log, no availability record, node status untouched
        assert_eq!(record_counts(&persistence, &node_id).await, (0, 0));
        let status = persistence.get_node_status(&node_id, "provider-a").await?;
        assert_eq!(status.as_deref(), Some("online"));
        Ok(())
    }

    #[tokio::test]
    async fn a_verifier_fault_is_logged_with_the_marker_and_never_counts_against_the_node(
    ) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let persistence = Arc::new(SimplePersistence::for_testing().await?);
        let engine = engine_with_credentials(dir.path(), persistence.clone()).await?;
        let node_id = register_node(&persistence, "provider-a", "93.184.216.32", "H100", 1).await?;

        engine
            .record_verifier_fault(
                "provider-a",
                &node_info(&node_id, "93.184.216.32"),
                &anyhow::anyhow!("no pinned host key"),
            )
            .await;

        let details: String = sqlx::query_scalar(
            "SELECT details FROM verification_logs WHERE node_id = ? AND success = 0",
        )
        .bind(&node_id)
        .fetch_one(persistence.pool())
        .await?;
        let details: serde_json::Value = serde_json::from_str(&details)?;
        assert!(crate::directory::store::is_verifier_fault(&details));
        // The error text is not stored
        assert!(!details.to_string().contains("pinned host key"));
        Ok(())
    }

    #[tokio::test]
    async fn a_stopped_issuance_skips_the_node_without_a_fault() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let persistence = Arc::new(SimplePersistence::for_testing().await?);
        let engine = engine_with_credentials(dir.path(), persistence.clone()).await?;
        let node_id = NodeId::generate().to_string();
        TestNode::new("provider-a", &node_id)
            .ip("93.184.216.31")
            .provider_status("suspended")
            .insert(&persistence)
            .await?;

        let error = engine
            .verify_node(
                &node_info(&node_id, "93.184.216.31"),
                "provider-a",
                ValidationType::Full,
            )
            .await
            .expect_err("a suspended provider's node is not verified");
        assert!(!crate::ssh::is_verifier_fault(&error), "{error:#}");
        assert_eq!(
            crate::ssh::issuance_stop_reason(&error),
            Some(crate::ssh::IssuanceStopReason::ProviderSuspended)
        );
        assert_eq!(record_counts(&persistence, &node_id).await, (0, 0));
        Ok(())
    }

    #[tokio::test]
    async fn the_engine_without_node_credentials_connects_to_nothing() -> Result<()> {
        let (engine, persistence) = create_test_engine().await?;
        let node_id = register_node(&persistence, "provider-a", "93.184.216.32", "H100", 1).await?;
        let error = engine
            .verify_node(
                &node_info(&node_id, "93.184.216.32"),
                "provider-a",
                ValidationType::Full,
            )
            .await
            .expect_err("no credentials");
        assert!(error.to_string().contains("credentials"), "{error:#}");
        assert!(!engine.is_ssh_automation_ready());
        assert!(engine.get_ssh_public_key().is_none());
        Ok(())
    }

    #[tokio::test]
    async fn the_engine_advertises_the_node_ca_as_its_public_key() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let persistence = Arc::new(SimplePersistence::for_testing().await?);
        let engine = engine_with_credentials(dir.path(), persistence).await?;
        let key = engine.get_ssh_public_key().expect("a CA key");
        assert!(key.starts_with("ssh-ed25519 "));
        assert!(engine.is_ssh_automation_ready());
        assert!(engine
            .get_config_summary()
            .contains("node_credentials=true"));
        Ok(())
    }
}

/// SSH automation status information
#[derive(Debug, Clone)]
pub struct SshAutomationStatus {
    pub dynamic_discovery_enabled: bool,
    pub credentials_available: bool,
}

impl std::fmt::Display for SshAutomationStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SSH Automation Status[dynamic={}, node_credentials={}]",
            self.dynamic_discovery_enabled, self.credentials_available
        )
    }
}

/// Verification step tracking
#[derive(Debug, Clone)]
pub struct VerificationStep {
    pub step_name: String,
    pub status: StepStatus,
    pub duration: Duration,
    pub details: String,
}

/// Step status tracking
#[derive(Debug, Clone)]
pub enum StepStatus {
    Pending,
    InProgress,
    Completed,
    Failed,
    PartialSuccess,
}

/// Enhanced verification result structure
#[derive(Debug, Clone)]
pub struct VerificationResult {
    pub bourse_provider_id: String,
    pub overall_score: f64,
    pub verification_steps: Vec<VerificationStep>,
    pub completed_at: chrono::DateTime<chrono::Utc>,
    pub error: Option<String>,
}
