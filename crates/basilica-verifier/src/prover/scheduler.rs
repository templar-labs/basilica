//! # Verification Scheduler
//!
//! Manages the scheduling and lifecycle of verification tasks.
//! Implements Single Responsibility Principle by focusing only on task scheduling.

use super::discovery::ProviderDiscovery;
use super::types::{ProviderInfo, ValidationType};
use super::verification::VerificationEngine;
use crate::config::VerificationConfig;
use anyhow::Result;
use futures::stream::{self, StreamExt};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tokio::task::JoinHandle;
use tokio::time::interval;
use tracing::{debug, error, info, warn};
use uuid::Uuid;

#[derive(Clone)]
struct SchedulerSharedState {
    verification_handles:
        Arc<RwLock<HashMap<Uuid, JoinHandle<Result<super::verification::VerificationResult>>>>>,
    active_full_tasks: Arc<RwLock<HashMap<Uuid, VerificationTask>>>,
    active_lightweight_tasks: Arc<RwLock<HashMap<Uuid, VerificationTask>>>,
    /// Providers with a verification task running in either pipeline. Check
    /// and insert happen under one lock, so the two pipelines cannot both
    /// schedule the same provider in the same tick.
    reserved_providers: Arc<std::sync::Mutex<HashSet<String>>>,
}

/// A provider's slot in `reserved_providers`; dropping it frees the slot
/// (task completion, error, panic or abort alike).
struct ProviderReservation {
    reserved: Arc<std::sync::Mutex<HashSet<String>>>,
    bourse_provider_id: String,
}

impl Drop for ProviderReservation {
    fn drop(&mut self) {
        self.reserved
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&self.bourse_provider_id);
    }
}

impl SchedulerSharedState {
    /// Take the provider's slot, or `None` while another task holds it
    fn try_reserve_provider(&self, bourse_provider_id: &str) -> Option<ProviderReservation> {
        let mut reserved = self
            .reserved_providers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !reserved.insert(bourse_provider_id.to_string()) {
            return None;
        }
        Some(ProviderReservation {
            reserved: self.reserved_providers.clone(),
            bourse_provider_id: bourse_provider_id.to_string(),
        })
    }
}

impl SchedulerSharedState {
    fn new() -> Self {
        Self {
            verification_handles: Arc::new(RwLock::new(HashMap::new())),
            active_full_tasks: Arc::new(RwLock::new(HashMap::new())),
            active_lightweight_tasks: Arc::new(RwLock::new(HashMap::new())),
            reserved_providers: Arc::new(std::sync::Mutex::new(HashSet::new())),
        }
    }
}

pub struct VerificationScheduler {
    config: VerificationConfig,
    shared_state: SchedulerSharedState,
}

impl VerificationScheduler {
    pub fn new(config: VerificationConfig) -> Self {
        info!("[EVAL_FLOW] Initializing VerificationScheduler");
        Self {
            config,
            shared_state: SchedulerSharedState::new(),
        }
    }

    /// Start the verification scheduling loop
    pub async fn start(
        self,
        discovery: ProviderDiscovery,
        mut verification: VerificationEngine,
    ) -> Result<()> {
        let shared_state = self.shared_state.clone();
        let config = self.config.clone();
        let discovery = Arc::new(discovery);

        // Only initialize validation server if binary_validation is configured
        if config.binary_validation.is_some() {
            info!("Initializing validation binary server");
            verification
                .initialize_validation_server()
                .await
                .map_err(|e| {
                    error!("Failed to initialize validation server: {}", e);
                    e
                })?;
            info!("Validation binary server initialized successfully");
        } else {
            info!("Binary validation not configured - skipping validation server initialization");
        }

        // Initialize worker queue if enabled
        if config.enable_worker_queue {
            info!("Worker queue is enabled in config - initializing worker queue for decoupled execution");
            verification.init_worker_queue().await.map_err(|e| {
                error!("Failed to initialize worker queue: {}", e);
                e
            })?;
            info!("Worker queue initialized successfully");
        } else {
            info!("Worker queue is disabled in config - using direct execution mode");
        }

        let verification = Arc::new(verification);

        info!("Starting verification scheduler");
        info!(
            "Verification interval: {}s, Cleanup interval: {}s",
            config.verification_interval.as_secs(),
            900
        );

        // Full validation loop
        let full_shared_state = shared_state.clone();
        let full_config = config.clone();
        let full_discovery = discovery.clone();
        let full_verification = verification.clone();
        let full_loop = tokio::spawn(async move {
            let mut full_interval = interval(full_config.verification_interval);
            loop {
                tokio::select! {
                    _ = full_interval.tick() => {
                        if let Err(e) = run_full_validation(
                            &full_shared_state,
                            &full_config,
                            &full_discovery,
                            &full_verification,
                        ).await {
                            error!("Full validation cycle failed: {}", e);
                        }
                    }
                }
            }
        });

        // Lightweight validation loop
        let lightweight_shared_state = shared_state.clone();
        let lightweight_config = config.clone();
        let lightweight_discovery = discovery.clone();
        let lightweight_verification = verification.clone();
        let lightweight_loop = tokio::spawn(async move {
            let mut lightweight_interval = interval(lightweight_config.verification_interval);
            loop {
                tokio::select! {
                    _ = lightweight_interval.tick() => {
                        if let Err(e) = run_lightweight_validation(
                            &lightweight_shared_state,
                            &lightweight_config,
                            &lightweight_discovery,
                            &lightweight_verification,
                        ).await {
                            error!("Lightweight validation cycle failed: {}", e);
                        }
                    }
                }
            }
        });

        // Cleanup loop
        let cleanup_shared_state = shared_state.clone();
        let cleanup_verification = verification.clone();
        let cleanup_loop = tokio::spawn(async move {
            let mut cleanup_interval = tokio::time::interval(Duration::from_secs(900));
            loop {
                tokio::select! {
                    _ = cleanup_interval.tick() => {
                        cleanup_completed_verification_handles(&cleanup_shared_state).await;

                        info!("Running scheduled node cleanup for failed nodes");
                        match cleanup_verification.cleanup_failed_nodes_after_failures(2).await {
                            Ok(()) => info!("Node cleanup completed successfully"),
                            Err(e) => error!("Failed node cleanup failed: {}", e),
                        }
                    }
                }
            }
        });

        // Run all loops concurrently
        let (full_result, lightweight_result, cleanup_result) =
            tokio::join!(full_loop, lightweight_loop, cleanup_loop);

        if let Err(e) = full_result {
            error!("Full validation loop panicked: {}", e);
        }
        if let Err(e) = lightweight_result {
            error!("Lightweight validation loop panicked: {}", e);
        }
        if let Err(e) = cleanup_result {
            error!("Cleanup loop panicked: {}", e);
        }

        Ok(())
    }
}

async fn run_full_validation(
    shared_state: &SchedulerSharedState,
    config: &VerificationConfig,
    discovery: &ProviderDiscovery,
    verification: &VerificationEngine,
) -> Result<()> {
    info!("[EVAL_FLOW] Starting full validation cycle");
    let cycle_start = std::time::Instant::now();

    let discovered_providers = discovery.get_providers_for_verification().await?;
    if discovered_providers.is_empty() {
        return Ok(());
    }

    let in_verification = providers_in_verification(shared_state);
    let schedulable_providers: Vec<ProviderInfo> = discovered_providers
        .into_iter()
        .filter(|provider| can_schedule(&in_verification, provider, ValidationType::Full))
        .collect();

    if schedulable_providers.is_empty() {
        return Ok(());
    }

    let full_tasks = spawn_validation_pipeline(
        shared_state,
        config,
        schedulable_providers,
        verification,
        ValidationType::Full,
    )
    .await?;

    info!(
        "[EVAL_FLOW] Full validation cycle completed in {:?}: {} tasks",
        cycle_start.elapsed(),
        full_tasks
    );

    Ok(())
}

async fn run_lightweight_validation(
    shared_state: &SchedulerSharedState,
    config: &VerificationConfig,
    discovery: &ProviderDiscovery,
    verification: &VerificationEngine,
) -> Result<()> {
    info!("[EVAL_FLOW] Starting lightweight validation cycle");
    let cycle_start = std::time::Instant::now();

    let discovered_providers = discovery.get_providers_for_verification().await?;
    if discovered_providers.is_empty() {
        return Ok(());
    }

    let in_verification = providers_in_verification(shared_state);
    let schedulable_providers: Vec<ProviderInfo> = discovered_providers
        .into_iter()
        .filter(|provider| can_schedule(&in_verification, provider, ValidationType::Lightweight))
        .collect();

    if schedulable_providers.is_empty() {
        return Ok(());
    }

    let lightweight_tasks = spawn_validation_pipeline(
        shared_state,
        config,
        schedulable_providers,
        verification,
        ValidationType::Lightweight,
    )
    .await?;

    info!(
        "[EVAL_FLOW] Lightweight validation cycle completed in {:?}: {} tasks",
        cycle_start.elapsed(),
        lightweight_tasks
    );

    Ok(())
}

async fn spawn_validation_pipeline(
    shared_state: &SchedulerSharedState,
    config: &VerificationConfig,
    providers: Vec<ProviderInfo>,
    verification: &VerificationEngine,
    intended_strategy: ValidationType,
) -> Result<usize> {
    info!(
        intended_strategy = ?intended_strategy,
        "[EVAL_FLOW] Starting {:?} validation pipeline for {} providers",
        intended_strategy,
        providers.len()
    );

    let concurrency = config
        .max_concurrent_verifications
        .max(50)
        .min(providers.len());

    info!(
        intended_strategy = ?intended_strategy,
        configured_max = config.max_concurrent_verifications,
        effective_concurrency = concurrency,
        provider_count = providers.len(),
        "[EVAL_FLOW] Concurrency settings for {:?} validation pipeline",
        intended_strategy
    );

    let results: Vec<_> = stream::iter(providers)
        .map(|provider| {
            let shared_state = shared_state.clone();
            let verification = verification.clone();
            let config = config.clone();

            async move {
                let bourse_provider_id = provider.bourse_provider_id.to_string();
                let verification_task = VerificationTask {
                    bourse_provider_id: bourse_provider_id.clone(),
                    verification_type: VerificationType::AutomatedWithSsh,
                    intended_validation_strategy: intended_strategy,
                    created_at: chrono::Utc::now(),
                    timeout: config.challenge_timeout,
                };

                let result =
                    spawn_verification_task(&shared_state, verification_task, &verification).await;
                (bourse_provider_id, intended_strategy, result)
            }
        })
        .buffer_unordered(concurrency)
        .collect()
        .await;

    // Count successful spawns and log failures
    let mut tasks_spawned = 0;
    for (bourse_provider_id, strategy, result) in results {
        match result {
            Ok(true) => tasks_spawned += 1,
            Ok(false) => {}
            Err(e) => warn!(
                bourse_provider_id = %bourse_provider_id,
                intended_strategy = ?strategy,
                error = %e,
                "[EVAL_FLOW] Failed to spawn {:?} validation task",
                strategy
            ),
        }
    }

    info!(
        intended_strategy = ?intended_strategy,
        "[EVAL_FLOW] {:?} validation pipeline spawned {} tasks",
        intended_strategy, tasks_spawned
    );

    Ok(tasks_spawned)
}

async fn spawn_verification_task(
    shared_state: &SchedulerSharedState,
    task: VerificationTask,
    verification: &VerificationEngine,
) -> Result<bool> {
    let verification_engine = verification.clone();
    let has_worker_queue = verification_engine.has_worker_queue();
    spawn_reserved_task(
        shared_state,
        task,
        has_worker_queue,
        move |task| async move {
            verification_engine
                .execute_verification_workflow(&task)
                .await
        },
    )
    .await
}

/// Reserve the task's provider, then run `workflow` in a spawned task that
/// holds the reservation until it ends. Returns `false` when the provider
/// already has a task running. `workflow` is a seam so the reserve-then-spawn
/// step is testable without a `VerificationEngine`.
async fn spawn_reserved_task<F, Fut>(
    shared_state: &SchedulerSharedState,
    task: VerificationTask,
    has_worker_queue: bool,
    workflow: F,
) -> Result<bool>
where
    F: FnOnce(VerificationTask) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = Result<super::verification::VerificationResult>>
        + Send
        + 'static,
{
    // One task per provider across both pipelines, decided atomically
    let Some(reservation) = shared_state.try_reserve_provider(&task.bourse_provider_id) else {
        debug!(
            bourse_provider_id = %task.bourse_provider_id,
            intended_strategy = ?task.intended_validation_strategy,
            "[EVAL_FLOW] Provider already has a verification task running; not scheduling another"
        );
        return Ok(false);
    };
    let task_id = uuid::Uuid::new_v4();
    let active_tasks = match task.intended_validation_strategy {
        ValidationType::Full => &shared_state.active_full_tasks,
        ValidationType::Lightweight => &shared_state.active_lightweight_tasks,
    };

    info!(
        bourse_provider_id = %task.bourse_provider_id,
        task_id = %task_id,
        verification_type = ?task.verification_type,
        intended_strategy = ?task.intended_validation_strategy,
        has_worker_queue = has_worker_queue,
        "[EVAL_FLOW] Preparing to spawn verification task"
    );

    {
        let mut tasks_map = active_tasks.write().await;
        tasks_map.insert(task_id, task.clone());
        info!(
            "[EVAL_FLOW] Active {:?} validation tasks count: {}",
            task.intended_validation_strategy,
            tasks_map.len()
        );
    }

    let verification_handle = tokio::spawn(async move {
        // Held until the workflow ends, however it ends
        let _reservation = reservation;
        let workflow_start = std::time::Instant::now();
        info!(
            bourse_provider_id = %task.bourse_provider_id,
            task_id = %task_id,
                verification_type = ?task.verification_type,
            intended_strategy = ?task.intended_validation_strategy,
            workflow_start = ?workflow_start,
            has_worker_queue = has_worker_queue,
            "[EVAL_FLOW] Starting verification workflow",
        );

        let result = workflow(task.clone()).await;

        match result {
            Ok(verification_result) => {
                info!(
                    bourse_provider_id = %task.bourse_provider_id,
                    task_id = %task_id,
                    "[EVAL_FLOW] Automated verification completed for provider {} in {:?}: score={:.2} (task: {})",
                    task.bourse_provider_id, workflow_start.elapsed(), verification_result.overall_score, task_id
                );
                debug!(
                    bourse_provider_id = %task.bourse_provider_id,
                    task_id = %task_id,
                    "[EVAL_FLOW] Verification steps completed: {}",
                    verification_result.verification_steps.len()
                );
                for step in &verification_result.verification_steps {
                    debug!(
                        bourse_provider_id = %task.bourse_provider_id,
                        task_id = %task_id,
                        "[EVAL_FLOW]   Step: {} - {:?} - {}",
                        step.step_name, step.status, step.details
                    );
                }
                Ok(verification_result)
            }
            Err(e) => {
                error!(
                    bourse_provider_id = %task.bourse_provider_id,
                    task_id = %task_id,
                    "[EVAL_FLOW] Automated verification failed for provider {} after {:?} (task: {}): {}",
                    task.bourse_provider_id, workflow_start.elapsed(), task_id, e
                );
                Err(e)
            }
        }
    });

    {
        let mut verification_handles = shared_state.verification_handles.write().await;
        verification_handles.insert(task_id, verification_handle);
        debug!(
            task_id = %task_id,
            "[EVAL_FLOW] Tracking new verification handle for task {}",
            task_id
        );
        info!(
            "[EVAL_FLOW] Total verification handles tracked: {}",
            verification_handles.len()
        );
    }

    Ok(true)
}

/// Providers with a verification task running in either pipeline. A provider
/// is verified by one task at a time, so its nodes in verification never exceed
/// `per_provider_verification_concurrency`.
fn providers_in_verification(shared_state: &SchedulerSharedState) -> HashSet<String> {
    shared_state
        .reserved_providers
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

fn can_schedule(
    in_verification: &HashSet<String>,
    provider: &ProviderInfo,
    strategy: ValidationType,
) -> bool {
    let bourse_provider_id = provider.bourse_provider_id.as_str();
    if in_verification.contains(bourse_provider_id) {
        debug!(
            bourse_provider_id = %bourse_provider_id,
            intended_strategy = ?strategy,
            "[EVAL_FLOW] Cannot schedule {:?} validation for provider {} - already active",
            strategy, bourse_provider_id
        );
        return false;
    }
    true
}

async fn cleanup_completed_verification_handles(shared_state: &SchedulerSharedState) {
    let mut to_remove: Vec<Uuid> = Vec::new();
    {
        let handles = shared_state.verification_handles.read().await;
        for (id, handle) in handles.iter() {
            if handle.is_finished() {
                to_remove.push(*id);
            }
        }
    }
    if !to_remove.is_empty() {
        let mut full_tasks = shared_state.active_full_tasks.write().await;
        let mut lightweight_tasks = shared_state.active_lightweight_tasks.write().await;
        let mut handles = shared_state.verification_handles.write().await;
        for id in &to_remove {
            if let Some(h) = handles.remove(id) {
                if let Err(e) = h.await {
                    error!(
                        task_id = %id,
                        "[EVAL_FLOW] Verification task {} panicked: {}", id, e
                    );
                }
            }
            full_tasks.remove(id);
            lightweight_tasks.remove(id);
            debug!(
                task_id = %id,
                "[EVAL_FLOW] Removed completed verification task {} from active tracking",
                id
            );
        }
        debug!(
            "[EVAL_FLOW] Cleaned up {} completed verification tasks",
            to_remove.len()
        );
    }
}

/// Enhanced verification task structure
#[derive(Debug, Clone)]
pub struct VerificationTask {
    pub bourse_provider_id: String,
    pub verification_type: VerificationType,
    pub intended_validation_strategy: ValidationType,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub timeout: std::time::Duration,
}

/// Verification type specification
#[derive(Debug, Clone)]
pub enum VerificationType {
    Manual,
    AutomatedWithSsh,
    ScheduledRoutine,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn create_test_config(max_concurrent_full_validations: usize) -> VerificationConfig {
        VerificationConfig {
            verification_interval: Duration::from_secs(60),
            max_concurrent_verifications: 50,
            max_concurrent_full_validations,
            challenge_timeout: Duration::from_secs(120),
            min_score_threshold: 0.1,
            max_providers_per_round: 20,
            per_provider_verification_concurrency: 2,
            claim_probe_rate_per_minute: 60,
            claim_probe_per_provider_in_flight: 4,
            claim_probe_per_subnet_per_minute: 2,
            min_verification_interval: Duration::from_secs(1800),
            use_dynamic_discovery: true,
            discovery_timeout: Duration::from_secs(30),
            fallback_to_static: true,
            binary_validation: None, // Disabled in tests
            docker_validation: crate::config::DockerValidationConfig::default(),
            node_validation_interval: Duration::from_secs(6 * 3600),
            gpu_assignment_cleanup_ttl: Some(Duration::from_secs(120 * 60)),
            enable_worker_queue: false,
            storage_validation: crate::config::StorageValidationConfig::default(),
            node_groups: crate::config::NodeGroupConfig::default(),
        }
    }

    #[tokio::test]
    async fn test_scheduler_shared_state_initialization() {
        let shared_state = SchedulerSharedState::new();

        // Verify components are initialized
        assert_eq!(shared_state.verification_handles.read().await.len(), 0);
        assert_eq!(shared_state.active_full_tasks.read().await.len(), 0);
        assert_eq!(shared_state.active_lightweight_tasks.read().await.len(), 0);
    }

    fn provider(id: &str) -> ProviderInfo {
        ProviderInfo {
            bourse_provider_id: basilica_common::identity::BourseProviderId::new(id).unwrap(),
            last_verified: None,
            verification_score: 0.0,
        }
    }

    #[tokio::test]
    async fn a_provider_is_verified_by_one_task_across_both_pipelines() {
        let shared_state = SchedulerSharedState::new();
        let _busy = shared_state.try_reserve_provider("auth0|busy").unwrap();

        let in_verification = providers_in_verification(&shared_state);

        // A task for a provider blocks its other pipeline's task too, so the
        // provider's nodes in verification stay within the per-provider limit
        assert!(!can_schedule(
            &in_verification,
            &provider("auth0|busy"),
            ValidationType::Full
        ));
        assert!(can_schedule(
            &in_verification,
            &provider("auth0|idle"),
            ValidationType::Full
        ));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn both_pipelines_racing_for_one_provider_get_one_slot() {
        let shared_state = SchedulerSharedState::new();
        let barrier = Arc::new(tokio::sync::Barrier::new(2));

        let mut racers = Vec::new();
        for _ in 0..2 {
            let shared_state = shared_state.clone();
            let barrier = barrier.clone();
            racers.push(tokio::spawn(async move {
                // Both pipelines read the same pre-filter snapshot, then race
                let in_verification = providers_in_verification(&shared_state);
                assert!(can_schedule(
                    &in_verification,
                    &provider("auth0|a"),
                    ValidationType::Full
                ));
                barrier.wait().await;
                shared_state.try_reserve_provider("auth0|a")
            }));
        }
        let mut winners = Vec::new();
        for racer in racers {
            if let Some(reservation) = racer.await.unwrap() {
                winners.push(reservation);
            }
        }
        assert_eq!(winners.len(), 1);

        // The slot frees when the task's reservation drops
        drop(winners);
        assert!(shared_state.try_reserve_provider("auth0|a").is_some());
    }

    fn task_for(id: &str) -> VerificationTask {
        VerificationTask {
            bourse_provider_id: id.to_string(),
            verification_type: VerificationType::ScheduledRoutine,
            intended_validation_strategy: ValidationType::Full,
            created_at: chrono::Utc::now(),
            timeout: Duration::from_secs(60),
        }
    }

    #[tokio::test]
    async fn a_second_spawn_for_a_provider_with_a_running_task_returns_false() {
        let shared_state = SchedulerSharedState::new();
        let (release, gate) = tokio::sync::oneshot::channel::<()>();

        let first =
            spawn_reserved_task(&shared_state, task_for("auth0|a"), false, |_| async move {
                let _ = gate.await;
                Err(anyhow::anyhow!("test workflow ended"))
            })
            .await
            .unwrap();
        assert!(first);

        // The running task holds the provider's slot, in either pipeline
        let mut other_pipeline = task_for("auth0|a");
        other_pipeline.intended_validation_strategy = ValidationType::Lightweight;
        let second = spawn_reserved_task(&shared_state, other_pipeline, false, |_| async {
            Err(anyhow::anyhow!("must not run"))
        })
        .await
        .unwrap();
        assert!(!second);
        // Other providers are unaffected
        assert!(
            spawn_reserved_task(&shared_state, task_for("auth0|b"), false, |_| async {
                Err(anyhow::anyhow!("test workflow ended"))
            })
            .await
            .unwrap()
        );

        // Once the task ends, its slot frees
        release.send(()).unwrap();
        for _ in 0..100 {
            if shared_state.try_reserve_provider("auth0|a").is_some() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the provider's slot was never released");
    }

    #[tokio::test]
    async fn test_verification_scheduler_initialization() {
        let config = create_test_config(2);
        let scheduler = VerificationScheduler::new(config.clone());

        // Verify scheduler initializes properly
        assert_eq!(
            scheduler.config.max_concurrent_verifications,
            config.max_concurrent_verifications
        );
    }
}
