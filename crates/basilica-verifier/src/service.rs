use crate::api::ApiHandler;
use crate::basilica_api::{BasilicaApiClient, EnvServiceTokens, ServiceTokens};
use crate::config::VerifierConfig;
use crate::directory::claim_probe::{ClaimProbeScheduler, ProbeLimits, SshClaimProber};
use crate::directory::state_report::{NodeStateReporter, DEFAULT_REPORT_INTERVAL};
use crate::directory::sync::DirectorySync;
use crate::directory::{ApiNodeDirectory, NodeDirectory};
use crate::gpu::GpuScoringEngine;
use crate::incentive::cu_generator::CuGenerator;
use crate::incentive::gpu_profile_scorer::GpuProfileScorer;
use crate::metrics::VerifierMetrics;
use crate::persistence::cleanup_task::CleanupTask;
use crate::persistence::gpu_profile_repository::GpuProfileRepository;
use crate::persistence::SimplePersistence;
use crate::prover::{NodeProver, NodeProverParams};
use crate::rental::LifecycleController;
use crate::ssh::NodeSshCredentials;

use anyhow::{Context, Result};
use basilica_common::MemoryStorage;
use reqwest::Client;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration as StdDuration, SystemTime};
use sysinfo::{Pid, ProcessesToUpdate, System};
use tokio::signal;
use tokio::task::JoinHandle;
use tracing::{debug, error, info};

/// Baseline price cache TTL. Formerly `bidding.price_cache_ttl_secs`; the bidding
/// config left with the chain code, and 60s was its default.
const BASELINE_PRICE_CACHE_TTL: StdDuration = StdDuration::from_secs(60);

/// Main verifier service that manages all verifier components and their lifecycle
pub struct VerifierService {
    config: VerifierConfig,
}

/// How often provider close and node drain effects are applied to rentals
const LIFECYCLE_PASS_INTERVAL: StdDuration = StdDuration::from_secs(30);

/// How often node certificates are renewed
const CERTIFICATE_RENEWAL_INTERVAL: StdDuration = StdDuration::from_secs(300);

struct RuntimeHandles {
    /// Directory sync, claim probes, state reports, lifecycle and certificate renewal
    node_lifecycle_tasks: Vec<JoinHandle<()>>,
    scoring_task: JoinHandle<()>,
    node_prover_task: JoinHandle<()>,
    api_handler_task: JoinHandle<()>,
    cleanup_task: Option<JoinHandle<()>>,
    cu_generator_task: Option<JoinHandle<()>>,
}

struct TaskInputs {
    directory_sync: Arc<DirectorySync>,
    claim_probes: Arc<ClaimProbeScheduler>,
    state_reporter: Arc<NodeStateReporter>,
    lifecycle: Option<Arc<LifecycleController>>,
    node_credentials: Arc<NodeSshCredentials>,
    gpu_profile_scorer: Arc<GpuProfileScorer>,
    prover: NodeProver,
    api_handler: ApiHandler,
    persistence: Arc<SimplePersistence>,
    gpu_profile_repo: Arc<GpuProfileRepository>,
    api_client: Arc<BasilicaApiClient>,
}

impl VerifierService {
    /// Create a new verifier service instance
    pub fn new(config: VerifierConfig) -> Self {
        Self { config }
    }

    /// Start the verifier with all its components
    pub async fn start(&self) -> Result<()> {
        let storage = self.init_storage().await?;
        let persistence_arc = self.init_persistence().await?;
        let gpu_profile_repo = Arc::new(GpuProfileRepository::new(persistence_arc.pool().clone()));
        let verifier_metrics = self.init_metrics(persistence_arc.clone()).await?;

        // One credentials manager for every component that opens SSH connections
        let node_credentials = Arc::new(NodeSshCredentials::new(
            self.config.ssh.clone(),
            PathBuf::from(&self.config.storage.data_dir),
            persistence_arc.clone(),
        )?);

        let tokens: Arc<dyn ServiceTokens> = Arc::new(EnvServiceTokens::new(
            self.config.directory.directory_token_env.clone(),
            self.config.directory.ledger_token_env.clone(),
        ));
        let api_client = Arc::new(BasilicaApiClient::new(
            self.config.api_endpoint.clone(),
            tokens,
            self.config.billing.timeout_secs,
            BASELINE_PRICE_CACHE_TTL,
        )?);

        let gpu_profile_scorer = self.build_gpu_profile_scorer(
            persistence_arc.clone(),
            gpu_profile_repo.clone(),
            verifier_metrics.as_ref(),
        );

        let mut api_handler = self
            .build_api_handler(
                persistence_arc.clone(),
                gpu_profile_repo.clone(),
                storage.clone(),
            )
            .with_node_credentials(node_credentials.clone());

        let directory: Arc<dyn NodeDirectory> = Arc::new(ApiNodeDirectory::new(api_client.clone()));
        let directory_sync = Arc::new(
            DirectorySync::new(
                directory,
                persistence_arc.clone(),
                self.config.directory.sync_interval,
            )
            .with_credentials(node_credentials.clone()),
        );
        let claim_probes = Arc::new(ClaimProbeScheduler::new(
            persistence_arc.clone(),
            Arc::new(SshClaimProber::new(node_credentials.clone())),
            api_client.clone(),
            ProbeLimits::from(&self.config.verification),
            directory_sync.wake_handle(),
        ));
        let state_reporter = Arc::new(
            NodeStateReporter::new(
                persistence_arc.clone(),
                api_client.clone(),
                DEFAULT_REPORT_INTERVAL,
            )
            .with_rotation_watch(
                i64::try_from(self.config.ssh.rotation_deadline_hours)
                    .ok()
                    .and_then(chrono::Duration::try_hours)
                    .unwrap_or(chrono::Duration::MAX),
                node_credentials.current_ca_fingerprint(),
            ),
        );

        let prover = self.init_node_prover(
            persistence_arc.clone(),
            node_credentials.clone(),
            verifier_metrics.as_ref(),
        )?;

        let rental_manager = self
            .init_rental_manager(
                persistence_arc.clone(),
                node_credentials.clone(),
                verifier_metrics.as_ref(),
            )
            .await?
            .map(Arc::new);

        let lifecycle = match rental_manager {
            Some(rental_manager) => {
                let lifecycle = Arc::new(rental_manager.lifecycle_controller());
                api_handler = api_handler.with_rental_manager(rental_manager);
                Some(lifecycle)
            }
            None => {
                tracing::warn!(
                    "Provider close effects on rentals are disabled: the rental manager is not running; idle nodes are still retired"
                );
                None
            }
        };

        info!("All components initialized successfully");

        let handles = self
            .spawn_tasks(TaskInputs {
                directory_sync,
                claim_probes,
                state_reporter,
                lifecycle,
                node_credentials: node_credentials.clone(),
                gpu_profile_scorer,
                prover,
                api_handler,
                persistence: persistence_arc.clone(),
                gpu_profile_repo: gpu_profile_repo.clone(),
                api_client,
            })
            .await;

        info!("Verifier started successfully - all services running");
        signal::ctrl_c().await?;
        info!("Shutdown signal received, stopping verifier...");

        self.shutdown(handles);

        info!("Verifier shutdown complete");
        Ok(())
    }

    async fn init_storage(&self) -> Result<MemoryStorage> {
        let storage_path =
            PathBuf::from(&self.config.storage.data_dir).join("verifier_storage.json");
        MemoryStorage::with_file(storage_path).await
    }

    fn resolve_db_path(&self) -> Result<String> {
        let db_url = &self.config.database.url;
        let db_path = if let Some(stripped) = db_url.strip_prefix("sqlite:") {
            stripped
        } else {
            db_url
        };
        debug!("Database URL: {}", db_url);
        debug!("Database path: {}", db_path);
        if let Some(parent) = std::path::Path::new(db_path).parent() {
            debug!("Creating directory: {:?}", parent);
            std::fs::create_dir_all(parent)?;
        }
        Ok(db_path.to_string())
    }

    async fn init_persistence(&self) -> Result<Arc<SimplePersistence>> {
        let db_path = self.resolve_db_path()?;
        let persistence = SimplePersistence::new(&db_path).await?;
        persistence.run_migrations().await?;
        Ok(Arc::new(persistence))
    }

    async fn init_metrics(
        &self,
        persistence: Arc<SimplePersistence>,
    ) -> Result<Option<VerifierMetrics>> {
        if !self.config.metrics.enabled {
            return Ok(None);
        }
        let metrics = VerifierMetrics::new(self.config.metrics.clone(), persistence)?;
        metrics.start_server().await?;
        info!("Verifier metrics server started with GPU metrics collection");
        Ok(Some(metrics))
    }

    fn build_gpu_profile_scorer(
        &self,
        persistence: Arc<SimplePersistence>,
        gpu_profile_repo: Arc<GpuProfileRepository>,
        verifier_metrics: Option<&VerifierMetrics>,
    ) -> Arc<GpuProfileScorer> {
        let gpu_scoring_engine = if let Some(metrics) = verifier_metrics {
            Arc::new(GpuScoringEngine::with_metrics(
                gpu_profile_repo,
                persistence.clone(),
                Arc::new(metrics.clone()),
            ))
        } else {
            Arc::new(GpuScoringEngine::new(gpu_profile_repo, persistence.clone()))
        };
        Arc::new(GpuProfileScorer::new(persistence, gpu_scoring_engine))
    }

    fn build_api_handler(
        &self,
        persistence: Arc<SimplePersistence>,
        gpu_profile_repo: Arc<GpuProfileRepository>,
        storage: MemoryStorage,
    ) -> ApiHandler {
        ApiHandler::new(
            self.config.api.clone(),
            persistence,
            gpu_profile_repo,
            storage,
            self.config.clone(),
        )
    }

    fn init_node_prover(
        &self,
        persistence: Arc<SimplePersistence>,
        node_credentials: Arc<NodeSshCredentials>,
        verifier_metrics: Option<&VerifierMetrics>,
    ) -> Result<NodeProver> {
        NodeProver::new(NodeProverParams {
            config: self.config.verification.clone(),
            automatic_config: self.config.automatic_verification.clone(),
            ssh_session_config: self.config.ssh_session.clone(),
            persistence,
            node_credentials,
            metrics: verifier_metrics.map(|m| Arc::new(m.clone())),
        })
    }

    async fn init_rental_manager(
        &self,
        persistence: Arc<SimplePersistence>,
        node_credentials: Arc<NodeSshCredentials>,
        verifier_metrics: Option<&VerifierMetrics>,
    ) -> Result<Option<crate::rental::RentalManager>> {
        let Some(metrics) = verifier_metrics else {
            tracing::warn!("Rental manager disabled: metrics must be enabled for rentals");
            return Ok(None);
        };
        let manager = crate::rental::RentalManager::create(
            &self.config,
            persistence,
            node_credentials,
            metrics.prometheus(),
        )
        .await?;

        manager.start();
        manager
            .initialize_rental_metrics()
            .await
            .context("Failed to initialize rental metrics")?;
        manager
            .initialize_node_metrics()
            .await
            .context("Failed to initialize node metrics")?;
        Ok(Some(manager))
    }

    async fn spawn_tasks(&self, inputs: TaskInputs) -> RuntimeHandles {
        let mut node_lifecycle_tasks = vec![
            tokio::spawn(inputs.directory_sync.clone().run()),
            tokio::spawn(inputs.claim_probes.clone().run()),
            tokio::spawn(inputs.state_reporter.clone().run()),
        ];
        if let Some(lifecycle) = inputs.lifecycle.clone() {
            node_lifecycle_tasks.push(tokio::spawn(lifecycle.run(LIFECYCLE_PASS_INTERVAL)));
        } else {
            // Without the rental manager there is nothing to stop, but idle
            // closed or draining nodes are still retired locally
            let persistence = inputs.persistence.clone();
            node_lifecycle_tasks.push(tokio::spawn(async move {
                let mut interval = tokio::time::interval(LIFECYCLE_PASS_INTERVAL);
                interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    interval.tick().await;
                    if let Err(e) = persistence.retire_idle_nodes(chrono::Utc::now()).await {
                        error!(error = %e, "Failed to retire idle nodes");
                    }
                }
            }));
        }
        let credentials = inputs.node_credentials.clone();
        node_lifecycle_tasks.push(tokio::spawn(async move {
            let mut interval = tokio::time::interval(CERTIFICATE_RENEWAL_INTERVAL);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                interval.tick().await;
                match credentials.renew_due().await {
                    Ok(0) => {}
                    Ok(renewed) => debug!(renewed, "Renewed node certificates"),
                    Err(e) => error!(alert = true, error = %e, "Failed to renew node certificates"),
                }
            }
        }));

        let gpu_profile_scorer = inputs.gpu_profile_scorer.clone();
        let scoring_task = tokio::spawn(async move {
            let mut interval = tokio::time::interval(StdDuration::from_secs(300));
            loop {
                interval.tick().await;
                if let Err(e) = gpu_profile_scorer.update_all_scores().await {
                    error!("Failed to update GPU profile scores: {}", e);
                }
            }
        });

        let node_prover_task = tokio::spawn(async move {
            if let Err(e) = inputs.prover.start().await {
                error!("Node prover task failed: {}", e);
            }
        });

        let api_handler_task = tokio::spawn(async move {
            if let Err(e) = inputs.api_handler.start().await {
                error!("API handler task failed: {}", e);
            }
        });

        let cleanup_task = if self.config.cleanup.enabled {
            let cleanup_config = self.config.cleanup.clone();
            Some(tokio::spawn(async move {
                let cleanup_task = CleanupTask::new(cleanup_config, inputs.gpu_profile_repo);
                if let Err(e) = cleanup_task.start().await {
                    error!("Database cleanup task failed: {}", e);
                }
            }))
        } else {
            info!("Database cleanup task is disabled");
            None
        };

        let cu_generator_task = spawn_primary_verifier_task(self.config.cu_generator_enabled, {
            let pool = inputs.persistence.pool().clone();
            let api_client = inputs.api_client.clone();
            let slash_mode = self.config.slash_mode;
            async move {
                info!(slash_mode = ?slash_mode, "CU generator starting");
                let generator = CuGenerator::new(pool, api_client, slash_mode);
                let mut interval = tokio::time::interval(StdDuration::from_secs(3600));
                loop {
                    interval.tick().await;
                    if let Err(error) = generator.run_once_at(chrono::Utc::now()).await {
                        error!(error = %error, "CU generator task failed");
                    }
                }
            }
        });

        RuntimeHandles {
            node_lifecycle_tasks,
            scoring_task,
            node_prover_task,
            api_handler_task,
            cleanup_task,
            cu_generator_task,
        }
    }

    fn shutdown(&self, handles: RuntimeHandles) {
        for handle in handles.node_lifecycle_tasks {
            handle.abort();
        }
        handles.scoring_task.abort();
        handles.node_prover_task.abort();
        if let Some(handle) = handles.cu_generator_task {
            handle.abort();
        }
        if let Some(handle) = handles.cleanup_task {
            handle.abort();
        }
        handles.api_handler_task.abort();
    }

    /// Stop all running verifier processes
    pub async fn stop() -> Result<()> {
        ProcessUtils::stop_all_processes().await
    }

    /// Check the status of the verifier and its components
    pub async fn status(&self) -> Result<ServiceStatus> {
        let status = ServiceStatus {
            process: ProcessUtils::check_verifier_process()?,
            database_healthy: self.test_database_connectivity().await.is_ok(),
            api_response_time: self.test_api_health().await.ok(),
        };

        Ok(status)
    }

    /// Test database connectivity
    async fn test_database_connectivity(&self) -> Result<()> {
        let pool = sqlx::SqlitePool::connect(&self.config.database.url).await?;
        sqlx::query("SELECT 1").fetch_one(&pool).await?;
        pool.close().await;
        Ok(())
    }

    /// Test API server health
    async fn test_api_health(&self) -> Result<u64> {
        let client = Client::new();
        let start_time = SystemTime::now();

        let api_url = format!(
            "http://{}:{}/health",
            self.config.server.host, self.config.server.port
        );
        let response = client
            .get(&api_url)
            .timeout(StdDuration::from_secs(10))
            .send()
            .await?;

        let elapsed = start_time.elapsed().unwrap_or(StdDuration::from_secs(0));

        if response.status().is_success() {
            Ok(elapsed.as_millis() as u64)
        } else {
            Err(anyhow::anyhow!(
                "API server returned status: {}",
                response.status()
            ))
        }
    }
}

fn spawn_primary_verifier_task<F>(enabled: bool, future: F) -> Option<JoinHandle<()>>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    if enabled {
        Some(tokio::spawn(future))
    } else {
        None
    }
}

/// Status information for the verifier service
#[derive(Default)]
pub struct ServiceStatus {
    pub process: Option<(u32, u64, f32)>, // pid, memory_mb, cpu_percent
    pub database_healthy: bool,
    pub api_response_time: Option<u64>,
}

impl ServiceStatus {
    pub fn is_healthy(&self) -> bool {
        self.process.is_some() && self.database_healthy && self.api_response_time.is_some()
    }
}

/// Process management utilities
struct ProcessUtils;

impl ProcessUtils {
    /// Check if verifier process is currently running
    fn check_verifier_process() -> Result<Option<(u32, u64, f32)>> {
        let mut system = System::new_all()
            .map_err(|e| anyhow::anyhow!("process information is unavailable: {e}"))?;
        system.refresh_all();

        for (pid, process) in system.processes() {
            let name = process.name();
            let cmd = process.cmd();

            if name == "verifier"
                || cmd.iter().any(|arg| {
                    let arg = arg.to_string_lossy();
                    arg.contains("verifier") && !arg.contains("cargo")
                })
            {
                let memory_mb = process.memory() / 1024 / 1024;
                let cpu_percent = process.cpu_usage();
                return Ok(Some((pid.as_u32(), memory_mb, cpu_percent)));
            }
        }

        Ok(None)
    }

    /// Find all running verifier processes
    fn find_verifier_processes() -> Result<Vec<u32>> {
        let mut system = System::new_all()
            .map_err(|e| anyhow::anyhow!("process information is unavailable: {e}"))?;
        system.refresh_all();

        let mut processes = Vec::new();

        for (pid, process) in system.processes() {
            let name = process.name();
            let cmd = process.cmd();

            if name == "verifier"
                || cmd.iter().any(|arg| {
                    let arg = arg.to_string_lossy();
                    arg.contains("verifier") && !arg.contains("cargo")
                })
            {
                processes.push(pid.as_u32());
            }
        }

        Ok(processes)
    }

    /// Send signal to process
    fn send_signal_to_process(pid: u32, signal: Signal) -> Result<()> {
        use std::process::Command;

        let signal_str = match signal {
            Signal::Term => "TERM",
            Signal::Kill => "KILL",
        };

        #[cfg(unix)]
        {
            let output = Command::new("kill")
                .arg(format!("-{signal_str}"))
                .arg(pid.to_string())
                .output()?;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(anyhow::anyhow!(
                    "Failed to send {} to PID {}: {}",
                    signal_str,
                    pid,
                    stderr
                ));
            }
        }

        #[cfg(windows)]
        {
            match signal {
                Signal::Term => {
                    let output = Command::new("taskkill")
                        .args(["/PID", &pid.to_string()])
                        .output()?;

                    if !output.status.success() {
                        let stderr = String::from_utf8_lossy(&output.stderr);
                        return Err(anyhow::anyhow!(
                            "Failed to terminate PID {}: {}",
                            pid,
                            stderr
                        ));
                    }
                }
                Signal::Kill => {
                    let output = Command::new("taskkill")
                        .args(["/F", "/PID", &pid.to_string()])
                        .output()?;

                    if !output.status.success() {
                        let stderr = String::from_utf8_lossy(&output.stderr);
                        return Err(anyhow::anyhow!(
                            "Failed to force kill PID {}: {}",
                            pid,
                            stderr
                        ));
                    }
                }
            }
        }

        Ok(())
    }

    /// Check if process is still running
    fn is_process_running(pid: u32) -> Result<bool> {
        let mut system = System::new()
            .map_err(|e| anyhow::anyhow!("process information is unavailable: {e}"))?;
        let pid_obj = Pid::from_u32(pid);
        system.refresh_processes(ProcessesToUpdate::Some(&[pid_obj]), true);

        Ok(system.process(pid_obj).is_some())
    }

    /// Stop all verifier processes with graceful shutdown and force kill if needed
    async fn stop_all_processes() -> Result<()> {
        let _start_time = SystemTime::now();

        let processes = Self::find_verifier_processes()?;

        if processes.is_empty() {
            return Ok(());
        }

        // Send graceful shutdown signal (SIGTERM)
        for &pid in &processes {
            let _ = Self::send_signal_to_process(pid, Signal::Term);
        }

        // Wait for clean shutdown with timeout
        let shutdown_timeout = StdDuration::from_secs(30);
        let shutdown_start = SystemTime::now();

        let mut remaining_processes = processes.clone();

        while !remaining_processes.is_empty()
            && shutdown_start
                .elapsed()
                .unwrap_or(StdDuration::from_secs(0))
                < shutdown_timeout
        {
            tokio::time::sleep(StdDuration::from_millis(1000)).await;

            remaining_processes.retain(|&pid| matches!(Self::is_process_running(pid), Ok(true)));
        }

        // Force kill remaining processes if necessary
        if !remaining_processes.is_empty() {
            for &pid in &remaining_processes {
                let _ = Self::send_signal_to_process(pid, Signal::Kill);
                tokio::time::sleep(StdDuration::from_millis(500)).await;
            }
        }

        // Final verification
        let final_processes = Self::find_verifier_processes()?;

        if !final_processes.is_empty() {
            return Err(anyhow::anyhow!("Some processes could not be terminated"));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::spawn_primary_verifier_task;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    #[tokio::test]
    async fn primary_verifier_gating_spawns_task_only_when_enabled() {
        let ran = Arc::new(AtomicBool::new(false));
        let ran_clone = ran.clone();
        let handle = spawn_primary_verifier_task(true, async move {
            ran_clone.store(true, Ordering::SeqCst);
        });
        handle.expect("task should be spawned").await.unwrap();
        assert!(ran.load(Ordering::SeqCst));

        let skipped = Arc::new(AtomicBool::new(false));
        let skipped_clone = skipped.clone();
        let handle = spawn_primary_verifier_task(false, async move {
            skipped_clone.store(true, Ordering::SeqCst);
        });
        assert!(handle.is_none());
        assert!(!skipped.load(Ordering::SeqCst));
    }
}

#[derive(Debug, Clone, Copy)]
enum Signal {
    Term,
    Kill,
}
