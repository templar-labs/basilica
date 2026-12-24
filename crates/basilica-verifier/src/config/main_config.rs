//! # Verifier Configuration
//!
//! Layered configuration management for the Basilica verifier.

use anyhow::Result;
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;

use basilica_common::config::{
    loader, ConfigValidation, DatabaseConfig, MetricsConfig, ServerConfig,
};
use basilica_common::error::ConfigurationError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifierConfig {
    /// Database configuration
    pub database: DatabaseConfig,

    /// Server configuration for API
    pub server: ServerConfig,

    /// Metrics configuration
    pub metrics: MetricsConfig,

    /// Verification configuration
    pub verification: VerificationConfig,

    /// Automatic verification configuration
    #[serde(default)]
    pub automatic_verification: AutomaticVerificationConfig,

    /// Storage configuration
    pub storage: StorageConfig,

    /// API-specific configuration
    pub api: ApiConfig,

    /// SSH session configuration
    pub ssh_session: SshSessionConfig,

    /// Database cleanup configuration
    #[serde(default)]
    pub cleanup: crate::persistence::cleanup_task::CleanupConfig,

    /// Basilica API endpoint (node directory, baseline prices and the incentive ledger)
    #[serde(default = "default_api_endpoint")]
    pub api_endpoint: String,

    /// Node directory sync and the verifier's service tokens for the API
    #[serde(default)]
    pub directory: DirectoryConfig,

    /// SSH certificate authority, per-node certificates and pinned host keys
    #[serde(default)]
    pub ssh: SshCertificateConfig,

    /// Authentication and TLS of the verifier's own REST API (API to verifier)
    #[serde(default)]
    pub api_server: ApiServerConfig,

    /// Billing telemetry streaming configuration
    #[serde(default)]
    pub billing: BillingConfig,
    /// Enables CU generation and incentive slash submission.
    #[serde(default)]
    pub cu_generator_enabled: bool,
    /// CU slash mode: "soft" (record to DB only) or "hard" (actual API call).
    #[serde(default)]
    pub slash_mode: SlashMode,

    /// Extra storage mount configuration.
    /// Rental containers get a bind-mount from the provider's declared storage path
    /// when the provider has registered one. The container_path can be overridden here.
    #[serde(default)]
    pub extra_mount: ExtraMountConfig,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SlashMode {
    #[default]
    Soft,
    Hard,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationConfig {
    /// How often to verify providers' nodes
    pub verification_interval: Duration,
    /// Maximum concurrent verifications
    pub max_concurrent_verifications: usize,
    /// Maximum concurrent full validations (resource-intensive binary validations)
    #[serde(default = "default_max_concurrent_full_validations")]
    pub max_concurrent_full_validations: usize,
    /// Challenge timeout
    pub challenge_timeout: Duration,
    /// Minimum score threshold for nodes
    pub min_score_threshold: f64,
    /// Maximum number of providers to verify per round
    pub max_providers_per_round: usize,
    /// At most this many nodes of one provider are in verification at a time
    #[serde(default = "default_per_provider_verification_concurrency")]
    pub per_provider_verification_concurrency: usize,
    /// Claim probes the verifier starts per minute, across all providers
    #[serde(default = "default_claim_probe_rate_per_minute")]
    pub claim_probe_rate_per_minute: u32,
    /// Claim probes in flight for one provider
    #[serde(default = "default_claim_probe_per_provider_in_flight")]
    pub claim_probe_per_provider_in_flight: u32,
    /// Claim probes per minute toward one /24
    #[serde(default = "default_claim_probe_per_subnet_per_minute")]
    pub claim_probe_per_subnet_per_minute: u32,
    /// Minimum interval between verifications of the same provider
    pub min_verification_interval: Duration,
    /// Enable dynamic discovery of node SSH details
    #[serde(default = "default_use_dynamic_discovery")]
    pub use_dynamic_discovery: bool,
    /// Timeout for discovery operations
    #[serde(default = "default_discovery_timeout")]
    pub discovery_timeout: Duration,
    /// Fall back to static SSH config if dynamic discovery fails
    #[serde(default = "default_fallback_to_static")]
    pub fallback_to_static: bool,
    /// Binary validation configuration (None = disabled)
    #[serde(default)]
    pub binary_validation: Option<BinaryValidationConfig>,
    /// Docker validation configuration
    #[serde(default)]
    pub docker_validation: DockerValidationConfig,
    /// Storage validation configuration
    #[serde(default)]
    pub storage_validation: StorageValidationConfig,
    /// Interval between full binary validations per node
    #[serde(default = "default_node_validation_interval")]
    pub node_validation_interval: Duration,
    /// Time period for cleaning up GPU assignments from offline nodes (min 2 hours)
    #[serde(default = "default_gpu_assignment_cleanup_ttl")]
    pub gpu_assignment_cleanup_ttl: Option<Duration>,
    /// Enable worker queue for decoupled validation execution
    #[serde(default = "default_enable_worker_queue")]
    pub enable_worker_queue: bool,
    /// Node group assignment configuration
    #[serde(default)]
    pub node_groups: NodeGroupConfig,
}

/// Configuration for node group assignment strategy
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeGroupConfig {
    /// Strategy for assigning nodes to groups: "round-robin", "all-jobs", "all-rentals"
    #[serde(default = "default_node_group_strategy")]
    pub strategy: String,
    /// Percentage of nodes to assign to jobs group (0-100) when using round-robin
    #[serde(default = "default_jobs_percentage")]
    pub jobs_percentage: u64,
    /// Force all nodes to specific group (overrides strategy): "jobs", "rentals", or None
    #[serde(default)]
    pub force_group: Option<String>,
}

impl Default for NodeGroupConfig {
    fn default() -> Self {
        Self {
            strategy: default_node_group_strategy(),
            jobs_percentage: default_jobs_percentage(),
            force_group: None,
        }
    }
}

fn default_node_group_strategy() -> String {
    "round-robin".to_string()
}

fn default_jobs_percentage() -> u64 {
    50 // Default 50/50 split
}

fn default_use_dynamic_discovery() -> bool {
    true
}

fn default_discovery_timeout() -> Duration {
    Duration::from_secs(30)
}

fn default_fallback_to_static() -> bool {
    true
}

fn default_per_provider_verification_concurrency() -> usize {
    2
}

fn default_claim_probe_rate_per_minute() -> u32 {
    60
}

fn default_claim_probe_per_provider_in_flight() -> u32 {
    4
}

fn default_claim_probe_per_subnet_per_minute() -> u32 {
    2
}

fn default_node_validation_interval() -> Duration {
    Duration::from_secs(6 * 3600) // 6 hours
}

fn default_gpu_assignment_cleanup_ttl() -> Option<Duration> {
    Some(Duration::from_secs(120 * 60)) // 2 hours
}

fn default_enable_worker_queue() -> bool {
    false // Disabled by default until fully tested
}

fn default_max_concurrent_full_validations() -> usize {
    1024 // Allow up to 1024 concurrent validation requests to the server
}

impl VerificationConfig {
    #[cfg(test)]
    pub fn test_default() -> Self {
        Self {
            verification_interval: Duration::from_secs(60),
            max_concurrent_verifications: 50,
            max_concurrent_full_validations: 1,
            challenge_timeout: Duration::from_secs(120),
            min_score_threshold: 0.1,
            max_providers_per_round: 10,
            per_provider_verification_concurrency: default_per_provider_verification_concurrency(),
            claim_probe_rate_per_minute: default_claim_probe_rate_per_minute(),
            claim_probe_per_provider_in_flight: default_claim_probe_per_provider_in_flight(),
            claim_probe_per_subnet_per_minute: default_claim_probe_per_subnet_per_minute(),
            min_verification_interval: Duration::from_secs(300),
            use_dynamic_discovery: true,
            discovery_timeout: Duration::from_secs(30),
            fallback_to_static: true,
            binary_validation: None, // Disabled in test by default
            docker_validation: DockerValidationConfig::default(),
            node_validation_interval: Duration::from_secs(3600),
            gpu_assignment_cleanup_ttl: Some(Duration::from_secs(7200)),
            enable_worker_queue: false,
            storage_validation: StorageValidationConfig::default(),
            node_groups: NodeGroupConfig::default(),
        }
    }
}

/// Configuration for binary validation using the Veritas verifier and executor binaries
/// Note: The presence of this config enables binary validation; absence disables it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinaryValidationConfig {
    /// Path to the Veritas verifier executable (`basilica-veritas-verifier`)
    pub verifier_binary_path: PathBuf,
    /// Path to the Veritas executor binary for upload (`basilica-veritas-executor`)
    pub executor_binary_path: PathBuf,
    /// Binary execution timeout in seconds
    pub execution_timeout_secs: u64,
    /// Output format for binary execution
    pub output_format: String,
    /// Default node port for SSH tunnel cleanup
    #[serde(default = "default_node_port")]
    pub node_port: u16,
    /// Server mode configuration
    #[serde(default)]
    pub server_mode: ValidationServerConfig,
}

/// Configuration for validation server mode
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationServerConfig {
    /// Maximum concurrent remote operations
    #[serde(default = "default_remote_concurrency")]
    pub remote_concurrency: usize,
    /// Maximum concurrent verification operations
    #[serde(default = "default_verify_concurrency")]
    pub verify_concurrency: usize,
    /// Queue capacity for pending jobs
    #[serde(default = "default_queue_capacity")]
    pub queue_capacity: usize,
    /// Health check interval in seconds
    #[serde(default = "default_health_check_interval")]
    pub health_check_interval_secs: u64,
    /// Job polling interval in milliseconds
    #[serde(default = "default_job_poll_interval_ms")]
    pub job_poll_interval_ms: u64,
    /// Maximum polling attempts before timing out
    #[serde(default = "default_max_poll_attempts")]
    pub max_poll_attempts: usize,
    /// Maximum time to wait for server to become ready (seconds)
    #[serde(default = "default_server_ready_timeout_secs")]
    pub server_ready_timeout_secs: u64,
    /// Interval between server readiness checks (milliseconds)
    #[serde(default = "default_server_ready_check_interval_ms")]
    pub server_ready_check_interval_ms: u64,
    /// Maximum workflow retry attempts on persistent 404 errors
    #[serde(default = "default_max_workflow_retry_attempts")]
    pub max_workflow_retry_attempts: u32,
    /// Base delay for workflow retry backoff (milliseconds)
    #[serde(default = "default_workflow_retry_base_delay_ms")]
    pub workflow_retry_base_delay_ms: u64,
    /// Optional override for CPU PoW threshold (ms per iteration)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cpu_ms_per_iteration: Option<f64>,
    /// Optional override for storage PoW duration threshold (ms)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_storage_duration_ms: Option<u64>,
}

impl Default for ValidationServerConfig {
    fn default() -> Self {
        Self {
            remote_concurrency: default_remote_concurrency(),
            verify_concurrency: default_verify_concurrency(),
            queue_capacity: default_queue_capacity(),
            health_check_interval_secs: default_health_check_interval(),
            job_poll_interval_ms: default_job_poll_interval_ms(),
            max_poll_attempts: default_max_poll_attempts(),
            server_ready_timeout_secs: default_server_ready_timeout_secs(),
            server_ready_check_interval_ms: default_server_ready_check_interval_ms(),
            max_workflow_retry_attempts: default_max_workflow_retry_attempts(),
            workflow_retry_base_delay_ms: default_workflow_retry_base_delay_ms(),
            max_cpu_ms_per_iteration: None,
            max_storage_duration_ms: None,
        }
    }
}
/// Configuration for Docker validation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DockerValidationConfig {
    /// Docker image to pull during validation
    #[serde(default = "default_docker_image")]
    pub docker_image: String,
    /// Timeout for pulling Docker image in seconds
    #[serde(default = "default_docker_pull_timeout")]
    pub pull_timeout_secs: u64,
}

impl Default for DockerValidationConfig {
    fn default() -> Self {
        Self {
            docker_image: default_docker_image(),
            pull_timeout_secs: default_docker_pull_timeout(),
        }
    }
}

/// Configuration for storage validation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageValidationConfig {
    /// Minimum required storage in bytes (default: 1TB)
    #[serde(default = "default_min_required_storage_bytes")]
    pub min_required_storage_bytes: u64,
}

impl Default for StorageValidationConfig {
    fn default() -> Self {
        Self {
            min_required_storage_bytes: default_min_required_storage_bytes(),
        }
    }
}

fn default_min_required_storage_bytes() -> u64 {
    109_951_162_777 // 0.1TB in bytes
}

fn default_docker_image() -> String {
    "nvidia/cuda:12.8.0-runtime-ubuntu22.04".to_string()
}

fn default_docker_pull_timeout() -> u64 {
    1800 // 30 minutes
}

fn default_remote_concurrency() -> usize {
    1024
}

fn default_verify_concurrency() -> usize {
    1 // Only one GPU validation at a time on the server
}

fn default_queue_capacity() -> usize {
    4096
}

fn default_health_check_interval() -> u64 {
    30 // 30 seconds
}

fn default_job_poll_interval_ms() -> u64 {
    500 // Poll every 500ms initially
}

fn default_max_poll_attempts() -> usize {
    2400 // 20 minutes with 500ms intervals
}

fn default_server_ready_timeout_secs() -> u64 {
    30 // 30 seconds to wait for server to become ready
}

fn default_server_ready_check_interval_ms() -> u64 {
    500 // Check every 500ms
}

fn default_max_workflow_retry_attempts() -> u32 {
    3 // Retry entire workflow up to 3 times
}

fn default_workflow_retry_base_delay_ms() -> u64 {
    2000 // 2 seconds base delay, with exponential backoff
}

fn default_node_port() -> u16 {
    3000
}

impl Default for BinaryValidationConfig {
    fn default() -> Self {
        Self {
            verifier_binary_path: PathBuf::from("./basilica-veritas-verifier"),
            executor_binary_path: PathBuf::from("./basilica-veritas-executor"),
            execution_timeout_secs: 1200,
            output_format: "json".to_string(),
            node_port: default_node_port(),
            server_mode: ValidationServerConfig::default(),
        }
    }
}

impl BinaryValidationConfig {
    #[cfg(test)]
    pub fn test_default() -> Self {
        Self::default()
    }
}

/// Configuration for automatic verification during discovery
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutomaticVerificationConfig {
    /// Enable automatic verification during discovery
    #[serde(default = "default_enable_automatic")]
    pub enabled: bool,

    /// Discovery verification interval (seconds)
    #[serde(default = "default_discovery_interval")]
    pub discovery_interval: u64,

    /// Minimum time between verifications for the same provider (hours)
    #[serde(default = "default_min_verification_interval_hours")]
    pub min_verification_interval_hours: u64,

    /// Maximum concurrent verifications
    #[serde(default = "default_max_concurrent_verifications")]
    pub max_concurrent_verifications: usize,

    /// Enable SSH session automation
    #[serde(default = "default_enable_ssh_automation")]
    pub enable_ssh_automation: bool,
}

fn default_enable_automatic() -> bool {
    true
}

fn default_discovery_interval() -> u64 {
    300 // 5 minutes
}

fn default_min_verification_interval_hours() -> u64 {
    1
}

fn default_max_concurrent_verifications() -> usize {
    50
}

fn default_enable_ssh_automation() -> bool {
    true
}

impl Default for AutomaticVerificationConfig {
    fn default() -> Self {
        Self {
            enabled: default_enable_automatic(),
            discovery_interval: default_discovery_interval(),
            min_verification_interval_hours: default_min_verification_interval_hours(),
            max_concurrent_verifications: default_max_concurrent_verifications(),
            enable_ssh_automation: default_enable_ssh_automation(),
        }
    }
}

impl AutomaticVerificationConfig {
    #[cfg(test)]
    pub fn test_default() -> Self {
        Self::default()
    }
}

fn default_enable_automated_sessions() -> bool {
    true
}

fn default_max_concurrent_sessions() -> usize {
    5
}

fn default_session_rate_limit() -> usize {
    20
}

fn default_enable_audit_logging() -> bool {
    true
}

fn default_audit_log_path() -> PathBuf {
    PathBuf::from("/var/log/basilica/ssh_audit.log")
}

fn default_ssh_connection_timeout() -> Duration {
    Duration::from_secs(30)
}

fn default_ssh_command_timeout() -> Duration {
    Duration::from_secs(60)
}

fn default_ssh_retry_attempts() -> u32 {
    3
}

fn default_ssh_retry_delay() -> Duration {
    Duration::from_secs(2)
}

fn default_rental_session_duration() -> u64 {
    0
}

fn default_api_endpoint() -> String {
    "https://api.basilica.ai".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BillingConfig {
    /// Enable billing telemetry streaming
    #[serde(default = "default_billing_enabled")]
    pub enabled: bool,

    /// Billing service gRPC endpoint
    #[serde(default = "default_billing_endpoint")]
    pub billing_endpoint: String,

    /// Request timeout in seconds
    #[serde(default = "default_billing_timeout_secs")]
    pub timeout_secs: u64,

    /// Use TLS for billing connection
    #[serde(default = "default_billing_use_tls")]
    pub use_tls: bool,

    /// Maximum telemetry batch size
    #[serde(default = "default_billing_batch_size")]
    pub batch_size: usize,

    /// Billing telemetry collection interval in seconds
    #[serde(default = "default_billing_collection_interval_secs")]
    pub collection_interval_secs: u64,

    /// Telemetry flush interval in seconds
    #[serde(default = "default_billing_flush_interval_secs")]
    pub flush_interval_secs: u64,

    /// Maximum retry attempts for failed telemetry
    #[serde(default = "default_billing_max_retries")]
    pub max_retries: u32,

    /// Circuit breaker failure threshold
    #[serde(default = "default_billing_circuit_failure_threshold")]
    pub circuit_failure_threshold: u32,

    /// Circuit breaker recovery timeout in seconds
    #[serde(default = "default_billing_circuit_recovery_timeout_secs")]
    pub circuit_recovery_timeout_secs: u64,

    /// Circuit breaker failure window duration in seconds
    #[serde(default = "default_billing_circuit_window_duration_secs")]
    pub circuit_window_duration_secs: u64,

    /// Optional service credential presented to the billing service. When set,
    /// every billing gRPC call carries it as `x-basilica-service-token`
    /// metadata. Unset keeps the previous (no credential) behaviour.
    /// Set via `TPLR_BILLING__SERVICE_TOKEN` (or the old `BASILCA_BILLING__SERVICE_TOKEN`); never logged.
    #[serde(default)]
    pub service_token: Option<super::SecretString>,
}

fn default_billing_enabled() -> bool {
    false
}

fn default_billing_endpoint() -> String {
    "http://127.0.0.1:50051".to_string()
}

fn default_billing_timeout_secs() -> u64 {
    30
}

fn default_billing_use_tls() -> bool {
    false
}

fn default_billing_batch_size() -> usize {
    100
}

fn default_billing_collection_interval_secs() -> u64 {
    30
}

fn default_billing_flush_interval_secs() -> u64 {
    30
}

fn default_billing_max_retries() -> u32 {
    10
}

fn default_billing_circuit_failure_threshold() -> u32 {
    5
}

fn default_billing_circuit_recovery_timeout_secs() -> u64 {
    30
}

fn default_billing_circuit_window_duration_secs() -> u64 {
    60
}

impl Default for BillingConfig {
    fn default() -> Self {
        Self {
            enabled: default_billing_enabled(),
            billing_endpoint: default_billing_endpoint(),
            timeout_secs: default_billing_timeout_secs(),
            use_tls: default_billing_use_tls(),
            batch_size: default_billing_batch_size(),
            collection_interval_secs: default_billing_collection_interval_secs(),
            flush_interval_secs: default_billing_flush_interval_secs(),
            max_retries: default_billing_max_retries(),
            circuit_failure_threshold: default_billing_circuit_failure_threshold(),
            circuit_recovery_timeout_secs: default_billing_circuit_recovery_timeout_secs(),
            circuit_window_duration_secs: default_billing_circuit_window_duration_secs(),
            service_token: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageConfig {
    /// Storage directory path
    pub data_dir: String,
}

/// Configuration for extra storage mount on provider nodes.
/// The verifier always checks if a provider declared an extra mount path;
/// this struct only controls the container-side mount point.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtraMountConfig {
    /// Mount point inside the rental container (default: "/ephemeral").
    #[serde(default = "default_extra_mount_container_path")]
    pub container_path: String,
}

impl Default for ExtraMountConfig {
    fn default() -> Self {
        Self {
            container_path: default_extra_mount_container_path(),
        }
    }
}

fn default_extra_mount_container_path() -> String {
    "/ephemeral".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiConfig {
    /// Maximum request body size in bytes
    pub max_body_size: usize,
    /// Bind address for the API server
    pub bind_address: String,
}

/// Node directory sync and the verifier's service tokens for the API.
///
/// Token values are read from the named environment variables at use and never
/// stored in this struct, so `GET /config` cannot expose them (C4). The names
/// use the `BOURSE_*` prefix, which figment never merges into configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectoryConfig {
    /// How often the full directory snapshot is read from the API
    #[serde(default = "default_directory_sync_interval")]
    pub sync_interval: Duration,
    /// Environment variable holding the `directory` token (read the node
    /// directory, report node state and claims)
    #[serde(default = "default_directory_token_env")]
    pub directory_token_env: String,
    /// Environment variable holding the `ledger` token (CU, RU, slash,
    /// incentive-config and baseline-price calls)
    #[serde(default = "default_ledger_token_env")]
    pub ledger_token_env: String,
    /// Directory entries requested per page
    #[serde(default = "default_directory_page_size")]
    pub page_size: u32,
}

impl Default for DirectoryConfig {
    fn default() -> Self {
        Self {
            sync_interval: default_directory_sync_interval(),
            directory_token_env: default_directory_token_env(),
            ledger_token_env: default_ledger_token_env(),
            page_size: default_directory_page_size(),
        }
    }
}

fn default_directory_sync_interval() -> Duration {
    Duration::from_secs(60)
}

fn default_directory_token_env() -> String {
    "BOURSE_DIRECTORY_TOKEN".to_string()
}

fn default_ledger_token_env() -> String {
    "BOURSE_LEDGER_TOKEN".to_string()
}

fn default_directory_page_size() -> u32 {
    500
}

/// SSH certificate authority, per-node certificates and pinned host keys
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshCertificateConfig {
    /// Node user CA private key (mode 0400, owned by the verifier's uid). Created
    /// only by `basilica-verifier ssh-ca init`; the service refuses to start
    /// when it is missing, unreadable or group/world-accessible.
    #[serde(default)]
    pub ssh_user_ca_key_file: Option<PathBuf>,
    /// Previous node user CA, set while a rotation is in progress
    #[serde(default)]
    pub previous_ssh_user_ca_key_file: Option<PathBuf>,
    /// Certificate lifetime in seconds
    #[serde(default = "default_ssh_cert_ttl_secs")]
    pub ssh_cert_ttl_secs: u64,
    /// The verifier's egress addresses, written into the `source-address`
    /// critical option of every certificate
    #[serde(default)]
    pub cert_source_addresses: Vec<String>,
    /// Issue certificates without a `source-address` option (tests only)
    #[serde(default)]
    pub allow_any_source_address: bool,
    /// CIDR ranges a node address may never fall in, in addition to the
    /// built-in loopback, private, link-local and metadata ranges. The verifier
    /// re-runs the API's address check against these before every connection.
    #[serde(default)]
    pub denied_cidrs: Vec<String>,
    /// File of vendor (cloud/host) CIDR ranges, one per line, treated as
    /// denied alongside `denied_cidrs`
    #[serde(default)]
    pub vendor_cidrs_file: Option<PathBuf>,
    /// known_hosts file written atomically from the directory's host keys
    #[serde(default = "default_known_hosts_path")]
    pub known_hosts_file: PathBuf,
    /// Hours after which a node still lacking the new CA line gets reason
    /// `rotation_pending`
    #[serde(default = "default_rotation_deadline_hours")]
    pub rotation_deadline_hours: u64,
}

impl Default for SshCertificateConfig {
    fn default() -> Self {
        Self {
            ssh_user_ca_key_file: None,
            previous_ssh_user_ca_key_file: None,
            ssh_cert_ttl_secs: default_ssh_cert_ttl_secs(),
            cert_source_addresses: Vec::new(),
            allow_any_source_address: false,
            denied_cidrs: Vec::new(),
            vendor_cidrs_file: None,
            known_hosts_file: default_known_hosts_path(),
            rotation_deadline_hours: default_rotation_deadline_hours(),
        }
    }
}

fn default_ssh_cert_ttl_secs() -> u64 {
    3600
}

fn default_known_hosts_path() -> PathBuf {
    PathBuf::from("./data/ssh/known_hosts")
}

fn default_rotation_deadline_hours() -> u64 {
    168
}

/// Authentication and TLS of the verifier's own REST API. Every route except
/// `GET /health` requires the bearer token.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiServerConfig {
    /// Environment variable holding the bearer token the API presents
    #[serde(default = "default_api_server_token_env")]
    pub token_env: String,
    /// TLS certificate chain (PEM)
    #[serde(default)]
    pub tls_cert_file: Option<PathBuf>,
    /// TLS private key (PEM)
    #[serde(default)]
    pub tls_key_file: Option<PathBuf>,
    /// Serve without TLS (tests only)
    #[serde(default)]
    pub allow_insecure_api: bool,
}

impl Default for ApiServerConfig {
    fn default() -> Self {
        Self {
            token_env: default_api_server_token_env(),
            tls_cert_file: None,
            tls_key_file: None,
            allow_insecure_api: false,
        }
    }
}

fn default_api_server_token_env() -> String {
    "BOURSE_VERIFIER_API_TOKEN".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshSessionConfig {
    /// Directory for storing ephemeral SSH keys
    pub ssh_key_directory: PathBuf,

    /// SSH key algorithm (ed25519, rsa, ecdsa)
    pub key_algorithm: String,

    /// Default session duration in seconds
    pub default_session_duration: u64,

    /// Maximum session duration in seconds
    pub max_session_duration: u64,

    /// Rental session duration in seconds (0 = no predetermined duration)
    #[serde(default = "default_rental_session_duration")]
    pub rental_session_duration: u64,

    /// Cleanup interval for expired keys
    pub key_cleanup_interval: Duration,

    /// Enable automated SSH session management during discovery
    #[serde(default = "default_enable_automated_sessions")]
    pub enable_automated_sessions: bool,

    /// Maximum concurrent SSH sessions per verifier
    #[serde(default = "default_max_concurrent_sessions")]
    pub max_concurrent_sessions: usize,

    /// Session rate limit (sessions per hour)
    #[serde(default = "default_session_rate_limit")]
    pub session_rate_limit: usize,

    /// Enable audit logging for SSH sessions
    #[serde(default = "default_enable_audit_logging")]
    pub enable_audit_logging: bool,

    /// Audit log file path
    #[serde(default = "default_audit_log_path")]
    pub audit_log_path: PathBuf,

    /// SSH connection timeout
    #[serde(default = "default_ssh_connection_timeout")]
    pub ssh_connection_timeout: Duration,

    /// SSH command execution timeout
    #[serde(default = "default_ssh_command_timeout")]
    pub ssh_command_timeout: Duration,

    /// Retry SSH connection attempts
    #[serde(default = "default_ssh_retry_attempts")]
    pub ssh_retry_attempts: u32,

    /// Delay between SSH retry attempts
    #[serde(default = "default_ssh_retry_delay")]
    pub ssh_retry_delay: Duration,

    /// Retired: node host keys are always checked strictly against
    /// `ssh.known_hosts_file`. Parsed only so that validation refuses a
    /// configuration that still sets it (see [`SshSessionConfig::retired_keys`]).
    #[serde(default, rename = "strict_host_key_checking", skip_serializing)]
    pub(crate) retired_strict_host_key_checking: Option<IgnoredAny>,

    /// Retired: replaced by `ssh.known_hosts_file`, which `NodeSshCredentials`
    /// writes from the directory's host keys. Refused by validation.
    #[serde(default, rename = "known_hosts_file", skip_serializing)]
    pub(crate) retired_known_hosts_file: Option<IgnoredAny>,

    /// Retired: node SSH uses short-lived certificates `NodeSshCredentials`
    /// issues from `ssh.ssh_user_ca_key_file`, never a persistent key.
    /// Refused by validation.
    #[serde(default, rename = "persistent_ssh_key_path", skip_serializing)]
    pub(crate) retired_persistent_ssh_key_path: Option<IgnoredAny>,
}

impl Default for SshSessionConfig {
    fn default() -> Self {
        Self {
            ssh_key_directory: PathBuf::from("/tmp/verifier_ssh_keys"),
            key_algorithm: "ed25519".to_string(),
            default_session_duration: 300, // 5 minutes
            max_session_duration: 3600,    // 1 hour
            rental_session_duration: default_rental_session_duration(),
            key_cleanup_interval: Duration::from_secs(60),
            enable_automated_sessions: default_enable_automated_sessions(),
            max_concurrent_sessions: default_max_concurrent_sessions(),
            session_rate_limit: default_session_rate_limit(),
            enable_audit_logging: default_enable_audit_logging(),
            audit_log_path: default_audit_log_path(),
            ssh_connection_timeout: default_ssh_connection_timeout(),
            ssh_command_timeout: default_ssh_command_timeout(),
            ssh_retry_attempts: default_ssh_retry_attempts(),
            ssh_retry_delay: default_ssh_retry_delay(),
            retired_strict_host_key_checking: None,
            retired_known_hosts_file: None,
            retired_persistent_ssh_key_path: None,
        }
    }
}

impl SshSessionConfig {
    /// The retired `[ssh_session]` keys this configuration still sets, each
    /// with what replaced it. No code reads them, so a configuration that sets
    /// one is refused rather than silently ignored.
    pub fn retired_keys(&self) -> Vec<(&'static str, &'static str)> {
        let mut keys = Vec::new();
        if self.retired_strict_host_key_checking.is_some() {
            keys.push((
                "ssh_session.strict_host_key_checking",
                "node host keys are always checked strictly against ssh.known_hosts_file, \
                 which NodeSshCredentials writes from the directory's host keys; remove this key",
            ));
        }
        if self.retired_known_hosts_file.is_some() {
            keys.push((
                "ssh_session.known_hosts_file",
                "set ssh.known_hosts_file instead (NodeSshCredentials writes it from the \
                 directory's host keys); remove this key",
            ));
        }
        if self.retired_persistent_ssh_key_path.is_some() {
            keys.push((
                "ssh_session.persistent_ssh_key_path",
                "node SSH uses short-lived certificates NodeSshCredentials issues from \
                 ssh.ssh_user_ca_key_file; remove this key",
            ));
        }
        keys
    }

    #[cfg(test)]
    pub fn test_default() -> Self {
        Self::default()
    }
}

impl Default for VerifierConfig {
    fn default() -> Self {
        Self {
            database: DatabaseConfig {
                url: "sqlite:./data/verifier.db".to_string(),
                ..Default::default()
            },
            server: ServerConfig {
                host: "0.0.0.0".to_string(),
                port: 8080,
                ..Default::default()
            },
            metrics: MetricsConfig::default(),
            verification: VerificationConfig {
                verification_interval: Duration::from_secs(600),
                max_concurrent_verifications: 50,
                max_concurrent_full_validations: default_max_concurrent_full_validations(),
                challenge_timeout: Duration::from_secs(120),
                min_score_threshold: 0.1,
                max_providers_per_round: 20,
                per_provider_verification_concurrency:
                    default_per_provider_verification_concurrency(),
                claim_probe_rate_per_minute: default_claim_probe_rate_per_minute(),
                claim_probe_per_provider_in_flight: default_claim_probe_per_provider_in_flight(),
                claim_probe_per_subnet_per_minute: default_claim_probe_per_subnet_per_minute(),
                min_verification_interval: Duration::from_secs(1800), // 30 minutes
                use_dynamic_discovery: default_use_dynamic_discovery(),
                discovery_timeout: default_discovery_timeout(),
                fallback_to_static: default_fallback_to_static(),
                binary_validation: None, // Disabled by default
                docker_validation: DockerValidationConfig::default(),
                storage_validation: StorageValidationConfig::default(),
                node_validation_interval: default_node_validation_interval(),
                gpu_assignment_cleanup_ttl: default_gpu_assignment_cleanup_ttl(),
                enable_worker_queue: default_enable_worker_queue(),
                node_groups: NodeGroupConfig::default(),
            },
            automatic_verification: AutomaticVerificationConfig::default(),
            storage: StorageConfig {
                data_dir: "./data".to_string(),
            },
            api: ApiConfig {
                max_body_size: 1024 * 1024, // 1MB
                bind_address: "0.0.0.0:8080".to_string(),
            },
            ssh_session: SshSessionConfig::default(),
            cleanup: crate::persistence::cleanup_task::CleanupConfig::default(),
            api_endpoint: default_api_endpoint(),
            directory: DirectoryConfig::default(),
            ssh: SshCertificateConfig::default(),
            api_server: ApiServerConfig::default(),
            billing: BillingConfig::default(),
            cu_generator_enabled: false,
            slash_mode: SlashMode::default(),
            extra_mount: ExtraMountConfig::default(),
        }
    }
}

impl ConfigValidation for VerifierConfig {
    type Error = ConfigurationError;

    fn validate(&self) -> Result<(), Self::Error> {
        // Validate common configs using their validation
        self.database.validate()?;
        self.server.validate()?;

        // Validate verifier-specific config
        if self.api_endpoint.trim().is_empty() {
            return Err(ConfigurationError::InvalidValue {
                key: "api_endpoint".to_string(),
                value: self.api_endpoint.clone(),
                reason: "API endpoint must be set for pricing".to_string(),
            });
        }
        if self.api_endpoint == self.billing.billing_endpoint {
            return Err(ConfigurationError::InvalidValue {
                key: "api_endpoint".to_string(),
                value: self.api_endpoint.clone(),
                reason: "API endpoint must route through API Gateway, not billing gRPC".to_string(),
            });
        }

        if self.directory.sync_interval.is_zero() {
            return Err(ConfigurationError::InvalidValue {
                key: "directory.sync_interval".to_string(),
                value: format!("{:?}", self.directory.sync_interval),
                reason: "Directory sync interval must be greater than 0".to_string(),
            });
        }
        if self.directory.page_size == 0 {
            return Err(ConfigurationError::InvalidValue {
                key: "directory.page_size".to_string(),
                value: self.directory.page_size.to_string(),
                reason: "Directory page size must be greater than 0".to_string(),
            });
        }
        if self.directory.directory_token_env.trim().is_empty()
            || self.directory.ledger_token_env.trim().is_empty()
            || self.api_server.token_env.trim().is_empty()
        {
            return Err(ConfigurationError::InvalidValue {
                key: "directory.directory_token_env / directory.ledger_token_env / api_server.token_env"
                    .to_string(),
                value: String::new(),
                reason: "Token environment variable names cannot be empty".to_string(),
            });
        }
        // Secret variables never use a service prefix: the layered figment
        // loader would otherwise also surface the token as ordinary config.
        for (key, name) in [
            (
                "directory.directory_token_env",
                &self.directory.directory_token_env,
            ),
            (
                "directory.ledger_token_env",
                &self.directory.ledger_token_env,
            ),
            ("api_server.token_env", &self.api_server.token_env),
        ] {
            let upper = name.trim().to_ascii_uppercase();
            if upper.starts_with("BASILICA_VERIFIER_") || upper.starts_with("BASILICA_API_") {
                return Err(ConfigurationError::InvalidValue {
                    key: key.to_string(),
                    value: name.clone(),
                    reason: "Token environment variables must not use the BASILICA_VERIFIER_ or BASILICA_API_ prefix"
                        .to_string(),
                });
            }
        }
        if let Some((key, reason)) = self.ssh_session.retired_keys().into_iter().next() {
            return Err(ConfigurationError::InvalidValue {
                key: key.to_string(),
                value: String::new(),
                reason: format!("{key} is no longer read: {reason}"),
            });
        }
        for cidr in &self.ssh.denied_cidrs {
            if cidr.trim().parse::<ipnet::IpNet>().is_err() {
                return Err(ConfigurationError::InvalidValue {
                    key: "ssh.denied_cidrs".to_string(),
                    value: cidr.clone(),
                    reason: "Not a valid CIDR range".to_string(),
                });
            }
        }
        if self.ssh.ssh_user_ca_key_file.is_some()
            && !self.ssh.allow_any_source_address
            && self.ssh.cert_source_addresses.is_empty()
        {
            return Err(ConfigurationError::InvalidValue {
                key: "ssh.cert_source_addresses".to_string(),
                value: String::new(),
                reason:
                    "Set the verifier's egress addresses, or allow_any_source_address in a test environment"
                        .to_string(),
            });
        }
        for addr in &self.ssh.cert_source_addresses {
            let a = addr.trim();
            if a.parse::<ipnet::IpNet>().is_err() && a.parse::<std::net::IpAddr>().is_err() {
                return Err(ConfigurationError::InvalidValue {
                    key: "ssh.cert_source_addresses".to_string(),
                    value: addr.clone(),
                    reason: "Not an IP address or CIDR range".to_string(),
                });
            }
        }
        if self.ssh.ssh_cert_ttl_secs == 0 {
            return Err(ConfigurationError::InvalidValue {
                key: "ssh.ssh_cert_ttl_secs".to_string(),
                value: self.ssh.ssh_cert_ttl_secs.to_string(),
                reason: "Certificate lifetime must be greater than 0".to_string(),
            });
        }
        if self.api_server.tls_cert_file.is_some() != self.api_server.tls_key_file.is_some() {
            return Err(ConfigurationError::InvalidValue {
                key: "api_server.tls_cert_file / api_server.tls_key_file".to_string(),
                value: String::new(),
                reason: "Set both the TLS certificate and key, or neither".to_string(),
            });
        }
        if self.verification.per_provider_verification_concurrency == 0 {
            return Err(ConfigurationError::InvalidValue {
                key: "verification.per_provider_verification_concurrency".to_string(),
                value: "0".to_string(),
                reason: "Must allow at least 1 concurrent verification per provider".to_string(),
            });
        }

        if self.verification.max_concurrent_verifications == 0 {
            return Err(ConfigurationError::InvalidValue {
                key: "verification.max_concurrent_verifications".to_string(),
                value: self.verification.max_concurrent_verifications.to_string(),
                reason: "Must allow at least 1 concurrent verification".to_string(),
            });
        }

        if self.verification.max_concurrent_full_validations == 0 {
            return Err(ConfigurationError::InvalidValue {
                key: "verification.max_concurrent_full_validations".to_string(),
                value: self
                    .verification
                    .max_concurrent_full_validations
                    .to_string(),
                reason: "Must allow at least 1 concurrent full validation".to_string(),
            });
        }

        if self.storage.data_dir.is_empty() {
            return Err(ConfigurationError::InvalidValue {
                key: "storage.data_dir".to_string(),
                value: self.storage.data_dir.clone(),
                reason: "Storage data directory cannot be empty".to_string(),
            });
        }

        // Validate billing configuration
        if self.billing.enabled {
            if self.billing.billing_endpoint.is_empty() {
                return Err(ConfigurationError::InvalidValue {
                    key: "billing.billing_endpoint".to_string(),
                    value: self.billing.billing_endpoint.clone(),
                    reason: "Billing endpoint cannot be empty when billing is enabled".to_string(),
                });
            }

            if self.billing.timeout_secs == 0 {
                return Err(ConfigurationError::InvalidValue {
                    key: "billing.timeout_secs".to_string(),
                    value: self.billing.timeout_secs.to_string(),
                    reason: "Timeout must be greater than 0".to_string(),
                });
            }

            if self.billing.batch_size == 0 {
                return Err(ConfigurationError::InvalidValue {
                    key: "billing.batch_size".to_string(),
                    value: self.billing.batch_size.to_string(),
                    reason: "Batch size must be greater than 0".to_string(),
                });
            }

            if self.billing.collection_interval_secs == 0 {
                return Err(ConfigurationError::InvalidValue {
                    key: "billing.collection_interval_secs".to_string(),
                    value: self.billing.collection_interval_secs.to_string(),
                    reason: "Collection interval must be greater than 0".to_string(),
                });
            }

            if self.billing.flush_interval_secs == 0 {
                return Err(ConfigurationError::InvalidValue {
                    key: "billing.flush_interval_secs".to_string(),
                    value: self.billing.flush_interval_secs.to_string(),
                    reason: "Flush interval must be greater than 0".to_string(),
                });
            }
        }

        // The Veritas binary paths are not checked here: an image built
        // without staged binaries must load its configuration, and the
        // verifier then refuses verification with `veritas_failed` until the
        // binaries are present.

        Ok(())
    }

    fn warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();

        if self.api_server.allow_insecure_api {
            warnings.push(
                "api_server.allow_insecure_api is set - the verifier serves its REST API without TLS"
                    .to_string(),
            );
        }

        if self.verification.min_score_threshold < 0.1 {
            warnings.push("Very low minimum score threshold may allow poor performers".to_string());
        }

        warnings
    }
}

impl VerifierConfig {
    /// Load configuration using common loader with environment prefix
    pub fn load() -> Result<Self> {
        Ok(loader::load_config::<Self>()?)
    }

    /// Load configuration from specific file
    pub fn load_from_file(path: &Path) -> Result<Self> {
        Ok(loader::load_from_file::<Self>(path)?)
    }
}

// TODO: Add configuration hot-reloading capabilities
// TODO: Add configuration encryption for sensitive values
// TODO: Add configuration templating with variable substitution
// TODO: Add configuration schema validation
// TODO: Add configuration migration between versions

#[cfg(test)]
mod endpoint_validation_tests {
    use super::*;

    #[test]
    fn test_billing_api_endpoint_requires_gateway() {
        let mut config = VerifierConfig::default();
        config.verification.binary_validation = None;

        config.billing.enabled = true;
        config.api_endpoint = config.billing.billing_endpoint.clone();

        assert!(config.validate().is_err());
    }

    #[test]
    fn test_default_endpoints_use_api_gateway() {
        let config = VerifierConfig::default();
        assert_ne!(config.api_endpoint, config.billing.billing_endpoint);
        assert!(config.api_endpoint.contains("basilica"));
    }
}

#[cfg(test)]
mod bourse_secret_and_network_tests {
    use super::*;

    fn valid() -> VerifierConfig {
        let mut config = VerifierConfig::default();
        config.verification.binary_validation = None;
        config.validate().expect("default config is valid");
        config
    }

    #[test]
    fn token_env_names_never_use_service_prefixes() {
        for name in ["BASILICA_VERIFIER_TOKEN", "basilica_api_token"] {
            let mut config = valid();
            config.api_server.token_env = name.to_string();
            assert!(config.validate().is_err(), "{name}");
            let mut config = valid();
            config.directory.ledger_token_env = name.to_string();
            assert!(config.validate().is_err(), "{name}");
            let mut config = valid();
            config.directory.directory_token_env = name.to_string();
            assert!(config.validate().is_err(), "{name}");
        }
    }

    #[test]
    fn denied_cidrs_must_parse() {
        let mut config = valid();
        config.ssh.denied_cidrs = vec!["203.0.113.0/24".to_string()];
        config.validate().unwrap();
        config.ssh.denied_cidrs.push("not-a-cidr".to_string());
        assert!(config.validate().is_err());
    }

    #[test]
    fn issuing_certificates_needs_source_addresses() {
        let mut config = valid();
        config.ssh.ssh_user_ca_key_file = Some(PathBuf::from("/etc/basilica/ca"));
        assert!(config.validate().is_err());
        config.ssh.cert_source_addresses = vec!["198.51.100.7".to_string()];
        config.validate().unwrap();
        config.ssh.cert_source_addresses = vec!["bogus".to_string()];
        assert!(config.validate().is_err());
        config.ssh.cert_source_addresses.clear();
        config.ssh.allow_any_source_address = true;
        config.validate().unwrap();
    }

    #[test]
    fn a_config_with_unstaged_veritas_binaries_loads() {
        let mut config = valid();
        config.verification.binary_validation = Some(BinaryValidationConfig {
            verifier_binary_path: "/nonexistent/basilica-veritas-verifier".into(),
            executor_binary_path: "/nonexistent/basilica-veritas-executor".into(),
            ..BinaryValidationConfig::default()
        });
        config.validate().unwrap();
    }

    #[test]
    fn a_default_config_round_trips_through_toml_and_validates() {
        let mut config = VerifierConfig::default();
        config.verification.binary_validation = None;
        let text = toml::to_string(&config).unwrap();
        let back: VerifierConfig = toml::from_str(&text).unwrap();
        back.validate().unwrap();
    }
}
