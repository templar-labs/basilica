//! Fixtures for tests that need rows in the verifier's tables

use crate::persistence::SimplePersistence;
use chrono::{DateTime, Utc};

/// Builder for a `nodes` row. The defaults describe a node the verifier may
/// use for normal work: claimed, active provider, active lifecycle, verified.
pub(crate) struct TestNode {
    bourse_provider_id: String,
    node_id: String,
    node_ip: Option<String>,
    ssh_port: u16,
    gpu_count: i64,
    gpu_category: Option<String>,
    hourly_rate_cents: i64,
    status: String,
    verification_state: String,
    provider_status: String,
    lifecycle: String,
    address_claimed: bool,
    last_node_check: Option<String>,
    last_provider_health_check: Option<String>,
    active_rental_id: Option<String>,
    created_at: DateTime<Utc>,
}

impl TestNode {
    pub(crate) fn new(bourse_provider_id: &str, node_id: &str) -> Self {
        Self {
            bourse_provider_id: bourse_provider_id.to_string(),
            node_id: node_id.to_string(),
            node_ip: None,
            ssh_port: 22,
            gpu_count: 1,
            gpu_category: None,
            hourly_rate_cents: 1200,
            status: "online".to_string(),
            verification_state: "verified".to_string(),
            provider_status: "active".to_string(),
            lifecycle: "active".to_string(),
            address_claimed: true,
            last_node_check: None,
            last_provider_health_check: None,
            active_rental_id: None,
            created_at: Utc::now(),
        }
    }

    pub(crate) fn ip(mut self, node_ip: &str) -> Self {
        self.node_ip = Some(node_ip.to_string());
        self
    }

    pub(crate) fn port(mut self, ssh_port: u16) -> Self {
        self.ssh_port = ssh_port;
        self
    }

    pub(crate) fn gpus(mut self, gpu_count: i64) -> Self {
        self.gpu_count = gpu_count;
        self
    }

    pub(crate) fn category(mut self, gpu_category: &str) -> Self {
        self.gpu_category = Some(gpu_category.to_string());
        self
    }

    pub(crate) fn rate(mut self, hourly_rate_cents: i64) -> Self {
        self.hourly_rate_cents = hourly_rate_cents;
        self
    }

    pub(crate) fn status(mut self, status: &str) -> Self {
        self.status = status.to_string();
        self
    }

    pub(crate) fn verification_state(mut self, verification_state: &str) -> Self {
        self.verification_state = verification_state.to_string();
        self
    }

    pub(crate) fn provider_status(mut self, provider_status: &str) -> Self {
        self.provider_status = provider_status.to_string();
        self
    }

    pub(crate) fn lifecycle(mut self, lifecycle: &str) -> Self {
        self.lifecycle = lifecycle.to_string();
        self
    }

    pub(crate) fn unclaimed(mut self) -> Self {
        self.address_claimed = false;
        self
    }

    #[allow(dead_code)] // fixture for the packages that test health and rental state
    pub(crate) fn last_node_check(mut self, last_node_check: Option<&str>) -> Self {
        self.last_node_check = last_node_check.map(str::to_string);
        self
    }

    #[allow(dead_code)] // fixture for the packages that test health and rental state
    pub(crate) fn last_provider_health_check(mut self, check: Option<&str>) -> Self {
        self.last_provider_health_check = check.map(str::to_string);
        self
    }

    #[allow(dead_code)] // fixture for the packages that test health and rental state
    pub(crate) fn rental(mut self, active_rental_id: Option<&str>) -> Self {
        self.active_rental_id = active_rental_id.map(str::to_string);
        self
    }

    pub(crate) fn created_at(mut self, created_at: DateTime<Utc>) -> Self {
        self.created_at = created_at;
        self
    }

    /// Insert the row. Without an explicit address, a unique documentation-range
    /// address is derived from the node id.
    pub(crate) async fn insert(self, persistence: &SimplePersistence) -> anyhow::Result<String> {
        let node_ip = self.node_ip.clone().unwrap_or_else(|| {
            let hash = self
                .node_id
                .bytes()
                .fold(0u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32));
            format!("198.51.{}.{}", (hash >> 8) % 256, hash % 256)
        });
        let ssh_endpoint = format!("root@{node_ip}:{}", self.ssh_port);
        sqlx::query(
            "INSERT INTO nodes (
                node_id, bourse_provider_id, provider_status, lifecycle, address_claimed,
                ssh_endpoint, node_ip, ssh_port, ssh_user, host_key_lines, gpu_count,
                gpu_category, hourly_rate_cents, status, verification_state,
                last_node_check, last_provider_health_check, active_rental_id, created_at
             ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'root', '', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(&self.node_id)
        .bind(&self.bourse_provider_id)
        .bind(&self.provider_status)
        .bind(&self.lifecycle)
        .bind(self.address_claimed as i64)
        .bind(&ssh_endpoint)
        .bind(&node_ip)
        .bind(self.ssh_port as i64)
        .bind(self.gpu_count)
        .bind(&self.gpu_category)
        .bind(self.hourly_rate_cents)
        .bind(&self.status)
        .bind(&self.verification_state)
        .bind(&self.last_node_check)
        .bind(&self.last_provider_health_check)
        .bind(&self.active_rental_id)
        .bind(self.created_at.to_rfc3339())
        .execute(persistence.pool())
        .await?;
        Ok(self.node_id)
    }
}

/// Insert a verification log row.
pub(crate) async fn insert_verification_log(
    persistence: &SimplePersistence,
    node_id: &str,
    timestamp: DateTime<Utc>,
    success: bool,
    with_binary_validation: bool,
) -> anyhow::Result<()> {
    let now = Utc::now();
    let log_id = uuid::Uuid::new_v4().to_string();
    let score = if success { 1.0 } else { 0.0 };
    let binary_validation = with_binary_validation.then_some("binary_validation_data");

    sqlx::query(
        "INSERT INTO verification_logs (id, node_id, verification_type, timestamp, score, success, details, duration_ms, last_binary_validation, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
    )
    .bind(log_id)
    .bind(node_id)
    .bind("gpu_validation")
    .bind(timestamp.to_rfc3339())
    .bind(score)
    .bind(success as i32)
    .bind("{}")
    .bind(1000i64)
    .bind(binary_validation)
    .bind(now.to_rfc3339())
    .bind(now.to_rfc3339())
    .execute(persistence.pool())
    .await?;
    Ok(())
}
