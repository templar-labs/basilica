use chrono::{DateTime, Duration, Utc};
use sqlx::sqlite::SqlitePoolOptions;
use sqlx::{Row, SqlitePool};
use std::collections::HashMap;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tracing::info;

// Re-export entities for ban system
pub use crate::persistence::entities::{MisbehaviourLog, MisbehaviourType};
/// Default for how many nodes of one provider are verified at a time
pub const DEFAULT_PER_PROVIDER_VERIFICATION_CONCURRENCY: usize = 2;

#[derive(Debug, Clone)]
pub struct SimplePersistence {
    pub(crate) pool: SqlitePool,
    /// Nodes of one provider handed to a verification task at a time
    per_provider_verification_concurrency: Arc<AtomicUsize>,
    /// Round-robin position per provider (the last node id handed out), so
    /// nodes the running pipeline skips cannot starve the others
    verification_cursor: Arc<Mutex<HashMap<String, String>>>,
}

impl SimplePersistence {
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }
}

impl SimplePersistence {
    pub fn with_pool(pool: SqlitePool) -> Self {
        Self::from_pool(pool)
    }

    fn from_pool(pool: SqlitePool) -> Self {
        Self {
            pool,
            per_provider_verification_concurrency: Arc::new(AtomicUsize::new(
                DEFAULT_PER_PROVIDER_VERIFICATION_CONCURRENCY,
            )),
            verification_cursor: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Set how many nodes of one provider are in verification at a time
    pub fn set_per_provider_verification_concurrency(&self, limit: usize) {
        self.per_provider_verification_concurrency
            .store(limit.max(1), Ordering::Relaxed);
    }

    pub(crate) fn per_provider_verification_concurrency(&self) -> usize {
        self.per_provider_verification_concurrency
            .load(Ordering::Relaxed)
            .max(1)
    }

    /// The node ids after the provider's cursor (wrapping), advancing it
    pub(crate) fn rotate_verification_nodes(
        &self,
        bourse_provider_id: &str,
        mut node_ids: Vec<String>,
        limit: usize,
    ) -> Vec<String> {
        node_ids.sort();
        node_ids.dedup();
        if node_ids.len() <= limit {
            return node_ids;
        }
        let mut cursor = self
            .verification_cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let start = cursor
            .get(bourse_provider_id)
            .map(|last| node_ids.partition_point(|id| id <= last))
            .unwrap_or(0);
        let picked: Vec<String> = node_ids
            .iter()
            .cycle()
            .skip(start)
            .take(limit)
            .cloned()
            .collect();
        if let Some(last) = picked.last() {
            cursor.insert(bourse_provider_id.to_string(), last.clone());
        }
        picked
    }

    #[cfg(test)]
    pub async fn for_testing() -> Result<Self, anyhow::Error> {
        let pool = SqlitePool::connect(":memory:").await?;

        sqlx::query("PRAGMA journal_mode = WAL")
            .execute(&pool)
            .await?;
        sqlx::query("PRAGMA busy_timeout = 5000")
            .execute(&pool)
            .await?;
        sqlx::query("PRAGMA synchronous = NORMAL")
            .execute(&pool)
            .await?;

        let instance = Self::from_pool(pool);
        instance.run_migrations().await?;

        Ok(instance)
    }

    pub async fn new(database_path: &str) -> Result<Self, anyhow::Error> {
        let db_url = if database_path.starts_with("sqlite:") {
            database_path.to_string()
        } else {
            format!("sqlite:{database_path}")
        };

        let final_url = if db_url.contains("?") {
            db_url
        } else {
            format!("{db_url}?mode=rwc")
        };

        let pool = SqlitePoolOptions::new()
            .max_connections(16)
            .min_connections(2)
            .acquire_timeout(std::time::Duration::from_secs(30))
            .idle_timeout(Some(std::time::Duration::from_secs(600)))
            .connect(&final_url)
            .await?;

        sqlx::query("PRAGMA journal_mode = WAL")
            .execute(&pool)
            .await?;
        sqlx::query("PRAGMA busy_timeout = 30000")
            .execute(&pool)
            .await?;
        sqlx::query("PRAGMA synchronous = NORMAL")
            .execute(&pool)
            .await?;
        sqlx::query("PRAGMA wal_autocheckpoint = 1000")
            .execute(&pool)
            .await?;

        info!("SQLite pool initialized: max_connections=16, busy_timeout=30s, WAL mode");

        Ok(Self::from_pool(pool))
    }

    pub async fn run_migrations(&self) -> Result<(), anyhow::Error> {
        info!("Running database migrations");

        sqlx::migrate!("./migrations")
            .run(&self.pool)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to run migrations: {}", e))?;

        info!("Database migrations completed successfully");
        Ok(())
    }

    // ============================================================================
    // Misbehaviour tracking methods for ban system
    // ============================================================================

    /// Get endpoint for a node
    pub async fn get_executor_endpoint(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
    ) -> Result<Option<String>, anyhow::Error> {
        let query = r#"
            SELECT ssh_endpoint
            FROM nodes
            WHERE bourse_provider_id = ? AND node_id = ?
        "#;

        let result = sqlx::query(query)
            .bind(bourse_provider_id)
            .bind(node_id)
            .fetch_optional(&self.pool)
            .await?;

        Ok(result.and_then(|row| row.get("ssh_endpoint")))
    }

    /// Insert a misbehaviour log entry
    pub async fn insert_misbehaviour_log(
        &self,
        log: &MisbehaviourLog,
    ) -> Result<(), anyhow::Error> {
        let query = r#"
            INSERT INTO executor_misbehaviour_log (
                bourse_provider_id, node_id, recorded_at,
                endpoint_executor, type_of_misbehaviour, details
            ) VALUES (?, ?, ?, ?, ?, ?)
        "#;

        sqlx::query(query)
            .bind(&log.bourse_provider_id)
            .bind(&log.node_id)
            .bind(log.recorded_at.to_rfc3339())
            .bind(&log.endpoint_executor)
            .bind(log.type_of_misbehaviour.as_str())
            .bind(&log.details)
            .execute(&self.pool)
            .await?;

        Ok(())
    }

    /// Get misbehaviour logs for a node within a time window.
    ///
    /// Logs are keyed by provider and node, and a node inherits the logs of its
    /// provider's other nodes that share a host key or have reported a GPU UUID
    /// in common, and of its retired or departed nodes that sat on the same IP
    /// (on any port). Logs are never shared across providers, and there is no
    /// provider-wide threshold in v1. The lookup reads the provider's node and
    /// GPU history rows on each call, which is acceptable at v1 volumes.
    /// The provider chooses ports and host keys freely, but not the hardware
    /// it re-adds, so retiring and re-adding a machine does not clear history.
    pub async fn get_misbehaviour_logs(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        since: Duration,
    ) -> Result<Vec<MisbehaviourLog>, anyhow::Error> {
        let cutoff_time = Utc::now() - since;

        let identities = sqlx::query(
            "SELECT node_id, node_ip, ssh_port, host_key_lines, lifecycle, in_directory FROM nodes
             WHERE bourse_provider_id = ?",
        )
        .bind(bourse_provider_id)
        .fetch_all(&self.pool)
        .await?;
        // Key type and key material identify a host key; the comment does not
        let key_ids = |lines: &str| -> std::collections::HashSet<String> {
            lines
                .lines()
                .filter_map(|line| {
                    let mut fields = line.split_whitespace();
                    Some(format!("{} {}", fields.next()?, fields.next()?))
                })
                .collect()
        };
        let gpu_rows = sqlx::query(
            "SELECT node_id, gpu_uuid FROM gpu_uuid_history WHERE bourse_provider_id = ?",
        )
        .bind(bourse_provider_id)
        .fetch_all(&self.pool)
        .await?;
        let mut gpus_by_node: std::collections::HashMap<String, std::collections::HashSet<String>> =
            std::collections::HashMap::new();
        for row in &gpu_rows {
            gpus_by_node
                .entry(row.get("node_id"))
                .or_default()
                .insert(row.get("gpu_uuid"));
        }
        let own_gpus = gpus_by_node.get(node_id).cloned().unwrap_or_default();
        let current = identities
            .iter()
            .find(|row| row.get::<String, _>("node_id") == node_id);
        let mut related: std::collections::HashSet<String> = std::collections::HashSet::new();
        related.insert(node_id.to_string());
        if let Some(current) = current {
            let ip: String = current.get("node_ip");
            let keys = key_ids(&current.get::<String, _>("host_key_lines"));
            for row in &identities {
                // A live neighbour on the same IP (another port, possible when
                // the operator raises the per-IP limit) is another machine and
                // is not blamed; only a retired or departed node's history moves
                // to whoever takes over its address
                let departed = row.get::<String, _>("lifecycle") == "retired"
                    || row.get::<i64, _>("in_directory") == 0;
                let same_ip = departed && row.get::<String, _>("node_ip") == ip;
                let shared_key =
                    !keys.is_disjoint(&key_ids(&row.get::<String, _>("host_key_lines")));
                let shared_gpu = gpus_by_node
                    .get(&row.get::<String, _>("node_id"))
                    .is_some_and(|gpus| !gpus.is_disjoint(&own_gpus));
                if same_ip || shared_key || shared_gpu {
                    related.insert(row.get("node_id"));
                }
            }
        }

        let query = r#"
            SELECT
                bourse_provider_id, node_id, recorded_at,
                endpoint_executor, type_of_misbehaviour, details,
                created_at
            FROM executor_misbehaviour_log
            WHERE bourse_provider_id = ?
                AND recorded_at >= ?
            ORDER BY recorded_at DESC
        "#;

        let rows: Vec<_> = sqlx::query(query)
            .bind(bourse_provider_id)
            .bind(cutoff_time.to_rfc3339())
            .fetch_all(&self.pool)
            .await?
            .into_iter()
            .filter(|row| related.contains(&row.get::<String, _>("node_id")))
            .collect();

        let mut logs = Vec::new();
        for row in rows {
            let bourse_provider_id: String = row.get("bourse_provider_id");
            let node_id: String = row.get("node_id");
            let recorded_at_str: String = row.get("recorded_at");
            let endpoint_executor: String = row.get("endpoint_executor");
            let type_str: String = row.get("type_of_misbehaviour");
            let details: String = row.get("details");
            let created_at_str: String = row.get("created_at");

            let recorded_at = DateTime::parse_from_rfc3339(&recorded_at_str)
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());

            let created_at = DateTime::parse_from_rfc3339(&created_at_str)
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());

            let type_of_misbehaviour =
                MisbehaviourType::from_str(&type_str).unwrap_or(MisbehaviourType::DeploymentFailed);

            logs.push(MisbehaviourLog {
                bourse_provider_id,
                node_id,
                recorded_at,
                endpoint_executor,
                type_of_misbehaviour,
                details,
                created_at,
                updated_at: created_at, // Use created_at as updated_at
            });
        }

        Ok(logs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::test_support::TestNode;

    #[tokio::test]
    async fn test_claimed_address_is_unique_among_live_nodes() {
        let persistence = SimplePersistence::for_testing()
            .await
            .expect("Failed to create persistence");

        TestNode::new("provider_1", "node-1")
            .ip("203.0.113.10")
            .port(8080)
            .insert(&persistence)
            .await
            .unwrap();

        // A second claimed node on the same address is refused
        let duplicate = TestNode::new("provider_2", "node-2")
            .ip("203.0.113.10")
            .port(8080)
            .insert(&persistence)
            .await;
        assert!(duplicate.is_err());

        // Another port is another address
        TestNode::new("provider_2", "node-3")
            .ip("203.0.113.10")
            .port(8081)
            .insert(&persistence)
            .await
            .unwrap();

        // Unclaimed nodes may share an address: the probe is deduplicated per target
        TestNode::new("provider_2", "node-4")
            .ip("203.0.113.10")
            .port(8080)
            .unclaimed()
            .verification_state("awaiting_setup")
            .insert(&persistence)
            .await
            .unwrap();

        // A retired node releases its address
        sqlx::query("UPDATE nodes SET lifecycle = 'retired' WHERE node_id = 'node-1'")
            .execute(&persistence.pool)
            .await
            .unwrap();
        TestNode::new("provider_2", "node-5")
            .ip("203.0.113.10")
            .port(8080)
            .insert(&persistence)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_gpu_uuid_assignment_is_unique() {
        let persistence = SimplePersistence::for_testing().await.unwrap();

        TestNode::new("provider_1", "exec1")
            .ip("203.0.113.100")
            .insert(&persistence)
            .await
            .unwrap();

        let gpu_uuid = "GPU-550e8400-e29b-41d4-a716-446655440000";
        sqlx::query(
            "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, last_verified)
             VALUES (?, 0, ?, ?, ?, datetime('now'))"
        )
            .bind(gpu_uuid)
            .bind("exec1")
            .bind("provider_1")
            .bind("NVIDIA A100")
            .execute(&persistence.pool)
            .await
            .unwrap();

        TestNode::new("provider_2", "exec2")
            .ip("203.0.113.101")
            .insert(&persistence)
            .await
            .unwrap();

        let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM nodes")
            .fetch_one(&persistence.pool)
            .await
            .unwrap();
        assert_eq!(count, 2);

        // The same GPU UUID cannot be assigned to a second node
        let duplicate = sqlx::query(
            "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, last_verified)
             VALUES (?, 0, ?, ?, ?, datetime('now'))"
        )
            .bind(gpu_uuid)
            .bind("exec2")
            .bind("provider_2")
            .bind("NVIDIA A100")
            .execute(&persistence.pool)
            .await;
        assert!(duplicate.is_err());

        let gpu_count: i64 =
            sqlx::query_scalar("SELECT COUNT(*) FROM gpu_uuid_assignments WHERE gpu_uuid = ?")
                .bind(gpu_uuid)
                .fetch_one(&persistence.pool)
                .await
                .unwrap();
        assert_eq!(gpu_count, 1);
    }

    #[tokio::test]
    async fn test_hardware_profile_enrichment() {
        let persistence = SimplePersistence::for_testing()
            .await
            .expect("Failed to create persistence");

        TestNode::new("provider_1", "exec1")
            .ip("203.0.113.100")
            .port(50051)
            .gpus(2)
            .insert(&persistence)
            .await
            .unwrap();

        persistence
            .store_node_hardware_profile(
                "exec1",
                Some("AMD EPYC 7763".to_string()),
                Some(64),
                Some(256),
                Some(1000),
                r#"{"cpu": "AMD EPYC 7763", "cores": 64, "ram": 256}"#,
            )
            .await
            .unwrap();

        persistence
            .store_node_network_profile(
                "exec1",
                Some("203.0.113.100".to_string()),
                Some("exec1.example.com".to_string()),
                Some("San Francisco".to_string()),
                Some("California".to_string()),
                Some("US".to_string()),
                Some("37.7749,-122.4194".to_string()),
                Some("AS12345 Example ISP".to_string()),
                Some("94102".to_string()),
                Some("America/Los_Angeles".to_string()),
                &chrono::Utc::now().to_rfc3339(),
                r#"{"city": "San Francisco", "region": "California", "country": "US"}"#,
            )
            .await
            .unwrap();

        sqlx::query(
            "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, last_verified)
             VALUES (?, ?, ?, ?, ?, datetime('now'))",
        )
        .bind("gpu-hw-profile-1")
        .bind(0i64)
        .bind("exec1")
        .bind("provider_1")
        .bind("NVIDIA A100")
        .execute(&persistence.pool)
        .await
        .unwrap();

        let nodes = persistence.get_provider_nodes("provider_1").await.unwrap();
        assert_eq!(nodes.len(), 1);

        let node = &nodes[0];
        assert_eq!(node.node_id, "exec1");
        assert_eq!(node.cpu_specs.model, "AMD EPYC 7763");
        assert_eq!(node.cpu_specs.cores, 64);
        assert_eq!(node.cpu_specs.memory_gb, 256);
        assert_eq!(
            node.location,
            Some("San Francisco/California/US".to_string())
        );

        let available = persistence
            .get_available_nodes(None, None, None, None)
            .await
            .unwrap();

        assert_eq!(available.len(), 1);
        let available_exec = &available[0];
        assert_eq!(available_exec.cpu_specs.model, "AMD EPYC 7763");
        assert_eq!(available_exec.cpu_specs.cores, 64);
        assert_eq!(available_exec.cpu_specs.memory_gb, 256);
        assert_eq!(
            available_exec.location,
            Some("San Francisco/California/US".to_string())
        );
    }

    #[tokio::test]
    async fn test_placement_requires_claimed_active_verified_nodes() {
        let persistence = SimplePersistence::for_testing().await.unwrap();

        for (i, node) in [
            TestNode::new("provider_1", "ready").ip("203.0.113.1"),
            TestNode::new("provider_1", "unclaimed")
                .ip("203.0.113.2")
                .unclaimed()
                .verification_state("awaiting_setup"),
            TestNode::new("provider_1", "unverified")
                .ip("203.0.113.3")
                .verification_state("verifying"),
            TestNode::new("provider_1", "draining")
                .ip("203.0.113.4")
                .lifecycle("draining"),
            TestNode::new("provider_2", "suspended")
                .ip("203.0.113.5")
                .provider_status("suspended"),
            TestNode::new("provider_2", "pending")
                .ip("203.0.113.6")
                .provider_status("pending"),
        ]
        .into_iter()
        .enumerate()
        {
            let node_id = node.insert(&persistence).await.unwrap();
            sqlx::query(
                "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, last_verified)
                 SELECT ?, 0, node_id, bourse_provider_id, 'NVIDIA A100', datetime('now') FROM nodes WHERE node_id = ?",
            )
            .bind(format!("gpu-{i}"))
            .bind(&node_id)
            .execute(&persistence.pool)
            .await
            .unwrap();
        }

        let available = persistence
            .get_available_nodes(None, None, None, None)
            .await
            .unwrap();
        let ids: Vec<&str> = available.iter().map(|n| n.node_id.as_str()).collect();
        assert_eq!(ids, vec!["ready"]);
    }

    fn misbehaviour(provider: &str, node: &str) -> MisbehaviourLog {
        MisbehaviourLog {
            bourse_provider_id: provider.to_string(),
            node_id: node.to_string(),
            recorded_at: Utc::now(),
            endpoint_executor: "203.0.113.10:22".to_string(),
            type_of_misbehaviour: MisbehaviourType::HaltedRental,
            details: "{}".to_string(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
        }
    }

    #[tokio::test]
    async fn misbehaviour_follows_a_retired_node_to_its_address_but_not_a_live_neighbour() {
        let persistence = SimplePersistence::for_testing().await.unwrap();
        TestNode::new("provider_1", "old")
            .ip("203.0.113.10")
            .port(22)
            .insert(&persistence)
            .await
            .unwrap();
        // The retired node released the address first
        sqlx::query("UPDATE nodes SET lifecycle = 'retired' WHERE node_id = 'old'")
            .execute(&persistence.pool)
            .await
            .unwrap();
        for (id, port) in [("neighbour", 2222), ("new", 22)] {
            TestNode::new("provider_1", id)
                .ip("203.0.113.10")
                .port(port)
                .insert(&persistence)
                .await
                .unwrap();
        }
        persistence
            .insert_misbehaviour_log(&misbehaviour("provider_1", "old"))
            .await
            .unwrap();
        persistence
            .insert_misbehaviour_log(&misbehaviour("provider_1", "neighbour"))
            .await
            .unwrap();
        persistence
            .insert_misbehaviour_log(&misbehaviour("provider_2", "other"))
            .await
            .unwrap();

        let logs = persistence
            .get_misbehaviour_logs("provider_1", "new", Duration::days(1))
            .await
            .unwrap();
        let mut seen: Vec<_> = logs.iter().map(|l| l.node_id.as_str()).collect();
        seen.sort();
        assert_eq!(seen, vec!["old"]);

        // The retired node's history moves to every node now on its address, but
        // the live neighbour's own history does not move to the others
        let logs = persistence
            .get_misbehaviour_logs("provider_1", "neighbour", Duration::days(1))
            .await
            .unwrap();
        let mut seen: Vec<_> = logs.iter().map(|l| l.node_id.as_str()).collect();
        seen.sort();
        assert_eq!(seen, vec!["neighbour", "old"]);
    }
}
