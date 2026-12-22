//! GPU Profile Repository
//!
//! Provides CRUD operations for GPU profiles

use anyhow::Result;
use chrono::{DateTime, Utc};
use sqlx::{Row, SqlitePool};
use std::collections::{hash_map::Entry as HashMapEntry, HashMap};
use tracing::{debug, info, warn};

use crate::gpu::NodeGpuProfile;
use crate::persistence::availability_log::{AvailabilityEventRequest, AvailabilitySource};
use crate::persistence::SimplePersistence;
use basilica_common::types::GpuCategory;
use std::str::FromStr;

/// Repository for GPU profile operations
pub struct GpuProfileRepository {
    pool: SqlitePool,
}

impl GpuProfileRepository {
    /// Create a new repository instance
    pub fn new(pool: SqlitePool) -> Self {
        Self { pool }
    }

    /// Get reference to the underlying pool
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    /// Get a node's gpu assignment counts by normalized model name
    async fn get_gpu_counts_from_assignments(&self, node_id: &str) -> Result<HashMap<String, u32>> {
        let query = r#"
            SELECT gpu_name, COUNT(*) as count
            FROM gpu_uuid_assignments
            WHERE node_id = ?
            GROUP BY gpu_name
        "#;

        let rows = sqlx::query(query)
            .bind(node_id)
            .fetch_all(&self.pool)
            .await?;

        let mut gpu_counts = HashMap::new();
        for row in rows {
            let gpu_name: String = row.get("gpu_name");
            let count: i64 = row.get("count");

            let category = GpuCategory::from_str(&gpu_name).unwrap();
            let normalized_name = category.to_string();

            *gpu_counts.entry(normalized_name).or_insert(0) += count as u32;
        }

        Ok(gpu_counts)
    }

    /// Get a provider's gpu assignments by node
    pub async fn get_provider_gpu_assignments(
        &self,
        bourse_provider_id: &str,
    ) -> Result<HashMap<String, (u32, String, f64)>, anyhow::Error> {
        let simple_persistence = SimplePersistence::with_pool(self.pool.clone());
        let assignments_rows = simple_persistence
            .get_provider_gpu_uuid_assignments(bourse_provider_id)
            .await?;
        let mut assignments = HashMap::new();
        for (node_id, count, name, memory_gb) in assignments_rows {
            match assignments.entry(node_id.clone()) {
                HashMapEntry::Occupied(mut entry) => {
                    // impossible case, but log a warning if it happens
                    let (existing_count, existing_name, existing_memory) = entry.get();
                    let total_count = *existing_count + count;
                    warn!(
                        "Data inconsistency: node {} has multiple GPU models ({} and {}). Aggregating counts.",
                        node_id, existing_name, name
                    );
                    if count > *existing_count {
                        entry.insert((total_count, name, memory_gb));
                    } else {
                        entry.insert((total_count, existing_name.clone(), *existing_memory));
                    }
                }
                HashMapEntry::Vacant(entry) => {
                    entry.insert((count, name, memory_gb));
                }
            }
        }

        Ok(assignments)
    }

    /// Store or update a node's GPU profile
    pub async fn upsert_gpu_profile(&self, profile: &NodeGpuProfile) -> Result<()> {
        let actual_gpu_counts = self
            .get_gpu_counts_from_assignments(&profile.node_id)
            .await?;

        let gpu_counts_to_store = if !actual_gpu_counts.is_empty() {
            &actual_gpu_counts
        } else {
            &profile.gpu_counts
        };

        let gpu_counts_json = serde_json::to_string(gpu_counts_to_store)?;

        let query = r#"
            INSERT INTO node_gpu_profiles (
                node_id, bourse_provider_id, gpu_counts_json,
                total_score, verification_count, last_updated, last_successful_validation, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(node_id) DO UPDATE SET
                bourse_provider_id = excluded.bourse_provider_id,
                gpu_counts_json = excluded.gpu_counts_json,
                total_score = excluded.total_score,
                verification_count = excluded.verification_count,
                last_updated = excluded.last_updated,
                last_successful_validation = CASE
                    WHEN excluded.last_successful_validation IS NOT NULL
                    THEN excluded.last_successful_validation
                    ELSE node_gpu_profiles.last_successful_validation
                END
        "#;

        sqlx::query(query)
            .bind(&profile.node_id)
            .bind(&profile.bourse_provider_id)
            .bind(&gpu_counts_json)
            .bind(profile.total_score)
            .bind(profile.verification_count as i64)
            .bind(profile.last_updated.to_rfc3339())
            .bind(profile.last_successful_validation.map(|dt| dt.to_rfc3339()))
            .execute(&self.pool)
            .await?;

        debug!(
            node_id = %profile.node_id,
            "GPU profile stored with actual counts"
        );

        Ok(())
    }

    /// Get a specific node's GPU profile
    pub async fn get_gpu_profile(&self, node_id: &str) -> Result<Option<NodeGpuProfile>> {
        let profile_query = r#"
            SELECT bourse_provider_id, total_score, verification_count, last_updated,
                   last_successful_validation
            FROM node_gpu_profiles
            WHERE node_id = ?
        "#;

        let profile_row = sqlx::query(profile_query)
            .bind(node_id)
            .fetch_optional(&self.pool)
            .await?;

        match profile_row {
            Some(row) => {
                let bourse_provider_id: String = row.get("bourse_provider_id");
                let total_score: f64 = row.get("total_score");
                let verification_count: i64 = row.get("verification_count");
                let last_updated_str: String = row.get("last_updated");
                let last_successful_validation_str: Option<String> =
                    row.get("last_successful_validation");

                let gpu_counts = self.get_gpu_counts_from_assignments(node_id).await?;

                if gpu_counts.is_empty() {
                    return Ok(None);
                }

                let last_updated =
                    DateTime::parse_from_rfc3339(&last_updated_str)?.with_timezone(&Utc);
                let last_successful_validation = last_successful_validation_str
                    .map(|s| DateTime::parse_from_rfc3339(&s).map(|dt| dt.with_timezone(&Utc)))
                    .transpose()?;

                Ok(Some(NodeGpuProfile {
                    node_id: node_id.to_string(),
                    bourse_provider_id,
                    gpu_counts,
                    total_score,
                    verification_count: verification_count as u32,
                    last_updated,
                    last_successful_validation,
                }))
            }
            None => Ok(None),
        }
    }

    /// Get all GPU profiles
    pub async fn get_all_gpu_profiles(&self) -> Result<Vec<NodeGpuProfile>> {
        let query = r#"
            SELECT DISTINCT g.node_id, g.bourse_provider_id
            FROM gpu_uuid_assignments g
            INNER JOIN nodes me ON g.node_id = me.node_id
            WHERE me.status IN ('online', 'verified')
            ORDER BY g.node_id
        "#;

        let rows = sqlx::query(query).fetch_all(&self.pool).await?;

        let mut profiles = Vec::new();
        for row in rows {
            let node_id: String = row.get("node_id");
            let bourse_provider_id: String = row.get("bourse_provider_id");

            let gpu_counts = self.get_gpu_counts_from_assignments(&node_id).await?;
            if gpu_counts.is_empty() {
                continue;
            }

            profiles.push(
                self.build_profile(node_id, bourse_provider_id, gpu_counts)
                    .await?,
            );
        }

        Ok(profiles)
    }

    /// Get profiles by GPU model
    pub async fn get_profiles_by_gpu_model(&self, gpu_model: &str) -> Result<Vec<NodeGpuProfile>> {
        let query = r#"
            SELECT DISTINCT g.node_id, g.bourse_provider_id
            FROM gpu_uuid_assignments g
            INNER JOIN nodes me ON g.node_id = me.node_id
            WHERE me.status IN ('online', 'verified')
                AND g.gpu_name LIKE '%' || ? || '%'
            ORDER BY g.node_id
        "#;

        let rows = sqlx::query(query)
            .bind(gpu_model)
            .fetch_all(&self.pool)
            .await?;

        let mut profiles = Vec::new();
        for row in rows {
            let node_id: String = row.get("node_id");
            let bourse_provider_id: String = row.get("bourse_provider_id");

            let assignment_rows = sqlx::query(
                "SELECT gpu_name, COUNT(DISTINCT gpu_uuid) AS count
                 FROM gpu_uuid_assignments
                 WHERE node_id = ?
                 GROUP BY gpu_name",
            )
            .bind(&node_id)
            .fetch_all(&self.pool)
            .await?;
            let gpu_counts: HashMap<String, u32> = assignment_rows
                .iter()
                .map(|r| {
                    (
                        r.get::<String, _>("gpu_name"),
                        r.get::<i64, _>("count") as u32,
                    )
                })
                .filter(|(name, _)| name.contains(gpu_model))
                .collect();

            if gpu_counts.is_empty() {
                continue;
            }

            profiles.push(
                self.build_profile(node_id, bourse_provider_id, gpu_counts)
                    .await?,
            );
        }

        Ok(profiles)
    }

    /// Assemble a node's profile from its verification history
    async fn build_profile(
        &self,
        node_id: String,
        bourse_provider_id: String,
        gpu_counts: HashMap<String, u32>,
    ) -> Result<NodeGpuProfile> {
        let score_query = r#"
            SELECT
                COALESCE(AVG(score), 0.0) as avg_score,
                COUNT(*) as verification_count
            FROM verification_logs vl
            WHERE vl.node_id = ?
            AND vl.success = 1
            AND vl.timestamp > datetime('now', '-3 hours')
        "#;

        let score_row = sqlx::query(score_query)
            .bind(&node_id)
            .fetch_one(&self.pool)
            .await?;

        let total_score: f64 = score_row.get("avg_score");
        let verification_count: i64 = score_row.get("verification_count");

        let latest_successful_validation_query = r#"
            SELECT MAX(vl.timestamp) AS latest_timestamp
            FROM verification_logs vl
            WHERE vl.node_id = ?
            AND vl.success = 1
        "#;

        let latest_successful_validation = sqlx::query(latest_successful_validation_query)
            .bind(&node_id)
            .fetch_optional(&self.pool)
            .await?;

        let last_successful_validation = if let Some(row) = latest_successful_validation {
            let timestamp_str: Option<String> = row.get("latest_timestamp");
            timestamp_str.and_then(|s| {
                DateTime::parse_from_rfc3339(&s)
                    .ok()
                    .map(|dt| dt.with_timezone(&Utc))
            })
        } else {
            None
        };

        // Retrieve existing last_updated from the stored profile if it exists
        let last_updated_query = r#"
            SELECT last_updated
            FROM node_gpu_profiles
            WHERE node_id = ?
        "#;

        let last_updated = sqlx::query(last_updated_query)
            .bind(&node_id)
            .fetch_optional(&self.pool)
            .await?
            .and_then(|row| {
                let timestamp_str: Option<String> = row.get("last_updated");
                timestamp_str.and_then(|s| {
                    DateTime::parse_from_rfc3339(&s)
                        .ok()
                        .map(|dt| dt.with_timezone(&Utc))
                })
            })
            .unwrap_or_else(Utc::now);

        Ok(NodeGpuProfile {
            node_id,
            bourse_provider_id,
            gpu_counts,
            total_score,
            verification_count: verification_count as u32,
            last_updated,
            last_successful_validation,
        })
    }

    /// Delete old profiles that haven't been updated in N days
    pub async fn cleanup_old_profiles(&self, days_old: i64) -> Result<u64> {
        let cutoff_date = Utc::now() - chrono::Duration::days(days_old);

        let query = r#"
            DELETE FROM node_gpu_profiles
            WHERE last_updated < ?
        "#;

        let result = sqlx::query(query)
            .bind(cutoff_date.to_rfc3339())
            .execute(&self.pool)
            .await?;

        let deleted = result.rows_affected();

        if deleted > 0 {
            info!("Cleaned up {} old GPU profiles", deleted);
        }

        Ok(deleted)
    }

    /// Clean up stale nodes and orphan GPU profiles
    pub async fn cleanup_stale_nodes(&self) -> Result<usize> {
        let stale_threshold = Utc::now() - chrono::Duration::minutes(30);

        info!(
            "Cleaning up nodes with stale verifier node checks (>30 minutes). since: {}",
            stale_threshold
        );

        let mut tx = self.pool.begin().await?;

        let stale_nodes_query = r#"
            SELECT node_id, bourse_provider_id
            FROM nodes
            WHERE status IN ('online', 'verified')
            AND active_rental_id IS NULL
            AND (last_node_check IS NULL OR datetime(last_node_check) < datetime(?))
        "#;

        let stale_nodes = sqlx::query(stale_nodes_query)
            .bind(stale_threshold.to_rfc3339())
            .fetch_all(&mut *tx)
            .await?;

        let stale_count = stale_nodes.len();
        let mut total_assignments_deleted = 0u64;
        let mut stale_pairs = Vec::with_capacity(stale_count);

        for row in stale_nodes {
            let node_id: String = row.get("node_id");
            let bourse_provider_id: String = row.get("bourse_provider_id");
            stale_pairs.push((bourse_provider_id.clone(), node_id.clone()));

            let delete_assignments = r#"
                DELETE FROM gpu_uuid_assignments
                WHERE node_id = ? AND bourse_provider_id = ?
            "#;

            let result = sqlx::query(delete_assignments)
                .bind(&node_id)
                .bind(&bourse_provider_id)
                .execute(&mut *tx)
                .await?;

            total_assignments_deleted += result.rows_affected();

            if result.rows_affected() > 0 {
                debug!(
                    "Deleted {} GPU assignments for stale node {}",
                    result.rows_affected(),
                    node_id
                );
            }

            let mark_offline = r#"
                UPDATE nodes
                SET status = 'offline'
                WHERE node_id = ?
            "#;

            sqlx::query(mark_offline)
                .bind(&node_id)
                .execute(&mut *tx)
                .await?;
        }

        let orphan_query = r#"
            DELETE FROM node_gpu_profiles
            WHERE node_id IN (
                SELECT ngp.node_id
                FROM node_gpu_profiles ngp
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM gpu_uuid_assignments gua
                    WHERE gua.node_id = ngp.node_id
                )
            )
        "#;

        let orphan_result = sqlx::query(orphan_query).execute(&mut *tx).await?;

        let orphan_count = orphan_result.rows_affected();

        tx.commit().await?;

        if stale_count > 0 {
            info!(
                "Marked {} stale nodes as offline and deleted {} GPU assignments",
                stale_count, total_assignments_deleted
            );

            SimplePersistence::with_pool(self.pool.clone())
                .record_availability_events(
                    stale_pairs
                        .into_iter()
                        .map(|(bourse_provider_id, node_id)| AvailabilityEventRequest {
                            bourse_provider_id,
                            node_id,
                            is_available: false,
                            is_rented: Some(false),
                            is_validated: false,
                            source: AvailabilitySource::StaleNodeCleanup,
                            source_metadata: None,
                            observed_at: Utc::now(),
                        })
                        .collect(),
                )
                .await;
        }

        if orphan_count > 0 {
            info!("Cleaned up {} orphan GPU profiles", orphan_count);
        }

        Ok(stale_count)
    }
}

/// GPU profile statistics
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GpuProfileStatistics {
    pub total_profiles: u64,
    pub gpu_model_distribution: HashMap<String, u64>,
    pub average_score_by_model: HashMap<String, f64>,
    pub total_gpus_by_model: HashMap<String, u32>,
    pub last_updated: DateTime<Utc>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::test_support::TestNode;
    use crate::persistence::SimplePersistence;
    use chrono::Utc;
    use std::collections::HashMap;

    use tempfile::NamedTempFile;

    fn test_profile(
        index: u32,
        gpu_counts: HashMap<String, u32>,
        total_score: f64,
        verification_count: u32,
    ) -> NodeGpuProfile {
        NodeGpuProfile {
            node_id: format!("node-{index}"),
            bourse_provider_id: format!("provider-{index}"),
            gpu_counts,
            total_score,
            verification_count,
            last_updated: Utc::now(),
            last_successful_validation: None,
        }
    }

    /// Helper function to seed all required data for GPU profile tests
    async fn seed_test_data(
        persistence: &SimplePersistence,
        gpu_repo: &GpuProfileRepository,
        profiles: &[NodeGpuProfile],
    ) -> anyhow::Result<()> {
        let now = Utc::now();

        for profile in profiles {
            // Store basic profile data
            gpu_repo.upsert_gpu_profile(profile).await?;

            // Seed gpu_uuid_assignments table
            for (gpu_model, count) in &profile.gpu_counts {
                for i in 0..*count {
                    let gpu_uuid = format!("gpu-{}-{}-{}", profile.node_id, gpu_model, i);
                    sqlx::query(
                        "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, gpu_memory_gb, last_verified)
                         VALUES (?, ?, ?, ?, ?, ?, ?)"
                    )
                    .bind(&gpu_uuid)
                    .bind(i as i32)
                    .bind(&profile.node_id)
                    .bind(&profile.bourse_provider_id)
                    .bind(gpu_model)
                    .bind(80i64) // Default 80GB for test data
                    .bind(now.to_rfc3339())
                    .execute(persistence.pool())
                    .await?;
                }
            }

            // Seed nodes table
            TestNode::new(&profile.bourse_provider_id, &profile.node_id)
                .gpus(profile.gpu_counts.values().sum::<u32>() as i64)
                .port(8080)
                .insert(persistence)
                .await?;

            // Seed verification_logs table if there's a successful validation
            if let Some(last_successful) = profile.last_successful_validation {
                let log_id = uuid::Uuid::new_v4().to_string();
                sqlx::query(
                    "INSERT INTO verification_logs (id, node_id, verification_type, timestamp, score, success, details, duration_ms, error_message, created_at, updated_at)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                )
                .bind(&log_id)
                .bind(&profile.node_id)
                .bind("gpu_validation")
                .bind(last_successful.to_rfc3339())
                .bind(profile.total_score)
                .bind(1)
                .bind("{}")
                .bind(1000i64)
                .bind(Option::<String>::None)
                .bind(now.to_rfc3339())
                .bind(now.to_rfc3339())
                .execute(persistence.pool())
                .await?;
            }
        }

        Ok(())
    }

    async fn create_test_pool() -> Result<(SqlitePool, NamedTempFile)> {
        let temp_file = NamedTempFile::new()?;
        let db_path = temp_file.path().to_str().unwrap();

        // Create a new persistence instance which will handle the database creation and migrations
        let persistence = crate::persistence::SimplePersistence::new(db_path).await?;
        persistence.run_migrations().await?;

        // Return the pool from the persistence instance along with the temp file to keep it alive
        Ok((persistence.pool().clone(), temp_file))
    }

    #[tokio::test]
    async fn test_gpu_profile_storage() {
        let (pool, _temp_file) = create_test_pool().await.unwrap();
        let repo = GpuProfileRepository::new(pool.clone());

        // Create a test profile
        let mut gpu_counts = HashMap::new();
        gpu_counts.insert("A100".to_string(), 2);

        let profile = test_profile(1, gpu_counts, 0.85, 5);

        // Seed required data including GPU assignments
        let persistence = SimplePersistence::with_pool(pool);
        seed_test_data(&persistence, &repo, std::slice::from_ref(&profile))
            .await
            .unwrap();

        // Retrieve the profile
        let retrieved = repo.get_gpu_profile(&profile.node_id).await.unwrap();
        assert!(retrieved.is_some());

        let retrieved_profile = retrieved.unwrap();
        // Verify the profile was stored correctly
        assert_eq!(retrieved_profile.total_score, profile.total_score);
        assert_eq!(
            retrieved_profile.bourse_provider_id,
            profile.bourse_provider_id
        );
        assert_eq!(
            retrieved_profile.verification_count,
            profile.verification_count
        );
        // Check GPU counts are properly normalized and retrieved
        assert_eq!(retrieved_profile.gpu_counts.get("A100"), Some(&2));
    }

    #[tokio::test]
    async fn test_profile_update() {
        let (pool, _temp_file) = create_test_pool().await.unwrap();
        let repo = GpuProfileRepository::new(pool.clone());
        let persistence = SimplePersistence::with_pool(pool.clone());

        let mut gpu_counts = HashMap::new();
        gpu_counts.insert("A100".to_string(), 1);

        // Initial profile
        let profile1 = test_profile(1, gpu_counts.clone(), 0.5, 1);

        // Seed initial data with 1 GPU
        seed_test_data(&persistence, &repo, std::slice::from_ref(&profile1))
            .await
            .unwrap();

        // Add another GPU assignment
        sqlx::query(
            "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, last_verified)
             VALUES (?, ?, ?, ?, ?, ?)"
        )
        .bind("gpu-node-1-A100-1")
        .bind(1i32)
        .bind(&profile1.node_id)
        .bind(&profile1.bourse_provider_id)
        .bind("A100")
        .bind(Utc::now().to_rfc3339())
        .execute(&pool)
        .await
        .unwrap();

        // Update profile with new score
        gpu_counts.insert("A100".to_string(), 2);
        let profile2 = test_profile(1, gpu_counts, 0.8, 2);

        repo.upsert_gpu_profile(&profile2).await.unwrap();

        // Verify update
        let retrieved = repo.get_gpu_profile(&profile1.node_id).await.unwrap();
        assert!(retrieved.is_some());
        let retrieved = retrieved.unwrap();
        assert_eq!(retrieved.total_score, 0.8);
        assert_eq!(retrieved.verification_count, 2);
        // GPU count should reflect actual assignments (2)
        assert_eq!(retrieved.gpu_counts.get("A100"), Some(&2));
    }

    #[tokio::test]
    async fn test_get_profiles_by_gpu_model() {
        let (pool, _temp_file) = create_test_pool().await.unwrap();
        let repo = GpuProfileRepository::new(pool.clone());

        // Create profiles with different GPU models
        let mut profiles = Vec::new();
        for i in 0..3 {
            let mut gpu_counts = HashMap::new();
            let model = if i < 2 { "A100" } else { "H100" };
            gpu_counts.insert(model.to_string(), 1);

            profiles.push(test_profile(i, gpu_counts, 0.5 + (i as f64 * 0.1), 1));
        }

        // Seed all required data
        let persistence = SimplePersistence::with_pool(pool);
        seed_test_data(&persistence, &repo, &profiles)
            .await
            .unwrap();

        // Query A100 profiles
        let a100_profiles = repo.get_profiles_by_gpu_model("A100").await.unwrap();
        assert_eq!(a100_profiles.len(), 2);

        // Query H100 profiles
        let h100_profiles = repo.get_profiles_by_gpu_model("H100").await.unwrap();
        assert_eq!(h100_profiles.len(), 1);
    }

    #[tokio::test]
    async fn test_gpu_assignments_with_data_inconsistency() {
        let (pool, _temp_file) = create_test_pool().await.unwrap();
        let repo = GpuProfileRepository::new(pool.clone());
        let persistence = SimplePersistence::with_pool(pool.clone());

        let bourse_provider_id = "provider-1";
        let node_id = "exec_1";

        // Insert node
        TestNode::new(bourse_provider_id, node_id)
            .ip("127.0.0.1")
            .port(8080)
            .gpus(5) // Total GPUs
            .insert(&persistence)
            .await
            .unwrap();

        // Manually insert inconsistent data - same node with different GPU models
        // This shouldn't happen in reality but we handle it defensively
        // 3 A100s
        for i in 0..3 {
            sqlx::query(
                "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, gpu_memory_gb, last_verified, created_at, updated_at)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            )
            .bind(format!("gpu-a100-{}", i))
            .bind(i)
            .bind(node_id)
            .bind(bourse_provider_id)
            .bind("A100")
            .bind(80.0)
            .bind(Utc::now().to_rfc3339())
            .bind(Utc::now().to_rfc3339())
            .bind(Utc::now().to_rfc3339())
            .execute(&pool)
            .await
            .unwrap();
        }

        // 2 H100s (incorrect data - node can't have mixed models)
        for i in 0..2 {
            sqlx::query(
                "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, gpu_memory_gb, last_verified, created_at, updated_at)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            )
            .bind(format!("gpu-h100-{}", i))
            .bind(i + 3)
            .bind(node_id)
            .bind(bourse_provider_id)
            .bind("H100")
            .bind(80.0)
            .bind(Utc::now().to_rfc3339())
            .bind(Utc::now().to_rfc3339())
            .bind(Utc::now().to_rfc3339())
            .execute(&pool)
            .await
            .unwrap();
        }

        // Get assignments - should aggregate and keep the model with higher count
        let assignments = repo
            .get_provider_gpu_assignments(bourse_provider_id)
            .await
            .unwrap();

        // Should have only one entry per node
        assert_eq!(assignments.len(), 1);
        assert!(assignments.contains_key(node_id));

        let (count, gpu_model, memory) = assignments.get(node_id).unwrap();
        // Should aggregate counts: 3 + 2 = 5
        assert_eq!(*count, 5);
        // Should keep A100 (had higher count: 3 > 2)
        assert_eq!(gpu_model, "A100");
        assert_eq!(*memory, 80.0);
    }

    #[tokio::test]
    async fn test_cleanup_old_profiles() {
        let (pool, _temp_file) = create_test_pool().await.unwrap();
        let repo = GpuProfileRepository::new(pool);

        // Create an old profile
        let mut gpu_counts = HashMap::new();
        gpu_counts.insert("A100".to_string(), 1);

        let mut old_profile = test_profile(1, gpu_counts.clone(), 0.5, 1);
        old_profile.last_updated = Utc::now() - chrono::Duration::days(31);

        // Manually insert with old timestamp
        let query = r#"
            INSERT INTO node_gpu_profiles (
                node_id, bourse_provider_id, gpu_counts_json,
                total_score, verification_count, last_updated, last_successful_validation, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        "#;

        sqlx::query(query)
            .bind(&old_profile.node_id)
            .bind(&old_profile.bourse_provider_id)
            .bind(serde_json::to_string(&old_profile.gpu_counts).unwrap())
            .bind(old_profile.total_score)
            .bind(old_profile.verification_count as i64)
            .bind(old_profile.last_updated.to_rfc3339())
            .bind(
                old_profile
                    .last_successful_validation
                    .map(|dt| dt.to_rfc3339()),
            )
            .execute(&repo.pool)
            .await
            .unwrap();

        // Create a recent profile
        let recent_profile = test_profile(2, gpu_counts, 0.8, 1);

        repo.upsert_gpu_profile(&recent_profile).await.unwrap();

        // Cleanup profiles older than 30 days
        let deleted = repo.cleanup_old_profiles(30).await.unwrap();
        assert_eq!(deleted, 1);

        // Verify only recent profile remains in the database
        let remaining_count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM node_gpu_profiles")
            .fetch_one(&repo.pool)
            .await
            .unwrap();
        assert_eq!(remaining_count, 1);

        // Verify it's the recent profile that remains
        let remaining_node: String = sqlx::query_scalar("SELECT node_id FROM node_gpu_profiles")
            .fetch_one(&repo.pool)
            .await
            .unwrap();
        assert_eq!(remaining_node, recent_profile.node_id);
    }
}
