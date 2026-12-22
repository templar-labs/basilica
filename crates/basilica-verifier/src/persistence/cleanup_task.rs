//! Database cleanup task for periodic maintenance
//!
//! Removes old GPU profiles to prevent database bloat

use anyhow::Result;
use std::sync::Arc;
use tokio::time::{interval, Duration};
use tracing::{error, info};

use crate::persistence::availability_log::AvailabilityLogRepository;
use crate::persistence::gpu_profile_repository::GpuProfileRepository;

/// Configuration for cleanup tasks
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CleanupConfig {
    /// How often to run cleanup (in hours)
    pub run_interval_hours: u64,

    /// Delete GPU profiles older than this many days
    pub profile_retention_days: i64,

    /// Delete expired availability history older than this many days
    #[serde(default = "default_availability_retention_days")]
    pub availability_retention_days: i64,

    /// How often to run stale node cleanup (in minutes)
    pub stale_node_cleanup_cadence_minutes: u64,

    /// Whether cleanup is enabled
    pub enabled: bool,
}

impl Default for CleanupConfig {
    fn default() -> Self {
        Self {
            run_interval_hours: 24,
            profile_retention_days: 30,
            availability_retention_days: default_availability_retention_days(),
            stale_node_cleanup_cadence_minutes: 30,
            enabled: true,
        }
    }
}

fn default_availability_retention_days() -> i64 {
    90
}

/// Cleanup task runner
pub struct CleanupTask {
    config: CleanupConfig,
    gpu_repo: Arc<GpuProfileRepository>,
}

impl CleanupTask {
    /// Create a new cleanup task
    pub fn new(config: CleanupConfig, gpu_repo: Arc<GpuProfileRepository>) -> Self {
        Self { config, gpu_repo }
    }

    /// Start the cleanup task loop
    pub async fn start(&self) -> Result<()> {
        if !self.config.enabled {
            info!("Database cleanup task is disabled");
            return Ok(());
        }

        info!(
            "Starting database cleanup task - will run every {} hours, stale node cleanup every {} minutes (verifier node checks)",
            self.config.run_interval_hours, self.config.stale_node_cleanup_cadence_minutes
        );

        // Run both cleanup types concurrently
        tokio::try_join!(
            self.run_database_cleanup_loop(),
            self.run_stale_node_cleanup_loop()
        )?;

        Ok(())
    }

    /// Run the database cleanup loop (daily)
    async fn run_database_cleanup_loop(&self) -> Result<()> {
        let mut interval = interval(Duration::from_secs(self.config.run_interval_hours * 3600));

        loop {
            interval.tick().await;

            if let Err(e) = self.run_cleanup().await {
                error!("Database cleanup failed: {}", e);
            }
        }
    }

    /// Run the stale node cleanup loop
    async fn run_stale_node_cleanup_loop(&self) -> Result<()> {
        let mut interval = interval(Duration::from_secs(
            self.config.stale_node_cleanup_cadence_minutes * 60,
        ));

        loop {
            interval.tick().await;

            if let Err(e) = self.run_stale_node_cleanup().await {
                error!("Stale node cleanup failed: {}", e);
            }
        }
    }

    /// Run a single cleanup cycle
    pub async fn run_cleanup(&self) -> Result<()> {
        info!("Starting database cleanup");

        // Clean up old GPU profiles
        let profile_count = self
            .gpu_repo
            .cleanup_old_profiles(self.config.profile_retention_days)
            .await?;

        if profile_count > 0 {
            info!("Cleaned up {} old GPU profiles", profile_count);
        }

        let availability_count = AvailabilityLogRepository::new(self.gpu_repo.pool().clone())
            .cleanup_expired_rows(self.config.availability_retention_days)
            .await?;

        if availability_count > 0 {
            info!(
                "Cleaned up {} expired availability history rows",
                availability_count
            );
        }

        info!("Database cleanup completed");
        Ok(())
    }

    /// Run stale node cleanup
    async fn run_stale_node_cleanup(&self) -> Result<()> {
        info!("Starting stale node cleanup");

        let cleaned_count = self.gpu_repo.cleanup_stale_nodes().await?;

        if cleaned_count > 0 {
            info!(
                security = true,
                cleaned_nodes = cleaned_count,
                cleanup_reason = "stale_node_cleanup_task",
                "Cleaned up {} stale nodes (verifier node check >30m) and their GPU assignments",
                cleaned_count
            );
        } else {
            info!("No stale nodes found for cleanup (>30m verifier node check)");
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::NodeGpuProfile;
    use crate::persistence::SimplePersistence;
    use chrono::Utc;
    use std::collections::HashMap;
    use tempfile::NamedTempFile;

    async fn create_test_repo() -> Result<(Arc<GpuProfileRepository>, NamedTempFile)> {
        let temp_file = NamedTempFile::new()?;
        let db_path = temp_file.path().to_str().unwrap();
        let persistence = SimplePersistence::new(db_path).await?;
        persistence.run_migrations().await?;
        let repo = Arc::new(GpuProfileRepository::new(persistence.pool().clone()));
        Ok((repo, temp_file))
    }

    #[tokio::test]
    async fn test_cleanup_old_profiles() {
        let (repo, _temp_file) = create_test_repo().await.unwrap();

        // Create old and new profiles
        let mut gpu_counts = HashMap::new();
        gpu_counts.insert("A100".to_string(), 1);

        // Old profile (40 days old)
        let old_profile = NodeGpuProfile {
            node_id: "node-1".to_string(),
            bourse_provider_id: "provider-1".to_string(),
            gpu_counts: gpu_counts.clone(),
            total_score: 0.5,
            verification_count: 1,
            last_updated: Utc::now() - chrono::Duration::days(40),
            last_successful_validation: None,
        };

        // Manually insert old profile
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
            .execute(repo.pool())
            .await
            .unwrap();

        // Recent profile
        let recent_profile = NodeGpuProfile {
            node_id: "node-2".to_string(),
            bourse_provider_id: "provider-2".to_string(),
            gpu_counts,
            total_score: 0.8,
            verification_count: 1,
            last_updated: Utc::now(),
            last_successful_validation: None,
        };

        repo.upsert_gpu_profile(&recent_profile).await.unwrap();

        // Run cleanup
        let config = CleanupConfig {
            run_interval_hours: 24,
            profile_retention_days: 30,
            availability_retention_days: 90,
            stale_node_cleanup_cadence_minutes: 30,
            enabled: true,
        };

        let cleanup_task = CleanupTask::new(config, repo.clone());
        cleanup_task.run_cleanup().await.unwrap();

        // Verify only recent profile remains in the database
        let remaining_count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM node_gpu_profiles")
            .fetch_one(repo.pool())
            .await
            .unwrap();
        assert_eq!(remaining_count, 1);

        // Verify it's the recent profile that remains
        let remaining_node: String = sqlx::query_scalar("SELECT node_id FROM node_gpu_profiles")
            .fetch_one(repo.pool())
            .await
            .unwrap();
        assert_eq!(remaining_node, recent_profile.node_id);
    }

    #[tokio::test]
    async fn test_cleanup_config_default() {
        let config = CleanupConfig::default();
        assert_eq!(config.run_interval_hours, 24);
        assert_eq!(config.profile_retention_days, 30);
        assert_eq!(config.availability_retention_days, 90);
        assert!(config.enabled);
    }

    #[tokio::test]
    async fn test_cleanup_disabled() {
        let (repo, _temp_file) = create_test_repo().await.unwrap();

        let config = CleanupConfig {
            enabled: false,
            ..Default::default()
        };

        let cleanup_task = CleanupTask::new(config, repo);
        let result = cleanup_task.start().await;
        assert!(result.is_ok());
    }
}
