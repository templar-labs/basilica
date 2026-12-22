#[cfg(test)]
mod tests {
    use crate::gpu::NodeGpuProfile;
    use crate::persistence::test_support::TestNode;
    use crate::persistence::{gpu_profile_repository::GpuProfileRepository, SimplePersistence};
    use chrono::Utc;

    use std::collections::HashMap;
    use std::sync::Arc;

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

            let bourse_provider_id = profile.bourse_provider_id.clone();
            let node_id = profile.node_id.clone();

            // Seed nodes table with online status
            TestNode::new(&bourse_provider_id, &node_id)
                .status("online")
                .gpus(profile.gpu_counts.values().sum::<u32>() as i64)
                .port(50051)
                .insert(persistence)
                .await?;

            // Seed gpu_uuid_assignments table
            for (gpu_model, count) in &profile.gpu_counts {
                for i in 0..*count {
                    let gpu_uuid = format!("gpu-{}-{}-{}", profile.node_id, gpu_model, i);
                    sqlx::query(
                        "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, last_verified)
                         VALUES (?, ?, ?, ?, ?, ?)"
                    )
                    .bind(&gpu_uuid)
                    .bind(i as i32)
                    .bind(&node_id)
                    .bind(&bourse_provider_id)
                    .bind(gpu_model)
                    .bind(now.to_rfc3339())
                    .execute(persistence.pool())
                    .await?;
                }
            }

            // Seed verification_logs table if there's a successful validation
            if let Some(last_successful) = profile.last_successful_validation {
                let log_id = uuid::Uuid::new_v4().to_string();
                sqlx::query(
                    "INSERT INTO verification_logs (id, node_id, verification_type, timestamp, score, success, details, duration_ms, error_message, created_at, updated_at)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                )
                .bind(&log_id)
                .bind(&node_id)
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

    #[tokio::test]
    async fn test_epoch_based_filtering() -> anyhow::Result<()> {
        let persistence = Arc::new(SimplePersistence::for_testing().await?);
        let gpu_repo = Arc::new(GpuProfileRepository::new(persistence.pool().clone()));

        let now = Utc::now();
        let one_hour_ago = now - chrono::Duration::hours(1);
        let three_hours_ago = now - chrono::Duration::hours(3);
        let five_hours_ago = now - chrono::Duration::hours(5);

        // Create profiles with different validation times
        let profiles = vec![
            // Provider 1: Recent validation (should always be included)
            NodeGpuProfile {
                node_id: "node-1".to_string(),
                bourse_provider_id: "provider-1".to_string(),
                gpu_counts: HashMap::from([("A100".to_string(), 2)]),
                total_score: 0.9,
                verification_count: 10,
                last_updated: now,
                last_successful_validation: Some(one_hour_ago),
            },
            // Provider 2: Older validation (included only without epoch filtering)
            NodeGpuProfile {
                node_id: "node-2".to_string(),
                bourse_provider_id: "provider-2".to_string(),
                gpu_counts: HashMap::from([("A100".to_string(), 1)]),
                total_score: 0.8,
                verification_count: 8,
                last_updated: now,
                last_successful_validation: Some(three_hours_ago),
            },
            // Provider 3: Very old validation
            NodeGpuProfile {
                node_id: "node-3".to_string(),
                bourse_provider_id: "provider-3".to_string(),
                gpu_counts: HashMap::from([("A100".to_string(), 3)]),
                total_score: 0.7,
                verification_count: 5,
                last_updated: now,
                last_successful_validation: Some(five_hours_ago),
            },
            // Provider 4: No successful validation ever
            NodeGpuProfile {
                node_id: "node-4".to_string(),
                bourse_provider_id: "provider-4".to_string(),
                gpu_counts: HashMap::from([("A100".to_string(), 1)]),
                total_score: 0.5,
                verification_count: 2,
                last_updated: now,
                last_successful_validation: None,
            },
            // Provider 5: Different GPU type with recent validation
            NodeGpuProfile {
                node_id: "node-5".to_string(),
                bourse_provider_id: "provider-5".to_string(),
                gpu_counts: HashMap::from([("H100".to_string(), 2)]),
                total_score: 0.95,
                verification_count: 12,
                last_updated: now,
                last_successful_validation: Some(one_hour_ago),
            },
        ];

        // Store all profiles with complete data
        seed_test_data(&persistence, &gpu_repo, &profiles).await?;

        // Test 1: Get all profiles without epoch filtering
        let all_profiles = gpu_repo.get_all_gpu_profiles().await?;
        assert_eq!(all_profiles.len(), 5, "Should have all 5 profiles");

        // Test 2: Filter profiles with validation after 2 hours ago
        let two_hours_ago = now - chrono::Duration::hours(2);
        let recent_profiles: Vec<_> = all_profiles
            .iter()
            .filter(|p| {
                p.last_successful_validation
                    .map(|ts| ts >= two_hours_ago)
                    .unwrap_or(false)
            })
            .collect();

        assert_eq!(recent_profiles.len(), 2, "Should have 2 recent profiles");
        assert!(recent_profiles.iter().any(|p| p.node_id == "node-1"));
        assert!(recent_profiles.iter().any(|p| p.node_id == "node-5"));

        // Test 3: Filter profiles with validation after 4 hours ago
        let four_hours_ago = now - chrono::Duration::hours(4);
        let semi_recent_profiles: Vec<_> = all_profiles
            .iter()
            .filter(|p| {
                p.last_successful_validation
                    .map(|ts| ts >= four_hours_ago)
                    .unwrap_or(false)
            })
            .collect();

        assert_eq!(
            semi_recent_profiles.len(),
            3,
            "Should have 3 semi-recent profiles"
        );
        assert!(semi_recent_profiles.iter().any(|p| p.node_id == "node-1"));
        assert!(semi_recent_profiles.iter().any(|p| p.node_id == "node-2"));
        assert!(semi_recent_profiles.iter().any(|p| p.node_id == "node-5"));

        // Test 4: Verify providers without successful validation are always excluded
        let profiles_with_validation: Vec<_> = all_profiles
            .iter()
            .filter(|p| p.last_successful_validation.is_some())
            .collect();

        assert_eq!(profiles_with_validation.len(), 4);
        assert!(!profiles_with_validation
            .iter()
            .any(|p| p.node_id == "node-4"));

        // Test 5: Update last successful validation for a provider by re-upserting
        let new_timestamp = now;
        let mut provider3_profile = gpu_repo.get_gpu_profile("node-3").await?.unwrap();
        provider3_profile.last_successful_validation = Some(new_timestamp);
        gpu_repo.upsert_gpu_profile(&provider3_profile).await?;

        // Retrieve and verify update
        let updated_profile = gpu_repo.get_gpu_profile("node-3").await?.unwrap();
        assert_eq!(
            updated_profile.last_successful_validation,
            Some(new_timestamp)
        );

        // Test 6: Verify GPU category distribution
        let a100_count = all_profiles
            .iter()
            .filter(|p| p.has_gpu_model("A100"))
            .count();
        let h100_count = all_profiles
            .iter()
            .filter(|p| p.has_gpu_model("H100"))
            .count();

        assert_eq!(a100_count, 4, "Should have 4 A100 providers");
        assert_eq!(h100_count, 1, "Should have 1 H100 provider");

        Ok(())
    }

    #[tokio::test]
    async fn test_multi_gpu_profile_with_epoch() -> anyhow::Result<()> {
        let persistence = Arc::new(SimplePersistence::for_testing().await?);
        let gpu_repo = Arc::new(GpuProfileRepository::new(persistence.pool().clone()));

        let now = Utc::now();
        let recent = now - chrono::Duration::minutes(30);

        // Create a provider with multiple GPU types
        let multi_gpu_profile = NodeGpuProfile {
            node_id: "node-100".to_string(),
            bourse_provider_id: "provider-100".to_string(),
            gpu_counts: HashMap::from([("A100".to_string(), 4), ("H100".to_string(), 2)]),
            total_score: 0.92,
            verification_count: 50,
            last_updated: now,
            last_successful_validation: Some(recent),
        };

        // Store profile with complete data
        seed_test_data(
            &persistence,
            &gpu_repo,
            std::slice::from_ref(&multi_gpu_profile),
        )
        .await?;

        // Retrieve and verify
        let retrieved = gpu_repo.get_gpu_profile("node-100").await?.unwrap();

        assert_eq!(retrieved.gpu_counts.len(), 2, "Should have 2 GPU types");
        assert_eq!(retrieved.gpu_counts.get("A100"), Some(&4));
        assert_eq!(retrieved.gpu_counts.get("H100"), Some(&2));
        assert_eq!(retrieved.last_successful_validation, Some(recent));

        Ok(())
    }
}
