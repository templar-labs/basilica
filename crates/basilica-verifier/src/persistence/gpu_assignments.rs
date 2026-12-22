//! GPU assignment persistence operations
//!
//! This module contains all SQL operations related to GPU UUID assignments.

use crate::persistence::availability_log::{AvailabilityEventRequest, AvailabilitySource};
use crate::persistence::SimplePersistence;
use crate::prover::types::GpuInfo;
use anyhow::Result;
use sqlx::Row;
use tracing::{info, warn};

impl SimplePersistence {
    /// Clean up GPU assignments for a node
    pub async fn cleanup_gpu_assignments(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
        tx: Option<&mut sqlx::Transaction<'_, sqlx::Sqlite>>,
    ) -> Result<u64> {
        let query = "DELETE FROM gpu_uuid_assignments WHERE node_id = ? AND bourse_provider_id = ?";

        let rows_affected = if let Some(transaction) = tx {
            sqlx::query(query)
                .bind(node_id)
                .bind(bourse_provider_id)
                .execute(&mut **transaction)
                .await?
                .rows_affected()
        } else {
            sqlx::query(query)
                .bind(node_id)
                .bind(bourse_provider_id)
                .execute(self.pool())
                .await?
                .rows_affected()
        };

        if rows_affected > 0 {
            info!(
                "Cleaned up {} GPU assignments for node {} (provider: {})",
                rows_affected, node_id, bourse_provider_id
            );
        }

        Ok(rows_affected)
    }

    /// Store GPU UUID assignments for a node
    pub async fn store_gpu_uuid_assignments(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        gpu_infos: &[GpuInfo],
    ) -> Result<()> {
        let now = chrono::Utc::now().to_rfc3339();

        let reported_gpu_uuids: Vec<String> = gpu_infos
            .iter()
            .filter(|g| !g.gpu_uuid.is_empty() && g.gpu_uuid != "Unknown UUID")
            .map(|g| g.gpu_uuid.clone())
            .collect();

        // A GPU UUID already seen on another live node, or on any node of
        // another provider, fails the later node and alerts
        // First-seen is decided inside one transaction: the node's history rows
        // are inserted (never overwritten) before the comparison, so a loser keeps
        // its original first-seen time on every later run.
        let mut tx = self.pool().begin().await?;
        self.record_gpu_uuid_history(&mut tx, bourse_provider_id, node_id, &reported_gpu_uuids)
            .await?;
        let conflicting = self
            .find_gpu_uuid_conflict(&mut tx, bourse_provider_id, node_id, &reported_gpu_uuids)
            .await?;
        tx.commit().await?;
        if let Some(conflicting) = conflicting {
            self.fail_node_for_gpu_uuid_conflict(bourse_provider_id, node_id, &conflicting)
                .await?;
            return Ok(());
        }
        self.clear_gpu_uuid_conflict(bourse_provider_id, node_id)
            .await?;

        if !reported_gpu_uuids.is_empty() {
            let placeholders = reported_gpu_uuids
                .iter()
                .map(|_| "?")
                .collect::<Vec<_>>()
                .join(", ");
            let query = format!(
                "DELETE FROM gpu_uuid_assignments
                 WHERE bourse_provider_id = ? AND node_id = ?
                 AND gpu_uuid NOT IN ({placeholders})"
            );

            let mut q = sqlx::query(&query).bind(bourse_provider_id).bind(node_id);

            for uuid in &reported_gpu_uuids {
                q = q.bind(uuid);
            }

            let deleted = q.execute(self.pool()).await?;

            if deleted.rows_affected() > 0 {
                info!(
                    "Cleaned up {} stale GPU assignments for {}/{}",
                    deleted.rows_affected(),
                    bourse_provider_id,
                    node_id
                );
            }
        } else {
            let deleted_rows = self
                .cleanup_gpu_assignments(node_id, bourse_provider_id, None)
                .await?;

            if deleted_rows > 0 {
                info!(
                    "Cleaned up {} GPU assignments for {}/{} (no GPUs reported)",
                    deleted_rows, bourse_provider_id, node_id
                );
            }
        }

        for gpu_info in gpu_infos {
            if gpu_info.gpu_uuid.is_empty() || gpu_info.gpu_uuid == "Unknown UUID" {
                continue;
            }

            let existing = sqlx::query(
                "SELECT bourse_provider_id, node_id FROM gpu_uuid_assignments WHERE gpu_uuid = ?",
            )
            .bind(&gpu_info.gpu_uuid)
            .fetch_optional(self.pool())
            .await?;

            if let Some(row) = existing {
                let existing_provider_id: String = row.get("bourse_provider_id");
                let existing_node_id: String = row.get("node_id");

                if existing_provider_id != bourse_provider_id || existing_node_id != node_id {
                    // The conflict check above already refused a UUID that
                    // is live elsewhere; what remains is a UUID of this
                    // provider's retired (or vanished) node
                    let owner_state = sqlx::query(
                        "SELECT lifecycle FROM nodes WHERE node_id = ? AND bourse_provider_id = ?",
                    )
                    .bind(&existing_node_id)
                    .bind(&existing_provider_id)
                    .fetch_optional(self.pool())
                    .await?;

                    let can_reassign = match owner_state {
                        Some(row) => row.get::<String, _>("lifecycle") == "retired",
                        None => true,
                    };

                    if can_reassign {
                        info!(
                            security = true,
                            gpu_uuid = %gpu_info.gpu_uuid,
                            previous_provider_id = %existing_provider_id,
                            previous_node_id = %existing_node_id,
                            new_provider_id = %bourse_provider_id,
                            new_node_id = %node_id,
                            gpu_memory_gb = %gpu_info.gpu_memory_gb,
                            action = "gpu_assignment_reassigned",
                            reassignment_reason = "previous_node_retired",
                            "GPU {} reassigned from {}/{} to {}/{} (previous node retired)",
                            gpu_info.gpu_uuid,
                            existing_provider_id,
                            existing_node_id,
                            bourse_provider_id,
                            node_id
                        );

                        sqlx::query(
                            "UPDATE gpu_uuid_assignments
                             SET bourse_provider_id = ?, node_id = ?, gpu_index = ?, gpu_name = ?,
                                 gpu_memory_gb = ?, last_verified = ?, updated_at = ?
                             WHERE gpu_uuid = ?",
                        )
                        .bind(bourse_provider_id)
                        .bind(node_id)
                        .bind(gpu_info.index as i32)
                        .bind(&gpu_info.gpu_name)
                        .bind(gpu_info.gpu_memory_gb)
                        .bind(&now)
                        .bind(&now)
                        .bind(&gpu_info.gpu_uuid)
                        .execute(self.pool())
                        .await?;
                    } else {
                        warn!(
                            security = true,
                            gpu_uuid = %gpu_info.gpu_uuid,
                            existing_provider_id = %existing_provider_id,
                            existing_node_id = %existing_node_id,
                            attempting_provider_id = %bourse_provider_id,
                            attempting_node_id = %node_id,
                            action = "gpu_assignment_rejected",
                            rejection_reason = "already_owned_by_active_node",
                            "GPU UUID {} still owned by active node {}/{}, rejecting claim from {}/{}",
                            gpu_info.gpu_uuid,
                            existing_provider_id,
                            existing_node_id,
                            bourse_provider_id,
                            node_id
                        );
                        continue;
                    }
                } else {
                    sqlx::query(
                        "UPDATE gpu_uuid_assignments
                         SET gpu_memory_gb = ?, last_verified = ?, updated_at = ?
                         WHERE gpu_uuid = ?",
                    )
                    .bind(gpu_info.gpu_memory_gb)
                    .bind(&now)
                    .bind(&now)
                    .bind(&gpu_info.gpu_uuid)
                    .execute(self.pool())
                    .await?;
                }
            } else {
                sqlx::query(
                    "INSERT INTO gpu_uuid_assignments
                     (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, gpu_memory_gb, last_verified, created_at, updated_at)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
                )
                .bind(&gpu_info.gpu_uuid)
                .bind(gpu_info.index as i32)
                .bind(node_id)
                .bind(bourse_provider_id)
                .bind(&gpu_info.gpu_name)
                .bind(gpu_info.gpu_memory_gb)
                .bind(&now)
                .bind(&now)
                .bind(&now)
                .execute(self.pool())
                .await?;

                info!(
                    security = true,
                    gpu_uuid = %gpu_info.gpu_uuid,
                    gpu_index = gpu_info.index,
                    node_id = %node_id,
                    bourse_provider_id = %bourse_provider_id,
                    gpu_name = %gpu_info.gpu_name,
                    gpu_memory_gb = %gpu_info.gpu_memory_gb,
                    action = "gpu_assignment_created",
                    "Registered new GPU {} (index {}) for {}/{}",
                    gpu_info.gpu_uuid, gpu_info.index, bourse_provider_id, node_id
                );
            }
        }

        let gpu_count = sqlx::query_scalar::<_, i64>(
            "SELECT COUNT(*) FROM gpu_uuid_assignments WHERE bourse_provider_id = ? AND node_id = ?",
        )
        .bind(bourse_provider_id)
        .bind(node_id)
        .fetch_one(self.pool())
        .await?;

        let current_status = sqlx::query_scalar::<_, String>(
            "SELECT status FROM nodes WHERE bourse_provider_id = ? AND node_id = ?",
        )
        .bind(bourse_provider_id)
        .bind(node_id)
        .fetch_one(self.pool())
        .await?;

        let new_status = match (current_status.as_str(), gpu_count > 0) {
            ("online", true) => "online",
            ("verified", true) => "online",
            ("online", false) => "offline",
            (_, true) => "verified",
            (_, false) => "offline",
        };

        sqlx::query(
            "UPDATE nodes SET gpu_count = ?, status = ?
             WHERE bourse_provider_id = ? AND node_id = ?",
        )
        .bind(gpu_count as i32)
        .bind(new_status)
        .bind(bourse_provider_id)
        .bind(node_id)
        .execute(self.pool())
        .await?;

        if gpu_count > 0 {
            info!(
                security = true,
                node_id = %node_id,
                bourse_provider_id = %bourse_provider_id,
                gpu_count = gpu_count,
                new_status = %new_status,
                action = "node_gpu_verification_success",
                "Node {}/{} verified with {} GPUs, status: {}",
                bourse_provider_id, node_id, gpu_count, new_status
            );
        } else {
            warn!(
                security = true,
                node_id = %node_id,
                bourse_provider_id = %bourse_provider_id,
                gpu_count = 0,
                new_status = %new_status,
                action = "node_gpu_verification_failure",
                "Node {}/{} has no GPUs, marking as {}",
                bourse_provider_id, node_id, new_status
            );
        }

        let expected_gpu_count = gpu_infos
            .iter()
            .filter(|g| !g.gpu_uuid.is_empty() && g.gpu_uuid != "Unknown UUID")
            .count() as i64;

        if gpu_count != expected_gpu_count {
            warn!(
                "GPU assignment mismatch for {}/{}: stored {} GPUs but expected {}",
                bourse_provider_id, node_id, gpu_count, expected_gpu_count
            );
        }

        if expected_gpu_count > 0 && gpu_count == 0 {
            return Err(anyhow::anyhow!(
                "GPU assignment validation failed: no valid GPU UUIDs stored despite {} GPUs reported",
                expected_gpu_count
            ));
        }

        Ok(())
    }

    /// A reported GPU UUID that this node may not hold, with the node that
    /// holds it. Only an earlier-seen node blocks a later one (ties go to the
    /// smaller node id), so both nodes of a race cannot fail each other.
    async fn find_gpu_uuid_conflict(
        &self,
        conn: &mut sqlx::SqliteConnection,
        bourse_provider_id: &str,
        node_id: &str,
        gpu_uuids: &[String],
    ) -> Result<Option<(String, String)>> {
        for gpu_uuid in gpu_uuids {
            let own_first_seen: String = sqlx::query_scalar(
                "SELECT first_seen_at FROM gpu_uuid_history WHERE gpu_uuid = ? AND node_id = ?",
            )
            .bind(gpu_uuid)
            .bind(node_id)
            .fetch_one(&mut *conn)
            .await?;

            let blocker = sqlx::query(
                "SELECT h.node_id, h.bourse_provider_id
                 FROM gpu_uuid_history h
                 LEFT JOIN nodes n ON n.node_id = h.node_id
                 WHERE h.gpu_uuid = ?
                   AND h.node_id <> ?
                   AND (h.bourse_provider_id <> ?
                        OR (n.node_id IS NOT NULL AND n.lifecycle <> 'retired'))
                   AND (h.first_seen_at < ?
                        OR (h.first_seen_at = ? AND h.node_id < ?))
                 LIMIT 1",
            )
            .bind(gpu_uuid)
            .bind(node_id)
            .bind(bourse_provider_id)
            .bind(&own_first_seen)
            .bind(&own_first_seen)
            .bind(node_id)
            .fetch_optional(&mut *conn)
            .await?;

            if let Some(row) = blocker {
                return Ok(Some((row.get("node_id"), row.get("bourse_provider_id"))));
            }
        }
        Ok(None)
    }

    /// Put a node in `failed` with `gpu_uuid_conflict` and release what it held
    async fn fail_node_for_gpu_uuid_conflict(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        holder: &(String, String),
    ) -> Result<()> {
        tracing::error!(
            security = true,
            alert = true,
            node_id = %node_id,
            bourse_provider_id = %bourse_provider_id,
            holder_node_id = %holder.0,
            holder_provider_id = %holder.1,
            action = "gpu_uuid_conflict",
            "A reported GPU UUID is already held by another live node or another provider's node; failing the later node"
        );
        let mut tx = self.pool().begin().await?;
        self.cleanup_gpu_assignments(node_id, bourse_provider_id, Some(&mut tx))
            .await?;
        sqlx::query(
            "UPDATE nodes
             SET verification_state = 'failed', verification_reason = 'gpu_uuid_conflict',
                 gpu_count = 0, status = 'offline'
             WHERE node_id = ? AND bourse_provider_id = ?",
        )
        .bind(node_id)
        .bind(bourse_provider_id)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        self.record_availability_event(AvailabilityEventRequest {
            bourse_provider_id: bourse_provider_id.to_string(),
            node_id: node_id.to_string(),
            is_available: false,
            is_rented: None,
            is_validated: false,
            source: AvailabilitySource::StateChange,
            source_metadata: Some("gpu_uuid_conflict".to_string()),
            observed_at: chrono::Utc::now(),
        })
        .await;
        Ok(())
    }

    /// A clean full verification lifts an earlier conflict: the node verifies again
    async fn clear_gpu_uuid_conflict(&self, bourse_provider_id: &str, node_id: &str) -> Result<()> {
        sqlx::query(
            "UPDATE nodes
             SET verification_state = 'verifying', verification_reason = NULL
             WHERE node_id = ? AND bourse_provider_id = ?
               AND verification_state = 'failed' AND verification_reason = 'gpu_uuid_conflict'",
        )
        .bind(node_id)
        .bind(bourse_provider_id)
        .execute(self.pool())
        .await?;
        Ok(())
    }

    /// Remember every GPU UUID the node reports (a node's history is never pruned)
    async fn record_gpu_uuid_history(
        &self,
        conn: &mut sqlx::SqliteConnection,
        bourse_provider_id: &str,
        node_id: &str,
        gpu_uuids: &[String],
    ) -> Result<()> {
        // Millisecond precision keeps near-simultaneous reports ordered
        let now = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
        for gpu_uuid in gpu_uuids {
            sqlx::query(
                "INSERT INTO gpu_uuid_history (gpu_uuid, node_id, bourse_provider_id, first_seen_at, last_seen_at)
                 VALUES (?, ?, ?, ?, ?)
                 ON CONFLICT(gpu_uuid, node_id) DO UPDATE SET last_seen_at = excluded.last_seen_at",
            )
            .bind(gpu_uuid)
            .bind(node_id)
            .bind(bourse_provider_id)
            .bind(&now)
            .bind(&now)
            .execute(&mut *conn)
            .await?;
        }
        Ok(())
    }

    /// Check whether a node has any entries in gpu_uuid_assignments
    pub async fn node_has_gpu_assignments(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
    ) -> Result<bool> {
        let row = sqlx::query(
            "SELECT 1 FROM gpu_uuid_assignments WHERE bourse_provider_id = ? AND node_id = ? LIMIT 1",
        )
        .bind(bourse_provider_id)
        .bind(node_id)
        .fetch_optional(self.pool())
        .await?;

        Ok(row.is_some())
    }

    pub async fn get_node_gpu_uuids(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
    ) -> Result<Vec<String>> {
        let query = r#"
            SELECT gpu_uuid
            FROM gpu_uuid_assignments
            WHERE bourse_provider_id = ? AND node_id = ?
        "#;

        let rows = sqlx::query(query)
            .bind(bourse_provider_id)
            .bind(node_id)
            .fetch_all(self.pool())
            .await?;

        let mut uuids = Vec::new();
        for row in rows {
            let gpu_uuid: String = row.get("gpu_uuid");
            if !gpu_uuid.is_empty() && gpu_uuid != "Unknown UUID" {
                uuids.push(gpu_uuid);
            }
        }
        Ok(uuids)
    }

    /// Update last_verified timestamp for existing GPU assignments
    pub async fn update_gpu_assignment_timestamps(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        gpu_infos: &[GpuInfo],
    ) -> Result<()> {
        let now = chrono::Utc::now().to_rfc3339();

        let reported_gpu_uuids: Vec<String> = gpu_infos
            .iter()
            .filter(|g| !g.gpu_uuid.is_empty() && g.gpu_uuid != "Unknown UUID")
            .map(|g| g.gpu_uuid.clone())
            .collect();

        if reported_gpu_uuids.is_empty() {
            return Ok(());
        }

        let placeholders = reported_gpu_uuids
            .iter()
            .map(|_| "?")
            .collect::<Vec<_>>()
            .join(", ");

        let query = format!(
            "UPDATE gpu_uuid_assignments
             SET last_verified = ?, updated_at = ?
             WHERE bourse_provider_id = ? AND node_id = ? AND gpu_uuid IN ({placeholders})"
        );

        let mut q = sqlx::query(&query)
            .bind(&now)
            .bind(&now)
            .bind(bourse_provider_id)
            .bind(node_id);

        for uuid in &reported_gpu_uuids {
            q = q.bind(uuid);
        }

        let result = q.execute(self.pool()).await?;
        let updated_count = result.rows_affected();

        if updated_count > 0 {
            info!(
                security = true,
                node_id = %node_id,
                validation_type = "lightweight",
                updated_assignments = updated_count,
                action = "gpu_assignment_timestamp_updated",
                "Updated {} GPU assignment timestamps for {}/{} (lightweight validation)",
                updated_count, bourse_provider_id, node_id
            );
        } else if self
            .has_active_rental(node_id, bourse_provider_id)
            .await
            .unwrap_or(false)
        {
            self.store_gpu_uuid_assignments(bourse_provider_id, node_id, gpu_infos)
                .await?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::test_support::TestNode;

    fn gpu(uuid: &str, index: u32) -> GpuInfo {
        GpuInfo {
            index,
            gpu_name: "NVIDIA H100 80GB HBM3".to_string(),
            gpu_uuid: uuid.to_string(),
            gpu_memory_gb: 80.0,
            computation_time_ns: 1,
            memory_bandwidth_gbps: 1.0,
            sm_utilization: crate::prover::types::SmUtilizationStats {
                min_utilization: 0.0,
                max_utilization: 0.0,
                avg_utilization: 0.0,
                per_sm_stats: vec![],
            },
            active_sms: 1,
            total_sms: 1,
            anti_debug_passed: true,
        }
    }

    async fn node(p: &SimplePersistence, provider: &str, id: &str, ip: &str) {
        TestNode::new(provider, id)
            .ip(ip)
            .verification_state("verifying")
            .insert(p)
            .await
            .unwrap();
    }

    async fn state(p: &SimplePersistence, id: &str) -> (String, Option<String>) {
        sqlx::query_as(
            "SELECT verification_state, verification_reason FROM nodes WHERE node_id = ?",
        )
        .bind(id)
        .fetch_one(p.pool())
        .await
        .unwrap()
    }

    async fn holds(p: &SimplePersistence, provider: &str, id: &str) -> Vec<String> {
        p.get_node_gpu_uuids(provider, id).await.unwrap()
    }

    #[tokio::test]
    async fn a_gpu_uuid_on_another_live_node_of_the_same_provider_fails_the_later_node() {
        let p = SimplePersistence::for_testing().await.unwrap();
        node(&p, "provider-a", "node-1", "203.0.113.1").await;
        node(&p, "provider-a", "node-2", "203.0.113.2").await;

        p.store_gpu_uuid_assignments("provider-a", "node-1", &[gpu("GPU-X", 0)])
            .await
            .unwrap();
        p.store_gpu_uuid_assignments("provider-a", "node-2", &[gpu("GPU-X", 0)])
            .await
            .unwrap();

        assert_eq!(holds(&p, "provider-a", "node-1").await, vec!["GPU-X"]);
        assert!(holds(&p, "provider-a", "node-2").await.is_empty());
        assert_eq!(
            state(&p, "node-2").await,
            ("failed".to_string(), Some("gpu_uuid_conflict".to_string()))
        );
        // The earlier node is untouched
        assert_ne!(state(&p, "node-1").await.0, "failed");
    }

    #[tokio::test]
    async fn a_gpu_uuid_seen_on_another_providers_node_blocks_even_a_retired_one() {
        let p = SimplePersistence::for_testing().await.unwrap();
        node(&p, "provider-a", "node-1", "203.0.113.1").await;
        node(&p, "provider-b", "node-2", "203.0.113.2").await;
        p.store_gpu_uuid_assignments("provider-a", "node-1", &[gpu("GPU-X", 0)])
            .await
            .unwrap();
        sqlx::query("UPDATE nodes SET lifecycle = 'retired' WHERE node_id = 'node-1'")
            .execute(p.pool())
            .await
            .unwrap();

        p.store_gpu_uuid_assignments("provider-b", "node-2", &[gpu("GPU-X", 0)])
            .await
            .unwrap();

        assert_eq!(
            state(&p, "node-2").await.1.as_deref(),
            Some("gpu_uuid_conflict")
        );
        assert!(holds(&p, "provider-b", "node-2").await.is_empty());
    }

    #[tokio::test]
    async fn retiring_and_re_adding_a_node_of_the_same_provider_is_allowed() {
        let p = SimplePersistence::for_testing().await.unwrap();
        node(&p, "provider-a", "node-old", "203.0.113.1").await;
        p.store_gpu_uuid_assignments(
            "provider-a",
            "node-old",
            &[gpu("GPU-X", 0), gpu("GPU-Y", 1)],
        )
        .await
        .unwrap();
        sqlx::query("UPDATE nodes SET lifecycle = 'retired' WHERE node_id = 'node-old'")
            .execute(p.pool())
            .await
            .unwrap();
        node(&p, "provider-a", "node-new", "203.0.113.1").await;

        p.store_gpu_uuid_assignments(
            "provider-a",
            "node-new",
            &[gpu("GPU-X", 0), gpu("GPU-Y", 1)],
        )
        .await
        .unwrap();

        assert_ne!(state(&p, "node-new").await.0, "failed");
        let mut held = holds(&p, "provider-a", "node-new").await;
        held.sort();
        assert_eq!(held, vec!["GPU-X", "GPU-Y"]);
    }

    #[tokio::test]
    async fn a_node_keeps_its_own_uuids_across_verifications() {
        let p = SimplePersistence::for_testing().await.unwrap();
        node(&p, "provider-a", "node-1", "203.0.113.1").await;
        for _ in 0..3 {
            p.store_gpu_uuid_assignments("provider-a", "node-1", &[gpu("GPU-X", 0)])
                .await
                .unwrap();
        }
        assert_eq!(holds(&p, "provider-a", "node-1").await, vec!["GPU-X"]);
        assert_ne!(state(&p, "node-1").await.0, "failed");
    }

    #[tokio::test]
    async fn the_conflict_clears_when_the_other_node_retires() {
        let p = SimplePersistence::for_testing().await.unwrap();
        node(&p, "provider-a", "node-1", "203.0.113.1").await;
        node(&p, "provider-a", "node-2", "203.0.113.2").await;
        p.store_gpu_uuid_assignments("provider-a", "node-1", &[gpu("GPU-X", 0)])
            .await
            .unwrap();
        p.store_gpu_uuid_assignments("provider-a", "node-2", &[gpu("GPU-X", 0)])
            .await
            .unwrap();
        assert_eq!(
            state(&p, "node-2").await.1.as_deref(),
            Some("gpu_uuid_conflict")
        );

        sqlx::query("UPDATE nodes SET lifecycle = 'retired' WHERE node_id = 'node-1'")
            .execute(p.pool())
            .await
            .unwrap();
        p.store_gpu_uuid_assignments("provider-a", "node-2", &[gpu("GPU-X", 0)])
            .await
            .unwrap();

        assert_eq!(state(&p, "node-2").await, ("verifying".to_string(), None));
        assert_eq!(holds(&p, "provider-a", "node-2").await, vec!["GPU-X"]);
    }

    #[tokio::test]
    async fn a_conflicting_node_is_not_offered_for_rentals() {
        let p = SimplePersistence::for_testing().await.unwrap();
        node(&p, "provider-a", "node-1", "203.0.113.1").await;
        node(&p, "provider-a", "node-2", "203.0.113.2").await;
        sqlx::query("UPDATE nodes SET verification_state = 'verified'")
            .execute(p.pool())
            .await
            .unwrap();
        p.store_gpu_uuid_assignments("provider-a", "node-1", &[gpu("GPU-X", 0)])
            .await
            .unwrap();
        p.store_gpu_uuid_assignments("provider-a", "node-2", &[gpu("GPU-X", 0)])
            .await
            .unwrap();

        let offered = p.get_available_nodes(None, None, None, None).await.unwrap();

        assert_eq!(offered.len(), 1);
        assert_eq!(offered[0].node_id, "node-1");
    }

    #[tokio::test]
    async fn history_records_every_uuid_a_node_reports() {
        let p = SimplePersistence::for_testing().await.unwrap();
        node(&p, "provider-a", "node-1", "203.0.113.1").await;
        p.store_gpu_uuid_assignments("provider-a", "node-1", &[gpu("GPU-X", 0), gpu("GPU-Y", 1)])
            .await
            .unwrap();
        // The node later reports a different set; history keeps both
        p.store_gpu_uuid_assignments("provider-a", "node-1", &[gpu("GPU-Z", 0)])
            .await
            .unwrap();
        let mut seen: Vec<String> =
            sqlx::query_scalar("SELECT gpu_uuid FROM gpu_uuid_history WHERE node_id = 'node-1'")
                .fetch_all(p.pool())
                .await
                .unwrap();
        seen.sort();
        assert_eq!(seen, vec!["GPU-X", "GPU-Y", "GPU-Z"]);
    }

    #[tokio::test]
    async fn first_seen_is_decided_by_arrival_not_node_id_within_a_second() {
        let p = SimplePersistence::for_testing().await.unwrap();
        // node-z reports first, node-a a few milliseconds later
        node(&p, "provider-a", "node-z", "203.0.113.1").await;
        node(&p, "provider-a", "node-a", "203.0.113.2").await;
        p.store_gpu_uuid_assignments("provider-a", "node-z", &[gpu("GPU-X", 0)])
            .await
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        p.store_gpu_uuid_assignments("provider-a", "node-a", &[gpu("GPU-X", 0)])
            .await
            .unwrap();

        assert_ne!(state(&p, "node-z").await.0, "failed");
        assert_eq!(
            state(&p, "node-a").await.1.as_deref(),
            Some("gpu_uuid_conflict")
        );
    }

    #[tokio::test]
    async fn a_losing_node_keeps_its_original_first_seen_time() {
        let p = SimplePersistence::for_testing().await.unwrap();
        node(&p, "provider-a", "node-1", "203.0.113.1").await;
        node(&p, "provider-a", "node-2", "203.0.113.2").await;
        p.store_gpu_uuid_assignments("provider-a", "node-1", &[gpu("GPU-X", 0)])
            .await
            .unwrap();
        p.store_gpu_uuid_assignments("provider-a", "node-2", &[gpu("GPU-X", 0)])
            .await
            .unwrap();
        let first: String = sqlx::query_scalar(
            "SELECT first_seen_at FROM gpu_uuid_history WHERE node_id = 'node-2'",
        )
        .fetch_one(p.pool())
        .await
        .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        p.store_gpu_uuid_assignments("provider-a", "node-2", &[gpu("GPU-X", 0)])
            .await
            .unwrap();
        let again: String = sqlx::query_scalar(
            "SELECT first_seen_at FROM gpu_uuid_history WHERE node_id = 'node-2'",
        )
        .fetch_one(p.pool())
        .await
        .unwrap();
        assert_eq!(first, again);
    }
}
