//! Node persistence operations
//!
//! This module contains all SQL operations on the verifier's `nodes` table.

use crate::persistence::availability_log::{AvailabilityEventRequest, AvailabilitySource};
use crate::persistence::types::{AvailableNodeData, NodeData, NodeMetricData};
use crate::persistence::SimplePersistence;
use anyhow::Result;
use basilica_common::types::GpuCategory;
use chrono::{DateTime, Utc};
use sqlx::Row;
use std::str::FromStr;
use std::time::Duration;
use tracing::{debug, info, warn};

/// A rental candidate sourced directly from `nodes`.
#[derive(Debug, Clone)]
pub struct NodeBidCandidate {
    pub node_id: String,
    pub bourse_provider_id: String,
    pub hourly_rate_cents: u32,
    pub gpu_count: i64,
}

/// Split a `user@host:port` SSH endpoint into its user and port, falling back
/// to `root` and 22 for anything that does not parse.
pub(crate) fn parse_ssh_endpoint(endpoint: &str) -> (String, u16) {
    let (user, rest) = endpoint.split_once('@').unwrap_or(("root", endpoint));
    let port = rest
        .rsplit_once(':')
        .and_then(|(_, port)| port.parse::<u16>().ok())
        .filter(|port| *port > 0)
        .unwrap_or(22);
    (user.to_string(), port)
}

/// Stored bid metadata for a registered node.
#[derive(Debug, Clone)]
pub struct RegisteredNodeBidMetadata {
    pub gpu_category: String,
    pub gpu_count: u32,
}

pub(crate) fn extract_gpu_memory_gb(gpu_name: &str) -> u32 {
    use regex::Regex;
    let re = Regex::new(r"(\d+)GB").unwrap();
    if let Some(captures) = re.captures(gpu_name) {
        captures[1].parse().unwrap_or(0)
    } else {
        0
    }
}

/// Validate a provider-declared extra mount path.
/// Must be an absolute, non-root path with only safe path segments and no traversal.
pub fn validate_extra_mount_path(path: &str) -> Result<()> {
    use std::path::{Component, Path};

    let p = Path::new(path);

    if !p.is_absolute() {
        anyhow::bail!("invalid extra_mount_path \"{path}\": must be absolute");
    }

    let mut segment_count = 0u32;
    for component in p.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(seg) => {
                segment_count += 1;
                let s = seg.to_str().ok_or_else(|| {
                    anyhow::anyhow!("invalid extra_mount_path: non-UTF-8 segment")
                })?;
                if !s
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_')
                {
                    anyhow::bail!(
                        "invalid extra_mount_path \"{path}\": \
                         segment \"{s}\" contains unsafe characters"
                    );
                }
            }
            Component::ParentDir => {
                anyhow::bail!(
                    "invalid extra_mount_path \"{path}\": path traversal (..) not allowed"
                );
            }
            Component::CurDir => {
                anyhow::bail!("invalid extra_mount_path \"{path}\": current-dir (.) not allowed");
            }
            Component::Prefix(_) => {
                anyhow::bail!("invalid extra_mount_path \"{path}\": not a Unix path");
            }
        }
    }

    if segment_count == 0 {
        anyhow::bail!("invalid extra_mount_path \"{path}\": must not be root");
    }

    Ok(())
}

impl SimplePersistence {
    /// Ensure the node row of a verified node exists and carries its price.
    ///
    /// Called when a full verification succeeded, so the node is by definition
    /// claimed and verified. The directory sync owns the row's lifecycle,
    /// provider status and connection details; this only creates a missing
    /// row and refreshes the price. A node never changes provider.
    pub async fn ensure_node_relationship(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        node_ssh_endpoint: &str,
        node_ip: &str,
        hourly_rate_cents: u32,
    ) -> Result<()> {
        info!(
            bourse_provider_id = bourse_provider_id,
            node_id = node_id,
            "Ensuring node row for provider {} and node {}",
            bourse_provider_id,
            node_id
        );

        let existing_provider: Option<String> =
            sqlx::query_scalar("SELECT bourse_provider_id FROM nodes WHERE node_id = ?")
                .bind(node_id)
                .fetch_optional(self.pool())
                .await
                .map_err(|e| anyhow::anyhow!("Failed to check node row: {}", e))?;

        match existing_provider {
            Some(owner) if owner != bourse_provider_id => {
                return Err(anyhow::anyhow!(
                    "Cannot update node {}: it belongs to a different provider",
                    node_id
                ));
            }
            Some(_) => {}
            None => {
                let (ssh_user, ssh_port) = parse_ssh_endpoint(node_ssh_endpoint);
                sqlx::query(
                    r#"
                    INSERT INTO nodes (
                        node_id, bourse_provider_id, address_claimed, node_ip, ssh_port,
                        ssh_user, ssh_endpoint, host_key_lines, hourly_rate_cents,
                        verification_state, status, created_at
                    ) VALUES (?, ?, 1, ?, ?, ?, ?, '', ?, 'verified', 'online', datetime('now'))
                    "#,
                )
                .bind(node_id)
                .bind(bourse_provider_id)
                .bind(node_ip)
                .bind(ssh_port as i64)
                .bind(ssh_user)
                .bind(node_ssh_endpoint)
                .bind(hourly_rate_cents as i64)
                .execute(self.pool())
                .await
                .map_err(|e| anyhow::anyhow!("Failed to insert node row: {}", e))?;

                info!(
                    node_id = node_id,
                    hourly_rate_cents = hourly_rate_cents,
                    "Created node row {} -> {} with endpoint {} and pricing {}¢/hour",
                    bourse_provider_id,
                    node_id,
                    node_ssh_endpoint,
                    hourly_rate_cents
                );
            }
        }

        // Update pricing for all nodes (new and existing) on every verification
        let result = sqlx::query(
            "UPDATE nodes
             SET hourly_rate_cents = ?
             WHERE bourse_provider_id = ? AND node_id = ?",
        )
        .bind(hourly_rate_cents as i64)
        .bind(bourse_provider_id)
        .bind(node_id)
        .execute(self.pool())
        .await
        .map_err(|e| anyhow::anyhow!("Failed to update node pricing: {}", e))?;

        if result.rows_affected() > 0 {
            info!(
                node_id = node_id,
                hourly_rate_cents = hourly_rate_cents,
                "Updated pricing for node {} to {}¢/hour",
                node_id,
                hourly_rate_cents
            );
        } else {
            warn!(
                node_id = node_id,
                "Pricing UPDATE affected 0 rows - node may not exist"
            );
        }

        Ok(())
    }

    /// Clean up nodes that stay offline: mark nodes whose checks went stale
    /// offline and release the GPU assignments of offline nodes. Node rows
    /// themselves are owned by the directory sync and are never deleted here.
    /// Returns the nodes whose assignments were released.
    pub async fn cleanup_failed_nodes_after_failures(
        &self,
        consecutive_failures_threshold: i32,
        gpu_assignment_cleanup_ttl: Option<Duration>,
    ) -> Result<Vec<(String, String)>> {
        info!(
            "Running node cleanup - checking for {} consecutive failures",
            consecutive_failures_threshold
        );

        let mut removed_nodes: Vec<(String, String)> = Vec::new();

        let offline_with_gpus_query = r#"
            SELECT DISTINCT me.node_id, me.bourse_provider_id, COUNT(ga.gpu_uuid) as gpu_count
            FROM nodes me
            INNER JOIN gpu_uuid_assignments ga ON me.node_id = ga.node_id AND me.bourse_provider_id = ga.bourse_provider_id
            WHERE me.status = 'offline'
            AND me.active_rental_id IS NULL
            GROUP BY me.node_id, me.bourse_provider_id
        "#;

        let offline_with_gpus = sqlx::query(offline_with_gpus_query)
            .fetch_all(self.pool())
            .await?;

        let mut gpu_assignments_cleaned = 0;
        for row in offline_with_gpus {
            let node_id: String = row.try_get("node_id")?;
            let bourse_provider_id: String = row.try_get("bourse_provider_id")?;
            let gpu_count: i64 = row.try_get("gpu_count")?;

            info!(
                "Cleaning up {} GPU assignments for offline node {} (provider: {})",
                gpu_count, node_id, bourse_provider_id
            );

            let rows_cleaned = self
                .cleanup_gpu_assignments(&node_id, &bourse_provider_id, None)
                .await?;
            gpu_assignments_cleaned += rows_cleaned;
            removed_nodes.push((bourse_provider_id, node_id));
        }

        // Mark nodes offline when verifier node verification is stale (>30 minutes)
        let stale_health_check_nodes = sqlx::query(
            r#"
            SELECT node_id, bourse_provider_id FROM nodes
            WHERE status IN ('online', 'verified')
            AND active_rental_id IS NULL
            AND (
                last_node_check IS NULL
                OR datetime(last_node_check) < datetime('now', '-30 minutes')
            )
            "#,
        )
        .fetch_all(self.pool())
        .await?;

        let stale_health_check_pairs: Vec<(String, String)> = stale_health_check_nodes
            .iter()
            .map(|row| {
                let bourse_provider_id: String = row.try_get("bourse_provider_id").unwrap();
                let node_id: String = row.try_get("node_id").unwrap();
                (bourse_provider_id, node_id)
            })
            .collect();

        if !stale_health_check_pairs.is_empty() {
            let stale_health_check_result = sqlx::query(
                r#"
                UPDATE nodes
                SET status = 'offline'
                WHERE status IN ('online', 'verified')
                AND active_rental_id IS NULL
                AND (
                    last_node_check IS NULL
                    OR datetime(last_node_check) < datetime('now', '-30 minutes')
                )
                "#,
            )
            .execute(self.pool())
            .await?;

            info!(
                "Marked {} nodes offline due to stale verifier node verification (>30 minutes)",
                stale_health_check_result.rows_affected()
            );

            self.record_availability_events(
                stale_health_check_pairs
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

        let stale_gpu_cleanup_query = r#"
            DELETE FROM gpu_uuid_assignments
            WHERE last_verified < datetime('now', '-6 hours')
            OR (
                EXISTS (
                    SELECT 1 FROM nodes me
                    WHERE me.node_id = gpu_uuid_assignments.node_id
                    AND me.bourse_provider_id = gpu_uuid_assignments.bourse_provider_id
                    AND me.status = 'offline'
                    AND me.active_rental_id IS NULL
                    AND datetime(me.last_node_check) < datetime('now', '-2 hours')
                )
            )
        "#;

        let stale_gpu_result = sqlx::query(stale_gpu_cleanup_query)
            .execute(self.pool())
            .await?;

        if stale_gpu_result.rows_affected() > 0 {
            info!(
                security = true,
                cleaned_count = stale_gpu_result.rows_affected(),
                cleanup_reason = "stale_timeout",
                threshold_hours = 6,
                "Cleaned up {} stale GPU assignments (not verified in last 6 hours or belonging to offline nodes >2h)",
                stale_gpu_result.rows_affected()
            );
        }

        let cleanup_minutes = gpu_assignment_cleanup_ttl
            .map(|d| d.as_secs() / 60)
            .unwrap_or(120);

        info!(
            "Cleaning GPU assignments from nodes offline >{} minutes",
            cleanup_minutes
        );

        let stale_offline_query = format!(
            r#"
            SELECT DISTINCT me.node_id, me.bourse_provider_id, COUNT(ga.gpu_uuid) as gpu_count
            FROM nodes me
            LEFT JOIN gpu_uuid_assignments ga ON me.node_id = ga.node_id AND me.bourse_provider_id = ga.bourse_provider_id
            WHERE me.status = 'offline'
            AND me.active_rental_id IS NULL
            AND datetime(me.last_node_check) < datetime('now', '-{cleanup_minutes} minutes')
            GROUP BY me.node_id, me.bourse_provider_id
            "#
        );

        let stale_offline = sqlx::query(&stale_offline_query)
            .fetch_all(self.pool())
            .await?;

        let mut stale_gpu_cleaned = 0;
        for row in stale_offline {
            let node_id: String = row.try_get("node_id")?;
            let bourse_provider_id: String = row.try_get("bourse_provider_id")?;
            let gpu_count: i64 = row.try_get("gpu_count")?;

            info!(
                security = true,
                node_id = %node_id,
                bourse_provider_id = %bourse_provider_id,
                gpu_count = gpu_count,
                cleanup_minutes = cleanup_minutes,
                "Cleaning GPU assignments from node offline >{}min", cleanup_minutes
            );

            let cleaned = self
                .cleanup_gpu_assignments(&node_id, &bourse_provider_id, None)
                .await?;
            stale_gpu_cleaned += cleaned;
        }

        if stale_gpu_cleaned > 0 {
            info!(
                security = true,
                cleaned_count = stale_gpu_cleaned,
                cleanup_minutes = cleanup_minutes,
                "Cleaned {} GPU assignments from nodes offline >{}min",
                stale_gpu_cleaned,
                cleanup_minutes
            );
        }

        // Node rows belong to the directory: a node that stays offline loses
        // its GPU assignments (above) and backs off in verification, but the
        // row is never deleted here. Deleting it would forget its claim,
        // verification state and backoff until the next sync.
        // Drop the scoring profiles of nodes that no longer exist
        sqlx::query(
            "DELETE FROM node_gpu_profiles WHERE node_id NOT IN (SELECT node_id FROM nodes)",
        )
        .execute(self.pool())
        .await?;

        let affected_nodes_query = r#"
            SELECT node_id
            FROM node_gpu_profiles
            WHERE node_id IN (
                SELECT node_id
                FROM nodes
                WHERE status = 'offline'
            )
            OR (
                gpu_counts_json <> '{}'
                AND NOT EXISTS (
                    SELECT 1 FROM nodes
                    WHERE nodes.node_id = node_gpu_profiles.node_id
                    AND status NOT IN ('offline', 'failed', 'stale')
                )
            )
        "#;

        let affected_nodes = sqlx::query(affected_nodes_query)
            .fetch_all(self.pool())
            .await?;

        for row in affected_nodes {
            let node_id: String = row.try_get("node_id")?;

            let gpu_counts = sqlx::query(
                "SELECT gpu_name, COUNT(DISTINCT gpu_uuid) AS gpu_count
                 FROM gpu_uuid_assignments
                 WHERE node_id = ? AND gpu_name IS NOT NULL
                 GROUP BY gpu_name",
            )
            .bind(&node_id)
            .fetch_all(self.pool())
            .await?;

            let mut gpu_map: std::collections::HashMap<String, u32> =
                std::collections::HashMap::new();
            for gpu_row in gpu_counts {
                let gpu_name: String = gpu_row.try_get("gpu_name")?;
                let count: i64 = gpu_row.try_get("gpu_count")?;
                let category = GpuCategory::from_str(&gpu_name).unwrap();
                *gpu_map.entry(category.to_string()).or_insert(0) += count as u32;
            }

            let update_query = if gpu_map.is_empty() {
                r#"
                UPDATE node_gpu_profiles
                SET gpu_counts_json = ?,
                    total_score = 0.0,
                    verification_count = 0,
                    last_successful_validation = NULL,
                    last_updated = datetime('now')
                WHERE node_id = ?
                "#
            } else {
                r#"
                UPDATE node_gpu_profiles
                SET gpu_counts_json = ?,
                    last_updated = datetime('now')
                WHERE node_id = ?
                "#
            };

            let gpu_json = serde_json::to_string(&gpu_map)?;
            let result = sqlx::query(update_query)
                .bind(&gpu_json)
                .bind(&node_id)
                .execute(self.pool())
                .await?;

            if result.rows_affected() > 0 {
                info!(
                    "Updated GPU profile for node {} after cleanup: {}",
                    node_id, gpu_json
                );
            }
        }

        if gpu_assignments_cleaned > 0 {
            info!(
                "Deleted {} GPU assignments from offline nodes",
                gpu_assignments_cleaned
            );
        }

        if gpu_assignments_cleaned == 0 {
            debug!("No nodes needed cleanup in this cycle");
        }

        let unique_removed: std::collections::HashSet<(String, String)> =
            removed_nodes.iter().cloned().collect();
        if !unique_removed.is_empty() {
            self.record_availability_events(
                unique_removed
                    .into_iter()
                    .map(|(bourse_provider_id, node_id)| AvailabilityEventRequest {
                        bourse_provider_id,
                        node_id,
                        is_available: false,
                        is_rented: Some(false),
                        is_validated: false,
                        source: AvailabilitySource::FailedNodeCleanup,
                        source_metadata: None,
                        observed_at: Utc::now(),
                    })
                    .collect(),
            )
            .await;
        }

        Ok(removed_nodes)
    }

    /// Get available nodes for rental (not currently rented)
    pub async fn get_available_nodes(
        &self,
        min_gpu_memory: Option<u32>,
        gpu_type: Option<String>,
        min_gpu_count: Option<u32>,
        location: Option<basilica_common::LocationProfile>,
    ) -> Result<Vec<AvailableNodeData>, anyhow::Error> {
        // A node is only rentable/visible once we have at least one validated GPU UUID assignment.
        let effective_min_gpu_count = std::cmp::max(min_gpu_count.unwrap_or(0), 1);
        let mut query_builder = sqlx::QueryBuilder::new(
            "SELECT
                me.node_id,
                me.bourse_provider_id,
                me.status,
                me.gpu_count,
                me.hourly_rate_cents,
                GROUP_CONCAT(gua.gpu_name) as gpu_names,
                ehp.cpu_model,
                ehp.cpu_cores,
                ehp.ram_gb,
                enp.city,
                enp.region,
                enp.country,
                esp.download_mbps,
                esp.upload_mbps,
                esp.test_timestamp
            FROM nodes me
            LEFT JOIN gpu_uuid_assignments gua ON me.node_id = gua.node_id AND gua.bourse_provider_id = me.bourse_provider_id
            LEFT JOIN node_hardware_profile ehp ON me.node_id = ehp.node_id
            LEFT JOIN node_network_profile enp ON me.node_id = enp.node_id
            LEFT JOIN node_speedtest_profile esp ON me.node_id = esp.node_id
            WHERE me.active_rental_id IS NULL
                AND me.address_claimed = 1
                AND me.in_directory = 1
                AND me.provider_status = 'active'
                AND me.lifecycle = 'active'
                AND me.verification_state = 'verified'
                AND (me.status IS NULL OR me.status != 'offline')",
        );

        if let Some(ref loc) = location {
            if let Some(ref country) = loc.country {
                query_builder
                    .push(" AND LOWER(enp.country) = LOWER(")
                    .push_bind(country)
                    .push(")");
            }
            if let Some(ref region) = loc.region {
                query_builder
                    .push(" AND LOWER(enp.region) = LOWER(")
                    .push_bind(region)
                    .push(")");
            }
            if let Some(ref city) = loc.city {
                query_builder
                    .push(" AND LOWER(enp.city) = LOWER(")
                    .push_bind(city)
                    .push(")");
            }
        }

        query_builder.push(" GROUP BY me.node_id");

        query_builder
            .push(" HAVING COUNT(DISTINCT gua.gpu_uuid) >= ")
            .push_bind(effective_min_gpu_count);

        // TODO: Consider adding a functional index for LOWER(enp.country/region/city) if this query becomes hot.
        let rows = query_builder.build().fetch_all(self.pool()).await?;

        let mut nodes = Vec::new();
        for row in rows {
            let gpu_names: Option<String> = row.get("gpu_names");

            let mut gpu_specs: Vec<crate::api::types::GpuSpec> = vec![];

            if let Some(names) = gpu_names {
                if !names.is_empty() {
                    for gpu_name in names.split(',') {
                        let memory_gb = extract_gpu_memory_gb(gpu_name);

                        gpu_specs.push(crate::api::types::GpuSpec {
                            name: gpu_name.to_string(),
                            memory_gb,
                            compute_capability: "8.0".to_string(),
                        });
                    }
                }
            }

            if let Some(min_memory) = min_gpu_memory {
                let meets_memory = gpu_specs.iter().any(|gpu| gpu.memory_gb >= min_memory);
                if !meets_memory && !gpu_specs.is_empty() {
                    continue;
                }
            }

            if let Some(ref gpu_type_filter) = gpu_type {
                let matches_type = gpu_specs.iter().any(|gpu| {
                    gpu.name
                        .to_lowercase()
                        .contains(&gpu_type_filter.to_lowercase())
                });
                if !matches_type && !gpu_specs.is_empty() {
                    continue;
                }
            }

            let cpu_model: Option<String> = row.get("cpu_model");
            let cpu_cores: Option<i32> = row.get("cpu_cores");
            let ram_gb: Option<i32> = row.get("ram_gb");

            let cpu_specs = crate::api::types::CpuSpec {
                cores: cpu_cores.unwrap_or(0) as u32,
                model: cpu_model.unwrap_or_else(|| "Unknown".to_string()),
                memory_gb: ram_gb.unwrap_or(0) as u32,
            };

            let city: Option<String> = row.get("city");
            let region: Option<String> = row.get("region");
            let country: Option<String> = row.get("country");

            let location_profile = basilica_common::LocationProfile::new(city, region, country);
            let location = Some(location_profile.to_string());

            let download_mbps: Option<f64> = row.get("download_mbps");
            let upload_mbps: Option<f64> = row.get("upload_mbps");
            let test_timestamp_str: Option<String> = row.get("test_timestamp");

            let speed_test_timestamp = test_timestamp_str.and_then(|ts| {
                chrono::DateTime::parse_from_rfc3339(&ts)
                    .ok()
                    .map(|dt| dt.with_timezone(&chrono::Utc))
            });

            let hourly_rate_cents: Option<i64> = row.get("hourly_rate_cents");

            nodes.push(AvailableNodeData {
                node_id: row.get("node_id"),
                bourse_provider_id: row.get("bourse_provider_id"),
                gpu_specs,
                cpu_specs,
                location,
                status: row.get("status"),
                download_mbps,
                upload_mbps,
                speed_test_timestamp,
                hourly_rate_cents: hourly_rate_cents.map(|v| v as u32),
            });
        }

        Ok(nodes)
    }

    /// Get available nodes for a specific provider, filtered by GPU type/count.
    pub async fn get_available_nodes_for_provider(
        &self,
        bourse_provider_id: &str,
        gpu_category: &str,
        min_gpu_count: u32,
    ) -> Result<Vec<String>, anyhow::Error> {
        let query = r#"
            SELECT
                me.node_id,
                GROUP_CONCAT(gua.gpu_name) as gpu_names
            FROM nodes me
            LEFT JOIN gpu_uuid_assignments gua ON me.node_id = gua.node_id AND gua.bourse_provider_id = me.bourse_provider_id
            WHERE me.active_rental_id IS NULL
                AND me.bourse_provider_id = ?
                AND (me.status IS NULL OR me.status != 'offline')
                AND me.address_claimed = 1
                AND me.in_directory = 1
                AND me.provider_status = 'active'
                AND me.lifecycle = 'active'
                AND me.verification_state = 'verified'
            GROUP BY me.node_id
            HAVING COUNT(gua.gpu_uuid) >= ?
            "#;

        let rows = sqlx::query(query)
            .bind(bourse_provider_id)
            .bind(min_gpu_count as i64)
            .fetch_all(self.pool())
            .await?;

        let mut nodes = Vec::new();
        for row in rows {
            let gpu_names: Option<String> = row.get("gpu_names");
            if let Some(names) = gpu_names {
                if !names.is_empty() {
                    let matches_type = names
                        .split(',')
                        .any(|name| name.to_lowercase().contains(&gpu_category.to_lowercase()));
                    if !matches_type {
                        continue;
                    }
                } else {
                    continue;
                }
            } else {
                continue;
            }

            let node_id: String = row.get("node_id");
            nodes.push(node_id);
        }

        Ok(nodes)
    }

    /// Get bid candidates across all providers, filtered by GPU category/count.
    /// Returns nodes ordered by hourly_rate_cents ASC (cheapest first).
    pub async fn get_node_bid_candidates(
        &self,
        gpu_category: &str,
        gpu_count: u32,
        max_hourly_rate_cents: u32,
        limit: u32,
    ) -> Result<Vec<NodeBidCandidate>, anyhow::Error> {
        let query = r#"
            SELECT
                me.node_id,
                me.bourse_provider_id,
                me.hourly_rate_cents,
                COUNT(DISTINCT gua.gpu_uuid) AS gpu_count,
                GROUP_CONCAT(gua.gpu_name) AS gpu_names
            FROM nodes me
            LEFT JOIN gpu_uuid_assignments gua
                ON me.node_id = gua.node_id AND gua.bourse_provider_id = me.bourse_provider_id
            WHERE me.active_rental_id IS NULL
                AND (me.status IS NULL OR me.status != 'offline')
                AND me.address_claimed = 1
                AND me.in_directory = 1
                AND me.provider_status = 'active'
                AND me.lifecycle = 'active'
                AND me.verification_state = 'verified'
                AND me.hourly_rate_cents IS NOT NULL
                AND me.hourly_rate_cents <= ?
            GROUP BY me.node_id, me.bourse_provider_id, me.hourly_rate_cents
            HAVING COUNT(DISTINCT gua.gpu_uuid) = ?
            ORDER BY me.hourly_rate_cents ASC
            LIMIT ?
            "#;

        let rows = sqlx::query(query)
            .bind(max_hourly_rate_cents as i64)
            .bind(gpu_count as i64)
            .bind(limit as i64)
            .fetch_all(self.pool())
            .await?;

        let mut candidates = Vec::new();
        for row in rows {
            let gpu_names: Option<String> = row.get("gpu_names");
            if let Some(names) = &gpu_names {
                if !names.is_empty() {
                    let matches_type = names
                        .split(',')
                        .any(|name| name.to_lowercase().contains(&gpu_category.to_lowercase()));
                    if !matches_type {
                        continue;
                    }
                } else {
                    continue;
                }
            } else {
                continue;
            }

            candidates.push(NodeBidCandidate {
                node_id: row.get("node_id"),
                bourse_provider_id: row.get("bourse_provider_id"),
                hourly_rate_cents: row.get::<i64, _>("hourly_rate_cents") as u32,
                gpu_count: row.get("gpu_count"),
            });
        }

        Ok(candidates)
    }

    // =========================================================================
    // Node Claim/Release (active_rental_id lifecycle)
    // =========================================================================
    //
    // The `active_rental_id` column on `nodes` tracks whether a node is
    // currently claimed for a rental. When NULL the node is available; when set
    // it holds the rental_id that owns the node.
    //
    // INVARIANT: active_rental_id MUST be cleared on EVERY termination path:
    //   1. stop_rental()                    -- user stops rental
    //   2. deploy_container failure         -- container deploy fails
    //   3. finalize_rental failure          -- DB save fails after deploy
    //   4. ensure_not_banned failure        -- node is banned
    //   5. require_ssh_endpoint failure     -- SSH endpoint missing
    //   6. require_node_details failure     -- node details missing
    //   7. ensure_recent_validation failure -- validation too old
    //   8. health check timeout             -- monitoring.rs
    //   9. health check error               -- monitoring.rs
    //  10. container unhealthy              -- monitoring.rs
    //  11. restart failure                  -- restart_rental() fails
    //
    // There is NO TTL. If release_node is not called, the node stays claimed
    // forever. This is by design to avoid silent data corruption.

    /// Atomically claim a node for a rental by setting active_rental_id.
    /// Returns true if the claim succeeded (node was available), false if
    /// another process already claimed it or the node stopped being rentable
    /// (its provider was suspended, it started draining, ...) since it was
    /// selected.
    ///
    /// The WHERE clause `active_rental_id IS NULL` guarantees that two
    /// concurrent callers cannot both succeed — SQLite serialises writes,
    /// so at most one UPDATE will find the row still NULL.
    pub async fn claim_node(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
        rental_id: &str,
    ) -> Result<bool, anyhow::Error> {
        let result = sqlx::query(
            r#"
            UPDATE nodes
            SET active_rental_id = ?
            WHERE node_id = ? AND bourse_provider_id = ?
              AND active_rental_id IS NULL
              AND provider_status = 'active'
              AND lifecycle = 'active'
              AND verification_state = 'verified'
              AND address_claimed = 1
              AND in_directory = 1
            "#,
        )
        .bind(rental_id)
        .bind(node_id)
        .bind(bourse_provider_id)
        .execute(self.pool())
        .await?;

        Ok(result.rows_affected() > 0)
    }

    /// Release a node claim by clearing active_rental_id.
    /// Only clears if the current active_rental_id matches the given rental_id,
    /// preventing one process from accidentally clearing another's claim.
    ///
    /// See the INVARIANT comment above for the full list of paths that must
    /// call this function.
    pub async fn release_node(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
        rental_id: &str,
    ) -> Result<bool, anyhow::Error> {
        let result = sqlx::query(
            r#"
            UPDATE nodes
            SET active_rental_id = NULL
            WHERE node_id = ? AND bourse_provider_id = ?
              AND active_rental_id = ?
            "#,
        )
        .bind(node_id)
        .bind(bourse_provider_id)
        .bind(rental_id)
        .execute(self.pool())
        .await?;

        Ok(result.rows_affected() > 0)
    }

    /// Get the nodes of a provider
    pub async fn get_provider_nodes(
        &self,
        bourse_provider_id: &str,
    ) -> Result<Vec<NodeData>, anyhow::Error> {
        let rows = sqlx::query(
            "SELECT
                me.node_id,
                GROUP_CONCAT(gua.gpu_name) as gpu_names,
                ehp.cpu_model,
                ehp.cpu_cores,
                ehp.ram_gb,
                enp.city,
                enp.region,
                enp.country
             FROM nodes me
             LEFT JOIN gpu_uuid_assignments gua ON me.node_id = gua.node_id AND gua.bourse_provider_id = me.bourse_provider_id
             LEFT JOIN node_hardware_profile ehp ON me.node_id = ehp.node_id
             LEFT JOIN node_network_profile enp ON me.node_id = enp.node_id
             WHERE me.bourse_provider_id = ?
             GROUP BY me.node_id,
                      ehp.cpu_model, ehp.cpu_cores, ehp.ram_gb,
                      enp.city, enp.region, enp.country",
        )
        .bind(bourse_provider_id)
        .fetch_all(self.pool())
        .await?;

        let mut nodes = Vec::new();
        for row in rows {
            let gpu_names: Option<String> = row.get("gpu_names");

            let mut gpu_specs: Vec<crate::api::types::GpuSpec> = vec![];

            if let Some(names) = gpu_names {
                if !names.is_empty() {
                    for gpu_name in names.split(',') {
                        let memory_gb = extract_gpu_memory_gb(gpu_name);

                        gpu_specs.push(crate::api::types::GpuSpec {
                            name: gpu_name.to_string(),
                            memory_gb,
                            compute_capability: "8.0".to_string(),
                        });
                    }
                }
            }

            let cpu_model: Option<String> = row.get("cpu_model");
            let cpu_cores: Option<i32> = row.get("cpu_cores");
            let ram_gb: Option<i32> = row.get("ram_gb");

            let cpu_specs = crate::api::types::CpuSpec {
                cores: cpu_cores.unwrap_or(0) as u32,
                model: cpu_model.unwrap_or_else(|| "Unknown".to_string()),
                memory_gb: ram_gb.unwrap_or(0) as u32,
            };

            let city: Option<String> = row.get("city");
            let region: Option<String> = row.get("region");
            let country: Option<String> = row.get("country");

            let location_profile = basilica_common::LocationProfile::new(city, region, country);
            let location = Some(location_profile.to_string());

            nodes.push(NodeData {
                node_id: row.get("node_id"),
                gpu_specs,
                cpu_specs,
                location,
            });
        }

        Ok(nodes)
    }

    /// Get the owning provider of a node
    pub async fn get_bourse_provider_id_by_node(
        &self,
        node_id: &str,
    ) -> Result<String, anyhow::Error> {
        let bourse_provider_id: String = sqlx::query(
            "SELECT bourse_provider_id FROM nodes \
                 WHERE node_id = ? \
                 LIMIT 1",
        )
        .bind(node_id)
        .fetch_one(self.pool())
        .await?
        .get("bourse_provider_id");

        Ok(bourse_provider_id)
    }

    /// get node ssh-endpoint by node ID, return None if not found
    pub async fn get_node_ssh_endpoint(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
    ) -> Result<Option<String>, anyhow::Error> {
        let row = sqlx::query(
            "SELECT ssh_endpoint FROM nodes \
                 WHERE node_id = ? AND bourse_provider_id = ? \
                 LIMIT 1",
        )
        .bind(node_id)
        .bind(bourse_provider_id)
        .fetch_optional(self.pool())
        .await?;

        Ok(row.map(|r| r.get("ssh_endpoint")))
    }

    /// Get the extra mount path for a node (declared by the provider during registration)
    pub async fn get_node_extra_mount_path(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
    ) -> Result<Option<String>, anyhow::Error> {
        let row: Option<Option<String>> = sqlx::query_scalar(
            "SELECT extra_mount_path FROM nodes \
                 WHERE node_id = ? AND bourse_provider_id = ? \
                 LIMIT 1",
        )
        .bind(node_id)
        .bind(bourse_provider_id)
        .fetch_optional(self.pool())
        .await?;

        Ok(row.flatten())
    }

    /// Get detailed node information including GPU and CPU specs
    pub async fn get_node_details(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
    ) -> Result<Option<crate::api::types::NodeDetails>, anyhow::Error> {
        let row = sqlx::query(
            "SELECT
                me.node_id,
                me.hourly_rate_cents,
                GROUP_CONCAT(gua.gpu_name) as gpu_names,
                ehp.cpu_model,
                ehp.cpu_cores,
                ehp.ram_gb,
                enp.city,
                enp.region,
                enp.country,
                esp.download_mbps,
                esp.upload_mbps,
                esp.test_timestamp
             FROM nodes me
             LEFT JOIN gpu_uuid_assignments gua ON me.node_id = gua.node_id AND gua.bourse_provider_id = me.bourse_provider_id
             LEFT JOIN node_hardware_profile ehp ON me.node_id = ehp.node_id
             LEFT JOIN node_network_profile enp ON me.node_id = enp.node_id
             LEFT JOIN node_speedtest_profile esp ON me.node_id = esp.node_id
             WHERE me.node_id = ? AND me.bourse_provider_id = ?
             GROUP BY me.node_id,
                      me.hourly_rate_cents,
                      ehp.cpu_model, ehp.cpu_cores, ehp.ram_gb,
                      enp.city, enp.region, enp.country,
                      esp.download_mbps, esp.upload_mbps, esp.test_timestamp
             LIMIT 1",
        )
        .bind(node_id)
        .bind(bourse_provider_id)
        .fetch_optional(self.pool())
        .await?;

        if let Some(row) = row {
            let node_id: String = row.get("node_id");

            let gpu_names: Option<String> = row.get("gpu_names");

            let mut gpu_specs: Vec<crate::api::types::GpuSpec> = vec![];

            if let Some(names) = gpu_names {
                if !names.is_empty() {
                    for gpu_name in names.split(',') {
                        let memory_gb = extract_gpu_memory_gb(gpu_name);

                        gpu_specs.push(crate::api::types::GpuSpec {
                            name: gpu_name.to_string(),
                            memory_gb,
                            compute_capability: "8.0".to_string(),
                        });
                    }
                }
            }

            let hw_cpu_model: Option<String> = row.get("cpu_model");
            let hw_cpu_cores: Option<i32> = row.get("cpu_cores");
            let hw_ram_gb: Option<i32> = row.get("ram_gb");

            let net_city: Option<String> = row.get("city");
            let net_region: Option<String> = row.get("region");
            let net_country: Option<String> = row.get("country");

            let download_mbps: Option<f64> = row.get("download_mbps");
            let upload_mbps: Option<f64> = row.get("upload_mbps");
            let test_timestamp: Option<String> = row.get("test_timestamp");

            let cpu_specs: crate::api::types::CpuSpec = crate::api::types::CpuSpec {
                cores: hw_cpu_cores.unwrap_or(0) as u32,
                model: hw_cpu_model.unwrap_or_else(|| "Unknown".to_string()),
                memory_gb: hw_ram_gb.unwrap_or(0) as u32,
            };

            let final_location =
                if net_city.is_some() || net_region.is_some() || net_country.is_some() {
                    let loc_profile = basilica_common::LocationProfile {
                        city: net_city,
                        region: net_region,
                        country: net_country,
                    };
                    Some(loc_profile.to_string())
                } else {
                    None
                };

            let network_speed = if download_mbps.is_some() || upload_mbps.is_some() {
                Some(crate::api::types::NetworkSpeedInfo {
                    download_mbps,
                    upload_mbps,
                    test_timestamp: test_timestamp.and_then(|ts| {
                        DateTime::parse_from_rfc3339(&ts)
                            .ok()
                            .map(|dt| dt.with_timezone(&Utc))
                    }),
                })
            } else {
                None
            };

            let hourly_rate_cents: Option<i64> = row.get("hourly_rate_cents");

            Ok(Some(crate::api::types::NodeDetails {
                id: node_id,
                gpu_specs,
                cpu_specs,
                location: final_location,
                network_speed,
                hourly_rate_cents: hourly_rate_cents.map(|v| v as i32),
            }))
        } else {
            Ok(None)
        }
    }

    /// Get the actual gpu_count for an node from gpu_uuid_assignments
    pub async fn get_node_gpu_count_from_assignments(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
    ) -> Result<u32, anyhow::Error> {
        let count: i64 = sqlx::query_scalar(
            "SELECT COUNT(DISTINCT gpu_uuid) FROM gpu_uuid_assignments
             WHERE bourse_provider_id = ? AND node_id = ?",
        )
        .bind(bourse_provider_id)
        .bind(node_id)
        .fetch_one(self.pool())
        .await?;

        Ok(count as u32)
    }

    /// Get the actual gpu_memory_gb for a specific GPU index of an node from gpu_uuid_assignments
    pub async fn get_node_gpu_memory_gb_by_index(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        index: u32,
    ) -> Result<f64, anyhow::Error> {
        let memory: f64 = sqlx::query_scalar(
            "SELECT COALESCE(gpu_memory_gb, 0.0) FROM gpu_uuid_assignments
             WHERE bourse_provider_id = ? AND node_id = ? AND gpu_index = ?",
        )
        .bind(bourse_provider_id)
        .bind(node_id)
        .bind(index)
        .fetch_one(self.pool())
        .await?;

        Ok(memory)
    }

    /// Get the actual gpu_memory_gb for a specific GPU index of an node from gpu_uuid_assignments
    pub async fn get_node_gpu_memory_gb_by_gpu_uuid(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        gpu_uuid: &str,
    ) -> Result<f64, anyhow::Error> {
        let memory: f64 = sqlx::query_scalar(
            "SELECT COALESCE(gpu_memory_gb, 0.0) FROM gpu_uuid_assignments
             WHERE bourse_provider_id = ? AND node_id = ? AND gpu_uuid = ?",
        )
        .bind(bourse_provider_id)
        .bind(node_id)
        .bind(gpu_uuid)
        .fetch_one(self.pool())
        .await?;

        Ok(memory)
    }

    /// Get the actual gpu_memory_gb for the first GPU (index 0) of an node from gpu_uuid_assignments
    pub async fn get_node_first_gpu_memory_gb(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
    ) -> Result<f64, anyhow::Error> {
        let memory: f64 = sqlx::query_scalar(
            "SELECT COALESCE(gpu_memory_gb, 0.0) FROM gpu_uuid_assignments
             WHERE bourse_provider_id = ? AND node_id = ? AND gpu_index = 0",
        )
        .bind(bourse_provider_id)
        .bind(node_id)
        .fetch_one(self.pool())
        .await?;

        Ok(memory)
    }

    /// Get the GPU name/model for an node from gpu_uuid_assignments
    pub async fn get_node_gpu_name_from_assignments(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
    ) -> Result<Option<String>, anyhow::Error> {
        let gpu_name: Option<String> = sqlx::query_scalar(
            "SELECT gpu_name FROM gpu_uuid_assignments
             WHERE bourse_provider_id = ? AND node_id = ?
             LIMIT 1",
        )
        .bind(bourse_provider_id)
        .bind(node_id)
        .fetch_optional(self.pool())
        .await?;

        Ok(gpu_name)
    }

    /// Get the actual gpu_count for all ONLINE nodes of a provider from gpu_uuid_assignments
    pub async fn get_provider_gpu_uuid_assignments(
        &self,
        bourse_provider_id: &str,
    ) -> Result<Vec<(String, u32, String, f64)>, anyhow::Error> {
        let rows = sqlx::query(
            "SELECT
                ga.node_id,
                COUNT(DISTINCT ga.gpu_uuid) as gpu_count,
                ga.gpu_name,
                MAX(ga.gpu_memory_gb) as gpu_memory_gb
             FROM gpu_uuid_assignments ga
             JOIN nodes me ON ga.node_id = me.node_id AND ga.bourse_provider_id = me.bourse_provider_id
             WHERE ga.bourse_provider_id = ?
                AND me.status IN ('online', 'verified')
             GROUP BY ga.node_id, ga.gpu_name
             HAVING COUNT(DISTINCT ga.gpu_uuid) > 0",
        )
        .bind(bourse_provider_id)
        .fetch_all(self.pool())
        .await?;

        let mut results = Vec::new();
        for row in rows {
            let node_id: String = row.get("node_id");
            let gpu_count: i64 = row.get("gpu_count");
            let gpu_name: String = row.get("gpu_name");
            let gpu_memory_gb: f64 = row.get("gpu_memory_gb");

            results.push((node_id, gpu_count as u32, gpu_name, gpu_memory_gb));
        }

        Ok(results)
    }

    /// Get total GPU count for a provider from gpu_uuid_assignments
    pub async fn get_provider_total_gpu_count_from_assignments(
        &self,
        bourse_provider_id: &str,
    ) -> Result<u32, anyhow::Error> {
        let count: i64 = sqlx::query_scalar(
            "SELECT COUNT(DISTINCT ga.gpu_uuid)
             FROM gpu_uuid_assignments ga
             INNER JOIN nodes me ON ga.node_id = me.node_id AND ga.bourse_provider_id = me.bourse_provider_id
             WHERE ga.bourse_provider_id = ?
                AND me.status IN ('online', 'verified')",
        )
        .bind(bourse_provider_id)
        .fetch_one(self.pool())
        .await?;

        Ok(count as u32)
    }

    /// The provider's nodes the verification engine may contact now.
    ///
    /// Only claimed nodes of an `active` provider that are still in the
    /// directory and not retired (suspended, closed and pending providers'
    /// nodes are never verified), and not backing off after being unreachable.
    /// At most `per_provider_verification_concurrency` are returned at a time,
    /// taken round-robin so nodes another pipeline skips cannot starve the rest.
    pub async fn get_known_nodes_for_provider(
        &self,
        bourse_provider_id: &str,
    ) -> Result<Vec<(String, String, String, i32, String, u32)>, anyhow::Error> {
        let query = r#"
            SELECT node_id, ssh_endpoint, node_ip, gpu_count, status, hourly_rate_cents
            FROM nodes
            WHERE bourse_provider_id = ?
              AND provider_status = 'active'
              AND address_claimed = 1
              AND in_directory = 1
              AND lifecycle IN ('active', 'draining')
              AND (next_verification_at IS NULL OR next_verification_at <= ?)
        "#;

        let rows = sqlx::query(query)
            .bind(bourse_provider_id)
            .bind(crate::directory::store::ts(Utc::now()))
            .fetch_all(self.pool())
            .await?;

        let mut by_id = std::collections::HashMap::new();
        for row in rows {
            let node_id: String = row.get("node_id");
            let ssh_endpoint: String = row.get("ssh_endpoint");
            let node_ip: String = row.get("node_ip");
            let gpu_count: i32 = row.get("gpu_count");
            let status: String = row
                .try_get::<Option<String>, _>("status")
                .ok()
                .flatten()
                .unwrap_or_else(|| "unknown".to_string());
            let hourly_rate_cents: i64 = row
                .try_get::<Option<i64>, _>("hourly_rate_cents")
                .ok()
                .flatten()
                .unwrap_or(0);
            by_id.insert(
                node_id.clone(),
                (
                    node_id,
                    ssh_endpoint,
                    node_ip,
                    gpu_count,
                    status,
                    hourly_rate_cents as u32,
                ),
            );
        }

        let chosen = self.rotate_verification_nodes(
            bourse_provider_id,
            by_id.keys().cloned().collect(),
            self.per_provider_verification_concurrency(),
        );
        Ok(chosen
            .into_iter()
            .filter_map(|id| by_id.remove(&id))
            .collect())
    }

    /// Get hourly rate for a specific node
    pub async fn get_node_hourly_rate(&self, node_id: &str) -> Result<Option<u32>> {
        let rate_cents: Option<i64> =
            sqlx::query_scalar("SELECT hourly_rate_cents FROM nodes WHERE node_id = ? LIMIT 1")
                .bind(node_id)
                .fetch_optional(self.pool())
                .await?;

        Ok(rate_cents.map(|v| v as u32))
    }

    /// Get bid metadata for a specific node owned by a provider.
    pub async fn get_node_bid_metadata(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
    ) -> Result<Option<RegisteredNodeBidMetadata>> {
        let row = sqlx::query(
            r#"
            SELECT gpu_category, gpu_count
            FROM nodes
            WHERE bourse_provider_id = ? AND node_id = ?
            LIMIT 1
            "#,
        )
        .bind(bourse_provider_id)
        .bind(node_id)
        .fetch_optional(self.pool())
        .await?;

        let Some(row) = row else {
            return Ok(None);
        };

        let gpu_category: Option<String> = row.try_get("gpu_category")?;
        let gpu_count: i64 = row.get("gpu_count");

        Ok(Some(RegisteredNodeBidMetadata {
            gpu_category: gpu_category.unwrap_or_default(),
            gpu_count: gpu_count as u32,
        }))
    }

    /// Get the ids of every provider that owns a node
    pub async fn get_all_provider_ids(&self) -> Result<Vec<String>, anyhow::Error> {
        let ids = sqlx::query_scalar(
            "SELECT DISTINCT bourse_provider_id FROM nodes ORDER BY bourse_provider_id",
        )
        .fetch_all(self.pool())
        .await?;

        Ok(ids)
    }

    /// Get all nodes with their GPU and rental data for metrics initialization
    /// This eliminates N+1 queries by fetching everything in a single query with joins
    pub async fn get_all_nodes_for_metrics(&self) -> Result<Vec<NodeMetricData>, anyhow::Error> {
        let query = r#"
            SELECT
                me.node_id,
                me.bourse_provider_id,
                gua.gpu_name,
                CASE WHEN me.active_rental_id IS NOT NULL THEN 1 ELSE 0 END as has_active_rental
            FROM nodes me
            INNER JOIN gpu_uuid_assignments gua
                ON me.node_id = gua.node_id
                AND me.bourse_provider_id = gua.bourse_provider_id
            WHERE gua.gpu_name IS NOT NULL
            GROUP BY me.node_id, me.bourse_provider_id
        "#;

        let rows = sqlx::query(query).fetch_all(self.pool()).await?;

        let mut node_metrics = Vec::new();
        for row in rows {
            let node_id: String = row.get("node_id");
            let bourse_provider_id: String = row.get("bourse_provider_id");
            let gpu_name: Option<String> = row.get("gpu_name");
            let has_active_rental: i32 = row.get("has_active_rental");

            node_metrics.push(NodeMetricData {
                node_id,
                bourse_provider_id,
                gpu_name,
                has_active_rental: has_active_rental != 0,
            });
        }

        Ok(node_metrics)
    }

    /// Helper function to parse datetime from various formats
    fn parse_datetime(s: &str) -> Result<DateTime<Utc>> {
        DateTime::parse_from_rfc3339(s)
            .map(|dt| dt.with_timezone(&Utc))
            .or_else(|_| {
                chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S")
                    .map(|dt| DateTime::from_naive_utc_and_offset(dt, Utc))
            })
            .map_err(|e| anyhow::anyhow!("Failed to parse datetime '{}': {}", s, e))
    }

    /// Calculate node uptime multiplier based on verification history
    /// Returns tuple of (uptime_minutes, multiplier):
    /// - uptime_minutes: Total continuous uptime in minutes
    /// - multiplier: Value between 0.0 and 1.0 (0.0 = new node, 1.0 = 14+ days uptime)
    pub async fn calculate_node_uptime_multiplier(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
    ) -> Result<(f64, f64)> {
        // Step 1: Get node registration time
        let node_query = r#"
            SELECT created_at
            FROM nodes
            WHERE bourse_provider_id = ? AND node_id = ?
        "#;

        let node_row = sqlx::query(node_query)
            .bind(bourse_provider_id)
            .bind(node_id)
            .fetch_one(self.pool())
            .await?;

        let created_at_str: String = node_row.get("created_at");

        // Step 2: Get FULL validation logs since registration
        // IMPORTANT: Only consider full validations (last_binary_validation IS NOT NULL)
        let logs_query = r#"
            SELECT timestamp, success
            FROM verification_logs
            WHERE node_id = ?
                AND timestamp >= ?
                AND last_binary_validation IS NOT NULL
            ORDER BY timestamp ASC
        "#;

        let logs = sqlx::query(logs_query)
            .bind(node_id)
            .bind(&created_at_str)
            .fetch_all(self.pool())
            .await?;

        if logs.is_empty() {
            // No full validations yet
            debug!(
                bourse_provider_id = %bourse_provider_id,
                node_id = %node_id,
                "No full validation logs found, returning (0.0, 0.0)"
            );
            return Ok((0.0, 0.0));
        }

        // Step 3: Find start of current continuous success period
        // Only the current uninterrupted success period counts toward uptime
        let mut current_success_start: Option<DateTime<Utc>> = None;

        for log in logs {
            let timestamp_str: String = log.get("timestamp");
            let timestamp = Self::parse_datetime(&timestamp_str)?;
            let success: i32 = log.get("success");

            if success == 1 {
                // Successful validation
                if current_success_start.is_none() {
                    // Start tracking new success period
                    current_success_start = Some(timestamp);
                }
                // If already tracking, continue (no action needed)
            } else {
                // Failed validation - RESET the uptime period
                current_success_start = None;
            }
        }

        // Calculate uptime from current success period start to now
        let total_uptime_minutes = if let Some(start) = current_success_start {
            let now = Utc::now();
            (now - start).num_minutes() as f64
        } else {
            // No current success period (last validation was a failure)
            0.0
        };

        // Step 5: Calculate ramp-up multiplier (0-100% over 14 days)
        const FULL_WEIGHT_MINUTES: f64 = 20_160.0; // 14 days
        let multiplier = (total_uptime_minutes / FULL_WEIGHT_MINUTES).min(1.0);

        debug!(
            bourse_provider_id = %bourse_provider_id,
            node_id = %node_id,
            total_uptime_minutes = total_uptime_minutes,
            multiplier = multiplier,
            "Calculated node uptime multiplier"
        );

        Ok((total_uptime_minutes, multiplier))
    }

    /// Get current status string for a node.
    pub async fn get_node_status(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
    ) -> Result<Option<String>> {
        sqlx::query_scalar::<_, String>(
            "SELECT status FROM nodes WHERE node_id = ? AND bourse_provider_id = ?",
        )
        .bind(node_id)
        .bind(bourse_provider_id)
        .fetch_optional(self.pool())
        .await
        .map_err(Into::into)
    }

    /// Update node status and last_node_check timestamp within an existing transaction.
    pub async fn update_node_status_in_tx(
        &self,
        tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
        node_id: &str,
        bourse_provider_id: &str,
        status: &str,
    ) -> Result<()> {
        sqlx::query(
            "UPDATE nodes
             SET status = ?, last_node_check = datetime('now')
             WHERE node_id = ? AND bourse_provider_id = ?",
        )
        .bind(status)
        .bind(node_id)
        .bind(bourse_provider_id)
        .execute(&mut **tx)
        .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {

    use crate::persistence::SimplePersistence;
    use sqlx::Row;
    use std::collections::HashSet;

    async fn create_test_persistence() -> SimplePersistence {
        SimplePersistence::for_testing()
            .await
            .expect("failed to create test persistence")
    }

    #[allow(clippy::too_many_arguments)]
    async fn insert_test_node(
        persistence: &SimplePersistence,
        bourse_provider_id: &str,
        node_id: &str,
        node_ip: &str,
        status: &str,
        ready: i64,
        last_node_check: Option<&str>,
        last_provider_health_check: Option<&str>,
        active_rental_id: Option<&str>,
        hourly_rate_cents: i64,
    ) {
        let ssh_endpoint = format!("root@{node_ip}:22");
        // `ready` nodes are claimed and verified; the others failed verification
        let verification_state = if ready == 1 { "verified" } else { "failed" };
        sqlx::query(
            "INSERT INTO nodes (
                node_id, bourse_provider_id, address_claimed, ssh_endpoint, node_ip, ssh_port,
                ssh_user, host_key_lines, gpu_count, hourly_rate_cents, status,
                verification_state, last_node_check, last_provider_health_check,
                active_rental_id, created_at
             ) VALUES (?, ?, 1, ?, ?, 22, 'root', '', ?, ?, ?, ?, ?, ?, ?, datetime('now'))",
        )
        .bind(node_id)
        .bind(bourse_provider_id)
        .bind(&ssh_endpoint)
        .bind(node_ip)
        .bind(1i64)
        .bind(hourly_rate_cents)
        .bind(status)
        .bind(verification_state)
        .bind(last_node_check)
        .bind(last_provider_health_check)
        .bind(active_rental_id)
        .execute(persistence.pool())
        .await
        .expect("failed to insert node");
    }

    async fn insert_gpu_assignment(
        persistence: &SimplePersistence,
        bourse_provider_id: &str,
        node_id: &str,
        gpu_uuid: &str,
        gpu_index: i64,
        gpu_name: &str,
    ) {
        sqlx::query(
            "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, last_verified)
             VALUES (?, ?, ?, ?, ?, datetime('now'))",
        )
        .bind(gpu_uuid)
        .bind(gpu_index)
        .bind(node_id)
        .bind(bourse_provider_id)
        .bind(gpu_name)
        .execute(persistence.pool())
        .await
        .expect("failed to insert gpu assignment");
    }

    #[tokio::test]
    async fn migration_has_split_node_and_provider_health_columns() {
        let persistence = create_test_persistence().await;

        let column_rows = sqlx::query("PRAGMA table_info('nodes')")
            .fetch_all(persistence.pool())
            .await
            .expect("failed to read table_info");
        let columns: HashSet<String> = column_rows
            .into_iter()
            .map(|row| row.get::<String, _>("name"))
            .collect();

        assert!(columns.contains("last_node_check"));
        assert!(columns.contains("last_provider_health_check"));
        assert!(columns.contains("gpu_category"));
        assert!(!columns.contains("last_health_check"));

        let index_rows = sqlx::query("PRAGMA index_list('nodes')")
            .fetch_all(persistence.pool())
            .await
            .expect("failed to read index_list");
        let indexes: HashSet<String> = index_rows
            .into_iter()
            .map(|row| row.get::<String, _>("name"))
            .collect();

        assert!(indexes.contains("idx_nodes_node_check"));
        assert!(!indexes.contains("idx_nodes_health_check"));
    }

    #[tokio::test]
    async fn get_known_nodes_for_provider_returns_claimed_live_or_rented_nodes() {
        let persistence = create_test_persistence().await;
        let bourse_provider_id = "provider_1";
        insert_test_node(
            &persistence,
            bourse_provider_id,
            "node_bid_active",
            "10.0.0.2",
            "offline",
            1,
            Some("2000-01-01 00:00:00"),
            None,
            None,
            1000,
        )
        .await;
        insert_test_node(
            &persistence,
            bourse_provider_id,
            "node_rented",
            "10.0.0.3",
            "offline",
            0,
            Some("2000-01-01 00:00:00"),
            None,
            Some("rental_1"),
            1000,
        )
        .await;
        insert_test_node(
            &persistence,
            bourse_provider_id,
            "node_filtered",
            "10.0.0.4",
            "online",
            0,
            Some("2000-01-01 00:00:00"),
            None,
            None,
            1000,
        )
        .await;

        // A retired node without a rental is no longer known to the verifier
        sqlx::query("UPDATE nodes SET lifecycle = 'retired' WHERE node_id = 'node_filtered'")
            .execute(persistence.pool())
            .await
            .expect("failed to retire node");

        let known_nodes = persistence
            .get_known_nodes_for_provider(bourse_provider_id)
            .await
            .expect("query should succeed");

        let ids: HashSet<String> = known_nodes.into_iter().map(|entry| entry.0).collect();
        assert!(ids.contains("node_bid_active"));
        assert!(ids.contains("node_rented"));
        assert!(!ids.contains("node_filtered"));
    }

    #[tokio::test]
    async fn get_node_bid_candidates_does_not_filter_on_last_node_check_freshness() {
        let persistence = create_test_persistence().await;
        let bourse_provider_id = "provider_1";
        let node_id = "node_stale_but_bid_active";
        insert_test_node(
            &persistence,
            bourse_provider_id,
            node_id,
            "10.0.0.5",
            "online",
            1,
            Some("2000-01-01 00:00:00"),
            None,
            None,
            1200,
        )
        .await;

        sqlx::query(
            "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, last_verified)
             VALUES (?, ?, ?, ?, ?, datetime('now'))",
        )
        .bind("gpu-stale-1")
        .bind(0i64)
        .bind(node_id)
        .bind(bourse_provider_id)
        .bind("NVIDIA A100")
        .execute(persistence.pool())
        .await
        .expect("failed to insert gpu assignment");

        let candidates = persistence
            .get_node_bid_candidates("A100", 1, 2000, 10)
            .await
            .expect("candidate query should succeed");

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].node_id, node_id);
    }

    #[tokio::test]
    async fn get_available_nodes_requires_validated_gpu_assignments_and_bid_active() {
        let persistence = create_test_persistence().await;
        let bourse_provider_id = "provider_1";

        insert_test_node(
            &persistence,
            bourse_provider_id,
            "node_no_gpu_assignments",
            "10.0.1.1",
            "online",
            1,
            Some("2025-01-01 00:00:00"),
            None,
            None,
            1000,
        )
        .await;

        insert_test_node(
            &persistence,
            bourse_provider_id,
            "node_visible_single_gpu",
            "10.0.1.2",
            "online",
            1,
            Some("2025-01-01 00:00:00"),
            None,
            None,
            1200,
        )
        .await;
        insert_gpu_assignment(
            &persistence,
            bourse_provider_id,
            "node_visible_single_gpu",
            "gpu-visible-1",
            0,
            "NVIDIA A100",
        )
        .await;

        insert_test_node(
            &persistence,
            bourse_provider_id,
            "node_bid_inactive",
            "10.0.1.3",
            "online",
            0,
            Some("2025-01-01 00:00:00"),
            None,
            None,
            900,
        )
        .await;
        insert_gpu_assignment(
            &persistence,
            bourse_provider_id,
            "node_bid_inactive",
            "gpu-inactive-1",
            0,
            "NVIDIA A100",
        )
        .await;

        insert_test_node(
            &persistence,
            bourse_provider_id,
            "node_offline_with_gpu",
            "10.0.1.4",
            "offline",
            1,
            Some("2025-01-01 00:00:00"),
            None,
            None,
            900,
        )
        .await;
        insert_gpu_assignment(
            &persistence,
            bourse_provider_id,
            "node_offline_with_gpu",
            "gpu-offline-1",
            0,
            "NVIDIA A100",
        )
        .await;

        insert_test_node(
            &persistence,
            bourse_provider_id,
            "node_visible_two_gpus",
            "10.0.1.5",
            "online",
            1,
            Some("2025-01-01 00:00:00"),
            None,
            None,
            1800,
        )
        .await;
        insert_gpu_assignment(
            &persistence,
            bourse_provider_id,
            "node_visible_two_gpus",
            "gpu-visible-2a",
            0,
            "NVIDIA H100",
        )
        .await;
        insert_gpu_assignment(
            &persistence,
            bourse_provider_id,
            "node_visible_two_gpus",
            "gpu-visible-2b",
            1,
            "NVIDIA H100",
        )
        .await;

        let ids_default: HashSet<String> = persistence
            .get_available_nodes(None, None, None, None)
            .await
            .expect("query should succeed")
            .into_iter()
            .map(|n| n.node_id)
            .collect();
        assert!(ids_default.contains("node_visible_single_gpu"));
        assert!(ids_default.contains("node_visible_two_gpus"));
        assert!(!ids_default.contains("node_no_gpu_assignments"));
        assert!(!ids_default.contains("node_bid_inactive"));
        assert!(!ids_default.contains("node_offline_with_gpu"));

        let ids_min_zero: HashSet<String> = persistence
            .get_available_nodes(None, None, Some(0), None)
            .await
            .expect("query should succeed")
            .into_iter()
            .map(|n| n.node_id)
            .collect();
        assert_eq!(ids_min_zero, ids_default);

        let ids_min_two: HashSet<String> = persistence
            .get_available_nodes(None, None, Some(2), None)
            .await
            .expect("query should succeed")
            .into_iter()
            .map(|n| n.node_id)
            .collect();
        assert_eq!(ids_min_two.len(), 1);
        assert!(ids_min_two.contains("node_visible_two_gpus"));
    }

    #[tokio::test]
    async fn get_available_nodes_hides_node_after_gpu_assignment_cleanup() {
        let persistence = create_test_persistence().await;
        let bourse_provider_id = "provider_1";
        let node_id = "node_cleanup_target";
        insert_test_node(
            &persistence,
            bourse_provider_id,
            node_id,
            "10.0.2.1",
            "online",
            1,
            Some("2025-01-01 00:00:00"),
            None,
            None,
            1300,
        )
        .await;
        insert_gpu_assignment(
            &persistence,
            bourse_provider_id,
            node_id,
            "gpu-cleanup-1",
            0,
            "NVIDIA A100",
        )
        .await;

        let before: HashSet<String> = persistence
            .get_available_nodes(None, None, None, None)
            .await
            .expect("query should succeed")
            .into_iter()
            .map(|n| n.node_id)
            .collect();
        assert!(before.contains(node_id));

        let cleaned = persistence
            .cleanup_gpu_assignments(node_id, bourse_provider_id, None)
            .await
            .expect("cleanup should succeed");
        assert_eq!(cleaned, 1);

        let after: HashSet<String> = persistence
            .get_available_nodes(None, None, None, None)
            .await
            .expect("query should succeed")
            .into_iter()
            .map(|n| n.node_id)
            .collect();
        assert!(!after.contains(node_id));
    }

    #[tokio::test]
    async fn cleanup_failed_nodes_keeps_active_rental_nodes_safe() {
        let persistence = create_test_persistence().await;
        let bourse_provider_id = "provider_1";
        insert_test_node(
            &persistence,
            bourse_provider_id,
            "node_online_rented",
            "10.0.0.6",
            "online",
            0,
            Some("2000-01-01 00:00:00"),
            None,
            Some("rental_online"),
            1000,
        )
        .await;
        insert_test_node(
            &persistence,
            bourse_provider_id,
            "node_offline_rented",
            "10.0.0.7",
            "offline",
            0,
            Some("2000-01-01 00:00:00"),
            None,
            Some("rental_offline"),
            1000,
        )
        .await;

        sqlx::query(
            "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, last_verified)
             VALUES (?, ?, ?, ?, ?, datetime('now', '-3 hours'))",
        )
        .bind("gpu-rented-1")
        .bind(0i64)
        .bind("node_offline_rented")
        .bind(bourse_provider_id)
        .bind("NVIDIA A100")
        .execute(persistence.pool())
        .await
        .expect("failed to insert gpu assignment");

        let removed = persistence
            .cleanup_failed_nodes_after_failures(2, None)
            .await
            .expect("cleanup should succeed");
        assert!(removed.is_empty());

        let online_status: String = sqlx::query_scalar(
            "SELECT status FROM nodes WHERE bourse_provider_id = ? AND node_id = 'node_online_rented'",
        )
        .bind(bourse_provider_id)
        .fetch_one(persistence.pool())
        .await
        .expect("missing online rented node");
        assert_eq!(online_status, "online");

        let offline_exists: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM nodes WHERE bourse_provider_id = ? AND node_id = 'node_offline_rented'",
        )
        .bind(bourse_provider_id)
        .fetch_one(persistence.pool())
        .await
        .expect("failed to count offline rented node");
        assert_eq!(offline_exists, 1);

        let rented_gpu_exists: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM gpu_uuid_assignments WHERE bourse_provider_id = ? AND node_id = 'node_offline_rented'",
        )
        .bind(bourse_provider_id)
        .fetch_one(persistence.pool())
        .await
        .expect("failed to count rented gpu assignments");
        assert_eq!(rented_gpu_exists, 1);
    }

    #[tokio::test]
    async fn get_node_bid_metadata_returns_empty_category_for_legacy_rows() {
        let persistence = create_test_persistence().await;
        let bourse_provider_id = "provider_1";
        let node_id = "legacy_node";
        insert_test_node(
            &persistence,
            bourse_provider_id,
            node_id,
            "10.0.0.10",
            "online",
            1,
            Some("2000-01-01 00:00:00"),
            None,
            None,
            1000,
        )
        .await;

        let metadata = persistence
            .get_node_bid_metadata(bourse_provider_id, node_id)
            .await
            .expect("metadata query should succeed")
            .expect("metadata should exist for existing node");
        assert!(metadata.gpu_category.is_empty());
        assert_eq!(metadata.gpu_count, 1);
    }
    // Placement offers only nodes of active providers whose lifecycle is
    // active, that are verified, claimed and still in the directory

    async fn offered_ids(p: &SimplePersistence) -> Vec<String> {
        let mut ids: Vec<String> = p
            .get_node_bid_candidates("H100", 1, 100_000, 100)
            .await
            .unwrap()
            .into_iter()
            .map(|c| c.node_id)
            .collect();
        ids.sort();
        ids
    }

    async fn gpu_node(
        p: &SimplePersistence,
        node: crate::persistence::test_support::TestNode,
        id: &str,
    ) {
        node.category("H100").insert(p).await.unwrap();
        sqlx::query(
            "INSERT INTO gpu_uuid_assignments (gpu_uuid, gpu_index, node_id, bourse_provider_id, gpu_name, last_verified)
             SELECT 'gpu-' || node_id, 0, node_id, bourse_provider_id, 'NVIDIA H100 80GB', datetime('now')
             FROM nodes WHERE node_id = ?",
        )
        .bind(id)
        .execute(p.pool())
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn placement_gates_on_provider_status_lifecycle_state_claim_and_directory() {
        use crate::persistence::test_support::TestNode;
        let p = SimplePersistence::for_testing().await.unwrap();
        gpu_node(&p, TestNode::new("pa", "ok"), "ok").await;
        gpu_node(
            &p,
            TestNode::new("pa", "pending").provider_status("pending"),
            "pending",
        )
        .await;
        gpu_node(
            &p,
            TestNode::new("pa", "suspended").provider_status("suspended"),
            "suspended",
        )
        .await;
        gpu_node(
            &p,
            TestNode::new("pa", "closed").provider_status("closed"),
            "closed",
        )
        .await;
        gpu_node(
            &p,
            TestNode::new("pa", "draining").lifecycle("draining"),
            "draining",
        )
        .await;
        gpu_node(
            &p,
            TestNode::new("pa", "retired").lifecycle("retired"),
            "retired",
        )
        .await;
        gpu_node(
            &p,
            TestNode::new("pa", "verifying").verification_state("verifying"),
            "verifying",
        )
        .await;
        gpu_node(
            &p,
            TestNode::new("pa", "failed").verification_state("failed"),
            "failed",
        )
        .await;
        gpu_node(
            &p,
            TestNode::new("pa", "unclaimed")
                .unclaimed()
                .verification_state("awaiting_setup"),
            "unclaimed",
        )
        .await;
        gpu_node(&p, TestNode::new("pa", "left"), "left").await;
        sqlx::query("UPDATE nodes SET in_directory = 0 WHERE node_id = 'left'")
            .execute(p.pool())
            .await
            .unwrap();

        assert_eq!(offered_ids(&p).await, vec!["ok"]);
        let listed: Vec<String> = p
            .get_available_nodes(None, None, None, None)
            .await
            .unwrap()
            .into_iter()
            .map(|n| n.node_id)
            .collect();
        // The listing applies the same gates, except the directory flag which
        // only the lifecycle (retired on leaving) enforces there
        assert!(listed.contains(&"ok".to_string()));
        for excluded in [
            "pending",
            "suspended",
            "closed",
            "draining",
            "retired",
            "verifying",
            "failed",
            "unclaimed",
        ] {
            assert!(
                !listed.contains(&excluded.to_string()),
                "{excluded} was listed"
            );
        }
        let per_provider = p
            .get_available_nodes_for_provider("pa", "H100", 1)
            .await
            .unwrap();
        assert_eq!(per_provider, vec!["ok".to_string()]);
    }

    #[tokio::test]
    async fn verification_takes_a_bounded_rotating_slice_of_a_providers_nodes() {
        use crate::persistence::test_support::TestNode;
        let p = SimplePersistence::for_testing().await.unwrap();
        for i in 0..5 {
            TestNode::new("pa", &format!("node-{i}"))
                .insert(&p)
                .await
                .unwrap();
        }
        p.set_per_provider_verification_concurrency(2);

        let mut seen = std::collections::HashSet::new();
        for _ in 0..3 {
            let batch = p.get_known_nodes_for_provider("pa").await.unwrap();
            assert_eq!(batch.len(), 2, "never more than the per-provider limit");
            seen.extend(batch.into_iter().map(|n| n.0));
        }
        assert_eq!(seen.len(), 5, "every node comes up within a few rounds");

        // A provider with fewer nodes than the limit gets them all
        TestNode::new("pb", "solo").insert(&p).await.unwrap();
        assert_eq!(p.get_known_nodes_for_provider("pb").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn verification_never_contacts_suspended_closed_pending_or_unclaimed_nodes() {
        use crate::persistence::test_support::TestNode;
        let p = SimplePersistence::for_testing().await.unwrap();
        TestNode::new("ps", "s")
            .provider_status("suspended")
            .insert(&p)
            .await
            .unwrap();
        TestNode::new("pc", "c")
            .provider_status("closed")
            .insert(&p)
            .await
            .unwrap();
        TestNode::new("pp", "p")
            .provider_status("pending")
            .insert(&p)
            .await
            .unwrap();
        TestNode::new("pu", "u")
            .unclaimed()
            .insert(&p)
            .await
            .unwrap();
        TestNode::new("pr", "r")
            .lifecycle("retired")
            .insert(&p)
            .await
            .unwrap();
        TestNode::new("pd", "d")
            .lifecycle("draining")
            .insert(&p)
            .await
            .unwrap();

        for provider in ["ps", "pc", "pp", "pu", "pr"] {
            assert!(
                p.get_known_nodes_for_provider(provider)
                    .await
                    .unwrap()
                    .is_empty(),
                "{provider}"
            );
        }
        // A draining node still gets its health verified while it has rentals to finish
        assert_eq!(p.get_known_nodes_for_provider("pd").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn cleanup_releases_gpu_assignments_but_keeps_node_rows() {
        use crate::persistence::test_support::TestNode;
        let p = SimplePersistence::for_testing().await.unwrap();
        gpu_node(&p, TestNode::new("pa", "flaky").status("offline"), "flaky").await;

        p.cleanup_failed_nodes_after_failures(2, None)
            .await
            .unwrap();

        let rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM nodes WHERE node_id = 'flaky'")
            .fetch_one(p.pool())
            .await
            .unwrap();
        assert_eq!(rows, 1, "the directory owns node rows");
        let assignments: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM gpu_uuid_assignments")
            .fetch_one(p.pool())
            .await
            .unwrap();
        assert_eq!(assignments, 0);
    }

    #[tokio::test]
    async fn a_rental_cannot_claim_a_node_that_stopped_being_rentable() {
        use crate::persistence::test_support::TestNode;
        let p = SimplePersistence::for_testing().await.unwrap();
        TestNode::new("pa", "n1").insert(&p).await.unwrap();
        TestNode::new("pa", "n2")
            .provider_status("suspended")
            .insert(&p)
            .await
            .unwrap();
        TestNode::new("pa", "n3")
            .lifecycle("draining")
            .insert(&p)
            .await
            .unwrap();
        TestNode::new("pa", "n4")
            .verification_state("failed")
            .insert(&p)
            .await
            .unwrap();

        assert!(p.claim_node("n1", "pa", "rental-1").await.unwrap());
        for id in ["n2", "n3", "n4"] {
            assert!(!p.claim_node(id, "pa", "rental-x").await.unwrap(), "{id}");
        }
    }
}
