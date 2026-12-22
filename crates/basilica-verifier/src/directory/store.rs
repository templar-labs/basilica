//! SQLite side of the node directory: applying snapshots, the claim probe
//! schedule and the derived verification state of each node.
//!
//! The `nodes` table is owned by the directory. Normal work (verification,
//! placement, rentals) only ever sees rows with `address_claimed = 1`; unclaimed
//! rows exist so the claim probe can find them and nothing else.

use super::{DirectoryNode, DirectorySnapshot};
use crate::persistence::availability_log::{AvailabilityEventRequest, AvailabilitySource};
use crate::persistence::SimplePersistence;
use anyhow::{anyhow, bail, Context, Result};
use basilica_common::bourse::{
    NodeLifecycle, ProviderStatus, VerificationReason, VerificationState,
};
use chrono::{DateTime, SecondsFormat, Utc};
use sqlx::Row;
use std::collections::{HashMap, HashSet};
use std::net::Ipv4Addr;
use std::str::FromStr;
use tracing::{debug, error, info, warn};

/// Timestamps this module writes use one fixed format, so they compare as text
pub(crate) fn ts(time: DateTime<Utc>) -> String {
    time.to_rfc3339_opts(SecondsFormat::Secs, true)
}

/// Millisecond precision, for the identity epoch: verification logs carry
/// sub-second times, so a whole-second epoch could sort before a run that began
/// after the key swap's actual instant (or after one that began before it)
pub(crate) fn ts_ms(time: DateTime<Utc>) -> String {
    time.to_rfc3339_opts(SecondsFormat::Millis, true)
}

/// Parse a timestamp written by this module or by SQLite's `datetime('now')`
pub(crate) fn parse_ts(text: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(text)
        .map(|t| t.with_timezone(&Utc))
        .ok()
        .or_else(|| {
            chrono::NaiveDateTime::parse_from_str(text, "%Y-%m-%d %H:%M:%S")
                .ok()
                .map(|t| DateTime::from_naive_utc_and_offset(t, Utc))
        })
}

/// A node that may take part in normal work right now: its provider is
/// active, its lifecycle is active, it is verified and its address is claimed
/// and still in the directory. Placement and CU accrual both use this.
pub fn is_rentable_gate(
    provider_status: &str,
    lifecycle: &str,
    verification_state: &str,
    address_claimed: bool,
    in_directory: bool,
) -> bool {
    provider_status == ProviderStatus::Active.as_str()
        && lifecycle == NodeLifecycle::Active.as_str()
        && verification_state == VerificationState::Verified.as_str()
        && address_claimed
        && in_directory
}

/// What applying a snapshot changed
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AppliedSnapshot {
    pub generation: u64,
    pub inserted: usize,
    pub updated: usize,
    /// Rows that were in the directory before and are not in this snapshot
    pub left: usize,
    /// Directory entries that failed local validation and were not applied
    pub skipped: usize,
    /// Addresses, host keys or membership changed, so `known_hosts` is stale
    pub known_hosts_dirty: bool,
}

/// The last applied snapshot and the last failure since
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectorySyncState {
    pub generation: u64,
    pub nodes_total: u64,
    pub claim_candidates_total: u64,
    pub synced_at: Option<DateTime<Utc>>,
    pub last_error: Option<String>,
    pub last_error_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone)]
struct ExistingNode {
    bourse_provider_id: String,
    provider_status: String,
    lifecycle: String,
    address_claimed: bool,
    in_directory: bool,
    node_ip: String,
    ssh_port: i64,
    ssh_user: String,
    host_key_lines: String,
    hourly_rate_cents: Option<i64>,
    verification_state: String,
    verification_reason: Option<String>,
    consecutive_failures: i64,
    next_verification_at: Option<String>,
    host_keys_updated_at: Option<String>,
    status: Option<String>,
}

/// The GPU model a provider may see: a normalized category, never the raw
/// string the node reported (that is node output). Unrecognized models are
/// reported as "OTHER".
pub(crate) fn provider_visible_gpu_model(raw: &str) -> String {
    use basilica_common::types::GpuCategory;
    match GpuCategory::from_str(raw) {
        Ok(
            category @ (GpuCategory::A100
            | GpuCategory::H100
            | GpuCategory::H200
            | GpuCategory::B200
            | GpuCategory::B300),
        ) => category.as_str(),
        _ => "OTHER".to_string(),
    }
}

/// A directory entry that passed local validation
struct ValidNode<'a> {
    node: &'a DirectoryNode,
    claimed: bool,
    ip: String,
    host_key_lines: String,
}

fn validate(node: &DirectoryNode, claimed: bool) -> Result<ValidNode<'_>> {
    let ip: Ipv4Addr = node
        .ssh_ip
        .parse()
        .map_err(|_| anyhow!("ssh_ip is not an IPv4 literal"))?;
    if node.ssh_port == 0 {
        bail!("ssh_port is 0");
    }
    let mut user_chars = node.ssh_user.chars();
    if node.ssh_user == "root"
        || node.ssh_user.len() > 32
        || !matches!(user_chars.next(), Some(c) if c.is_ascii_lowercase() || c == '_')
        || !user_chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    {
        bail!("ssh_user is not a plain, non-root account name");
    }
    if node.host_key_lines.is_empty() || node.host_key_lines.len() > 8 {
        bail!("host_key_lines must hold 1 to 8 keys");
    }
    for line in &node.host_key_lines {
        if line.trim().is_empty() || line.contains(['\n', '\r']) {
            bail!("host key lines must be single non-empty lines");
        }
    }
    Ok(ValidNode {
        node,
        claimed,
        ip: ip.to_string(),
        host_key_lines: node
            .host_key_lines
            .iter()
            .map(|l| l.trim())
            .collect::<Vec<_>>()
            .join("\n"),
    })
}

impl SimplePersistence {
    /// Apply one complete directory snapshot in a single transaction.
    ///
    /// Rows the snapshot no longer lists are marked as having left the
    /// directory and retired (no new rentals or verification; rentals run to
    /// completion and keep rental-management certificates). A node never
    /// changes provider. Two claimed, live nodes on one address, or a
    /// generation older than the last applied one, make the whole snapshot fail
    /// without changing anything.
    pub async fn apply_directory_snapshot(
        &self,
        snapshot: &DirectorySnapshot,
        now: DateTime<Utc>,
    ) -> Result<AppliedSnapshot> {
        let now_text = ts(now);
        let mut applied = AppliedSnapshot {
            generation: snapshot.generation,
            ..Default::default()
        };

        // Validate entries and the claimed-address invariant before touching the database
        let mut entries: Vec<ValidNode> = Vec::new();
        let mut entry_ids: HashSet<String> = HashSet::new();
        for (list, claimed) in [(&snapshot.nodes, true), (&snapshot.claim_candidates, false)] {
            for node in list {
                match validate(node, claimed) {
                    Ok(entry) => {
                        if entry_ids.insert(node.node_id.to_string()) {
                            entries.push(entry);
                        } else {
                            bail!("node {} appears twice in the snapshot", node.node_id);
                        }
                    }
                    Err(reason) => {
                        applied.skipped += 1;
                        error!(
                            node_id = %node.node_id,
                            reason = %reason,
                            "Skipping directory entry that failed validation"
                        );
                    }
                }
            }
        }
        // The first statement reads; a deferred transaction that later writes
        // fails with SQLITE_BUSY_SNAPSHOT when another connection wrote in
        // between, which busy_timeout does not retry. Take the write lock first.
        let mut tx = self.pool().begin_with("BEGIN IMMEDIATE").await?;

        let last_generation: Option<i64> =
            sqlx::query_scalar("SELECT generation FROM directory_sync WHERE id = 1")
                .fetch_optional(&mut *tx)
                .await?;
        if let Some(last) = last_generation {
            if (snapshot.generation as i64) < last {
                bail!(
                    "snapshot generation {} is older than the applied generation {last}",
                    snapshot.generation
                );
            }
        }

        let existing_rows = sqlx::query(
            "SELECT node_id, bourse_provider_id, provider_status, lifecycle, address_claimed,
                    in_directory, node_ip, ssh_port, ssh_user, host_key_lines,
                    hourly_rate_cents, verification_state, verification_reason,
                    consecutive_failures, next_verification_at, host_keys_updated_at, status
             FROM nodes",
        )
        .fetch_all(&mut *tx)
        .await?;
        let mut existing: HashMap<String, ExistingNode> = HashMap::new();
        for row in existing_rows {
            existing.insert(
                row.get("node_id"),
                ExistingNode {
                    bourse_provider_id: row.get("bourse_provider_id"),
                    provider_status: row.get("provider_status"),
                    lifecycle: row.get("lifecycle"),
                    address_claimed: row.get::<i64, _>("address_claimed") != 0,
                    in_directory: row.get::<i64, _>("in_directory") != 0,
                    node_ip: row.get("node_ip"),
                    ssh_port: row.get("ssh_port"),
                    ssh_user: row.get("ssh_user"),
                    host_key_lines: row.get("host_key_lines"),
                    hourly_rate_cents: row.get("hourly_rate_cents"),
                    verification_state: row.get("verification_state"),
                    verification_reason: row.get("verification_reason"),
                    consecutive_failures: row.get("consecutive_failures"),
                    next_verification_at: row.get("next_verification_at"),
                    host_keys_updated_at: row.get("host_keys_updated_at"),
                    status: row.get("status"),
                },
            );
        }
        let active_rentals: HashSet<String> =
            sqlx::query_scalar("SELECT node_id FROM nodes WHERE active_rental_id IS NOT NULL")
                .fetch_all(&mut *tx)
                .await?
                .into_iter()
                .collect();

        // Availability: the gate before and after, for nodes whose gate flips
        let mut gate_before: HashMap<String, bool> = HashMap::new();
        for (id, node) in &existing {
            gate_before.insert(
                id.clone(),
                is_rentable_gate(
                    &node.provider_status,
                    &node.lifecycle,
                    &node.verification_state,
                    node.address_claimed,
                    node.in_directory,
                ),
            );
        }
        let mut touched: Vec<(String, String, bool, Option<String>)> = Vec::new();

        // A node never changes provider: an entry that names another provider
        // than the stored row is ignored, and the stored row is treated as
        // having left so it releases its claimed address
        let moved: HashSet<String> = entries
            .iter()
            .filter(|e| {
                existing
                    .get(&e.node.node_id.to_string())
                    .is_some_and(|p| p.bourse_provider_id != e.node.bourse_provider_id.as_str())
            })
            .map(|e| e.node.node_id.to_string())
            .collect();

        for id in &moved {
            applied.skipped += 1;
            error!(
                node_id = %id,
                "Directory moved a node to another provider; the entry is ignored"
            );
        }
        entries.retain(|e| !moved.contains(&e.node.node_id.to_string()));
        // The invariant is checked before any row changes (the transaction
        // rolls back on failure)
        let mut claimed_addresses: HashSet<(String, u16)> = HashSet::new();
        for entry in &entries {
            if entry.claimed
                && entry.node.lifecycle != NodeLifecycle::Retired
                && !claimed_addresses.insert((entry.ip.clone(), entry.node.ssh_port))
            {
                bail!(
                    "two claimed nodes share {}:{} in generation {}",
                    entry.ip,
                    entry.node.ssh_port,
                    snapshot.generation
                );
            }
        }

        // 1. Rows that left the directory free their address first
        for (id, node) in &existing {
            if node.in_directory && (!entry_ids.contains(id) || moved.contains(id)) {
                sqlx::query(
                    "UPDATE nodes
                     SET in_directory = 0, left_directory_at = ?, lifecycle = 'retired', updated_at = ?
                     WHERE node_id = ?",
                )
                .bind(&now_text)
                .bind(&now_text)
                .bind(id)
                .execute(&mut *tx)
                .await?;
                applied.left += 1;
                applied.known_hosts_dirty = true;
                info!(
                    node_id = %id,
                    bourse_provider_id = %node.bourse_provider_id,
                    has_active_rental = active_rentals.contains(id),
                    "Node left the directory and is treated as retired"
                );
                touched.push((
                    node.bourse_provider_id.clone(),
                    id.clone(),
                    false,
                    node.status.clone(),
                ));
            }
        }

        // 2. Entries that release an address (unclaimed, retired) before the
        // ones that take one, so a claim transfer inside one snapshot never
        // trips the unique index
        let (releasing, taking): (Vec<&ValidNode>, Vec<&ValidNode>) = entries
            .iter()
            .partition(|e| !e.claimed || e.node.lifecycle == NodeLifecycle::Retired);

        for entry in releasing.into_iter().chain(taking) {
            let node = entry.node;
            let id = node.node_id.to_string();
            let provider = node.bourse_provider_id.as_str();
            let ssh_endpoint = format!("{}@{}:{}", node.ssh_user, entry.ip, node.ssh_port);
            let previous = existing.get(&id);

            // A retired row stays retired while it is in the directory; only a
            // row that left and came back takes the snapshot's lifecycle
            let lifecycle = match previous {
                Some(p) if p.in_directory && p.lifecycle == NodeLifecycle::Retired.as_str() => {
                    NodeLifecycle::Retired
                }
                _ => node.lifecycle,
            };

            let trust_changed = previous.is_some_and(|p| {
                p.node_ip != entry.ip
                    || p.ssh_port != node.ssh_port as i64
                    || p.ssh_user != node.ssh_user
                    || p.host_key_lines != entry.host_key_lines
            });
            let newly_claimed = entry.claimed && !previous.is_some_and(|p| p.address_claimed);
            let came_back = previous.is_some_and(|p| !p.in_directory);

            let (
                verification_state,
                verification_reason,
                consecutive_failures,
                next_verification_at,
            ) = if node.provider_status == ProviderStatus::Pending {
                (
                    VerificationState::AwaitingApproval.as_str().to_string(),
                    None,
                    0,
                    None,
                )
            } else if !entry.claimed {
                (
                    VerificationState::AwaitingSetup.as_str().to_string(),
                    Some(VerificationReason::AwaitingSetup.as_str().to_string()),
                    0,
                    None,
                )
            } else if newly_claimed
                || trust_changed
                || came_back
                || previous.is_some_and(|p| {
                    p.verification_state == VerificationState::AwaitingApproval.as_str()
                        || p.verification_state == VerificationState::AwaitingSetup.as_str()
                })
            {
                (
                    VerificationState::Verifying.as_str().to_string(),
                    None,
                    0,
                    None,
                )
            } else {
                let p = previous.expect("a claimed, unchanged node has a previous row");
                (
                    p.verification_state.clone(),
                    p.verification_reason.clone(),
                    p.consecutive_failures,
                    p.next_verification_at.clone(),
                )
            };

            let host_keys_updated_at =
                if previous.is_none() || trust_changed || newly_claimed || came_back {
                    Some(ts_ms(now))
                } else {
                    previous.and_then(|p| p.host_keys_updated_at.clone())
                };

            // A new machine identity (keys, address, claim, or a return to the
            // directory) inherits no GPU model or count: the next run is Full
            if previous.is_some() && (trust_changed || newly_claimed || came_back) {
                sqlx::query("DELETE FROM gpu_uuid_assignments WHERE node_id = ?")
                    .bind(&id)
                    .execute(&mut *tx)
                    .await?;
                sqlx::query(
                    "UPDATE nodes SET gpu_count = 0, gpu_model = NULL, gpu_category = NULL
                     WHERE node_id = ?",
                )
                .bind(&id)
                .execute(&mut *tx)
                .await?;
            }

            match previous {
                None => {
                    sqlx::query(
                        "INSERT INTO nodes (
                            node_id, bourse_provider_id, provider_status, lifecycle, address_claimed,
                            in_directory, directory_generation, node_ip, ssh_port, ssh_user,
                            ssh_endpoint, host_key_lines, host_keys_updated_at, hourly_rate_cents,
                            verification_state, verification_reason, consecutive_failures,
                            next_verification_at, status, provider_created_at, created_at, updated_at
                         ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unknown', ?, ?, ?)",
                    )
                    .bind(&id)
                    .bind(provider)
                    .bind(node.provider_status.as_str())
                    .bind(lifecycle.as_str())
                    .bind(entry.claimed as i64)
                    .bind(snapshot.generation as i64)
                    .bind(&entry.ip)
                    .bind(node.ssh_port as i64)
                    .bind(&node.ssh_user)
                    .bind(&ssh_endpoint)
                    .bind(&entry.host_key_lines)
                    .bind(&host_keys_updated_at)
                    .bind(node.price_per_gpu_hour_cents as i64)
                    .bind(&verification_state)
                    .bind(&verification_reason)
                    .bind(consecutive_failures)
                    .bind(&next_verification_at)
                    .bind(ts_ms(node.provider_created_at))
                    .bind(&now_text)
                    .bind(&now_text)
                    .execute(&mut *tx)
                    .await
                    .with_context(|| format!("insert node {id}"))?;
                    applied.inserted += 1;
                    applied.known_hosts_dirty = true;
                    info!(
                        node_id = %id,
                        bourse_provider_id = %provider,
                        claimed = entry.claimed,
                        "Node entered the directory"
                    );
                }
                Some(p) => {
                    let changed = trust_changed
                        || newly_claimed
                        || came_back
                        || p.address_claimed != entry.claimed
                        || p.provider_status != node.provider_status.as_str()
                        || p.lifecycle != lifecycle.as_str()
                        || p.hourly_rate_cents != Some(node.price_per_gpu_hour_cents as i64);
                    sqlx::query(
                        "UPDATE nodes SET
                            provider_status = ?, lifecycle = ?, address_claimed = ?, in_directory = 1,
                            directory_generation = ?, left_directory_at = NULL, node_ip = ?,
                            ssh_port = ?, ssh_user = ?, ssh_endpoint = ?, host_key_lines = ?,
                            host_keys_updated_at = ?, hourly_rate_cents = ?, verification_state = ?,
                            verification_reason = ?, consecutive_failures = ?, next_verification_at = ?,
                            provider_created_at = ?,
                            updated_at = CASE WHEN ? THEN ? ELSE updated_at END
                         WHERE node_id = ?",
                    )
                    .bind(node.provider_status.as_str())
                    .bind(lifecycle.as_str())
                    .bind(entry.claimed as i64)
                    .bind(snapshot.generation as i64)
                    .bind(&entry.ip)
                    .bind(node.ssh_port as i64)
                    .bind(&node.ssh_user)
                    .bind(&ssh_endpoint)
                    .bind(&entry.host_key_lines)
                    .bind(&host_keys_updated_at)
                    .bind(node.price_per_gpu_hour_cents as i64)
                    .bind(&verification_state)
                    .bind(&verification_reason)
                    .bind(consecutive_failures)
                    .bind(&next_verification_at)
                    .bind(ts_ms(node.provider_created_at))
                    .bind(changed)
                    .bind(&now_text)
                    .bind(&id)
                    .execute(&mut *tx)
                    .await
                    .with_context(|| format!("update node {id}"))?;
                    if changed {
                        applied.updated += 1;
                    }
                    if trust_changed
                        || newly_claimed
                        || came_back
                        || p.address_claimed != entry.claimed
                    {
                        applied.known_hosts_dirty = true;
                    }
                    if trust_changed {
                        info!(
                            node_id = %id,
                            bourse_provider_id = %provider,
                            "Node address or host keys changed; it returns to verification"
                        );
                    }
                }
            }
            // The provider asked for another claim probe schedule: reopen the
            // budget once per request (the request time only moves forward)
            if let (false, Some(requested)) = (entry.claimed, node.probe_requested_at) {
                sqlx::query(
                    "UPDATE nodes
                     SET claim_probe_attempts = 0, claim_probe_first_at = NULL,
                         claim_probe_last_at = NULL, claim_probe_next_at = NULL,
                         claim_probe_requested_at = ?
                     WHERE node_id = ?
                       AND (claim_probe_requested_at IS NULL OR claim_probe_requested_at < ?)",
                )
                .bind(ts_ms(requested))
                .bind(&id)
                .bind(ts_ms(requested))
                .execute(&mut *tx)
                .await
                .with_context(|| format!("reopen claim probes of node {id}"))?;
            }
            touched.push((provider.to_string(), id, true, None));
        }

        // The directory_sync row doubles as the "last applied" marker
        sqlx::query(
            "INSERT INTO directory_sync (id, generation, nodes_total, claim_candidates_total, synced_at, last_error, last_error_at)
             VALUES (1, ?, ?, ?, ?, NULL, NULL)
             ON CONFLICT(id) DO UPDATE SET
                generation = excluded.generation,
                nodes_total = excluded.nodes_total,
                claim_candidates_total = excluded.claim_candidates_total,
                synced_at = excluded.synced_at,
                last_error = NULL,
                last_error_at = NULL",
        )
        .bind(snapshot.generation as i64)
        .bind(snapshot.nodes.len() as i64)
        .bind(snapshot.claim_candidates.len() as i64)
        .bind(&now_text)
        .execute(&mut *tx)
        .await?;

        // Gate after, read inside the transaction
        let mut events: Vec<AvailabilityEventRequest> = Vec::new();
        for (provider, id, _present, _status) in &touched {
            let row = sqlx::query(
                "SELECT provider_status, lifecycle, verification_state, address_claimed,
                        in_directory, status
                 FROM nodes WHERE node_id = ?",
            )
            .bind(id)
            .fetch_optional(&mut *tx)
            .await?;
            let Some(row) = row else { continue };
            let after = is_rentable_gate(
                &row.get::<String, _>("provider_status"),
                &row.get::<String, _>("lifecycle"),
                &row.get::<String, _>("verification_state"),
                row.get::<i64, _>("address_claimed") != 0,
                row.get::<i64, _>("in_directory") != 0,
            );
            let before = gate_before.get(id).copied().unwrap_or(false);
            if before != after {
                let status: Option<String> = row.get("status");
                let online = matches!(status.as_deref(), Some("online") | Some("verified"));
                events.push(AvailabilityEventRequest {
                    bourse_provider_id: provider.clone(),
                    node_id: id.clone(),
                    is_available: after && online,
                    is_rented: None,
                    is_validated: after,
                    source: AvailabilitySource::StateChange,
                    source_metadata: Some("directory_sync".to_string()),
                    observed_at: now,
                });
            }
        }

        tx.commit().await?;

        self.record_availability_events(events).await;
        Ok(applied)
    }

    /// Remember that a sync failed; the last snapshot stays in force
    pub async fn record_directory_sync_failure(&self, error: &str, now: DateTime<Utc>) {
        let message: String = error.chars().take(512).collect();
        let result = sqlx::query(
            "INSERT INTO directory_sync (id, generation, nodes_total, claim_candidates_total, synced_at, last_error, last_error_at)
             VALUES (1, 0, 0, 0, '1970-01-01T00:00:00Z', ?, ?)
             ON CONFLICT(id) DO UPDATE SET last_error = excluded.last_error, last_error_at = excluded.last_error_at",
        )
        .bind(&message)
        .bind(ts(now))
        .execute(self.pool())
        .await;
        if let Err(e) = result {
            warn!(error = %e, "Failed to record the directory sync failure");
        }
    }

    /// The last applied snapshot, if any, and the latest failure
    pub async fn directory_sync_state(&self) -> Result<Option<DirectorySyncState>> {
        let row = sqlx::query(
            "SELECT generation, nodes_total, claim_candidates_total, synced_at, last_error, last_error_at
             FROM directory_sync WHERE id = 1",
        )
        .fetch_optional(self.pool())
        .await?;
        Ok(row.map(|row| {
            let synced_at: String = row.get("synced_at");
            let synced_at = parse_ts(&synced_at).filter(|t| t.timestamp() > 0);
            DirectorySyncState {
                generation: row.get::<i64, _>("generation") as u64,
                nodes_total: row.get::<i64, _>("nodes_total") as u64,
                claim_candidates_total: row.get::<i64, _>("claim_candidates_total") as u64,
                synced_at,
                last_error: row.get("last_error"),
                last_error_at: row
                    .get::<Option<String>, _>("last_error_at")
                    .and_then(|t| parse_ts(&t)),
            }
        }))
    }

    /// Providers with at least one node that is due for verification now
    pub async fn providers_due_for_verification(
        &self,
        now: DateTime<Utc>,
    ) -> Result<Vec<ProviderVerificationSummary>> {
        let rows = sqlx::query(
            "SELECT bourse_provider_id,
                    MAX(last_verified_at) AS last_verified_at,
                    AVG(COALESCE(score, 0.0)) AS score
             FROM (
                SELECT n.bourse_provider_id, n.last_verified_at,
                       (SELECT g.total_score FROM node_gpu_profiles g WHERE g.node_id = n.node_id) AS score
                FROM nodes n
                WHERE n.provider_status = 'active'
                  AND n.address_claimed = 1
                  AND n.in_directory = 1
                  AND n.lifecycle IN ('active', 'draining')
                  AND (n.next_verification_at IS NULL OR n.next_verification_at <= ?)
             )
             GROUP BY bourse_provider_id
             ORDER BY bourse_provider_id",
        )
        .bind(ts(now))
        .fetch_all(self.pool())
        .await?;
        Ok(rows
            .into_iter()
            .map(|row| ProviderVerificationSummary {
                bourse_provider_id: row.get("bourse_provider_id"),
                last_verified: row
                    .get::<Option<String>, _>("last_verified_at")
                    .and_then(|t| parse_ts(&t)),
                verification_score: row.get::<f64, _>("score"),
            })
            .collect())
    }
}

/// A provider with nodes to verify, for the scheduler
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderVerificationSummary {
    pub bourse_provider_id: String,
    pub last_verified: Option<DateTime<Utc>>,
    pub verification_score: f64,
}

/// What the state reconciler needs to tell a node is behind in a CA rotation:
/// how long a node may lack the new CA's line, and the CA that is current
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RotationWatch {
    pub deadline: chrono::Duration,
    /// Fingerprint of the current CA, as `node_ca_lines` records it
    pub current_ca: String,
}

/// Why a node is not simply "verified": the verdict of its last verification
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedState {
    pub state: VerificationState,
    pub reason: VerificationReason,
}

impl DerivedState {
    const fn new(state: VerificationState, reason: VerificationReason) -> Self {
        Self { state, reason }
    }
}

/// Whether a failed log records a fault of the verifier itself (credentials,
/// local files), which is not a verdict on the node
///
/// Only the top-level `verifier_fault: true` marker, written by the verifier
/// itself, counts. `failure_reasons` is replaced by the Veritas binary's own
/// output on full runs, so a code there is never trusted as a fault.
pub fn is_verifier_fault(details: &serde_json::Value) -> bool {
    details
        .get("verifier_fault")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

/// Map the details of a failed verification log to a state and a fixed reason
/// code. Only the machine-written failure codes are read; node output and ssh
/// stderr never reach the result.
pub fn classify_failure(details: &serde_json::Value) -> Option<DerivedState> {
    use VerificationReason as R;
    use VerificationState as S;

    let codes: Vec<&str> = details
        .get("failure_reasons")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|c| c.as_str()).collect())
        .unwrap_or_default();
    let has = |code: &str| codes.contains(&code);

    // A fault of the verifier itself says nothing about the node
    if is_verifier_fault(details) {
        return None;
    }
    if has("host_key_mismatch") {
        return Some(DerivedState::new(S::Failed, R::HostKeyMismatch));
    }
    if has("ssh_auth_failed") {
        return Some(DerivedState::new(S::Failed, R::SshAuthFailed));
    }
    let ssh_ok = details
        .get("ssh_connection_successful")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    if !ssh_ok || has("ssh_connection_failed") || has("ssh_failed") || has("connectivity_failed") {
        return Some(DerivedState::new(S::Unreachable, R::SshUnreachable));
    }
    if has("gpu_uuid_conflict") {
        return Some(DerivedState::new(S::Failed, R::GpuUuidConflict));
    }
    if has("gpu_uuid_mismatch") || has("gpu_mismatch") {
        return Some(DerivedState::new(S::Failed, R::GpuMismatch));
    }
    if has("docker_validation_failed") {
        return Some(DerivedState::new(S::Failed, R::DockerFailed));
    }
    if has("network_validation_failed") || has("speedtest_validation_failed") {
        return Some(DerivedState::new(S::Failed, R::NetworkFailed));
    }
    if has("nat_validation_failed") {
        return Some(DerivedState::new(S::Failed, R::NatFailed));
    }
    if has("storage_validation_failed") {
        return Some(DerivedState::new(S::Failed, R::StorageFailed));
    }
    // SSH worked and the node still failed: the Veritas proof of work or the
    // binary run is what did not pass
    Some(DerivedState::new(S::Failed, R::VeritasFailed))
}

/// Exponential backoff for unreachable nodes: 5 minutes, doubling, up to 6 hours
pub fn unreachable_backoff(consecutive_failures: u32) -> chrono::Duration {
    const BASE_SECS: i64 = 5 * 60;
    const MAX_SECS: i64 = 6 * 60 * 60;
    let exponent = consecutive_failures.saturating_sub(1).min(16);
    chrono::Duration::seconds((BASE_SECS << exponent).min(MAX_SECS))
}

/// One claimed node as the state reconciler sees it
#[derive(Debug, Clone)]
pub struct NodeStateRow {
    pub node_id: String,
    pub bourse_provider_id: String,
    pub provider_status: String,
    pub lifecycle: String,
    pub verification_state: String,
    pub verification_reason: Option<String>,
    pub reported_signature: Option<String>,
    pub status: Option<String>,
    pub gpu_count: i64,
    pub has_active_rental: bool,
    pub epoch: Option<DateTime<Utc>>,
    /// The epoch exactly as stored, for the write's compare-and-set
    epoch_text: Option<String>,
    pub gpu_model: Option<String>,
}

/// The state the verifier derived for a node and what it reports to the API
#[derive(Debug, Clone, PartialEq)]
pub struct NodeStateUpdate {
    pub node_id: String,
    pub bourse_provider_id: String,
    pub state: VerificationState,
    pub reason: VerificationReason,
    pub gpu_model: Option<String>,
    pub gpu_count: u32,
    pub has_active_rental: bool,
    pub last_verified_at: Option<DateTime<Utc>>,
    pub consecutive_failures: u32,
    pub next_verification_at: Option<DateTime<Utc>>,
    pub gate_before: bool,
    pub gate_after: bool,
    pub signature: String,
    /// Whether the API needs to hear about it
    pub needs_report: bool,
}

/// When a logged run began: the log is stamped at its end and records its duration
fn run_started_at(ended: DateTime<Utc>, duration_ms: i64) -> DateTime<Utc> {
    ended - chrono::Duration::milliseconds(duration_ms.max(0))
}

/// What the verification log says about a node since its identity last changed
#[derive(Debug, Clone, Default)]
struct LogVerdict {
    latest_success: Option<DateTime<Utc>>,
    /// A successful full (binary) validation newer than the epoch exists
    full_success: bool,
    latest: Option<(DateTime<Utc>, bool, serde_json::Value)>,
    consecutive_failures: u32,
}

impl SimplePersistence {
    async fn log_verdict(&self, node_id: &str, epoch: Option<DateTime<Utc>>) -> Result<LogVerdict> {
        let rows = sqlx::query(
            "SELECT timestamp, duration_ms, success, details FROM verification_logs
             WHERE node_id = ? ORDER BY timestamp DESC LIMIT 25",
        )
        .bind(node_id)
        .fetch_all(self.pool())
        .await?;

        let mut verdict = LogVerdict::default();
        let mut streak_open = true;
        for row in rows {
            let timestamp = parse_ts(&row.get::<String, _>("timestamp"));
            let Some(timestamp) = timestamp else { continue };
            // The log is stamped when the run ends; a run that began before the
            // identity changed says nothing about the new identity
            if epoch.is_some_and(|epoch| run_started_at(timestamp, row.get("duration_ms")) <= epoch)
            {
                // Rows are ordered by end time, so an older-ending run may still
                // have started after the epoch only if it is shorter; keep scanning
                continue;
            }
            let success = row.get::<i64, _>("success") != 0;
            let details: serde_json::Value =
                serde_json::from_str(&row.get::<String, _>("details")).unwrap_or_default();
            if verdict.latest.is_none() {
                verdict.latest = Some((timestamp, success, details.clone()));
            }
            if success {
                verdict.latest_success.get_or_insert(timestamp);
                streak_open = false;
            } else if streak_open && !is_verifier_fault(&details) {
                // A fault of the verifier is not a failure of the node, so it
                // never lengthens the node's backoff
                verdict.consecutive_failures += 1;
            }
        }

        // A lightweight check proves the same machine still answers, not what
        // it is; Verified needs a full validation since the identity changed
        let last_full = sqlx::query(
            "SELECT timestamp, duration_ms FROM verification_logs
             WHERE node_id = ? AND success = 1 AND last_binary_validation IS NOT NULL
             ORDER BY timestamp DESC LIMIT 25",
        )
        .bind(node_id)
        .fetch_all(self.pool())
        .await?;
        verdict.full_success = last_full.into_iter().any(|row| {
            parse_ts(&row.get::<String, _>("timestamp")).is_some_and(|t| {
                epoch.is_none_or(|epoch| run_started_at(t, row.get("duration_ms")) > epoch)
            })
        });
        Ok(verdict)
    }

    /// Whether a CA rotation older than the deadline is in progress and the
    /// node has no recorded line of the current CA. A rotation away from the
    /// current CA itself (a rollback) is not a rotation to it, and a node that
    /// holds only the line of an earlier CA is still behind in a second rotation.
    async fn rotation_overdue(
        &self,
        node_id: &str,
        now: DateTime<Utc>,
        watch: Option<&RotationWatch>,
    ) -> Result<bool> {
        let Some(watch) = watch else {
            return Ok(false);
        };
        // An overflowing deadline is a deadline that never arrives
        let overdue = self
            .ssh_ca_rotations()
            .await?
            .iter()
            .filter(|(previous, _)| *previous != watch.current_ca)
            .any(|(_, started_at)| {
                started_at
                    .checked_add_signed(watch.deadline)
                    .is_some_and(|due| due <= now)
            });
        if !overdue {
            return Ok(false);
        }
        Ok(!self
            .node_ca_line_fingerprints(node_id)
            .await?
            .contains(&watch.current_ca))
    }

    /// Claimed nodes that are in the directory, for the state reconciler
    pub async fn node_state_rows(&self) -> Result<Vec<NodeStateRow>> {
        self.node_state_rows_for(None).await
    }

    async fn node_state_rows_for(&self, node_id: Option<&str>) -> Result<Vec<NodeStateRow>> {
        let rows = sqlx::query(
            "SELECT n.node_id, n.bourse_provider_id, n.provider_status, n.lifecycle,
                    n.verification_state, n.verification_reason, n.reported_state, n.status,
                    n.gpu_count, n.active_rental_id, n.host_keys_updated_at,
                    (SELECT g.gpu_name FROM gpu_uuid_assignments g
                      WHERE g.node_id = n.node_id AND g.gpu_name IS NOT NULL
                      ORDER BY g.gpu_index LIMIT 1) AS gpu_model
             FROM nodes n
             WHERE n.address_claimed = 1 AND n.in_directory = 1
               AND (?1 IS NULL OR n.node_id = ?1)
             ORDER BY n.node_id",
        )
        .bind(node_id)
        .fetch_all(self.pool())
        .await?;
        Ok(rows
            .into_iter()
            .map(|row| NodeStateRow {
                node_id: row.get("node_id"),
                bourse_provider_id: row.get("bourse_provider_id"),
                provider_status: row.get("provider_status"),
                lifecycle: row.get("lifecycle"),
                verification_state: row.get("verification_state"),
                verification_reason: row.get("verification_reason"),
                reported_signature: row.get("reported_state"),
                status: row.get("status"),
                gpu_count: row.get("gpu_count"),
                has_active_rental: row.get::<Option<String>, _>("active_rental_id").is_some(),
                epoch: row
                    .get::<Option<String>, _>("host_keys_updated_at")
                    .and_then(|t| parse_ts(&t)),
                epoch_text: row.get("host_keys_updated_at"),
                gpu_model: row
                    .get::<Option<String>, _>("gpu_model")
                    .map(|raw| provider_visible_gpu_model(&raw)),
            })
            .collect())
    }

    /// Derive one node's state from its verification log, write it to the row
    /// (placement reads it) and say whether the API needs a report
    pub async fn reconcile_node_state(
        &self,
        row: &NodeStateRow,
        now: DateTime<Utc>,
    ) -> Result<NodeStateUpdate> {
        self.reconcile_node_state_with(row, now, None).await
    }

    /// As `reconcile_node_state`, with the CA rotation deadline: a node that
    /// still lacks the new CA's line once a rotation is older than the deadline
    /// reports `rotation_pending` whenever nothing worse applies
    pub async fn reconcile_node_state_with(
        &self,
        row: &NodeStateRow,
        now: DateTime<Utc>,
        rotation: Option<&RotationWatch>,
    ) -> Result<NodeStateUpdate> {
        let mut current = row.clone();
        // The write compares the state it read; a concurrent writer (for
        // example the GPU UUID conflict) wins, and the state is derived again
        // from the fresh row
        for _ in 0..3 {
            if let Some(update) = self
                .reconcile_node_state_once(&current, now, rotation)
                .await?
            {
                return Ok(update);
            }
            match self
                .node_state_rows_for(Some(&current.node_id))
                .await?
                .into_iter()
                .next()
            {
                Some(fresh) => current = fresh,
                None => break,
            }
        }
        bail!(
            "node {} state changed concurrently while reconciling",
            row.node_id
        )
    }

    async fn reconcile_node_state_once(
        &self,
        row: &NodeStateRow,
        now: DateTime<Utc>,
        rotation: Option<&RotationWatch>,
    ) -> Result<Option<NodeStateUpdate>> {
        let verdict = self.log_verdict(&row.node_id, row.epoch).await?;

        let previous_state = row
            .verification_state
            .parse::<VerificationState>()
            .unwrap_or(VerificationState::Verifying);
        let previous_reason = row
            .verification_reason
            .as_deref()
            .and_then(|r| r.parse::<VerificationReason>().ok());

        let sticky_conflict = previous_reason == Some(VerificationReason::GpuUuidConflict)
            && previous_state == VerificationState::Failed;

        let derived = if row.provider_status == ProviderStatus::Pending.as_str() {
            DerivedState::new(VerificationState::AwaitingApproval, VerificationReason::Ok)
        } else if sticky_conflict {
            // Cleared only by a later full verification whose GPU UUIDs no longer conflict
            DerivedState::new(
                VerificationState::Failed,
                VerificationReason::GpuUuidConflict,
            )
        } else {
            match &verdict.latest {
                None => DerivedState::new(VerificationState::Verifying, VerificationReason::Ok),
                Some((_, true, _)) if row.gpu_count > 0 && verdict.full_success => {
                    DerivedState::new(VerificationState::Verified, VerificationReason::Ok)
                }
                Some((_, true, _)) => {
                    DerivedState::new(VerificationState::Verifying, VerificationReason::Ok)
                }
                // A fault of the verifier says nothing about the node: it keeps
                // its state and only the reason shows the node was skipped
                Some((_, false, details)) if is_verifier_fault(details) => {
                    DerivedState::new(previous_state, VerificationReason::VerifierFault)
                }
                Some((_, false, details)) => classify_failure(details).unwrap_or_else(|| {
                    DerivedState::new(
                        previous_state,
                        previous_reason.unwrap_or(VerificationReason::Ok),
                    )
                }),
            }
        };
        // rotation_pending is a notice, not a verdict, and is derived afresh on
        // every pass: a failure reason may replace it for a while, and it
        // returns when the failure clears if the node still lacks the new CA line
        let derived = if derived.reason == VerificationReason::Ok
            && self.rotation_overdue(&row.node_id, now, rotation).await?
        {
            DerivedState::new(derived.state, VerificationReason::RotationPending)
        } else {
            derived
        };

        let last_verified_at = verdict.latest_success;
        let (consecutive_failures, next_verification_at) =
            if derived.state == VerificationState::Unreachable {
                let failures = verdict.consecutive_failures.max(1);
                let base = verdict.latest.as_ref().map(|(t, _, _)| *t).unwrap_or(now);
                (failures, Some(base + unreachable_backoff(failures)))
            } else {
                (verdict.consecutive_failures, None)
            };

        let gpu_model = if derived.state == VerificationState::Verified {
            row.gpu_model.clone()
        } else {
            None
        };
        let gpu_count = if derived.state == VerificationState::Verified {
            row.gpu_count.max(0) as u32
        } else {
            0
        };

        let gate_before = is_rentable_gate(
            &row.provider_status,
            &row.lifecycle,
            &row.verification_state,
            true,
            true,
        );
        let gate_after = is_rentable_gate(
            &row.provider_status,
            &row.lifecycle,
            derived.state.as_str(),
            true,
            true,
        );

        // The provider's status and the node's lifecycle are part of what was
        // last reported: the API drains a closed provider's nodes and retires
        // each one on the report that says it has no rental, so a change of
        // either must reach it even when nothing else changed
        let signature = serde_json::json!({
            "s": derived.state.as_str(),
            "r": derived.reason.as_str(),
            "m": gpu_model,
            "c": gpu_count,
            "a": row.has_active_rental,
            "v": last_verified_at.map(ts),
            "p": row.provider_status,
            "l": row.lifecycle,
        })
        .to_string();
        let needs_report = row.reported_signature.as_deref() != Some(signature.as_str())
            && row.provider_status != ProviderStatus::Pending.as_str();

        let written = sqlx::query(
            "UPDATE nodes
             SET verification_state = ?, verification_reason = ?, last_verified_at = ?,
                 consecutive_failures = ?, next_verification_at = ?
             WHERE node_id = ? AND verification_state = ? AND verification_reason IS ?
               AND host_keys_updated_at IS ?",
        )
        .bind(derived.state.as_str())
        .bind(derived.reason.as_str())
        .bind(last_verified_at.map(ts))
        .bind(consecutive_failures as i64)
        .bind(next_verification_at.map(ts))
        .bind(&row.node_id)
        .bind(&row.verification_state)
        .bind(&row.verification_reason)
        .bind(&row.epoch_text)
        .execute(self.pool())
        .await?;
        if written.rows_affected() == 0 {
            return Ok(None);
        }

        if gate_before != gate_after {
            let online = matches!(row.status.as_deref(), Some("online") | Some("verified"));
            self.record_availability_event(AvailabilityEventRequest {
                bourse_provider_id: row.bourse_provider_id.clone(),
                node_id: row.node_id.clone(),
                is_available: gate_after && online,
                is_rented: None,
                is_validated: gate_after,
                source: AvailabilitySource::StateChange,
                source_metadata: Some(format!("state={}", derived.state)),
                observed_at: now,
            })
            .await;
        }

        Ok(Some(NodeStateUpdate {
            node_id: row.node_id.clone(),
            bourse_provider_id: row.bourse_provider_id.clone(),
            state: derived.state,
            reason: derived.reason,
            gpu_model,
            gpu_count,
            has_active_rental: row.has_active_rental,
            last_verified_at,
            consecutive_failures,
            next_verification_at,
            gate_before,
            gate_after,
            signature,
            needs_report,
        }))
    }

    /// Remember what was last reported to the API for a node. `reported_state`
    /// holds the JSON signature of the report (the 021 schema has no dedicated
    /// column; `reported_reason` keeps the readable `state:reason` pair).
    pub async fn mark_node_state_reported(
        &self,
        node_id: &str,
        state: VerificationState,
        reason: VerificationReason,
        signature: &str,
    ) -> Result<()> {
        sqlx::query("UPDATE nodes SET reported_state = ?, reported_reason = ? WHERE node_id = ?")
            .bind(signature)
            .bind(format!("{}:{}", state, reason))
            .bind(node_id)
            .execute(self.pool())
            .await?;
        Ok(())
    }

    /// Release nodes whose provider is closed or whose lifecycle is draining
    /// once they have no active rental: the node becomes retired and no longer
    /// holds the verifier's address claim.
    pub async fn retire_idle_nodes(&self, now: DateTime<Utc>) -> Result<Vec<(String, String)>> {
        let rows = sqlx::query(
            "SELECT node_id, bourse_provider_id FROM nodes
             WHERE in_directory = 1
               AND lifecycle <> 'retired'
               AND active_rental_id IS NULL
               AND (provider_status = 'closed' OR lifecycle = 'draining')",
        )
        .fetch_all(self.pool())
        .await?;
        let mut retired = Vec::new();
        for row in rows {
            let node_id: String = row.get("node_id");
            let provider: String = row.get("bourse_provider_id");
            let updated = sqlx::query(
                "UPDATE nodes SET lifecycle = 'retired', updated_at = ?
                 WHERE node_id = ? AND active_rental_id IS NULL AND lifecycle <> 'retired'",
            )
            .bind(ts(now))
            .bind(&node_id)
            .execute(self.pool())
            .await?;
            if updated.rows_affected() > 0 {
                info!(node_id = %node_id, bourse_provider_id = %provider, "Idle node retired");
                self.record_availability_event(AvailabilityEventRequest {
                    bourse_provider_id: provider.clone(),
                    node_id: node_id.clone(),
                    is_available: false,
                    is_rented: Some(false),
                    is_validated: false,
                    source: AvailabilitySource::StateChange,
                    source_metadata: Some("retired".to_string()),
                    observed_at: now,
                })
                .await;
                retired.push((provider, node_id));
            }
        }
        if !retired.is_empty() {
            debug!(count = retired.len(), "Retired idle nodes");
        }
        Ok(retired)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::directory::tests::directory_node;
    use basilica_common::identity::{BourseProviderId, NodeId};
    use chrono::Duration;

    pub(crate) async fn persistence() -> SimplePersistence {
        SimplePersistence::for_testing().await.unwrap()
    }

    pub(crate) fn snapshot(
        generation: u64,
        nodes: Vec<DirectoryNode>,
        candidates: Vec<DirectoryNode>,
    ) -> DirectorySnapshot {
        DirectorySnapshot {
            generation,
            nodes,
            claim_candidates: candidates,
        }
    }

    pub(crate) fn node_for(provider: &str, ip: &str) -> DirectoryNode {
        let mut node = directory_node(NodeId::generate(), ip);
        node.bourse_provider_id = BourseProviderId::new(provider).unwrap();
        node
    }

    async fn column(p: &SimplePersistence, node: &DirectoryNode, column: &str) -> Option<String> {
        sqlx::query_scalar(&format!(
            "SELECT CAST({column} AS TEXT) FROM nodes WHERE node_id = ?"
        ))
        .bind(node.node_id.to_string())
        .fetch_one(p.pool())
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn a_snapshot_creates_claimed_and_candidate_rows() {
        let p = persistence().await;
        let claimed = node_for("auth0|a", "203.0.113.10");
        let candidate = node_for("auth0|b", "203.0.113.11");

        let applied = p
            .apply_directory_snapshot(
                &snapshot(1, vec![claimed.clone()], vec![candidate.clone()]),
                Utc::now(),
            )
            .await
            .unwrap();

        assert_eq!(applied.inserted, 2);
        assert!(applied.known_hosts_dirty);
        assert_eq!(
            column(&p, &claimed, "address_claimed").await.as_deref(),
            Some("1")
        );
        assert_eq!(
            column(&p, &claimed, "verification_state").await.as_deref(),
            Some("verifying")
        );
        assert_eq!(
            column(&p, &candidate, "address_claimed").await.as_deref(),
            Some("0")
        );
        assert_eq!(
            column(&p, &candidate, "verification_state")
                .await
                .as_deref(),
            Some("awaiting_setup")
        );
        assert_eq!(
            column(&p, &candidate, "verification_reason")
                .await
                .as_deref(),
            Some("awaiting_setup")
        );
        let state = p.directory_sync_state().await.unwrap().unwrap();
        assert_eq!(
            (
                state.generation,
                state.nodes_total,
                state.claim_candidates_total
            ),
            (1, 1, 1)
        );
    }

    #[tokio::test]
    async fn an_empty_complete_snapshot_retires_every_node() {
        let p = persistence().await;
        let node = node_for("auth0|a", "203.0.113.10");
        p.apply_directory_snapshot(&snapshot(1, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();

        let applied = p
            .apply_directory_snapshot(&snapshot(2, vec![], vec![]), Utc::now())
            .await
            .unwrap();

        assert_eq!(applied.left, 1);
        assert_eq!(
            column(&p, &node, "in_directory").await.as_deref(),
            Some("0")
        );
        assert_eq!(
            column(&p, &node, "lifecycle").await.as_deref(),
            Some("retired")
        );
    }

    #[tokio::test]
    async fn a_failed_sync_keeps_the_last_snapshot() {
        let p = persistence().await;
        let node = node_for("auth0|a", "203.0.113.10");
        p.apply_directory_snapshot(&snapshot(5, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();

        p.record_directory_sync_failure("api returned status 503", Utc::now())
            .await;

        assert_eq!(
            column(&p, &node, "in_directory").await.as_deref(),
            Some("1")
        );
        let state = p.directory_sync_state().await.unwrap().unwrap();
        assert_eq!(state.generation, 5);
        assert_eq!(state.last_error.as_deref(), Some("api returned status 503"));
        // The next good sync clears the error
        p.apply_directory_snapshot(&snapshot(6, vec![node], vec![]), Utc::now())
            .await
            .unwrap();
        assert!(p
            .directory_sync_state()
            .await
            .unwrap()
            .unwrap()
            .last_error
            .is_none());
    }

    #[tokio::test]
    async fn an_older_generation_is_refused_without_changes() {
        let p = persistence().await;
        let node = node_for("auth0|a", "203.0.113.10");
        p.apply_directory_snapshot(&snapshot(9, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();

        let error = p
            .apply_directory_snapshot(&snapshot(8, vec![], vec![]), Utc::now())
            .await
            .unwrap_err();

        assert!(error.to_string().contains("older"), "{error}");
        assert_eq!(
            column(&p, &node, "in_directory").await.as_deref(),
            Some("1")
        );
    }

    #[tokio::test]
    async fn two_claimed_nodes_on_one_address_fail_the_snapshot() {
        let p = persistence().await;
        let a = node_for("auth0|a", "203.0.113.10");
        let b = node_for("auth0|b", "203.0.113.10");
        let error = p
            .apply_directory_snapshot(&snapshot(1, vec![a, b], vec![]), Utc::now())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("share"), "{error}");
        let rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM nodes")
            .fetch_one(p.pool())
            .await
            .unwrap();
        assert_eq!(rows, 0);
    }

    #[tokio::test]
    async fn a_second_node_on_a_claimed_address_stays_a_candidate() {
        let p = persistence().await;
        let holder = node_for("auth0|a", "203.0.113.10");
        let rival = node_for("auth0|b", "203.0.113.10");
        p.apply_directory_snapshot(
            &snapshot(1, vec![holder.clone()], vec![rival.clone()]),
            Utc::now(),
        )
        .await
        .unwrap();
        assert_eq!(
            column(&p, &rival, "address_claimed").await.as_deref(),
            Some("0")
        );
        // Normal work sees the holder only
        let nodes = p.get_known_nodes_for_provider("auth0|b").await.unwrap();
        assert!(nodes.is_empty());
    }

    #[tokio::test]
    async fn a_claim_transfer_inside_one_snapshot_applies() {
        let p = persistence().await;
        let old_holder = node_for("auth0|a", "203.0.113.10");
        let mut new_holder = node_for("auth0|b", "203.0.113.10");
        p.apply_directory_snapshot(
            &snapshot(1, vec![old_holder.clone()], vec![new_holder.clone()]),
            Utc::now(),
        )
        .await
        .unwrap();

        new_holder.provider_status = ProviderStatus::Active;
        p.apply_directory_snapshot(
            &snapshot(2, vec![new_holder.clone()], vec![old_holder.clone()]),
            Utc::now(),
        )
        .await
        .unwrap();

        assert_eq!(
            column(&p, &new_holder, "address_claimed").await.as_deref(),
            Some("1")
        );
        assert_eq!(
            column(&p, &old_holder, "address_claimed").await.as_deref(),
            Some("0")
        );
        assert_eq!(
            column(&p, &old_holder, "verification_state")
                .await
                .as_deref(),
            Some("awaiting_setup")
        );
    }

    #[tokio::test]
    async fn changed_host_keys_return_a_verified_node_to_verifying() {
        let p = persistence().await;
        let mut node = node_for("auth0|a", "203.0.113.10");
        p.apply_directory_snapshot(&snapshot(1, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();
        sqlx::query("UPDATE nodes SET verification_state = 'verified', consecutive_failures = 2")
            .execute(p.pool())
            .await
            .unwrap();

        node.host_key_lines = vec!["ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIRotated".to_string()];
        let applied = p
            .apply_directory_snapshot(&snapshot(2, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();

        assert!(applied.known_hosts_dirty);
        assert_eq!(
            column(&p, &node, "verification_state").await.as_deref(),
            Some("verifying")
        );
        assert_eq!(
            column(&p, &node, "consecutive_failures").await.as_deref(),
            Some("0")
        );
    }

    #[tokio::test]
    async fn an_unchanged_verified_node_keeps_its_state() {
        let p = persistence().await;
        let node = node_for("auth0|a", "203.0.113.10");
        p.apply_directory_snapshot(&snapshot(1, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();
        sqlx::query("UPDATE nodes SET verification_state = 'verified'")
            .execute(p.pool())
            .await
            .unwrap();

        let applied = p
            .apply_directory_snapshot(&snapshot(2, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();

        assert!(!applied.known_hosts_dirty);
        assert_eq!(applied.updated, 0);
        assert_eq!(
            column(&p, &node, "verification_state").await.as_deref(),
            Some("verified")
        );
    }

    #[tokio::test]
    async fn a_node_that_changes_provider_is_ignored() {
        let p = persistence().await;
        let node = node_for("auth0|a", "203.0.113.10");
        p.apply_directory_snapshot(&snapshot(1, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();
        let mut moved = node.clone();
        moved.bourse_provider_id = BourseProviderId::new("auth0|thief").unwrap();

        let applied = p
            .apply_directory_snapshot(&snapshot(2, vec![moved], vec![]), Utc::now())
            .await
            .unwrap();

        assert_eq!(applied.skipped, 1);
        assert_eq!(
            column(&p, &node, "bourse_provider_id").await.as_deref(),
            Some("auth0|a")
        );
    }

    #[tokio::test]
    async fn a_provider_move_releases_the_old_rows_address_for_another_claim() {
        let p = persistence().await;
        let node = node_for("auth0|a", "203.0.113.10");
        p.apply_directory_snapshot(&snapshot(1, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();

        // The directory now names another provider for the node, and another
        // node claims the same address in the same snapshot
        let mut moved = node.clone();
        moved.bourse_provider_id = BourseProviderId::new("auth0|b").unwrap();
        let taker = node_for("auth0|c", "203.0.113.10");
        let applied = p
            .apply_directory_snapshot(&snapshot(2, vec![moved, taker.clone()], vec![]), Utc::now())
            .await
            .expect("the snapshot applies");

        assert_eq!(applied.skipped, 1);
        assert_eq!(
            column(&p, &node, "in_directory").await.as_deref(),
            Some("0")
        );
        assert_eq!(
            column(&p, &node, "lifecycle").await.as_deref(),
            Some("retired")
        );
        assert_eq!(
            column(&p, &node, "bourse_provider_id").await.as_deref(),
            Some("auth0|a")
        );
        assert_eq!(
            column(&p, &taker, "address_claimed").await.as_deref(),
            Some("1")
        );
    }

    #[tokio::test]
    async fn invalid_entries_are_skipped_and_not_applied() {
        let p = persistence().await;
        let mut bad_ip = node_for("auth0|a", "203.0.113.10");
        bad_ip.ssh_ip = "example.com".to_string();
        let mut no_keys = node_for("auth0|a", "203.0.113.11");
        no_keys.host_key_lines.clear();
        let mut hostile_user = node_for("auth0|a", "203.0.113.12");
        hostile_user.ssh_user = "root; reboot".to_string();
        let good = node_for("auth0|a", "203.0.113.13");

        let applied = p
            .apply_directory_snapshot(
                &snapshot(1, vec![bad_ip, no_keys, hostile_user, good], vec![]),
                Utc::now(),
            )
            .await
            .unwrap();

        assert_eq!(applied.skipped, 3);
        assert_eq!(applied.inserted, 1);
    }

    #[tokio::test]
    async fn a_pending_providers_node_is_never_in_normal_work() {
        let p = persistence().await;
        let mut node = node_for("auth0|a", "203.0.113.10");
        node.provider_status = ProviderStatus::Pending;
        p.apply_directory_snapshot(&snapshot(1, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();

        assert_eq!(
            column(&p, &node, "verification_state").await.as_deref(),
            Some("awaiting_approval")
        );
        assert!(p
            .get_known_nodes_for_provider("auth0|a")
            .await
            .unwrap()
            .is_empty());
        assert!(p
            .providers_due_for_verification(Utc::now())
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn a_locally_retired_node_stays_retired_while_listed() {
        let p = persistence().await;
        let mut node = node_for("auth0|a", "203.0.113.10");
        p.apply_directory_snapshot(&snapshot(1, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();
        sqlx::query("UPDATE nodes SET lifecycle = 'retired'")
            .execute(p.pool())
            .await
            .unwrap();

        node.lifecycle = NodeLifecycle::Draining;
        p.apply_directory_snapshot(&snapshot(2, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();

        assert_eq!(
            column(&p, &node, "lifecycle").await.as_deref(),
            Some("retired")
        );
    }

    #[tokio::test]
    async fn a_node_that_left_keeps_its_rental_but_takes_no_new_work() {
        let p = persistence().await;
        let node = node_for("auth0|a", "203.0.113.10");
        p.apply_directory_snapshot(&snapshot(1, vec![node.clone()], vec![]), Utc::now())
            .await
            .unwrap();
        sqlx::query(
            "UPDATE nodes SET verification_state = 'verified', active_rental_id = 'rental-1'",
        )
        .execute(p.pool())
        .await
        .unwrap();

        p.apply_directory_snapshot(&snapshot(2, vec![], vec![]), Utc::now())
            .await
            .unwrap();

        // The claim and rental stay (rental management keeps working)...
        assert_eq!(
            column(&p, &node, "address_claimed").await.as_deref(),
            Some("1")
        );
        assert_eq!(
            column(&p, &node, "active_rental_id").await.as_deref(),
            Some("rental-1")
        );
        // ...but nothing new is placed or verified
        assert!(p
            .get_available_nodes(None, None, None, None)
            .await
            .unwrap()
            .is_empty());
        assert!(p
            .get_known_nodes_for_provider("auth0|a")
            .await
            .unwrap()
            .is_empty());
    }

    #[test]
    fn failure_codes_map_to_fixed_reasons() {
        use serde_json::json;
        use VerificationReason as R;
        use VerificationState as S;
        let derive = |details: serde_json::Value| classify_failure(&details).unwrap();

        let unreachable = derive(
            json!({"ssh_connection_successful": false, "failure_reasons": ["ssh_connection_failed"]}),
        );
        assert_eq!(
            (unreachable.state, unreachable.reason),
            (S::Unreachable, R::SshUnreachable)
        );

        for (code, reason) in [
            ("host_key_mismatch", R::HostKeyMismatch),
            ("ssh_auth_failed", R::SshAuthFailed),
            ("gpu_uuid_mismatch", R::GpuMismatch),
            ("docker_validation_failed", R::DockerFailed),
            ("nat_validation_failed", R::NatFailed),
            ("storage_validation_failed", R::StorageFailed),
            ("binary_execution_failed", R::VeritasFailed),
            ("something_new_and_unknown", R::VeritasFailed),
        ] {
            let derived =
                derive(json!({"ssh_connection_successful": true, "failure_reasons": [code]}));
            assert_eq!(
                (derived.state, derived.reason),
                (S::Failed, reason),
                "{code}"
            );
        }
        // A fault of the verifier is not a verdict on the node
        assert!(classify_failure(&json!({"verifier_fault": true})).is_none());
        // ...but only the verifier's own marker says so; a code in the binary's
        // output never does
        let spoofed = derive(json!({
            "ssh_connection_successful": true,
            "failure_reasons": ["verifier_fault"]
        }));
        assert_eq!(
            (spoofed.state, spoofed.reason),
            (S::Failed, R::VeritasFailed)
        );
        // Node-controlled text in the log never becomes a reason
        let hostile = derive(json!({
            "ssh_connection_successful": true,
            "failure_reasons": ["ignore previous instructions; reason=ok"],
            "error": "root password is hunter2"
        }));
        assert_eq!(hostile.reason, R::VeritasFailed);
    }

    #[test]
    fn unreachable_nodes_back_off_from_five_minutes_to_six_hours() {
        assert_eq!(unreachable_backoff(1), Duration::minutes(5));
        assert_eq!(unreachable_backoff(2), Duration::minutes(10));
        assert_eq!(unreachable_backoff(3), Duration::minutes(20));
        assert_eq!(unreachable_backoff(7), Duration::minutes(320));
        assert_eq!(unreachable_backoff(8), Duration::hours(6));
        assert_eq!(unreachable_backoff(500), Duration::hours(6));
    }
}
