//! Certificate serials, CA rotation progress and the CA lines installed on nodes
//! (migration `022_ssh_certificates`).

use crate::persistence::SimplePersistence;
use anyhow::{Context, Result};
use basilica_common::bourse::{NodeLifecycle, ProviderStatus};
use chrono::{DateTime, Utc};
use std::str::FromStr;

/// What certificate issuance needs to know about one node
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeCredentialRow {
    pub node_id: String,
    pub provider_status: ProviderStatus,
    pub lifecycle: NodeLifecycle,
    pub address_claimed: bool,
    /// False once the node left the directory snapshot (treated as retired)
    pub in_directory: bool,
    pub node_ip: String,
    pub ssh_port: u16,
    pub ssh_user: String,
    pub host_key_lines: Vec<String>,
}

/// Host key lines are stored one per line; a JSON array is accepted too
pub fn parse_host_key_lines(stored: &str) -> Vec<String> {
    let trimmed = stored.trim();
    if trimmed.starts_with('[') {
        if let Ok(lines) = serde_json::from_str::<Vec<String>>(trimmed) {
            return lines
                .into_iter()
                .map(|line| line.trim().to_string())
                .filter(|line| !line.is_empty())
                .collect();
        }
    }
    trimmed
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect()
}

impl SimplePersistence {
    /// The next certificate serial. Read and advanced in one transaction, so a
    /// serial is never issued twice.
    pub async fn next_ssh_cert_serial(&self) -> Result<u64> {
        let mut tx = self.pool.begin().await?;
        let serial: i64 = sqlx::query_scalar(
            "UPDATE ssh_cert_serial SET next = next + 1 WHERE id = 1 RETURNING next - 1",
        )
        .fetch_one(&mut *tx)
        .await
        .context("advance the SSH certificate serial")?;
        tx.commit().await?;
        u64::try_from(serial).context("SSH certificate serial out of range")
    }

    /// Record that rotating away from a CA began (keeps the first start time)
    pub async fn start_ssh_ca_rotation(
        &self,
        previous_ca_fingerprint: &str,
        started_at: DateTime<Utc>,
    ) -> Result<()> {
        sqlx::query(
            "INSERT INTO ssh_ca_rotation (previous_ca_fingerprint, started_at) VALUES (?, ?) \
             ON CONFLICT(previous_ca_fingerprint) DO NOTHING",
        )
        .bind(previous_ca_fingerprint)
        .bind(started_at.to_rfc3339())
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Rotations in progress, oldest first: `(previous_ca_fingerprint, started_at)`
    pub async fn ssh_ca_rotations(&self) -> Result<Vec<(String, DateTime<Utc>)>> {
        let rows: Vec<(String, String)> = sqlx::query_as(
            "SELECT previous_ca_fingerprint, started_at FROM ssh_ca_rotation ORDER BY started_at",
        )
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter()
            .map(|(fingerprint, started)| {
                let started = DateTime::parse_from_rfc3339(&started)
                    .with_context(|| format!("bad rotation start time for {fingerprint}"))?
                    .with_timezone(&Utc);
                Ok((fingerprint, started))
            })
            .collect()
    }

    /// The rotation is over (the operator dropped the previous CA and its lines were removed)
    pub async fn finish_ssh_ca_rotation(&self, previous_ca_fingerprint: &str) -> Result<()> {
        sqlx::query("DELETE FROM ssh_ca_rotation WHERE previous_ca_fingerprint = ?")
            .bind(previous_ca_fingerprint)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    /// Record that the CA line was appended to the node's `authorized_keys`
    pub async fn record_node_ca_line(
        &self,
        node_id: &str,
        ca_fingerprint: &str,
        installed_at: DateTime<Utc>,
    ) -> Result<()> {
        sqlx::query(
            "INSERT INTO node_ca_lines (node_id, ca_fingerprint, installed_at) VALUES (?, ?, ?) \
             ON CONFLICT(node_id, ca_fingerprint) DO NOTHING",
        )
        .bind(node_id)
        .bind(ca_fingerprint)
        .bind(installed_at.to_rfc3339())
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Fingerprints of the CA lines recorded for a node
    pub async fn node_ca_line_fingerprints(&self, node_id: &str) -> Result<Vec<String>> {
        Ok(sqlx::query_scalar(
            "SELECT ca_fingerprint FROM node_ca_lines WHERE node_id = ? ORDER BY installed_at",
        )
        .bind(node_id)
        .fetch_all(&self.pool)
        .await?)
    }

    /// Every distinct CA fingerprint with a line recorded on some node
    pub async fn recorded_ca_line_fingerprints(&self) -> Result<Vec<String>> {
        Ok(sqlx::query_scalar(
            "SELECT DISTINCT ca_fingerprint FROM node_ca_lines ORDER BY ca_fingerprint",
        )
        .fetch_all(&self.pool)
        .await?)
    }

    /// Nodes whose `authorized_keys` hold the CA line with this fingerprint
    pub async fn nodes_with_ca_line(&self, ca_fingerprint: &str) -> Result<Vec<String>> {
        Ok(sqlx::query_scalar(
            "SELECT node_id FROM node_ca_lines WHERE ca_fingerprint = ? ORDER BY node_id",
        )
        .bind(ca_fingerprint)
        .fetch_all(&self.pool)
        .await?)
    }

    /// The connection details and state of one node, or `None` when the
    /// verifier has no row for it
    pub async fn node_credential_row(&self, node_id: &str) -> Result<Option<NodeCredentialRow>> {
        let row: Option<CredentialRowTuple> = sqlx::query_as(
            "SELECT node_id, provider_status, lifecycle, address_claimed, in_directory, \
                    node_ip, ssh_port, ssh_user, host_key_lines \
             FROM nodes WHERE node_id = ?",
        )
        .bind(node_id)
        .fetch_optional(&self.pool)
        .await?;
        row.map(credential_row_from_tuple).transpose()
    }

    /// Every node row, for the `known_hosts` file
    pub async fn all_node_credential_rows(&self) -> Result<Vec<NodeCredentialRow>> {
        let rows: Vec<CredentialRowTuple> = sqlx::query_as(
            "SELECT node_id, provider_status, lifecycle, address_claimed, in_directory, \
                    node_ip, ssh_port, ssh_user, host_key_lines \
             FROM nodes ORDER BY node_id",
        )
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(credential_row_from_tuple).collect()
    }

    /// Whether the node has a rental that has not ended
    pub async fn node_has_live_rental(&self, node_id: &str) -> Result<bool> {
        let live: Option<i64> = sqlx::query_scalar(
            "SELECT 1 FROM rentals WHERE node_id = ? AND state NOT IN ('stopped', 'failed') LIMIT 1",
        )
        .bind(node_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(live.is_some())
    }

    /// Nodes whose certificates are kept fresh: claimed nodes being verified
    /// (still in the directory, not retired) and nodes with a live rental
    pub async fn node_ids_needing_certificates(&self) -> Result<Vec<String>> {
        Ok(sqlx::query_scalar(
            "SELECT node_id FROM nodes \
             WHERE (address_claimed = 1 AND in_directory = 1 AND lifecycle <> 'retired' \
                    AND provider_status = 'active') \
                OR node_id IN (SELECT node_id FROM rentals WHERE state NOT IN ('stopped', 'failed')) \
             ORDER BY node_id",
        )
        .fetch_all(&self.pool)
        .await?)
    }

    /// Claimed nodes, for the CA rotation pass
    pub async fn claimed_node_ids(&self) -> Result<Vec<String>> {
        Ok(sqlx::query_scalar(
            "SELECT node_id FROM nodes WHERE address_claimed = 1 ORDER BY node_id",
        )
        .fetch_all(&self.pool)
        .await?)
    }

    /// Forget a CA line (it was removed from the node)
    pub async fn remove_node_ca_line(&self, node_id: &str, ca_fingerprint: &str) -> Result<()> {
        sqlx::query("DELETE FROM node_ca_lines WHERE node_id = ? AND ca_fingerprint = ?")
            .bind(node_id)
            .bind(ca_fingerprint)
            .execute(&self.pool)
            .await?;
        Ok(())
    }
}

type CredentialRowTuple = (
    String,
    String,
    String,
    i64,
    i64,
    String,
    i64,
    String,
    String,
);

fn credential_row_from_tuple(tuple: CredentialRowTuple) -> Result<NodeCredentialRow> {
    let (
        node_id,
        provider_status,
        lifecycle,
        address_claimed,
        in_directory,
        node_ip,
        ssh_port,
        ssh_user,
        host_key_lines,
    ) = tuple;
    Ok(NodeCredentialRow {
        provider_status: ProviderStatus::from_str(&provider_status)
            .with_context(|| format!("node {node_id}"))?,
        lifecycle: NodeLifecycle::from_str(&lifecycle)
            .with_context(|| format!("node {node_id}"))?,
        address_claimed: address_claimed != 0,
        in_directory: in_directory != 0,
        ssh_port: u16::try_from(ssh_port).with_context(|| format!("node {node_id} ssh port"))?,
        host_key_lines: parse_host_key_lines(&host_key_lines),
        node_id,
        node_ip,
        ssh_user,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn persistence() -> SimplePersistence {
        let persistence = SimplePersistence::new(":memory:").await.unwrap();
        persistence.run_migrations().await.unwrap();
        persistence
    }

    #[tokio::test]
    async fn serials_start_at_one_and_never_repeat() {
        let p = persistence().await;
        assert_eq!(p.next_ssh_cert_serial().await.unwrap(), 1);
        assert_eq!(p.next_ssh_cert_serial().await.unwrap(), 2);
        assert_eq!(p.next_ssh_cert_serial().await.unwrap(), 3);
    }

    #[tokio::test]
    async fn rotation_keeps_its_first_start_time() {
        let p = persistence().await;
        let first = Utc::now() - chrono::Duration::hours(5);
        p.start_ssh_ca_rotation("SHA256:old", first).await.unwrap();
        p.start_ssh_ca_rotation("SHA256:old", Utc::now())
            .await
            .unwrap();

        let rotations = p.ssh_ca_rotations().await.unwrap();
        assert_eq!(rotations.len(), 1);
        assert_eq!(rotations[0].0, "SHA256:old");
        assert_eq!(rotations[0].1.timestamp(), first.timestamp());

        p.finish_ssh_ca_rotation("SHA256:old").await.unwrap();
        assert!(p.ssh_ca_rotations().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn node_ca_lines_are_recorded_once_per_ca() {
        let p = persistence().await;
        let node = "00000000-0000-4000-8000-000000000001";
        p.record_node_ca_line(node, "SHA256:a", Utc::now())
            .await
            .unwrap();
        p.record_node_ca_line(node, "SHA256:a", Utc::now())
            .await
            .unwrap();
        p.record_node_ca_line(node, "SHA256:b", Utc::now())
            .await
            .unwrap();
        assert_eq!(p.node_ca_line_fingerprints(node).await.unwrap().len(), 2);

        p.remove_node_ca_line(node, "SHA256:a").await.unwrap();
        assert_eq!(
            p.node_ca_line_fingerprints(node).await.unwrap(),
            vec!["SHA256:b".to_string()]
        );
    }
}
