//! # Provider Discovery
//!
//! Supplies the providers whose nodes the verifier should verify, from the
//! node directory's last applied snapshot. Only providers that are `active`
//! and have at least one claimed, non-retired node that is due for
//! verification are offered: `pending`, `suspended` and `closed` providers'
//! nodes are never verified, unclaimed nodes are contacted only by the claim
//! probe, and unreachable nodes wait out their backoff.

use super::types::ProviderInfo;
use crate::persistence::SimplePersistence;
use anyhow::Result;
use basilica_common::identity::BourseProviderId;
use chrono::Utc;
use std::sync::Arc;
use tracing::warn;

#[derive(Clone)]
pub struct ProviderDiscovery {
    /// Discovery works from the directory snapshot the sync loop last applied
    /// to persistence, so it never waits on the API
    persistence: Arc<SimplePersistence>,
}

impl ProviderDiscovery {
    pub fn new(persistence: Arc<SimplePersistence>) -> Self {
        Self { persistence }
    }

    /// Providers that have at least one claimed, non-retired node due for verification
    pub async fn get_providers_for_verification(&self) -> Result<Vec<ProviderInfo>> {
        let summaries = self
            .persistence
            .providers_due_for_verification(Utc::now())
            .await?;
        let mut providers = Vec::with_capacity(summaries.len());
        for summary in summaries {
            match BourseProviderId::new(summary.bourse_provider_id.clone()) {
                Ok(bourse_provider_id) => providers.push(ProviderInfo {
                    bourse_provider_id,
                    last_verified: summary.last_verified,
                    verification_score: summary.verification_score,
                }),
                Err(e) => warn!(
                    bourse_provider_id = %summary.bourse_provider_id,
                    error = %e,
                    "Skipping a provider with an invalid id"
                ),
            }
        }
        Ok(providers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::directory::store::tests::{node_for, snapshot};
    use basilica_common::bourse::{NodeLifecycle, ProviderStatus};

    async fn discovery_with(
        nodes: Vec<crate::directory::DirectoryNode>,
        candidates: Vec<crate::directory::DirectoryNode>,
    ) -> ProviderDiscovery {
        let persistence = Arc::new(SimplePersistence::for_testing().await.unwrap());
        persistence
            .apply_directory_snapshot(&snapshot(1, nodes, candidates), Utc::now())
            .await
            .unwrap();
        ProviderDiscovery::new(persistence)
    }

    #[tokio::test]
    async fn only_active_providers_with_claimed_live_nodes_are_discovered() {
        let active = node_for("auth0|active", "203.0.113.1");
        let mut pending = node_for("auth0|pending", "203.0.113.2");
        pending.provider_status = ProviderStatus::Pending;
        let mut suspended = node_for("auth0|suspended", "203.0.113.3");
        suspended.provider_status = ProviderStatus::Suspended;
        let mut closed = node_for("auth0|closed", "203.0.113.4");
        closed.provider_status = ProviderStatus::Closed;
        let mut retired = node_for("auth0|retired", "203.0.113.5");
        retired.lifecycle = NodeLifecycle::Retired;
        let unclaimed = node_for("auth0|unclaimed", "203.0.113.6");
        let draining = {
            let mut node = node_for("auth0|draining", "203.0.113.7");
            node.lifecycle = NodeLifecycle::Draining;
            node
        };
        let discovery = discovery_with(
            vec![active, pending, suspended, closed, retired, draining],
            vec![unclaimed],
        )
        .await;

        let providers = discovery.get_providers_for_verification().await.unwrap();

        let mut ids: Vec<&str> = providers
            .iter()
            .map(|p| p.bourse_provider_id.as_str())
            .collect();
        ids.sort();
        assert_eq!(ids, vec!["auth0|active", "auth0|draining"]);
    }

    #[tokio::test]
    async fn a_backing_off_node_is_not_discovered_until_its_time() {
        let node = node_for("auth0|a", "203.0.113.1");
        let discovery = discovery_with(vec![node], vec![]).await;
        let in_ten_minutes =
            crate::directory::store::ts(Utc::now() + chrono::Duration::minutes(10));
        sqlx::query("UPDATE nodes SET next_verification_at = ?")
            .bind(&in_ten_minutes)
            .execute(discovery.persistence.pool())
            .await
            .unwrap();
        assert!(discovery
            .get_providers_for_verification()
            .await
            .unwrap()
            .is_empty());

        let a_minute_ago = crate::directory::store::ts(Utc::now() - chrono::Duration::minutes(1));
        sqlx::query("UPDATE nodes SET next_verification_at = ?")
            .bind(&a_minute_ago)
            .execute(discovery.persistence.pool())
            .await
            .unwrap();
        assert_eq!(
            discovery
                .get_providers_for_verification()
                .await
                .unwrap()
                .len(),
            1
        );
    }
}
