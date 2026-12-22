//! # Node Directory
//!
//! The verifier's source of nodes. The API is the system of record for
//! providers and nodes; the verifier reads a full snapshot from it every 60
//! seconds and applies the difference to its own SQLite.
//!
//! A snapshot carries a `generation` and a `total` for each of `nodes` and
//! `claim_candidates`. A complete, successful snapshot with zero nodes is
//! applied; a failed or incomplete one is not. A failed sync keeps the last
//! snapshot and alerts, and never empties the node set.

pub mod claim_probe;
pub mod state_report;
pub mod store;
pub mod sync;

pub use basilica_common::bourse::DirectoryNode;

use crate::basilica_api::BasilicaApiClient;
use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use basilica_common::bourse::DirectoryPage;
use basilica_common::identity::NodeId;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

/// Default interval between directory syncs
pub const DEFAULT_SYNC_INTERVAL: Duration = Duration::from_secs(60);

/// Upper bound on pages in one snapshot read, so a misbehaving API cannot keep
/// the verifier paging for ever
const MAX_SNAPSHOT_PAGES: usize = 20_000;

/// A complete directory snapshot (every page of one generation)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectorySnapshot {
    pub generation: u64,
    /// Claimed, non-retired nodes, for normal work
    pub nodes: Vec<DirectoryNode>,
    /// Unclaimed, non-retired nodes of active providers; used only by claim probes
    pub claim_candidates: Vec<DirectoryNode>,
}

/// Source of the node directory
#[async_trait]
pub trait NodeDirectory: Send + Sync {
    /// Read one complete snapshot. An error (including an incomplete read)
    /// means the caller keeps its last snapshot.
    async fn snapshot(&self) -> Result<DirectorySnapshot>;
}

/// One page of the directory, from wherever it is served
#[async_trait]
pub trait DirectoryPageSource: Send + Sync {
    async fn page(&self, after: Option<NodeId>) -> Result<DirectoryPage>;
}

#[async_trait]
impl DirectoryPageSource for BasilicaApiClient {
    async fn page(&self, after: Option<NodeId>) -> Result<DirectoryPage> {
        self.get_directory_page(after)
            .await
            .map_err(|e| anyhow!("directory page request failed: {e}"))
    }
}

/// Node directory backed by the API's `GET /internal/bourse/nodes`
pub struct ApiNodeDirectory {
    source: Arc<dyn DirectoryPageSource>,
}

impl ApiNodeDirectory {
    pub fn new(client: Arc<BasilicaApiClient>) -> Self {
        Self { source: client }
    }

    /// Read pages from another source (tests, alternative transports)
    pub fn with_source(source: Arc<dyn DirectoryPageSource>) -> Self {
        Self { source }
    }
}

#[async_trait]
impl NodeDirectory for ApiNodeDirectory {
    async fn snapshot(&self) -> Result<DirectorySnapshot> {
        let mut generation: Option<u64> = None;
        let mut totals = (0u64, 0u64);
        let mut nodes: Vec<DirectoryNode> = Vec::new();
        let mut claim_candidates: Vec<DirectoryNode> = Vec::new();
        let mut seen: HashSet<NodeId> = HashSet::new();
        let mut after: Option<NodeId> = None;

        for _ in 0..MAX_SNAPSHOT_PAGES {
            let page = self.source.page(after).await?;

            match generation {
                None => {
                    generation = Some(page.generation);
                    totals = (page.nodes_total, page.claim_candidates_total);
                }
                Some(expected) => {
                    if page.generation != expected {
                        bail!(
                            "directory generation changed from {expected} to {} while paging; discarding the read",
                            page.generation
                        );
                    }
                    if (page.nodes_total, page.claim_candidates_total) != totals {
                        bail!("directory totals changed while paging; discarding the read");
                    }
                }
            }

            for node in page.nodes {
                if !seen.insert(node.node_id) {
                    bail!("directory lists node {} more than once", node.node_id);
                }
                nodes.push(node);
            }
            for node in page.claim_candidates {
                if !seen.insert(node.node_id) {
                    bail!("directory lists node {} more than once", node.node_id);
                }
                claim_candidates.push(node);
            }

            match page.next_after {
                None => {
                    let generation = generation.unwrap_or_default();
                    if nodes.len() as u64 != totals.0 || claim_candidates.len() as u64 != totals.1 {
                        bail!(
                            "incomplete directory read: got {} nodes and {} claim candidates, expected {} and {}",
                            nodes.len(),
                            claim_candidates.len(),
                            totals.0,
                            totals.1
                        );
                    }
                    return Ok(DirectorySnapshot {
                        generation,
                        nodes,
                        claim_candidates,
                    });
                }
                Some(next) => {
                    if let Some(previous) = after {
                        if next <= previous {
                            bail!("directory paging cursor did not advance");
                        }
                    }
                    after = Some(next);
                }
            }
        }

        bail!("directory snapshot exceeded {MAX_SNAPSHOT_PAGES} pages")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use basilica_common::bourse::{NodeLifecycle, ProviderStatus};
    use basilica_common::identity::BourseProviderId;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    pub(crate) fn directory_node(node_id: NodeId, ip: &str) -> DirectoryNode {
        DirectoryNode {
            node_id,
            bourse_provider_id: BourseProviderId::new("auth0|provider-a").unwrap(),
            provider_status: ProviderStatus::Active,
            lifecycle: NodeLifecycle::Active,
            ssh_ip: ip.to_string(),
            ssh_port: 22,
            ssh_user: "basilica".to_string(),
            host_key_lines: vec!["ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFixture".to_string()],
            price_per_gpu_hour_cents: 150,
            provider_created_at: chrono::Utc::now(),
            probe_requested_at: None,
        }
    }

    struct ScriptedPages {
        pages: Mutex<VecDeque<Result<DirectoryPage>>>,
        requested: Mutex<Vec<Option<NodeId>>>,
    }

    impl ScriptedPages {
        fn new(pages: Vec<Result<DirectoryPage>>) -> Arc<Self> {
            Arc::new(Self {
                pages: Mutex::new(pages.into()),
                requested: Mutex::new(Vec::new()),
            })
        }
    }

    #[async_trait]
    impl DirectoryPageSource for ScriptedPages {
        async fn page(&self, after: Option<NodeId>) -> Result<DirectoryPage> {
            self.requested.lock().unwrap().push(after);
            self.pages
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Err(anyhow!("no more scripted pages")))
        }
    }

    fn page(
        generation: u64,
        nodes: Vec<DirectoryNode>,
        candidates: Vec<DirectoryNode>,
        totals: (u64, u64),
        next_after: Option<NodeId>,
    ) -> DirectoryPage {
        DirectoryPage {
            generation,
            nodes,
            claim_candidates: candidates,
            nodes_total: totals.0,
            claim_candidates_total: totals.1,
            next_after,
        }
    }

    fn ordered_ids(count: usize) -> Vec<NodeId> {
        let mut ids: Vec<NodeId> = (0..count).map(|_| NodeId::generate()).collect();
        ids.sort();
        ids
    }

    #[tokio::test]
    async fn pages_of_one_generation_form_one_snapshot() {
        let ids = ordered_ids(3);
        let source = ScriptedPages::new(vec![
            Ok(page(
                7,
                vec![directory_node(ids[0], "203.0.113.1")],
                vec![],
                (2, 1),
                Some(ids[0]),
            )),
            Ok(page(
                7,
                vec![directory_node(ids[1], "203.0.113.2")],
                vec![directory_node(ids[2], "203.0.113.3")],
                (2, 1),
                None,
            )),
        ]);
        let directory = ApiNodeDirectory::with_source(source.clone());

        let snapshot = directory.snapshot().await.unwrap();

        assert_eq!(snapshot.generation, 7);
        assert_eq!(snapshot.nodes.len(), 2);
        assert_eq!(snapshot.claim_candidates.len(), 1);
        assert_eq!(*source.requested.lock().unwrap(), vec![None, Some(ids[0])]);
    }

    #[tokio::test]
    async fn a_complete_empty_snapshot_is_a_snapshot() {
        let source = ScriptedPages::new(vec![Ok(page(1, vec![], vec![], (0, 0), None))]);
        let snapshot = ApiNodeDirectory::with_source(source)
            .snapshot()
            .await
            .unwrap();
        assert!(snapshot.nodes.is_empty() && snapshot.claim_candidates.is_empty());
    }

    #[tokio::test]
    async fn an_incomplete_read_is_discarded() {
        let ids = ordered_ids(1);
        // The totals promise two nodes but the last page ends the read early
        let source = ScriptedPages::new(vec![Ok(page(
            3,
            vec![directory_node(ids[0], "203.0.113.1")],
            vec![],
            (2, 0),
            None,
        ))]);
        let error = ApiNodeDirectory::with_source(source)
            .snapshot()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("incomplete"), "{error}");
    }

    #[tokio::test]
    async fn a_generation_change_between_pages_is_discarded() {
        let ids = ordered_ids(2);
        let source = ScriptedPages::new(vec![
            Ok(page(
                3,
                vec![directory_node(ids[0], "203.0.113.1")],
                vec![],
                (2, 0),
                Some(ids[0]),
            )),
            Ok(page(
                4,
                vec![directory_node(ids[1], "203.0.113.2")],
                vec![],
                (2, 0),
                None,
            )),
        ]);
        let error = ApiNodeDirectory::with_source(source)
            .snapshot()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("generation changed"), "{error}");
    }

    #[tokio::test]
    async fn a_failed_page_fails_the_read() {
        let ids = ordered_ids(1);
        let source = ScriptedPages::new(vec![
            Ok(page(
                3,
                vec![directory_node(ids[0], "203.0.113.1")],
                vec![],
                (2, 0),
                Some(ids[0]),
            )),
            Err(anyhow!("api returned status 503")),
        ]);
        assert!(ApiNodeDirectory::with_source(source)
            .snapshot()
            .await
            .is_err());
    }

    #[tokio::test]
    async fn a_node_listed_twice_or_in_both_lists_is_refused() {
        let ids = ordered_ids(1);
        let node = directory_node(ids[0], "203.0.113.1");
        let source = ScriptedPages::new(vec![Ok(page(
            1,
            vec![node.clone()],
            vec![node],
            (1, 1),
            None,
        ))]);
        let error = ApiNodeDirectory::with_source(source)
            .snapshot()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("more than once"), "{error}");
    }

    #[tokio::test]
    async fn a_cursor_that_does_not_advance_is_refused() {
        let ids = ordered_ids(2);
        let source = ScriptedPages::new(vec![
            Ok(page(
                1,
                vec![directory_node(ids[1], "203.0.113.1")],
                vec![],
                (3, 0),
                Some(ids[1]),
            )),
            Ok(page(
                1,
                vec![directory_node(NodeId::generate(), "203.0.113.2")],
                vec![],
                (3, 0),
                Some(ids[0]),
            )),
        ]);
        let error = ApiNodeDirectory::with_source(source)
            .snapshot()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("did not advance"), "{error}");
    }
}
