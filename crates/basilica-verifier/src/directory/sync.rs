//! The directory sync loop: read a snapshot from the API, apply the difference
//! to SQLite, keep `known_hosts` in step, and alert when the API stays out of
//! reach. A failed or incomplete read never changes the node set.

use super::store::AppliedSnapshot;
use super::NodeDirectory;
use crate::persistence::SimplePersistence;
use crate::ssh::NodeSshCredentials;
use anyhow::Result;
use chrono::Utc;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Notify;
use tracing::{error, info};

pub struct DirectorySync {
    directory: Arc<dyn NodeDirectory>,
    persistence: Arc<SimplePersistence>,
    credentials: Option<Arc<NodeSshCredentials>>,
    interval: Duration,
    /// Woken to sync now (a claim just succeeded)
    wake: Arc<Notify>,
    state: std::sync::Mutex<SyncState>,
}

#[derive(Default)]
struct SyncState {
    consecutive_failures: u32,
    /// `known_hosts` needs a rewrite (a write failed or members changed)
    known_hosts_pending: bool,
}

impl DirectorySync {
    pub fn new(
        directory: Arc<dyn NodeDirectory>,
        persistence: Arc<SimplePersistence>,
        interval: Duration,
    ) -> Self {
        Self {
            directory,
            persistence,
            credentials: None,
            interval,
            wake: Arc::new(Notify::new()),
            state: std::sync::Mutex::new(SyncState {
                consecutive_failures: 0,
                known_hosts_pending: true,
            }),
        }
    }

    /// Rewrite `known_hosts` from the directory after every change
    pub fn with_credentials(mut self, credentials: Arc<NodeSshCredentials>) -> Self {
        self.credentials = Some(credentials);
        self
    }

    /// A handle that makes the loop sync without waiting for the interval
    pub fn wake_handle(&self) -> Arc<Notify> {
        self.wake.clone()
    }

    pub async fn run(self: Arc<Self>) {
        let mut interval = tokio::time::interval(self.interval);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = interval.tick() => {}
                _ = self.wake.notified() => {}
            }
            let _ = self.run_once().await;
        }
    }

    /// One sync. On failure the last snapshot stays in force and the failure is
    /// recorded; the error is returned for callers that care.
    pub async fn run_once(&self) -> Result<AppliedSnapshot> {
        let mut node_count = 0u64;
        let result = match self.directory.snapshot().await {
            Ok(snapshot) => {
                node_count = (snapshot.nodes.len() + snapshot.claim_candidates.len()) as u64;
                self.persistence
                    .apply_directory_snapshot(&snapshot, Utc::now())
                    .await
            }
            Err(e) => Err(e),
        };
        match result {
            Ok(applied) => {
                // The signal the staleness alert clears on
                metrics::gauge!("basilica_verifier_directory_nodes_total").set(node_count as f64);
                metrics::gauge!("basilica_verifier_directory_last_applied_timestamp_seconds")
                    .set(Utc::now().timestamp() as f64);
                let was_failing = {
                    let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    let was = state.consecutive_failures;
                    state.consecutive_failures = 0;
                    if applied.known_hosts_dirty {
                        state.known_hosts_pending = true;
                    }
                    was
                };
                if was_failing > 0 {
                    info!(failures = was_failing, "Directory sync recovered");
                }
                if applied.inserted + applied.updated + applied.left > 0 {
                    info!(
                        generation = applied.generation,
                        inserted = applied.inserted,
                        updated = applied.updated,
                        left = applied.left,
                        skipped = applied.skipped,
                        "Applied directory snapshot"
                    );
                }
                self.refresh_known_hosts().await;
                Ok(applied)
            }
            Err(e) => {
                let failures = {
                    let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    state.consecutive_failures += 1;
                    state.consecutive_failures
                };
                self.persistence
                    .record_directory_sync_failure(&e.to_string(), Utc::now())
                    .await;
                // A failed sync alerts at once; the last snapshot stays in force
                error!(
                    alert = true,
                    failures,
                    error = %e,
                    "Directory sync failed; the last snapshot stays in force"
                );
                Err(e)
            }
        }
    }

    async fn refresh_known_hosts(&self) {
        let Some(credentials) = &self.credentials else {
            return;
        };
        let pending = self
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .known_hosts_pending;
        if !pending {
            return;
        }
        match credentials.write_known_hosts().await {
            Ok(()) => {
                self.state
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .known_hosts_pending = false;
            }
            Err(e) => {
                // Stays pending, so the next sync retries
                error!(alert = true, error = %e, "Failed to write known_hosts from the directory");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::directory::store::tests::{node_for, persistence};
    use crate::directory::DirectorySnapshot;
    use anyhow::anyhow;
    use async_trait::async_trait;
    use std::sync::Mutex;

    struct ScriptedDirectory(Mutex<Vec<Result<DirectorySnapshot>>>);

    #[async_trait]
    impl NodeDirectory for ScriptedDirectory {
        async fn snapshot(&self) -> Result<DirectorySnapshot> {
            let mut script = self.0.lock().unwrap();
            if script.is_empty() {
                Err(anyhow!("script exhausted"))
            } else {
                script.remove(0)
            }
        }
    }

    fn snap(generation: u64, nodes: Vec<crate::directory::DirectoryNode>) -> DirectorySnapshot {
        DirectorySnapshot {
            generation,
            nodes,
            claim_candidates: vec![],
        }
    }

    async fn node_count(p: &SimplePersistence) -> i64 {
        sqlx::query_scalar("SELECT COUNT(*) FROM nodes WHERE in_directory = 1")
            .fetch_one(p.pool())
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn a_failed_sync_never_empties_the_node_set() {
        let p = Arc::new(persistence().await);
        let node = node_for("auth0|a", "203.0.113.10");
        let directory = Arc::new(ScriptedDirectory(Mutex::new(vec![
            Ok(snap(1, vec![node])),
            Err(anyhow!("api returned status 503")),
            Err(anyhow!("incomplete directory read")),
        ])));
        let sync = DirectorySync::new(directory, p.clone(), Duration::from_secs(60));

        sync.run_once().await.unwrap();
        assert_eq!(node_count(&p).await, 1);
        assert!(sync.run_once().await.is_err());
        assert!(sync.run_once().await.is_err());

        assert_eq!(node_count(&p).await, 1);
        let state = p.directory_sync_state().await.unwrap().unwrap();
        assert_eq!(state.generation, 1);
        assert_eq!(
            state.last_error.as_deref(),
            Some("incomplete directory read")
        );
    }

    #[tokio::test]
    async fn a_complete_successful_empty_snapshot_is_applied() {
        let p = Arc::new(persistence().await);
        let node = node_for("auth0|a", "203.0.113.10");
        let directory = Arc::new(ScriptedDirectory(Mutex::new(vec![
            Ok(snap(1, vec![node])),
            Ok(snap(2, vec![])),
        ])));
        let sync = DirectorySync::new(directory, p.clone(), Duration::from_secs(60));

        sync.run_once().await.unwrap();
        let applied = sync.run_once().await.unwrap();

        assert_eq!(applied.left, 1);
        assert_eq!(node_count(&p).await, 0);
    }

    #[tokio::test]
    async fn the_loop_recovers_after_failures() {
        let p = Arc::new(persistence().await);
        let node = node_for("auth0|a", "203.0.113.10");
        let directory = Arc::new(ScriptedDirectory(Mutex::new(vec![
            Err(anyhow!("down")),
            Err(anyhow!("down")),
            Err(anyhow!("down")),
            Ok(snap(4, vec![node])),
        ])));
        let sync = DirectorySync::new(directory, p.clone(), Duration::from_secs(60));

        for _ in 0..3 {
            assert!(sync.run_once().await.is_err());
        }
        sync.run_once().await.unwrap();

        assert_eq!(node_count(&p).await, 1);
        assert!(p
            .directory_sync_state()
            .await
            .unwrap()
            .unwrap()
            .last_error
            .is_none());
    }
}
