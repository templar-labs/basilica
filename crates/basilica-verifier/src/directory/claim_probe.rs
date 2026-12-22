//! Claim probes: proof of control of an address (decision D13).
//!
//! A node starts unclaimed. For unclaimed nodes of active providers the
//! verifier performs one SSH login with a certificate for `node-<node_id>`
//! (purpose `claim_probe`), strict host-key checking against the declared
//! keys, and the single command `true`. Nothing is copied or executed, and no
//! Veritas, Docker or GPU check runs. Success is reported to the API, which
//! claims the address unless it is already claimed or the per-IP limit would be
//! exceeded.
//!
//! Probing is deduplicated per target `ip:port`: however many accounts declare
//! the same address, one schedule runs for the target and tries each declaring
//! node's certificate in turn. Probes run every 15 minutes for 24 hours, then
//! hourly up to 7 days, with a lifetime budget of 300 attempts per node. The
//! verifier caps probes globally, per provider and per /24, and serves the
//! global budget round-robin across accounts (account age only breaks ties),
//! so many accounts get no more probes than one each and cannot starve genuine
//! claims. Until a node is claimed its only visible reason is `awaiting_setup`,
//! whatever happened, so a probe reveals nothing about third-party hosts.

use super::store::{parse_ts, ts};
use crate::basilica_api::BasilicaApiClient;
use crate::config::VerificationConfig;
use crate::persistence::SimplePersistence;
use crate::ssh::{CredentialPurpose, CredentialsError, NodeSshCredentials, NodeSshTarget};
use anyhow::Result;
use async_trait::async_trait;
use basilica_common::bourse::{NodeClaimOutcome, NodeClaimReport};
use basilica_common::identity::NodeId;
use chrono::{DateTime, Duration, Utc};
use futures::stream::{self, StreamExt};
use sqlx::Row;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::io::AsyncReadExt;
use tokio::sync::Notify;
use tracing::{debug, error, info, warn};

/// The only command a claim probe ever runs on a node
pub const CLAIM_PROBE_COMMAND: &str = "true";

/// Probe attempts one node may ever make
pub const MAX_ATTEMPTS_PER_NODE: u32 = 300;

/// Interval between probes during the first day, then hourly
const FAST_INTERVAL: Duration = Duration::minutes(15);
const SLOW_INTERVAL: Duration = Duration::hours(1);
const FAST_WINDOW: Duration = Duration::hours(24);
const PROBE_WINDOW: Duration = Duration::days(7);

/// Longest a single probe may take, connect and login included
const PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);

/// How many target schedules run at once
const PROBE_CONCURRENCY: usize = 8;

/// What happened when a node's certificate was tried
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeResult {
    /// The login succeeded: the provider installed the setup line and the
    /// host key matched
    Success,
    /// The node did not accept (closed port, no SSH, wrong host key, refused
    /// certificate); the reason is logged, never surfaced
    Failed,
    /// The verifier could not even try (credentials, missing `ssh`); no
    /// attempt is charged to the node
    Fault,
}

/// Performs one claim probe
#[async_trait]
pub trait ClaimProber: Send + Sync {
    async fn probe(&self, node_id: NodeId) -> ProbeResult;
}

/// Reports a successful probe to the API
#[async_trait]
pub trait ClaimReporter: Send + Sync {
    async fn report_claim(
        &self,
        node_id: NodeId,
        probed_at: DateTime<Utc>,
    ) -> Result<NodeClaimOutcome>;
}

#[async_trait]
impl ClaimReporter for BasilicaApiClient {
    async fn report_claim(
        &self,
        node_id: NodeId,
        probed_at: DateTime<Utc>,
    ) -> Result<NodeClaimOutcome> {
        self.report_node_claim(node_id, &NodeClaimReport { probed_at })
            .await
            .map_err(|e| anyhow::anyhow!("claim report failed: {e}"))
    }
}

/// The argv of the one `ssh` invocation of a claim probe. Pinned host keys,
/// one identity, no agent, no forwarding, no terminal, and exactly the command
/// [`CLAIM_PROBE_COMMAND`]. Nothing is built from node data except the target's
/// validated user, address and port.
pub fn claim_probe_argv(target: &NodeSshTarget, known_hosts_file: &Path) -> Result<Vec<String>> {
    let ip: Ipv4Addr = target
        .ip
        .parse()
        .map_err(|_| anyhow::anyhow!("claim probe target is not an IPv4 literal"))?;
    if !is_plain_user(&target.username) {
        anyhow::bail!("claim probe target user is not a plain account name");
    }
    if target.port == 0 {
        anyhow::bail!("claim probe target port is 0");
    }
    let path = |p: &Path| p.to_string_lossy().into_owned();
    let mut argv: Vec<String> = vec![
        "-F".into(),
        "/dev/null".into(),
        "-T".into(),
        "-n".into(),
        "-o".into(),
        "BatchMode=yes".into(),
        "-o".into(),
        "StrictHostKeyChecking=yes".into(),
        "-o".into(),
        format!("UserKnownHostsFile={}", path(known_hosts_file)),
        "-o".into(),
        "GlobalKnownHostsFile=/dev/null".into(),
        "-o".into(),
        format!("HostKeyAlias={}", target.host_key_alias),
        "-o".into(),
        "IdentitiesOnly=yes".into(),
        "-o".into(),
        format!("CertificateFile={}", path(&target.cert_path)),
        "-i".into(),
        path(&target.key_path),
        "-o".into(),
        "PreferredAuthentications=publickey".into(),
        "-o".into(),
        "PasswordAuthentication=no".into(),
        "-o".into(),
        "KbdInteractiveAuthentication=no".into(),
        "-o".into(),
        "ForwardAgent=no".into(),
        "-o".into(),
        "ClearAllForwardings=yes".into(),
        "-o".into(),
        "ControlMaster=no".into(),
        "-o".into(),
        "ControlPath=none".into(),
        "-o".into(),
        "ConnectTimeout=10".into(),
        "-o".into(),
        "ServerAliveInterval=5".into(),
        "-o".into(),
        "ServerAliveCountMax=2".into(),
        "-o".into(),
        "LogLevel=ERROR".into(),
        "-p".into(),
        target.port.to_string(),
    ];
    argv.push(format!("{}@{}", target.username, ip));
    argv.push(CLAIM_PROBE_COMMAND.into());
    Ok(argv)
}

fn is_plain_user(user: &str) -> bool {
    let mut chars = user.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_lowercase() || c == '_')
        && user.len() <= 32
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

/// Claim probes over the system `ssh`, with per-node certificates
pub struct SshClaimProber {
    credentials: Arc<NodeSshCredentials>,
    known_hosts_file: PathBuf,
    ssh_binary: String,
}

impl SshClaimProber {
    pub fn new(credentials: Arc<NodeSshCredentials>) -> Self {
        let known_hosts_file = credentials.config().known_hosts_file.clone();
        Self {
            credentials,
            known_hosts_file,
            ssh_binary: "ssh".to_string(),
        }
    }
}

#[async_trait]
impl ClaimProber for SshClaimProber {
    async fn probe(&self, node_id: NodeId) -> ProbeResult {
        let target = match self
            .credentials
            .credentials(node_id, CredentialPurpose::ClaimProbe)
            .await
        {
            Ok(target) => target,
            Err(CredentialsError::IssuanceStopped { reason, .. }) => {
                debug!(node_id = %node_id, ?reason, "Claim probe not allowed for this node now");
                return ProbeResult::Failed;
            }
            Err(CredentialsError::Fault(e)) => {
                error!(node_id = %node_id, error = %e, alert = true, "Claim probe credentials fault");
                return ProbeResult::Fault;
            }
        };
        let argv = match claim_probe_argv(&target, &self.known_hosts_file) {
            Ok(argv) => argv,
            Err(e) => {
                error!(node_id = %node_id, error = %e, alert = true, "Claim probe refused an unsafe target");
                return ProbeResult::Fault;
            }
        };

        let mut command = tokio::process::Command::new(&self.ssh_binary);
        command
            .args(&argv)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(e) => {
                error!(node_id = %node_id, error = %e, alert = true, "Cannot start ssh for a claim probe");
                return ProbeResult::Fault;
            }
        };

        let mut stderr = child.stderr.take();
        let run = async {
            // Read at most 2 KiB of stderr, for the verifier's log only
            let mut captured = Vec::new();
            if let Some(stderr) = stderr.as_mut() {
                let _ = stderr.take(2048).read_to_end(&mut captured).await;
            }
            let status = child.wait().await;
            (status, captured)
        };
        match tokio::time::timeout(PROBE_TIMEOUT, run).await {
            Ok((Ok(status), captured)) => {
                if status.success() {
                    ProbeResult::Success
                } else {
                    debug!(
                        node_id = %node_id,
                        status = ?status.code(),
                        stderr = %String::from_utf8_lossy(&captured).trim(),
                        "Claim probe was not accepted"
                    );
                    ProbeResult::Failed
                }
            }
            Ok((Err(e), _)) => {
                // ssh was already started and may have reached the node: the
                // attempt is charged, so the probe cannot repeat outside its
                // schedule and budget
                error!(node_id = %node_id, error = %e, "Waiting for ssh failed");
                ProbeResult::Failed
            }
            Err(_) => {
                debug!(node_id = %node_id, "Claim probe timed out");
                ProbeResult::Failed
            }
        }
    }
}

/// An unclaimed node due for (or waiting on) a claim probe
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeCandidate {
    pub node_id: NodeId,
    pub bourse_provider_id: String,
    pub ip: String,
    pub port: u16,
    pub attempts: u32,
    pub first_at: Option<DateTime<Utc>>,
    pub last_at: Option<DateTime<Utc>>,
    pub next_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
}

impl ProbeCandidate {
    fn target(&self) -> (String, u16) {
        (self.ip.clone(), self.port)
    }

    /// Probes stop for good (until the provider asks again) after 7 days from
    /// the first attempt or 300 attempts
    fn exhausted(&self, now: DateTime<Utc>) -> bool {
        self.attempts >= MAX_ATTEMPTS_PER_NODE
            || self
                .first_at
                .is_some_and(|first| now - first >= PROBE_WINDOW)
    }
}

/// When the next probe of a target follows, given when its first started
pub fn next_probe_interval(first_at: DateTime<Utc>, now: DateTime<Utc>) -> Duration {
    if now - first_at < FAST_WINDOW {
        FAST_INTERVAL
    } else {
        SLOW_INTERVAL
    }
}

impl SimplePersistence {
    /// Unclaimed nodes of active providers whose probe budget is not spent
    pub async fn claim_probe_candidates(&self, now: DateTime<Utc>) -> Result<Vec<ProbeCandidate>> {
        let rows = sqlx::query(
            "SELECT node_id, bourse_provider_id, node_ip, ssh_port, claim_probe_attempts,
                    claim_probe_first_at, claim_probe_last_at, claim_probe_next_at,
                    COALESCE(provider_created_at, created_at) AS created_at
             FROM nodes
             WHERE address_claimed = 0 AND in_directory = 1 AND lifecycle <> 'retired'
               AND provider_status = 'active' AND verification_state = 'awaiting_setup'
               AND claim_probe_attempts < ?
             ORDER BY created_at, node_id",
        )
        .bind(MAX_ATTEMPTS_PER_NODE as i64)
        .fetch_all(self.pool())
        .await?;

        let mut candidates = Vec::new();
        for row in rows {
            let node_id: String = row.get("node_id");
            let Ok(node_id) = node_id.parse::<NodeId>() else {
                warn!(node_id = %node_id, "Skipping a node row with an invalid id");
                continue;
            };
            let time = |column: &str| {
                row.get::<Option<String>, _>(column)
                    .and_then(|t| parse_ts(&t))
            };
            let candidate = ProbeCandidate {
                node_id,
                bourse_provider_id: row.get("bourse_provider_id"),
                ip: row.get("node_ip"),
                port: row.get::<i64, _>("ssh_port") as u16,
                attempts: row.get::<i64, _>("claim_probe_attempts") as u32,
                first_at: time("claim_probe_first_at"),
                last_at: time("claim_probe_last_at"),
                next_at: time("claim_probe_next_at"),
                created_at: row
                    .get::<Option<String>, _>("created_at")
                    .and_then(|t| parse_ts(&t))
                    .unwrap_or(now),
            };
            if !candidate.exhausted(now) {
                candidates.push(candidate);
            }
        }
        Ok(candidates)
    }

    /// Charge one probe attempt to a node and schedule its target's next run
    pub async fn record_claim_probe_attempt(
        &self,
        node_id: NodeId,
        group_first_at: DateTime<Utc>,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let next = now + next_probe_interval(group_first_at, now);
        sqlx::query(
            "UPDATE nodes
             SET claim_probe_attempts = claim_probe_attempts + 1,
                 claim_probe_first_at = COALESCE(claim_probe_first_at, ?),
                 claim_probe_last_at = ?,
                 claim_probe_next_at = ?
             WHERE node_id = ? AND address_claimed = 0",
        )
        .bind(ts(now))
        .bind(ts(now))
        .bind(ts(next))
        .bind(node_id.to_string())
        .execute(self.pool())
        .await?;
        Ok(())
    }
}

/// Budgets of the claim probes
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeLimits {
    pub rate_per_minute: u32,
    pub per_provider_in_flight: u32,
    pub per_subnet_per_minute: u32,
}

impl From<&VerificationConfig> for ProbeLimits {
    fn from(config: &VerificationConfig) -> Self {
        Self {
            rate_per_minute: config.claim_probe_rate_per_minute,
            per_provider_in_flight: config.claim_probe_per_provider_in_flight,
            per_subnet_per_minute: config.claim_probe_per_subnet_per_minute,
        }
    }
}

#[derive(Default)]
struct RateState {
    /// Probes started in the last minute: (time, provider, /24)
    started: Vec<(DateTime<Utc>, String, String)>,
    /// When each provider was last served, for round-robin fairness
    last_served: HashMap<String, DateTime<Utc>>,
}

/// What one scheduling cycle did
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProbeCycleReport {
    pub probes_started: usize,
    pub claims_reported: usize,
    pub claimed: Vec<NodeId>,
}

/// Schedules claim probes within the budgets and reports their outcome
pub struct ClaimProbeScheduler {
    persistence: Arc<SimplePersistence>,
    prober: Arc<dyn ClaimProber>,
    reporter: Arc<dyn ClaimReporter>,
    limits: ProbeLimits,
    state: Mutex<RateState>,
    /// Woken when a node was claimed, so the directory syncs without waiting
    sync_now: Arc<Notify>,
}

fn subnet_24(ip: &str) -> String {
    match ip.parse::<Ipv4Addr>() {
        Ok(ip) => {
            let o = ip.octets();
            format!("{}.{}.{}.0/24", o[0], o[1], o[2])
        }
        Err(_) => ip.to_string(),
    }
}

impl ClaimProbeScheduler {
    pub fn new(
        persistence: Arc<SimplePersistence>,
        prober: Arc<dyn ClaimProber>,
        reporter: Arc<dyn ClaimReporter>,
        limits: ProbeLimits,
        sync_now: Arc<Notify>,
    ) -> Self {
        Self {
            persistence,
            prober,
            reporter,
            limits,
            state: Mutex::new(RateState::default()),
            sync_now,
        }
    }

    /// Run the scheduler until the task is dropped
    pub async fn run(self: Arc<Self>) {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(10));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            interval.tick().await;
            match self.run_cycle(Utc::now()).await {
                Ok(report) if report.probes_started > 0 => {
                    info!(
                        probes = report.probes_started,
                        claims_reported = report.claims_reported,
                        "Claim probe cycle finished"
                    );
                }
                Ok(_) => {}
                Err(e) => error!(error = %e, "Claim probe cycle failed"),
            }
        }
    }

    /// Select the probes due now within the budgets, run them and report
    pub async fn run_cycle(&self, now: DateTime<Utc>) -> Result<ProbeCycleReport> {
        let candidates = self.persistence.claim_probe_candidates(now).await?;
        let plan = self.plan(candidates, now);
        let mut report = ProbeCycleReport {
            probes_started: plan.iter().map(|group| group.nodes.len()).sum(),
            ..Default::default()
        };
        if plan.is_empty() {
            return Ok(report);
        }

        let results: Vec<_> = stream::iter(plan)
            .map(|group| self.run_target(group, now))
            .buffer_unordered(PROBE_CONCURRENCY)
            .collect()
            .await;
        for (reported, claimed) in results {
            report.claims_reported += reported;
            report.claimed.extend(claimed);
        }
        if !report.claimed.is_empty() {
            self.sync_now.notify_one();
        }
        Ok(report)
    }

    /// Choose this cycle's attempts: due targets, deduplicated per address,
    /// served round-robin across providers within the global, per-provider and
    /// per-/24 budgets
    fn plan(&self, candidates: Vec<ProbeCandidate>, now: DateTime<Utc>) -> Vec<TargetGroup> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state
            .started
            .retain(|(at, _, _)| now - *at < Duration::seconds(60));

        // Group by target; decide which targets are due and which of their
        // nodes join this run
        let mut by_target: BTreeMap<(String, u16), Vec<ProbeCandidate>> = BTreeMap::new();
        for candidate in candidates {
            by_target
                .entry(candidate.target())
                .or_default()
                .push(candidate);
        }

        struct Pending {
            target: (String, u16),
            group_first_at: DateTime<Utc>,
            // Nodes still to try, in the order their providers are served
            queue: Vec<ProbeCandidate>,
        }
        let mut pending: Vec<Pending> = Vec::new();
        for (target, nodes) in by_target {
            let scheduled: Vec<DateTime<Utc>> = nodes.iter().filter_map(|n| n.next_at).collect();
            // A node without a schedule joins an existing schedule rather than
            // starting its own early run against the same address
            let due: Vec<ProbeCandidate> = nodes
                .into_iter()
                .filter(|n| match n.next_at {
                    Some(next) => next <= now,
                    None => scheduled.iter().all(|next| *next <= now),
                })
                .collect();
            if due.is_empty() {
                continue;
            }
            let group_first_at = due.iter().filter_map(|n| n.first_at).min().unwrap_or(now);
            pending.push(Pending {
                target,
                group_first_at,
                queue: due,
            });
        }

        // Provider order: least recently served first, oldest account breaks ties
        let mut providers: Vec<String> = pending
            .iter()
            .flat_map(|p| p.queue.iter().map(|n| n.bourse_provider_id.clone()))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        let oldest: HashMap<String, DateTime<Utc>> = {
            let mut oldest: HashMap<String, DateTime<Utc>> = HashMap::new();
            for node in pending.iter().flat_map(|p| p.queue.iter()) {
                oldest
                    .entry(node.bourse_provider_id.clone())
                    .and_modify(|t| *t = (*t).min(node.created_at))
                    .or_insert(node.created_at);
            }
            oldest
        };
        providers.sort_by_key(|provider| {
            (
                state.last_served.get(provider).copied(),
                oldest.get(provider).copied(),
                provider.clone(),
            )
        });

        let mut global_left =
            (self.limits.rate_per_minute as usize).saturating_sub(state.started.len());
        let mut per_provider: HashMap<String, u32> = HashMap::new();
        let mut selected: BTreeMap<(String, u16), TargetGroup> = BTreeMap::new();

        // One node per provider per pass
        'passes: loop {
            let mut progressed = false;
            for provider in &providers {
                if global_left == 0 {
                    break 'passes;
                }
                if per_provider.get(provider).copied().unwrap_or(0)
                    >= self.limits.per_provider_in_flight
                {
                    continue;
                }
                // The provider's next node whose target and /24 still have budget
                let pick = pending.iter_mut().find_map(|p| {
                    let position = p
                        .queue
                        .iter()
                        .position(|n| &n.bourse_provider_id == provider)?;
                    let subnet = subnet_24(&p.target.0);
                    let in_subnet = state
                        .started
                        .iter()
                        .filter(|(_, _, s)| *s == subnet)
                        .count();
                    if in_subnet >= self.limits.per_subnet_per_minute as usize {
                        return None;
                    }
                    Some((p.target.clone(), p.group_first_at, p.queue.remove(position)))
                });
                let Some((target, group_first_at, node)) = pick else {
                    continue;
                };
                *per_provider.entry(provider.clone()).or_insert(0) += 1;
                global_left -= 1;
                progressed = true;
                state
                    .started
                    .push((now, provider.clone(), subnet_24(&target.0)));
                state.last_served.insert(provider.clone(), now);
                selected
                    .entry(target.clone())
                    .or_insert_with(|| TargetGroup {
                        group_first_at,
                        nodes: Vec::new(),
                    })
                    .nodes
                    .push(node);
            }
            if !progressed {
                break;
            }
        }
        selected.into_values().collect()
    }

    /// Try one target's selected nodes in turn; stop at the first success.
    /// Returns (claims reported, nodes claimed).
    async fn run_target(&self, group: TargetGroup, now: DateTime<Utc>) -> (usize, Vec<NodeId>) {
        let mut reported = 0;
        let mut claimed = Vec::new();
        for node in group.nodes {
            let result = self.prober.probe(node.node_id).await;
            if result == ProbeResult::Fault {
                continue;
            }
            if let Err(e) = self
                .persistence
                .record_claim_probe_attempt(node.node_id, group.group_first_at, now)
                .await
            {
                error!(node_id = %node.node_id, error = %e, "Failed to record a claim probe attempt");
            }
            if result != ProbeResult::Success {
                continue;
            }
            match self.reporter.report_claim(node.node_id, Utc::now()).await {
                Ok(NodeClaimOutcome::Claimed) | Ok(NodeClaimOutcome::AlreadyClaimed) => {
                    reported += 1;
                    claimed.push(node.node_id);
                    info!(node_id = %node.node_id, "Claim probe passed; the address is claimed");
                    break;
                }
                Ok(NodeClaimOutcome::AddressConflict) => {
                    reported += 1;
                    warn!(
                        node_id = %node.node_id,
                        "Claim probe passed but the address is held by another node"
                    );
                    // Another node holds the address; trying the other
                    // declarations of this target would reach the same answer
                    break;
                }
                Err(e) => {
                    warn!(node_id = %node.node_id, error = %e, "Failed to report a claim probe");
                }
            }
        }
        (reported, claimed)
    }
}

struct TargetGroup {
    group_first_at: DateTime<Utc>,
    nodes: Vec<ProbeCandidate>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::directory::store::tests::{node_for, persistence, snapshot};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FakeProber {
        /// Nodes whose login succeeds
        accepting: Mutex<HashSet<NodeId>>,
        calls: Mutex<Vec<NodeId>>,
    }

    impl FakeProber {
        fn new(accepting: Vec<NodeId>) -> Arc<Self> {
            Arc::new(Self {
                accepting: Mutex::new(accepting.into_iter().collect()),
                calls: Mutex::new(Vec::new()),
            })
        }
    }

    #[async_trait]
    impl ClaimProber for FakeProber {
        async fn probe(&self, node_id: NodeId) -> ProbeResult {
            self.calls.lock().unwrap().push(node_id);
            if self.accepting.lock().unwrap().contains(&node_id) {
                ProbeResult::Success
            } else {
                ProbeResult::Failed
            }
        }
    }

    struct FakeReporter {
        outcome: NodeClaimOutcome,
        reports: AtomicUsize,
    }

    #[async_trait]
    impl ClaimReporter for FakeReporter {
        async fn report_claim(
            &self,
            _node_id: NodeId,
            _at: DateTime<Utc>,
        ) -> Result<NodeClaimOutcome> {
            self.reports.fetch_add(1, Ordering::SeqCst);
            Ok(self.outcome)
        }
    }

    fn reporter(outcome: NodeClaimOutcome) -> Arc<FakeReporter> {
        Arc::new(FakeReporter {
            outcome,
            reports: AtomicUsize::new(0),
        })
    }

    fn limits() -> ProbeLimits {
        ProbeLimits {
            rate_per_minute: 60,
            per_provider_in_flight: 4,
            per_subnet_per_minute: 2,
        }
    }

    fn scheduler(
        p: &Arc<SimplePersistence>,
        prober: Arc<FakeProber>,
        reporter: Arc<FakeReporter>,
        limits: ProbeLimits,
    ) -> ClaimProbeScheduler {
        ClaimProbeScheduler::new(p.clone(), prober, reporter, limits, Arc::new(Notify::new()))
    }

    async fn candidates_only(p: &SimplePersistence, nodes: Vec<crate::directory::DirectoryNode>) {
        p.apply_directory_snapshot(&snapshot(1, vec![], nodes), Utc::now())
            .await
            .unwrap();
    }

    #[test]
    fn the_probe_runs_one_fixed_command_with_pinned_options() {
        let target = NodeSshTarget {
            key_path: "/data/ssh/nodes/n/id_ed25519".into(),
            cert_path: "/data/ssh/nodes/n/id_ed25519-cert.pub".into(),
            username: "basilica".into(),
            ip: "203.0.113.7".into(),
            port: 2222,
            host_key_alias: "node-n".into(),
        };
        let argv = claim_probe_argv(&target, Path::new("/data/ssh/known_hosts")).unwrap();

        for expected in [
            "StrictHostKeyChecking=yes",
            "UserKnownHostsFile=/data/ssh/known_hosts",
            "GlobalKnownHostsFile=/dev/null",
            "HostKeyAlias=node-n",
            "IdentitiesOnly=yes",
            "CertificateFile=/data/ssh/nodes/n/id_ed25519-cert.pub",
            "BatchMode=yes",
            "ClearAllForwardings=yes",
            "ForwardAgent=no",
            "PasswordAuthentication=no",
        ] {
            assert!(
                argv.iter().any(|a| a == expected),
                "missing {expected}: {argv:?}"
            );
        }
        assert!(argv
            .windows(2)
            .any(|w| w == ["-i", "/data/ssh/nodes/n/id_ed25519"]));
        assert!(argv.windows(2).any(|w| w == ["-p", "2222"]));
        // The destination and the single command come last
        let tail: Vec<&str> = argv.iter().rev().take(2).map(String::as_str).collect();
        assert_eq!(tail, vec!["true", "basilica@203.0.113.7"]);
        // No tty, no stdin, no forwarding flags
        assert!(argv.contains(&"-T".to_string()) && argv.contains(&"-n".to_string()));
        for forbidden in ["-L", "-R", "-D", "-A", "-t", "-W"] {
            assert!(!argv.contains(&forbidden.to_string()), "{forbidden}");
        }
        assert_eq!(argv.iter().filter(|a| a.as_str() == "true").count(), 1);
    }

    #[test]
    fn hostile_targets_never_reach_the_ssh_argv() {
        let base = NodeSshTarget {
            key_path: "/k".into(),
            cert_path: "/c".into(),
            username: "basilica".into(),
            ip: "203.0.113.7".into(),
            port: 22,
            host_key_alias: "node-n".into(),
        };
        let known_hosts = Path::new("/kh");
        for user in [
            "-oProxyCommand=evil",
            "root; reboot",
            "a b",
            "",
            "Root",
            "$(id)",
        ] {
            let mut target = base.clone();
            target.username = user.to_string();
            assert!(claim_probe_argv(&target, known_hosts).is_err(), "{user}");
        }
        for ip in [
            "example.com",
            "::1",
            "203.0.113.7 -oProxyCommand=x",
            "-1.2.3.4",
            "",
        ] {
            let mut target = base.clone();
            target.ip = ip.to_string();
            assert!(claim_probe_argv(&target, known_hosts).is_err(), "{ip}");
        }
        let mut target = base;
        target.port = 0;
        assert!(claim_probe_argv(&target, known_hosts).is_err());
    }

    #[test]
    fn the_schedule_is_fifteen_minutes_for_a_day_then_hourly() {
        let first = Utc::now();
        assert_eq!(next_probe_interval(first, first), Duration::minutes(15));
        assert_eq!(
            next_probe_interval(first, first + Duration::hours(23)),
            Duration::minutes(15)
        );
        assert_eq!(
            next_probe_interval(first, first + Duration::hours(25)),
            Duration::hours(1)
        );
    }

    #[tokio::test]
    async fn a_successful_probe_reports_the_claim_once() {
        let p = Arc::new(persistence().await);
        let node = node_for("auth0|a", "203.0.113.10");
        candidates_only(&p, vec![node.clone()]).await;
        let prober = FakeProber::new(vec![node.node_id]);
        let reporter = reporter(NodeClaimOutcome::Claimed);
        let scheduler = scheduler(&p, prober.clone(), reporter.clone(), limits());

        let report = scheduler.run_cycle(Utc::now()).await.unwrap();

        assert_eq!(report.probes_started, 1);
        assert_eq!(report.claimed, vec![node.node_id]);
        assert_eq!(reporter.reports.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_failed_probe_reports_nothing_and_waits_fifteen_minutes() {
        let p = Arc::new(persistence().await);
        let node = node_for("auth0|a", "203.0.113.10");
        candidates_only(&p, vec![node.clone()]).await;
        let reporter = reporter(NodeClaimOutcome::Claimed);
        let scheduler = scheduler(&p, FakeProber::new(vec![]), reporter.clone(), limits());
        let now = Utc::now();

        scheduler.run_cycle(now).await.unwrap();

        assert_eq!(reporter.reports.load(Ordering::SeqCst), 0);
        // Not due again a minute later, due after the interval
        let again = scheduler
            .run_cycle(now + Duration::minutes(1))
            .await
            .unwrap();
        assert_eq!(again.probes_started, 0);
        let later = scheduler
            .run_cycle(now + Duration::minutes(16))
            .await
            .unwrap();
        assert_eq!(later.probes_started, 1);
        let attempts: i64 = sqlx::query_scalar("SELECT claim_probe_attempts FROM nodes")
            .fetch_one(p.pool())
            .await
            .unwrap();
        assert_eq!(attempts, 2);
    }

    #[tokio::test]
    async fn every_declaration_of_one_address_shares_one_schedule() {
        let p = Arc::new(persistence().await);
        // Three accounts declare the same address; only the third controls it
        let a = node_for("auth0|a", "203.0.113.10");
        let b = node_for("auth0|b", "203.0.113.10");
        let c = node_for("auth0|c", "203.0.113.10");
        candidates_only(&p, vec![a.clone(), b.clone(), c.clone()]).await;
        let prober = FakeProber::new(vec![c.node_id]);
        let reporter = reporter(NodeClaimOutcome::Claimed);
        // Lift the /24 cap so one run can try every declaration
        let wide = ProbeLimits {
            per_subnet_per_minute: 10,
            ..limits()
        };
        let scheduler = scheduler(&p, prober.clone(), reporter.clone(), wide);

        let report = scheduler.run_cycle(Utc::now()).await.unwrap();

        assert_eq!(report.claimed, vec![c.node_id]);
        // Each declaration was tried once, in one run against one address
        let calls = prober.calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 3);
        assert_eq!(reporter.reports.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn the_subnet_cap_holds_per_minute() {
        let p = Arc::new(persistence().await);
        // Four different addresses in one /24 (cap: 2 per minute)
        let nodes: Vec<_> = (10..14)
            .map(|i| node_for(&format!("auth0|p{i}"), &format!("203.0.113.{i}")))
            .collect();
        candidates_only(&p, nodes).await;
        let prober = FakeProber::new(vec![]);
        let scheduler = scheduler(
            &p,
            prober.clone(),
            reporter(NodeClaimOutcome::Claimed),
            limits(),
        );
        let now = Utc::now();

        let first = scheduler.run_cycle(now).await.unwrap();
        assert_eq!(first.probes_started, 2);
        // Within the same minute nothing more starts toward the /24
        let second = scheduler
            .run_cycle(now + Duration::seconds(10))
            .await
            .unwrap();
        assert_eq!(second.probes_started, 0);
        // A minute later the remaining two go
        let third = scheduler
            .run_cycle(now + Duration::seconds(61))
            .await
            .unwrap();
        assert_eq!(third.probes_started, 2);
    }

    #[tokio::test]
    async fn the_global_rate_cap_holds_and_serves_accounts_round_robin() {
        let p = Arc::new(persistence().await);
        // Six accounts in six different /24s, only 3 probes per minute globally
        let nodes: Vec<_> = (1..=6)
            .map(|i| node_for(&format!("auth0|p{i}"), &format!("198.51.{i}.10")))
            .collect();
        candidates_only(&p, nodes.clone()).await;
        let prober = FakeProber::new(vec![]);
        let tight = ProbeLimits {
            rate_per_minute: 3,
            ..limits()
        };
        let scheduler = scheduler(
            &p,
            prober.clone(),
            reporter(NodeClaimOutcome::Claimed),
            tight,
        );
        let now = Utc::now();

        let first = scheduler.run_cycle(now).await.unwrap();
        assert_eq!(first.probes_started, 3);
        let second = scheduler
            .run_cycle(now + Duration::seconds(30))
            .await
            .unwrap();
        assert_eq!(second.probes_started, 0);
        // The next minute serves the accounts that were not served yet
        let third = scheduler
            .run_cycle(now + Duration::seconds(61))
            .await
            .unwrap();
        assert_eq!(third.probes_started, 3);
        let calls = prober.calls.lock().unwrap().clone();
        let distinct: HashSet<_> = calls.iter().collect();
        assert_eq!(
            distinct.len(),
            6,
            "every account was served once before any twice"
        );
    }

    #[tokio::test]
    async fn one_provider_cannot_take_more_than_its_in_flight_share() {
        let p = Arc::new(persistence().await);
        // One account with eight unclaimed nodes in distinct /24s
        let nodes: Vec<_> = (1..=8)
            .map(|i| node_for("auth0|busy", &format!("198.51.{i}.10")))
            .collect();
        candidates_only(&p, nodes).await;
        let scheduler = scheduler(
            &p,
            FakeProber::new(vec![]),
            reporter(NodeClaimOutcome::Claimed),
            limits(),
        );

        let report = scheduler.run_cycle(Utc::now()).await.unwrap();

        assert_eq!(report.probes_started, 4);
    }

    #[tokio::test]
    async fn many_accounts_get_no_more_than_one_probe_each_before_others_are_served() {
        let p = Arc::new(persistence().await);
        // A flood of accounts and one genuine owner, a single probe slot
        let mut nodes: Vec<_> = (1..=20)
            .map(|i| node_for(&format!("auth0|sybil{i}"), &format!("198.51.{i}.10")))
            .collect();
        let genuine = node_for("auth0|zzz-genuine", "192.0.2.10");
        nodes.push(genuine.clone());
        candidates_only(&p, nodes).await;
        let prober = FakeProber::new(vec![genuine.node_id]);
        let one_slot = ProbeLimits {
            rate_per_minute: 1,
            ..limits()
        };
        let scheduler = scheduler(
            &p,
            prober.clone(),
            reporter(NodeClaimOutcome::Claimed),
            one_slot,
        );
        let mut now = Utc::now();

        // Within 22 minutes of one-slot cycles every account has been served
        // once, the genuine one included, whatever its age
        for _ in 0..22 {
            scheduler.run_cycle(now).await.unwrap();
            now += Duration::seconds(61);
        }
        let calls = prober.calls.lock().unwrap().clone();
        assert!(calls.contains(&genuine.node_id));
    }

    #[tokio::test]
    async fn probes_stop_after_the_lifetime_budget_until_asked_again() {
        let p = Arc::new(persistence().await);
        let node = node_for("auth0|a", "203.0.113.10");
        candidates_only(&p, vec![node.clone()]).await;
        sqlx::query("UPDATE nodes SET claim_probe_attempts = 300")
            .execute(p.pool())
            .await
            .unwrap();
        let prober = FakeProber::new(vec![node.node_id]);
        let scheduler = scheduler(
            &p,
            prober.clone(),
            reporter(NodeClaimOutcome::Claimed),
            limits(),
        );

        let report = scheduler.run_cycle(Utc::now()).await.unwrap();
        assert_eq!(report.probes_started, 0);
        assert!(prober.calls.lock().unwrap().is_empty());

        // The provider asked again: the next snapshot carries the request time
        // and the budget reopens
        let mut asked = node.clone();
        asked.probe_requested_at = Some(Utc::now());
        p.apply_directory_snapshot(&snapshot(2, vec![], vec![asked.clone()]), Utc::now())
            .await
            .unwrap();
        let report = scheduler.run_cycle(Utc::now()).await.unwrap();
        assert_eq!(report.probes_started, 1);

        // The same request seen again does not reopen a budget spent since
        sqlx::query("UPDATE nodes SET claim_probe_attempts = 300")
            .execute(p.pool())
            .await
            .unwrap();
        p.apply_directory_snapshot(&snapshot(3, vec![], vec![asked]), Utc::now())
            .await
            .unwrap();
        let attempts: i64 = sqlx::query_scalar("SELECT claim_probe_attempts FROM nodes")
            .fetch_one(p.pool())
            .await
            .unwrap();
        assert_eq!(attempts, 300);
    }

    #[tokio::test]
    async fn an_older_account_with_a_newer_node_wins_the_tie() {
        let p = Arc::new(persistence().await);
        let mut young = node_for("auth0|a-young", "198.51.1.10");
        young.provider_created_at = Utc::now() - Duration::days(1);
        let mut old = node_for("auth0|z-old", "198.51.2.10");
        old.provider_created_at = Utc::now() - Duration::days(400);
        candidates_only(&p, vec![young.clone(), old.clone()]).await;
        let prober = FakeProber::new(vec![]);
        let one_slot = ProbeLimits {
            rate_per_minute: 1,
            ..limits()
        };
        let scheduler = scheduler(
            &p,
            prober.clone(),
            reporter(NodeClaimOutcome::Claimed),
            one_slot,
        );

        scheduler.run_cycle(Utc::now()).await.unwrap();

        let calls = prober.calls.lock().unwrap().clone();
        assert_eq!(calls, vec![old.node_id]);
    }

    #[tokio::test]
    async fn probes_stop_after_seven_days() {
        let p = Arc::new(persistence().await);
        let node = node_for("auth0|a", "203.0.113.10");
        candidates_only(&p, vec![node.clone()]).await;
        let now = Utc::now();
        sqlx::query("UPDATE nodes SET claim_probe_attempts = 50, claim_probe_first_at = ?, claim_probe_next_at = ?")
            .bind(ts(now - Duration::days(8)))
            .bind(ts(now - Duration::days(1)))
            .execute(p.pool())
            .await
            .unwrap();
        let scheduler = scheduler(
            &p,
            FakeProber::new(vec![]),
            reporter(NodeClaimOutcome::Claimed),
            limits(),
        );
        assert_eq!(scheduler.run_cycle(now).await.unwrap().probes_started, 0);
    }

    #[tokio::test]
    async fn pending_suspended_and_claimed_nodes_are_never_probed() {
        let p = Arc::new(persistence().await);
        let mut pending = node_for("auth0|pending", "203.0.113.20");
        pending.provider_status = basilica_common::bourse::ProviderStatus::Pending;
        let mut suspended = node_for("auth0|suspended", "203.0.113.21");
        suspended.provider_status = basilica_common::bourse::ProviderStatus::Suspended;
        let claimed = node_for("auth0|claimed", "203.0.113.22");
        let mut retired = node_for("auth0|retired", "203.0.113.23");
        retired.lifecycle = basilica_common::bourse::NodeLifecycle::Retired;
        p.apply_directory_snapshot(
            &snapshot(1, vec![claimed], vec![pending, suspended, retired]),
            Utc::now(),
        )
        .await
        .unwrap();
        let prober = FakeProber::new(vec![]);
        let scheduler = scheduler(
            &p,
            prober.clone(),
            reporter(NodeClaimOutcome::Claimed),
            limits(),
        );

        let report = scheduler.run_cycle(Utc::now()).await.unwrap();

        assert_eq!(report.probes_started, 0);
        assert!(prober.calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn an_address_conflict_stops_the_run_for_that_target() {
        let p = Arc::new(persistence().await);
        let a = node_for("auth0|a", "203.0.113.10");
        let b = node_for("auth0|b", "203.0.113.10");
        candidates_only(&p, vec![a.clone(), b.clone()]).await;
        let prober = FakeProber::new(vec![a.node_id, b.node_id]);
        let reporter = reporter(NodeClaimOutcome::AddressConflict);
        let wide = ProbeLimits {
            per_subnet_per_minute: 10,
            ..limits()
        };
        let scheduler = scheduler(&p, prober, reporter.clone(), wide);

        let report = scheduler.run_cycle(Utc::now()).await.unwrap();

        assert!(report.claimed.is_empty());
        assert_eq!(reporter.reports.load(Ordering::SeqCst), 1);
    }
}
