//! DST execution drivers (`run_dst`, `run_dst_async`) and anti-gaming enforcement.

use std::collections::BTreeMap;

use super::clock::{Clock, SimClock};
use super::fault::{FaultInjector, FaultPlan};
use super::id::SimIdGen;
use super::invariant::{InvariantFailure, InvariantSet};
use super::rng::SimRng;
use super::seed::SeedConfig;
use super::trace::TraceLog;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RunMode {
    #[default]
    FaultInjection,
    Property,
}

#[derive(Debug, Clone)]
pub struct DstOptions {
    pub mode: RunMode,
    pub fault_plan: FaultPlan,
    pub trace_capacity: usize,
    pub sweep_known_findings: BTreeMap<String, u32>,
}

impl Default for DstOptions {
    fn default() -> Self {
        Self {
            mode: RunMode::FaultInjection,
            fault_plan: FaultPlan::standard(),
            trace_capacity: 256,
            sweep_known_findings: BTreeMap::new(),
        }
    }
}

impl DstOptions {
    pub fn property() -> Self {
        Self {
            mode: RunMode::Property,
            fault_plan: FaultPlan::none(),
            ..Self::default()
        }
    }

    pub fn with_mode(mut self, mode: RunMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn with_fault_plan(mut self, fault_plan: FaultPlan) -> Self {
        self.fault_plan = fault_plan;
        self
    }

    pub fn with_trace_capacity(mut self, capacity: usize) -> Self {
        self.trace_capacity = capacity.max(1);
        self
    }

    pub fn with_known_finding(mut self, invariant_name: impl Into<String>, issue: u32) -> Self {
        assert!(
            issue > 0,
            "DstOptions::with_known_finding requires a positive GitHub issue number"
        );
        self.sweep_known_findings
            .insert(invariant_name.into(), issue);
        self
    }
}

#[derive(Debug)]
pub struct DstContext {
    pub seed: u64,
    pub rng: SimRng,
    pub clock: SimClock,
    pub ids: SimIdGen,
    pub faults: FaultInjector,
    pub trace: TraceLog,
    pub invariants: InvariantSet,
}

impl DstContext {
    pub fn new(seed: u64, options: &DstOptions) -> Self {
        let rng = SimRng::from_seed(seed);
        let ids = SimIdGen::from_rng(rng.fork("basilica-dst-idgen"));
        let mut invariants = InvariantSet::new();
        for (name, &issue) in &options.sweep_known_findings {
            invariants.known_finding(name.clone(), issue);
        }
        Self {
            seed,
            rng,
            clock: SimClock::new(),
            ids,
            faults: FaultInjector::new(options.fault_plan),
            trace: TraceLog::with_capacity(options.trace_capacity),
            invariants,
        }
    }

    pub fn record_event(&mut self, tag: impl Into<String>, detail: impl Into<String>) {
        self.trace.record(self.clock.now_ms(), tag, detail);
    }

    pub fn check<F>(&mut self, name: &str, condition: bool, detail_fn: F)
    where
        F: FnOnce() -> String,
    {
        self.invariants.check_with(name, condition, detail_fn);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DstReport {
    pub suite: String,
    pub seeds_executed: usize,
    pub total_faults_injected: u64,
    pub total_invariants_checked: u64,
    pub trace_hashes: Vec<(u64, String)>,
}

fn validate_seed_outcome(
    suite: &str,
    options: &DstOptions,
    ctx: &DstContext,
    sweep_reproduced: &mut BTreeMap<String, u64>,
) -> (u64, u64, String) {
    let checks = ctx.invariants.checks_executed();
    assert!(
        checks >= 1,
        "DST suite '{suite}' seed {} executed 0 invariant checks (anti-gaming guard: >=1 required)\n{}",
        ctx.seed,
        ctx.trace.format_failure_dump(suite, ctx.seed, 32)
    );

    let faults = ctx.faults.faults_injected();
    if options.mode == RunMode::FaultInjection {
        assert!(
            faults >= 1,
            "DST suite '{suite}' seed {} injected 0 faults in FaultInjection mode \
             (inject >=1 fault or explicitly opt into RunMode::Property)\n{}",
            ctx.seed,
            ctx.trace.format_failure_dump(suite, ctx.seed, 32)
        );
    }

    if options.sweep_known_findings.is_empty() {
        if let Err(err) = ctx.invariants.finalize() {
            panic!(
                "DST suite '{suite}' failed on seed {}:\n{err}\n{}",
                ctx.seed,
                ctx.trace.format_failure_dump(suite, ctx.seed, 32)
            );
        }
    } else {
        match ctx.invariants.finalize_unexpected_only() {
            Ok(reproduced) => {
                for name in reproduced {
                    *sweep_reproduced.entry(name).or_insert(0) += 1;
                }
            }
            Err(err) => {
                panic!(
                    "DST suite '{suite}' failed on seed {}:\n{err}\n{}",
                    ctx.seed,
                    ctx.trace.format_failure_dump(suite, ctx.seed, 32)
                );
            }
        }
        if let Err(InvariantFailure::StaleKnownFindings(stale)) = ctx.invariants.finalize() {
            let non_sweep_stale: Vec<_> = stale
                .into_iter()
                .filter(|(name, _)| !options.sweep_known_findings.contains_key(name))
                .collect();
            assert!(
                non_sweep_stale.is_empty(),
                "DST suite '{suite}' seed {} had stale per-seed known_finding(s): {non_sweep_stale:?}\n{}",
                ctx.seed,
                ctx.trace.format_failure_dump(suite, ctx.seed, 32)
            );
        }
    }

    (faults, checks, ctx.trace.trace_hash())
}

fn validate_sweep_known_findings(
    suite: &str,
    options: &DstOptions,
    sweep_reproduced: &BTreeMap<String, u64>,
) {
    let stale: Vec<_> = options
        .sweep_known_findings
        .iter()
        .filter(|(name, _)| sweep_reproduced.get(*name).copied().unwrap_or(0) == 0)
        .collect();
    assert!(
        stale.is_empty(),
        "DST suite '{suite}' sweep completed with stale known_finding suppression(s) that never reproduced: {stale:?}"
    );
}

pub fn run_dst<F>(name: &str, config: SeedConfig, f: F) -> DstReport
where
    F: FnMut(&mut DstContext),
{
    run_dst_with_options(name, config, DstOptions::default(), f)
}

pub fn run_dst_with_options<F>(
    name: &str,
    config: SeedConfig,
    options: DstOptions,
    mut f: F,
) -> DstReport
where
    F: FnMut(&mut DstContext),
{
    let seeds = config.seeds().to_vec();
    assert!(
        !seeds.is_empty(),
        "DST suite '{name}' configured with 0 seeds"
    );

    let mut total_faults = 0u64;
    let mut total_checks = 0u64;
    let mut trace_hashes = Vec::with_capacity(seeds.len());
    let mut sweep_reproduced = BTreeMap::new();

    for &seed in &seeds {
        let mut ctx = DstContext::new(seed, &options);
        f(&mut ctx);
        let (faults, checks, hash) =
            validate_seed_outcome(name, &options, &ctx, &mut sweep_reproduced);
        total_faults += faults;
        total_checks += checks;
        if config.print_trace_hash() {
            println!("BASILICA_DST_TRACE_HASH suite={name} seed={seed} hash={hash}");
        }
        trace_hashes.push((seed, hash));
    }

    assert_eq!(
        trace_hashes.len(),
        config.expected_seed_count(),
        "DST suite '{name}' did not execute every configured seed"
    );
    validate_sweep_known_findings(name, &options, &sweep_reproduced);

    DstReport {
        suite: name.to_owned(),
        seeds_executed: trace_hashes.len(),
        total_faults_injected: total_faults,
        total_invariants_checked: total_checks,
        trace_hashes,
    }
}

pub async fn run_dst_async<F, Fut>(name: &str, config: SeedConfig, f: F) -> DstReport
where
    F: FnMut(DstContext) -> Fut,
    Fut: std::future::Future<Output = DstContext>,
{
    run_dst_async_with_options(name, config, DstOptions::default(), f).await
}

pub async fn run_dst_async_with_options<F, Fut>(
    name: &str,
    config: SeedConfig,
    options: DstOptions,
    mut f: F,
) -> DstReport
where
    F: FnMut(DstContext) -> Fut,
    Fut: std::future::Future<Output = DstContext>,
{
    let seeds = config.seeds().to_vec();
    assert!(
        !seeds.is_empty(),
        "DST suite '{name}' configured with 0 seeds"
    );

    let mut total_faults = 0u64;
    let mut total_checks = 0u64;
    let mut trace_hashes = Vec::with_capacity(seeds.len());
    let mut sweep_reproduced = BTreeMap::new();

    for &seed in &seeds {
        let ctx = DstContext::new(seed, &options);
        let ctx = f(ctx).await;
        let (faults, checks, hash) =
            validate_seed_outcome(name, &options, &ctx, &mut sweep_reproduced);
        total_faults += faults;
        total_checks += checks;
        if config.print_trace_hash() {
            println!("BASILICA_DST_TRACE_HASH suite={name} seed={seed} hash={hash}");
        }
        trace_hashes.push((seed, hash));
    }

    assert_eq!(
        trace_hashes.len(),
        config.expected_seed_count(),
        "DST suite '{name}' did not execute every configured seed"
    );
    validate_sweep_known_findings(name, &options, &sweep_reproduced);

    DstReport {
        suite: name.to_owned(),
        seeds_executed: trace_hashes.len(),
        total_faults_injected: total_faults,
        total_invariants_checked: total_checks,
        trace_hashes,
    }
}

pub fn verify_finding_reproduces<F>(issue: u32, seed: u64, expected_invariant: &str, mut f: F)
where
    F: FnMut(&mut DstContext),
{
    assert!(
        issue > 0,
        "assert_finding_reproduces! requires a positive numeric issue id (never 0 or #TBD)"
    );
    let options = DstOptions::default();
    let mut ctx = DstContext::new(seed, &options);
    f(&mut ctx);
    assert!(
        ctx.invariants.checks_executed() >= 1,
        "Finding #{issue} (seed {seed}) executed 0 invariant checks"
    );
    assert!(
        ctx.invariants.violated(expected_invariant),
        "Finding #{issue} (seed {seed}) did NOT violate expected invariant '{expected_invariant}'! \
         If the production bug is now fixed, convert this to a passing regression test.\n{}",
        ctx.trace
            .format_failure_dump(&format!("finding_{issue}"), seed, 32)
    );
}

pub async fn verify_finding_reproduces_async<F, Fut>(
    issue: u32,
    seed: u64,
    expected_invariant: &str,
    mut f: F,
) where
    F: FnMut(DstContext) -> Fut,
    Fut: std::future::Future<Output = DstContext>,
{
    assert!(
        issue > 0,
        "assert_finding_reproduces_async! requires a positive numeric issue id (never 0 or #TBD)"
    );
    let options = DstOptions::default();
    let ctx = DstContext::new(seed, &options);
    let ctx = f(ctx).await;
    assert!(
        ctx.invariants.checks_executed() >= 1,
        "Finding #{issue} (seed {seed}) executed 0 invariant checks"
    );
    assert!(
        ctx.invariants.violated(expected_invariant),
        "Finding #{issue} (seed {seed}) did NOT violate expected invariant '{expected_invariant}'! \
         If the production bug is now fixed, convert this to a passing regression test.\n{}",
        ctx.trace
            .format_failure_dump(&format!("finding_{issue}"), seed, 32)
    );
}
