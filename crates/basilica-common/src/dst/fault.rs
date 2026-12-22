//! Deterministic fault injection plan and fault counter tracking.

use std::sync::{Arc, Mutex};

use super::rng::SimRng;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FaultKind {
    Drop,
    Duplicate,
    Reorder,
    Partition,
    LatencyMs(u64),
    PartialWrite { max_bytes: usize },
    CrashRestart,
    AmbiguousTimeoutAfterCommit,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FaultCounts {
    pub drop: u64,
    pub duplicate: u64,
    pub reorder: u64,
    pub partition: u64,
    pub latency: u64,
    pub partial_write: u64,
    pub crash_restart: u64,
    pub ambiguous_timeout_after_commit: u64,
}

impl FaultCounts {
    pub fn total(&self) -> u64 {
        self.drop
            + self.duplicate
            + self.reorder
            + self.partition
            + self.latency
            + self.partial_write
            + self.crash_restart
            + self.ambiguous_timeout_after_commit
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaultPlan {
    pub drop_permille: u16,
    pub duplicate_permille: u16,
    pub reorder_permille: u16,
    pub partition_permille: u16,
    pub latency_permille: u16,
    pub max_latency_ms: u64,
    pub partial_write_permille: u16,
    pub crash_restart_permille: u16,
    pub ambiguous_timeout_after_commit_permille: u16,
}

impl Default for FaultPlan {
    fn default() -> Self {
        Self::standard()
    }
}

impl FaultPlan {
    pub const fn none() -> Self {
        Self {
            drop_permille: 0,
            duplicate_permille: 0,
            reorder_permille: 0,
            partition_permille: 0,
            latency_permille: 0,
            max_latency_ms: 0,
            partial_write_permille: 0,
            crash_restart_permille: 0,
            ambiguous_timeout_after_commit_permille: 0,
        }
    }

    pub const fn standard() -> Self {
        Self {
            drop_permille: 100,
            duplicate_permille: 100,
            reorder_permille: 150,
            partition_permille: 50,
            latency_permille: 250,
            max_latency_ms: 500,
            partial_write_permille: 50,
            crash_restart_permille: 50,
            ambiguous_timeout_after_commit_permille: 75,
        }
    }

    pub const fn aggressive() -> Self {
        Self {
            drop_permille: 250,
            duplicate_permille: 250,
            reorder_permille: 300,
            partition_permille: 150,
            latency_permille: 500,
            max_latency_ms: 2_000,
            partial_write_permille: 150,
            crash_restart_permille: 150,
            ambiguous_timeout_after_commit_permille: 200,
        }
    }

    pub const fn with_drop_permille(mut self, permille: u16) -> Self {
        self.drop_permille = permille;
        self
    }

    pub const fn with_duplicate_permille(mut self, permille: u16) -> Self {
        self.duplicate_permille = permille;
        self
    }

    pub const fn with_reorder_permille(mut self, permille: u16) -> Self {
        self.reorder_permille = permille;
        self
    }

    pub const fn with_partition_permille(mut self, permille: u16) -> Self {
        self.partition_permille = permille;
        self
    }

    pub const fn with_latency(mut self, permille: u16, max_latency_ms: u64) -> Self {
        self.latency_permille = permille;
        self.max_latency_ms = max_latency_ms;
        self
    }

    pub const fn with_partial_write_permille(mut self, permille: u16) -> Self {
        self.partial_write_permille = permille;
        self
    }

    pub const fn with_crash_restart_permille(mut self, permille: u16) -> Self {
        self.crash_restart_permille = permille;
        self
    }

    pub const fn with_ambiguous_timeout_after_commit_permille(mut self, permille: u16) -> Self {
        self.ambiguous_timeout_after_commit_permille = permille;
        self
    }
}

#[derive(Debug, Clone)]
pub struct FaultInjector {
    plan: FaultPlan,
    counts: Arc<Mutex<FaultCounts>>,
}

impl Default for FaultInjector {
    fn default() -> Self {
        Self::new(FaultPlan::standard())
    }
}

impl FaultInjector {
    pub fn new(plan: FaultPlan) -> Self {
        Self {
            plan,
            counts: Arc::new(Mutex::new(FaultCounts::default())),
        }
    }

    pub fn plan(&self) -> &FaultPlan {
        &self.plan
    }

    pub fn faults_injected(&self) -> u64 {
        self.counts
            .lock()
            .expect("FaultInjector mutex poisoned")
            .total()
    }

    pub fn counts(&self) -> FaultCounts {
        *self.counts.lock().expect("FaultInjector mutex poisoned")
    }

    pub fn record_fault(&self, kind: FaultKind) {
        let mut guard = self.counts.lock().expect("FaultInjector mutex poisoned");
        match kind {
            FaultKind::Drop => guard.drop += 1,
            FaultKind::Duplicate => guard.duplicate += 1,
            FaultKind::Reorder => guard.reorder += 1,
            FaultKind::Partition => guard.partition += 1,
            FaultKind::LatencyMs(_) => guard.latency += 1,
            FaultKind::PartialWrite { .. } => guard.partial_write += 1,
            FaultKind::CrashRestart => guard.crash_restart += 1,
            FaultKind::AmbiguousTimeoutAfterCommit => guard.ambiguous_timeout_after_commit += 1,
        }
    }

    pub fn maybe_drop(&self, rng: &mut SimRng) -> bool {
        if rng.chance_permille(self.plan.drop_permille) {
            self.record_fault(FaultKind::Drop);
            true
        } else {
            false
        }
    }

    pub fn maybe_duplicate(&self, rng: &mut SimRng) -> bool {
        if rng.chance_permille(self.plan.duplicate_permille) {
            self.record_fault(FaultKind::Duplicate);
            true
        } else {
            false
        }
    }

    pub fn maybe_reorder(&self, rng: &mut SimRng) -> bool {
        if rng.chance_permille(self.plan.reorder_permille) {
            self.record_fault(FaultKind::Reorder);
            true
        } else {
            false
        }
    }

    pub fn maybe_partition(&self, rng: &mut SimRng) -> bool {
        if rng.chance_permille(self.plan.partition_permille) {
            self.record_fault(FaultKind::Partition);
            true
        } else {
            false
        }
    }

    pub fn maybe_latency_ms(&self, rng: &mut SimRng) -> Option<u64> {
        if self.plan.max_latency_ms == 0 || !rng.chance_permille(self.plan.latency_permille) {
            return None;
        }
        let delay = rng.gen_range(1..(self.plan.max_latency_ms.saturating_add(1)));
        self.record_fault(FaultKind::LatencyMs(delay));
        Some(delay)
    }

    pub fn maybe_partial_write(&self, rng: &mut SimRng, full_len: usize) -> Option<usize> {
        if full_len == 0 || !rng.chance_permille(self.plan.partial_write_permille) {
            return None;
        }
        let max_bytes = rng.gen_range_usize(0..full_len);
        self.record_fault(FaultKind::PartialWrite { max_bytes });
        Some(max_bytes)
    }

    pub fn maybe_crash_restart(&self, rng: &mut SimRng) -> bool {
        if rng.chance_permille(self.plan.crash_restart_permille) {
            self.record_fault(FaultKind::CrashRestart);
            true
        } else {
            false
        }
    }

    pub fn maybe_ambiguous_timeout_after_commit(&self, rng: &mut SimRng) -> bool {
        if rng.chance_permille(self.plan.ambiguous_timeout_after_commit_permille) {
            self.record_fault(FaultKind::AmbiguousTimeoutAfterCommit);
            true
        } else {
            false
        }
    }
}
