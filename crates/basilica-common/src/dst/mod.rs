//! Zero-dependency Deterministic Simulation Testing (DST) harness for the `public/` workspace.
//!
//! Mirrors `basilica-dst` without introducing any path dependency outside `public/`,
//! keeping the exported `templar-labs/basilica` mirror 100% self-contained.

pub mod clock;
pub mod fault;
pub mod id;
pub mod invariant;
pub mod rng;
pub mod runner;
pub mod seed;
pub mod trace;

pub use clock::{Clock, SimClock, SystemClock, DEFAULT_EPOCH_MS};
pub use fault::{FaultCounts, FaultInjector, FaultKind, FaultPlan};
pub use id::{format_uuid, IdGen, SimIdGen};
pub use invariant::{InvariantFailure, InvariantSet, InvariantViolation};
pub use rng::SimRng;
pub use runner::{
    run_dst, run_dst_async, run_dst_async_with_options, run_dst_with_options,
    verify_finding_reproduces, verify_finding_reproduces_async, DstContext, DstOptions, DstReport,
    RunMode,
};
pub use seed::{
    SeedConfig, DEFAULT_DST_SEEDS, DEFAULT_PG_DST_SEEDS, ENV_DST_SEED, ENV_DST_SEEDS,
    ENV_PG_DST_SEEDS, ENV_PRINT_TRACE_HASH,
};
pub use trace::{TraceEvent, TraceLog};

/// Actively pin an open production finding in a `public/` DST suite without `#[ignore]`.
#[macro_export]
macro_rules! assert_finding_reproduces {
    (
        issue = $issue:literal,
        seed = $seed:expr,
        invariant = $invariant:expr,
        $scenario:expr $(,)?
    ) => {{
        const _ISSUE_ID: u32 = $issue;
        const _: () = assert!(
            _ISSUE_ID > 0,
            "assert_finding_reproduces! requires a positive numeric u32 issue id"
        );
        $crate::dst::verify_finding_reproduces(_ISSUE_ID, $seed, $invariant, $scenario);
    }};
    (
        issue = #$issue:literal,
        seed = $seed:expr,
        invariant = $invariant:expr,
        $scenario:expr $(,)?
    ) => {{
        const _ISSUE_ID: u32 = $issue;
        const _: () = assert!(
            _ISSUE_ID > 0,
            "assert_finding_reproduces! requires a positive numeric u32 issue id"
        );
        $crate::dst::verify_finding_reproduces(_ISSUE_ID, $seed, $invariant, $scenario);
    }};
}

/// Async counterpart to [`assert_finding_reproduces!`].
#[macro_export]
macro_rules! assert_finding_reproduces_async {
    (
        issue = $issue:literal,
        seed = $seed:expr,
        invariant = $invariant:expr,
        $scenario:expr $(,)?
    ) => {{
        const _ISSUE_ID: u32 = $issue;
        const _: () = assert!(
            _ISSUE_ID > 0,
            "assert_finding_reproduces_async! requires a positive numeric u32 issue id"
        );
        $crate::dst::verify_finding_reproduces_async(_ISSUE_ID, $seed, $invariant, $scenario).await;
    }};
    (
        issue = #$issue:literal,
        seed = $seed:expr,
        invariant = $invariant:expr,
        $scenario:expr $(,)?
    ) => {{
        const _ISSUE_ID: u32 = $issue;
        const _: () = assert!(
            _ISSUE_ID > 0,
            "assert_finding_reproduces_async! requires a positive numeric u32 issue id"
        );
        $crate::dst::verify_finding_reproduces_async(_ISSUE_ID, $seed, $invariant, $scenario).await;
    }};
}

pub use crate::{assert_finding_reproduces, assert_finding_reproduces_async};

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn public_dst_determinism_and_parity() {
        let mut r1 = SimRng::from_seed(0);
        let mut r2 = SimRng::from_seed(0);
        for _ in 0..32 {
            assert_eq!(r1.next_u64(), r2.next_u64());
        }

        let report = run_dst("public_common_self_test", SeedConfig::count(5), |ctx| {
            let id = ctx.ids.next_uuid_string();
            ctx.clock.advance_ms(25);
            ctx.faults.record_fault(FaultKind::Drop);
            ctx.record_event("step", format!("id={id}"));
            let mono = ctx.clock.monotonic_ms();
            ctx.check("uuid_len", id.len() == 36, || format!("len={}", id.len()));
            ctx.check("clock_adv", mono == 25, || format!("mono={mono}"));
        });
        assert_eq!(report.seeds_executed, 5);
        assert_eq!(report.total_faults_injected, 5);
        assert_eq!(report.total_invariants_checked, 10);
    }

    #[test]
    fn public_dst_finding_macro_reproduces() {
        assert_finding_reproduces!(
            issue = #3931,
            seed = 0,
            invariant = "public_bug",
            |ctx| {
                ctx.faults.record_fault(FaultKind::CrashRestart);
                ctx.check("public_bug", false, || "reproduced".to_owned());
            }
        );
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn public_dst_async_runner_with_paused_clock() {
        let report = run_dst_async(
            "public_common_async_self_test",
            SeedConfig::count(3),
            |mut ctx| async move {
                tokio::time::sleep(Duration::from_millis(40)).await;
                ctx.clock.advance_ms(40);
                ctx.faults.record_fault(FaultKind::LatencyMs(40));
                let mono = ctx.clock.monotonic_ms();
                ctx.check("async_mono", mono == 40, || format!("mono={mono}"));
                ctx
            },
        )
        .await;
        assert_eq!(report.seeds_executed, 3);

        assert_finding_reproduces_async!(
            issue = 3931,
            seed = 2,
            invariant = "public_async_bug",
            |mut ctx| async move {
                tokio::time::sleep(Duration::from_millis(5)).await;
                ctx.check("public_async_bug", false, || "reproduced".to_owned());
                ctx
            }
        );
    }
}
