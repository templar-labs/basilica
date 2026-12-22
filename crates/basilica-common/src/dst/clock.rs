//! Injectable deterministic and production clocks.

use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Default deterministic epoch start (`2023-11-14T22:13:20Z` in milliseconds).
pub const DEFAULT_EPOCH_MS: u64 = 1_700_000_000_000;

/// Time abstraction injected into stateful production components for DST.
pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;

    fn now_ns(&self) -> u128 {
        u128::from(self.now_ms()) * 1_000_000
    }

    fn now_secs(&self) -> u64 {
        self.now_ms() / 1_000
    }

    fn monotonic_ms(&self) -> u64 {
        self.now_ms()
    }

    fn monotonic_ns(&self) -> u128 {
        self.now_ns()
    }

    fn epoch_ms(&self) -> i64 {
        i64::try_from(self.now_ms()).unwrap_or(i64::MAX)
    }

    fn epoch_ns(&self) -> i128 {
        i128::try_from(self.now_ns()).unwrap_or(i128::MAX)
    }
}

impl<C: Clock + ?Sized> Clock for Arc<C> {
    fn now_ms(&self) -> u64 {
        (**self).now_ms()
    }

    fn now_ns(&self) -> u128 {
        (**self).now_ns()
    }

    fn now_secs(&self) -> u64 {
        (**self).now_secs()
    }

    fn monotonic_ms(&self) -> u64 {
        (**self).monotonic_ms()
    }

    fn monotonic_ns(&self) -> u128 {
        (**self).monotonic_ns()
    }

    fn epoch_ms(&self) -> i64 {
        (**self).epoch_ms()
    }

    fn epoch_ns(&self) -> i128 {
        (**self).epoch_ns()
    }
}

#[derive(Debug)]
struct SimClockState {
    epoch_base_ns: i128,
    monotonic_ns: u128,
    skew_ns: i128,
}

/// Deterministic virtual clock supporting monotonic advancement and wall-clock skew.
#[derive(Debug, Clone)]
pub struct SimClock {
    inner: Arc<Mutex<SimClockState>>,
}

impl Default for SimClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SimClock {
    pub fn new() -> Self {
        Self::at_epoch_ms(DEFAULT_EPOCH_MS)
    }

    pub fn at_epoch_ms(epoch_ms: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SimClockState {
                epoch_base_ns: i128::from(epoch_ms) * 1_000_000,
                monotonic_ns: 0,
                skew_ns: 0,
            })),
        }
    }

    pub fn advance(&self, delta: Duration) {
        self.advance_ns(delta.as_nanos());
    }

    pub fn advance_ms(&self, ms: u64) {
        self.advance_ns(u128::from(ms) * 1_000_000);
    }

    pub fn advance_ns(&self, ns: u128) {
        let mut guard = self.inner.lock().expect("SimClock mutex poisoned");
        guard.monotonic_ns = guard.monotonic_ns.saturating_add(ns);
    }

    pub fn skew(&self, delta_ms: i64) {
        self.skew_ns(i128::from(delta_ms) * 1_000_000);
    }

    pub fn skew_ns(&self, delta_ns: i128) {
        let mut guard = self.inner.lock().expect("SimClock mutex poisoned");
        guard.skew_ns = guard.skew_ns.saturating_add(delta_ns);
    }

    pub fn current_skew_ms(&self) -> i64 {
        let guard = self.inner.lock().expect("SimClock mutex poisoned");
        i64::try_from(guard.skew_ns / 1_000_000).unwrap_or(if guard.skew_ns < 0 {
            i64::MIN
        } else {
            i64::MAX
        })
    }

    fn raw_epoch_ns(&self) -> i128 {
        let guard = self.inner.lock().expect("SimClock mutex poisoned");
        let mono = i128::try_from(guard.monotonic_ns).unwrap_or(i128::MAX);
        guard
            .epoch_base_ns
            .saturating_add(mono)
            .saturating_add(guard.skew_ns)
    }
}

impl Clock for SimClock {
    fn now_ms(&self) -> u64 {
        let ns = self.raw_epoch_ns();
        if ns <= 0 {
            0
        } else {
            u64::try_from(ns / 1_000_000).unwrap_or(u64::MAX)
        }
    }

    fn now_ns(&self) -> u128 {
        let ns = self.raw_epoch_ns();
        if ns <= 0 {
            0
        } else {
            u128::try_from(ns).unwrap_or(u128::MAX)
        }
    }

    fn monotonic_ms(&self) -> u64 {
        let guard = self.inner.lock().expect("SimClock mutex poisoned");
        u64::try_from(guard.monotonic_ns / 1_000_000).unwrap_or(u64::MAX)
    }

    fn monotonic_ns(&self) -> u128 {
        let guard = self.inner.lock().expect("SimClock mutex poisoned");
        guard.monotonic_ns
    }

    fn epoch_ms(&self) -> i64 {
        let ns = self.raw_epoch_ns();
        i64::try_from(ns / 1_000_000).unwrap_or(if ns < 0 { i64::MIN } else { i64::MAX })
    }

    fn epoch_ns(&self) -> i128 {
        self.raw_epoch_ns()
    }
}

/// Production [`Clock`] backed by `std::time::SystemTime` and `std::time::Instant`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl SystemClock {
    fn origin() -> Instant {
        static ORIGIN: OnceLock<Instant> = OnceLock::new();
        *ORIGIN.get_or_init(Instant::now)
    }
}

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        let dur = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        u64::try_from(dur.as_millis()).unwrap_or(u64::MAX)
    }

    fn now_ns(&self) -> u128 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    }

    fn monotonic_ms(&self) -> u64 {
        u64::try_from(Self::origin().elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn monotonic_ns(&self) -> u128 {
        Self::origin().elapsed().as_nanos()
    }
}
