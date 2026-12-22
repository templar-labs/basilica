//! Seed sweep configuration parsed from environment variables.

pub const ENV_DST_SEED: &str = "BASILICA_DST_SEED";
pub const ENV_DST_SEEDS: &str = "BASILICA_DST_SEEDS";
pub const ENV_PG_DST_SEEDS: &str = "BASILICA_PG_DST_SEEDS";
pub const ENV_PRINT_TRACE_HASH: &str = "BASILICA_DST_PRINT_TRACE_HASH";

pub const DEFAULT_DST_SEEDS: u64 = 20;
pub const DEFAULT_PG_DST_SEEDS: u64 = 10;

/// Configuration describing the exact set of seeds a DST run must execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedConfig {
    seeds: Vec<u64>,
    single_seed: bool,
    print_trace_hash: bool,
}

impl SeedConfig {
    /// Parse hermetic DST seed configuration from the process environment.
    pub fn from_env() -> Self {
        Self::from_lookup(|k| std::env::var(k).ok(), false)
    }

    /// Parse Postgres concurrency DST seed configuration from the process environment.
    pub fn from_env_pg() -> Self {
        Self::from_lookup(|k| std::env::var(k).ok(), true)
    }

    /// Parse configuration from an arbitrary key-lookup closure.
    pub fn from_lookup<F>(lookup: F, pg: bool) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let print_trace_hash = lookup(ENV_PRINT_TRACE_HASH)
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
            .unwrap_or(false);

        if let Some(raw) = lookup(ENV_DST_SEED).filter(|v| !v.trim().is_empty()) {
            let seed = raw.trim().parse::<u64>().unwrap_or_else(|e| {
                panic!("{ENV_DST_SEED} must be an unsigned 64-bit integer, got {raw:?}: {e}")
            });
            return Self {
                seeds: vec![seed],
                single_seed: true,
                print_trace_hash,
            };
        }

        let (var_name, default_count) = if pg {
            (ENV_PG_DST_SEEDS, DEFAULT_PG_DST_SEEDS)
        } else {
            (ENV_DST_SEEDS, DEFAULT_DST_SEEDS)
        };

        let count = match lookup(var_name).filter(|v| !v.trim().is_empty()) {
            Some(raw) => {
                let parsed = raw.trim().parse::<u64>().unwrap_or_else(|e| {
                    panic!("{var_name} must be a positive integer, got {raw:?}: {e}")
                });
                assert!(
                    parsed >= 1,
                    "{var_name} must be >= 1 (refusing 0-seed no-op DST run)"
                );
                parsed
            }
            None => default_count,
        };

        Self {
            seeds: (0..count).collect(),
            single_seed: false,
            print_trace_hash,
        }
    }

    /// Construct a single-seed replay configuration.
    pub fn single(seed: u64) -> Self {
        Self {
            seeds: vec![seed],
            single_seed: true,
            print_trace_hash: std::env::var(ENV_PRINT_TRACE_HASH)
                .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
                .unwrap_or(false),
        }
    }

    /// Construct a configuration sweeping `0..count` seeds.
    pub fn count(count: u64) -> Self {
        assert!(count >= 1, "SeedConfig::count requires count >= 1");
        Self {
            seeds: (0..count).collect(),
            single_seed: false,
            print_trace_hash: std::env::var(ENV_PRINT_TRACE_HASH)
                .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
                .unwrap_or(false),
        }
    }

    /// Explicitly enable or disable trace-hash printing.
    pub fn with_print_trace_hash(mut self, enabled: bool) -> Self {
        self.print_trace_hash = enabled;
        self
    }

    pub fn seeds(&self) -> &[u64] {
        &self.seeds
    }

    pub fn expected_seed_count(&self) -> usize {
        self.seeds.len()
    }

    pub fn is_single_seed(&self) -> bool {
        self.single_seed
    }

    pub fn print_trace_hash(&self) -> bool {
        self.print_trace_hash
    }
}
