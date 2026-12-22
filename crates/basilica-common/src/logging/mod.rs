//! Unified logging initialization for all Basilica binaries
//!
//! This module provides a standardized logging setup that respects the following priority order:
//! 1. CLI flags (`-v/-q`) - highest priority
//! 2. RUST_LOG environment variable
//! 3. Binary-specific defaults - lowest priority

use anyhow::Result;
use clap_verbosity_flag::{LogLevel, Verbosity};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

/// Initialize logging with the specified verbosity level and default filter.
///
/// # Arguments
///
/// * `verbosity` - The verbosity flags from clap (-v/-q)
/// * `base_filter` - The base filter string to scope verbose flags to (e.g., "basilica_protocol=info,basilica_verifier")
/// * `default_filter` - The default filter string if no CLI flags or RUST_LOG are set
///
/// # Example
///
/// ```no_run
/// use clap_verbosity_flag::{Verbosity, InfoLevel};
/// use basilica_common::logging;
///
/// // Example: initialize with default verbosity (as if no -v/-q provided)
/// let verbosity = Verbosity::<InfoLevel>::default();
/// // In doctests, CARGO_BIN_NAME may be unset; use a fallback.
/// let binary_name = std::env::var("CARGO_BIN_NAME").unwrap_or_else(|_| "basilica_binary".to_string());
/// logging::init_logging(&verbosity, &binary_name, "basilica_verifier=info").unwrap();
/// ```
pub fn init_logging<L: LogLevel>(
    verbosity: &Verbosity<L>,
    base_filter: &str,
    default_filter: &str,
) -> Result<()> {
    init_logging_with_overrides(verbosity, base_filter, default_filter, &[])
}

/// Like [`init_logging`], then applies `forced` directives (for example
/// `"tungstenite=off"`) on top of whatever the flags, `RUST_LOG` or the
/// default selected. Use it for targets that must never log whatever the
/// user asks for, such as ones that print credentials.
pub fn init_logging_with_overrides<L: LogLevel>(
    verbosity: &Verbosity<L>,
    base_filter: &str,
    default_filter: &str,
    forced: &[&str],
) -> Result<()> {
    // Check if verbosity flags were explicitly used
    let filter = if verbosity.is_present() {
        // CLI flags take priority - scope to specific binary
        EnvFilter::try_new(format!("{}={}", base_filter, verbosity.log_level_filter()))?
    } else {
        // Fall back to RUST_LOG, then default
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_filter))
    };
    let filter = with_forced_directives(filter, forced)?;

    let fmt_layer = tracing_subscriber::fmt::layer()
        .with_target(true) // Show module path
        // .with_file(true) // Show source file
        // .with_line_number(true) // Show line number
        .compact(); // Use compact format

    let fmt_layer = match resolve_ansi_override() {
        Some(ansi) => fmt_layer.with_ansi(ansi),
        None => fmt_layer,
    };

    tracing_subscriber::registry()
        .with(filter)
        .with(fmt_layer)
        .init();

    Ok(())
}

/// `filter` with each of `forced` added; a forced directive replaces one for
/// the same target.
fn with_forced_directives(mut filter: EnvFilter, forced: &[&str]) -> Result<EnvFilter> {
    for directive in forced {
        filter = filter.add_directive(directive.parse()?);
    }
    Ok(filter)
}

fn resolve_ansi_override() -> Option<bool> {
    if std::env::var_os("NO_COLOR").is_some() {
        return Some(false);
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tracing::{Event, Subscriber};
    use tracing_subscriber::layer::{Context, Layer};

    #[derive(Clone, Default)]
    struct Targets(Arc<Mutex<Vec<String>>>);

    impl<S: Subscriber> Layer<S> for Targets {
        fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
            self.0
                .lock()
                .unwrap()
                .push(event.metadata().target().to_string());
        }
    }

    #[test]
    fn forced_directives_win_over_a_permissive_rust_log() {
        let user = EnvFilter::new("trace,tungstenite=trace,tokio_tungstenite=trace");
        let filter =
            with_forced_directives(user, &["tungstenite=off", "tokio_tungstenite=off"]).unwrap();
        let seen = Targets::default();
        let subscriber = tracing_subscriber::registry()
            .with(filter)
            .with(seen.clone());
        tracing::subscriber::with_default(subscriber, || {
            tracing::trace!(target: "tungstenite::handshake::client", "request with a token");
            tracing::trace!(target: "tokio_tungstenite", "request with a token");
            tracing::trace!(target: "basilica_cli", "kept");
        });
        assert_eq!(*seen.0.lock().unwrap(), ["basilica_cli"]);
    }

    #[test]
    fn a_malformed_forced_directive_is_an_error() {
        assert!(with_forced_directives(EnvFilter::new("info"), &["a=b=c"]).is_err());
    }
}
