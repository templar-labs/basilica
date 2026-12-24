//! Settings names during the Basilica to Templar rename.
//!
//! Every `BASILICA_*` setting can also be given as `TPLR_*`. When both are
//! set, the `TPLR_*` name wins; the `BASILICA_*` name stays as the fallback, so
//! deploy config can move one service at a time.

use figment::providers::Env;
use figment::Figment;
use std::env::VarError;
use std::ffi::OsString;

/// Prefix of the new settings names.
pub const PREFIX: &str = "TPLR_";
/// Prefix of the old settings names, still read as the fallback.
pub const LEGACY_PREFIX: &str = "BASILICA_";

/// `TPLR_<rest>` for a `BASILICA_<rest>` name; `None` for any other name.
pub fn tplr_name(legacy: &str) -> Option<String> {
    legacy
        .strip_prefix(LEGACY_PREFIX)
        .map(|rest| format!("{PREFIX}{rest}"))
}

/// The name a setting is read from: its `TPLR_*` name when that is set,
/// otherwise `legacy` itself.
pub fn resolved_name(legacy: &str) -> String {
    match tplr_name(legacy) {
        Some(new) if std::env::var_os(&new).is_some() => new,
        _ => legacy.to_string(),
    }
}

/// [`std::env::var`] for a `BASILICA_*` name, preferring its `TPLR_*` name.
pub fn var(legacy: &str) -> Result<String, VarError> {
    std::env::var(resolved_name(legacy))
}

/// [`std::env::var_os`] for a `BASILICA_*` name, preferring its `TPLR_*` name.
pub fn var_os(legacy: &str) -> Option<OsString> {
    std::env::var_os(resolved_name(legacy))
}

/// Merge `Env::prefixed(legacy_prefix)` and then the same provider for its
/// `TPLR_*` prefix, so a `TPLR_*` key overrides its `BASILICA_*` twin.
/// `configure` sets up each provider the same way (for example `.split("__")`).
pub fn merge_prefixed(
    figment: Figment,
    legacy_prefix: &str,
    configure: impl Fn(Env) -> Env,
) -> Figment {
    let figment = figment.merge(configure(Env::prefixed(legacy_prefix)));
    match tplr_name(legacy_prefix) {
        Some(new) => figment.merge(configure(Env::prefixed(&new))),
        None => figment,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[test]
    fn maps_only_basilica_names() {
        assert_eq!(tplr_name("BASILICA_X").as_deref(), Some("TPLR_X"));
        assert_eq!(tplr_name("OTHER_X"), None);
    }

    #[test]
    fn new_name_wins_and_old_name_still_works() {
        let old = "BASILICA_COMMON_TPLR_ENV_TEST_ONLY_1";
        let new = "TPLR_COMMON_TPLR_ENV_TEST_ONLY_1";
        std::env::remove_var(new);
        std::env::remove_var(old);
        assert!(var(old).is_err());
        assert!(var_os(old).is_none());

        std::env::set_var(old, "old");
        assert_eq!(var(old).unwrap(), "old");
        assert_eq!(resolved_name(old), old);

        std::env::set_var(new, "new");
        assert_eq!(var(old).unwrap(), "new");
        assert_eq!(var_os(old).unwrap(), "new");
        assert_eq!(resolved_name(old), new);

        std::env::remove_var(old);
        assert_eq!(var(old).unwrap(), "new");
        std::env::remove_var(new);
    }

    #[derive(Debug, Deserialize)]
    struct Settings {
        a: Option<String>,
        b: Option<String>,
    }

    #[test]
    fn prefixed_provider_prefers_new_prefix() {
        std::env::set_var("BASILICA_COMMON_TPLR_ENV_FIG_A", "old-a");
        std::env::set_var("BASILICA_COMMON_TPLR_ENV_FIG_B", "old-b");
        std::env::set_var("TPLR_COMMON_TPLR_ENV_FIG_B", "new-b");
        let s: Settings = merge_prefixed(Figment::new(), "BASILICA_COMMON_TPLR_ENV_FIG_", |e| {
            e.split("__")
        })
        .extract()
        .unwrap();
        for name in [
            "BASILICA_COMMON_TPLR_ENV_FIG_A",
            "BASILICA_COMMON_TPLR_ENV_FIG_B",
            "TPLR_COMMON_TPLR_ENV_FIG_B",
        ] {
            std::env::remove_var(name);
        }
        assert_eq!(s.a.as_deref(), Some("old-a"));
        assert_eq!(s.b.as_deref(), Some("new-b"));
    }
}
