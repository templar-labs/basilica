//! Client-side environment variables: `TPLR_*`, with `BASILICA_*` as fallback.
//!
//! Every setting the CLI and SDKs read from the environment has a `TPLR_`
//! name (for example `TPLR_API_TOKEN`). The pre-rename `BASILICA_` name (for
//! example `BASILICA_API_TOKEN`) is still read, but only when the `TPLR_`
//! variable is unset or empty, so when both are set the `TPLR_` value wins.
//!
//! Call sites pass the `TPLR_` name; the legacy name is derived from it.

/// Prefix of every client-side environment variable.
pub const PREFIX: &str = "TPLR_";

/// Pre-rename prefix, still read as a fallback.
pub const LEGACY_PREFIX: &str = "BASILICA_";

/// `TPLR_API_TOKEN` -> `BASILICA_API_TOKEN`.
///
/// # Panics
///
/// When `name` does not start with [`PREFIX`] (a programming error).
pub fn legacy_name(name: &str) -> String {
    let suffix = name
        .strip_prefix(PREFIX)
        .unwrap_or_else(|| panic!("expected a {PREFIX}* variable name, got {name:?}"));
    format!("{LEGACY_PREFIX}{suffix}")
}

/// Value of `name` (a `TPLR_*` name), else of its `BASILICA_*` name.
///
/// An empty or non-UTF-8 value counts as unset.
pub fn var(name: &str) -> Option<String> {
    var_with(name, |key| std::env::var(key).ok())
}

/// Whether [`var`] finds a value for `name`.
pub fn is_set(name: &str) -> bool {
    var(name).is_some()
}

/// Whether the `TPLR_*` name or its `BASILICA_*` name is present at all,
/// even with an empty value (for "set to disable" switches).
pub fn is_present(name: &str) -> bool {
    std::env::var_os(name).is_some() || std::env::var_os(legacy_name(name)).is_some()
}

/// The variable [`var`] reads `name` from: the `TPLR_*` name unless only the
/// legacy one is set. Useful in messages.
pub fn source_name(name: &str) -> String {
    source_name_with(name, |key| std::env::var(key).ok())
}

/// [`var`] over an arbitrary lookup, for tests.
pub fn var_with(name: &str, lookup: impl Fn(&str) -> Option<String>) -> Option<String> {
    [name.to_string(), legacy_name(name)]
        .into_iter()
        .find_map(|key| lookup(&key).filter(|value| !value.is_empty()))
}

/// [`source_name`] over an arbitrary lookup, for tests.
pub fn source_name_with(name: &str, lookup: impl Fn(&str) -> Option<String>) -> String {
    let set = |key: &str| lookup(key).is_some_and(|value| !value.is_empty());
    let legacy = legacy_name(name);
    if !set(name) && set(&legacy) {
        legacy
    } else {
        name.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |key| map.get(key).cloned()
    }

    #[test]
    fn legacy_name_swaps_the_prefix() {
        assert_eq!(legacy_name("TPLR_API_TOKEN"), "BASILICA_API_TOKEN");
    }

    #[test]
    #[should_panic(expected = "expected a TPLR_* variable name")]
    fn legacy_name_rejects_other_names() {
        legacy_name("BASILICA_API_TOKEN");
    }

    #[test]
    fn new_name_wins_when_both_are_set() {
        let env = lookup(&[("TPLR_API_TOKEN", "new"), ("BASILICA_API_TOKEN", "old")]);
        assert_eq!(var_with("TPLR_API_TOKEN", &env).as_deref(), Some("new"));
        assert_eq!(source_name_with("TPLR_API_TOKEN", &env), "TPLR_API_TOKEN");
    }

    #[test]
    fn legacy_name_is_the_fallback() {
        let env = lookup(&[("BASILICA_API_TOKEN", "old")]);
        assert_eq!(var_with("TPLR_API_TOKEN", &env).as_deref(), Some("old"));
        assert_eq!(
            source_name_with("TPLR_API_TOKEN", &env),
            "BASILICA_API_TOKEN"
        );
    }

    #[test]
    fn empty_new_value_falls_back_to_the_legacy_one() {
        let env = lookup(&[("TPLR_API_TOKEN", ""), ("BASILICA_API_TOKEN", "old")]);
        assert_eq!(var_with("TPLR_API_TOKEN", &env).as_deref(), Some("old"));
    }

    #[test]
    fn neither_set_is_none() {
        let env = lookup(&[("BASILICA_API_TOKEN", "")]);
        assert_eq!(var_with("TPLR_API_TOKEN", &env), None);
        assert_eq!(source_name_with("TPLR_API_TOKEN", &env), "TPLR_API_TOKEN");
    }
}
