//! Named invariant registry with active `known_finding` verification.

use std::collections::BTreeMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvariantViolation {
    pub name: String,
    pub detail: String,
    pub known_issue: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvariantFailure {
    Violated(Vec<InvariantViolation>),
    StaleKnownFindings(Vec<(String, u32)>),
}

impl fmt::Display for InvariantFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Violated(violations) => {
                writeln!(f, "{} invariant violation(s):", violations.len())?;
                for v in violations {
                    writeln!(f, "  - {}: {}", v.name, v.detail)?;
                }
                Ok(())
            }
            Self::StaleKnownFindings(stale) => {
                writeln!(
                    f,
                    "{} stale known_finding suppression(s) did not reproduce:",
                    stale.len()
                )?;
                for (name, issue) in stale {
                    writeln!(f, "  - invariant '{name}' (issue #{issue})")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for InvariantFailure {}

#[derive(Debug, Clone)]
struct KnownFindingEntry {
    issue: u32,
    reproduced_count: u64,
}

#[derive(Debug, Clone, Default)]
pub struct InvariantSet {
    checks_executed: u64,
    registered_names: BTreeMap<String, u64>,
    known_findings: BTreeMap<String, KnownFindingEntry>,
    unexpected_violations: Vec<InvariantViolation>,
    reproduced_violations: Vec<InvariantViolation>,
}

impl InvariantSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, name: impl Into<String>) {
        self.registered_names.entry(name.into()).or_insert(0);
    }

    pub fn known_finding(&mut self, name: impl Into<String>, issue: u32) {
        assert!(
            issue > 0,
            "known_finding requires a positive GitHub issue number (never 0 or TBD)"
        );
        let name = name.into();
        self.registered_names.entry(name.clone()).or_insert(0);
        self.known_findings.insert(
            name,
            KnownFindingEntry {
                issue,
                reproduced_count: 0,
            },
        );
    }

    pub fn check(&mut self, name: &str, condition: bool, detail: impl Into<String>) {
        self.check_with(name, condition, || detail.into());
    }

    pub fn check_with<F>(&mut self, name: &str, condition: bool, detail_fn: F)
    where
        F: FnOnce() -> String,
    {
        self.checks_executed += 1;
        *self.registered_names.entry(name.to_owned()).or_insert(0) += 1;

        if condition {
            return;
        }

        let detail = detail_fn();
        if let Some(entry) = self.known_findings.get_mut(name) {
            entry.reproduced_count += 1;
            self.reproduced_violations.push(InvariantViolation {
                name: name.to_owned(),
                detail,
                known_issue: Some(entry.issue),
            });
        } else {
            self.unexpected_violations.push(InvariantViolation {
                name: name.to_owned(),
                detail,
                known_issue: None,
            });
        }
    }

    pub fn checks_executed(&self) -> u64 {
        self.checks_executed
    }

    pub fn check_counts(&self) -> &BTreeMap<String, u64> {
        &self.registered_names
    }

    pub fn unexpected_violations(&self) -> &[InvariantViolation] {
        &self.unexpected_violations
    }

    pub fn reproduced_violations(&self) -> &[InvariantViolation] {
        &self.reproduced_violations
    }

    pub fn violated(&self, name: &str) -> bool {
        self.unexpected_violations.iter().any(|v| v.name == name)
            || self.reproduced_violations.iter().any(|v| v.name == name)
    }

    pub fn finalize(&self) -> Result<(), InvariantFailure> {
        if !self.unexpected_violations.is_empty() {
            return Err(InvariantFailure::Violated(
                self.unexpected_violations.clone(),
            ));
        }
        let stale: Vec<(String, u32)> = self
            .known_findings
            .iter()
            .filter(|(_, entry)| entry.reproduced_count == 0)
            .map(|(name, entry)| (name.clone(), entry.issue))
            .collect();
        if !stale.is_empty() {
            return Err(InvariantFailure::StaleKnownFindings(stale));
        }
        Ok(())
    }

    pub(crate) fn finalize_unexpected_only(&self) -> Result<Vec<String>, InvariantFailure> {
        if !self.unexpected_violations.is_empty() {
            return Err(InvariantFailure::Violated(
                self.unexpected_violations.clone(),
            ));
        }
        Ok(self
            .known_findings
            .iter()
            .filter(|(_, entry)| entry.reproduced_count > 0)
            .map(|(name, _)| name.clone())
            .collect())
    }
}
