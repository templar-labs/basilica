//! Identity types for Basilica
//!
//! This module defines the core identity types used throughout the system:
//! - `BourseProviderId`: the Basilica account that owns Bourse nodes
//! - `NodeId`: UUID v4 assigned by the API to one registered machine
//! - `JobId`: Unique identifier for computational jobs
//!
//! All types implement the standard traits needed for hashing, comparison,
//! serialization, and display formatting.

use serde::{Deserialize, Serialize};
use std::fmt;
use uuid::Uuid;

// Import NodeId from node_identity module
pub use crate::node_identity::NodeId;

/// Longest accepted provider identifier, in bytes.
pub const BOURSE_PROVIDER_ID_MAX_LEN: usize = 256;

/// Error returned when a string is not a valid [`BourseProviderId`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BourseProviderIdError {
    #[error("bourse provider id is empty")]
    Empty,
    #[error("bourse provider id is longer than {BOURSE_PROVIDER_ID_MAX_LEN} bytes")]
    TooLong,
    #[error("bourse provider id contains whitespace or control characters")]
    InvalidCharacter,
}

/// Identity of a Bourse provider: the `user_id` of the Basilica account
/// (an Auth0 subject or the owner of an API key) that registered nodes.
///
/// # Implementation Notes
/// - Stored as the account's existing `user_id` string, so no mapping table exists
/// - Never contains whitespace or control characters, so it is safe in logs and
///   in line-oriented formats
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct BourseProviderId(String);

impl BourseProviderId {
    /// Create a provider id from an account `user_id`
    pub fn new(user_id: impl Into<String>) -> Result<Self, BourseProviderIdError> {
        let user_id = user_id.into();
        if user_id.is_empty() {
            return Err(BourseProviderIdError::Empty);
        }
        if user_id.len() > BOURSE_PROVIDER_ID_MAX_LEN {
            return Err(BourseProviderIdError::TooLong);
        }
        if user_id.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(BourseProviderIdError::InvalidCharacter);
        }
        Ok(BourseProviderId(user_id))
    }

    /// Get the account `user_id` as a string slice
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Convert to the owned account `user_id`
    pub fn into_string(self) -> String {
        self.0
    }
}

impl fmt::Display for BourseProviderId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for BourseProviderId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl std::str::FromStr for BourseProviderId {
    type Err = BourseProviderIdError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        BourseProviderId::new(s)
    }
}

impl TryFrom<String> for BourseProviderId {
    type Error = BourseProviderIdError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        BourseProviderId::new(value)
    }
}

impl From<BourseProviderId> for String {
    fn from(id: BourseProviderId) -> String {
        id.0
    }
}

/// Unique identifier for computational jobs
///
/// # Implementation Notes
/// - Uses UUID v4 for global uniqueness
/// - Generated when job is created
/// - Used for tracking job state across nodes and providers
/// - Persisted in verification logs and job databases
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct JobId(Uuid);

impl JobId {
    /// Generate a new random JobId
    pub fn new() -> Self {
        JobId(Uuid::new_v4())
    }

    /// Create JobId from existing UUID
    pub fn from_uuid(uuid: Uuid) -> Self {
        JobId(uuid)
    }

    /// Get the inner UUID
    pub fn as_uuid(&self) -> &Uuid {
        &self.0
    }

    /// Convert to UUID
    pub fn into_uuid(self) -> Uuid {
        self.0
    }
}

impl Default for JobId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::str::FromStr for JobId {
    type Err = uuid::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(JobId(Uuid::from_str(s)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node_identity::NodeIdentity;

    #[test]
    fn test_bourse_provider_id_accepts_account_ids() {
        for id in ["auth0|65f0c0ffee", "user_123", "api-key-owner@example"] {
            let parsed = BourseProviderId::new(id).unwrap();
            assert_eq!(parsed.as_str(), id);
            assert_eq!(parsed.to_string(), id);
        }
    }

    #[test]
    fn test_bourse_provider_id_rejects_bad_input() {
        assert_eq!(BourseProviderId::new(""), Err(BourseProviderIdError::Empty));
        assert_eq!(
            BourseProviderId::new("a".repeat(BOURSE_PROVIDER_ID_MAX_LEN + 1)),
            Err(BourseProviderIdError::TooLong)
        );
        for bad in ["has space", "tab\t", "new\nline", "nul\0"] {
            assert_eq!(
                BourseProviderId::new(bad),
                Err(BourseProviderIdError::InvalidCharacter)
            );
        }
    }

    #[test]
    fn test_bourse_provider_id_serde_is_a_plain_string() {
        let id = BourseProviderId::new("auth0|abc").unwrap();
        let json = serde_json::to_string(&id).unwrap();
        assert_eq!(json, "\"auth0|abc\"");
        assert_eq!(serde_json::from_str::<BourseProviderId>(&json).unwrap(), id);
        assert!(serde_json::from_str::<BourseProviderId>("\"\"").is_err());
    }

    #[test]
    fn test_node_id() {
        // Node ids are random UUID v4 values assigned by the API
        let id1 = NodeId::generate();
        let id2 = NodeId::generate();
        assert_ne!(id1, id2);
        assert_eq!(id1.uuid().get_version_num(), 4);

        // The textual form round-trips
        let parsed: NodeId = id1.to_string().parse().unwrap();
        assert_eq!(parsed, id1);
    }

    #[test]
    fn test_job_id() {
        let id1 = JobId::new();
        let id2 = JobId::new();
        assert_ne!(id1, id2); // Should be unique

        let uuid = uuid::Uuid::new_v4();
        let id3 = JobId::from_uuid(uuid);
        assert_eq!(id3.as_uuid(), &uuid);
    }

    #[test]
    fn test_serialization() {
        let job_id = JobId::new();
        let serialized = serde_json::to_string(&job_id).unwrap();
        let deserialized: JobId = serde_json::from_str(&serialized).unwrap();
        assert_eq!(job_id, deserialized);
    }
}
