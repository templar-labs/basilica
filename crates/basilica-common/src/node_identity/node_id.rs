//! Core NodeId implementation
//!
//! A `NodeId` identifies one machine a Bourse provider registered. The API
//! assigns it as a random UUID v4 when the node is added; nothing derives it
//! from the node's address, so a retired and re-added machine is a new node.

use anyhow::Result;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::time::SystemTime;
use uuid::Uuid;

use crate::node_identity::NodeIdentity;

/// Main node identifier using UUID only
#[derive(Debug, Clone, Copy)]
pub struct NodeId {
    /// UUID v4 for guaranteed uniqueness
    pub uuid: Uuid,
    /// Creation timestamp
    pub created_at: SystemTime,
}

impl NodeId {
    /// Generates a new random UUID v4 node id
    pub fn generate() -> Self {
        Self::from_uuid(Uuid::new_v4())
    }

    /// Wraps an existing UUID (for example one assigned by the API)
    pub fn from_uuid(uuid: Uuid) -> Self {
        // Truncate to whole seconds for consistent timestamps
        let now = SystemTime::now();
        let secs = now
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            uuid,
            created_at: SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(secs),
        }
    }

    /// Creates a NodeId from existing UUID value
    ///
    /// This is useful when reconstructing from persistent storage
    ///
    /// # Arguments
    /// * `uuid` - The UUID to use
    /// * `created_at` - The creation timestamp
    pub fn from_parts(uuid: Uuid, created_at: SystemTime) -> Result<Self> {
        Ok(Self { uuid, created_at })
    }

    /// The node's UUID
    pub fn as_uuid(&self) -> &Uuid {
        &self.uuid
    }

    /// Consumes the id and returns its UUID
    pub fn into_uuid(self) -> Uuid {
        self.uuid
    }
}

impl NodeIdentity for NodeId {
    fn uuid(&self) -> &Uuid {
        &self.uuid
    }

    fn created_at(&self) -> SystemTime {
        self.created_at
    }

    fn matches(&self, query: &str) -> bool {
        // Check if query matches UUID prefix
        self.uuid.to_string().starts_with(query)
    }

    fn full_display(&self) -> String {
        self.uuid.to_string()
    }

    fn short_uuid(&self) -> String {
        self.uuid.to_string()[..8].to_string()
    }
}

// Implement Display to return the canonical lowercase hyphenated UUID
impl std::fmt::Display for NodeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.uuid.hyphenated())
    }
}

// Implement PartialEq based on UUID (the unique identifier)
impl PartialEq for NodeId {
    fn eq(&self, other: &Self) -> bool {
        self.uuid == other.uuid
    }
}

impl Eq for NodeId {}

// Order by the canonical string form, the order the earnings allocation uses
impl PartialOrd for NodeId {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for NodeId {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.uuid.as_bytes().cmp(other.uuid.as_bytes())
    }
}

// Implement Hash based on UUID
impl std::hash::Hash for NodeId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.uuid.hash(state);
    }
}

impl From<Uuid> for NodeId {
    fn from(uuid: Uuid) -> Self {
        NodeId::from_uuid(uuid)
    }
}

impl From<NodeId> for Uuid {
    fn from(id: NodeId) -> Uuid {
        id.uuid
    }
}

// Implement FromStr: only a UUID is accepted, never a seed
impl std::str::FromStr for NodeId {
    type Err = uuid::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Uuid::parse_str(s).map(NodeId::from_uuid)
    }
}

impl Serialize for NodeId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&self.uuid.hyphenated())
    }
}

impl<'de> Deserialize<'de> for NodeId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Uuid::deserialize(deserializer).map(NodeId::from_uuid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_node_id_creation() {
        let id = NodeId::generate();

        assert_eq!(id.uuid().get_version_num(), 4);
        let elapsed = SystemTime::now()
            .duration_since(id.created_at())
            .expect("Time should not go backwards");
        assert!(elapsed.as_secs() < 2);
    }

    #[test]
    fn test_node_id_uniqueness() {
        let id1 = NodeId::generate();
        let id2 = NodeId::generate();
        assert_ne!(id1.uuid(), id2.uuid());
        assert_ne!(id1, id2);
    }

    #[test]
    fn test_from_str_accepts_only_uuids() {
        let id = NodeId::generate();
        let parsed: NodeId = id.to_string().parse().unwrap();
        assert_eq!(parsed, id);

        // Seeds and host names are no longer valid node ids
        assert!("test-seed-123".parse::<NodeId>().is_err());
        assert!("192.0.2.10".parse::<NodeId>().is_err());
        assert!("".parse::<NodeId>().is_err());
    }

    #[test]
    fn test_serde_roundtrip_is_the_hyphenated_uuid() {
        let uuid = Uuid::parse_str("fc74bc88-7010-4acb-ab1f-986dd150c9ee").unwrap();
        let id = NodeId::from_uuid(uuid);
        let json = serde_json::to_string(&id).unwrap();
        assert_eq!(json, "\"fc74bc88-7010-4acb-ab1f-986dd150c9ee\"");
        assert_eq!(serde_json::from_str::<NodeId>(&json).unwrap(), id);
        assert!(serde_json::from_str::<NodeId>("\"not-a-uuid\"").is_err());
    }

    #[test]
    fn test_node_id_matching() {
        let id = NodeId::generate();

        // Test UUID prefix matching
        let uuid_str = id.uuid().to_string();
        let uuid_prefix = &uuid_str[..8];
        assert!(id.matches(uuid_prefix));

        // Test non-matching query
        assert!(!id.matches("nonexistent"));
    }

    #[test]
    fn test_node_id_display() {
        let id = NodeId::generate();

        // Test full_display format
        let display = id.full_display();
        assert_eq!(display, id.uuid().to_string());

        // Test short_uuid
        let short = id.short_uuid();
        assert_eq!(short.len(), 8);
        assert!(id.uuid().to_string().starts_with(&short));
    }

    #[test]
    fn test_from_parts() {
        let uuid = Uuid::new_v4();
        let created_at = SystemTime::now();

        let id = NodeId::from_parts(uuid, created_at).expect("Should create from parts");

        assert_eq!(id.uuid(), &uuid);
        assert_eq!(id.created_at(), created_at);
    }

    #[test]
    fn test_ordering_matches_the_canonical_string() {
        let mut ids: Vec<NodeId> = (0..32).map(|_| NodeId::generate()).collect();
        let mut by_string = ids.clone();
        ids.sort();
        by_string.sort_by_key(|id| id.to_string());
        assert_eq!(ids, by_string);
    }

    #[test]
    fn test_hash() {
        use std::collections::HashSet;

        let id1 = NodeId::generate();
        let id2 = NodeId::generate();

        let mut set = HashSet::new();
        set.insert(id1);
        set.insert(id2);

        assert!(set.contains(&id1));
        assert!(set.contains(&id2));
        assert_eq!(set.len(), 2);

        // Adding the same ID again shouldn't increase the size
        set.insert(id1);
        assert_eq!(set.len(), 2);
    }
}
