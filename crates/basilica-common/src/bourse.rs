//! Bourse contracts shared by the API, the verifier, the CLI and the SDK
//!
//! The API is the system of record for providers and nodes; the verifier works
//! from a synced copy and reports verification outcomes back. These are the
//! wire types of that exchange, so both sides (and the tests that connect
//! them) agree on one definition. Free text from nodes or SSH output never
//! appears here: provider-visible reasons are the fixed [`VerificationReason`]
//! codes.

use crate::identity::{BourseProviderId, NodeId};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Base (chain id 8453) constants for USDC payouts. The token address is pinned
/// in code, never taken from configuration or input: native USDC, not bridged
/// USDbC. The `MultiSendCallOnly` address is the canonical Safe v1.3.0
/// deployment; it must match the version of the treasury Safe.
pub mod base {
    /// Base mainnet
    pub const CHAIN_ID: u64 = 8453;
    /// USDC has 6 decimals: one USD is 10^6 token units
    pub const USDC_DECIMALS: u32 = 6;
    /// Native USDC on Base
    pub const USDC: [u8; 20] = address("833589fCD6eDb6E08f4c7C32D4f71b54bdA02913");
    /// Safe `MultiSendCallOnly` v1.3.0 (canonical deployment)
    pub const MULTI_SEND_CALL_ONLY: [u8; 20] = address("40A2aCCbd92BCA938b02010E17A5b8929b49130D");

    /// Parse 40 hex digits at compile time
    const fn address(hex: &str) -> [u8; 20] {
        const fn nibble(c: u8) -> u8 {
            match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                b'A'..=b'F' => c - b'A' + 10,
                _ => panic!("not a hex digit"),
            }
        }
        let bytes = hex.as_bytes();
        assert!(bytes.len() == 40, "an address is 40 hex digits");
        let mut out = [0u8; 20];
        let mut i = 0;
        while i < 20 {
            out[i] = (nibble(bytes[2 * i]) << 4) | nibble(bytes[2 * i + 1]);
            i += 1;
        }
        out
    }
}

macro_rules! string_enum {
    (
        $(#[$meta:meta])*
        $name:ident, $err:ident {
            $($(#[$vmeta:meta])* $variant:ident => $text:literal),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum $name {
            $($(#[$vmeta])* $variant),+
        }

        impl $name {
            /// Every variant, in declaration order
            pub const ALL: &'static [$name] = &[$($name::$variant),+];

            /// The stable text stored in databases and sent on the wire
            pub fn as_str(&self) -> &'static str {
                match self {
                    $($name::$variant => $text),+
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }

        /// Error for text that is not one of the variants
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct $err(pub String);

        impl fmt::Display for $err {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "unknown {}: {}", stringify!($name), self.0)
            }
        }

        impl std::error::Error for $err {}

        impl FromStr for $name {
            type Err = $err;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                match s {
                    $($text => Ok($name::$variant),)+
                    other => Err($err(other.to_string())),
                }
            }
        }
    };
}

string_enum! {
    /// What a payout-address challenge is for. Each purpose has its own EIP-4361
    /// statement, so a signature obtained for one purpose never verifies for
    /// another; `Cosign` names the new address the current address approves.
    PayoutChallengePurpose, ParsePayoutChallengePurposeError {
        /// Binding the first address, or the new address of a change
        Bind => "bind",
        /// Resuming payouts after a freeze
        Unfreeze => "unfreeze",
        /// The current address approving a change to another address
        Cosign => "cosign",
    }
}

string_enum! {
    /// Status of a Bourse provider profile
    ProviderStatus, ParseProviderStatusError {
        /// Approval mode only: registered, not yet approved
        Pending => "pending",
        Active => "active",
        Suspended => "suspended",
        /// Terminal
        Closed => "closed",
    }
}

string_enum! {
    /// Lifecycle of a registered node
    NodeLifecycle, ParseNodeLifecycleError {
        Active => "active",
        /// No new rentals; becomes retired once the last rental ends
        Draining => "draining",
        Retired => "retired",
    }
}

string_enum! {
    /// Verification state shown to the provider
    VerificationState, ParseVerificationStateError {
        AwaitingApproval => "awaiting_approval",
        AwaitingSetup => "awaiting_setup",
        Verifying => "verifying",
        Verified => "verified",
        Failed => "failed",
        Unreachable => "unreachable",
    }
}

string_enum! {
    /// Fixed reason codes for a node's state. Free text from nodes or SSH
    /// stderr is logged on the verifier only and never reaches this enum.
    VerificationReason, ParseVerificationReasonError {
        Ok => "ok",
        SshUnreachable => "ssh_unreachable",
        SshAuthFailed => "ssh_auth_failed",
        HostKeyMismatch => "host_key_mismatch",
        GpuMismatch => "gpu_mismatch",
        GpuUuidConflict => "gpu_uuid_conflict",
        DockerFailed => "docker_failed",
        NetworkFailed => "network_failed",
        NatFailed => "nat_failed",
        StorageFailed => "storage_failed",
        VeritasFailed => "veritas_failed",
        RotationPending => "rotation_pending",
        VerifierFault => "verifier_fault",
        AwaitingSetup => "awaiting_setup",
        AddressConflict => "address_conflict",
    }
}

string_enum! {
    /// How providers are admitted
    BourseAdmission, ParseBourseAdmissionError {
        /// Any account that accepts the provider terms becomes active
        Open => "open",
        /// An operator approves each provider
        Approval => "approval",
    }
}

#[allow(clippy::derivable_impls)] // the enum is generated by `string_enum!`
impl Default for BourseAdmission {
    fn default() -> Self {
        Self::Open
    }
}

/// One node as the verifier sees it (`GET /internal/bourse/nodes`)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectoryNode {
    pub node_id: NodeId,
    pub bourse_provider_id: BourseProviderId,
    pub provider_status: ProviderStatus,
    pub lifecycle: NodeLifecycle,
    /// Canonical dotted-quad IPv4 literal
    pub ssh_ip: String,
    pub ssh_port: u16,
    pub ssh_user: String,
    /// One OpenSSH public key per entry, as the provider declared them
    pub host_key_lines: Vec<String>,
    pub price_per_gpu_hour_cents: u32,
    /// When the provider account was created, for claim probe ordering
    pub provider_created_at: DateTime<Utc>,
    /// The latest time the provider asked for another claim probe schedule
    /// (`POST /v1/bourse/nodes/{id}/probe`); the verifier reopens an exhausted
    /// schedule when this moves forward
    #[serde(default)]
    pub probe_requested_at: Option<DateTime<Utc>>,
}

/// One page of the full directory snapshot, paged by `node_id`. A snapshot is
/// complete only when every page of one `generation` was read and the counts
/// match `nodes_total` and `claim_candidates_total`; a failed or incomplete
/// read is discarded and never empties the verifier's node set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectoryPage {
    pub generation: u64,
    /// Claimed, non-retired nodes, for normal work
    pub nodes: Vec<DirectoryNode>,
    /// Unclaimed, non-retired nodes of active providers, for claim probes only
    pub claim_candidates: Vec<DirectoryNode>,
    pub nodes_total: u64,
    pub claim_candidates_total: u64,
    /// Pass back as `after` for the next page; `None` on the last page
    pub next_after: Option<NodeId>,
}

/// State report from the verifier (`POST /internal/bourse/nodes/{node_id}/state`)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeStateReport {
    pub verification_state: VerificationState,
    pub verification_reason: VerificationReason,
    pub gpu_model: Option<String>,
    pub gpu_count: Option<u32>,
    pub has_active_rental: bool,
    pub last_verified_at: Option<DateTime<Utc>>,
}

/// Claim report from the verifier after a successful claim probe
/// (`POST /internal/bourse/nodes/{node_id}/claim`)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeClaimReport {
    pub probed_at: DateTime<Utc>,
}

/// Result of a claim report
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeClaimOutcome {
    Claimed,
    AlreadyClaimed,
    /// The address is claimed by another node or `max_nodes_per_ip` would be
    /// exceeded; the node needs operator review
    AddressConflict,
}

/// A provider's payout settings as incentive reads them
/// (`GET /internal/bourse/payout-profiles`)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PayoutProfile {
    pub bourse_provider_id: BourseProviderId,
    pub provider_status: ProviderStatus,
    /// Lowercase hex of the 20-byte address that is effective now, if any
    pub effective_address: Option<String>,
    pub chain_id: u64,
    pub frozen: bool,
    /// Lowercase hex SHA-256 of the sanctions list the address was screened against
    pub screening_list_sha256: Option<String>,
}

/// One page of payout profiles, paged by provider id
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PayoutProfilesPage {
    pub profiles: Vec<PayoutProfile>,
    pub next_after: Option<BourseProviderId>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enums_round_trip_through_text_and_serde() {
        for status in ProviderStatus::ALL {
            assert_eq!(status.as_str().parse::<ProviderStatus>().unwrap(), *status);
            let json = serde_json::to_string(status).unwrap();
            assert_eq!(json, format!("\"{}\"", status.as_str()));
        }
        for reason in VerificationReason::ALL {
            assert_eq!(
                reason.as_str().parse::<VerificationReason>().unwrap(),
                *reason
            );
        }
        for state in VerificationState::ALL {
            assert_eq!(
                state.to_string().parse::<VerificationState>().unwrap(),
                *state
            );
        }
        for lifecycle in NodeLifecycle::ALL {
            assert_eq!(
                lifecycle.as_str().parse::<NodeLifecycle>().unwrap(),
                *lifecycle
            );
        }
        assert_eq!(
            "open".parse::<BourseAdmission>().unwrap(),
            BourseAdmission::Open
        );
        for purpose in PayoutChallengePurpose::ALL {
            assert_eq!(
                purpose.as_str().parse::<PayoutChallengePurpose>().unwrap(),
                *purpose
            );
        }
        assert!("bogus".parse::<ProviderStatus>().is_err());
    }

    #[test]
    fn base_constants_are_the_pinned_addresses() {
        assert_eq!(base::CHAIN_ID, 8453);
        assert_eq!(
            hex::encode(base::USDC),
            "833589fcd6edb6e08f4c7c32d4f71b54bda02913"
        );
        assert_eq!(
            hex::encode(base::MULTI_SEND_CALL_ONLY),
            "40a2accbd92bca938b02010e17a5b8929b49130d"
        );
    }

    #[test]
    fn reason_codes_are_the_fixed_set_of_the_plan() {
        let codes: Vec<&str> = VerificationReason::ALL.iter().map(|r| r.as_str()).collect();
        assert_eq!(
            codes,
            vec![
                "ok",
                "ssh_unreachable",
                "ssh_auth_failed",
                "host_key_mismatch",
                "gpu_mismatch",
                "gpu_uuid_conflict",
                "docker_failed",
                "network_failed",
                "nat_failed",
                "storage_failed",
                "veritas_failed",
                "rotation_pending",
                "verifier_fault",
                "awaiting_setup",
                "address_conflict",
            ]
        );
    }

    #[test]
    fn directory_page_serializes_node_ids_as_uuids() {
        let node = DirectoryNode {
            node_id: NodeId::generate(),
            bourse_provider_id: BourseProviderId::new("auth0|abc").unwrap(),
            provider_status: ProviderStatus::Active,
            lifecycle: NodeLifecycle::Active,
            ssh_ip: "203.0.113.7".to_string(),
            ssh_port: 22,
            ssh_user: "basilica".to_string(),
            host_key_lines: vec!["ssh-ed25519 AAAA".to_string()],
            price_per_gpu_hour_cents: 150,
            provider_created_at: Utc::now(),
            probe_requested_at: None,
        };
        let page = DirectoryPage {
            generation: 7,
            nodes: vec![node.clone()],
            claim_candidates: vec![],
            nodes_total: 1,
            claim_candidates_total: 0,
            next_after: None,
        };
        let json = serde_json::to_value(&page).unwrap();
        assert_eq!(json["nodes"][0]["node_id"], node.node_id.to_string());
        assert_eq!(json["nodes"][0]["provider_status"], "active");
        let back: DirectoryPage = serde_json::from_value(json).unwrap();
        assert_eq!(back, page);
    }
}
