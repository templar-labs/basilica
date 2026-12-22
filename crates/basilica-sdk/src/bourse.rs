//! Bourse provider API client methods
//!
//! A provider is a Basilica account that registers nodes the verifier checks
//! and rents out. These methods call the `/v1/bourse/...` routes, which need
//! the `bourse_provider:read` (reads) and `bourse_provider:write` (changes)
//! scopes. The payout-address routes also need a verified human session, so an
//! API key cannot call them.

use crate::client::BasilicaClient;
use crate::error::Result;
use basilica_common::bourse::{
    NodeLifecycle, PayoutChallengePurpose, ProviderStatus, VerificationReason, VerificationState,
};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize)]
pub struct CreateProviderRequest {
    pub display_name: String,
    pub contact_email: String,
    /// ISO 3166-1 alpha-2, self-declared residence
    pub country_code: String,
    pub terms_version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderProfile {
    pub user_id: String,
    pub status: ProviderStatus,
    pub display_name: String,
    pub contact_email: String,
    pub country_code: String,
    pub terms_version: String,
    pub terms_accepted_at: DateTime<Utc>,
    pub status_reason: Option<String>,
    pub created_at: DateTime<Utc>,
    pub payout_address: Option<PayoutAddress>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CreateNodeRequest {
    pub ssh_ip: String,
    pub ssh_port: u16,
    pub ssh_user: String,
    pub price_per_gpu_hour_cents: u32,
    /// 1-8 OpenSSH host public key lines
    pub host_key_lines: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BourseNode {
    pub node_id: uuid::Uuid,
    pub ssh_ip: String,
    pub ssh_port: u16,
    pub ssh_user: String,
    pub price_per_gpu_hour_cents: u32,
    pub lifecycle: NodeLifecycle,
    pub verification_state: VerificationState,
    pub verification_reason: Option<VerificationReason>,
    pub gpu_model: Option<String>,
    pub gpu_count: Option<u32>,
    pub address_claimed: bool,
    pub host_key_fingerprints: Vec<String>,
    pub last_verified_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateNodeResponse {
    pub node: BourseNode,
    /// Lines to append to the SSH user's `authorized_keys`
    pub authorized_keys_lines: Vec<String>,
    pub setup_instructions: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BourseNodeDetail {
    #[serde(flatten)]
    pub node: BourseNode,
    /// Empty for a retired node or while `setup_unavailable` is true
    pub authorized_keys_lines: Vec<String>,
    /// The verifier's CA keys were unreachable, so no setup lines were built
    #[serde(default)]
    pub setup_unavailable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeAllocation {
    pub node_id: String,
    pub usd: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EarningsLine {
    pub category: String,
    /// "cu" or "ru"
    pub kind: String,
    pub unscaled_usd: String,
    pub usd: String,
    pub allocations: Vec<NodeAllocation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EarningsStatement {
    pub epoch_start: DateTime<Utc>,
    pub epoch_end: DateTime<Utc>,
    pub settled_at: DateTime<Utc>,
    /// Only the caller's own lines
    pub lines: Vec<EarningsLine>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PayoutSummary {
    pub earned_usd: String,
    pub vested_usd: String,
    pub unvested_usd: String,
    pub forfeited_usd: String,
    pub paid_usd: String,
    pub available_usd: String,
    pub capped_usd: String,
    #[serde(default)]
    pub held_usd: String,
    pub min_payout_usd: String,
    pub payouts_enabled: bool,
    pub as_of: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PayoutRecord {
    pub id: String,
    /// "payout" or "payout_reversal"
    pub kind: String,
    pub amount_usd: String,
    pub batch_id: Option<String>,
    pub tx_hash: Option<String>,
    pub created_at: DateTime<Utc>,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PayoutAddress {
    /// `0x`-prefixed, lowercase
    pub effective_address: Option<String>,
    pub effective_at: Option<DateTime<Utc>>,
    pub pending_address: Option<String>,
    pub pending_effective_not_before: Option<DateTime<Utc>>,
    pub pending_needs_operator_approval: bool,
    pub frozen: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Payouts {
    pub summary: PayoutSummary,
    pub address: Option<PayoutAddress>,
    pub payouts: Vec<PayoutRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PayoutChallenge {
    /// The EIP-4361 message to sign with `personal_sign`
    pub message: String,
    pub nonce: String,
    pub expires_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BindPayoutAddressRequest {
    pub address: String,
    pub nonce: String,
    /// `0x`-prefixed 65-byte signature
    pub signature: String,
    /// For a change: nonce and signature of the current address over the change
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cosign_nonce: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cosign_signature: Option<String>,
}

fn range_query(from: Option<DateTime<Utc>>, to: Option<DateTime<Utc>>) -> String {
    let mut params = Vec::new();
    if let Some(from) = from {
        params.push(format!("from={}", urlencoding::encode(&from.to_rfc3339())));
    }
    if let Some(to) = to {
        params.push(format!("to={}", urlencoding::encode(&to.to_rfc3339())));
    }
    if params.is_empty() {
        String::new()
    } else {
        format!("?{}", params.join("&"))
    }
}

impl BasilicaClient {
    /// Register the caller as a Bourse provider (repeating returns the existing profile)
    pub async fn create_bourse_provider(
        &self,
        request: &CreateProviderRequest,
    ) -> Result<ProviderProfile> {
        self.post("/v1/bourse/provider", request).await
    }

    pub async fn get_bourse_provider(&self) -> Result<ProviderProfile> {
        self.get("/v1/bourse/provider").await
    }

    pub async fn create_bourse_node(
        &self,
        request: &CreateNodeRequest,
    ) -> Result<CreateNodeResponse> {
        self.post("/v1/bourse/nodes", request).await
    }

    pub async fn list_bourse_nodes(&self) -> Result<Vec<BourseNodeDetail>> {
        self.get("/v1/bourse/nodes").await
    }

    pub async fn get_bourse_node(&self, node_id: &uuid::Uuid) -> Result<BourseNodeDetail> {
        self.get(&format!("/v1/bourse/nodes/{node_id}")).await
    }

    pub async fn set_bourse_node_price(
        &self,
        node_id: &uuid::Uuid,
        price_per_gpu_hour_cents: u32,
    ) -> Result<BourseNode> {
        #[derive(Serialize)]
        struct Body {
            price_per_gpu_hour_cents: u32,
        }
        self.patch(
            &format!("/v1/bourse/nodes/{node_id}"),
            &Body {
                price_per_gpu_hour_cents,
            },
        )
        .await
    }

    /// Replace the node's host keys; the node returns to `verifying`
    pub async fn set_bourse_node_host_keys(
        &self,
        node_id: &uuid::Uuid,
        host_key_lines: &[String],
    ) -> Result<BourseNode> {
        #[derive(Serialize)]
        struct Body<'a> {
            host_key_lines: &'a [String],
        }
        self.put(
            &format!("/v1/bourse/nodes/{node_id}/host-keys"),
            &Body { host_key_lines },
        )
        .await
    }

    /// Drain the node: no new rentals; it retires once its last rental ends
    pub async fn retire_bourse_node(&self, node_id: &uuid::Uuid) -> Result<BourseNode> {
        self.delete(&format!("/v1/bourse/nodes/{node_id}")).await
    }

    /// Ask for another address-claim probe schedule (limited to 3 a day)
    pub async fn request_bourse_node_probe(&self, node_id: &uuid::Uuid) -> Result<BourseNode> {
        self.post_empty(&format!("/v1/bourse/nodes/{node_id}/probe"))
            .await
    }

    pub async fn get_bourse_earnings(
        &self,
        from: Option<DateTime<Utc>>,
        to: Option<DateTime<Utc>>,
    ) -> Result<Vec<EarningsStatement>> {
        self.get(&format!("/v1/bourse/earnings{}", range_query(from, to)))
            .await
    }

    /// Balance (earned, vested, held, available, capped), addresses and past payouts
    pub async fn get_bourse_payouts(&self) -> Result<Payouts> {
        self.get("/v1/bourse/payouts").await
    }

    /// Get the EIP-4361 message to sign. `change_to` is required for `Cosign`
    /// and names the new address the signature approves.
    pub async fn bourse_payout_address_challenge(
        &self,
        address: &str,
        purpose: PayoutChallengePurpose,
        change_to: Option<&str>,
    ) -> Result<PayoutChallenge> {
        #[derive(Serialize)]
        struct Body<'a> {
            address: &'a str,
            purpose: PayoutChallengePurpose,
            #[serde(skip_serializing_if = "Option::is_none")]
            change_to: Option<&'a str>,
        }
        self.post(
            "/v1/bourse/payout-address/challenge",
            &Body {
                address,
                purpose,
                change_to,
            },
        )
        .await
    }

    pub async fn set_bourse_payout_address(
        &self,
        request: &BindPayoutAddressRequest,
    ) -> Result<ProviderProfile> {
        self.put("/v1/bourse/payout-address", request).await
    }

    /// Stop all payouts to the caller until it unfreezes after a fresh challenge
    pub async fn freeze_bourse_payout_address(&self) -> Result<ProviderProfile> {
        self.post_empty("/v1/bourse/payout-address/freeze").await
    }

    pub async fn unfreeze_bourse_payout_address(
        &self,
        nonce: &str,
        signature: &str,
    ) -> Result<ProviderProfile> {
        #[derive(Serialize)]
        struct Body<'a> {
            nonce: &'a str,
            signature: &'a str,
        }
        self.post(
            "/v1/bourse/payout-address/unfreeze",
            &Body { nonce, signature },
        )
        .await
    }

    pub async fn cancel_pending_bourse_payout_address(&self) -> Result<ProviderProfile> {
        self.delete("/v1/bourse/payout-address/pending").await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_query_encodes_only_the_bounds_given() {
        assert_eq!(range_query(None, None), "");
        let from = DateTime::parse_from_rfc3339("2026-01-02T03:04:05Z")
            .unwrap()
            .with_timezone(&Utc);
        assert_eq!(
            range_query(Some(from), None),
            "?from=2026-01-02T03%3A04%3A05%2B00%3A00"
        );
    }

    #[test]
    fn bind_request_omits_absent_cosignature() {
        let request = BindPayoutAddressRequest {
            address: "0xabc".into(),
            nonce: "n".into(),
            signature: "0x01".into(),
            cosign_nonce: None,
            cosign_signature: None,
        };
        let json = serde_json::to_value(&request).unwrap();
        assert!(json.get("cosign_signature").is_none());
    }

    use crate::client::ClientBuilder;
    use serde_json::json;
    use wiremock::matchers::{body_json, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const NODE: &str = "6f1c2b0e-7a3d-4c55-9a43-0d6f5b1e8c11";

    fn node_json() -> serde_json::Value {
        json!({
            "node_id": NODE, "ssh_ip": "203.0.113.7", "ssh_port": 22, "ssh_user": "basilica",
            "price_per_gpu_hour_cents": 150, "lifecycle": "active",
            "verification_state": "awaiting_setup", "verification_reason": "awaiting_setup",
            "gpu_model": null, "gpu_count": null, "address_claimed": false,
            "host_key_fingerprints": ["SHA256:abc"], "last_verified_at": null,
            "created_at": "2026-11-01T00:00:00Z"
        })
    }

    fn profile_json() -> serde_json::Value {
        json!({
            "user_id": "auth0|abc", "status": "active", "display_name": "P",
            "contact_email": "p@example.test", "country_code": "DE", "terms_version": "1",
            "terms_accepted_at": "2026-11-01T00:00:00Z", "status_reason": null,
            "created_at": "2026-11-01T00:00:00Z", "payout_address": null
        })
    }

    async fn client(server: &MockServer) -> BasilicaClient {
        ClientBuilder::default()
            .base_url(server.uri())
            .with_tokens("test-token", "refresh-token")
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn provider_and_node_calls_use_the_documented_routes() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/bourse/provider"))
            .and(header("Authorization", "Bearer test-token"))
            .and(body_json(json!({
                "display_name": "P", "contact_email": "p@example.test",
                "country_code": "DE", "terms_version": "1"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(profile_json()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/bourse/nodes"))
            .and(body_json(json!({
                "ssh_ip": "203.0.113.7", "ssh_port": 22, "ssh_user": "basilica",
                "price_per_gpu_hour_cents": 150, "host_key_lines": ["ssh-ed25519 AAAA"]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "node": node_json(), "authorized_keys_lines": ["cert-authority ..."],
                "setup_instructions": "steps"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/v1/bourse/nodes/{NODE}")))
            .respond_with(ResponseTemplate::new(200).set_body_json({
                let mut detail = node_json();
                detail["authorized_keys_lines"] = json!(["cert-authority ..."]);
                detail
            }))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/bourse/nodes"))
            .respond_with(ResponseTemplate::new(200).set_body_json({
                let mut detail = node_json();
                detail["authorized_keys_lines"] = json!(["cert-authority ..."]);
                json!([detail])
            }))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("PATCH"))
            .and(path(format!("/v1/bourse/nodes/{NODE}")))
            .and(body_json(json!({"price_per_gpu_hour_cents": 200})))
            .respond_with(ResponseTemplate::new(200).set_body_json(node_json()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("PUT"))
            .and(path(format!("/v1/bourse/nodes/{NODE}/host-keys")))
            .and(body_json(json!({"host_key_lines": ["ssh-ed25519 BBBB"]})))
            .respond_with(ResponseTemplate::new(200).set_body_json(node_json()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(path(format!("/v1/bourse/nodes/{NODE}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(node_json()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path(format!("/v1/bourse/nodes/{NODE}/probe")))
            .respond_with(ResponseTemplate::new(200).set_body_json(node_json()))
            .expect(1)
            .mount(&server)
            .await;

        let client = client(&server).await;
        let node_id: uuid::Uuid = NODE.parse().unwrap();
        let profile = client
            .create_bourse_provider(&CreateProviderRequest {
                display_name: "P".into(),
                contact_email: "p@example.test".into(),
                country_code: "DE".into(),
                terms_version: "1".into(),
            })
            .await
            .unwrap();
        assert_eq!(profile.status, ProviderStatus::Active);
        assert!(profile.payout_address.is_none());

        let created = client
            .create_bourse_node(&CreateNodeRequest {
                ssh_ip: "203.0.113.7".into(),
                ssh_port: 22,
                ssh_user: "basilica".into(),
                price_per_gpu_hour_cents: 150,
                host_key_lines: vec!["ssh-ed25519 AAAA".into()],
            })
            .await
            .unwrap();
        assert_eq!(
            created.node.verification_state,
            VerificationState::AwaitingSetup
        );
        assert_eq!(
            created.node.verification_reason,
            Some(VerificationReason::AwaitingSetup)
        );
        assert_eq!(created.authorized_keys_lines.len(), 1);

        let listed = client.list_bourse_nodes().await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].authorized_keys_lines.len(), 1);

        let detail = client.get_bourse_node(&node_id).await.unwrap();
        assert_eq!(detail.node.node_id, node_id);
        assert_eq!(detail.authorized_keys_lines.len(), 1);
        client.set_bourse_node_price(&node_id, 200).await.unwrap();
        client
            .set_bourse_node_host_keys(&node_id, &["ssh-ed25519 BBBB".to_string()])
            .await
            .unwrap();
        let retired = client.retire_bourse_node(&node_id).await.unwrap();
        assert_eq!(retired.lifecycle, NodeLifecycle::Active);
        client.request_bourse_node_probe(&node_id).await.unwrap();
    }

    #[tokio::test]
    async fn earnings_and_payout_calls_send_what_the_api_expects() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/bourse/earnings"))
            .and(query_param("from", "2026-01-02T03:04:05+00:00"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([{
                "epoch_start": "2026-01-02T00:00:00Z", "epoch_end": "2026-01-03T00:00:00Z",
                "settled_at": "2026-01-05T00:00:00Z",
                "lines": [{"category": "H100", "kind": "cu", "unscaled_usd": "2.000000",
                           "usd": "1.500000", "allocations": [{"node_id": NODE, "usd": "1.500000"}]}]
            }])))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/bourse/payout-address/challenge"))
            .and(body_json(json!({
                "address": "0xaa", "purpose": "cosign", "change_to": "0xbb"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "message": "m", "nonce": "n", "expires_at": "2026-11-01T00:10:00Z"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("PUT"))
            .and(path("/v1/bourse/payout-address"))
            .and(body_json(json!({
                "address": "0xbb", "nonce": "n", "signature": "0x01",
                "cosign_nonce": "c", "cosign_signature": "0x02"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(profile_json()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(path("/v1/bourse/payout-address/pending"))
            .respond_with(ResponseTemplate::new(200).set_body_json(profile_json()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/bourse/payout-address/unfreeze"))
            .and(body_json(json!({"nonce": "n", "signature": "0x03"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(profile_json()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/bourse/payouts"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "summary": {
                    "earned_usd": "10.000000", "vested_usd": "5.000000", "unvested_usd": "5.000000",
                    "forfeited_usd": "0.000000", "paid_usd": "0.000000", "available_usd": "5.000000",
                    "capped_usd": "0.000000", "held_usd": "0.000000", "min_payout_usd": "10.00",
                    "payouts_enabled": false, "as_of": "2026-11-01T00:00:00Z"
                },
                "address": null,
                "payouts": []
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = client(&server).await;
        let from = DateTime::parse_from_rfc3339("2026-01-02T03:04:05Z")
            .unwrap()
            .with_timezone(&Utc);
        let statements = client.get_bourse_earnings(Some(from), None).await.unwrap();
        assert_eq!(statements[0].lines[0].usd, "1.500000");
        assert_eq!(statements[0].lines[0].allocations[0].node_id, NODE);

        let challenge = client
            .bourse_payout_address_challenge("0xaa", PayoutChallengePurpose::Cosign, Some("0xbb"))
            .await
            .unwrap();
        assert_eq!(challenge.nonce, "n");
        client
            .set_bourse_payout_address(&BindPayoutAddressRequest {
                address: "0xbb".into(),
                nonce: "n".into(),
                signature: "0x01".into(),
                cosign_nonce: Some("c".into()),
                cosign_signature: Some("0x02".into()),
            })
            .await
            .unwrap();
        client.cancel_pending_bourse_payout_address().await.unwrap();
        client
            .unfreeze_bourse_payout_address("n", "0x03")
            .await
            .unwrap();
        let payouts = client.get_bourse_payouts().await.unwrap();
        assert!(!payouts.summary.payouts_enabled);
        assert!(payouts.address.is_none());
    }

    #[tokio::test]
    async fn a_refused_call_is_an_error_not_a_default_value() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/bourse/provider"))
            .respond_with(ResponseTemplate::new(403))
            .mount(&server)
            .await;
        assert!(client(&server).await.get_bourse_provider().await.is_err());
    }
}
