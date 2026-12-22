//! API Types and Data Transfer Objects
//!
//! All request/response types, enums, and shared data structures for the verifier API

use crate::rental::RentalState;
use basilica_common::LocationProfile;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Request to rent GPU capacity
#[derive(Debug, Deserialize, Serialize)]
pub struct RentCapacityRequest {
    pub gpu_requirements: GpuRequirements,
    pub ssh_public_key: String,
    pub docker_image: String,
    pub env_vars: Option<HashMap<String, String>>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct GpuRequirements {
    pub min_memory_gb: u32,
    pub gpu_type: Option<String>,
    pub gpu_count: u32,
}

impl Default for GpuRequirements {
    fn default() -> Self {
        Self {
            min_memory_gb: 0,
            gpu_type: Some("b200".to_string()),
            gpu_count: 0,
        }
    }
}

/// Response for capacity rental request
#[derive(Debug, Serialize, Deserialize)]
pub struct RentCapacityResponse {
    pub rental_id: String,
    pub node: NodeDetails,
    pub ssh_access: SshAccess,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkSpeedInfo {
    pub download_mbps: Option<f64>,
    pub upload_mbps: Option<f64>,
    pub test_timestamp: Option<chrono::DateTime<chrono::Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeDetails {
    pub id: String,
    pub gpu_specs: Vec<GpuSpec>,
    pub cpu_specs: CpuSpec,
    pub location: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub network_speed: Option<NetworkSpeedInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hourly_rate_cents: Option<i32>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct GpuSpec {
    pub name: String,
    pub memory_gb: u32,
    pub compute_capability: String,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct CpuSpec {
    pub cores: u32,
    pub model: String,
    pub memory_gb: u32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SshAccess {
    pub host: String,
    pub port: u16,
    pub username: String,
}

/// Request to terminate a rental
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TerminateRentalRequest {
    pub reason: Option<String>,
}

/// Rental status information
#[derive(Debug, Serialize, Deserialize)]
pub struct RentalStatusResponse {
    pub rental_id: String,
    pub status: RentalStatus,
    pub node: NodeDetails,
    /// The Bourse provider that owns this node
    pub bourse_provider_id: String,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub updated_at: chrono::DateTime<chrono::Utc>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RentalStatus {
    Pending,
    Active,
    Terminated,
    Failed,
}

/// Available nodes listing
#[derive(Debug, Serialize, Deserialize)]
pub struct ListAvailableNodesResponse {
    pub available_nodes: Vec<AvailableNode>,
    pub total_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvailableNode {
    pub node: NodeDetails,
    pub availability: AvailabilityInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvailabilityInfo {
    pub available_until: Option<chrono::DateTime<chrono::Utc>>,
}

/// Query parameters for listing available nodes
#[derive(Debug, Deserialize, Serialize)]
pub struct ListAvailableNodesQuery {
    /// Filter for available nodes only (default: true for /nodes endpoint)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub available: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_gpu_memory: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_gpu_count: Option<u32>,
    /// Filter by location (city/region/country)
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub location: Option<LocationProfile>,
}

/// Log streaming query parameters
#[derive(Debug, Deserialize, Serialize)]
pub struct LogQuery {
    pub follow: Option<bool>,
    pub tail: Option<u32>,
}

/// Verification trigger request
#[derive(Debug, Deserialize)]
pub struct TriggerVerificationRequest {
    pub verification_type: String,
    pub node_id: Option<String>,
}

/// Verification trigger response
#[derive(Debug, Serialize)]
pub struct TriggerVerificationResponse {
    pub verification_id: String,
    pub status: String,
    pub estimated_completion: chrono::DateTime<chrono::Utc>,
}

/// Rental list item for API response
#[derive(Debug, Serialize, Deserialize)]
pub struct RentalListItem {
    pub rental_id: String,
    pub node_id: String,
    pub container_id: String,
    pub state: RentalState,
    pub created_at: String,
    pub bourse_provider_id: String,
    pub container_image: String,
    /// GPU specifications for this rental's node
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_specs: Option<Vec<GpuSpec>>,
    /// CPU specifications for this rental's node
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_specs: Option<CpuSpec>,
    /// Location of the node
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    /// Network speed information for this rental's node
    #[serde(skip_serializing_if = "Option::is_none")]
    pub network_speed: Option<NetworkSpeedInfo>,
}

/// Response for listing rentals
#[derive(Debug, Serialize, Deserialize)]
pub struct ListRentalsResponse {
    pub rentals: Vec<RentalListItem>,
    pub total_count: usize,
}

/// API error type
#[derive(Debug)]
pub enum ApiError {
    NotFound(String),
    BadRequest(String),
    Unauthorized,
    InternalError(String),
}

impl axum::response::IntoResponse for ApiError {
    fn into_response(self) -> axum::response::Response {
        use axum::http::StatusCode;
        use axum::Json;

        let (status, message) = match self {
            ApiError::NotFound(msg) => (StatusCode::NOT_FOUND, msg),
            ApiError::BadRequest(msg) => (StatusCode::BAD_REQUEST, msg),
            ApiError::Unauthorized => (StatusCode::UNAUTHORIZED, "Unauthorized".to_string()),
            ApiError::InternalError(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg),
        };

        let body = Json(serde_json::json!({
            "error": message,
            "timestamp": chrono::Utc::now()
        }));

        (status, body).into_response()
    }
}
