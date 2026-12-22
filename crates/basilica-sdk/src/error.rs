//! Error types for the Basilica SDK

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Main error type for the Basilica SDK
///
/// New variants may be added in a minor release; match with a wildcard arm.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ApiError {
    /// HTTP client error
    #[error("HTTP client error: {0}")]
    HttpClient(#[from] reqwest::Error),

    /// Missing authentication (no token provided)
    #[error("Authentication required: {message}")]
    MissingAuthentication { message: String },

    /// Authentication error (expired/invalid token)
    #[error("Authentication error: {message}")]
    Authentication { message: String },

    /// Authorization error
    #[error("Authorization error: {message}")]
    Authorization { message: String },

    /// Rate limit exceeded
    #[error("Rate limit exceeded")]
    RateLimitExceeded,

    /// Invalid request
    #[error("Invalid request: {message}")]
    InvalidRequest { message: String },

    /// Not found
    #[error("Resource not found: {resource}")]
    NotFound { resource: String },

    /// Bad request with message
    #[error("Bad request: {message}")]
    BadRequest { message: String },

    /// Conflict error (e.g., duplicate resource)
    #[error("Conflict: {message}")]
    Conflict { message: String },

    /// Internal server error
    #[error("Internal server error: {message}")]
    Internal { message: String },

    /// Service unavailable
    #[error("Service temporarily unavailable")]
    ServiceUnavailable,

    /// Timeout error
    #[error("Request timeout")]
    Timeout,

    /// Quota exceeded error
    #[error("Quota exceeded: {message}")]
    QuotaExceeded { message: String },

    /// Generic API response error with status code
    #[error("API error ({status}): {message}")]
    ApiResponse { status: u16, message: String },

    /// HTTP 402: the account balance does not cover the request.
    #[error("Insufficient balance: {message}")]
    InsufficientBalance { message: String },

    /// A sandbox route (`/v1/sandboxes`) answered with its error envelope
    /// `{"error":{"code","message","request_id"}}`. `insufficient_balance`
    /// maps to [`ApiError::InsufficientBalance`] instead.
    #[error("Sandbox API error ({status} {}): {message} (request id {request_id})", code_str(*.code))]
    Sandbox {
        status: u16,
        code: SandboxErrorCode,
        message: String,
        request_id: String,
    },
}

/// The `code` of a sandbox API error envelope. Codes this SDK does not know
/// parse as [`SandboxErrorCode::Unknown`].
pub use basilica_protocol::sandbox::rest::ErrorCode as SandboxErrorCode;

/// The wire string of a sandbox error code (`"quota_exceeded"`).
pub fn code_str(code: SandboxErrorCode) -> &'static str {
    match code {
        SandboxErrorCode::InvalidRequest => "invalid_request",
        SandboxErrorCode::ImageNotAllowed => "image_not_allowed",
        SandboxErrorCode::QuotaExceeded => "quota_exceeded",
        SandboxErrorCode::RateLimited => "rate_limited",
        SandboxErrorCode::InsufficientBalance => "insufficient_balance",
        SandboxErrorCode::NotFound => "not_found",
        SandboxErrorCode::Forbidden => "forbidden",
        SandboxErrorCode::Conflict => "conflict",
        SandboxErrorCode::SandboxClusterUnavailable => "sandbox_cluster_unavailable",
        SandboxErrorCode::BillingUnavailable => "billing_unavailable",
        SandboxErrorCode::SandboxesDisabled => "sandboxes_disabled",
        SandboxErrorCode::Unauthorized => "unauthorized",
        SandboxErrorCode::TokenExpired => "token_expired",
        SandboxErrorCode::Internal => "internal",
        _ => "unknown",
    }
}

/// Result type alias
pub type Result<T> = std::result::Result<T, ApiError>;

impl ApiError {
    /// Get error code for this error
    pub fn error_code(&self) -> &'static str {
        match self {
            ApiError::HttpClient(_) => "BASILICA_API_HTTP_CLIENT_ERROR",
            ApiError::MissingAuthentication { .. } => "BASILICA_API_AUTH_MISSING",
            ApiError::Authentication { .. } => "BASILICA_API_AUTH_ERROR",
            ApiError::Authorization { .. } => "BASILICA_API_AUTHZ_ERROR",
            ApiError::RateLimitExceeded => "BASILICA_API_RATE_LIMIT",
            ApiError::InvalidRequest { .. } => "BASILICA_API_INVALID_REQUEST",
            ApiError::NotFound { .. } => "BASILICA_API_NOT_FOUND",
            ApiError::BadRequest { .. } => "BASILICA_API_BAD_REQUEST",
            ApiError::Conflict { .. } => "BASILICA_API_CONFLICT",
            ApiError::Internal { .. } => "BASILICA_API_INTERNAL_ERROR",
            ApiError::ServiceUnavailable => "BASILICA_API_SERVICE_UNAVAILABLE",
            ApiError::Timeout => "BASILICA_API_TIMEOUT",
            ApiError::QuotaExceeded { .. } => "BASILICA_API_QUOTA_EXCEEDED",
            ApiError::ApiResponse { .. } => "BASILICA_API_RESPONSE_ERROR",
            ApiError::InsufficientBalance { .. } => "BASILICA_API_INSUFFICIENT_BALANCE",
            ApiError::Sandbox { .. } => "BASILICA_API_SANDBOX_ERROR",
        }
    }

    /// Check if error is retryable
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            ApiError::HttpClient(_)
                | ApiError::Timeout
                | ApiError::ServiceUnavailable
                | ApiError::Sandbox {
                    code: SandboxErrorCode::RateLimited
                        | SandboxErrorCode::SandboxClusterUnavailable
                        | SandboxErrorCode::BillingUnavailable,
                    ..
                }
        )
    }

    /// Check if error is a client error
    pub fn is_client_error(&self) -> bool {
        matches!(
            self,
            ApiError::MissingAuthentication { .. }
                | ApiError::Authentication { .. }
                | ApiError::Authorization { .. }
                | ApiError::RateLimitExceeded
                | ApiError::InvalidRequest { .. }
                | ApiError::NotFound { .. }
                | ApiError::BadRequest { .. }
                | ApiError::Conflict { .. }
                | ApiError::QuotaExceeded { .. }
                | ApiError::InsufficientBalance { .. }
        ) || matches!(self, ApiError::Sandbox { status, .. } if (400..500).contains(status))
    }
}

/// Error response structure from API
#[derive(Debug, Serialize, Deserialize)]
pub struct ErrorResponse {
    /// Error details
    pub error: ErrorDetails,
}

/// Error details structure
#[derive(Debug, Serialize, Deserialize)]
pub struct ErrorDetails {
    /// Error code
    pub code: String,

    /// Human-readable error message
    pub message: String,

    /// ISO 8601 timestamp
    pub timestamp: chrono::DateTime<chrono::Utc>,

    /// Whether the error is retryable
    pub retryable: bool,
}
