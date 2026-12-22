//! Authentication-related types and data structures
//!
//! This module defines all the types used throughout the auth module
//! including configuration, token data, and error types.

use basilica_sdk::auth::provider_error::{
    is_refusal, printable_provider_text, provider_description,
};
use basilica_sdk::auth::AuthError as SdkAuthError;

/// Result type for authentication operations
pub type AuthResult<T> = Result<T, AuthError>;

/// Authentication configuration
#[derive(Debug, Clone)]
pub struct AuthConfig {
    /// OAuth client ID
    pub client_id: String,
    /// OAuth authorization endpoint URL
    pub auth_endpoint: String,
    /// OAuth token endpoint URL
    pub token_endpoint: String,
    /// OAuth device authorization endpoint URL (for device flow)
    pub device_auth_endpoint: Option<String>,
    /// OAuth token revocation endpoint URL
    pub revoke_endpoint: Option<String>,
    /// Redirect URI for OAuth callback
    pub redirect_uri: String,
    /// OAuth scopes to request
    pub scopes: Vec<String>,
    /// Additional OAuth parameters
    pub additional_params: std::collections::HashMap<String, String>,
}

/// Authentication errors
#[derive(Debug, thiserror::Error)]
pub enum AuthError {
    /// OAuth authorization was denied by user
    #[error("Authorization denied: {0}")]
    AuthorizationDenied(String),

    /// Network error during OAuth flow
    #[error("Network error: {0}")]
    NetworkError(String),

    /// Invalid OAuth response
    #[error("Invalid OAuth response: {0}")]
    InvalidResponse(String),

    /// Token storage error
    #[error("Token storage error: {0}")]
    StorageError(String),

    /// Configuration error
    #[error("Configuration error: {0}")]
    ConfigError(String),

    /// PKCE generation or validation error
    #[error("PKCE error: {0}")]
    PkceError(String),

    /// State parameter mismatch (CSRF protection)
    #[error("State mismatch: expected {expected}, got {actual}")]
    StateMismatch { expected: String, actual: String },

    /// Token expired
    #[error("Token expired")]
    TokenExpired,

    /// Invalid token format
    #[error("Invalid token: {0}")]
    InvalidToken(String),

    /// Callback server error
    #[error("Callback server error: {0}")]
    CallbackServerError(String),

    /// Device flow specific errors
    #[error("Device flow error: {0}")]
    DeviceFlowError(String),

    /// Timeout during authorization flow
    #[error("Authorization timeout")]
    Timeout,

    /// User is not logged in / no tokens found
    #[error("User not logged in. Run 'basilica login' to authenticate")]
    UserNotLoggedIn,

    /// Generic IO error
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    /// Serialization/deserialization error
    #[error("Serialization error: {0}")]
    SerdeError(#[from] serde_json::Error),
}

impl From<SdkAuthError> for AuthError {
    fn from(error: SdkAuthError) -> Self {
        match error {
            SdkAuthError::AuthorizationDenied(text) => Self::AuthorizationDenied(text),
            SdkAuthError::InvalidToken(text) => Self::InvalidToken(text),
            SdkAuthError::InvalidResponse(text) => Self::InvalidResponse(text),
            SdkAuthError::ConfigError(text) => Self::ConfigError(text),
            SdkAuthError::NetworkError(text) => Self::NetworkError(text),
            other => Self::NetworkError(other.to_string()),
        }
    }
}

/// Turn an OAuth error code and description received during sign-in into an
/// error whose text is safe to print.
pub(super) fn sign_in_error(code: &str, description: Option<&str>) -> AuthError {
    let description = provider_description(description);
    if is_refusal(code) {
        return AuthError::AuthorizationDenied(description.unwrap_or_else(|| {
            "The login server refused this sign-in. If the browser page gave a reason, \
             fix that first, then run 'basilica login' again."
                .to_string()
        }));
    }
    let code = printable_provider_text(code);
    AuthError::InvalidResponse(match description {
        Some(text) => format!("Sign-in failed ({code}): {text}"),
        None => format!("Sign-in failed ({code}). Run 'basilica login' to try again."),
    })
}
