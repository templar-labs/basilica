//! CLI-specific client creation and authentication management
//!
//! This module handles creating authenticated BasilicaClient instances specifically
//! for CLI usage, including JWT token retrieval, refresh, and fallback authentication.
//!
//! This is distinct from the general HTTP client library in basilica-api/src/client.rs
//! which provides the underlying HTTP client functionality.

use std::path::PathBuf;
use std::time::Duration;

use crate::auth::{AuthError, AuthResult, OAuthFlow, TokenSet, TokenStore};
use crate::config::CliConfig;
use crate::error::{CliError, Result};
use basilica_sdk::{BasilicaClient, ClientBuilder};
use color_eyre::eyre::{eyre, Context};
use tracing::{debug, warn};

/// Creates an authenticated BasilicaClient with JWT
///
/// This function:
/// 1. Attempts to use JWT tokens from TokenStore
/// 2. Refreshes expired tokens if possible
///
/// # Arguments
/// * `config` - CLI configuration
pub async fn create_authenticated_client(config: &CliConfig) -> Result<BasilicaClient> {
    let data_dir = CliConfig::data_dir().map_err(|_| AuthError::UserNotLoggedIn)?;
    let oauth_flow = OAuthFlow::new(crate::config::create_auth_config_with_port(0));
    client_from_stored_login(config, data_dir, &oauth_flow).await
}

async fn client_from_stored_login(
    config: &CliConfig,
    data_dir: PathBuf,
    oauth_flow: &OAuthFlow,
) -> Result<BasilicaClient> {
    let api_url = config.api.base_url.clone();

    let mut builder = ClientBuilder::default()
        .base_url(api_url)
        .timeout(Duration::from_secs(config.api.request_timeout));

    // Use JWT authentication with token manager support
    match get_valid_jwt_tokens(data_dir, oauth_flow).await {
        Ok(tokens) => {
            debug!("Using JWT authentication with automatic token refresh");
            builder = builder.with_tokens(tokens.access_token, tokens.refresh_token);
        }
        // The login server turned the stored login down: keep its reason
        Err(err @ CliError::Auth(_)) => return Err(err),
        // Provide a more helpful error message using our custom error type
        Err(_) => return Err(CliError::from(AuthError::UserNotLoggedIn)),
    }

    builder
        .build()
        .map_err(|e| eyre!("Failed to build client: {}", e).into())
}

/// Alias for create_authenticated_client for backward compatibility
pub async fn create_client(config: &CliConfig) -> Result<BasilicaClient> {
    create_authenticated_client(config).await
}

/// Gets valid JWT tokens with pre-emptive refresh
///
/// This function checks if the stored token needs refresh and refreshes it
/// before returning, ensuring the API client always gets valid tokens.
async fn get_valid_jwt_tokens(data_dir: PathBuf, oauth_flow: &OAuthFlow) -> Result<TokenSet> {
    let token_store = TokenStore::new(data_dir)
        .await
        .wrap_err("Failed to initialize token store")?;

    // Try to get stored tokens
    let tokens = token_store
        .retrieve_tokens()
        .await
        .wrap_err("Failed to retrieve authentication tokens")?
        .ok_or_else(|| CliError::from(AuthError::UserNotLoggedIn))?;

    Ok(refresh_if_needed(&token_store, oauth_flow, tokens).await?)
}

/// Refreshes `tokens` when they are close to expiry.
///
/// Fails only when the login server refuses the stored login. After any other
/// failure the current tokens are returned, as they might still work. Stored
/// tokens are never deleted here.
async fn refresh_if_needed(
    token_store: &TokenStore,
    oauth_flow: &OAuthFlow,
    tokens: TokenSet,
) -> AuthResult<TokenSet> {
    if !tokens.needs_refresh() {
        return Ok(tokens);
    }
    debug!("Token needs refresh, attempting to refresh pre-emptively");

    match oauth_flow.refresh_access_token(&tokens.refresh_token).await {
        Ok(new_tokens) => {
            debug!("Successfully refreshed tokens pre-emptively");
            // Store new tokens
            if let Err(e) = token_store.store_tokens(&new_tokens).await {
                warn!("Failed to store refreshed tokens: {}", e);
            }
            Ok(new_tokens)
        }
        Err(e @ (AuthError::AuthorizationDenied(_) | AuthError::InvalidToken(_))) => Err(e),
        Err(e) => {
            warn!("Failed to refresh token pre-emptively: {}", e);
            Ok(tokens)
        }
    }
}

/// Checks if the user is authenticated (has valid tokens)
pub async fn is_authenticated() -> bool {
    let data_dir = match CliConfig::data_dir() {
        Ok(dir) => dir,
        Err(_) => return false,
    };
    let token_store = match TokenStore::new(data_dir).await {
        Ok(store) => store,
        Err(_) => return false,
    };

    match token_store.retrieve_tokens().await {
        Ok(Some(tokens)) => !tokens.is_expired(),
        Ok(None) => false,
        Err(_) => false,
    }
}

/// Clears stored authentication tokens
pub async fn clear_authentication() -> Result<()> {
    let data_dir = CliConfig::data_dir().wrap_err("Failed to get data directory")?;
    let token_store = TokenStore::new(data_dir)
        .await
        .wrap_err("Failed to initialize token store")?;
    token_store
        .delete_tokens()
        .await
        .wrap_err("Failed to delete authentication tokens")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::AuthConfig;
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
    use wiremock::{matchers::method, Mock, MockServer, ResponseTemplate};

    fn expired_tokens() -> TokenSet {
        let payload = URL_SAFE_NO_PAD.encode(r#"{"iat":1,"exp":2}"#);
        TokenSet::new(format!("h.{payload}.s"), "stored-refresh".to_string())
    }

    fn flow(token_endpoint: String) -> OAuthFlow {
        OAuthFlow::new(AuthConfig {
            client_id: "test-client".to_string(),
            auth_endpoint: "https://auth.example.test/authorize".to_string(),
            token_endpoint,
            device_auth_endpoint: None,
            revoke_endpoint: None,
            redirect_uri: "http://127.0.0.1:51413/callback".to_string(),
            scopes: vec![],
            additional_params: Default::default(),
        })
    }

    /// Refresh an expired stored login against `token_endpoint`, and check the
    /// stored login is untouched afterwards.
    async fn refresh_expired(token_endpoint: String) -> AuthResult<TokenSet> {
        let dir = tempfile::tempdir().unwrap();
        let store = TokenStore::new(dir.path().to_path_buf()).await.unwrap();
        let tokens = expired_tokens();
        store.store_tokens(&tokens).await.unwrap();
        let result = refresh_if_needed(&store, &flow(token_endpoint), tokens).await;
        let stored = store.retrieve_tokens().await.unwrap().unwrap();
        assert_eq!(stored.refresh_token, "stored-refresh");
        result
    }

    async fn server_answering(status: u16, code: &str) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(status).set_body_json(serde_json::json!({
                    "error": code, "error_description": "the reason"
                })),
            )
            .mount(&server)
            .await;
        server
    }

    async fn refresh_answered_with(status: u16, code: &str) -> AuthResult<TokenSet> {
        let server = server_answering(status, code).await;
        refresh_expired(server.uri()).await
    }

    #[tokio::test]
    async fn creating_a_client_keeps_the_refusal_reason() {
        let dir = tempfile::tempdir().unwrap();
        let config = CliConfig::default();
        // Status 500 is what Auth0 sends when a post-login Action denies a refresh
        let server = server_answering(500, "access_denied").await;
        let flow = flow(server.uri());

        let result = client_from_stored_login(&config, dir.path().to_path_buf(), &flow).await;
        assert!(matches!(
            result.err(),
            Some(CliError::Auth(AuthError::UserNotLoggedIn))
        ));

        let store = TokenStore::new(dir.path().to_path_buf()).await.unwrap();
        store.store_tokens(&expired_tokens()).await.unwrap();
        let result = client_from_stored_login(&config, dir.path().to_path_buf(), &flow).await;
        assert!(matches!(
            result.err(),
            Some(CliError::Auth(AuthError::AuthorizationDenied(text))) if text.contains("the reason")
        ));
    }

    #[tokio::test]
    async fn refused_refresh_reports_the_reason_and_keeps_the_stored_login() {
        let error = refresh_answered_with(403, "access_denied")
            .await
            .unwrap_err();
        assert!(
            matches!(&error, AuthError::AuthorizationDenied(text) if text.contains("the reason"))
        );
        let error = refresh_answered_with(403, "invalid_grant")
            .await
            .unwrap_err();
        assert!(matches!(&error, AuthError::InvalidToken(text) if text.contains("the reason")));
    }

    #[tokio::test]
    async fn transient_refresh_failure_keeps_using_the_current_tokens() {
        // Nothing listens on port 1 of the loopback interface.
        let offline = refresh_expired("http://127.0.0.1:1/token".to_string()).await;
        let busy = refresh_answered_with(503, "temporarily_unavailable").await;
        for tokens in [offline, busy] {
            assert_eq!(tokens.unwrap().refresh_token, "stored-refresh");
        }
    }
}
