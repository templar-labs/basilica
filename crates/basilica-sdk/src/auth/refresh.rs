//! Token refresh functionality
//!
//! This module provides the core token refresh logic that is shared
//! between the SDK and CLI to avoid code duplication.

use super::provider_error::{refresh_error, TokenHttpClient};
use super::types::{AuthError, AuthResult, TokenSet};
use oauth2::{
    basic::BasicClient, AuthUrl, ClientId, RefreshToken, RequestTokenError, TokenResponse, TokenUrl,
};
use tracing::{debug, info};

/// Refresh an expired access token using the refresh token
///
/// This function calls the token endpoint to exchange a refresh token
/// for a new access token and refresh token pair.
///
/// # Arguments
/// * `refresh_token` - The refresh token to use for renewal
/// * `client_id` - Optional OAuth client ID (defaults to Auth0 client ID)
/// * `token_endpoint` - Optional token endpoint URL (defaults to Auth0 endpoint)
///
/// # Returns
/// A new TokenSet with fresh access and refresh tokens
///
/// # Errors
/// * `AuthError::AuthorizationDenied` - the login server refused this user
/// * `AuthError::InvalidToken` - the refresh token is expired, revoked or
///   otherwise no longer usable, so the user has to log in again
/// * `AuthError::InvalidResponse` - the server rejected the request for another reason
/// * `AuthError::NetworkError` - the server could not be reached or did not give
///   a usable answer; the refresh token may still be good
pub async fn refresh_access_token(
    refresh_token: &str,
    client_id: Option<&str>,
    token_endpoint: Option<&str>,
) -> AuthResult<TokenSet> {
    debug!("Refreshing access token");

    // Use provided values or fall back to Auth0 defaults
    let client_id = client_id.unwrap_or_else(|| basilica_common::auth0_client_id());
    let token_endpoint = token_endpoint.map(|s| s.to_string()).unwrap_or_else(|| {
        let domain = basilica_common::auth0_domain();
        format!("https://{}/oauth/token", domain)
    });

    // Create OAuth2 client
    let client = BasicClient::new(ClientId::new(client_id.to_string()))
        .set_auth_uri(
            AuthUrl::new(format!(
                "https://{}/authorize",
                basilica_common::auth0_domain()
            ))
            .map_err(|e| AuthError::ConfigError(format!("Invalid auth endpoint: {}", e)))?,
        )
        .set_token_uri(
            TokenUrl::new(token_endpoint.clone())
                .map_err(|e| AuthError::ConfigError(format!("Invalid token endpoint: {}", e)))?,
        );

    // Refresh token using oauth2 crate
    let http_client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| AuthError::NetworkError(format!("Token client creation failed: {}", e)))?;
    let token_response = client
        .exchange_refresh_token(&RefreshToken::new(refresh_token.to_string()))
        .request_async(&TokenHttpClient(http_client))
        .await
        .map_err(|e| match e {
            RequestTokenError::ServerResponse(response) => refresh_error(
                response.error().as_ref(),
                response.error_description().map(String::as_str),
            ),
            RequestTokenError::Request(e) => {
                AuthError::NetworkError(format!("Token refresh failed: {}", e))
            }
            e => AuthError::NetworkError(format!("Token refresh failed: {}", e)),
        })?;

    // Extract token information
    let access_token = token_response.access_token().secret().to_string();
    let new_refresh_token = token_response
        .refresh_token()
        .map(|rt| rt.secret().to_string())
        .unwrap_or_else(|| refresh_token.to_string()); // Keep old refresh token if new one not provided

    // Create TokenSet
    let token_set = TokenSet::new(access_token, new_refresh_token);

    info!("Token refresh completed successfully");
    Ok(token_set)
}

#[cfg(test)]
mod tests {
    use super::refresh_access_token;
    use crate::auth::AuthError;
    use wiremock::{
        matchers::{method, path},
        Mock, MockServer, ResponseTemplate,
    };

    #[tokio::test]
    async fn refresh_keeps_existing_refresh_token_when_provider_omits_rotation() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_raw(
                        r#"{"access_token":"new-access","token_type":"Bearer"}"#,
                        "application/json",
                    ),
            )
            .mount(&server)
            .await;

        let tokens = refresh_access_token(
            "existing-refresh",
            Some("test-client"),
            Some(&format!("{}/token", server.uri())),
        )
        .await
        .unwrap();
        assert_eq!(tokens.access_token, "new-access");
        assert_eq!(tokens.refresh_token, "existing-refresh");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        let body = String::from_utf8(requests[0].body.clone()).unwrap();
        assert!(body
            .split('&')
            .any(|field| field == "grant_type=refresh_token"));
        assert!(body
            .split('&')
            .any(|field| field == "client_id=test-client"));
        assert!(body
            .split('&')
            .any(|field| field == "refresh_token=existing-refresh"));
    }

    async fn refresh_against(response: ResponseTemplate) -> AuthError {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(response)
            .mount(&server)
            .await;
        let error = refresh_access_token(
            "secret-refresh",
            Some("test-client"),
            Some(&format!("{}/token", server.uri())),
        )
        .await
        .unwrap_err();
        assert!(!format!("{error} {error:?}").contains("secret-refresh"));
        error
    }

    fn oauth_error(status: u16, code: &str, description: Option<&str>) -> ResponseTemplate {
        let mut body = serde_json::json!({ "error": code });
        if let Some(description) = description {
            body["error_description"] = description.into();
        }
        ResponseTemplate::new(status).set_body_json(body)
    }

    #[tokio::test]
    async fn refresh_refusal_shows_the_provider_message() {
        let denied =
            "Please verify your email, then run 'basilica login' again. Help: contact@tplr.ai";
        // Status 500 is what Auth0 sends when a post-login Action denies a refresh
        for (status, code) in [
            (500, "access_denied"),
            (403, "access_denied"),
            (403, "unauthorized"),
        ] {
            let error = refresh_against(oauth_error(status, code, Some(denied))).await;
            assert!(
                matches!(&error, AuthError::AuthorizationDenied(text) if text == denied),
                "{error}"
            );
        }

        let error = refresh_against(oauth_error(403, "access_denied", None)).await;
        assert_eq!(
            error.to_string(),
            "Authorization denied: The login server refused to renew your session. Run 'basilica login' to sign in again."
        );

        let error = refresh_against(oauth_error(
            401,
            "unauthorized",
            Some("user is \u{1b}[31mblocked."),
        ))
        .await;
        assert_eq!(
            error.to_string(),
            "Authorization denied: user is [31mblocked. Run 'basilica login' to sign in again."
        );
    }

    #[tokio::test]
    async fn unusable_refresh_token_asks_for_a_new_login() {
        let error = refresh_against(oauth_error(
            403,
            "invalid_grant",
            Some("Unknown or invalid refresh token."),
        ))
        .await;
        assert!(matches!(&error, AuthError::InvalidToken(_)), "{error}");
        assert_eq!(
            error.to_string(),
            "Invalid token: Your saved login is no longer accepted: Unknown or invalid refresh token. Run 'basilica login' to sign in again."
        );
    }

    #[tokio::test]
    async fn other_rejections_are_not_reported_as_network_errors() {
        let error = refresh_against(oauth_error(401, "invalid_client", None)).await;
        assert!(
            matches!(&error, AuthError::InvalidResponse(text) if text.contains("invalid_client")),
            "{error}"
        );
    }

    #[tokio::test]
    async fn unknown_error_codes_cannot_control_the_terminal() {
        let error = refresh_against(oauth_error(400, "odd\u{1b}[2J", None)).await;
        assert!(error.to_string().contains("(odd [2J)"), "{error}");
        let error = refresh_against(oauth_error(400, "odd\u{1b}[2J", Some("why"))).await;
        assert!(error.to_string().contains("(odd [2J: why)"), "{error}");
    }

    #[tokio::test]
    async fn transient_server_failures_stay_network_errors() {
        for response in [
            oauth_error(503, "temporarily_unavailable", None),
            oauth_error(
                429,
                "too_many_requests",
                Some("Global limit has been reached"),
            ),
            ResponseTemplate::new(502).set_body_string("<html>Bad gateway</html>"),
            ResponseTemplate::new(503),
            // The status decides, whatever the body says
            oauth_error(503, "Service Unavailable", None),
            oauth_error(429, "access_denied", Some("Too many requests")),
            oauth_error(500, "access_denied", None),
            oauth_error(500, "access_denied", Some(" ")),
            oauth_error(500, "unauthorized", Some("blocked")),
            oauth_error(
                500,
                "invalid_grant",
                Some("Unknown or invalid refresh token."),
            ),
            oauth_error(502, "access_denied", Some("blocked")),
            oauth_error(503, "invalid_grant", None),
            oauth_error(502, "unauthorized", None),
            // and so do these codes when the status does not
            oauth_error(400, "server_error", None),
            oauth_error(400, "temporarily_unavailable", None),
            oauth_error(400, "too_many_requests", None),
        ] {
            let error = refresh_against(response).await;
            assert!(matches!(&error, AuthError::NetworkError(_)), "{error}");
        }
    }

    #[tokio::test]
    async fn unreachable_server_stays_a_network_error() {
        // Nothing listens on port 1 of the loopback interface.
        let error = refresh_access_token(
            "secret-refresh",
            Some("test-client"),
            Some("http://127.0.0.1:1/token"),
        )
        .await
        .unwrap_err();
        assert!(matches!(&error, AuthError::NetworkError(_)), "{error}");
    }

    #[tokio::test]
    async fn token_client_does_not_follow_provider_redirects() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(
                ResponseTemplate::new(302)
                    .insert_header("location", format!("{}/leak", server.uri()).as_str()),
            )
            .mount(&server)
            .await;

        assert!(refresh_access_token(
            "existing-refresh",
            Some("test-client"),
            Some(&format!("{}/token", server.uri())),
        )
        .await
        .is_err());
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].url.path(), "/token");
    }
}
