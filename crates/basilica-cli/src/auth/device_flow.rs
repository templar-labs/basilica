//! Device Authorization Grant implementation (RFC 8628)
//!
//! This module implements OAuth 2.0 Device Authorization Grant for
//! devices that lack a web browser or have limited input capabilities.

use super::types::{sign_in_error, AuthConfig, AuthError, AuthResult};
use crate::output::print_info;
use basilica_sdk::auth::provider_error::{
    is_unavailable, printable_provider_text, provider_description, unavailable_text,
};
use basilica_sdk::auth::TokenSet;
use console::{style, Term};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

/// The device flow cannot ask for the login page (it has no `prompt` parameter),
/// and the browser may still hold the refused session.
const PRIVATE_WINDOW_HINT: &str = "If the browser skips the login page when you try again, \
     open the link in a private window.";

/// Device authorization response from the OAuth provider
#[derive(Debug, Clone, Deserialize)]
pub struct DeviceAuthResponse {
    pub device_code: String,
    pub user_code: String,
    pub verification_uri: String,
    pub verification_uri_complete: Option<String>,
    pub expires_in: u64,
    pub interval: Option<u64>,
}

/// Device authorization request
#[derive(Debug, Serialize)]
struct DeviceAuthRequest {
    client_id: String,
    scope: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    audience: Option<String>,
}

/// Token request for device flow
#[derive(Debug, Serialize)]
struct DeviceTokenRequest {
    grant_type: String,
    device_code: String,
    client_id: String,
}

/// Device flow polling response
#[derive(Debug, Deserialize)]
struct PollResponse {
    error: Option<String>,
    error_description: Option<String>,
    access_token: Option<String>,
    refresh_token: Option<String>,
    scope: Option<String>,
}

/// Device authorization flow implementation
pub struct DeviceFlow {
    config: AuthConfig,
}

impl DeviceFlow {
    /// Create a new device flow instance
    pub fn new(config: AuthConfig) -> Self {
        Self { config }
    }

    /// Initiate device authorization flow
    pub async fn initiate_device_auth(&self) -> AuthResult<DeviceAuthResponse> {
        let device_endpoint = self.config.device_auth_endpoint.as_ref().ok_or_else(|| {
            AuthError::ConfigError("Device authorization endpoint not configured".to_string())
        })?;

        let scope = self.config.scopes.join(" ");
        let request_body = DeviceAuthRequest {
            client_id: self.config.client_id.clone(),
            scope,
            audience: Some(basilica_common::auth0_audience().to_string()),
        };

        let client = reqwest::Client::new();
        let response = client
            .post(device_endpoint)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .form(&request_body)
            .send()
            .await
            .map_err(|e| AuthError::NetworkError(e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            if is_unavailable(status, error_text.as_bytes()) {
                return Err(AuthError::NetworkError(unavailable_text(status)));
            }
            return Err(AuthError::InvalidResponse(format!(
                "Device auth request failed: {}",
                printable_provider_text(&error_text)
            )));
        }

        let auth_response: DeviceAuthResponse = response.json().await.map_err(|e| {
            AuthError::InvalidResponse(format!("Failed to parse device auth response: {}", e))
        })?;

        Ok(auth_response)
    }

    /// Display user instructions for device authorization
    pub fn display_user_instructions(&self, response: &DeviceAuthResponse) -> AuthResult<()> {
        let formatted_code = response.user_code.clone();

        println!("1. Visit: {}", style(&response.verification_uri).dim());
        println!("2. Enter code: {}", style(&formatted_code).bold());

        if let Some(complete_uri) = &response.verification_uri_complete {
            println!(
                "\n   Or visit this direct link: {}",
                style(complete_uri).dim()
            );
        }

        println!();
        print_info("Waiting for authentication...");
        print_info("Press Ctrl+C to cancel");

        Ok(())
    }

    /// Poll for device authorization completion
    pub async fn poll_for_token(
        &self,
        device_code: &str,
        interval: Duration,
    ) -> AuthResult<TokenSet> {
        let client = reqwest::Client::new();
        let mut current_interval = interval;
        let start_time = Instant::now();
        let timeout_duration = Duration::from_secs(600); // 10 minute timeout

        let request_body = DeviceTokenRequest {
            grant_type: "urn:ietf:params:oauth:grant-type:device_code".to_string(),
            device_code: device_code.to_string(),
            client_id: self.config.client_id.clone(),
        };

        loop {
            // Check for timeout
            if start_time.elapsed() > timeout_duration {
                return Err(AuthError::Timeout);
            }

            // Wait for the specified interval
            tokio::time::sleep(current_interval).await;

            // Make the poll request
            let response = client
                .post(&self.config.token_endpoint)
                .header("Content-Type", "application/x-www-form-urlencoded")
                .form(&request_body)
                .send()
                .await
                .map_err(|e| AuthError::NetworkError(e.to_string()))?;

            let status = response.status();
            let response_text = response
                .text()
                .await
                .map_err(|e| AuthError::NetworkError(e.to_string()))?;

            // Auth0 sends `slow_down` with status 429, so let that one through
            let keep_polling = serde_json::from_str::<PollResponse>(&response_text)
                .ok()
                .and_then(|poll| poll.error)
                .is_some_and(|code| code == "slow_down" || code == "authorization_pending");
            if is_unavailable(status, response_text.as_bytes()) && !keep_polling {
                return Err(AuthError::NetworkError(unavailable_text(status)));
            }

            match self.handle_poll_response(&response_text)? {
                Some(token_set) => return Ok(token_set),
                None => {
                    // Check if we need to slow down
                    if let Ok(poll_response) = serde_json::from_str::<PollResponse>(&response_text)
                    {
                        if poll_response.error.as_deref() == Some("slow_down") {
                            current_interval = Duration::from_secs(current_interval.as_secs() + 5);
                            print_info(&format!(
                                "Rate limited, slowing down polling interval to {} seconds",
                                current_interval.as_secs()
                            ));
                        }
                    }
                    continue;
                }
            }
        }
    }

    /// Start complete device flow
    pub async fn start_flow(&self) -> AuthResult<TokenSet> {
        // Step 1: Initiate device authorization
        let device_response = self.initiate_device_auth().await?;

        // Step 2: Display instructions to user
        self.display_user_instructions(&device_response)?;

        // Step 3: Poll for token with the specified interval (default to 5 seconds)
        let poll_interval = Duration::from_secs(device_response.interval.unwrap_or(5));
        let token_set = self
            .poll_for_token(&device_response.device_code, poll_interval)
            .await?;

        // Clear the authorization instructions using console crate
        let term = Term::stdout();
        // We need to clear about 6-8 lines depending on if there's a complete URI
        let lines_to_clear = if device_response.verification_uri_complete.is_some() {
            8
        } else {
            6
        };
        term.clear_last_lines(lines_to_clear)
            .map_err(|e| AuthError::ConfigError(format!("Terminal error: {}", e)))?;

        Ok(token_set)
    }

    /// Handle different polling responses (authorization_pending, slow_down, etc.)
    fn handle_poll_response(&self, response_body: &str) -> AuthResult<Option<TokenSet>> {
        let poll_response: PollResponse = serde_json::from_str(response_body).map_err(|e| {
            AuthError::InvalidResponse(format!("Failed to parse poll response: {}", e))
        })?;

        // Handle error responses
        if let Some(error) = &poll_response.error {
            match error.as_str() {
                "authorization_pending" => {
                    // Still waiting for user to authorize
                    return Ok(None);
                }
                "slow_down" => {
                    // Need to slow down polling - handled by caller
                    return Ok(None);
                }
                // `invalid_grant` is Auth0's answer for a device code that is
                // unknown, used or expired. A refusal in the browser may leave
                // the code in that state, so point at the browser page too.
                "expired_token" | "invalid_grant" => {
                    let reason = provider_description(poll_response.error_description.as_deref())
                        .unwrap_or_else(|| "The device code is no longer valid".to_string());
                    return Err(AuthError::DeviceFlowError(format!(
                        "{}. If the browser page gave a reason, fix that first, then run \
                         'basilica login --device-code' again.\n{PRIVATE_WINDOW_HINT}",
                        reason.trim_end_matches('.')
                    )));
                }
                _ => {
                    let error = sign_in_error(error, poll_response.error_description.as_deref());
                    return Err(match error {
                        AuthError::AuthorizationDenied(text) => {
                            AuthError::AuthorizationDenied(format!("{text}\n{PRIVATE_WINDOW_HINT}"))
                        }
                        error => error,
                    });
                }
            }
        }

        // Handle successful response
        if let Some(access_token) = poll_response.access_token {
            // Scopes are no longer stored in TokenSet (JWT contains this info)
            let _scopes = poll_response
                .scope
                .map(|s| {
                    s.split_whitespace()
                        .map(|scope| scope.to_string())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_else(|| self.config.scopes.clone());

            // Create simplified TokenSet (now only contains access and refresh tokens)
            let refresh_token = poll_response
                .refresh_token
                .ok_or(AuthError::InvalidResponse(
                    "No refresh token provided".to_string(),
                ))?;
            let token_set = TokenSet::new(access_token, refresh_token);

            Ok(Some(token_set))
        } else {
            // No error but also no access token - this shouldn't happen
            Err(AuthError::InvalidResponse(
                "Response contains neither error nor access token".to_string(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use wiremock::{matchers::method, Mock, MockServer, ResponseTemplate};

    const DENIED: &str =
        "Please verify your email, then run 'basilica login' again. Help: contact@tplr.ai";

    fn flow(token_endpoint: String) -> DeviceFlow {
        DeviceFlow::new(AuthConfig {
            client_id: "test-client".to_string(),
            auth_endpoint: "https://auth.example.test/authorize".to_string(),
            token_endpoint,
            device_auth_endpoint: None,
            revoke_endpoint: None,
            redirect_uri: "http://127.0.0.1:51413/callback".to_string(),
            scopes: vec!["openid".to_string()],
            additional_params: HashMap::new(),
        })
    }

    /// Answer the first poll with `authorization_pending`, then with `body`.
    async fn poll_until(body: serde_json::Value) -> AuthError {
        poll_until_status(403, body).await
    }

    async fn poll_until_status(status: u16, body: serde_json::Value) -> AuthError {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(403)
                    .set_body_json(serde_json::json!({ "error": "authorization_pending" })),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(status).set_body_json(body))
            .mount(&server)
            .await;
        let error = flow(server.uri())
            .poll_for_token("secret-device-code", Duration::ZERO)
            .await
            .unwrap_err();
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
        assert!(!error.to_string().contains("secret-device-code"));
        error
    }

    #[tokio::test]
    async fn refusal_shows_the_provider_message() {
        for code in ["access_denied", "unauthorized"] {
            let error =
                poll_until(serde_json::json!({ "error": code, "error_description": DENIED })).await;
            assert_eq!(
                error.to_string(),
                format!("Authorization denied: {DENIED}\n{PRIVATE_WINDOW_HINT}")
            );
        }
        let body = serde_json::json!({ "error": "access_denied", "error_description": DENIED });
        let error = poll_until_status(500, body).await;
        assert!(error.to_string().contains(DENIED), "{error}");
        let error = poll_until(serde_json::json!({ "error": "access_denied" })).await;
        assert!(matches!(&error, AuthError::AuthorizationDenied(_)));
        assert!(error.to_string().contains("run 'basilica login' again"));
    }

    #[tokio::test]
    async fn dead_device_code_points_at_the_browser_page() {
        let error = poll_until(serde_json::json!({
            "error": "invalid_grant", "error_description": "Invalid or expired device code."
        }))
        .await;
        assert_eq!(
            error.to_string(),
            format!(
                "Device flow error: Invalid or expired device code. If the browser page gave a \
                 reason, fix that first, then run 'basilica login --device-code' again.\n\
                 {PRIVATE_WINDOW_HINT}"
            )
        );
        let error = poll_until(serde_json::json!({ "error": "expired_token" })).await;
        assert!(error.to_string().contains("no longer valid"), "{error}");
    }

    #[tokio::test]
    async fn other_codes_keep_the_description_without_control_characters() {
        let error = poll_until(serde_json::json!({
            "error": "invalid_request", "error_description": format!("\u{1b}[2J{DENIED}")
        }))
        .await;
        assert_eq!(
            error.to_string(),
            format!("Invalid OAuth response: Sign-in failed (invalid_request): [2J{DENIED}")
        );
    }

    #[tokio::test]
    async fn busy_server_is_a_network_error_whatever_the_body_says() {
        for (status, code) in [
            (429, "access_denied"),
            (503, "invalid_grant"),
            (503, "Service Unavailable"),
            (500, "access_denied"),
        ] {
            let error = poll_until_status(status, serde_json::json!({ "error": code })).await;
            assert!(matches!(&error, AuthError::NetworkError(_)), "{error}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn polling_codes_with_status_429_keep_polling() {
        for code in ["slow_down", "authorization_pending"] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(429).set_body_json(serde_json::json!({ "error": code })),
                )
                .up_to_n_times(1)
                .mount(&server)
                .await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "access_token": "access", "refresh_token": "refresh"
                })))
                .mount(&server)
                .await;
            let tokens = flow(server.uri())
                .poll_for_token("secret-device-code", Duration::ZERO)
                .await
                .unwrap();
            assert_eq!(tokens.access_token, "access", "{code}");
        }
    }

    #[tokio::test]
    async fn device_code_request_reports_a_busy_server_as_a_network_error() {
        for (status, busy) in [(429, true), (500, true), (503, true), (403, false)] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(status)
                        .set_body_json(serde_json::json!({ "error": "unauthorized_client" })),
                )
                .mount(&server)
                .await;
            let mut flow = flow(server.uri());
            flow.config.device_auth_endpoint = Some(server.uri());
            let error = flow.initiate_device_auth().await.unwrap_err();
            if busy {
                assert!(matches!(&error, AuthError::NetworkError(_)), "{error}");
            } else {
                assert!(matches!(&error, AuthError::InvalidResponse(_)), "{error}");
            }
        }
    }

    #[tokio::test]
    async fn unreachable_server_stays_a_network_error() {
        // Nothing listens on port 1 of the loopback interface.
        let error = flow("http://127.0.0.1:1/token".to_string())
            .poll_for_token("secret-device-code", Duration::ZERO)
            .await
            .unwrap_err();
        assert!(matches!(error, AuthError::NetworkError(_)), "{error}");
    }
}
