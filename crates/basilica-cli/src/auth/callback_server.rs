//! Local HTTP callback server for OAuth authorization code flow
//!
//! This module implements a temporary local HTTP server to receive
//! the authorization callback from the OAuth provider.

use super::types::{AuthError, AuthResult};
use axum::{
    extract::{Query, State},
    http::{header, StatusCode},
    response::{Html, IntoResponse},
    routing::get,
    Router,
};
use serde::Deserialize;
use std::net::{SocketAddr, TcpListener};
use std::sync::{mpsc, Arc};
use std::time::Duration;
use tokio::net::TcpListener as TokioTcpListener;
// CORS not needed for localhost callback server

/// Authorization callback data received from OAuth provider
#[derive(Debug, Clone)]
pub struct CallbackData {
    pub code: Option<String>,
    pub state: Option<String>,
    pub error: Option<String>,
    pub error_description: Option<String>,
}

/// Query parameters from OAuth callback
#[derive(Debug, Deserialize)]
struct CallbackQuery {
    code: Option<String>,
    state: Option<String>,
    error: Option<String>,
    error_description: Option<String>,
}

/// Shared state for callback handling
#[derive(Debug)]
struct CallbackState {
    sender: mpsc::Sender<CallbackData>,
    expected_state: String,
}

/// Local HTTP server for OAuth callbacks
pub struct CallbackServer {
    port: u16,
    timeout: Duration,
}

impl CallbackServer {
    /// Create a new callback server
    pub fn new(port: u16, timeout: Duration) -> Self {
        Self { port, timeout }
    }

    /// Find an available port for the callback server from a list of registered ports
    pub fn find_available_port() -> AuthResult<u16> {
        let allowed_ports = basilica_common::auth0_callback_ports();

        // Try each port in the list until we find an available one
        for &port in allowed_ports {
            match TcpListener::bind(("127.0.0.1", port)) {
                Ok(listener) => {
                    let actual_port = listener.local_addr()?.port();

                    drop(listener); // Release the port immediately
                    tracing::debug!("Found available callback port: {}", actual_port);
                    return Ok(actual_port);
                }
                Err(e) => {
                    tracing::debug!("Port {} is not available: {}", port, e);
                    continue;
                }
            }
        }

        // No registered ports are available
        Err(AuthError::CallbackServerError(
            "No registered callback ports are available".to_string(),
        ))
    }

    /// Start the callback server and wait for OAuth response
    pub async fn start_and_wait(&self, expected_state: &str) -> AuthResult<CallbackData> {
        // Create the server address
        let addr = SocketAddr::from(([127, 0, 0, 1], self.port));

        // Start the server
        let listener = TokioTcpListener::bind(&addr).await.map_err(|e| {
            AuthError::CallbackServerError(format!("Failed to bind to {}: {}", addr, e))
        })?;

        tracing::info!("OAuth callback server listening on http://{}", addr);

        self.wait_on(listener, expected_state).await
    }

    /// Serve callbacks on `listener` until one belongs to this login
    async fn wait_on(
        &self,
        listener: TokioTcpListener,
        expected_state: &str,
    ) -> AuthResult<CallbackData> {
        let (tx, rx) = mpsc::channel();

        // Create the router - CORS not needed for localhost
        let app = Router::new()
            .route("/callback", get(handle_callback))
            .route("/auth/callback", get(handle_callback))
            .with_state(Arc::new(CallbackState {
                sender: tx,
                expected_state: expected_state.to_string(),
            }));

        // Start the server in a background task
        let server_handle = tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .map_err(|e| AuthError::CallbackServerError(format!("Server error: {}", e)))
        });

        // Wait for callback with timeout
        let result = tokio::select! {
            callback_result = tokio::task::spawn_blocking(move || rx.recv()) => {
                match callback_result {
                    Ok(Ok(data)) => Ok(data),
                    Ok(Err(_)) => Err(AuthError::CallbackServerError("Channel closed unexpectedly".to_string())),
                    Err(e) => Err(AuthError::CallbackServerError(format!("Task join error: {}", e))),
                }
            },
            _ = tokio::time::sleep(self.timeout) => {
                Err(AuthError::Timeout)
            }
        };

        // Abort the server
        server_handle.abort();

        result
    }

    /// Generate success HTML page to display to user
    pub fn generate_success_page() -> String {
        r#"
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Authorization Successful - Basilica CLI</title>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: #000000;
            margin: 0;
            padding: 0;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
        }
        .container {
            background: #ffffff;
            padding: 48px;
            border-radius: 8px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            max-width: 400px;
            width: 100%;
            text-align: center;
        }
        .logo {
            width: 64px;
            height: 64px;
            margin: 0 auto 24px;
            display: block;
        }
        .success-icon {
            width: 64px;
            height: 64px;
            margin: 0 auto 24px;
            background: #10B981;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 32px;
        }
        h1 {
            margin: 0 0 16px 0;
            font-size: 24px;
            font-weight: 600;
            color: #111827;
        }
        p {
            margin: 0 0 8px 0;
            font-size: 16px;
            color: #6B7280;
            line-height: 1.5;
        }
        .close-instruction {
            margin-top: 24px;
            font-size: 14px;
            color: #9CA3AF;
        }
    </style>
</head>
<body>
    <div class="container">
        <img src="https://www.synapz.org/assets/basilica/basilica_logo200x200.png" alt="Basilica" class="logo">
        <div class="success-icon">✓</div>
        <h1>Welcome to Basilica CLI</h1>
        <p class="close-instruction">You can now close this window and return to the CLI.</p>
    </div>
</body>
</html>
        "#
        .to_string()
    }

    /// Generate error HTML page to display to user
    pub fn generate_error_page(error: &str) -> String {
        format!(
            r#"
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Authorization Failed - Basilica CLI</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: #000000;
            margin: 0;
            padding: 0;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
        }}
        .container {{
            background: #ffffff;
            padding: 48px;
            border-radius: 8px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            max-width: 400px;
            width: 100%;
            text-align: center;
        }}
        .logo {{
            width: 64px;
            height: 64px;
            margin: 0 auto 24px;
            display: block;
        }}
        .error-icon {{
            width: 64px;
            height: 64px;
            margin: 0 auto 24px;
            background: #EF4444;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 32px;
        }}
        h1 {{
            margin: 0 0 16px 0;
            font-size: 24px;
            font-weight: 600;
            color: #111827;
        }}
        p {{
            margin: 0 0 8px 0;
            font-size: 16px;
            color: #6B7280;
            line-height: 1.5;
        }}
        .error-details {{
            background: #F9FAFB;
            border: 1px solid #E5E7EB;
            padding: 12px;
            border-radius: 6px;
            margin: 16px 0;
            font-family: 'SF Mono', Monaco, 'Courier New', monospace;
            font-size: 14px;
            color: #EF4444;
            word-break: break-word;
            text-align: left;
        }}
        .close-instruction {{
            margin-top: 24px;
            font-size: 14px;
            color: #9CA3AF;
        }}
    </style>
</head>
<body>
    <div class="container">
        <img src="https://www.synapz.org/assets/basilica/basilica_logo200x200.png" alt="Basilica" class="logo">
        <div class="error-icon">✗</div>
        <h1>Authorization Failed</h1>
        <div class="error-details">{}</div>
        <p class="close-instruction">Please close this window and try again in the CLI.</p>
    </div>
</body>
</html>
        "#,
            error
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('\"', "&quot;")
        )
    }
}

/// Axum handler for OAuth callback
///
/// Any local process or web page can reach this server. Only a request that
/// carries this login's `state` may finish the login; others are answered with
/// a fixed page and the server keeps waiting.
async fn handle_callback(
    Query(params): Query<CallbackQuery>,
    State(state): State<Arc<CallbackState>>,
) -> impl IntoResponse {
    if params.state.as_deref() != Some(state.expected_state.as_str()) {
        tracing::warn!("Ignoring OAuth callback with a missing or unexpected state");
        return (
            StatusCode::BAD_REQUEST,
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            Html(CallbackServer::generate_error_page(
                "This page does not belong to the sign-in that is waiting in your terminal.",
            )),
        );
    }

    let mut callback = CallbackData {
        code: params.code,
        state: params.state,
        error: params.error,
        error_description: params.error_description,
    };
    if callback.error.is_some() {
        callback.code = None;
    } else if callback.code.is_none() {
        callback.error = Some("missing_code".to_string());
        callback.error_description = Some("Missing authorization code".to_string());
    }

    let page = match &callback.error {
        Some(error) => CallbackServer::generate_error_page(
            callback.error_description.as_deref().unwrap_or(error),
        ),
        None => CallbackServer::generate_success_page(),
    };
    let _ = state.sender.send(callback);

    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        Html(page),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const STATE: &str = "expected-state";

    /// Send `queries` in order to a server waiting for `STATE`. Returns the
    /// pages it answered with and what the waiting login received.
    async fn callback(
        queries: &[&[(&str, &str)]],
    ) -> (Vec<(u16, String)>, AuthResult<CallbackData>) {
        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/callback", listener.local_addr().unwrap());
        let server = CallbackServer::new(0, Duration::from_secs(30));
        let requests = async {
            let client = reqwest::Client::new();
            let mut pages = Vec::new();
            for query in queries {
                let url = url::Url::parse_with_params(&url, *query).unwrap();
                let response = client.get(url).send().await.unwrap();
                let status = response.status().as_u16();
                pages.push((status, response.text().await.unwrap()));
            }
            pages
        };
        tokio::join!(requests, server.wait_on(listener, STATE))
    }

    #[tokio::test]
    async fn provider_error_with_matching_state_ends_the_login() {
        let (pages, result) = callback(&[&[
            ("state", STATE),
            ("error", "access_denied"),
            ("error_description", "Verify <b>your</b> email"),
        ]])
        .await;
        let data = result.unwrap();
        assert_eq!(data.error.as_deref(), Some("access_denied"));
        assert_eq!(
            data.error_description.as_deref(),
            Some("Verify <b>your</b> email")
        );
        assert_eq!(data.code, None);
        assert_eq!(pages[0].0, 200);
        assert!(pages[0].1.contains("Verify &lt;b&gt;your&lt;/b&gt; email"));
    }

    #[tokio::test]
    async fn forged_callbacks_are_ignored_and_the_real_one_still_works() {
        let (pages, result) = callback(&[
            &[
                ("state", "forged"),
                ("error", "access_denied"),
                ("error_description", "attacker text"),
            ],
            &[
                ("error", "access_denied"),
                ("error_description", "attacker text"),
            ],
            &[("state", "forged"), ("code", "attacker-code")],
            &[("code", "attacker-code")],
            &[],
            &[("state", STATE), ("code", "real-code")],
        ])
        .await;
        let data = result.unwrap();
        assert_eq!(data.code.as_deref(), Some("real-code"));
        assert_eq!(data.error, None);

        let (real, forged) = pages.split_last().unwrap();
        assert_eq!(real.0, 200);
        for (status, page) in forged {
            assert_eq!(*status, 400);
            assert!(!page.contains("attacker"));
            assert!(!page.contains(STATE), "the page must not reveal the state");
        }
    }

    #[tokio::test]
    async fn matching_state_without_a_code_is_an_error() {
        let (_, result) = callback(&[&[("state", STATE)]]).await;
        assert_eq!(result.unwrap().error.as_deref(), Some("missing_code"));
    }
}
