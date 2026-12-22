//! HTTP client for interacting with the Verifier API
//!
//! This module provides a client implementation for external services
//! to interact with the Verifier's REST API endpoints.

use crate::api::types::*;
use crate::rental::types::RentalState;
use anyhow::{Context, Result};
use eventsource_stream::Eventsource;
use futures::StreamExt;
use futures_util::Stream;
use reqwest::Client;
use std::path::PathBuf;
use std::{pin::Pin, time::Duration};

/// HTTP client for the Verifier API
#[derive(Clone, Debug)]
pub struct VerifierClient {
    base_url: String,
    http_client: Client,
}

/// How the API reaches the verifier: over HTTPS with a bearer token. The
/// verifier's REST routes except `GET /health` require the token.
#[derive(Debug, Clone)]
pub struct VerifierClientOptions {
    pub base_url: String,
    pub timeout: Duration,
    /// Name of the environment variable holding the bearer token (the value is
    /// read once, when the client is built, and never logged)
    pub token_env: String,
    /// PEM file of the CA that signed the verifier's certificate
    pub ca_file: Option<PathBuf>,
    /// Allow `http://` (tests only)
    pub allow_insecure: bool,
}

impl VerifierClient {
    /// Create a client for the verifier's authenticated, TLS-protected API.
    ///
    /// Fails if the endpoint is not `https://` (unless `allow_insecure`), if the
    /// token variable is unset or empty, or if the CA file cannot be read.
    pub fn from_options(options: VerifierClientOptions) -> Result<Self> {
        use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION};

        let secure = options.base_url.starts_with("https://");
        if !secure && !(options.allow_insecure && options.base_url.starts_with("http://")) {
            anyhow::bail!("the verifier endpoint must be an https:// URL");
        }

        let token = std::env::var(&options.token_env)
            .ok()
            .map(|token| token.trim().to_string())
            .filter(|token| !token.is_empty())
            .with_context(|| format!("{} is not set", options.token_env))?;
        let mut bearer = HeaderValue::from_str(&format!("Bearer {token}"))
            .context("the verifier token is not a valid header value")?;
        bearer.set_sensitive(true);
        let mut headers = HeaderMap::new();
        headers.insert(AUTHORIZATION, bearer);

        let mut builder = Client::builder()
            .timeout(options.timeout)
            .default_headers(headers);
        if let Some(ca_file) = &options.ca_file {
            let pem = std::fs::read(ca_file)
                .with_context(|| format!("failed to read {}", ca_file.display()))?;
            let certificate = reqwest::Certificate::from_pem(&pem)
                .context("the verifier CA file is not a PEM certificate")?;
            builder = builder.add_root_certificate(certificate);
        }

        Ok(Self {
            base_url: options.base_url.trim_end_matches('/').to_string(),
            http_client: builder.build().context("Failed to build HTTP client")?,
        })
    }

    /// Create a new VerifierClient instance without authentication or TLS
    /// requirements (tests only)
    pub fn new(base_url: impl Into<String>, timeout: Duration) -> Result<Self> {
        let http_client = Client::builder()
            .timeout(timeout)
            .build()
            .context("Failed to build HTTP client")?;

        Ok(Self {
            base_url: base_url.into(),
            http_client,
        })
    }

    /// Create a new VerifierClient with a custom HTTP client
    pub fn with_client(base_url: impl Into<String>, http_client: Client) -> Self {
        Self {
            base_url: base_url.into(),
            http_client,
        }
    }

    /// List rentals with optional state filter
    pub async fn list_rentals(&self, filter: Option<RentalState>) -> Result<ListRentalsResponse> {
        let url = format!("{}/rentals", self.base_url);

        let mut req = self.http_client.get(&url);
        if let Some(state_filter) = filter {
            // Serialize the enum value as lowercase string for the query parameter
            let state_str = state_filter.to_string();
            req = req.query(&[("state", state_str)]);
        }

        let response = req.send().await.context("Failed to send list request")?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            anyhow::bail!("Failed to list rentals: {} - {}", status, error_body);
        }

        let json = response
            .json()
            .await
            .context("Failed to parse list response")?;

        Ok(json)
    }

    /// Start a new rental
    pub async fn start_rental(
        &self,
        request: crate::api::routes::rentals::StartRentalRequest,
    ) -> Result<crate::rental::RentalResponse> {
        let url = format!("{}/rentals", self.base_url);

        let response = self
            .http_client
            .post(&url)
            .json(&request)
            .send()
            .await
            .context("Failed to send rental request")?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            anyhow::bail!("Failed to start rental: {} - {}", status, error_body);
        }

        response
            .json()
            .await
            .context("Failed to parse rental response")
    }

    /// Get rental status
    pub async fn get_rental_status(&self, rental_id: &str) -> Result<RentalStatusResponse> {
        let url = format!("{}/rentals/{}", self.base_url, rental_id);

        let response = self
            .http_client
            .get(&url)
            .send()
            .await
            .context("Failed to send status request")?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            anyhow::bail!("Failed to get rental status: {} - {}", status, error_body);
        }

        response
            .json()
            .await
            .context("Failed to parse status response")
    }

    /// Terminate a rental
    pub async fn terminate_rental(
        &self,
        rental_id: &str,
        _request: TerminateRentalRequest, // Maintained for API compatibility
    ) -> Result<()> {
        let url = format!("{}/rentals/{}", self.base_url, rental_id);

        let response = self
            .http_client
            .delete(&url)
            .send()
            .await
            .context("Failed to send termination request")?;

        if response.status() == reqwest::StatusCode::NO_CONTENT {
            Ok(())
        } else {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            anyhow::bail!("Failed to terminate rental: {} - {}", status, error_body)
        }
    }

    /// Restart a rental's container
    pub async fn restart_rental(
        &self,
        rental_id: &str,
    ) -> Result<crate::rental::RentalRestartResponse> {
        let url = format!("{}/rentals/{}/restart", self.base_url, rental_id);

        let response = self
            .http_client
            .post(&url)
            .send()
            .await
            .context("Failed to send restart request")?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            anyhow::bail!("Failed to restart rental: {} - {}", status, error_body);
        }

        response
            .json()
            .await
            .context("Failed to parse restart response")
    }

    /// Stream rental logs
    pub async fn stream_rental_logs(
        &self,
        rental_id: &str,
        query: LogQuery,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<Event>> + Send>>> {
        let url = format!("{}/rentals/{}/logs", self.base_url, rental_id);

        let response = self
            .http_client
            .get(&url)
            .query(&query)
            .send()
            .await
            .context("Failed to send log request")?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            anyhow::bail!("Failed to stream logs: {} - {}", status, error_body);
        }

        // Use eventsource-stream to parse SSE
        let stream = response
            .bytes_stream()
            .eventsource()
            .filter_map(|result| async move {
                match result {
                    Ok(sse_event) => {
                        // Parse the data field as JSON
                        match serde_json::from_str::<Event>(&sse_event.data) {
                            Ok(event) => Some(Ok(event)),
                            Err(e) => {
                                tracing::error!(
                                    "Failed to parse log event: {}, data: {}",
                                    e,
                                    sse_event.data
                                );
                                None
                            }
                        }
                    }
                    Err(e) => Some(Err(anyhow::anyhow!("SSE stream error: {}", e))),
                }
            });

        Ok(Box::pin(stream))
    }

    /// List available nodes for rental
    pub async fn list_available_nodes(
        &self,
        query: Option<ListAvailableNodesQuery>,
    ) -> Result<ListAvailableNodesResponse> {
        let url = format!("{}/nodes", self.base_url);

        let mut req = self.http_client.get(&url);

        if let Some(query_params) = query {
            req = req.query(&query_params);
        }

        let response = req
            .send()
            .await
            .context("Failed to send available nodes request")?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            anyhow::bail!(
                "Failed to list available nodes: {} - {}",
                status,
                error_body
            );
        }

        let json = response
            .json()
            .await
            .context("Failed to parse available nodes response")?;

        Ok(json)
    }
}

/// Event type for log streaming
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Event {
    pub timestamp: chrono::DateTime<chrono::Utc>,
    pub stream: String,
    pub message: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_client_creation() {
        let client = VerifierClient::new("http://localhost:8080", Duration::from_secs(30));
        assert!(client.is_ok());
    }

    fn options(base_url: &str, token_env: &str) -> VerifierClientOptions {
        VerifierClientOptions {
            base_url: base_url.to_string(),
            timeout: Duration::from_secs(5),
            token_env: token_env.to_string(),
            ca_file: None,
            allow_insecure: false,
        }
    }

    #[test]
    fn from_options_requires_https_unless_insecure_is_allowed() {
        std::env::set_var("BOURSE_TEST_VERIFIER_TOKEN_HTTPS", "token");
        let err = VerifierClient::from_options(options(
            "http://verifier.internal:8080",
            "BOURSE_TEST_VERIFIER_TOKEN_HTTPS",
        ))
        .unwrap_err();
        assert!(err.to_string().contains("https://"));

        assert!(VerifierClient::from_options(options(
            "https://verifier.internal:8080",
            "BOURSE_TEST_VERIFIER_TOKEN_HTTPS",
        ))
        .is_ok());

        let mut insecure = options("http://127.0.0.1:8080", "BOURSE_TEST_VERIFIER_TOKEN_HTTPS");
        insecure.allow_insecure = true;
        assert!(VerifierClient::from_options(insecure).is_ok());

        // allow_insecure never admits other schemes
        let mut ftp = options("ftp://x", "BOURSE_TEST_VERIFIER_TOKEN_HTTPS");
        ftp.allow_insecure = true;
        assert!(VerifierClient::from_options(ftp).is_err());
    }

    #[test]
    fn from_options_needs_a_token_and_a_readable_ca() {
        let err = VerifierClient::from_options(options(
            "https://verifier.internal:8080",
            "BOURSE_TEST_VERIFIER_TOKEN_UNSET",
        ))
        .unwrap_err();
        assert!(err.to_string().contains("BOURSE_TEST_VERIFIER_TOKEN_UNSET"));

        std::env::set_var("BOURSE_TEST_VERIFIER_TOKEN_CA", "token");
        let mut with_ca = options(
            "https://verifier.internal:8080",
            "BOURSE_TEST_VERIFIER_TOKEN_CA",
        );
        with_ca.ca_file = Some(PathBuf::from("/nonexistent/ca.pem"));
        assert!(VerifierClient::from_options(with_ca).is_err());
    }

    #[tokio::test]
    async fn from_options_sends_the_bearer_token_on_every_request() {
        use wiremock::matchers::{header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/rentals/r1"))
            .and(header("authorization", "Bearer secret-token"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;

        std::env::set_var("BOURSE_TEST_VERIFIER_TOKEN_SEND", "secret-token");
        let mut options = options(&server.uri(), "BOURSE_TEST_VERIFIER_TOKEN_SEND");
        options.allow_insecure = true;
        let client = VerifierClient::from_options(options).unwrap();
        assert!(!format!("{client:?}").contains("secret-token"));

        // The mock only matches with the header, so a 404 from the matched mock
        // is reported as the failure the client surfaces
        let err = client.get_rental_status("r1").await.unwrap_err();
        assert!(err.to_string().contains("404"));
        server.verify().await;
    }

    #[test]
    fn test_client_with_custom_client() {
        let http_client = Client::new();
        let client = VerifierClient::with_client("http://localhost:8080", http_client);
        assert_eq!(client.base_url, "http://localhost:8080");
    }
}
