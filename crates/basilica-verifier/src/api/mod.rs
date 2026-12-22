//! # Verifier API Module
//!
//! Clean, modular HTTP/REST API server for external services to interact with the verifier.
//! Follows SOLID principles with separation of concerns.

#[cfg(feature = "client")]
pub mod client;

pub mod auth;
pub mod routes;
mod tls;
pub mod types;

use crate::config::ApiConfig;
use crate::rental;
use anyhow::Result;
use axum::{
    routing::{delete, get, post},
    Router,
};
use std::sync::Arc;
use tokio::net::TcpListener;
use tower_http::trace::TraceLayer;
use tracing::info;

/// API server state shared across handlers
#[derive(Clone)]
pub struct ApiState {
    config: ApiConfig,
    persistence: Arc<crate::persistence::SimplePersistence>,
    gpu_profile_repo: Arc<crate::persistence::gpu_profile_repository::GpuProfileRepository>,
    #[allow(dead_code)]
    storage: basilica_common::MemoryStorage,
    verifier_config: crate::config::VerifierConfig,
    #[allow(dead_code)]
    rental_manager: Option<Arc<rental::RentalManager>>,
    node_credentials: Option<Arc<crate::ssh::NodeSshCredentials>>,
}

impl ApiState {
    pub fn new(
        config: ApiConfig,
        persistence: Arc<crate::persistence::SimplePersistence>,
        gpu_profile_repo: Arc<crate::persistence::gpu_profile_repository::GpuProfileRepository>,
        storage: basilica_common::MemoryStorage,
        verifier_config: crate::config::VerifierConfig,
    ) -> Self {
        Self {
            config,
            persistence,
            gpu_profile_repo,
            storage,
            verifier_config,
            rental_manager: None,
            node_credentials: None,
        }
    }

    pub fn node_credentials(&self) -> Option<&Arc<crate::ssh::NodeSshCredentials>> {
        self.node_credentials.as_ref()
    }

    pub fn with_rental_manager(mut self, rental_manager: Arc<rental::RentalManager>) -> Self {
        self.rental_manager = Some(rental_manager);
        self
    }
}

/// Main API server implementation following Single Responsibility Principle
pub struct ApiHandler {
    state: ApiState,
}

impl ApiHandler {
    /// Create a new API handler
    pub fn new(
        config: ApiConfig,
        persistence: Arc<crate::persistence::SimplePersistence>,
        gpu_profile_repo: Arc<crate::persistence::gpu_profile_repository::GpuProfileRepository>,
        storage: basilica_common::MemoryStorage,
        verifier_config: crate::config::VerifierConfig,
    ) -> Self {
        Self {
            state: ApiState::new(
                config,
                persistence,
                gpu_profile_repo,
                storage,
                verifier_config,
            ),
        }
    }

    /// Set rental manager
    pub fn with_rental_manager(mut self, rental_manager: Arc<rental::RentalManager>) -> Self {
        self.state = self.state.with_rental_manager(rental_manager);
        self
    }

    /// Serve `GET /ssh/ca` from this credentials manager
    pub fn with_node_credentials(
        mut self,
        node_credentials: Arc<crate::ssh::NodeSshCredentials>,
    ) -> Self {
        self.state.node_credentials = Some(node_credentials);
        self
    }

    /// Start the API server: TLS from `api_server.tls_cert_file`/`tls_key_file`,
    /// or plain HTTP only when `api_server.allow_insecure_api` is set
    pub async fn start(&self) -> Result<()> {
        let server = &self.state.verifier_config.api_server;
        let app = self.create_router();

        let tls = match (&server.tls_cert_file, &server.tls_key_file) {
            (Some(cert), Some(key)) => Some(tls::acceptor(cert, key)?),
            _ if server.allow_insecure_api => None,
            _ => anyhow::bail!(
                "api_server.tls_cert_file and api_server.tls_key_file are required \
                 (or set api_server.allow_insecure_api in a test environment)"
            ),
        };

        // Every route but /health needs the bearer token: without it the
        // server would answer 401 to everything and nobody would know why
        anyhow::ensure!(
            auth::ApiAuth::from_env(&server.token_env).is_configured(),
            "the verifier API token is not set: export {} (a non-empty value)",
            server.token_env
        );

        let listener = TcpListener::bind(&self.state.config.bind_address).await?;
        match tls {
            Some(acceptor) => {
                info!(
                    "API server listening with TLS on {}",
                    self.state.config.bind_address
                );
                tls::serve(listener, app, acceptor).await
            }
            None => {
                tracing::warn!(
                    "API server listening WITHOUT TLS on {} (allow_insecure_api)",
                    self.state.config.bind_address
                );
                axum::serve(listener, app).await?;
                Ok(())
            }
        }
    }

    /// Create the Axum router with all endpoints
    /// Follows Open/Closed Principle - easy to extend with new routes
    fn create_router(&self) -> Router {
        Router::new()
            .route("/rentals", get(routes::list_rentals))
            .route("/rentals", post(routes::start_rental))
            .route("/rentals/{id}", get(routes::get_rental_status))
            .route("/rentals/{id}", delete(routes::stop_rental))
            .route("/rentals/{id}/restart", post(routes::restart_rental))
            .route("/rentals/{id}/logs", get(routes::stream_rental_logs))
            .route("/nodes", get(routes::list_available_nodes))
            .route("/health", get(routes::health_check))
            .route("/ssh/ca", get(routes::get_ssh_ca))
            // new
            .route("/gpu-profiles", get(routes::list_gpu_profiles))
            .route(
                "/gpu-profiles/{category}",
                get(routes::list_gpu_profiles_by_category),
            )
            .route("/gpu-categories", get(routes::list_gpu_categories))
            .route(
                "/verification/active",
                get(routes::list_active_verifications),
            )
            .route(
                "/verification/results/{bourse_provider_id}",
                get(routes::get_verification_results),
            )
            .route("/config", get(routes::get_config))
            .route("/config/verification", get(routes::get_verification_config))
            .layer(TraceLayer::new_for_http())
            // Server-to-server only: no CORS, and every route but /health needs the bearer token
            .layer(axum::middleware::from_fn_with_state(
                auth::ApiAuth::from_env(&self.state.verifier_config.api_server.token_env),
                auth::require_bearer,
            ))
            .with_state(self.state.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::Body,
        http::{Method, Request, StatusCode},
        middleware,
    };
    use sqlx::SqlitePool;
    use tower::ServiceExt;

    use crate::persistence::VerifierPersistence;
    use axum::body::to_bytes;

    const TOKEN_ENV: &str = "BOURSE_TEST_VERIFIER_API_TOKEN";
    const TOKEN: &str = "test-token-value-0b5f1c";

    /// The verifier's real router over an in-memory database, with one terminal rental
    async fn router_with_rental() -> (
        Router,
        chrono::DateTime<chrono::Utc>,
        chrono::DateTime<chrono::Utc>,
    ) {
        use crate::rental::types::{
            ContainerSpec, NetworkConfig, RentalInfo, RentalState, ResourceRequirements,
        };
        use crate::ssh::{init_ca_key, NodeSshCredentials};

        std::env::set_var(TOKEN_ENV, TOKEN);
        let persistence = Arc::new(
            crate::persistence::SimplePersistence::for_testing()
                .await
                .unwrap(),
        );
        let pool = persistence.pool().clone();
        let dir = tempfile::tempdir().unwrap();
        let ca = dir.path().join("ca");
        init_ca_key(&ca).unwrap();
        let mut config = crate::config::VerifierConfig::default();
        config.api_server.token_env = TOKEN_ENV.to_string();
        config.ssh.ssh_user_ca_key_file = Some(ca);
        config.ssh.allow_any_source_address = true;
        let credentials = Arc::new(
            NodeSshCredentials::new(
                config.ssh.clone(),
                dir.path().to_path_buf(),
                persistence.clone(),
            )
            .unwrap(),
        );
        let metrics =
            Arc::new(crate::metrics::VerifierPrometheusMetrics::new(persistence.clone()).unwrap());
        let manager = rental::RentalManager::new(persistence.clone(), credentials.clone(), metrics);

        let created_at = chrono::Utc::now() - chrono::Duration::hours(3);
        let updated_at = chrono::Utc::now() - chrono::Duration::minutes(7);
        crate::persistence::test_support::TestNode::new("auth0|p", "node-1")
            .insert(&persistence)
            .await
            .unwrap();
        persistence
            .save_rental(&RentalInfo {
                rental_id: "rental-terminal".to_string(),
                node_id: "node-1".to_string(),
                container_id: "container".to_string(),
                ssh_session_id: "session".to_string(),
                ssh_credentials: "basilica@203.0.113.10:22".to_string(),
                state: RentalState::Failed,
                created_at,
                updated_at,
                container_spec: ContainerSpec {
                    image: "ubuntu".to_string(),
                    environment: Default::default(),
                    ports: vec![],
                    resources: ResourceRequirements {
                        cpu_cores: 1.0,
                        memory_mb: 1,
                        storage_mb: 1,
                        gpu_count: 1,
                        gpu_types: vec![],
                    },
                    entrypoint: vec![],
                    command: vec![],
                    volumes: vec![],
                    labels: Default::default(),
                    capabilities: vec![],
                    network: NetworkConfig {
                        mode: "bridge".to_string(),
                        dns: vec![],
                        extra_hosts: Default::default(),
                    },
                },
                bourse_provider_id: "auth0|p".to_string(),
                node_details: crate::api::types::NodeDetails {
                    id: "node-1".to_string(),
                    gpu_specs: vec![],
                    cpu_specs: crate::api::types::CpuSpec {
                        cores: 1,
                        model: "cpu".to_string(),
                        memory_gb: 1,
                    },
                    location: None,
                    network_speed: None,
                    hourly_rate_cents: Some(100),
                },
                metadata: Default::default(),
            })
            .await
            .unwrap();

        let handler = ApiHandler::new(
            config.api.clone(),
            persistence,
            Arc::new(crate::persistence::gpu_profile_repository::GpuProfileRepository::new(pool)),
            basilica_common::MemoryStorage::new().await.unwrap(),
            config,
        )
        .with_rental_manager(Arc::new(manager))
        .with_node_credentials(credentials);
        (handler.create_router(), created_at, updated_at)
    }

    async fn get(
        router: &Router,
        path: &str,
        token: Option<&str>,
    ) -> (StatusCode, serde_json::Value, axum::http::HeaderMap) {
        let mut request = Request::builder().method(Method::GET).uri(path);
        if let Some(token) = token {
            request = request.header("authorization", format!("Bearer {token}"));
        }
        let response = router
            .clone()
            .oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let headers = response.headers().clone();
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let body = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
        (status, body, headers)
    }

    #[tokio::test]
    async fn rental_status_reports_the_stored_updated_at_not_created_at() {
        let (router, created_at, updated_at) = router_with_rental().await;

        let (status, body, _) = get(&router, "/rentals/rental-terminal", Some(TOKEN)).await;

        assert_eq!(status, StatusCode::OK, "{body}");
        let reported_updated: chrono::DateTime<chrono::Utc> =
            serde_json::from_value(body["updated_at"].clone()).unwrap();
        let reported_created: chrono::DateTime<chrono::Utc> =
            serde_json::from_value(body["created_at"].clone()).unwrap();
        assert_eq!(reported_updated.timestamp(), updated_at.timestamp());
        assert_eq!(reported_created.timestamp(), created_at.timestamp());
        assert_eq!(body["status"], "failed");
    }

    #[tokio::test]
    async fn the_rest_api_refuses_missing_and_wrong_tokens_and_serves_no_cors() {
        let (router, _, _) = router_with_rental().await;

        for path in [
            "/rentals",
            "/nodes",
            "/config",
            "/config/verification",
            "/ssh/ca",
            "/gpu-profiles",
            "/rentals/rental-terminal",
        ] {
            let (status, _, _) = get(&router, path, None).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path} without a token");
            let (status, _, _) = get(&router, path, Some("wrong-token")).await;
            assert_eq!(
                status,
                StatusCode::UNAUTHORIZED,
                "{path} with a wrong token"
            );
        }

        // /health answers without a token and carries no CORS headers
        let (status, body, headers) = get(&router, "/health", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, serde_json::json!({ "status": "healthy" }));
        assert!(headers.get("access-control-allow-origin").is_none());

        // A cross-origin preflight is not answered permissively either
        let preflight = Request::builder()
            .method(Method::OPTIONS)
            .uri("/rentals")
            .header("origin", "https://evil.example")
            .header("access-control-request-method", "GET")
            .body(Body::empty())
            .unwrap();
        let response = router.clone().oneshot(preflight).await.unwrap();
        assert!(response
            .headers()
            .get("access-control-allow-origin")
            .is_none());
    }

    #[tokio::test]
    async fn ssh_ca_serves_the_node_ca_public_keys_to_the_api() {
        let (router, _, _) = router_with_rental().await;

        let (status, body, _) = get(&router, "/ssh/ca", Some(TOKEN)).await;

        assert_eq!(status, StatusCode::OK, "{body}");
        let keys = body["ca_public_keys"].as_array().unwrap();
        assert_eq!(keys.len(), 1);
        let line = keys[0].as_str().unwrap();
        assert!(line.starts_with("ssh-ed25519 "), "{line}");
        // Only the public half: no private key material in the response
        assert!(!body.to_string().contains("PRIVATE KEY"));
    }

    #[tokio::test]
    async fn config_never_contains_a_token_value() {
        let (router, _, _) = router_with_rental().await;

        let (status, body, _) = get(&router, "/config", Some(TOKEN)).await;

        assert_eq!(status, StatusCode::OK);
        let text = body.to_string();
        assert!(
            !text.contains(TOKEN),
            "the API token value appears in /config"
        );
        // Only the names of the variables are configuration
        assert!(text.contains(TOKEN_ENV));
    }

    #[tokio::test]
    async fn the_server_refuses_to_start_without_tls_unless_insecure_is_allowed() {
        let pool = SqlitePool::connect_lazy("sqlite::memory:").unwrap();
        let mut config = crate::config::VerifierConfig::default();
        config.api.bind_address = "127.0.0.1:0".parse().unwrap();
        config.api_server.tls_cert_file = None;
        config.api_server.tls_key_file = None;
        config.api_server.allow_insecure_api = false;
        let handler = ApiHandler::new(
            config.api.clone(),
            Arc::new(crate::persistence::SimplePersistence::with_pool(
                pool.clone(),
            )),
            Arc::new(crate::persistence::gpu_profile_repository::GpuProfileRepository::new(pool)),
            basilica_common::MemoryStorage::new().await.unwrap(),
            config,
        );

        let error = handler.start().await.unwrap_err();

        assert!(error.to_string().contains("tls_cert_file"), "{error}");
    }

    #[tokio::test]
    async fn parameter_routes_match_in_the_server_router() {
        let pool = SqlitePool::connect_lazy("sqlite::memory:").unwrap();
        let config = crate::config::VerifierConfig::default();
        let handler = ApiHandler::new(
            config.api.clone(),
            Arc::new(crate::persistence::SimplePersistence::with_pool(
                pool.clone(),
            )),
            Arc::new(crate::persistence::gpu_profile_repository::GpuProfileRepository::new(pool)),
            basilica_common::MemoryStorage::new().await.unwrap(),
            config,
        );

        // Intercept matched routes before handlers touch persistence. A 404 means
        // Axum did not recognize the path or method in the production router.
        let router = handler.create_router().route_layer(middleware::from_fn(
            |_request: Request<Body>, _next: middleware::Next| async { StatusCode::NO_CONTENT },
        ));

        for (method, path) in [
            (Method::GET, "/rentals/rental-1"),
            (Method::DELETE, "/rentals/rental-1"),
            (Method::GET, "/rentals/rental-1/logs"),
            (Method::GET, "/gpu-profiles/H100"),
            (Method::GET, "/verification/results/provider-1"),
        ] {
            let request = Request::builder()
                .method(method)
                .uri(path)
                .body(Body::empty())
                .unwrap();
            let response = router.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::NO_CONTENT, "{path}");
        }
    }
}
