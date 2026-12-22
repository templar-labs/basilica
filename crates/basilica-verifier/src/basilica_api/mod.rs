use anyhow::{Context, Result};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use reqwest::Client;
use rust_decimal::Decimal;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;
use tracing::{debug, warn};

use basilica_common::bourse::{DirectoryPage, NodeClaimOutcome, NodeClaimReport, NodeStateReport};
use basilica_common::identity::NodeId;

#[derive(Debug, thiserror::Error)]
pub enum BasilicaApiError {
    #[error("api transport error: {0}")]
    Transport(String),
    #[error("api parse error: {0}")]
    Parse(String),
    #[error("api authentication error: {0}")]
    Auth(String),
    #[error("api returned status {status}: {body}")]
    HttpStatus {
        status: reqwest::StatusCode,
        body: String,
    },
}

/// Which of the API's internal route classes a request belongs to. Each class
/// has its own bearer token, so a leaked directory token cannot write ledger rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServiceTokenClass {
    /// Read `/internal/bourse/nodes`, write `/internal/bourse/nodes/{id}/state`
    /// and `/internal/bourse/nodes/{id}/claim`
    Directory,
    /// The CU, RU, slash, incentive-config and baseline-price calls
    Ledger,
}

/// Source of the verifier's service tokens
pub trait ServiceTokens: Send + Sync {
    /// The bearer token for a route class. An error means the token is not
    /// available, and the request must not be sent.
    fn token(&self, class: ServiceTokenClass) -> Result<String>;
}

/// Service tokens read from the environment on every use, so a rotated token
/// takes effect without a restart and the resolved value is never held in a
/// serializable config struct (C4).
#[derive(Debug, Clone)]
pub struct EnvServiceTokens {
    directory_env: String,
    ledger_env: String,
}

impl EnvServiceTokens {
    pub fn new(directory_env: impl Into<String>, ledger_env: impl Into<String>) -> Self {
        Self {
            directory_env: directory_env.into(),
            ledger_env: ledger_env.into(),
        }
    }
}

impl ServiceTokens for EnvServiceTokens {
    fn token(&self, class: ServiceTokenClass) -> Result<String> {
        let name = match class {
            ServiceTokenClass::Directory => &self.directory_env,
            ServiceTokenClass::Ledger => &self.ledger_env,
        };
        match std::env::var(name) {
            Ok(token) if !token.trim().is_empty() => Ok(token.trim().to_string()),
            _ => Err(anyhow::anyhow!(
                "service token environment variable {name} is not set"
            )),
        }
    }
}

fn classify_incentive_status(
    status: reqwest::StatusCode,
    body: Option<String>,
) -> std::result::Result<(), BasilicaApiError> {
    if status.is_success() {
        return Ok(());
    }

    Err(BasilicaApiError::HttpStatus {
        status,
        body: body.unwrap_or_default(),
    })
}

#[derive(Debug, Default)]
struct PriceCache {
    prices: Option<HashMap<String, f64>>,
    fetched_at: Option<Instant>,
}

impl PriceCache {
    fn get_if_valid(&self, ttl: Duration) -> Option<HashMap<String, f64>> {
        match (self.prices.as_ref(), self.fetched_at) {
            (Some(prices), Some(fetched_at)) if fetched_at.elapsed() <= ttl => Some(prices.clone()),
            _ => None,
        }
    }

    fn get_any(&self) -> Option<HashMap<String, f64>> {
        self.prices.clone()
    }

    fn update(&mut self, prices: HashMap<String, f64>) {
        self.prices = Some(prices);
        self.fetched_at = Some(Instant::now());
    }

    #[cfg(test)]
    fn update_with_timestamp(&mut self, prices: HashMap<String, f64>, fetched_at: Instant) {
        self.prices = Some(prices);
        self.fetched_at = Some(fetched_at);
    }
}

#[derive(Debug)]
struct CircuitBreaker {
    failures: AtomicU32,
    threshold: u32,
    reset_timeout: Duration,
    last_failure: RwLock<Option<Instant>>,
}

impl CircuitBreaker {
    fn new(threshold: u32, reset_timeout: Duration) -> Self {
        Self {
            failures: AtomicU32::new(0),
            threshold,
            reset_timeout,
            last_failure: RwLock::new(None),
        }
    }

    async fn is_open(&self) -> bool {
        let failures = self.failures.load(Ordering::SeqCst);
        if failures < self.threshold {
            return false;
        }

        let mut last_failure = self.last_failure.write().await;
        if let Some(ts) = *last_failure {
            if ts.elapsed() > self.reset_timeout {
                self.failures.store(0, Ordering::SeqCst);
                *last_failure = None;
                return false;
            }
        }
        true
    }

    async fn record_success(&self) {
        self.failures.store(0, Ordering::SeqCst);
        *self.last_failure.write().await = None;
    }

    async fn record_failure(&self) {
        let failures = self.failures.fetch_add(1, Ordering::SeqCst) + 1;
        if failures >= self.threshold {
            *self.last_failure.write().await = Some(Instant::now());
        }
    }
}

#[async_trait]
pub trait BaselinePriceFetcher: Send + Sync {
    async fn fetch(&self, client: &BasilicaApiClient) -> Result<HashMap<String, f64>>;
}

pub struct HttpBaselinePriceFetcher;

#[async_trait]
impl BaselinePriceFetcher for HttpBaselinePriceFetcher {
    async fn fetch(&self, client: &BasilicaApiClient) -> Result<HashMap<String, f64>> {
        let url = format!(
            "{}/v1/prices/baseline",
            client.api_endpoint.trim_end_matches('/')
        );
        let response = client
            .authed_get(&url, &(), ServiceTokenClass::Ledger)
            .await?;
        let body: BaselinePricesResponse = client.read_json_response(response).await?;
        let mut prices = HashMap::new();
        for price in body.prices {
            prices.insert(price.gpu_category, price.price_per_hour);
        }
        Ok(prices)
    }
}

pub struct BasilicaApiClient {
    api_endpoint: String,
    tokens: Arc<dyn ServiceTokens>,
    http_client: Client,
    baseline_cache: Arc<RwLock<PriceCache>>,
    baseline_cache_ttl: Duration,
    baseline_fetcher: Arc<dyn BaselinePriceFetcher>,
    baseline_circuit_breaker: CircuitBreaker,
}

impl BasilicaApiClient {
    pub fn new(
        api_endpoint: String,
        tokens: Arc<dyn ServiceTokens>,
        timeout_secs: u64,
        baseline_cache_ttl: Duration,
    ) -> Result<Self> {
        let http_client = Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .context("Failed to build HTTP client")?;
        Ok(Self::new_with_fetchers(
            api_endpoint,
            tokens,
            http_client,
            baseline_cache_ttl,
            Arc::new(HttpBaselinePriceFetcher),
        ))
    }

    pub fn new_with_fetchers(
        api_endpoint: String,
        tokens: Arc<dyn ServiceTokens>,
        http_client: Client,
        baseline_cache_ttl: Duration,
        baseline_fetcher: Arc<dyn BaselinePriceFetcher>,
    ) -> Self {
        Self {
            api_endpoint,
            tokens,
            http_client,
            baseline_cache: Arc::new(RwLock::new(PriceCache::default())),
            baseline_cache_ttl,
            baseline_fetcher,
            baseline_circuit_breaker: CircuitBreaker::new(3, Duration::from_secs(30)),
        }
    }

    pub async fn get_baseline_prices(&self) -> Result<HashMap<String, f64>> {
        if let Some(cached) = self
            .baseline_cache
            .read()
            .await
            .get_if_valid(self.baseline_cache_ttl)
        {
            debug!("Using cached baseline prices");
            return Ok(cached);
        }

        let stale = self.baseline_cache.read().await.get_any();
        if self.baseline_circuit_breaker.is_open().await {
            if let Some(stale_prices) = stale {
                warn!("Price circuit open; using stale cache");
                return Ok(stale_prices);
            }
            return Err(anyhow::anyhow!(
                "Price circuit open and no cached baseline prices available"
            ));
        }

        match self.baseline_fetcher.fetch(self).await {
            Ok(prices) => {
                self.baseline_cache.write().await.update(prices.clone());
                self.baseline_circuit_breaker.record_success().await;
                Ok(prices)
            }
            Err(err) => {
                self.baseline_circuit_breaker.record_failure().await;
                if let Some(stale_prices) = stale {
                    warn!("Price fetch failed; using stale cache: {}", err);
                    Ok(stale_prices)
                } else {
                    Err(err)
                }
            }
        }
    }

    pub async fn get_incentive_config(
        &self,
    ) -> std::result::Result<IncentiveConfigResponse, BasilicaApiError> {
        let url = format!(
            "{}/v1/incentive/config",
            self.api_endpoint.trim_end_matches('/')
        );

        let response = self
            .authed_get_typed(&url, &(), ServiceTokenClass::Ledger)
            .await?;
        self.read_json_response_typed(response).await
    }

    pub async fn get_cus(
        &self,
        epoch_start: DateTime<Utc>,
        epoch_end: DateTime<Utc>,
    ) -> std::result::Result<Vec<CuLedgerRowResponse>, BasilicaApiError> {
        let query = EpochWindowQuery {
            epoch_start: epoch_start.to_rfc3339(),
            epoch_end: epoch_end.to_rfc3339(),
        };
        let url = format!(
            "{}/v1/incentive/cus",
            self.api_endpoint.trim_end_matches('/')
        );

        let response = self
            .authed_get_typed(&url, &query, ServiceTokenClass::Ledger)
            .await?;
        let body: GetCusResponse = self.read_json_response_typed(response).await?;
        Ok(body.rows)
    }

    pub async fn get_rus(
        &self,
        epoch_start: DateTime<Utc>,
        epoch_end: DateTime<Utc>,
    ) -> std::result::Result<Vec<RuLedgerRowResponse>, BasilicaApiError> {
        let query = EpochWindowQuery {
            epoch_start: epoch_start.to_rfc3339(),
            epoch_end: epoch_end.to_rfc3339(),
        };
        let url = format!(
            "{}/v1/incentive/rus",
            self.api_endpoint.trim_end_matches('/')
        );

        let response = self
            .authed_get_typed(&url, &query, ServiceTokenClass::Ledger)
            .await?;
        let body: GetRusResponse = self.read_json_response_typed(response).await?;
        Ok(body.rows)
    }

    pub async fn submit_cus(
        &self,
        rows: Vec<NewCuLedgerRowRequest>,
    ) -> std::result::Result<usize, BasilicaApiError> {
        let payload = PostCusRequest { cus: rows };
        let url = format!(
            "{}/v1/incentive/cus",
            self.api_endpoint.trim_end_matches('/')
        );

        let response = self
            .authed_post_typed(&url, &payload, ServiceTokenClass::Ledger)
            .await?;
        let body: PostCusResponse = self.read_json_response_typed(response).await?;
        Ok(body.inserted)
    }

    pub async fn slash_node(
        &self,
        node_id: &str,
        slash_pct: u32,
        idempotency_key: &str,
    ) -> std::result::Result<PostSlashResponse, BasilicaApiError> {
        let payload = PostSlashRequest {
            node_id: node_id.to_string(),
            slash_pct,
            idempotency_key: idempotency_key.to_string(),
        };
        let url = format!(
            "{}/v1/incentive/slash",
            self.api_endpoint.trim_end_matches('/')
        );

        let response = self
            .authed_post_typed(&url, &payload, ServiceTokenClass::Ledger)
            .await?;
        self.read_json_response_typed(response).await
    }

    /// Fetch one page of the node directory snapshot (`GET /internal/bourse/nodes`)
    pub async fn get_directory_page(
        &self,
        after: Option<NodeId>,
    ) -> std::result::Result<DirectoryPage, BasilicaApiError> {
        #[derive(Serialize)]
        struct DirectoryQuery {
            #[serde(skip_serializing_if = "Option::is_none")]
            after: Option<String>,
        }

        let url = format!(
            "{}/internal/bourse/nodes",
            self.api_endpoint.trim_end_matches('/')
        );
        let query = DirectoryQuery {
            after: after.map(|id| id.to_string()),
        };

        let response = self
            .authed_get_typed(&url, &query, ServiceTokenClass::Directory)
            .await?;
        self.read_json_response_typed(response).await
    }

    /// Report a node's verification state (`POST /internal/bourse/nodes/{id}/state`)
    pub async fn report_node_state(
        &self,
        node_id: NodeId,
        report: &NodeStateReport,
    ) -> std::result::Result<(), BasilicaApiError> {
        let url = format!(
            "{}/internal/bourse/nodes/{}/state",
            self.api_endpoint.trim_end_matches('/'),
            node_id
        );

        let response = self
            .authed_post_typed(&url, report, ServiceTokenClass::Directory)
            .await?;
        self.expect_success(response).await
    }

    /// Report a successful claim probe (`POST /internal/bourse/nodes/{id}/claim`)
    pub async fn report_node_claim(
        &self,
        node_id: NodeId,
        report: &NodeClaimReport,
    ) -> std::result::Result<NodeClaimOutcome, BasilicaApiError> {
        #[derive(Deserialize)]
        struct ClaimResponse {
            outcome: NodeClaimOutcome,
        }

        let url = format!(
            "{}/internal/bourse/nodes/{}/claim",
            self.api_endpoint.trim_end_matches('/'),
            node_id
        );

        let response = self
            .authed_post_typed(&url, report, ServiceTokenClass::Directory)
            .await?;
        let body: ClaimResponse = self.read_json_response_typed(response).await?;
        Ok(body.outcome)
    }

    async fn authed_get<Q: Serialize>(
        &self,
        url: &str,
        query: &Q,
        class: ServiceTokenClass,
    ) -> Result<reqwest::Response> {
        self.authed_get_typed(url, query, class)
            .await
            .map_err(|e| anyhow::anyhow!(e.to_string()))
    }

    /// The `Authorization` header value for a route class
    fn bearer_header(
        &self,
        class: ServiceTokenClass,
    ) -> std::result::Result<String, BasilicaApiError> {
        let token = self
            .tokens
            .token(class)
            .map_err(|e| BasilicaApiError::Auth(e.to_string()))?;
        Ok(format!("Bearer {token}"))
    }

    async fn authed_get_typed<Q: Serialize>(
        &self,
        url: &str,
        query: &Q,
        class: ServiceTokenClass,
    ) -> std::result::Result<reqwest::Response, BasilicaApiError> {
        let authorization = self.bearer_header(class)?;
        debug!(url = url, "Sending authenticated GET request");
        let response = self
            .http_client
            .get(url)
            .header(reqwest::header::AUTHORIZATION, authorization)
            .query(query)
            .send()
            .await
            .map_err(|e| {
                BasilicaApiError::Transport(format!("API request to {url} failed: {e}"))
            })?;
        debug!(url = url, status = %response.status(), "Received API response");
        Ok(response)
    }

    async fn authed_post_typed<B: Serialize>(
        &self,
        url: &str,
        body: &B,
        class: ServiceTokenClass,
    ) -> std::result::Result<reqwest::Response, BasilicaApiError> {
        let authorization = self.bearer_header(class)?;
        debug!(url = url, "Sending authenticated POST request");
        let response = self
            .http_client
            .post(url)
            .header(reqwest::header::AUTHORIZATION, authorization)
            .json(body)
            .send()
            .await
            .map_err(|e| {
                BasilicaApiError::Transport(format!("API request to {url} failed: {e}"))
            })?;
        debug!(url = url, status = %response.status(), "Received API response");
        Ok(response)
    }

    async fn expect_success(
        &self,
        response: reqwest::Response,
    ) -> std::result::Result<(), BasilicaApiError> {
        let status = response.status();
        if status.is_success() {
            return Ok(());
        }
        let body: Option<Value> = response.json().await.ok();
        classify_incentive_status(status, body.map(|v| v.to_string()))
    }

    async fn read_json_response<T: DeserializeOwned>(
        &self,
        response: reqwest::Response,
    ) -> Result<T> {
        self.read_json_response_typed(response)
            .await
            .map_err(|e| anyhow::anyhow!(e.to_string()))
    }

    async fn read_json_response_typed<T: DeserializeOwned>(
        &self,
        response: reqwest::Response,
    ) -> std::result::Result<T, BasilicaApiError> {
        if !response.status().is_success() {
            let status = response.status();
            let body: Option<Value> = response.json().await.ok();
            return match classify_incentive_status(status, body.map(|v| v.to_string())) {
                Ok(()) => unreachable!("non-success status should not classify as success"),
                Err(err) => Err(err),
            };
        }
        response
            .json::<T>()
            .await
            .map_err(|e| BasilicaApiError::Parse(e.to_string()))
    }
}

#[derive(Debug, Serialize)]
struct EpochWindowQuery {
    epoch_start: String,
    epoch_end: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct IncentiveConfigResponse {
    pub gpu_categories: HashMap<String, IncentiveGpuCategoryConfig>,
    pub window_hours: u32,
    pub revenue_share_pct: Option<u32>,
    pub slash_pct: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct IncentiveGpuCategoryConfig {
    /// Number of nodes to target. Each node is assumed to have 8 GPUs,
    /// so target_count=1 means 8 GPUs.
    pub target_count: u32,
    /// Price per individual GPU per hour in cents.
    pub price_per_gpu_cents: u32,
    /// Per-category vesting window override in hours. Falls back to global
    /// `window_hours` when `None`.
    #[serde(default)]
    pub window_hours: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CuLedgerRowResponse {
    pub id: uuid::Uuid,
    pub bourse_provider_id: String,
    pub node_id: String,
    pub cu_amount: Decimal,
    pub earned_at: DateTime<Utc>,
    pub is_rented: bool,
    pub gpu_category: String,
    pub window_hours: u32,
    pub price_per_gpu_cents: u32,
    pub idempotency_key: String,
    pub is_slashed: bool,
    pub slash_audit_id: Option<uuid::Uuid>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuLedgerRowResponse {
    pub id: uuid::Uuid,
    pub bourse_provider_id: String,
    pub node_id: String,
    pub ru_amount: Decimal,
    pub earned_at: DateTime<Utc>,
    pub gpu_category: String,
    pub window_hours: u32,
    pub revenue_share_pct: u32,
    pub period_start: DateTime<Utc>,
    pub period_end: DateTime<Utc>,
    pub is_slashed: bool,
    pub slash_audit_id: Option<uuid::Uuid>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GetCusResponse {
    pub rows: Vec<CuLedgerRowResponse>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GetRusResponse {
    pub rows: Vec<RuLedgerRowResponse>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NewCuLedgerRowRequest {
    pub bourse_provider_id: String,
    pub node_id: String,
    pub cu_amount: Decimal,
    pub earned_at: DateTime<Utc>,
    pub is_rented: bool,
    pub gpu_category: String,
    pub window_hours: u32,
    pub price_per_gpu_cents: u32,
    pub idempotency_key: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PostCusRequest {
    pub cus: Vec<NewCuLedgerRowRequest>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PostCusResponse {
    pub inserted: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PostSlashRequest {
    pub node_id: String,
    pub slash_pct: u32,
    pub idempotency_key: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PostSlashResponse {
    pub slashed_cu_count: usize,
    pub slashed_ru_count: usize,
}

#[derive(Debug, Deserialize)]
struct BaselinePricesResponse {
    prices: Vec<BaselinePrice>,
}

#[derive(Debug, Deserialize)]
struct BaselinePrice {
    gpu_category: String,
    price_per_hour: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use wiremock::matchers::{body_json, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    struct TestBaselineFetcher {
        calls: Arc<AtomicUsize>,
        response: Arc<dyn Fn() -> Result<HashMap<String, f64>> + Send + Sync>,
    }

    #[async_trait]
    impl BaselinePriceFetcher for TestBaselineFetcher {
        async fn fetch(&self, _client: &BasilicaApiClient) -> Result<HashMap<String, f64>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            (self.response)()
        }
    }

    /// Tokens for tests: fixed values, or none at all
    struct TestTokens(Option<&'static str>);

    impl ServiceTokens for TestTokens {
        fn token(&self, _class: ServiceTokenClass) -> Result<String> {
            self.0
                .map(str::to_string)
                .ok_or_else(|| anyhow::anyhow!("no token"))
        }
    }

    fn test_tokens() -> Arc<dyn ServiceTokens> {
        Arc::new(TestTokens(Some("test-token")))
    }

    fn make_prices() -> HashMap<String, f64> {
        let mut prices = HashMap::new();
        prices.insert("H100".to_string(), 2.0);
        prices
    }

    fn build_client(
        baseline_fetcher: Arc<dyn BaselinePriceFetcher>,
        tokens: Arc<dyn ServiceTokens>,
    ) -> BasilicaApiClient {
        BasilicaApiClient::new_with_fetchers(
            "http://localhost".to_string(),
            tokens,
            Client::new(),
            Duration::from_secs(60),
            baseline_fetcher,
        )
    }

    fn build_http_client(
        api_endpoint: String,
        tokens: Arc<dyn ServiceTokens>,
    ) -> BasilicaApiClient {
        BasilicaApiClient::new_with_fetchers(
            api_endpoint,
            tokens,
            Client::new(),
            Duration::from_secs(60),
            Arc::new(HttpBaselinePriceFetcher),
        )
    }

    #[test]
    fn test_deserialize_incentive_config_response() {
        let json = r#"
        {
            "gpu_categories": {
                "H100": { "target_count": 2, "price_per_gpu_cents": 300 }
            },
            "window_hours": 72,
            "revenue_share_pct": 30,
            "slash_pct": 100
        }
        "#;

        let parsed: IncentiveConfigResponse = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.gpu_categories["H100"].target_count, 2);
        assert_eq!(parsed.gpu_categories["H100"].price_per_gpu_cents, 300);
        assert_eq!(parsed.window_hours, 72);
    }

    #[test]
    fn test_deserialize_cu_row_response() {
        let json = r#"
        {
            "id": "11111111-1111-1111-1111-111111111111",
            "bourse_provider_id": "auth0|provider",
            "node_id": "node-abc",
            "cu_amount": "8.0",
            "earned_at": "2025-03-15T10:00:00Z",
            "is_rented": false,
            "gpu_category": "H100",
            "window_hours": 72,
            "price_per_gpu_cents": 300,
            "idempotency_key": "node-abc:1710496800",
            "is_slashed": false,
            "slash_audit_id": "33333333-3333-3333-3333-333333333333",
            "created_at": "2025-03-15T10:05:00Z"
        }
        "#;

        let parsed: CuLedgerRowResponse = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.bourse_provider_id, "auth0|provider");
        assert_eq!(parsed.cu_amount, Decimal::from_str_exact("8.0").unwrap());
        assert_eq!(parsed.idempotency_key, "node-abc:1710496800");
        assert!(!parsed.is_slashed);
        assert_eq!(
            parsed.slash_audit_id,
            Some(uuid::Uuid::parse_str("33333333-3333-3333-3333-333333333333").unwrap())
        );
        assert_eq!(
            parsed.created_at,
            DateTime::parse_from_rfc3339("2025-03-15T10:05:00Z")
                .unwrap()
                .with_timezone(&Utc)
        );
    }

    #[test]
    fn test_deserialize_ru_row_response() {
        let json = r#"
        {
            "id": "22222222-2222-2222-2222-222222222222",
            "bourse_provider_id": "auth0|provider",
            "node_id": "node-abc",
            "ru_amount": "9.5",
            "earned_at": "2025-03-15T10:00:00Z",
            "gpu_category": "H100",
            "window_hours": 72,
            "revenue_share_pct": 30,
            "period_start": "2025-03-15T09:00:00Z",
            "period_end": "2025-03-15T10:00:00Z",
            "is_slashed": true,
            "slash_audit_id": null,
            "created_at": "2025-03-15T10:05:00Z"
        }
        "#;

        let parsed: RuLedgerRowResponse = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.node_id, "node-abc");
        assert_eq!(parsed.ru_amount, Decimal::from_str_exact("9.5").unwrap());
        assert!(parsed.is_slashed);
        assert_eq!(parsed.slash_audit_id, None);
        assert_eq!(
            parsed.created_at,
            DateTime::parse_from_rfc3339("2025-03-15T10:05:00Z")
                .unwrap()
                .with_timezone(&Utc)
        );
    }

    #[test]
    fn test_deserialize_get_cus_response() {
        let json = r#"
        {
            "rows": [
                {
                    "id": "11111111-1111-1111-1111-111111111111",
                    "bourse_provider_id": "auth0|provider",
                    "node_id": "node-abc",
                    "cu_amount": "8.0",
                    "earned_at": "2025-03-15T10:00:00Z",
                    "is_rented": false,
                    "gpu_category": "H100",
                    "window_hours": 72,
                    "price_per_gpu_cents": 300,
                    "idempotency_key": "node-abc:1710496800",
                    "is_slashed": false,
                    "slash_audit_id": "33333333-3333-3333-3333-333333333333",
                    "created_at": "2025-03-15T10:05:00Z"
                }
            ]
        }
        "#;

        let parsed: GetCusResponse = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.rows.len(), 1);
        assert_eq!(parsed.rows[0].node_id, "node-abc");
    }

    #[test]
    fn test_deserialize_get_rus_response() {
        let json = r#"
        {
            "rows": [
                {
                    "id": "22222222-2222-2222-2222-222222222222",
                    "bourse_provider_id": "auth0|provider",
                    "node_id": "node-abc",
                    "ru_amount": "9.5",
                    "earned_at": "2025-03-15T10:00:00Z",
                    "gpu_category": "H100",
                    "window_hours": 72,
                    "revenue_share_pct": 30,
                    "period_start": "2025-03-15T09:00:00Z",
                    "period_end": "2025-03-15T10:00:00Z",
                    "is_slashed": true,
                    "slash_audit_id": null,
                    "created_at": "2025-03-15T10:05:00Z"
                }
            ]
        }
        "#;

        let parsed: GetRusResponse = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.rows.len(), 1);
        assert_eq!(parsed.rows[0].node_id, "node-abc");
    }

    #[test]
    fn test_deserialize_post_cus_request() {
        let json = r#"
        {
            "cus": [
                {
                    "bourse_provider_id": "auth0|provider",
                    "node_id": "node-abc",
                    "cu_amount": "8.0",
                    "earned_at": "2025-03-15T10:00:00Z",
                    "is_rented": false,
                    "gpu_category": "H100",
                    "window_hours": 72,
                    "price_per_gpu_cents": 300,
                    "idempotency_key": "node-abc:1710496800"
                }
            ]
        }
        "#;

        let parsed: PostCusRequest = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.cus.len(), 1);
        assert_eq!(parsed.cus[0].node_id, "node-abc");
    }

    #[test]
    fn test_deserialize_post_slash_request() {
        let json = r#"
        {
            "node_id": "node-abc",
            "slash_pct": 100,
            "idempotency_key": "rental:rental-1"
        }
        "#;

        let parsed: PostSlashRequest = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.node_id, "node-abc");
        assert_eq!(parsed.slash_pct, 100);
        assert_eq!(parsed.idempotency_key, "rental:rental-1");
    }

    #[test]
    fn test_incentive_status_500_remains_http_status() {
        let err = classify_incentive_status(
            reqwest::StatusCode::INTERNAL_SERVER_ERROR,
            Some("{\"error\":\"boom\"}".to_string()),
        )
        .unwrap_err();

        assert!(matches!(
            err,
            BasilicaApiError::HttpStatus {
                status: reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn test_missing_token_maps_to_auth_error_and_sends_nothing() {
        let server = MockServer::start().await;
        let client = build_http_client(server.uri(), Arc::new(TestTokens(None)));

        let err = client.get_incentive_config().await.unwrap_err();
        assert!(matches!(err, BasilicaApiError::Auth(_)));
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[test]
    fn test_env_tokens_read_the_named_variable_per_class() {
        let tokens = EnvServiceTokens::new(
            "BOURSE_TEST_VERIFIER_DIRECTORY_TOKEN_UNSET",
            "BOURSE_TEST_VERIFIER_LEDGER_TOKEN_UNSET",
        );
        assert!(tokens.token(ServiceTokenClass::Directory).is_err());
        assert!(tokens.token(ServiceTokenClass::Ledger).is_err());
    }

    #[tokio::test]
    async fn test_authed_get_typed_maps_transport_errors() {
        #[derive(Serialize)]
        struct TestQuery {
            foo: String,
        }

        let tokens = test_tokens();
        let client = build_client(Arc::new(HttpBaselinePriceFetcher), tokens);

        let err = client
            .authed_get_typed(
                "http://127.0.0.1:9/unreachable",
                &TestQuery {
                    foo: "bar".to_string(),
                },
                ServiceTokenClass::Ledger,
            )
            .await
            .unwrap_err();

        assert!(matches!(err, BasilicaApiError::Transport(_)));
    }

    #[tokio::test]
    async fn test_read_json_response_typed_invalid_json_maps_parse() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/typed-invalid-json"))
            .respond_with(ResponseTemplate::new(200).set_body_raw("not-json", "text/plain"))
            .mount(&server)
            .await;

        let tokens = test_tokens();
        let client = build_client(Arc::new(HttpBaselinePriceFetcher), tokens);

        let response = client
            .authed_get_typed(
                &format!("{}/typed-invalid-json", server.uri()),
                &(),
                ServiceTokenClass::Ledger,
            )
            .await
            .unwrap();
        let err = client
            .read_json_response_typed::<IncentiveConfigResponse>(response)
            .await
            .unwrap_err();

        assert!(matches!(err, BasilicaApiError::Parse(_)));
    }

    #[tokio::test]
    async fn test_get_incentive_config_parses_success() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/incentive/config"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "gpu_categories": {
                    "H100": { "target_count": 2, "price_per_gpu_cents": 300 }
                },
                "window_hours": 72,
                "revenue_share_pct": 30,
                "slash_pct": 100
            })))
            .mount(&server)
            .await;

        let tokens = test_tokens();
        let client = build_http_client(server.uri(), tokens);

        let config = client.get_incentive_config().await.unwrap();
        assert_eq!(config.gpu_categories["H100"].target_count, 2);
    }

    #[tokio::test]
    async fn test_get_incentive_config_404_returns_http_status() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/incentive/config"))
            .respond_with(
                ResponseTemplate::new(404).set_body_json(json!({ "error": "not configured" })),
            )
            .mount(&server)
            .await;

        let tokens = test_tokens();
        let client = build_http_client(server.uri(), tokens);

        let err = client.get_incentive_config().await.unwrap_err();
        assert!(matches!(
            err,
            BasilicaApiError::HttpStatus {
                status: reqwest::StatusCode::NOT_FOUND,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn test_get_incentive_config_500_returns_http_status() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/incentive/config"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;

        let tokens = test_tokens();
        let client = build_http_client(server.uri(), tokens);

        let err = client.get_incentive_config().await.unwrap_err();
        assert!(matches!(
            err,
            BasilicaApiError::HttpStatus {
                status: reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn test_get_incentive_config_invalid_json_returns_parse_error() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/incentive/config"))
            .respond_with(ResponseTemplate::new(200).set_body_raw("not-json", "text/plain"))
            .mount(&server)
            .await;

        let tokens = test_tokens();
        let client = build_http_client(server.uri(), tokens);

        let err = client.get_incentive_config().await.unwrap_err();
        assert!(matches!(err, BasilicaApiError::Parse(_)));
    }

    #[tokio::test]
    async fn test_get_cus_parses_rows() {
        let epoch_start = DateTime::parse_from_rfc3339("2025-03-15T09:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let epoch_end = DateTime::parse_from_rfc3339("2025-03-15T11:00:00Z")
            .unwrap()
            .with_timezone(&Utc);

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/incentive/cus"))
            .and(query_param("epoch_start", epoch_start.to_rfc3339()))
            .and(query_param("epoch_end", epoch_end.to_rfc3339()))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "rows": [{
                    "id": "11111111-1111-1111-1111-111111111111",
                    "bourse_provider_id": "auth0|provider",
                    "node_id": "node-abc",
                    "cu_amount": "8.0",
                    "earned_at": "2025-03-15T10:00:00Z",
                    "is_rented": false,
                    "gpu_category": "H100",
                    "window_hours": 72,
                    "price_per_gpu_cents": 300,
                    "idempotency_key": "node-abc:1710496800",
                    "is_slashed": false,
                    "slash_audit_id": null,
                    "created_at": "2025-03-15T10:05:00Z"
                }]
            })))
            .mount(&server)
            .await;

        let tokens = test_tokens();
        let client = build_http_client(server.uri(), tokens);

        let rows = client.get_cus(epoch_start, epoch_end).await.unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].node_id, "node-abc");
    }

    #[tokio::test]
    async fn test_get_rus_parses_rows() {
        let epoch_start = DateTime::parse_from_rfc3339("2025-03-15T09:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let epoch_end = DateTime::parse_from_rfc3339("2025-03-15T11:00:00Z")
            .unwrap()
            .with_timezone(&Utc);

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/incentive/rus"))
            .and(query_param("epoch_start", epoch_start.to_rfc3339()))
            .and(query_param("epoch_end", epoch_end.to_rfc3339()))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "rows": [{
                    "id": "22222222-2222-2222-2222-222222222222",
                    "bourse_provider_id": "auth0|provider",
                    "node_id": "node-abc",
                    "ru_amount": "9.5",
                    "earned_at": "2025-03-15T10:00:00Z",
                    "gpu_category": "H100",
                    "window_hours": 72,
                    "revenue_share_pct": 30,
                    "period_start": "2025-03-15T09:00:00Z",
                    "period_end": "2025-03-15T10:00:00Z",
                    "is_slashed": false,
                    "slash_audit_id": null,
                    "created_at": "2025-03-15T10:05:00Z"
                }]
            })))
            .mount(&server)
            .await;

        let tokens = test_tokens();
        let client = build_http_client(server.uri(), tokens);

        let rows = client.get_rus(epoch_start, epoch_end).await.unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].node_id, "node-abc");
    }

    #[tokio::test]
    async fn test_submit_cus_posts_authenticated_json_body() {
        let server = MockServer::start().await;
        let payload = PostCusRequest {
            cus: vec![NewCuLedgerRowRequest {
                bourse_provider_id: "auth0|provider".to_string(),
                node_id: "node-abc".to_string(),
                cu_amount: Decimal::from_str_exact("8.0").unwrap(),
                earned_at: DateTime::parse_from_rfc3339("2025-03-15T10:00:00Z")
                    .unwrap()
                    .with_timezone(&Utc),
                is_rented: false,
                gpu_category: "H100".to_string(),
                window_hours: 72,
                price_per_gpu_cents: 300,
                idempotency_key: "node-abc:1710496800".to_string(),
            }],
        };

        Mock::given(method("POST"))
            .and(path("/v1/incentive/cus"))
            .and(header("authorization", "Bearer test-token"))
            .and(body_json(json!({
                "cus": [{
                    "bourse_provider_id": "auth0|provider",
                    "node_id": "node-abc",
                    "cu_amount": "8.0",
                    "earned_at": "2025-03-15T10:00:00Z",
                    "is_rented": false,
                    "gpu_category": "H100",
                    "window_hours": 72,
                    "price_per_gpu_cents": 300,
                    "idempotency_key": "node-abc:1710496800"
                }]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "inserted": 1 })))
            .mount(&server)
            .await;

        let tokens = test_tokens();
        let client = build_http_client(server.uri(), tokens);

        let inserted = client.submit_cus(payload.cus).await.unwrap();
        assert_eq!(inserted, 1);
    }

    #[tokio::test]
    async fn test_slash_node_posts_authenticated_json_body() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/incentive/slash"))
            .and(header("authorization", "Bearer test-token"))
            .and(body_json(json!({
                "node_id": "node-abc",
                "slash_pct": 100,
                "idempotency_key": "test-key-1"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "slashed_cu_count": 5,
                "slashed_ru_count": 2
            })))
            .mount(&server)
            .await;

        let tokens = test_tokens();
        let client = build_http_client(server.uri(), tokens);

        let response = client
            .slash_node("node-abc", 100, "test-key-1")
            .await
            .unwrap();
        assert_eq!(response.slashed_cu_count, 5);
        assert_eq!(response.slashed_ru_count, 2);
    }

    #[tokio::test]
    async fn test_slash_node_403_returns_http_status() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/incentive/slash"))
            .respond_with(ResponseTemplate::new(403).set_body_string("forbidden"))
            .mount(&server)
            .await;

        let tokens = test_tokens();
        let client = build_http_client(server.uri(), tokens);

        let err = client
            .slash_node("node-abc", 100, "test-key-2")
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            BasilicaApiError::HttpStatus {
                status: reqwest::StatusCode::FORBIDDEN,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn test_baseline_cache_hit_returns_cached() {
        let calls = Arc::new(AtomicUsize::new(0));
        let fetcher = Arc::new(TestBaselineFetcher {
            calls: calls.clone(),
            response: Arc::new(|| Ok(make_prices())),
        });
        let tokens = test_tokens();
        let client = build_client(fetcher, tokens);

        client
            .baseline_cache
            .write()
            .await
            .update_with_timestamp(make_prices(), Instant::now());

        let prices = client.get_baseline_prices().await.unwrap();
        assert_eq!(prices.get("H100"), Some(&2.0));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn test_baseline_cache_miss_fetch_success() {
        let calls = Arc::new(AtomicUsize::new(0));
        let fetcher = Arc::new(TestBaselineFetcher {
            calls: calls.clone(),
            response: Arc::new(|| Ok(make_prices())),
        });
        let tokens = test_tokens();
        let client = build_client(fetcher, tokens);

        let prices = client.get_baseline_prices().await.unwrap();
        assert_eq!(prices.get("H100"), Some(&2.0));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_baseline_expired_cache_fetch_failure_returns_stale() {
        let calls = Arc::new(AtomicUsize::new(0));
        let fetcher = Arc::new(TestBaselineFetcher {
            calls: calls.clone(),
            response: Arc::new(|| Err(anyhow::anyhow!("fetch failed"))),
        });
        let tokens = test_tokens();
        let client = build_client(fetcher, tokens);

        client
            .baseline_cache
            .write()
            .await
            .update_with_timestamp(make_prices(), Instant::now() - Duration::from_secs(61));

        let prices = client.get_baseline_prices().await.unwrap();
        assert_eq!(prices.get("H100"), Some(&2.0));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_get_directory_page_sends_cursor_and_parses_page() {
        let server = MockServer::start().await;
        let after = NodeId::generate();
        Mock::given(method("GET"))
            .and(path("/internal/bourse/nodes"))
            .and(header("authorization", "Bearer test-token"))
            .and(query_param("after", after.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "generation": 3,
                "nodes": [],
                "claim_candidates": [],
                "nodes_total": 0,
                "claim_candidates_total": 0,
                "next_after": null
            })))
            .mount(&server)
            .await;

        let client = build_http_client(server.uri(), test_tokens());
        let page = client.get_directory_page(Some(after)).await.unwrap();
        assert_eq!(page.generation, 3);
        assert!(page.nodes.is_empty());
        assert!(page.next_after.is_none());
    }

    #[tokio::test]
    async fn test_report_node_state_and_claim_post_to_the_node_routes() {
        use basilica_common::bourse::{VerificationReason, VerificationState};

        let server = MockServer::start().await;
        let node_id = NodeId::generate();
        Mock::given(method("POST"))
            .and(path(format!("/internal/bourse/nodes/{node_id}/state")))
            .and(header("authorization", "Bearer test-token"))
            .respond_with(ResponseTemplate::new(204))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path(format!("/internal/bourse/nodes/{node_id}/claim")))
            .and(header("authorization", "Bearer test-token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "outcome": "claimed" })))
            .mount(&server)
            .await;

        let client = build_http_client(server.uri(), test_tokens());
        client
            .report_node_state(
                node_id,
                &NodeStateReport {
                    verification_state: VerificationState::Verified,
                    verification_reason: VerificationReason::Ok,
                    gpu_model: Some("H100".to_string()),
                    gpu_count: Some(8),
                    has_active_rental: false,
                    last_verified_at: Some(Utc::now()),
                },
            )
            .await
            .unwrap();
        let outcome = client
            .report_node_claim(
                node_id,
                &NodeClaimReport {
                    probed_at: Utc::now(),
                },
            )
            .await
            .unwrap();
        assert_eq!(outcome, NodeClaimOutcome::Claimed);
    }
}
