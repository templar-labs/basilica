//! Bearer-token authentication of the verifier's REST API.
//!
//! The API presents one token (read from the variable named by
//! `api_server.token_env`); every route except `GET /health` requires it. The
//! check fails closed: with no token configured, nothing but `/health` is served.

use axum::{
    extract::{Request, State},
    http::{header::AUTHORIZATION, Method, StatusCode},
    middleware::Next,
    response::Response,
};
use std::sync::Arc;
use subtle::ConstantTimeEq;

/// The expected bearer token, or none (every protected route is refused)
#[derive(Clone)]
pub struct ApiAuth {
    token: Option<Arc<Vec<u8>>>,
}

impl ApiAuth {
    /// Read the token from the named environment variable. Surrounding
    /// whitespace is ignored (the client trims the same way). An unset or blank
    /// variable yields an `ApiAuth` that refuses everything.
    pub fn from_env(token_env: &str) -> Self {
        Self::from_token(std::env::var(token_env).ok())
    }

    pub fn from_token(token: Option<String>) -> Self {
        Self {
            token: token
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .map(|t| Arc::new(t.into_bytes())),
        }
    }

    pub fn is_configured(&self) -> bool {
        self.token.is_some()
    }

    /// Whether `Authorization: Bearer <token>` matches, in constant time
    fn authorizes(&self, header: Option<&str>) -> bool {
        let (Some(expected), Some(header)) = (&self.token, header) else {
            return false;
        };
        let Some(presented) = header.strip_prefix("Bearer ") else {
            return false;
        };
        presented.as_bytes().ct_eq(expected.as_slice()).into()
    }
}

/// Middleware: `GET /health` is open, everything else needs the token
pub async fn require_bearer(
    State(auth): State<ApiAuth>,
    request: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    if request.method() == Method::GET && request.uri().path() == "/health" {
        return Ok(next.run(request).await);
    }

    let header = request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok());
    if auth.authorizes(header) {
        Ok(next.run(request).await)
    } else {
        Err(StatusCode::UNAUTHORIZED)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, middleware, routing::get, Router};
    use tower::ServiceExt;

    fn app(auth: ApiAuth) -> Router {
        Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/rentals", get(|| async { "rentals" }))
            .layer(middleware::from_fn_with_state(auth, require_bearer))
    }

    async fn status(app: Router, path: &str, authorization: Option<&str>) -> StatusCode {
        let mut request = Request::builder().uri(path);
        if let Some(value) = authorization {
            request = request.header(AUTHORIZATION, value);
        }
        app.oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap()
            .status()
    }

    #[tokio::test]
    async fn health_is_open_and_the_rest_needs_the_token() {
        let auth = ApiAuth::from_token(Some("s3cret".into()));
        assert_eq!(
            status(app(auth.clone()), "/health", None).await,
            StatusCode::OK
        );
        assert_eq!(
            status(app(auth.clone()), "/rentals", None).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status(app(auth.clone()), "/rentals", Some("Bearer wrong")).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status(app(auth.clone()), "/rentals", Some("s3cret")).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status(app(auth), "/rentals", Some("Bearer s3cret")).await,
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn without_a_token_nothing_but_health_is_served() {
        for token in [None, Some(String::new()), Some("  \n".to_string())] {
            let auth = ApiAuth::from_token(token);
            assert!(!auth.is_configured());
            assert_eq!(
                status(app(auth.clone()), "/health", None).await,
                StatusCode::OK
            );
            assert_eq!(
                status(app(auth), "/rentals", Some("Bearer ")).await,
                StatusCode::UNAUTHORIZED
            );
        }
    }
}
