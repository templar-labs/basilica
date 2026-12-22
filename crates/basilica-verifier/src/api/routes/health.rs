//! Health check route

use axum::Json;

/// Health check endpoint. The only unauthenticated route, so it reveals the
/// status and nothing else (no version, time or configuration).
pub async fn health_check() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "healthy" }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn health_reveals_only_the_status() {
        let Json(body) = health_check().await;
        assert_eq!(body, serde_json::json!({ "status": "healthy" }));
    }
}
