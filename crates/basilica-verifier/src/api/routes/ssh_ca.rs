//! `GET /ssh/ca`: the node CA public keys the API turns into `authorized_keys`
//! setup lines for providers.

use crate::api::ApiState;
use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshCaResponse {
    /// `ssh-ed25519 AAAA...` lines, newest CA first; more than one during a rotation
    pub ca_public_keys: Vec<String>,
}

pub async fn get_ssh_ca(
    State(state): State<ApiState>,
) -> Result<Json<SshCaResponse>, (StatusCode, String)> {
    let Some(credentials) = state.node_credentials() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "node SSH credentials are not configured".to_string(),
        ));
    };
    credentials
        .advertised_ca_public_keys()
        .map(|ca_public_keys| Json(SshCaResponse { ca_public_keys }))
        .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e.to_string()))
}
