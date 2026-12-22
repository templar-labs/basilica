use axum::{extract::State, Json};
use serde_json::Value;

use crate::api::ApiState;

/// Placeholder written in place of secret configuration values.
pub const REDACTED: &str = "<redacted>";

/// Exact configuration paths that hold secrets.
const SECRET_PATHS: &[&[&str]] = &[&["database", "url"], &["billing", "service_token"]];

/// Key-name fragments that mark a value as secret wherever it appears
/// (defence in depth for fields added later).
const SECRET_KEY_FRAGMENTS: &[&str] = &[
    "api_key",
    "password",
    "secret",
    "token",
    "mnemonic",
    "private_key",
    "credential",
];

pub async fn get_config(State(state): State<ApiState>) -> Json<Value> {
    let config = &state.verifier_config;

    let response = serde_json::to_value(config)
        .map(redact_config)
        .unwrap_or_else(|_| serde_json::json!({"error": "Failed to serialize configuration"}));

    Json(response)
}

/// Remove secret values from a serialized verifier configuration.
pub fn redact_config(mut value: Value) -> Value {
    for path in SECRET_PATHS {
        redact_path(&mut value, path);
    }
    redact_by_key_name(&mut value);
    value
}

fn redact_path(value: &mut Value, path: &[&str]) {
    let Some((last, parents)) = path.split_last() else {
        return;
    };
    let mut current = value;
    for segment in parents {
        match current.get_mut(*segment) {
            Some(next) => current = next,
            None => return,
        }
    }
    if let Some(object) = current.as_object_mut() {
        if let Some(slot) = object.get_mut(*last) {
            if !slot.is_null() {
                *slot = Value::String(REDACTED.to_string());
            }
        }
    }
}

fn is_secret_key(key: &str) -> bool {
    let key = key.to_ascii_lowercase();
    SECRET_KEY_FRAGMENTS
        .iter()
        .any(|fragment| key.contains(fragment))
        // Paths to files are not themselves secrets (e.g. `tls_key_path`).
        && !key.ends_with("_path")
        && !key.ends_with("_file")
        // Nor are the names of the variables that hold them (e.g. `token_env`)
        && !key.ends_with("_env")
}

fn redact_by_key_name(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                if is_secret_key(key) && (child.is_string() || child.is_array()) {
                    *child = Value::String(REDACTED.to_string());
                } else {
                    redact_by_key_name(child);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(redact_by_key_name),
        _ => {}
    }
}

pub async fn get_verification_config(State(state): State<ApiState>) -> Json<Value> {
    let verification_config = &state.verifier_config.verification;

    // Use serde to serialize the config directly
    let response = serde_json::to_value(verification_config)
        .map(redact_config)
        .unwrap_or_else(
            |_| serde_json::json!({"error": "Failed to serialize verification configuration"}),
        );

    Json(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{SecretString, VerifierConfig};

    #[test]
    fn config_response_never_contains_secrets() {
        let mut config = VerifierConfig::default();
        config.database.url = "postgres://user:db-password-123@db/verifier".to_string();
        config.billing.service_token = Some(SecretString::new("billing-token-789"));

        let value = redact_config(serde_json::to_value(&config).unwrap());
        let rendered = value.to_string();
        assert!(!rendered.contains("db-password-123"), "{rendered}");
        assert!(!rendered.contains("billing-token-789"));
        assert_eq!(value["database"]["url"], REDACTED);
        assert_eq!(value["billing"]["service_token"], REDACTED);
        // Non-secret fields survive.
        assert_eq!(value["api"]["bind_address"], config.api.bind_address);
    }

    #[test]
    fn unset_secrets_stay_null() {
        let value = redact_config(serde_json::to_value(VerifierConfig::default()).unwrap());
        assert!(value["billing"]["service_token"].is_null());
    }

    #[test]
    fn key_name_redaction_skips_paths() {
        assert!(is_secret_key("service_token"));
        assert!(is_secret_key("API_KEY"));
        assert!(!is_secret_key("tls_key_path"));
        assert!(!is_secret_key("bind_address"));
    }
}
