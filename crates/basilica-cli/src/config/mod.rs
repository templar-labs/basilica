//! Configuration management for the Templar CLI

use basilica_common::config::loader;
use color_eyre::eyre::{eyre, WrapErr};
use etcetera::{choose_base_strategy, BaseStrategy};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tracing::{debug, info};

use crate::CliError;

/// CLI configuration structure
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CliConfig {
    /// API configuration
    pub api: ApiConfig,

    /// SSH configuration
    pub ssh: SshConfig,

    /// Default image configuration
    pub image: ImageConfig,

    /// Sandboxes (beta)
    #[serde(default)]
    pub sandbox: SandboxConfig,
}

/// Sandbox configuration (beta; the command is enabled by the
/// `TPLR_EXPERIMENTAL_SANDBOX` environment variable).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SandboxConfig {
    /// Data-plane domain of this deployment's sandboxes, for example
    /// `sandbox.example.com`. The CLI sends a sandbox token only to
    /// `<sandbox id>.<domain>`. `TPLR_SANDBOX_DOMAIN` overrides it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
}

/// API configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiConfig {
    /// Base URL for the Templar API
    pub base_url: String,

    /// Request timeout in seconds
    #[serde(default = "default_api_request_timeout")]
    pub request_timeout: u64,
}

impl Default for ApiConfig {
    fn default() -> Self {
        // Use localhost for development environment, production URL otherwise
        let base_url = if basilica_common::is_development_environment() {
            "http://localhost:8000".to_string()
        } else {
            "https://api.basilica.ai".to_string()
        };

        Self {
            base_url,
            request_timeout: default_api_request_timeout(),
        }
    }
}

/// SSH configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshConfig {
    /// SSH connection timeout in seconds (default: 30)
    #[serde(default = "default_ssh_timeout")]
    pub connection_timeout: u64,
}

fn default_ssh_timeout() -> u64 {
    30
}

fn default_api_request_timeout() -> u64 {
    900
}

impl Default for SshConfig {
    fn default() -> Self {
        Self {
            connection_timeout: 30,
        }
    }
}

/// Docker image configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageConfig {
    /// Default Docker image name
    pub name: String,
}

impl Default for ImageConfig {
    fn default() -> Self {
        Self {
            name: "nvidia/cuda:12.8.0-runtime-ubuntu22.04".to_string(),
        }
    }
}

/// Create auth configuration for OAuth flows with specific port
/// This bridges the gap between constants and the auth module's requirements
/// The port must be one of the registered callback ports
pub fn create_auth_config_with_port(port: u16) -> crate::auth::types::AuthConfig {
    // Validate that the port is in the allowed list (for OAuth flow)
    // Device flow uses port 0 and doesn't need validation
    if port != 0 {
        let allowed_ports = basilica_common::auth0_callback_ports();
        if !allowed_ports.contains(&port) {
            tracing::warn!(
                "Port {} is not in the list of registered callback ports: {:?}",
                port,
                allowed_ports
            );
        }
    }

    // Use constants from basilica-common
    let domain = basilica_common::auth0_domain();

    crate::auth::types::AuthConfig {
        client_id: basilica_common::auth0_client_id().to_string(),
        auth_endpoint: format!("https://{}/authorize", domain),
        token_endpoint: format!("https://{}/oauth/token", domain),
        device_auth_endpoint: Some(format!("https://{}/oauth/device/code", domain)),
        revoke_endpoint: Some(format!("https://{}/oauth/revoke", domain)),
        redirect_uri: format!("http://localhost:{}/auth/callback", port),
        scopes: vec![
            "openid".to_string(),
            "profile".to_string(),
            "email".to_string(),
            "offline_access".to_string(), // Required for refresh tokens
            "rentals:*".to_string(),      // All rental operations
            "nodes:list".to_string(),     // List available nodes
            "keys:create".to_string(),    // Create API keys
            "keys:list".to_string(),      // List API keys
            "keys:revoke".to_string(),    // Revoke API keys
            "secure_cloud".to_string(),   // Secure cloud (GPU aggregator) operations
        ]
        .into_iter()
        .chain(sandbox_login_scopes())
        .chain(provider_login_scopes(
            crate::cli::handlers::provider::provider_enabled(),
        ))
        .collect(),
        // Always show the login page. Auth0 keeps its browser session after an
        // Action refuses the user and after `tplr logout`, so without this a
        // new login silently reuses that account: a refused user could never
        // reach the page again, and nobody could switch accounts.
        additional_params: std::collections::HashMap::from([(
            "prompt".to_string(),
            "login".to_string(),
        )]),
    }
}

/// Login scopes for the sandbox beta. Requested only while
/// `TPLR_EXPERIMENTAL_SANDBOX` is set, so ordinary logins are unchanged
/// until the beta ends; a beta user logs in again with the flag set.
fn sandbox_login_scopes() -> Vec<String> {
    if crate::cli::handlers::sandbox::sandbox_enabled() {
        vec!["sandboxes:read".to_string(), "sandboxes:write".to_string()]
    } else {
        Vec::new()
    }
}

/// Login scopes for Bourse providers. The identity provider may not know them
/// yet, and what it does with an unknown scope is not documented, so a login asks
/// for them only while `BASILICA_EXPERIMENTAL_PROVIDER` is set.
fn provider_login_scopes(enabled: bool) -> Vec<String> {
    if enabled {
        vec![
            "bourse_provider:read".to_string(), // Read your Bourse provider records
            "bourse_provider:write".to_string(), // Register nodes and manage the payout address
        ]
    } else {
        Vec::new()
    }
}

/// Cache data structure
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CliCache {
    /// Registration information
    pub registration: Option<RegistrationCache>,
}

/// Registration cache data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistrationCache {
    /// Hotwallet address for credits
    pub hotwallet: String,

    /// Creation timestamp
    pub created_at: chrono::DateTime<chrono::Utc>,

    /// Last update timestamp
    pub last_updated: chrono::DateTime<chrono::Utc>,
}

impl CliConfig {
    /// Load configuration using the common loader pattern
    pub fn load() -> Result<Self, CliError> {
        Ok(loader::load_config::<Self>().wrap_err("Failed to load config")?)
    }

    /// Load configuration from specific file using the common loader pattern
    pub fn load_from_file(path: &Path) -> Result<Self, CliError> {
        Ok(loader::load_from_file::<Self>(path).wrap_err("Failed to load config from file")?)
    }

    /// Save configuration to specific path
    pub async fn save_to_path(&self, path: &Path) -> Result<(), CliError> {
        debug!("Saving configuration to: {}", path.display());

        // Ensure parent directory exists
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| eyre!("Failed to create directory: {}", e))?;
        }

        let content = toml::to_string_pretty(self).wrap_err("Failed to serialize config")?;

        tokio::fs::write(path, content)
            .await
            .map_err(|e| eyre!("Failed to write config file: {}", e))?;

        info!("Configuration saved successfully");
        Ok(())
    }

    /// Get all configuration as key-value pairs
    pub fn to_map(&self) -> HashMap<String, String> {
        let mut map = HashMap::new();

        map.insert("api.base_url".to_string(), self.api.base_url.clone());

        map.insert(
            "ssh.connection_timeout".to_string(),
            self.ssh.connection_timeout.to_string(),
        );
        map.insert("image.name".to_string(), self.image.name.clone());
        if let Some(domain) = &self.sandbox.domain {
            map.insert("sandbox.domain".to_string(), domain.clone());
        }

        map
    }

    /// Get configuration directory (`~/.config/tplr`; a pre-rename
    /// `~/.config/basilica` is moved there on first use, see
    /// [`basilica_sdk::paths::app_dir`]).
    pub fn config_dir() -> Result<PathBuf, CliError> {
        let strategy = choose_base_strategy().map_err(|e| -> crate::error::CliError {
            eyre!("Failed to determine base directories: {}", e).into()
        })?;
        Ok(basilica_sdk::paths::app_dir(&strategy.config_dir()))
    }

    /// Get data directory, where login tokens live (`~/.local/share/tplr`; a
    /// pre-rename `~/.local/share/basilica` is moved there on first use).
    pub fn data_dir() -> Result<PathBuf, CliError> {
        let strategy = choose_base_strategy().map_err(|e| -> crate::error::CliError {
            eyre!("Failed to determine base directories: {}", e).into()
        })?;
        Ok(basilica_sdk::paths::app_dir(&strategy.data_dir()))
    }

    /// Get cache file path
    pub fn cache_path() -> Result<PathBuf, CliError> {
        let config_dir = Self::config_dir()?;
        Ok(config_dir.join("cache.json"))
    }

    /// Get default config file path
    pub fn default_config_path() -> Result<PathBuf, CliError> {
        let config_dir = Self::config_dir()?;
        Ok(config_dir.join("config.toml"))
    }

    /// Check if config file exists at default location
    pub fn config_exists() -> Result<bool, CliError> {
        let path = Self::default_config_path()?;
        Ok(path.exists())
    }
}

impl CliCache {
    /// Load cache from default location
    pub async fn load() -> Result<Self, CliError> {
        let cache_path = CliConfig::cache_path()?;
        Self::load_from_file(&cache_path).await
    }

    /// Load cache from specific path
    pub async fn load_from_file(path: &Path) -> Result<Self, CliError> {
        if !path.exists() {
            return Ok(Self::default());
        }

        let content = tokio::fs::read_to_string(path)
            .await
            .map_err(|e| eyre!("Failed to read cache file: {}", e))?;

        let cache: Self =
            serde_json::from_str(&content).map_err(|e| eyre!("Failed to parse cache: {}", e))?;

        Ok(cache)
    }

    /// Save cache to default location
    pub async fn save(&self) -> Result<(), CliError> {
        let cache_path = CliConfig::cache_path()?;
        self.save_to_path(&cache_path).await
    }

    /// Save cache to specific path
    pub async fn save_to_path(&self, path: &Path) -> Result<(), CliError> {
        // Ensure parent directory exists
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| eyre!("Failed to create directory: {}", e))?;
        }

        let content = serde_json::to_string_pretty(self)
            .map_err(|e| eyre!("Failed to serialize cache: {}", e))?;

        tokio::fs::write(path, content)
            .await
            .map_err(|e| eyre!("Failed to write cache file: {}", e))?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ordinary_login_does_not_depend_on_the_bourse_scopes() {
        let config = create_auth_config_with_port(0);
        assert!(config.scopes.iter().any(|s| s == "rentals:*"));
        assert!(!config.scopes.iter().any(|s| s.contains("bourse")));
        assert!(provider_login_scopes(false).is_empty());
        assert_eq!(
            provider_login_scopes(true),
            ["bourse_provider:read", "bourse_provider:write"]
        );
    }

    #[test]
    fn browser_login_always_asks_for_the_login_page() {
        let port = basilica_common::auth0_callback_ports()[0];
        let mut flow = crate::auth::OAuthFlow::new(create_auth_config_with_port(port));
        let url = url::Url::parse(&flow.build_auth_url().unwrap()).unwrap();
        let prompts: Vec<_> = url
            .query_pairs()
            .filter(|(key, _)| key == "prompt")
            .map(|(_, value)| value.into_owned())
            .collect();
        assert_eq!(prompts, ["login"]);
    }

    #[tokio::test]
    async fn saved_toml_loads_through_the_common_config_loader() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("nested/config.toml");
        let mut config = CliConfig::default();
        config.api.base_url = "https://example.invalid/api".to_string();
        config.api.request_timeout = 123;

        config.save_to_path(&path).await.unwrap();
        let loaded = CliConfig::load_from_file(&path).unwrap();

        assert_eq!(loaded.api.base_url, config.api.base_url);
        assert_eq!(loaded.api.request_timeout, config.api.request_timeout);
        assert_eq!(loaded.ssh.connection_timeout, config.ssh.connection_timeout);
        assert_eq!(loaded.image.name, config.image.name);
    }
}
