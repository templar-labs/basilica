//! Redacting holders for sandbox data-plane tokens (SDK-5).

use std::fmt;

use chrono::{DateTime, Utc};
use serde::Deserialize;
use zeroize::Zeroizing;

use super::SandboxResponse;

/// A sandbox data-plane token (compact JWS, contract section 6).
///
/// The value is zeroized on drop. `Debug` prints `<redacted>`, and there is
/// no `Display` or `Serialize`: reading the token takes an explicit
/// [`expose_secret`](Self::expose_secret) call.
#[derive(Clone)]
pub struct SandboxToken {
    value: Zeroizing<String>,
    expires_at: DateTime<Utc>,
}

impl SandboxToken {
    pub fn new(value: String, expires_at: DateTime<Utc>) -> Self {
        Self {
            value: Zeroizing::new(value),
            expires_at,
        }
    }

    /// The token itself. Send it only to the sandbox host, never log it.
    pub fn expose_secret(&self) -> &str {
        &self.value
    }

    pub fn expires_at(&self) -> DateTime<Utc> {
        self.expires_at
    }

    /// Whether the token expires within `margin` of now (or already has).
    pub fn expires_within(&self, margin: std::time::Duration) -> bool {
        let margin = chrono::Duration::from_std(margin).unwrap_or(chrono::Duration::MAX);
        Utc::now() + margin >= self.expires_at
    }
}

impl fmt::Debug for SandboxToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SandboxToken")
            .field("value", &"<redacted>")
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

/// A token and the host it is for: the answer of
/// `POST /v1/sandboxes/{id}/token`.
#[derive(Clone, Debug)]
pub struct TokenGrant {
    pub token: SandboxToken,
    /// `<id>.<sandbox_domain>`, as the API reported it. The session checks it
    /// against its configured domain before connecting.
    pub host: String,
}

/// The answer of `POST /v1/sandboxes`: the sandbox and a convenience token
/// carrying every scope.
#[derive(Clone, Debug)]
pub struct CreatedSandbox {
    pub sandbox: SandboxResponse,
    pub token: SandboxToken,
}

impl CreatedSandbox {
    /// The create token as a [`TokenGrant`] for this sandbox's host.
    pub fn grant(&self) -> TokenGrant {
        TokenGrant {
            token: self.token.clone(),
            host: self.sandbox.host.clone(),
        }
    }
}

/// `CreateSandboxResponse` read straight into a redacting holder, so the
/// token never sits in a `Debug`-printable struct.
#[derive(Deserialize)]
pub(crate) struct CreatedSandboxWire {
    #[serde(flatten)]
    sandbox: SandboxResponse,
    token: String,
    token_expires_at: DateTime<Utc>,
}

impl From<CreatedSandboxWire> for CreatedSandbox {
    fn from(wire: CreatedSandboxWire) -> Self {
        Self {
            sandbox: wire.sandbox,
            token: SandboxToken::new(wire.token, wire.token_expires_at),
        }
    }
}

/// `CreateTokenResponse`, read the same way.
#[derive(Deserialize)]
pub(crate) struct TokenGrantWire {
    token: String,
    expires_at: DateTime<Utc>,
    host: String,
}

impl From<TokenGrantWire> for TokenGrant {
    fn from(wire: TokenGrantWire) -> Self {
        Self {
            token: SandboxToken::new(wire.token, wire.expires_at),
            host: wire.host,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use basilica_protocol::sandbox::rest::{CreateSandboxResponse, CreateTokenResponse};
    use basilica_protocol::sandbox::{SandboxNetwork, SandboxProfile};

    const SECRET: &str = "eyJhbGciOiJFZERTQSJ9.c2VjcmV0LWNsYWltcw.c2lnbmF0dXJl";

    fn sandbox() -> SandboxResponse {
        SandboxResponse {
            id: "sb-0123456789abcdef".into(),
            profile: SandboxProfile::Agent,
            phase: super::super::SandboxPhase::Running,
            image: "ghcr.io/x/sandbox-python@sha256:00".into(),
            cpu: "2".into(),
            memory: "4Gi".into(),
            ephemeral_storage: "10Gi".into(),
            network: SandboxNetwork::None,
            ttl_seconds: 1800,
            idle_timeout_seconds: Some(600),
            job_id: None,
            host: "sb-0123456789abcdef.sandbox.example.com".into(),
            created_at: "2026-11-06T10:00:00Z".parse().unwrap(),
            started_at: None,
            expires_at: "2026-11-06T10:30:00Z".parse().unwrap(),
            reason: None,
            message: None,
        }
    }

    #[test]
    fn debug_never_prints_the_token() {
        let token = SandboxToken::new(SECRET.into(), Utc::now());
        let grant = TokenGrant {
            token: token.clone(),
            host: "h".into(),
        };
        let created = CreatedSandbox {
            sandbox: sandbox(),
            token,
        };
        for printed in [
            format!("{:?}", grant.token),
            format!("{grant:?}"),
            format!("{grant:#?}"),
            format!("{created:?}"),
        ] {
            assert!(!printed.contains(SECRET), "{printed}");
            assert!(printed.contains("<redacted>"), "{printed}");
        }
        assert_eq!(grant.token.expose_secret(), SECRET);
    }

    #[test]
    fn reads_the_protocol_create_response() {
        let wire = CreateSandboxResponse {
            sandbox: sandbox(),
            token: SECRET.into(),
            token_expires_at: "2026-11-06T10:15:00Z".parse().unwrap(),
        };
        let json = serde_json::to_string(&wire).unwrap();
        let created: CreatedSandbox = serde_json::from_str::<CreatedSandboxWire>(&json)
            .unwrap()
            .into();
        assert_eq!(created.sandbox, wire.sandbox);
        assert_eq!(created.token.expose_secret(), SECRET);
        assert_eq!(created.token.expires_at(), wire.token_expires_at);
        assert_eq!(created.grant().host, wire.sandbox.host);
    }

    #[test]
    fn reads_the_protocol_token_response() {
        let wire = CreateTokenResponse {
            token: SECRET.into(),
            expires_at: "2026-11-06T10:15:00Z".parse().unwrap(),
            host: "sb-0123456789abcdef.sandbox.example.com".into(),
        };
        let json = serde_json::to_string(&wire).unwrap();
        let grant: TokenGrant = serde_json::from_str::<TokenGrantWire>(&json)
            .unwrap()
            .into();
        assert_eq!(grant.token.expose_secret(), SECRET);
        assert_eq!(grant.host, wire.host);
    }

    #[test]
    fn expiry_margin() {
        let soon = SandboxToken::new("t".into(), Utc::now() + chrono::Duration::seconds(30));
        assert!(soon.expires_within(std::time::Duration::from_secs(60)));
        assert!(!soon.expires_within(std::time::Duration::from_secs(5)));
    }
}
