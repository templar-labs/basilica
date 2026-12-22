//! Data-plane token format (contract section 6).
//!
//! A sandbox token is a compact JWS (`header.payload.signature`, each part
//! base64url without padding) signed with Ed25519 (`alg: EdDSA`). This module
//! defines only the JSON shapes and constants. Signing and verification live
//! in `basilica-sandbox-types::token`.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// JWS `alg` for every sandbox token. Any other value is rejected.
pub const TOKEN_ALG: &str = "EdDSA";
/// JWS `typ` for every sandbox token. Any other value is rejected.
pub const TOKEN_TYP: &str = "basilica-sandbox+jwt";
/// `iss` of every sandbox token.
pub const TOKEN_ISSUER: &str = "basilica-api";
/// Maximum token lifetime: `exp - iat` must not exceed this.
pub const MAX_TOKEN_TTL_SECONDS: i64 = 900;
/// Clock skew tolerated by verifiers on `nbf` and `exp`.
pub const CLOCK_SKEW_SECONDS: i64 = 30;
/// After `exp`, a connection may finish ops in flight for this long before
/// the server closes it with [`crate::sandbox::wire::CLOSE_TOKEN_EXPIRED`].
pub const EXPIRED_CONNECTION_GRACE_SECONDS: i64 = 60;

/// A permission carried in the `scp` claim.
///
/// The exec-agent enforces scopes per op; see
/// [`crate::sandbox::wire::Op::required_scope`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub enum TokenScope {
    /// `exec`, `stdin`, `signal`, `cancel`.
    #[serde(rename = "exec")]
    Exec,
    /// `read_file`, `stat`, `list_dir`.
    #[serde(rename = "fs:read")]
    FsRead,
    /// `write_file`, `mkdir`, `remove`, `rename`.
    #[serde(rename = "fs:write")]
    FsWrite,
    /// `transfer`.
    #[serde(rename = "transfer")]
    Transfer,
}

impl TokenScope {
    /// Every scope. The create-sandbox convenience token carries all of them.
    pub const ALL: [TokenScope; 4] = [
        TokenScope::Exec,
        TokenScope::FsRead,
        TokenScope::FsWrite,
        TokenScope::Transfer,
    ];

    /// The wire string, as it appears in `scp`.
    pub fn as_str(self) -> &'static str {
        match self {
            TokenScope::Exec => "exec",
            TokenScope::FsRead => "fs:read",
            TokenScope::FsWrite => "fs:write",
            TokenScope::Transfer => "transfer",
        }
    }
}

impl std::fmt::Display for TokenScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The protected JWS header of a sandbox token.
///
/// `kid` names the verification key. With `basilica-signing-keys` custody it
/// is the decimal `KeyVersion` of the signing key (for example `"1"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxTokenHeader {
    pub alg: String,
    pub typ: String,
    pub kid: String,
}

impl SandboxTokenHeader {
    /// The header for a token signed under `kid`.
    pub fn new(kid: impl Into<String>) -> Self {
        Self {
            alg: TOKEN_ALG.to_string(),
            typ: TOKEN_TYP.to_string(),
            kid: kid.into(),
        }
    }
}

/// The claims of a sandbox data-plane token.
///
/// Times are JWT NumericDate: integer seconds since the Unix epoch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxTokenClaims {
    /// Always [`TOKEN_ISSUER`].
    pub iss: String,
    /// The data-plane domain (`sandbox_domain` config value).
    pub aud: String,
    /// The owner user id (unsanitized, as in `spec.ownerUserId`).
    pub sub: String,
    /// The sandbox id (`sb-` + 16 hex).
    pub sbx: String,
    /// Granted scopes.
    pub scp: Vec<TokenScope>,
    /// Token generation; must equal the sandbox's `spec.tokenGeneration`
    /// (checked by the router, not by the exec-agent).
    pub gen: u64,
    pub iat: i64,
    pub nbf: i64,
    pub exp: i64,
    /// Unique token id, for audit lines.
    pub jti: Uuid,
}

impl SandboxTokenClaims {
    /// Whether the token grants `scope`.
    pub fn has_scope(&self, scope: TokenScope) -> bool {
        self.scp.contains(&scope)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scopes_use_their_wire_names() {
        let json = serde_json::to_string(&TokenScope::ALL).unwrap();
        assert_eq!(json, r#"["exec","fs:read","fs:write","transfer"]"#);
        let back: Vec<TokenScope> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, TokenScope::ALL.to_vec());
        for scope in TokenScope::ALL {
            assert_eq!(
                serde_json::to_string(&scope).unwrap(),
                format!("\"{}\"", scope.as_str())
            );
        }
        assert!(serde_json::from_str::<TokenScope>(r#""fs_read""#).is_err());
    }

    #[test]
    fn header_golden() {
        let header = SandboxTokenHeader::new("1");
        let golden = r#"{"alg":"EdDSA","typ":"basilica-sandbox+jwt","kid":"1"}"#;
        assert_eq!(serde_json::to_string(&header).unwrap(), golden);
        assert_eq!(
            serde_json::from_str::<SandboxTokenHeader>(golden).unwrap(),
            header
        );
    }

    #[test]
    fn claims_golden() {
        let claims = SandboxTokenClaims {
            iss: TOKEN_ISSUER.into(),
            aud: "basilica-sandbox.net".into(),
            sub: "auth0|abc123".into(),
            sbx: "sb-0123456789abcdef".into(),
            scp: vec![TokenScope::Exec, TokenScope::FsRead],
            gen: 1,
            iat: 1_700_000_000,
            nbf: 1_700_000_000,
            exp: 1_700_000_900,
            jti: Uuid::parse_str("6f1c2d3e-4b5a-4c6d-8e7f-0a1b2c3d4e5f").unwrap(),
        };
        let golden = concat!(
            r#"{"iss":"basilica-api","aud":"basilica-sandbox.net","sub":"auth0|abc123","#,
            r#""sbx":"sb-0123456789abcdef","scp":["exec","fs:read"],"gen":1,"#,
            r#""iat":1700000000,"nbf":1700000000,"exp":1700000900,"#,
            r#""jti":"6f1c2d3e-4b5a-4c6d-8e7f-0a1b2c3d4e5f"}"#
        );
        assert_eq!(serde_json::to_string(&claims).unwrap(), golden);
        assert_eq!(
            serde_json::from_str::<SandboxTokenClaims>(golden).unwrap(),
            claims
        );
        assert!(claims.has_scope(TokenScope::Exec));
        assert!(!claims.has_scope(TokenScope::Transfer));
    }

    #[test]
    fn claims_require_every_field() {
        let missing_gen = concat!(
            r#"{"iss":"basilica-api","aud":"d","sub":"u","sbx":"sb-0123456789abcdef","#,
            r#""scp":[],"iat":1,"nbf":1,"exp":2,"jti":"6f1c2d3e-4b5a-4c6d-8e7f-0a1b2c3d4e5f"}"#
        );
        assert!(serde_json::from_str::<SandboxTokenClaims>(missing_gen).is_err());
    }
}
