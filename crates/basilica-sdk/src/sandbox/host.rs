//! Sandbox id and data-plane host validation (SDK-6).
//!
//! The API returns `host = <id>.<sandbox_domain>`. A client sends its token
//! only to a host that is exactly that name under the sandbox domain the
//! client was configured with, so a wrong or tampered `host` value cannot
//! redirect a credential.

use thiserror::Error;

/// Why a sandbox id, domain or host was refused.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SandboxHostError {
    #[error("invalid sandbox id {0:?}: expected \"sb-\" followed by 16 lowercase hex digits")]
    InvalidId(String),
    #[error("invalid sandbox domain {0:?}: expected a DNS name such as \"sandbox.example.com\"")]
    InvalidDomain(String),
    #[error(
        "refusing to send a sandbox token to {host:?}: expected {expected:?} \
         (sandbox id under the configured sandbox domain)"
    )]
    UntrustedHost { host: String, expected: String },
}

/// Whether `id` has the sandbox id form `sb-` + 16 lowercase hex digits.
pub fn is_valid_sandbox_id(id: &str) -> bool {
    id.strip_prefix("sb-").is_some_and(|hex| {
        hex.len() == 16
            && hex
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

fn is_dns_label(label: &str) -> bool {
    !label.is_empty()
        && label.len() <= 63
        && label
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && !label.starts_with('-')
        && !label.ends_with('-')
}

/// Check and normalize a configured sandbox domain: lowercase, no trailing
/// dot, at least two DNS labels, no scheme, port, path or user info.
pub fn normalize_sandbox_domain(domain: &str) -> Result<String, SandboxHostError> {
    let lowered = domain.trim().trim_end_matches('.').to_ascii_lowercase();
    let labels: Vec<&str> = lowered.split('.').collect();
    if lowered.len() > 253 || labels.len() < 2 || !labels.iter().all(|l| is_dns_label(l)) {
        return Err(SandboxHostError::InvalidDomain(domain.to_string()));
    }
    Ok(lowered)
}

/// Check that `host` is exactly `<sandbox_id>.<sandbox_domain>` and return it
/// in canonical (lowercase) form. `sandbox_domain` must already be
/// normalized with [`normalize_sandbox_domain`].
pub fn validate_sandbox_host(
    host: &str,
    sandbox_id: &str,
    sandbox_domain: &str,
) -> Result<String, SandboxHostError> {
    if !is_valid_sandbox_id(sandbox_id) {
        return Err(SandboxHostError::InvalidId(sandbox_id.to_string()));
    }
    let expected = format!("{sandbox_id}.{sandbox_domain}");
    // Only DNS-name characters: this rejects ports, paths, user info,
    // percent-encoding and whitespace before the comparison.
    let well_formed = host
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.');
    if !well_formed || !host.eq_ignore_ascii_case(&expected) {
        return Err(SandboxHostError::UntrustedHost {
            host: host.to_string(),
            expected,
        });
    }
    Ok(expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: &str = "sb-0123456789abcdef";

    #[test]
    fn sandbox_ids() {
        assert!(is_valid_sandbox_id(ID));
        for bad in [
            "",
            "sb-",
            "sb-0123456789abcde",
            "sb-0123456789abcdef0",
            "sb-0123456789ABCDEF",
            "sx-0123456789abcdef",
            "sb-0123456789abcdeg",
            "sb-0123456789abcde/",
            "../sb-0123456789abcdef",
        ] {
            assert!(!is_valid_sandbox_id(bad), "{bad}");
        }
    }

    #[test]
    fn domains() {
        assert_eq!(
            normalize_sandbox_domain("Sandbox.Example.COM.").unwrap(),
            "sandbox.example.com"
        );
        for bad in [
            "",
            "localhost",
            "https://sandbox.example.com",
            "sandbox.example.com:443",
            "sandbox.example.com/x",
            "user@sandbox.example.com",
            "-a.example.com",
            "a..example.com",
            "a b.example.com",
        ] {
            assert!(normalize_sandbox_domain(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn host_must_be_the_sandbox_under_the_configured_domain() {
        let domain = "sandbox.example.com";
        assert_eq!(
            validate_sandbox_host(&format!("{ID}.{domain}"), ID, domain).unwrap(),
            format!("{ID}.{domain}")
        );
        assert_eq!(
            validate_sandbox_host(&format!("SB-0123456789ABCDEF.{domain}"), ID, domain).unwrap(),
            format!("{ID}.{domain}")
        );
        for bad in [
            format!("{ID}.evil.com"),
            format!("{ID}.sandbox.example.com.evil.com"),
            format!("{ID}.{domain}:8443"),
            format!("{ID}.{domain}/v1/ws"),
            format!("attacker@{ID}.{domain}"),
            format!("sb-1111111111111111.{domain}"),
            format!("x.{ID}.{domain}"),
            domain.to_string(),
            format!("{ID}evil.{domain}"),
        ] {
            assert!(
                matches!(
                    validate_sandbox_host(&bad, ID, domain),
                    Err(SandboxHostError::UntrustedHost { .. })
                ),
                "{bad}"
            );
        }
        assert!(matches!(
            validate_sandbox_host(&format!("bad.{domain}"), "bad", domain),
            Err(SandboxHostError::InvalidId(_))
        ));
    }
}
