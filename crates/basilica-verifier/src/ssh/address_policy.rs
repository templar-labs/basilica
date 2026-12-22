//! Connect-time check of a node's address.
//!
//! The API refuses non-routable, internal and denied addresses at registration;
//! the verifier re-runs the check before every connection, so a row that
//! predates a newly denied range, or one the directory should never have
//! delivered, is never contacted. Only IPv4 literals are connectable (D10).

use crate::config::SshCertificateConfig;
use ipnet::Ipv4Net;
use std::net::Ipv4Addr;
use std::path::Path;

/// Why an address may not be contacted
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AddressDenied {
    #[error("{0} is not an IPv4 address literal")]
    NotAnIpv4Literal(String),
    #[error("{0} is in a non-routable or internal range")]
    Internal(Ipv4Addr),
    #[error("{0} is in the denied range {1}")]
    DeniedRange(Ipv4Addr, Ipv4Net),
}

/// Built-in and configured address ranges a node may never be in
#[derive(Debug, Clone)]
pub struct AddressPolicy {
    denied: Vec<Ipv4Net>,
}

impl AddressPolicy {
    /// Policy from `ssh.denied_cidrs` and `ssh.vendor_cidrs_file`.
    ///
    /// The built-in ranges always apply; `allow_any_source_address` only drops
    /// the certificate's `source-address`. Vendor ranges are read here, at startup: updating
    /// `vendor_cidrs_file` takes effect at the next restart. IPv6 ranges in the
    /// configuration are ignored: no IPv6 address is ever connectable.
    pub fn from_config(config: &SshCertificateConfig) -> anyhow::Result<Self> {
        let mut denied = Vec::new();
        for cidr in &config.denied_cidrs {
            if let Some(net) = parse_ipv4_net(cidr)? {
                denied.push(net);
            }
        }
        if let Some(path) = &config.vendor_cidrs_file {
            denied.extend(read_vendor_cidrs(path)?);
        }
        Ok(Self { denied })
    }

    /// A policy with only the built-in ranges
    pub fn builtin_only() -> Self {
        Self { denied: Vec::new() }
    }

    /// Check the address a connection would be made to
    pub fn check(&self, host: &str) -> Result<Ipv4Addr, AddressDenied> {
        let ip: Ipv4Addr = host
            .parse()
            .map_err(|_| AddressDenied::NotAnIpv4Literal(host.to_string()))?;
        if is_builtin_denied(ip) {
            return Err(AddressDenied::Internal(ip));
        }
        if let Some(net) = self.denied.iter().find(|net| net.contains(&ip)) {
            return Err(AddressDenied::DeniedRange(ip, *net));
        }
        Ok(ip)
    }
}

fn parse_ipv4_net(text: &str) -> anyhow::Result<Option<Ipv4Net>> {
    let text = text.trim();
    if let Ok(net) = text.parse::<Ipv4Net>() {
        return Ok(Some(net));
    }
    if let Ok(ip) = text.parse::<Ipv4Addr>() {
        return Ok(Some(Ipv4Net::from(ip)));
    }
    if text.parse::<ipnet::Ipv6Net>().is_ok() || text.parse::<std::net::Ipv6Addr>().is_ok() {
        return Ok(None);
    }
    anyhow::bail!("{text} is not a CIDR range")
}

/// One CIDR per line; blank lines and `#` comments are skipped
fn read_vendor_cidrs(path: &Path) -> anyhow::Result<Vec<Ipv4Net>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("read vendor CIDR file {}: {e}", path.display()))?;
    let mut nets = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if let Some(net) = parse_ipv4_net(line)
            .map_err(|e| anyhow::anyhow!("vendor CIDR file {}: {e}", path.display()))?
        {
            nets.push(net);
        }
    }
    Ok(nets)
}

/// Loopback, private, link-local (which includes the metadata address),
/// carrier-grade NAT, unspecified, multicast, reserved, broadcast, the IETF
/// protocol block (192.0.0.0/24), benchmarking (198.18.0.0/15) and the three
/// documentation ranges. This is the list the API applies at registration.
fn is_builtin_denied(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_broadcast()
        || a == 0
        || (a == 100 && (64..=127).contains(&b))
        || (a == 192 && b == 0 && (c == 0 || c == 2))
        || (a == 192 && b == 88 && c == 99)
        || (a == 198 && (b == 18 || b == 19))
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113)
        || a >= 240
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(denied: &[&str]) -> AddressPolicy {
        AddressPolicy::from_config(&SshCertificateConfig {
            denied_cidrs: denied.iter().map(|s| s.to_string()).collect(),
            ..SshCertificateConfig::default()
        })
        .unwrap()
    }

    #[test]
    fn internal_addresses_are_refused_before_a_connection() {
        let policy = policy(&[]);
        for internal in [
            "127.0.0.1",
            "192.88.99.1",
            "10.1.2.3",
            "172.16.0.9",
            "172.31.255.255",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "255.255.255.255",
            "240.0.0.1",
            "198.18.0.1",
            "198.19.255.254",
            "198.51.100.7",
            "203.0.113.9",
            "192.0.2.1",
            "192.0.0.8",
        ] {
            assert!(
                matches!(policy.check(internal), Err(AddressDenied::Internal(_))),
                "{internal} allowed"
            );
        }
        for public in [
            "8.8.8.8",
            "93.184.216.34",
            "172.32.0.1",
            "198.17.255.255",
            "198.20.0.1",
            "198.51.101.1",
            "192.0.1.1",
        ] {
            assert!(policy.check(public).is_ok(), "{public} refused");
        }
    }

    #[test]
    fn names_and_ipv6_are_never_connectable() {
        let policy = policy(&[]);
        for host in [
            "gpu.example.com",
            "localhost",
            "::1",
            "2001:db8::1",
            "::ffff:8.8.8.8",
            "8.8.8",
            "8.8.8.8:22",
            "",
        ] {
            assert!(
                matches!(policy.check(host), Err(AddressDenied::NotAnIpv4Literal(_))),
                "{host:?} accepted"
            );
        }
    }

    #[test]
    fn configured_and_vendor_ranges_are_denied() {
        let dir = tempfile::tempdir().unwrap();
        let vendor = dir.path().join("vendor.txt");
        std::fs::write(
            &vendor,
            "# cloud ranges\n\n44.0.0.0/15  # a cloud range\n2001:db8::/32\n34.0.0.1\n",
        )
        .unwrap();
        let policy = AddressPolicy::from_config(&SshCertificateConfig {
            denied_cidrs: vec!["93.184.217.0/24".into(), " 2001:db8::/32 ".into()],
            vendor_cidrs_file: Some(vendor),
            ..SshCertificateConfig::default()
        })
        .unwrap();
        assert!(matches!(
            policy.check("93.184.217.77"),
            Err(AddressDenied::DeniedRange(..))
        ));
        assert!(matches!(
            policy.check("44.1.4.4"),
            Err(AddressDenied::DeniedRange(..))
        ));
        assert!(matches!(
            policy.check("34.0.0.1"),
            Err(AddressDenied::DeniedRange(..))
        ));
        assert!(policy.check("93.184.216.7").is_ok());
    }

    #[test]
    fn dropping_the_source_address_does_not_lift_the_internal_ranges() {
        let policy = AddressPolicy::from_config(&SshCertificateConfig {
            allow_any_source_address: true,
            ..SshCertificateConfig::default()
        })
        .unwrap();
        for internal in ["127.0.0.1", "10.0.0.5", "169.254.169.254"] {
            assert!(policy.check(internal).is_err(), "{internal} allowed");
        }
    }

    #[test]
    fn a_bad_vendor_file_is_an_error_not_an_open_door() {
        let dir = tempfile::tempdir().unwrap();
        let bad = dir.path().join("bad.txt");
        std::fs::write(&bad, "not-a-range\n").unwrap();
        assert!(AddressPolicy::from_config(&SshCertificateConfig {
            vendor_cidrs_file: Some(bad),
            ..SshCertificateConfig::default()
        })
        .is_err());
        assert!(AddressPolicy::from_config(&SshCertificateConfig {
            vendor_cidrs_file: Some(dir.path().join("missing.txt")),
            ..SshCertificateConfig::default()
        })
        .is_err());
    }
}
