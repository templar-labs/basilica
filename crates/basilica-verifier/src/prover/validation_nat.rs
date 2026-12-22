use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, error, info, warn};
use uuid::Uuid;

use crate::persistence::SimplePersistence;
use crate::ssh::address_policy::AddressPolicy;
use crate::ssh::VerifierSshClient;
use basilica_common::ssh::SshConnectionDetails;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NatProfile {
    pub is_accessible: bool,
    pub test_port: u16,
    pub test_path: String,
    pub container_id: Option<String>,
    pub response_content: Option<String>,
    pub test_timestamp: DateTime<Utc>,
    pub full_json: String,
    pub error_message: Option<String>,
}

/// The probe reads at most this much of the node's response
const MAX_PROBE_BODY_BYTES: usize = 4096;
/// Whole-request timeout for one probe attempt
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Why a probe attempt failed. Fixed reason strings only: nothing the node
/// returned is ever copied into an error, a log field or a stored profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeFailure {
    Client,
    Request,
    Status,
    Body,
    Mismatch,
}

impl ProbeFailure {
    fn as_str(self) -> &'static str {
        match self {
            ProbeFailure::Client => "probe client unavailable",
            ProbeFailure::Request => "request failed",
            ProbeFailure::Status => "unexpected response status",
            ProbeFailure::Body => "response unreadable",
            ProbeFailure::Mismatch => "response mismatch",
        }
    }
}

/// One plain-HTTP probe of the validated IP literal: no redirects, no proxy,
/// a 5 s timeout, and the body read capped at 4 KiB.
async fn probe_http(addr: SocketAddr, path: &str, expected: &str) -> Result<(), ProbeFailure> {
    let client = reqwest::Client::builder()
        .timeout(PROBE_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .build()
        .map_err(|_| ProbeFailure::Client)?;

    let mut response = client
        .get(format!("http://{addr}{path}"))
        .send()
        .await
        .map_err(|_| ProbeFailure::Request)?;

    if response.status() != reqwest::StatusCode::OK {
        return Err(ProbeFailure::Status);
    }

    let mut body: Vec<u8> = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| ProbeFailure::Body)? {
        let room = MAX_PROBE_BODY_BYTES - body.len();
        if chunk.len() >= room {
            body.extend_from_slice(&chunk[..room]);
            break;
        }
        body.extend_from_slice(&chunk);
    }

    let matches = body.len() < MAX_PROBE_BODY_BYTES
        && std::str::from_utf8(&body).is_ok_and(|text| text.trim() == expected);
    if matches {
        Ok(())
    } else {
        Err(ProbeFailure::Mismatch)
    }
}

/// Docker prints a full 64-hex-digit id (or a short prefix); anything else is
/// node output we must not interpolate into later commands.
fn is_container_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_hexdigit())
}

/// Parse the node address for a probe: an IPv4 literal that is globally
/// routable. Hostnames, IPv6 literals and loopback, private, link-local
/// (169.254.169.254 included), CGNAT, multicast and reserved ranges are refused,
/// so the probe cannot be aimed at the verifier's own network.
fn probe_target_ip(host: &str) -> Option<IpAddr> {
    // The same built-in ranges the connect-time check refuses; the configured
    // `ssh.denied_cidrs` were already applied when the credentials for this
    // connection were issued
    AddressPolicy::builtin_only()
        .check(host)
        .ok()
        .map(IpAddr::V4)
}

#[derive(Clone)]
pub struct NatCollector {
    ssh_client: Arc<VerifierSshClient>,
    persistence: Arc<SimplePersistence>,
    max_retries: u32,
}

impl NatCollector {
    pub fn new(ssh_client: Arc<VerifierSshClient>, persistence: Arc<SimplePersistence>) -> Self {
        Self {
            ssh_client,
            persistence,
            max_retries: 3,
        }
    }

    pub async fn collect(
        &self,
        node_id: &str,
        ssh_details: &SshConnectionDetails,
    ) -> Result<NatProfile> {
        info!(node_id = node_id, "[NAT] Starting NAT validation");

        let test_id = Uuid::new_v4().to_string().replace("-", "");
        let test_content = format!("NAT_TEST_{}", test_id);

        debug!(
            node_id = node_id,
            test_id = test_id,
            "[NAT] Generated test parameters"
        );

        // The probe only talks to the IP literal the directory validated
        let node_ip = probe_target_ip(&ssh_details.host).ok_or_else(|| {
            anyhow::anyhow!("nat_failed: node address is not a global IPv4 literal")
        })?;

        let container_name = format!("nat_test_{}", test_id);
        // test_id is a UUID without hyphens and the image is fixed: both are ours
        let start_container_cmd = format!(
            r#"docker run -d --name {container_name} -p 0:8000 --rm python:3-alpine sh -c 'echo "{test_content}" > /tmp/test.txt && cd /tmp && python -m http.server 8000 --bind 0.0.0.0'"#,
        );

        let container_result = self
            .ssh_client
            .execute_command(ssh_details, &start_container_cmd, true)
            .await;

        let container_id = match container_result {
            Ok(output) => {
                let id = output.trim().to_string();
                if !is_container_id(&id) {
                    error!(node_id = node_id, "[NAT] Failed to start container");
                    return Err(anyhow::anyhow!("Failed to start Docker container"));
                }
                info!(
                    node_id = node_id,
                    container_id = id,
                    "[NAT] Container started successfully"
                );
                id
            }
            Err(e) => {
                error!(
                    node_id = node_id,
                    error = %e,
                    "[NAT] Failed to start container"
                );
                return Err(anyhow::anyhow!("Failed to start Docker container"));
            }
        };

        let ready = self
            .wait_for_container_ready(ssh_details, &container_id, node_id)
            .await;

        if !ready {
            self.cleanup_container(ssh_details, &container_name, node_id)
                .await;
            return Err(anyhow::anyhow!(
                "Container failed to become ready within timeout"
            ));
        }

        let get_port_cmd = format!("docker port {container_name} 8000 | cut -d':' -f2");
        let test_port = match self
            .ssh_client
            .execute_command(ssh_details, &get_port_cmd, true)
            .await
        {
            Ok(output) => {
                let port_str = output.trim();
                match port_str.parse::<u16>() {
                    Ok(port) if port != 0 => {
                        info!(
                            node_id = node_id,
                            allocated_port = port,
                            "[NAT] OS allocated port for container"
                        );
                        port
                    }
                    _ => {
                        error!(node_id = node_id, "[NAT] Failed to parse allocated port");
                        self.cleanup_container(ssh_details, &container_name, node_id)
                            .await;
                        return Err(anyhow::anyhow!("Failed to parse allocated port"));
                    }
                }
            }
            Err(e) => {
                error!(
                    node_id = node_id,
                    error = %e,
                    "[NAT] Failed to get allocated port from Docker"
                );
                self.cleanup_container(ssh_details, &container_name, node_id)
                    .await;
                return Err(anyhow::anyhow!("Failed to get allocated port"));
            }
        };

        let probe_addr = SocketAddr::new(node_ip, test_port);
        let mut is_accessible = false;
        let mut last_error: Option<ProbeFailure> = None;
        let mut response_content = None;

        for attempt in 0..self.max_retries {
            if attempt > 0 {
                let delay = Duration::from_secs(1 << attempt);
                debug!(
                    node_id = node_id,
                    attempt = attempt + 1,
                    delay_secs = delay.as_secs(),
                    "[NAT] Retrying after delay"
                );
                tokio::time::sleep(delay).await;
            }

            debug!(
                node_id = node_id,
                addr = %probe_addr,
                attempt = attempt + 1,
                "[NAT] Testing HTTP connectivity"
            );

            match probe_http(probe_addr, "/test.txt", &test_content).await {
                Ok(()) => {
                    is_accessible = true;
                    response_content = Some(test_content.clone());
                    info!(
                        node_id = node_id,
                        attempt = attempt + 1,
                        "[NAT] Connectivity test successful"
                    );
                    break;
                }
                Err(failure) => {
                    last_error = Some(failure);
                    debug!(
                        node_id = node_id,
                        reason = failure.as_str(),
                        "[NAT] HTTP probe failed"
                    );
                }
            }
        }

        self.cleanup_container(ssh_details, &container_name, node_id)
            .await;

        if is_accessible {
            info!(
                node_id = node_id,
                port = test_port,
                "[NAT] NAT validation successful - node is accessible"
            );

            Ok(NatProfile {
                is_accessible: true,
                test_port,
                test_path: "/test.txt".to_string(),
                container_id: Some(container_id.clone()),
                response_content,
                test_timestamp: Utc::now(),
                full_json: serde_json::json!({
                    "test_id": test_id,
                    "test_port": test_port,
                    "test_content": test_content,
                    "is_accessible": true,
                    "container_id": container_id,
                })
                .to_string(),
                error_message: None,
            })
        } else {
            let reason = last_error.map_or("no attempt made", ProbeFailure::as_str);
            error!(
                node_id = node_id,
                reason = reason,
                "[NAT] NAT validation failed"
            );

            Err(anyhow::anyhow!(
                "nat_failed: node not accessible ({reason})"
            ))
        }
    }

    async fn wait_for_container_ready(
        &self,
        ssh_details: &SshConnectionDetails,
        container_id: &str,
        node_id: &str,
    ) -> bool {
        for attempt in 0..20 {
            tokio::time::sleep(Duration::from_millis(500)).await;

            let check_cmd = format!(
                "docker inspect --format='{{{{.State.Running}}}}' {} 2>/dev/null",
                container_id
            );

            match self
                .ssh_client
                .execute_command(ssh_details, &check_cmd, true)
                .await
            {
                Ok(output) => {
                    if output.trim() == "true" {
                        debug!(
                            node_id = node_id,
                            attempt = attempt + 1,
                            "[NAT] Container is running"
                        );

                        tokio::time::sleep(Duration::from_millis(500)).await;
                        return true;
                    }
                }
                Err(e) => {
                    debug!(
                        node_id = node_id,
                        error = %e,
                        "[NAT] Failed to check container status"
                    );
                }
            }
        }

        warn!(
            node_id = node_id,
            "[NAT] Container failed to become ready within timeout"
        );
        false
    }

    async fn cleanup_container(
        &self,
        ssh_details: &SshConnectionDetails,
        container_name: &str,
        node_id: &str,
    ) {
        // container_name is nat_test_<hex>, built by collect()
        let cleanup_cmd = format!("docker rm -f {container_name} 2>/dev/null || true");

        if let Err(e) = self
            .ssh_client
            .execute_command(ssh_details, &cleanup_cmd, false)
            .await
        {
            debug!(
                node_id = node_id,
                error = %e,
                "[NAT] Failed to cleanup container"
            );
        }
    }

    pub async fn store(
        &self,
        bourse_provider_id: &str,
        node_id: &str,
        profile: &NatProfile,
    ) -> Result<()> {
        debug!(
            bourse_provider_id = %bourse_provider_id,
            node_id = node_id,
            "[NAT] Storing NAT profile"
        );

        self.persistence
            .store_node_nat_profile(node_id, profile)
            .await
            .context("Failed to store NAT profile")?;

        Ok(())
    }

    pub async fn collect_and_store(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
        ssh_details: &SshConnectionDetails,
    ) -> Result<NatProfile> {
        let profile = self.collect(node_id, ssh_details).await?;
        self.store(bourse_provider_id, node_id, &profile).await?;
        Ok(profile)
    }

    pub async fn collect_with_fallback(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
        ssh_details: &SshConnectionDetails,
    ) -> Option<NatProfile> {
        match self
            .collect_and_store(node_id, bourse_provider_id, ssh_details)
            .await
        {
            Ok(profile) => {
                info!(
                    bourse_provider_id = %bourse_provider_id,
                    node_id = node_id,
                    is_accessible = profile.is_accessible,
                    "[NAT] NAT validation completed successfully"
                );
                Some(profile)
            }
            Err(e) => {
                error!(
                    bourse_provider_id = %bourse_provider_id,
                    node_id = node_id,
                    error = %e,
                    "[NAT] NAT validation failed: {}",
                    e
                );
                None
            }
        }
    }

    pub async fn retrieve(&self, node_id: &str) -> Result<Option<NatProfile>> {
        self.persistence
            .get_node_nat_profile(node_id)
            .await
            .context("Failed to retrieve NAT profile")
    }
}

#[cfg(test)]
mod tests {
    use super::probe_target_ip;

    #[test]
    fn probe_target_accepts_only_global_ipv4_literals() {
        assert!(probe_target_ip("8.8.8.8").is_some());
        assert!(probe_target_ip("203.0.114.7").is_some());
        for bad in [
            "example.com",
            "localhost",
            "",
            "::1",
            "2001:4860:4860::8888",
            "[2001:4860:4860::8888]",
            "169.254.169.254",
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "255.255.255.255",
            "8.8.8.8:80",
            "8.8.8.8/32",
        ] {
            assert!(probe_target_ip(bad).is_none(), "{bad:?}");
        }
    }

    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    const EXPECTED: &str = "NAT_TEST_0123456789abcdef";

    /// Serve `response` to every connection on 127.0.0.1; returns the address
    /// and a counter of accepted connections.
    async fn serve(response: Vec<u8>) -> (SocketAddr, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let counter = hits.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                counter.fetch_add(1, Ordering::SeqCst);
                let response = response.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let mut seen = Vec::new();
                    while !seen.windows(4).any(|w| w == b"\r\n\r\n") {
                        match stream.read(&mut buf).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => seen.extend_from_slice(&buf[..n]),
                        }
                    }
                    let _ = stream.write_all(&response).await;
                    let _ = stream.shutdown().await;
                });
            }
        });
        (addr, hits)
    }

    fn ok_response(body: &[u8]) -> Vec<u8> {
        let mut out = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        out.extend_from_slice(body);
        out
    }

    fn redirect_response(location: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
        .into_bytes()
    }

    #[tokio::test]
    async fn probe_accepts_the_expected_body() {
        let (addr, _) = serve(ok_response(format!("{EXPECTED}\n").as_bytes())).await;
        assert_eq!(probe_http(addr, "/test.txt", EXPECTED).await, Ok(()));
    }

    #[tokio::test]
    async fn probe_rejects_a_different_body_without_echoing_it() {
        let (addr, _) = serve(ok_response(b"secret node output")).await;
        let failure = probe_http(addr, "/test.txt", EXPECTED).await.unwrap_err();
        assert_eq!(failure, ProbeFailure::Mismatch);
        assert!(!failure.as_str().contains("secret"));
    }

    #[tokio::test]
    async fn probe_does_not_follow_a_redirect_to_the_metadata_address() {
        let (addr, hits) = serve(redirect_response(
            "http://169.254.169.254/latest/meta-data/",
        ))
        .await;
        let failure = probe_http(addr, "/test.txt", EXPECTED).await.unwrap_err();
        assert_eq!(failure, ProbeFailure::Status);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn probe_does_not_follow_a_redirect_to_a_server_with_the_right_answer() {
        // If redirects were followed this would succeed
        let (target, target_hits) = serve(ok_response(EXPECTED.as_bytes())).await;
        let (addr, _) = serve(redirect_response(&format!("http://{target}/test.txt"))).await;
        let failure = probe_http(addr, "/test.txt", EXPECTED).await.unwrap_err();
        assert_eq!(failure, ProbeFailure::Status);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(target_hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn probe_reads_at_most_4_kib() {
        // The expected text followed by padding: a full read would trim to a match
        let mut body = EXPECTED.as_bytes().to_vec();
        body.extend(std::iter::repeat_n(b' ', MAX_PROBE_BODY_BYTES + 1000));
        let (addr, _) = serve(ok_response(&body)).await;
        assert_eq!(
            probe_http(addr, "/test.txt", EXPECTED).await,
            Err(ProbeFailure::Mismatch)
        );

        // A huge body is cut off rather than buffered
        let (addr, _) = serve(ok_response(&vec![b'a'; 4 * 1024 * 1024])).await;
        assert_eq!(
            probe_http(addr, "/test.txt", EXPECTED).await,
            Err(ProbeFailure::Mismatch)
        );
    }

    #[tokio::test]
    async fn probe_rejects_non_200_with_the_right_body() {
        let mut response =
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 25\r\nConnection: close\r\n\r\n".to_vec();
        response.extend_from_slice(EXPECTED.as_bytes());
        let (addr, _) = serve(response).await;
        assert_eq!(
            probe_http(addr, "/test.txt", EXPECTED).await,
            Err(ProbeFailure::Status)
        );
    }

    #[tokio::test]
    async fn probe_failure_to_connect_is_a_request_failure() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        assert_eq!(
            probe_http(addr, "/test.txt", EXPECTED).await,
            Err(ProbeFailure::Request)
        );
    }

    #[test]
    fn container_ids_are_hex_only() {
        assert!(is_container_id(&"a1".repeat(32)));
        assert!(!is_container_id(""));
        assert!(!is_container_id(&"a".repeat(65)));
        for bad in [
            "abc def",
            "abc;id",
            "$(id)",
            "abc\nrm",
            "nat_test_x",
            "Error: x",
        ] {
            assert!(!is_container_id(bad), "{bad:?}");
        }
    }
}
