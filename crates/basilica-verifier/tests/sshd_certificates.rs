//! The verifier's node certificates against a real `sshd`.
//!
//! Opt in with `BASILICA_SSHD_TESTS=1` on a host with `sshd`, `ssh` and
//! `ssh-keygen` (the test runs an unprivileged `sshd` on a loopback port as the
//! current user and never touches the system's SSH configuration). Without the
//! variable every test returns at once, so the default test run needs neither
//! sshd nor open ports.
//!
//! The `authorized_keys` line is the setup line a provider installs, built by the
//! verifier's own `ssh::ca_rotation::setup_line` (the private end-to-end suite
//! checks that the API produces exactly the same line). The tests
//! show a certificate-only login and the `ssh -L` tunnel Veritas uses working
//! for the right principal and source address, and both a login and the tunnel
//! failing for another node's principal, after expiry, from another address and
//! after a host-key change (the impostor sshd is dialed); with no installed line
//! only the login is checked. The Veritas executor itself needs a CUDA host and is
//! exercised by the `veritas-cuda` lane, not here.

use basilica_common::bourse::{DirectoryNode, NodeLifecycle, ProviderStatus};
use basilica_common::identity::{BourseProviderId, NodeId};
use basilica_common::ssh::{SshConnectionConfig, StandardSshClient};
use basilica_verifier::config::SshCertificateConfig;
use basilica_verifier::directory::claim_probe::{claim_probe_argv, CLAIM_PROBE_COMMAND};
use basilica_verifier::directory::DirectorySnapshot;
use basilica_verifier::persistence::SimplePersistence;
use basilica_verifier::ssh::{
    ca_rotation, init_ca_key, CredentialPurpose, NodeSshCredentials, NodeSshTarget,
};
use chrono::Utc;
use ssh_key::PublicKey;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Public addresses the verifier's connect-time check accepts. The nodes below
/// are really reached at 127.0.0.1: `HostKeyAlias` pins the host key to the
/// node's alias, so the address in the directory never has to be the one dialed.
const NODE_A_IP: &str = "93.184.216.20";
const NODE_B_IP: &str = "93.184.216.21";

fn enabled() -> bool {
    let on = std::env::var("BASILICA_SSHD_TESTS")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true"));
    if !on {
        eprintln!("BASILICA_SSHD_TESTS is not 1 or true; skipping the sshd certificate tests");
        return false;
    }
    true
}

fn find(binary: &str) -> PathBuf {
    for dir in [
        "/usr/sbin",
        "/usr/local/sbin",
        "/usr/bin",
        "/usr/local/bin",
        "/opt/homebrew/sbin",
    ] {
        let candidate = Path::new(dir).join(binary);
        if candidate.exists() {
            return candidate;
        }
    }
    PathBuf::from(binary)
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn current_user() -> String {
    let output = Command::new("id").arg("-un").output().expect("id -un");
    String::from_utf8(output.stdout).unwrap().trim().to_string()
}

/// The setup line of the Bourse for one node, from the verifier's own
/// definition of it (the one the CA-rotation command appends)
fn setup_line(node_id: NodeId, ca: &PublicKey) -> String {
    ca_rotation::setup_line(ca, node_id).expect("the setup line")
}

struct Sshd {
    child: Child,
    port: u16,
    dir: tempfile::TempDir,
    host_public: String,
}

impl Drop for Sshd {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Sshd {
    fn authorized_keys(&self) -> PathBuf {
        self.dir.path().join("authorized_keys")
    }

    fn install(&self, lines: &[String]) {
        std::fs::write(self.authorized_keys(), lines.join("\n") + "\n").unwrap();
    }

    fn start(lines: &[String]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let host_key = dir.path().join("ssh_host_ed25519_key");
        let status = Command::new(find("ssh-keygen"))
            .args(["-q", "-t", "ed25519", "-N", "", "-f"])
            .arg(&host_key)
            .status()
            .expect("ssh-keygen");
        assert!(status.success());
        let host_public = std::fs::read_to_string(host_key.with_extension("pub"))
            .unwrap()
            .trim()
            .to_string();
        let port = free_port();
        let config = dir.path().join("sshd_config");
        let log_path = dir.path().join("sshd.log");
        let base_config = format!(
            "Port {port}\nListenAddress 127.0.0.1\nHostKey {host_key}\nPidFile {pid}\n\
             AuthorizedKeysFile {authorized}\nPasswordAuthentication no\n\
             KbdInteractiveAuthentication no\nPubkeyAuthentication yes\nUsePAM no\n\
             StrictModes no\nAllowUsers {user}\nAllowTcpForwarding yes\nLogLevel VERBOSE\n",
            host_key = host_key.display(),
            pid = dir.path().join("sshd.pid").display(),
            authorized = dir.path().join("authorized_keys").display(),
            user = current_user(),
        );
        // OpenSSH 9.8 and later penalise a source after failed logins, which would
        // drop this test's next connection; older versions do not know the option
        let mut child = None;
        for extra in ["PerSourcePenalties no\n", ""] {
            std::fs::write(&config, format!("{base_config}{extra}")).unwrap();
            let log = std::fs::File::create(&log_path).unwrap();
            let mut attempt = Command::new(find("sshd"))
                .args(["-D", "-e", "-f"])
                .arg(&config)
                .stdout(Stdio::null())
                .stderr(log)
                .spawn()
                .expect("start sshd");
            std::thread::sleep(Duration::from_millis(500));
            if attempt.try_wait().unwrap().is_none() {
                child = Some(attempt);
                break;
            }
        }
        let sshd = Self {
            child: child.unwrap_or_else(|| {
                panic!(
                    "sshd did not start: {}",
                    std::fs::read_to_string(&log_path).unwrap_or_default()
                )
            }),
            port,
            dir,
            host_public,
        };
        sshd.install(lines);

        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                return sshd;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        panic!(
            "sshd did not listen: {}",
            std::fs::read_to_string(&log_path).unwrap_or_default()
        );
    }
}

struct Verifier {
    dir: tempfile::TempDir,
    persistence: Arc<SimplePersistence>,
    ca: PublicKey,
    ca_key_file: PathBuf,
}

impl Verifier {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let ca_key_file = dir.path().join("node_user_ca");
        let ca = PublicKey::from_openssh(&init_ca_key(&ca_key_file).unwrap()).unwrap();
        let persistence = Arc::new(
            SimplePersistence::new(dir.path().join("verifier.db").to_str().unwrap())
                .await
                .unwrap(),
        );
        persistence.run_migrations().await.unwrap();
        Self {
            dir,
            persistence,
            ca,
            ca_key_file,
        }
    }

    /// Node credentials with a given certificate lifetime and source address
    fn credentials(&self, ttl_secs: u64, source: &str) -> Arc<NodeSshCredentials> {
        let config = SshCertificateConfig {
            ssh_user_ca_key_file: Some(self.ca_key_file.clone()),
            ssh_cert_ttl_secs: ttl_secs,
            cert_source_addresses: vec![source.to_string()],
            known_hosts_file: self.dir.path().join("known_hosts"),
            ..SshCertificateConfig::default()
        };
        Arc::new(
            NodeSshCredentials::new(
                config,
                self.dir.path().to_path_buf(),
                self.persistence.clone(),
            )
            .unwrap(),
        )
    }

    fn node(node_id: NodeId, ip: &str, host_key: &str) -> DirectoryNode {
        DirectoryNode {
            node_id,
            bourse_provider_id: BourseProviderId::new("auth0|sshd-test").unwrap(),
            provider_status: ProviderStatus::Active,
            lifecycle: NodeLifecycle::Active,
            ssh_ip: ip.to_string(),
            ssh_port: 22,
            ssh_user: current_user(),
            host_key_lines: vec![host_key.to_string()],
            price_per_gpu_hour_cents: 150,
            provider_created_at: Utc::now(),
            probe_requested_at: None,
        }
    }

    async fn deliver(&self, generation: u64, nodes: Vec<DirectoryNode>) {
        self.persistence
            .apply_directory_snapshot(
                &DirectorySnapshot {
                    generation,
                    nodes,
                    claim_candidates: vec![],
                },
                Utc::now(),
            )
            .await
            .unwrap();
    }
}

/// The pinned client the verifier builds for a node (what
/// `NodeSshCredentials::pinned_client` returns), so the options below are the
/// production ones and not a copy of them
fn pinned_client(known_hosts: &Path) -> StandardSshClient {
    StandardSshClient::with_pinned_host_keys(
        SshConnectionConfig::default(),
        known_hosts.to_path_buf(),
    )
}

/// The `ssh` invocation of a verifier connection: the pinned options of D3 from
/// the production builder, dialing `127.0.0.1:<sshd port>` while the host key is
/// pinned to the node's alias
fn ssh(target: &NodeSshTarget, port: u16, known_hosts: &Path) -> Command {
    ssh_with(target, port, known_hosts, true)
}

/// As [`ssh`]; `with_certificate = false` offers the node's key alone
fn ssh_with(
    target: &NodeSshTarget,
    port: u16,
    known_hosts: &Path,
    with_certificate: bool,
) -> Command {
    let options = pinned_client(known_hosts)
        .connection_args(&target.connection_details(Duration::from_secs(10)), true)
        .expect("the pinned options");
    let mut command = Command::new(find("ssh"));
    command.args(["-F", "/dev/null", "-T", "-n"]);
    for option in options {
        if option.starts_with("CertificateFile=") && !with_certificate {
            command.args(["-o", "CertificateFile=none"]);
        } else {
            command.arg("-o").arg(option);
        }
    }
    command
        .args(["-o", "PreferredAuthentications=publickey"])
        .args(["-o", "PasswordAuthentication=no"])
        .arg("-i")
        .arg(&target.key_path)
        .arg("-p")
        .arg(port.to_string())
        .arg(format!("{}@127.0.0.1", target.username));
    command
}

/// The claim probe's own invocation (`claim_probe_argv`) aimed at the test
/// sshd: only the dialed address and port are replaced, the command is kept
fn claim_probe(target: &NodeSshTarget, port: u16, known_hosts: &Path) -> Command {
    let mut argv = claim_probe_argv(target, known_hosts).expect("the claim probe argv");
    assert_eq!(argv.pop().as_deref(), Some(CLAIM_PROBE_COMMAND));
    assert_eq!(
        argv.pop().as_deref(),
        Some(format!("{}@{}", target.username, target.ip).as_str())
    );
    let at = argv.iter().position(|a| a == "-p").expect("a -p option");
    argv[at + 1] = port.to_string();
    argv.push(format!("{}@127.0.0.1", target.username));
    argv.push(CLAIM_PROBE_COMMAND.to_string());
    let mut command = Command::new(find("ssh"));
    command.args(argv);
    command
}

fn login(target: &NodeSshTarget, port: u16, known_hosts: &Path) -> (bool, String) {
    let output = ssh(target, port, known_hosts)
        .arg("echo basilica-node-ok")
        .output()
        .expect("run ssh");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (
        output.status.success() && text.contains("basilica-node-ok"),
        text,
    )
}

#[tokio::test]
async fn a_certificate_alone_logs_in_for_its_node_and_for_no_other() {
    if !enabled() {
        return;
    }
    let verifier = Verifier::new().await;
    let node_a = NodeId::generate();
    let node_b = NodeId::generate();
    let sshd = Sshd::start(&[]);
    verifier
        .deliver(
            1,
            vec![
                Verifier::node(node_a, NODE_A_IP, &sshd.host_public),
                Verifier::node(node_b, NODE_B_IP, &sshd.host_public),
            ],
        )
        .await;
    let credentials = verifier.credentials(3600, "127.0.0.1");
    let a = credentials
        .credentials(node_a, CredentialPurpose::Verification)
        .await
        .unwrap();
    let b = credentials
        .credentials(node_b, CredentialPurpose::Verification)
        .await
        .unwrap();
    let known_hosts = credentials.known_hosts_file().to_path_buf();

    // Nothing is installed yet: neither certificate logs in
    assert!(!login(&a, sshd.port, &known_hosts).0);

    // The provider installs node A's setup line
    sshd.install(&[setup_line(node_a, &verifier.ca)]);
    let (ok, text) = login(&a, sshd.port, &known_hosts);
    assert!(ok, "node A's certificate logs in: {text}");

    // The options used here are the verifier's: the credentials' own pinned client
    // yields the same set, and the claim probe's own argv logs in as well
    let details = a.connection_details(Duration::from_secs(10));
    assert_eq!(
        credentials
            .pinned_client(SshConnectionConfig::default())
            .connection_args(&details, true)
            .unwrap(),
        pinned_client(&known_hosts)
            .connection_args(&details, true)
            .unwrap()
    );
    let options = pinned_client(&known_hosts)
        .connection_args(&details, true)
        .unwrap();
    for required in [
        "CertificateFile=",
        "HostKeyAlias=node-",
        "IdentitiesOnly=yes",
    ] {
        assert!(
            options.iter().any(|o| o.starts_with(required)),
            "the production options carry {required}: {options:?}"
        );
    }
    let probe = claim_probe(&a, sshd.port, &known_hosts).output().unwrap();
    assert!(
        probe.status.success(),
        "the claim probe's argv logs in: {}",
        String::from_utf8_lossy(&probe.stderr)
    );

    // Node A's line does not accept node B's certificate, although B's
    // certificate is valid, from the right address and signed by the same CA
    let (ok, text) = login(&b, sshd.port, &known_hosts);
    assert!(
        !ok,
        "node B's certificate must be refused by node A's line: {text}"
    );
    assert!(
        !tunnel_carries(&b, sshd.port, &known_hosts),
        "node B's certificate opens no tunnel through node A's line"
    );
    assert!(
        tunnel_carries(&a, sshd.port, &known_hosts),
        "node A's own certificate does"
    );

    // The node's own key, without the certificate, is not enough either
    let output = ssh_with(&a, sshd.port, &known_hosts, false)
        .arg("true")
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "a key without a certificate logs in nowhere"
    );

    // Installing both lines accepts both nodes, each on its own principal
    sshd.install(&[
        setup_line(node_a, &verifier.ca),
        setup_line(node_b, &verifier.ca),
    ]);
    let (ok, text) = login(&b, sshd.port, &known_hosts);
    assert!(
        ok,
        "node B logs in once its own line is installed: {text}\n{}\n{}",
        std::fs::read_to_string(sshd.dir.path().join("sshd.log")).unwrap_or_default(),
        std::fs::read_to_string(sshd.authorized_keys()).unwrap_or_default()
    );
    let (ok, text) = login(&a, sshd.port, &known_hosts);
    assert!(ok, "node A still logs in: {text}");

    // A line for another CA accepts nothing signed by ours
    let other = Verifier::new().await;
    sshd.install(&[setup_line(node_a, &other.ca)]);
    assert!(!login(&a, sshd.port, &known_hosts).0);
}

#[tokio::test]
async fn certificates_from_another_address_and_expired_ones_are_refused() {
    if !enabled() {
        return;
    }
    let verifier = Verifier::new().await;
    let node = NodeId::generate();
    let sshd = Sshd::start(&[]);
    verifier
        .deliver(1, vec![Verifier::node(node, NODE_A_IP, &sshd.host_public)])
        .await;
    sshd.install(&[setup_line(node, &verifier.ca)]);

    // A certificate bound to another source address is refused from 127.0.0.1
    let elsewhere = verifier.credentials(3600, "192.0.2.77");
    let target = elsewhere
        .credentials(node, CredentialPurpose::Verification)
        .await
        .unwrap();
    let known_hosts = elsewhere.known_hosts_file().to_path_buf();
    assert!(
        !login(&target, sshd.port, &known_hosts).0,
        "a certificate valid only from 192.0.2.77 must not log in from 127.0.0.1"
    );
    assert!(
        !tunnel_carries(&target, sshd.port, &known_hosts),
        "nor open a tunnel from there"
    );

    // The same node with the right source address logs in (the old certificate
    // is replaced because it no longer matches the configuration)
    let here = verifier.credentials(3600, "127.0.0.1");
    let target = here
        .credentials(node, CredentialPurpose::Verification)
        .await
        .unwrap();
    assert!(login(&target, sshd.port, &known_hosts).0);

    // A certificate that has expired is refused; renewal makes a fresh one. This
    // node has never had a longer-lived certificate, which the manager would reuse.
    let short_node = NodeId::generate();
    verifier
        .deliver(
            2,
            vec![
                Verifier::node(node, NODE_A_IP, &sshd.host_public),
                Verifier::node(short_node, NODE_B_IP, &sshd.host_public),
            ],
        )
        .await;
    sshd.install(&[
        setup_line(node, &verifier.ca),
        setup_line(short_node, &verifier.ca),
    ]);
    let short = verifier.credentials(3, "127.0.0.1");
    let target = short
        .credentials(short_node, CredentialPurpose::Verification)
        .await
        .unwrap();
    assert!(login(&target, sshd.port, &known_hosts).0, "fresh and valid");
    tokio::time::sleep(Duration::from_secs(5)).await;
    let (ok, text) = login(&target, sshd.port, &known_hosts);
    assert!(!ok, "an expired certificate must be refused: {text}");
    assert!(
        !tunnel_carries(&target, sshd.port, &known_hosts),
        "an expired certificate opens no tunnel"
    );
    let renewed = short
        .credentials(short_node, CredentialPurpose::Verification)
        .await
        .unwrap();
    let (ok, text) = login(&renewed, sshd.port, &known_hosts);
    assert!(ok, "renewal logs in again: {text}");
}

#[tokio::test]
async fn a_changed_host_key_fails_every_connection() {
    if !enabled() {
        return;
    }
    let verifier = Verifier::new().await;
    let node = NodeId::generate();
    let sshd = Sshd::start(&[]);
    verifier
        .deliver(1, vec![Verifier::node(node, NODE_A_IP, &sshd.host_public)])
        .await;
    sshd.install(&[setup_line(node, &verifier.ca)]);
    let credentials = verifier.credentials(3600, "127.0.0.1");
    let target = credentials
        .credentials(node, CredentialPurpose::Verification)
        .await
        .unwrap();
    let known_hosts = credentials.known_hosts_file().to_path_buf();
    assert!(login(&target, sshd.port, &known_hosts).0);

    // The machine behind the address is swapped: another sshd with another
    // host key answers. The verifier still pins the old key, so it refuses the
    // impostor (which accepts the node's certificate) for logins and tunnels.
    let impostor = Sshd::start(&[setup_line(node, &verifier.ca)]);
    let (ok, text) = login(&target, impostor.port, &known_hosts);
    assert!(!ok, "the impostor's host key is refused: {text}");
    assert!(
        text.contains("Host key verification failed") || text.contains("HOST IDENTIFICATION"),
        "{text}"
    );
    assert!(
        !tunnel_carries(&target, impostor.port, &known_hosts),
        "no tunnel is opened to the impostor"
    );
    // The reverse change: the provider declares the impostor's key for the
    // address, so the real machine's key no longer matches what is pinned
    verifier
        .deliver(
            2,
            vec![Verifier::node(node, NODE_A_IP, &impostor.host_public)],
        )
        .await;
    credentials.write_known_hosts().await.unwrap();
    let (ok, text) = login(&target, sshd.port, &known_hosts);
    assert!(
        !ok,
        "a host key that differs from the pinned one is refused: {text}"
    );
    assert!(
        !tunnel_carries(&target, sshd.port, &known_hosts),
        "a changed host key opens no tunnel either"
    );
    assert!(
        text.contains("Host key verification failed") || text.contains("HOST IDENTIFICATION"),
        "{text}"
    );
    // Unpinned, the same login would have worked: the failure is the pinning
    credentials.write_known_hosts().await.unwrap();
    verifier
        .deliver(3, vec![Verifier::node(node, NODE_A_IP, &sshd.host_public)])
        .await;
    credentials.write_known_hosts().await.unwrap();
    assert!(
        login(&target, sshd.port, &known_hosts).0,
        "pinned to its own key again"
    );
}

/// A listener that echoes what it receives, standing in for Veritas's executor
/// (which binds `127.0.0.1` on the node)
fn echo_server() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            std::thread::spawn(move || {
                let mut stream = stream;
                let mut buffer = [0u8; 256];
                while let Ok(n) = stream.read(&mut buffer) {
                    if n == 0 || stream.write_all(&buffer[..n]).is_err() {
                        break;
                    }
                }
            });
        }
    });
    port
}

/// A non-loopback IPv4 address of this host that a local listener can be
/// reached on, when there is one. Interface addresses are tried in order; one
/// is used only when a connection to a listener bound on it succeeds within a
/// second (a VPN's point-to-point address, for example, may not carry
/// traffic to itself).
fn non_loopback_ipv4() -> Option<std::net::Ipv4Addr> {
    interface_ipv4s()
        .into_iter()
        .filter(|ip| !ip.is_loopback() && !ip.is_unspecified() && !ip.is_link_local())
        .find(|ip| {
            let Ok(listener) = TcpListener::bind((*ip, 0)) else {
                return false;
            };
            let Ok(address) = listener.local_addr() else {
                return false;
            };
            TcpStream::connect_timeout(&address, Duration::from_secs(1)).is_ok()
        })
}

/// Every IPv4 address configured on this host's interfaces
fn interface_ipv4s() -> Vec<std::net::Ipv4Addr> {
    let mut out = Vec::new();
    let mut head: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: getifaddrs fills `head` with a list it allocates, which is read
    // only through valid pointers below and released with freeifaddrs
    if unsafe { libc::getifaddrs(&mut head) } != 0 {
        return out;
    }
    let mut cursor = head;
    while !cursor.is_null() {
        // SAFETY: `cursor` is a node of the list getifaddrs returned
        let entry = unsafe { &*cursor };
        if !entry.ifa_addr.is_null()
            // SAFETY: ifa_addr is non-null and points to a sockaddr
            && i32::from(unsafe { (*entry.ifa_addr).sa_family }) == libc::AF_INET
        {
            // SAFETY: an AF_INET address is a sockaddr_in
            let address = unsafe { &*(entry.ifa_addr as *const libc::sockaddr_in) };
            out.push(std::net::Ipv4Addr::from(u32::from_be(
                address.sin_addr.s_addr,
            )));
        }
        cursor = entry.ifa_next;
    }
    // SAFETY: `head` came from getifaddrs and is freed once
    unsafe { libc::freeifaddrs(head) };
    out
}

/// A listener on `ip` that counts the connections it accepts and closes them
fn counting_listener(ip: std::net::Ipv4Addr) -> (u16, Arc<AtomicUsize>) {
    let listener = TcpListener::bind((ip, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let accepted = Arc::new(AtomicUsize::new(0));
    let counter = accepted.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            counter.fetch_add(1, Ordering::SeqCst);
            drop(stream);
        }
    });
    (port, accepted)
}

fn round_trip(port: u16) -> Option<String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    stream.write_all(b"ping through the node").ok()?;
    let mut buffer = [0u8; 64];
    let n = stream.read(&mut buffer).ok()?;
    (n > 0).then(|| String::from_utf8_lossy(&buffer[..n]).to_string())
}

/// Whether Veritas's `ssh -N -L` tunnel to `executor_port` on the node carries
/// traffic with these credentials. A refused login makes `ssh` exit before the
/// local end listens, which is reported as `false` at once.
fn tunnel_carries(target: &NodeSshTarget, port: u16, known_hosts: &Path) -> bool {
    let executor_port = echo_server();
    let tunnel_port = free_port();
    let mut tunnel = ssh(target, port, known_hosts)
        .args(["-o", "ExitOnForwardFailure=yes", "-N", "-L"])
        .arg(format!("127.0.0.1:{tunnel_port}:127.0.0.1:{executor_port}"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("start the tunnel");
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut carried = false;
    while Instant::now() < deadline {
        if tunnel.try_wait().expect("poll the tunnel").is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
        if round_trip(tunnel_port).as_deref() == Some("ping through the node") {
            carried = true;
            break;
        }
    }
    let _ = tunnel.kill();
    let _ = tunnel.wait();
    carried
}

#[tokio::test]
async fn the_veritas_style_tunnel_works_through_the_setup_line() {
    if !enabled() {
        return;
    }
    let verifier = Verifier::new().await;
    let node = NodeId::generate();
    let sshd = Sshd::start(&[]);
    verifier
        .deliver(1, vec![Verifier::node(node, NODE_A_IP, &sshd.host_public)])
        .await;
    sshd.install(&[setup_line(node, &verifier.ca)]);
    let credentials = verifier.credentials(3600, "127.0.0.1");
    let target = credentials
        .credentials(node, CredentialPurpose::Verification)
        .await
        .unwrap();
    let known_hosts = credentials.known_hosts_file().to_path_buf();

    // Veritas reaches its executor through `ssh -N -L local:127.0.0.1:remote`
    assert!(
        tunnel_carries(&target, sshd.port, &known_hosts),
        "the tunnel carries traffic to the executor's loopback port"
    );

    // Forwarding is limited to the node's own loopback: another destination is
    // refused. The destination is a real listener on this host's non-loopback
    // address, so a refusal cannot be mistaken for an unreachable address: sshd
    // could connect to it, and must not.
    match non_loopback_ipv4() {
        // The suite is opted in, so a missing check must fail, not pass quietly
        None => panic!(
            "BASILICA_SSHD_TESTS is set but this host has no non-loopback IPv4 address for the permitopen refusal check"
        ),
        Some(ip) => {
            let (other_port, accepted) = counting_listener(ip);
            // The listener is reachable directly, so only sshd's refusal keeps
            // the tunnel from reaching it
            drop(TcpStream::connect((ip, other_port)).expect("the listener is reachable"));
            let deadline = Instant::now() + Duration::from_secs(5);
            while accepted.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
            assert_eq!(accepted.load(Ordering::SeqCst), 1, "the direct connection");

            let local_port = free_port();
            let mut tunnel = ssh(&target, sshd.port, &known_hosts)
                .args(["-N", "-L"])
                .arg(format!("127.0.0.1:{local_port}:{ip}:{other_port}"))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("start the second tunnel");
            let deadline = Instant::now() + Duration::from_secs(10);
            while Instant::now() < deadline
                && TcpStream::connect(("127.0.0.1", local_port)).is_err()
            {
                std::thread::sleep(Duration::from_millis(200));
            }
            let mut stream =
                TcpStream::connect(("127.0.0.1", local_port)).expect("the local end listens");
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let _ = stream.write_all(b"GET / HTTP/1.0\r\n\r\n");
            let mut buffer = [0u8; 64];
            let read = stream.read(&mut buffer);
            // sshd logs the refusal (LogLevel VERBOSE); the client logs only
            // errors, so the server's log is the record of it
            let sshd_log = sshd.dir.path().join("sshd.log");
            let denial =
                format!("to connect to host {ip} port {other_port}, but the request was denied");
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut log = String::new();
            while Instant::now() < deadline {
                log = std::fs::read_to_string(&sshd_log).unwrap_or_default();
                if log.contains(&denial) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            let _ = tunnel.kill();
            let _ = tunnel.wait();
            // ssh closes the local end of a refused channel: end of stream, or
            // a reset because the request was never read. Data, or a read
            // timeout (WouldBlock/TimedOut), fails the check
            let closed = match &read {
                Ok(0) => true,
                Ok(_) => false,
                Err(e) => matches!(
                    e.kind(),
                    std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted
                ),
            };
            assert!(
                closed,
                "no data may arrive through a refused channel, and the channel must close \
                 (a timeout is not a refusal): {read:?}"
            );
            assert!(
                log.contains(&denial),
                "sshd must refuse to open a channel to another host (permitopen): {log}"
            );
            assert_eq!(
                accepted.load(Ordering::SeqCst),
                1,
                "sshd never connected to the other host"
            );
        }
    }

    // Refusing the second tunnel left the session's login intact
    let (ok, text) = login(&target, sshd.port, &known_hosts);
    assert!(ok, "{text}");
}
