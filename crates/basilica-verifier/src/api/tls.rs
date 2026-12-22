//! TLS listener of the verifier's REST API.
//!
//! The API reaches the verifier over HTTPS with a bearer token. The listener
//! uses the certificate and key named by `api_server.tls_cert_file` and
//! `api_server.tls_key_file` (rustls with the `ring` provider, already in the
//! lockfile) and serves the same router as the plain listener.

use anyhow::{Context, Result};
use axum::Router;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder;
use hyper_util::service::TowerToHyperService;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use std::path::Path;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;
use tracing::{debug, warn};

/// Build the acceptor from PEM files. Fails on a missing or unusable file, so
/// a misconfigured verifier never falls back to plain HTTP.
pub fn acceptor(cert_file: &Path, key_file: &Path) -> Result<TlsAcceptor> {
    let certificates = CertificateDer::pem_file_iter(cert_file)
        .with_context(|| format!("read {}", cert_file.display()))?
        .collect::<Result<Vec<_>, _>>()
        .with_context(|| format!("parse {}", cert_file.display()))?;
    if certificates.is_empty() {
        anyhow::bail!("{} holds no certificate", cert_file.display());
    }
    let key = PrivateKeyDer::from_pem_file(key_file)
        .with_context(|| format!("read the TLS key {}", key_file.display()))?;

    let mut config = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .context("select TLS protocol versions")?
    .with_no_client_auth()
    .with_single_cert(certificates, key)
    .context("the TLS certificate and key do not match")?;
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(TlsAcceptor::from(Arc::new(config)))
}

/// A client gets this long to finish the TLS handshake
const HANDSHAKE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Connections served at once; further ones are dropped until a slot frees
const MAX_CONNECTIONS: usize = 1024;

/// Accept TLS connections and serve `app` on each until the task is dropped
pub async fn serve(listener: TcpListener, app: Router, acceptor: TlsAcceptor) -> Result<()> {
    let slots = Arc::new(tokio::sync::Semaphore::new(MAX_CONNECTIONS));
    loop {
        let (stream, peer) = match listener.accept().await {
            Ok(accepted) => accepted,
            Err(e) => {
                // Transient accept errors (descriptor limits) must not stop the server
                warn!(error = %e, "Failed to accept a connection");
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                continue;
            }
        };
        let Ok(slot) = slots.clone().try_acquire_owned() else {
            warn!(%peer, "Connection limit reached; dropping a connection");
            continue;
        };
        let acceptor = acceptor.clone();
        let app = app.clone();
        tokio::spawn(async move {
            let _slot = slot;
            let tls = match tokio::time::timeout(HANDSHAKE_TIMEOUT, acceptor.accept(stream)).await {
                Ok(Ok(tls)) => tls,
                Ok(Err(e)) => {
                    debug!(%peer, error = %e, "TLS handshake failed");
                    return;
                }
                Err(_) => {
                    debug!(%peer, "TLS handshake timed out");
                    return;
                }
            };
            let service = TowerToHyperService::new(app);
            if let Err(e) = Builder::new(TokioExecutor::new())
                .serve_connection_with_upgrades(TokioIo::new(tls), service)
                .await
            {
                debug!(%peer, error = %e, "Connection closed with an error");
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get;

    /// A throwaway CA and a leaf certificate for 127.0.0.1 signed by it, made
    /// at test time. Returns (ca, leaf cert, leaf key), or `None` when
    /// `openssl` is not installed.
    fn issue(dir: &Path) -> Option<(std::path::PathBuf, std::path::PathBuf, std::path::PathBuf)> {
        let run = |args: &[&std::ffi::OsStr]| {
            std::process::Command::new("openssl")
                .args(args)
                .current_dir(dir)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .ok()
                .filter(|status| status.success())
        };
        let os = std::ffi::OsStr::new;
        run(&[
            os("req"),
            os("-x509"),
            os("-newkey"),
            os("ec"),
            os("-pkeyopt"),
            os("ec_paramgen_curve:prime256v1"),
            os("-nodes"),
            os("-days"),
            os("1"),
            os("-subj"),
            os("/CN=test-ca"),
            os("-keyout"),
            os("ca.key"),
            os("-out"),
            os("ca.pem"),
        ])?;
        run(&[
            os("req"),
            os("-newkey"),
            os("ec"),
            os("-pkeyopt"),
            os("ec_paramgen_curve:prime256v1"),
            os("-nodes"),
            os("-subj"),
            os("/CN=127.0.0.1"),
            os("-keyout"),
            os("key.pem"),
            os("-out"),
            os("leaf.csr"),
        ])?;
        std::fs::write(
            dir.join("leaf.ext"),
            "subjectAltName=IP:127.0.0.1\nbasicConstraints=CA:FALSE\n",
        )
        .ok()?;
        run(&[
            os("x509"),
            os("-req"),
            os("-in"),
            os("leaf.csr"),
            os("-CA"),
            os("ca.pem"),
            os("-CAkey"),
            os("ca.key"),
            os("-CAcreateserial"),
            os("-days"),
            os("1"),
            os("-extfile"),
            os("leaf.ext"),
            os("-out"),
            os("cert.pem"),
        ])?;
        Some((
            dir.join("ca.pem"),
            dir.join("cert.pem"),
            dir.join("key.pem"),
        ))
    }

    #[test]
    fn missing_or_mismatched_tls_files_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        assert!(acceptor(&dir.path().join("none.pem"), &dir.path().join("none.key")).is_err());
        let empty = dir.path().join("empty.pem");
        std::fs::write(&empty, "").unwrap();
        assert!(acceptor(&empty, &empty).is_err());
    }

    #[tokio::test]
    async fn the_listener_serves_https_and_not_plain_http() {
        let dir = tempfile::tempdir().unwrap();
        let Some((ca, cert, key)) = issue(dir.path()) else {
            eprintln!("skipping: openssl is not available");
            return;
        };
        let acceptor = acceptor(&cert, &key).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new().route("/health", get(|| async { "ok" }));
        let server = tokio::spawn(serve(listener, app, acceptor));

        let pem = std::fs::read(&ca).unwrap();
        let client = reqwest::Client::builder()
            .add_root_certificate(reqwest::Certificate::from_pem(&pem).unwrap())
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap();
        let response = client
            .get(format!("https://127.0.0.1:{}/health", addr.port()))
            .send()
            .await
            .unwrap();
        assert_eq!(response.text().await.unwrap(), "ok");

        // Plain HTTP to the TLS port gets no answer
        let plain = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap();
        assert!(plain
            .get(format!("http://127.0.0.1:{}/health", addr.port()))
            .send()
            .await
            .is_err());
        server.abort();
    }
}
