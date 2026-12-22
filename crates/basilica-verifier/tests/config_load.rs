//! Configuration loading: the example files shipped with the repository load
//! and validate, carry no chain-era settings, and the rules that keep secrets
//! and the node CA safe hold.

use basilica_common::config::ConfigValidation;
use basilica_verifier::config::SlashMode;
use basilica_verifier::VerifierConfig;
use std::path::{Path, PathBuf};
use std::time::Duration;

fn public_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every verifier example in the repository
fn examples() -> Vec<PathBuf> {
    let root = public_root();
    let mut examples = vec![root.join("config/verifier.toml.example")];
    // The provisioning template exists where the verifier is provisioned
    let provision = root.join("scripts/provision/configs/verifier.toml.example");
    if provision.exists() {
        examples.push(provision);
    }
    examples
}

/// The loader picks the format from the extension, so an example is loaded
/// from a copy named `verifier.toml`. Placeholders an operator replaces
/// (`YOUR_*`) are filled with documentation values first.
fn load(example: &Path) -> anyhow::Result<VerifierConfig> {
    let text = std::fs::read_to_string(example)
        .unwrap_or_else(|e| panic!("read {}: {e}", example.display()))
        .replace("YOUR_VERIFIER_EGRESS_IP", "203.0.113.10");
    assert!(
        !text.contains("YOUR_"),
        "{} has a placeholder this test does not know",
        example.display()
    );
    load_text(&text)
}

fn load_text(text: &str) -> anyhow::Result<VerifierConfig> {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("verifier.toml");
    std::fs::write(&path, text).unwrap();
    VerifierConfig::load_from_file(&path)
}

#[test]
fn every_example_loads_and_validates() {
    for example in examples() {
        let config = load(&example).unwrap_or_else(|e| panic!("{}: {e}", example.display()));
        config
            .validate()
            .unwrap_or_else(|e| panic!("{} does not validate: {e}", example.display()));
    }
}

#[test]
fn the_examples_carry_no_chain_era_settings() {
    let forbidden = [
        "bittensor",
        "subtensor",
        "netuid",
        "hotkey",
        "metagraph",
        "wallet",
        "miner",
        "[emission]",
        "bid_grpc",
        "weight_set",
        "burn",
    ];
    for example in examples() {
        let text = std::fs::read_to_string(&example).unwrap().to_lowercase();
        for word in forbidden {
            assert!(
                !text.contains(word),
                "{} still mentions {word}",
                example.display()
            );
        }
    }
}

#[test]
fn the_production_example_sets_what_a_production_verifier_needs() {
    let config = load(&public_root().join("config/verifier.toml.example")).unwrap();

    // The node CA is named, never generated implicitly, and certificates are
    // bound to the verifier's egress addresses
    assert!(config.ssh.ssh_user_ca_key_file.is_some());
    assert!(!config.ssh.cert_source_addresses.is_empty());
    assert!(!config.ssh.allow_any_source_address);
    assert_eq!(config.ssh.ssh_cert_ttl_secs, 3600);
    assert_eq!(config.ssh.rotation_deadline_hours, 168);
    assert!(config.ssh.previous_ssh_user_ca_key_file.is_none());

    // The API reaches the verifier over TLS with a token, never anonymously
    assert!(config.api_server.tls_cert_file.is_some() && config.api_server.tls_key_file.is_some());
    assert!(!config.api_server.allow_insecure_api);

    // Slashing starts in soft mode: no provider loses unvested earnings by default
    assert_eq!(config.slash_mode, SlashMode::Soft);

    // The directory is read every minute with the two service tokens, and the
    // claim probes are budgeted
    assert_eq!(config.directory.sync_interval, Duration::from_secs(60));
    assert_eq!(config.verification.claim_probe_rate_per_minute, 60);
    assert_eq!(config.verification.claim_probe_per_provider_in_flight, 4);
    assert_eq!(config.verification.claim_probe_per_subnet_per_minute, 2);
    assert_eq!(config.verification.per_provider_verification_concurrency, 2);

    // Veritas runs from the staged binaries
    let binary = config
        .verification
        .binary_validation
        .as_ref()
        .expect("binary validation is configured");
    assert!(binary
        .verifier_binary_path
        .ends_with("basilica-veritas-verifier"));
    assert!(binary
        .executor_binary_path
        .ends_with("basilica-veritas-executor"));
}

#[test]
fn defaults_are_the_documented_ones() {
    let config = VerifierConfig::default();
    assert_eq!(config.slash_mode, SlashMode::Soft);
    assert!(!config.cu_generator_enabled);
    assert_eq!(config.directory.sync_interval, Duration::from_secs(60));
    assert_eq!(config.directory.page_size, 500);
    assert_eq!(
        config.directory.directory_token_env,
        "BOURSE_DIRECTORY_TOKEN"
    );
    assert_eq!(config.directory.ledger_token_env, "BOURSE_LEDGER_TOKEN");
    assert_eq!(config.api_server.token_env, "BOURSE_VERIFIER_API_TOKEN");
    assert!(!config.api_server.allow_insecure_api);
    assert_eq!(config.ssh.ssh_cert_ttl_secs, 3600);
    assert!(config.ssh.cert_source_addresses.is_empty());
    assert!(
        config.ssh.ssh_user_ca_key_file.is_none(),
        "a CA is never assumed; the service refuses to start without one"
    );
    assert_eq!(config.verification.claim_probe_rate_per_minute, 60);
    assert_eq!(config.verification.per_provider_verification_concurrency, 2);
}

#[test]
fn token_variable_names_follow_the_secret_rules() {
    let base = std::fs::read_to_string(public_root().join("config/verifier.toml.example")).unwrap();

    // Secret variables never use the prefixes figment merges into configuration
    for (section_key, replacement) in [
        (
            "directory_token_env = \"BOURSE_DIRECTORY_TOKEN\"",
            "directory_token_env = \"BASILICA_VERIFIER_DIRECTORY_TOKEN\"",
        ),
        (
            "ledger_token_env = \"BOURSE_LEDGER_TOKEN\"",
            "ledger_token_env = \"BASILICA_API_LEDGER_TOKEN\"",
        ),
        (
            "token_env = \"BOURSE_VERIFIER_API_TOKEN\"",
            "token_env = \"basilica_verifier_api_token\"",
        ),
    ] {
        assert!(
            base.contains(section_key),
            "the example names {section_key}"
        );
        let config = load_text(&base.replacen(section_key, replacement, 1)).unwrap();
        assert!(config.validate().is_err(), "{replacement} must be refused");
    }
    // and they cannot be empty
    let config = load_text(&base.replacen(
        "token_env = \"BOURSE_VERIFIER_API_TOKEN\"",
        "token_env = \"\"",
        1,
    ))
    .unwrap();
    assert!(config.validate().is_err());
}

#[test]
fn resolved_tokens_never_enter_the_configuration() {
    // The service resolves tokens from the named variables at run time and
    // never keeps them in config, so GET /config cannot expose them (C4)
    std::env::set_var("BOURSE_VERIFIER_API_TOKEN", "api-token-value-1f2e3d");
    std::env::set_var("BOURSE_DIRECTORY_TOKEN", "directory-token-value-4a5b6c");
    std::env::set_var("BOURSE_LEDGER_TOKEN", "ledger-token-value-7d8e9f");
    let config = load(&public_root().join("config/verifier.toml.example")).unwrap();
    for rendering in [
        serde_json::to_string(&config).unwrap(),
        toml::to_string(&config).unwrap(),
        format!("{config:?}"),
    ] {
        for secret in [
            "api-token-value-1f2e3d",
            "directory-token-value-4a5b6c",
            "ledger-token-value-7d8e9f",
        ] {
            assert!(!rendering.contains(secret));
        }
    }
}

#[test]
fn the_node_ca_rules_are_validated() {
    let base = std::fs::read_to_string(public_root().join("config/verifier.toml.example")).unwrap();

    // Certificates are bound to the verifier's addresses, or a test config says so
    let without_sources = base.replacen(
        "cert_source_addresses = [\"203.0.113.10\"]",
        "cert_source_addresses = []",
        1,
    );
    assert_ne!(without_sources, base);
    assert!(load_text(&without_sources).unwrap().validate().is_err());
    let any_source = without_sources.replacen(
        "allow_any_source_address = false",
        "allow_any_source_address = true",
        1,
    );
    assert!(load_text(&any_source).unwrap().validate().is_ok());

    // An address or range that does not parse is refused
    let bad_source = base.replacen(
        "cert_source_addresses = [\"203.0.113.10\"]",
        "cert_source_addresses = [\"not-an-address\"]",
        1,
    );
    assert!(load_text(&bad_source).unwrap().validate().is_err());
    let bad_denied = base.replacen("denied_cidrs = []", "denied_cidrs = [\"10.0.0.0/33\"]", 1);
    assert!(load_text(&bad_denied).unwrap().validate().is_err());

    // A certificate must live for some time
    let no_ttl = base.replacen("ssh_cert_ttl_secs = 3600", "ssh_cert_ttl_secs = 0", 1);
    assert!(load_text(&no_ttl).unwrap().validate().is_err());

    // TLS needs both halves
    let only_cert = base.replacen(
        "tls_key_file = \"/opt/basilica/secrets/verifier-api.key\"\n",
        "",
        1,
    );
    assert_ne!(only_cert, base);
    assert!(load_text(&only_cert).unwrap().validate().is_err());
}

#[test]
fn directory_and_probe_limits_must_be_positive() {
    let base = std::fs::read_to_string(public_root().join("config/verifier.toml.example")).unwrap();
    for (from, to) in [
        (
            "sync_interval = { secs = 60 }",
            "sync_interval = { secs = 0 }",
        ),
        ("page_size = 500", "page_size = 0"),
        (
            "per_provider_verification_concurrency = 2",
            "per_provider_verification_concurrency = 0",
        ),
    ] {
        let edited = base.replacen(from, to, 1);
        assert_ne!(edited, base, "{from} is in the example");
        assert!(
            load_text(&edited).unwrap().validate().is_err(),
            "{to} must be refused"
        );
    }
}

#[test]
fn retired_ssh_session_keys_are_refused_with_their_replacement() {
    let base = std::fs::read_to_string(public_root().join("config/verifier.toml.example")).unwrap();
    assert!(
        base.contains("[ssh_session]\n"),
        "the example has [ssh_session]"
    );
    for (line, key, points_to) in [
        (
            "strict_host_key_checking = true",
            "ssh_session.strict_host_key_checking",
            "ssh.known_hosts_file",
        ),
        (
            "strict_host_key_checking = false",
            "ssh_session.strict_host_key_checking",
            "ssh.known_hosts_file",
        ),
        (
            "known_hosts_file = \"/opt/basilica/data/ssh/known_hosts\"",
            "ssh_session.known_hosts_file",
            "ssh.known_hosts_file",
        ),
        (
            "persistent_ssh_key_path = \"/opt/basilica/data/ssh/id_ed25519\"",
            "ssh_session.persistent_ssh_key_path",
            "ssh.ssh_user_ca_key_file",
        ),
    ] {
        let edited = base.replacen("[ssh_session]\n", &format!("[ssh_session]\n{line}\n"), 1);
        let config = load_text(&edited).unwrap_or_else(|e| panic!("{line} still parses: {e}"));
        let error = config
            .validate()
            .expect_err(&format!("{line} must be refused"))
            .to_string();
        assert!(error.contains(key), "{error}");
        assert!(error.contains(points_to), "{error}");
        assert!(error.contains("NodeSshCredentials"), "{error}");
        // A retired key never reappears when the configuration is rendered
        let rendered = toml::to_string(&config).unwrap();
        assert!(!rendered.contains("strict_host_key_checking"), "{rendered}");
        assert!(!rendered.contains("persistent_ssh_key_path"), "{rendered}");
    }
    // The example itself sets none of them
    assert!(load_text(&base)
        .unwrap()
        .ssh_session
        .retired_keys()
        .is_empty());
}
