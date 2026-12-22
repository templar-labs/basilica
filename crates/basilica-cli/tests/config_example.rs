//! The CLI configuration shipped as an example loads with the CLI's own loader
//! and carries no chain-era section.

use basilica_cli::config::CliConfig;
use std::path::Path;

#[test]
fn the_example_configuration_loads() {
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/cli.toml.example");
    let text = std::fs::read_to_string(&example).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    std::fs::write(&path, &text).unwrap();

    let config = CliConfig::load_from_file(&path).expect("the example loads");
    assert_eq!(config.api.base_url, "https://api.basilica.ai");
    assert_eq!(config.api.request_timeout, 900);
    assert_eq!(config.ssh.connection_timeout, 30);

    let lowered = text.to_lowercase();
    for word in ["bittensor", "wallet", "hotkey", "coldkey", "netuid"] {
        assert!(!lowered.contains(word), "the example still mentions {word}");
    }
}
