//! Integration tests: every cost-bearing or state-mutating command in
//! `TPLR_NON_INTERACTIVE` mode must surface a structured `MissingInput` /
//! `MissingPrerequisite` JSON error on stderr rather than blocking on stdin.

use assert_cmd::Command;

fn parse_stderr_json(bytes: &[u8]) -> serde_json::Value {
    let s = std::str::from_utf8(bytes).expect("stderr is utf-8");
    // The renderer writes one JSON object per line, possibly preceded by
    // unrelated log output. Find the first line that parses as JSON.
    for line in s.lines() {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            return v;
        }
    }
    panic!("no JSON object found in stderr:\n{s}");
}

#[test]
fn ssh_keys_add_with_invalid_file_in_non_interactive_emits_json_error() {
    // Pass --json globally; expect a single JSON object on stderr.
    // Keep the CLI away from the real home directory.
    let home = tempfile::tempdir().unwrap();
    let assert = Command::cargo_bin("tplr")
        .unwrap()
        .env("HOME", home.path())
        .env("XDG_CONFIG_HOME", home.path().join(".config"))
        .env("XDG_DATA_HOME", home.path().join(".local/share"))
        .env("XDG_CACHE_HOME", home.path().join(".cache"))
        .env("TPLR_NO_UPDATE_CHECK", "1")
        .env("TPLR_NON_INTERACTIVE", "1")
        .env_remove("RUST_LOG")
        .args([
            "--json",
            "ssh-keys",
            "add",
            "--file",
            "/this/does/not/exist.pub",
            "--name",
            "test",
        ])
        .assert()
        .failure();

    let v = parse_stderr_json(&assert.get_output().stderr);
    // Some error happened, and it was rendered as JSON. Either cli_error or
    // missing_input is acceptable here — the contract is "no hang, structured
    // stderr".
    assert!(v["error"].is_string());
}

/// `tplr fund <args>` as a user who has never logged in.
fn fund_logged_out(args: &[&str]) -> String {
    let home = tempfile::tempdir().unwrap();
    let assert = Command::cargo_bin("tplr")
        .unwrap()
        .env("HOME", home.path())
        .env("XDG_CONFIG_HOME", home.path())
        .env("XDG_DATA_HOME", home.path())
        .env("TPLR_NON_INTERACTIVE", "1")
        .env_remove("TPLR_API_TOKEN")
        .env_remove("BASILICA_API_TOKEN")
        .env_remove("RUST_LOG")
        .args(["--json", "fund"])
        .args(args)
        .assert()
        .failure();
    parse_stderr_json(&assert.get_output().stderr).to_string()
}

#[test]
fn fund_usd_requires_login() {
    let error = fund_logged_out(&["--usd", "25"]);
    assert!(error.contains("tplr login"), "{error}");
}

#[test]
fn fund_no_longer_accepts_tao() {
    let home = tempfile::tempdir().unwrap();
    let assert = Command::cargo_bin("tplr")
        .unwrap()
        .env("HOME", home.path())
        .env("XDG_CONFIG_HOME", home.path())
        .env("XDG_DATA_HOME", home.path())
        .env("TPLR_NON_INTERACTIVE", "1")
        .env_remove("TPLR_API_TOKEN")
        .env_remove("BASILICA_API_TOKEN")
        .env_remove("RUST_LOG")
        .args(["fund", "--tao"])
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&assert.get_output().stderr).to_string();
    assert!(stderr.contains("--tao"), "{stderr}");
}
