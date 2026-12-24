//! The CLI is `tplr`; the pre-rename names `basilica` and `bs` keep working.

use assert_cmd::Command;
use std::path::{Path, PathBuf};

/// Keeps the CLI away from the real home directory (config, login tokens,
/// update-check cache), which it would otherwise read and migrate.
fn isolate(cmd: &mut Command, home: &Path) {
    cmd.env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("XDG_DATA_HOME", home.join(".local/share"))
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .env("TPLR_NO_UPDATE_CHECK", "1");
}

fn home() -> &'static Path {
    static HOME: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
    HOME.get_or_init(|| tempfile::tempdir().unwrap()).path()
}

fn tplr() -> Command {
    let mut cmd = Command::cargo_bin("tplr").unwrap();
    isolate(&mut cmd, home());
    cmd.env_remove("TPLR_NO_DEPRECATION_WARNING")
        .env_remove("BASILICA_NO_DEPRECATION_WARNING")
        .env_remove("COMPLETE");
    cmd
}

/// A folder beside the build output, so `copy_named` can hard-link into it.
fn bin_dir() -> tempfile::TempDir {
    tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap()
}

/// The `tplr` binary under another file name, as the installer's links and
/// older installs present it. A hard link, not a copy: on Linux, a copy's
/// write handle can leak into a process another test thread starts at that
/// moment, and running the copy then fails with "Text file busy".
fn copy_named(dir: &Path, name: &str) -> PathBuf {
    let src = assert_cmd::cargo::cargo_bin("tplr");
    let dst = dir.join(name);
    std::fs::hard_link(&src, &dst).unwrap();
    dst
}

fn stdout(cmd: &mut Command) -> String {
    let out = cmd.assert().success().get_output().clone();
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn help_and_version_say_tplr() {
    let help = stdout(tplr().arg("--help"));
    assert!(help.contains("Usage: tplr"), "{help}");
    assert!(help.contains("tplr login"), "{help}");
    let version = stdout(tplr().arg("--version"));
    assert!(version.starts_with("tplr "), "{version}");
}

#[test]
fn basilica_binary_runs_the_same_cli_without_noise_when_piped() {
    let mut cmd = Command::cargo_bin("basilica").unwrap();
    isolate(&mut cmd, home());
    cmd.env_remove("TPLR_NO_DEPRECATION_WARNING")
        .env_remove("BASILICA_NO_DEPRECATION_WARNING")
        .arg("--version");
    let assert = cmd.assert().success();
    let out = assert.get_output();
    assert!(String::from_utf8_lossy(&out.stdout).starts_with("tplr "));
    // Not a terminal: no deprecation notice.
    assert!(
        out.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn legacy_names_keep_working_and_keep_json_clean() {
    let dir = bin_dir();
    for name in ["basilica", "bs"] {
        let bin = copy_named(dir.path(), name);
        let mut cmd = Command::new(&bin);
        isolate(&mut cmd, home());
        let help = stdout(cmd.arg("--help"));
        assert!(help.contains("Usage: tplr"), "{name}: {help}");

        let mut cmd = Command::new(&bin);
        isolate(&mut cmd, home());
        let assert = cmd
            .env("TPLR_NON_INTERACTIVE", "1")
            .env_remove("RUST_LOG")
            .args([
                "--json",
                "ssh-keys",
                "add",
                "--file",
                "/does/not/exist.pub",
                "--name",
                "t",
            ])
            .assert()
            .failure();
        let stderr = String::from_utf8_lossy(&assert.get_output().stderr).to_string();
        assert!(!stderr.contains("is now `tplr`"), "{name}: {stderr}");
        let json_line = stderr
            .lines()
            .find(|l| serde_json::from_str::<serde_json::Value>(l).is_ok());
        assert!(json_line.is_some(), "{name}: {stderr}");
    }
}

#[test]
fn legacy_non_interactive_variable_still_applies() {
    let assert = tplr()
        .env_remove("TPLR_NON_INTERACTIVE")
        .env("BASILICA_NON_INTERACTIVE", "1")
        .env_remove("RUST_LOG")
        .args([
            "--json",
            "ssh-keys",
            "add",
            "--file",
            "/does/not/exist.pub",
            "--name",
            "t",
        ])
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&assert.get_output().stderr).to_string();
    assert!(
        stderr
            .lines()
            .any(|l| serde_json::from_str::<serde_json::Value>(l).is_ok()),
        "{stderr}"
    );
}

#[test]
fn completions_register_under_the_invoked_name() {
    let dir = bin_dir();
    let basilica = copy_named(dir.path(), "basilica");
    let mut cmd = Command::new(&basilica);
    isolate(&mut cmd, home());
    let script = stdout(cmd.env("COMPLETE", "bash"));
    assert!(script.contains("basilica"), "{script}");
    let script = stdout(tplr().env("COMPLETE", "bash"));
    assert!(
        script.contains("complete") && script.contains("tplr"),
        "{script}"
    );
}

#[test]
fn data_dir_of_an_older_cli_is_moved_and_linked() {
    // An older CLI kept its data (login tokens) under ~/.local/share/basilica.
    // A marker file stands in for the tokens so nothing tries to refresh
    // them; reading tokens back is covered by the config unit tests.
    let home = tempfile::tempdir().unwrap();
    let old = home.path().join(".local/share/basilica");
    std::fs::create_dir_all(&old).unwrap();
    std::fs::write(old.join("marker"), "kept").unwrap();

    // A command that needs the login resolves (and moves) the directory; with
    // no tokens it stops before contacting anything.
    let mut cmd = Command::cargo_bin("tplr").unwrap();
    isolate(&mut cmd, home.path());
    cmd.env("TPLR_NON_INTERACTIVE", "1")
        .args([
            "--json",
            "ssh-keys",
            "add",
            "--file",
            "/does/not/exist.pub",
            "--name",
            "t",
        ])
        .assert()
        .failure();

    let new = home.path().join(".local/share/tplr");
    assert_eq!(std::fs::read_to_string(new.join("marker")).unwrap(), "kept");
    assert!(std::fs::symlink_metadata(&old)
        .unwrap()
        .file_type()
        .is_symlink());
    assert!(old.join("marker").exists(), "old path still resolves");
}
