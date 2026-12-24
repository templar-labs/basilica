//! `tplr down` reports success only for a rental that is not running (#4539).
//! The binary runs against a recorded API that answers the stop with an empty 404,
//! as every API before #4539 does for a rental it does not have.

use assert_cmd::Command;
use serde_json::{json, Value};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn listed(rentals: &[&str]) -> Value {
    let rentals: Vec<Value> = rentals
        .iter()
        .map(|id| {
            json!({
                "rental_id": id, "name": format!("box-{id}"), "node_id": "n",
                "container_id": "c", "state": "Active", "created_at": "2026-01-01T00:00:00Z",
                "miner_id": "p", "container_image": "i", "gpu_specs": [], "has_ssh": false,
                // Secure-cloud lists
                "provider": "cyan", "gpu_type": "h100", "gpu_count": 0, "instance_type": "t",
                "status": "running", "hourly_cost": 1.0, "is_vip": true,
            })
        })
        .collect();
    json!({"total_count": rentals.len(), "rentals": rentals})
}

/// `tplr down <args>`; the Bourse rental "r1" is listed at first, and after
/// that `later` is
async fn down(args: &[&str], later: ResponseTemplate) -> (bool, String) {
    down_with(args, &["r1"], later, &[]).await
}

/// The same with the Bourse rentals `first`, and `vip` in both secure-cloud lists.
/// Only "r1" may be asked to stop, and only when it is in `first`
async fn down_with(
    args: &[&str],
    first: &[&str],
    later: ResponseTemplate,
    vip: &[&str],
) -> (bool, String) {
    let server = MockServer::start().await;
    Mock::given(method("DELETE"))
        .and(path("/rentals/r1"))
        .respond_with(ResponseTemplate::new(404))
        .expect(first.len() as u64)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/rentals"))
        .respond_with(ResponseTemplate::new(200).set_body_json(listed(first)))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/rentals"))
        .respond_with(later)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(403))
        .expect(0)
        .mount(&server)
        .await;
    for secure in ["/v2/secure-cloud/rentals", "/v2/secure-cloud/cpu-rentals"] {
        Mock::given(method("GET"))
            .and(path(secure))
            .respond_with(ResponseTemplate::new(200).set_body_json(listed(vip)))
            .mount(&server)
            .await;
    }

    let home = tempfile::tempdir().unwrap();
    let data = home.path().join("data/basilica");
    std::fs::create_dir_all(&data).unwrap();
    let tokens = json!({"access_token": "token", "refresh_token": "refresh"});
    // The name depends on whether the build's Auth0 domain is the development one
    for name in ["auth.json", "auth.dev.json"] {
        std::fs::write(data.join(name), tokens.to_string()).unwrap();
    }
    let config = home.path().join("config.toml");
    std::fs::write(&config, format!("[api]\nbase_url = \"{}\"\n", server.uri())).unwrap();
    let mut command = Command::cargo_bin("tplr").unwrap();
    command
        .env("HOME", home.path())
        .env("XDG_CONFIG_HOME", home.path().join("config"))
        .env("XDG_DATA_HOME", home.path().join("data"))
        .env("TPLR_NON_INTERACTIVE", "1")
        .env_remove("TPLR_API_TOKEN")
        .env_remove("BASILICA_API_TOKEN")
        .env_remove("RUST_LOG")
        .arg("--config")
        .arg(&config)
        .arg("down")
        .args(args);
    let output = tokio::task::spawn_blocking(move || command.output().unwrap())
        .await
        .unwrap();
    let text = [output.stdout, output.stderr].concat();
    (
        output.status.success(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn down_succeeds_when_the_rental_is_already_gone() {
    for args in [&["box-r1"][..], &["--all"]] {
        let gone = ResponseTemplate::new(200).set_body_json(listed(&[]));
        let (success, text) = down(args, gone).await;
        assert!(success, "{args:?}: {text}");
        assert!(text.contains("Successfully stopped"), "{args:?}: {text}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn down_fails_when_the_rental_may_still_run() {
    for args in [&["box-r1"][..], &["--all"]] {
        let still = ResponseTemplate::new(200).set_body_json(listed(&["r1"]));
        for (later, why) in [
            (still, "still an active Bourse rental"),
            (ResponseTemplate::new(500), "may still be running"),
        ] {
            let (success, text) = down(args, later).await;
            assert!(!success, "{args:?}: {text}");
            assert!(text.contains(why), "{args:?}: {text}");
            assert!(
                !text.contains("Successfully stopped Bourse"),
                "{args:?}: {text}"
            );
        }
    }
}

/// Users cannot stop a VIP rental: `--all` says so and does not count it as a failure
#[tokio::test(flavor = "multi_thread")]
async fn down_all_skips_vip_rentals() {
    let none = || ResponseTemplate::new(200).set_body_json(listed(&[]));
    let (success, text) = down_with(&["--all"], &[], none(), &["v1"]).await;
    assert!(success, "{text}");
    assert_eq!(
        text.matches("Skipped VIP rental 'box-v1'").count(),
        2,
        "{text}"
    );
    assert!(!text.contains("No active rentals found"), "{text}");

    // The others are still stopped
    let (success, text) = down_with(&["--all"], &["r1"], none(), &["v1"]).await;
    assert!(success, "{text}");
    assert!(text.contains("Skipped VIP rental 'box-v1'"), "{text}");
    assert!(
        text.contains("Successfully stopped Bourse rental 'box-r1'"),
        "{text}"
    );

    let (success, text) = down_with(&["--all"], &[], none(), &[]).await;
    assert!(success, "{text}");
    assert!(text.contains("No active rentals found"), "{text}");
}
