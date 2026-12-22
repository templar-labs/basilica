//! Handlers for public deployment metadata enrollment

use crate::error::CliError;
use crate::output::{print_info, print_success};
use crate::progress::{complete_spinner_and_clear, create_spinner};
use basilica_sdk::BasilicaClient;

/// Handle the enroll-metadata subcommand.
///
/// With no flags: display current enrollment status.
/// With --enable: enable metadata enrollment.
/// With --disable: disable metadata enrollment.
pub async fn handle_enroll_metadata(
    client: &BasilicaClient,
    resolved: &super::helpers::ResolvedDeployment,
    enable: bool,
    disable: bool,
) -> Result<(), CliError> {
    if !enable && !disable {
        return show_enrollment_status(client, resolved).await;
    }

    let display = &resolved.display_name;
    let enabled = enable;
    let action_word = if enabled { "Enabling" } else { "Disabling" };
    let spinner = create_spinner(&format!(
        "{} metadata enrollment for '{}'...",
        action_word, display
    ));

    let result = client
        .enroll_metadata(&resolved.instance_name, enabled)
        .await;
    complete_spinner_and_clear(spinner);

    // Every non-2xx answer is an error, 409 Conflict included: nothing was
    // written, so the command must exit non-zero (#4173). main prints the
    // API message on stderr and exits 1.
    let response = result.map_err(CliError::Api)?;

    if response.public_metadata {
        print_success(&format!(
            "Public metadata enrollment enabled for '{}'",
            display
        ));
        println!("  Anyone can now check what this deployment runs with:");
        println!("  basilica deploy metadata {}", resolved.instance_name);
    } else {
        print_success(&format!(
            "Public metadata enrollment disabled for '{}'",
            display
        ));
    }
    Ok(())
}

/// Display current enrollment status.
async fn show_enrollment_status(
    client: &BasilicaClient,
    resolved: &super::helpers::ResolvedDeployment,
) -> Result<(), CliError> {
    let spinner = create_spinner(&format!(
        "Checking enrollment status for '{}'...",
        resolved.display_name
    ));
    let result = client.get_enrollment_status(&resolved.instance_name).await;
    complete_spinner_and_clear(spinner);

    let response = result.map_err(CliError::Api)?;

    if response.public_metadata {
        println!("Public Metadata: Enrolled");
        println!("  Metadata is publicly visible, so anyone can check what this deployment runs.");
    } else {
        println!("Public Metadata: Not enrolled");
        println!("  Use --enable to opt-in to public metadata exposure.");
    }

    Ok(())
}

/// Handle the metadata subcommand (unauthenticated public lookup).
pub async fn handle_get_public_metadata(
    base_url: &str,
    name: &str,
    json: bool,
) -> Result<(), CliError> {
    let spinner = create_spinner(&format!("Fetching public metadata for '{}'...", name));

    let url = format!(
        "{}/public/deployments/{}/metadata",
        base_url,
        urlencoding::encode(name)
    );
    let http_client = reqwest::Client::new();
    let response =
        http_client.get(&url).send().await.map_err(|e| {
            CliError::Internal(color_eyre::eyre::eyre!("HTTP request failed: {}", e))
        })?;

    complete_spinner_and_clear(spinner);

    if !response.status().is_success() {
        if response.status() == reqwest::StatusCode::NOT_FOUND {
            print_info(&format!(
                "No public metadata found for '{}'. The deployment may not exist or metadata enrollment is not enabled.",
                name
            ));
            return Ok(());
        }
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        return Err(CliError::Internal(color_eyre::eyre::eyre!(
            "API returned {}: {}",
            status,
            body
        )));
    }

    let metadata: basilica_sdk::types::PublicDeploymentMetadataResponse =
        response.json().await.map_err(|e| {
            CliError::Internal(color_eyre::eyre::eyre!("Failed to parse response: {}", e))
        })?;

    if json {
        crate::output::json_output(&metadata)?;
    } else {
        println!(
            "Public Deployment Metadata: {}",
            super::helpers::display_name(&metadata.friendly_name, &metadata.instance_name)
        );
        println!();
        println!("  Image:    {}:{}", metadata.image, metadata.image_tag);
        println!("  ID:       {}", metadata.id);
        println!("  State:    {}", metadata.state);
        println!(
            "  Replicas: {}/{}",
            metadata.replicas.ready, metadata.replicas.desired
        );
        println!("  Uptime:   {}", format_uptime(metadata.uptime_seconds));
    }

    Ok(())
}

/// Format seconds into a human-readable duration string.
fn format_uptime(seconds: u64) -> String {
    let days = seconds / 86400;
    let hours = (seconds % 86400) / 3600;
    let minutes = (seconds % 3600) / 60;

    if days > 0 {
        format!("{}d {}h {}m", days, hours, minutes)
    } else if hours > 0 {
        format!("{}h {}m", hours, minutes)
    } else {
        format!("{}m", minutes)
    }
}

#[cfg(test)]
mod tests {
    use super::handle_enroll_metadata;
    use crate::cli::handlers::deploy::helpers::ResolvedDeployment;
    use crate::error::CliError;
    use crate::output::{render_error, RenderMode};
    use basilica_sdk::error::ApiError;
    use basilica_sdk::{BasilicaClient, ClientBuilder};
    use serde_json::json;
    use wiremock::matchers::{body_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const CONFLICT_MESSAGE: &str = "deployment is being deleted; retry after the delete finishes";

    fn client_for(server: &MockServer) -> BasilicaClient {
        ClientBuilder::default()
            .base_url(server.uri())
            .with_tokens("test-token", "refresh-token")
            .build()
            .unwrap()
    }

    fn resolved() -> ResolvedDeployment {
        ResolvedDeployment {
            instance_name: "my-app".to_string(),
            display_name: "my-app".to_string(),
        }
    }

    async fn mount_enroll_answer(server: &MockServer, enabled: bool, answer: ResponseTemplate) {
        Mock::given(method("POST"))
            .and(path("/deployments/my-app/enroll-metadata"))
            .and(body_json(json!({ "enabled": enabled })))
            .respond_with(answer)
            .expect(1)
            .mount(server)
            .await;
    }

    fn conflict_answer() -> ResponseTemplate {
        ResponseTemplate::new(409).set_body_json(json!({
            "error": {
                "code": "BASILICA_API_CONFLICT",
                "message": CONFLICT_MESSAGE,
                "timestamp": "2026-12-15T00:00:00Z",
                "retryable": false
            }
        }))
    }

    /// #4173: a 409 means nothing was written. Before the fix the handler
    /// printed the conflict and returned `Ok(())`, so the process exited 0
    /// and `unwrap_err` below panicked. Now the error reaches main, which
    /// prints the API message on stderr and exits with `exit_code()`.
    #[tokio::test]
    async fn enroll_metadata_conflict_exits_non_zero_and_prints_the_message() {
        for enabled in [true, false] {
            let server = MockServer::start().await;
            mount_enroll_answer(&server, enabled, conflict_answer()).await;
            let client = client_for(&server);

            let err = handle_enroll_metadata(&client, &resolved(), enabled, !enabled)
                .await
                .unwrap_err();

            match &err {
                CliError::Api(ApiError::Conflict { message }) => {
                    assert_eq!(message.as_str(), CONFLICT_MESSAGE);
                }
                other => panic!("expected a conflict error, got {other:?}"),
            }
            assert_ne!(err.exit_code(), 0);

            let mut human = Vec::new();
            render_error(&err, RenderMode::Human, &mut human).unwrap();
            let human = String::from_utf8(human).unwrap();
            assert!(human.contains(CONFLICT_MESSAGE), "{human}");

            let mut machine = Vec::new();
            render_error(&err, RenderMode::Json, &mut machine).unwrap();
            let machine: serde_json::Value = serde_json::from_slice(&machine).unwrap();
            assert_eq!(machine["error"], "cli_error");
            let rendered = machine["message"].as_str().unwrap();
            assert!(rendered.contains(CONFLICT_MESSAGE), "{rendered}");
        }
    }

    /// Any other non-2xx answer also fails the command (it already did;
    /// this pins that the fix kept it so).
    #[tokio::test]
    async fn enroll_metadata_other_error_answers_exit_non_zero() {
        for status in [400, 404, 500] {
            let server = MockServer::start().await;
            let answer = ResponseTemplate::new(status).set_body_json(json!({
                "error": {
                    "code": "BASILICA_API_ERROR",
                    "message": "refused",
                    "timestamp": "2026-12-15T00:00:00Z",
                    "retryable": false
                }
            }));
            mount_enroll_answer(&server, true, answer).await;
            let client = client_for(&server);

            let err = handle_enroll_metadata(&client, &resolved(), true, false)
                .await
                .unwrap_err();

            assert!(matches!(err, CliError::Api(_)), "{status}: {err:?}");
            assert_ne!(err.exit_code(), 0, "{status}");
        }
    }

    #[tokio::test]
    async fn enroll_metadata_success_returns_ok() {
        for enabled in [true, false] {
            let server = MockServer::start().await;
            let answer =
                ResponseTemplate::new(200).set_body_json(json!({ "publicMetadata": enabled }));
            mount_enroll_answer(&server, enabled, answer).await;
            let client = client_for(&server);

            handle_enroll_metadata(&client, &resolved(), enabled, !enabled)
                .await
                .unwrap();
        }
    }
}
