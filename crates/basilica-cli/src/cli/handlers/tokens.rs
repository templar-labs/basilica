//! Token management handlers for the Templar CLI

use crate::cli::commands::TrustModeArg;
use crate::error::CliError;
use crate::output::{json_output, print_success, table_output};
use basilica_common::{ApiKeyName, ApiKeyNameError};
use basilica_sdk::TemplarClient;
use chrono::{DateTime, Datelike, TimeDelta, Utc};
use console::style;
use dialoguer::{theme::ColorfulTheme, Confirm, Input, Select};

/// Options for `tokens create --inference`.
#[derive(Debug, Clone, Default)]
pub struct InferenceCreateOptions {
    pub trust_mode: Option<TrustModeArg>,
    pub expires_in: Option<TimeDelta>,
}

/// Parse `--expires-in`: `^[1-9][0-9]*[hd]$`, and the expiry must be representable.
pub fn parse_expires_in(s: &str) -> Result<TimeDelta, String> {
    const USAGE: &str = "expected a positive number followed by h or d, for example 24h or 30d";
    let unit = s.chars().last().ok_or(USAGE)?;
    let digits = &s[..s.len() - unit.len_utf8()];
    let valid_digits = !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && !digits.starts_with('0');
    if !valid_digits || !matches!(unit, 'h' | 'd') {
        return Err(format!("invalid duration '{s}': {USAGE}"));
    }
    let count: i64 = digits
        .parse()
        .map_err(|_| format!("invalid duration '{s}': value is too large"))?;
    let delta = match unit {
        'h' => TimeDelta::try_hours(count),
        _ => TimeDelta::try_days(count),
    }
    .ok_or_else(|| format!("invalid duration '{s}': value is too large"))?;
    compute_expires_at(Utc::now(), delta)
        .ok_or_else(|| format!("invalid duration '{s}': expiry is too far in the future"))?;
    Ok(delta)
}

/// `now + delta`, or `None` when the result is not a valid RFC3339 year.
fn compute_expires_at(now: DateTime<Utc>, delta: TimeDelta) -> Option<DateTime<Utc>> {
    now.checked_add_signed(delta)
        .filter(|expires_at| expires_at.year() <= 9999)
}

/// Handle creating a new token
pub async fn handle_create_token(
    client: &TemplarClient,
    name: Option<String>,
    inference: Option<InferenceCreateOptions>,
) -> Result<(), CliError> {
    // Get name interactively if not provided
    let name = match name {
        Some(n) => {
            // Validate provided name
            ApiKeyName::new(n.clone()).map_err(|e| {
                CliError::Internal(color_eyre::eyre::eyre!(
                    "Invalid API key name: {}",
                    match e {
                        ApiKeyNameError::Empty => "Name cannot be empty",
                        ApiKeyNameError::TooLong => "Name too long (max 100 characters)",
                        ApiKeyNameError::InvalidCharacters =>
                            "Only alphanumeric characters, hyphens, and underscores are allowed",
                    }
                ))
            })?;
            n
        }
        None => {
            let theme = ColorfulTheme::default();
            let input: String = Input::with_theme(&theme)
                .with_prompt("Enter a name for this API key (letters, numbers, -, _ only)")
                .interact_text()
                .map_err(|e| CliError::Internal(e.into()))?;

            // Validate the input
            ApiKeyName::new(input.clone()).map_err(|e| {
                CliError::Internal(color_eyre::eyre::eyre!(
                    "Invalid API key name: {}",
                    match e {
                        ApiKeyNameError::Empty => "Name cannot be empty",
                        ApiKeyNameError::TooLong => "Name too long (max 100 characters)",
                        ApiKeyNameError::InvalidCharacters =>
                            "Only alphanumeric characters, hyphens, and underscores are allowed",
                    }
                ))
            })?;

            input
        }
    };

    // Check if we're at the limit
    let existing_keys = client.list_api_keys().await.map_err(CliError::Api)?;
    if existing_keys.len() >= 10 {
        if inference.is_some() {
            return Err(CliError::Internal(color_eyre::eyre::eyre!(
                "API key limit reached (10). Revoke an unused key before creating another."
            )));
        }
        println!(
            "{}",
            style("⚠️  You have reached the maximum number of API keys (10). Please delete one first.").yellow()
        );
        return Ok(());
    } else if existing_keys.len() >= 8 {
        println!(
            "{}",
            style(format!(
                "⚠️  You have {} API keys. Maximum allowed is 10.",
                existing_keys.len()
            ))
            .yellow()
        );
    }

    if let Some(options) = inference {
        let mode = options.trust_mode.unwrap_or(TrustModeArg::Key).into();
        let expiry = options
            .expires_in
            .map(|delta| {
                compute_expires_at(Utc::now(), delta).ok_or_else(|| {
                    CliError::Internal(color_eyre::eyre::eyre!("Expiry out of range"))
                })
            })
            .transpose()?;
        let response = client
            .create_inference_key(&name, mode, expiry)
            .await
            .map_err(CliError::Api)?;
        print_success("Inference key created. Save it now. It will only be shown once.");
        println!("Inference key: {}", response.token);
        return Ok(());
    }

    let response = client.create_api_key(&name).await.map_err(CliError::Api)?;

    // Display the key with clear formatting
    print_success("Token created successfully!");
    println!();
    println!("Token: {}", style(&response.token).cyan());
    println!();
    println!(
        "{}",
        style("⚠️  Save this token - it won't be shown again!")
            .yellow()
            .bold()
    );
    println!();
    println!("To use this token:");
    println!("export TPLR_API_TOKEN=\"{}\"", response.token);
    println!(
        "{}",
        style("(SDK releases before 0.37 read TPLR_API_TOKEN instead.)").dim()
    );

    Ok(())
}

/// Handle listing all tokens
pub async fn handle_list_tokens(
    client: &TemplarClient,
    output: crate::cli::commands::ResolvedOutput,
) -> Result<(), CliError> {
    let keys = client.list_api_keys().await.map_err(CliError::Api)?;

    if output.is_json() {
        json_output(&keys)?;
        return Ok(());
    }

    if keys.is_empty() {
        println!("No API keys exist.");
        println!(
            "Create one with: {} tokens create [name]",
            style("tplr").cyan()
        );
    } else {
        table_output::display_api_keys(&keys, output).map_err(|e| {
            CliError::Internal(color_eyre::eyre::eyre!("Failed to display API keys: {}", e))
        })?;
    }

    Ok(())
}

/// Handle revoking a token
pub async fn handle_revoke_token(
    client: &TemplarClient,
    name: Option<String>,
    skip_confirm: bool,
) -> Result<(), CliError> {
    // Get all keys
    let keys = client.list_api_keys().await.map_err(CliError::Api)?;

    if keys.is_empty() {
        println!("No API keys exist to revoke.");
        return Ok(());
    }

    // Determine which key to delete
    let key_name = match name {
        Some(n) => n,
        None => {
            // Interactive selection
            let options: Vec<String> = keys
                .iter()
                .map(|k| {
                    let last_used = k
                        .last_used_at
                        .map(|d| format!("last used: {}", d.format("%Y-%m-%d")))
                        .unwrap_or_else(|| "never used".to_string());
                    format!("{} ({})", k.name, last_used)
                })
                .collect();

            let theme = ColorfulTheme::default();
            let selection = Select::with_theme(&theme)
                .with_prompt("Select an API key to revoke")
                .items(&options)
                .default(0)
                .interact()
                .map_err(|e| CliError::Internal(e.into()))?;

            keys[selection].name.clone()
        }
    };

    // Confirm deletion if not skipped
    if !skip_confirm {
        let theme = ColorfulTheme::default();
        let confirmed = Confirm::with_theme(&theme)
            .with_prompt(format!("Are you sure you want to delete '{}'?", key_name))
            .default(false)
            .interact()
            .map_err(|e| CliError::Internal(e.into()))?;

        if !confirmed {
            println!("Deletion cancelled.");
            return Ok(());
        }
    }

    // Delete the specific token
    client
        .revoke_api_key(&key_name)
        .await
        .map_err(CliError::Api)?;

    println!(
        "{}",
        style(format!("✅ API key '{}' deleted successfully.", key_name)).green()
    );

    Ok(())
}

#[cfg(test)]
mod inference_tests {
    use crate::cli::{Args, Commands, TokenAction};
    use clap::Parser;

    #[test]
    fn inference_options_require_a_signed_key_and_a_valid_duration() {
        let parse = |args: &[&str]| {
            Args::try_parse_from(
                ["basilica", "tokens", "create"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
        };
        assert!(parse(&["--trust-mode", "account"]).is_err());
        assert!(parse(&["--expires-in", "1h"]).is_err());
        for invalid in ["0h", "-1d", "25m", "1", "100000000000d", ""] {
            assert!(parse(&["--inference", "--expires-in", invalid]).is_err());
        }
        let args = parse(&[
            "--inference",
            "--trust-mode",
            "account",
            "--expires-in",
            "2d",
        ])
        .unwrap();
        let Commands::Tokens {
            action:
                TokenAction::Create {
                    trust_mode,
                    expires_in,
                    ..
                },
        } = args.command
        else {
            panic!("expected tokens create");
        };
        assert_eq!(trust_mode, Some(super::TrustModeArg::Account));
        assert_eq!(expires_in, Some(chrono::TimeDelta::hours(48)));
    }

    #[test]
    fn inference_is_opt_in_only_for_token_creation() {
        for (args, signed) in [
            (vec!["basilica", "tokens", "create", "work"], false),
            (
                vec!["basilica", "tokens", "create", "work", "--inference"],
                true,
            ),
        ] {
            let parsed = Args::try_parse_from(args).unwrap();
            let Commands::Tokens {
                action:
                    TokenAction::Create {
                        name, inference, ..
                    },
            } = parsed.command
            else {
                panic!("expected tokens create");
            };
            assert_eq!(name.as_deref(), Some("work"));
            assert_eq!(inference, signed);
        }
        for action in ["list", "revoke"] {
            assert!(Args::try_parse_from(["basilica", "tokens", action, "--inference"]).is_err());
        }
    }
}
