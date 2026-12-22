use crate::auth::{should_use_device_flow, AuthError};
use crate::cli::{commands::Commands, handlers};
use crate::config::CliConfig;
use crate::error::CliError;
use crate::interactive::gate::{self, Interactivity};
use clap::builder::styling::AnsiColor;
use clap::builder::Styles;
use clap::{Parser, ValueHint};
use clap_verbosity_flag::Verbosity;
use console::Term;
use etcetera::{choose_base_strategy, BaseStrategy};
use std::path::{Path, PathBuf};

// Styles are disabled by default in clap v4, this are styles used in clap v3
const USAGE_STYLES: Styles = Styles::styled()
    .header(AnsiColor::Yellow.on_default())
    .usage(AnsiColor::Green.on_default())
    .literal(AnsiColor::Green.on_default())
    .placeholder(AnsiColor::Green.on_default());

/// Basilica CLI - Unified GPU rental and network management
#[derive(Parser, Debug)]
#[clap(styles = USAGE_STYLES)]
#[command(
    name = "basilica",
    author = "Basilica Team",
    version,
    about = "Basilica CLI - Unified GPU rental and network management",
    long_about = "Unified command-line interface for Basilica GPU compute marketplace.

QUICK START:
  basilica login                    # Login and authentication
  basilica up <spec>                # Start GPU rental with specification
  basilica exec <uid> \"python train.py\"  # Run your code
  basilica down <uid>               # Terminate specific rental

GPU RENTAL:
  basilica ls                       # List available GPUs with pricing
  basilica ps                       # List active rentals
  basilica status <uid>             # Check rental status
  basilica logs <uid>               # Stream logs
  basilica ssh <uid>                # SSH into instance
  basilica cp <src> <dst>           # Copy files

AUTHENTICATION:
  basilica login                    # Log in to Basilica
  basilica login --device-code      # Log in using device flow
  basilica logout                   # Log out of Basilica

AUTH TOKEN MANAGEMENT:
  basilica tokens create <name>     # Create API token
  basilica tokens create <name> --inference  # Create signed inference key
  basilica tokens list              # List API tokens
  basilica tokens revoke <name>     # Revoke API token

FUND MANAGEMENT:
  basilica fund                     # Buy credits with a card (asks for the amount)
  basilica fund --usd 25            # Buy $25 of credits with a card
  basilica fund list --limit 100    # List card payments
"
)]
pub struct Args {
    /// Configuration file path
    #[arg(short, long, global = true, value_hint = ValueHint::FilePath)]
    pub config: Option<PathBuf>,

    #[command(flatten)]
    pub verbosity: Verbosity,

    /// Output format as JSON
    #[arg(long, global = true)]
    pub json: bool,

    /// Subcommand to execute
    #[command(subcommand)]
    pub command: Commands,
}

impl Args {
    /// Execute the CLI command
    pub async fn run(self) -> Result<(), CliError> {
        // Load config using the common loader pattern
        let config = if let Some(path) = &self.config {
            let expanded_path = expand_tilde(path);
            CliConfig::load_from_file(&expanded_path)?
        } else {
            CliConfig::load()?
        };

        // Check if command requires authentication and handle auto-login if needed
        if self.command.requires_auth() {
            self.execute_with_auth_retry(&config).await
        } else {
            self.execute_command(&config).await
        }
    }

    /// Execute command with automatic login retry on authentication failure
    async fn execute_with_auth_retry(&self, config: &CliConfig) -> Result<(), CliError> {
        // First attempt to execute the command
        match self.execute_command(config).await {
            Err(err) => {
                // Only a login_required error gets past this
                let reason = login_reason(err, self.json, gate::current())?;

                // Inform user we need to authenticate
                if let Some(reason) = reason {
                    println!("{reason}");
                }
                println!("You need to authenticate to continue.");
                println!();

                // Determine whether to use device flow based on environment
                let use_device_flow = should_use_device_flow();

                // Attempt login without showing command suggestions
                handlers::auth::handle_login_with_options(use_device_flow, config, false).await?;

                // Clear the login output lines (approximately 8 lines without suggestions)
                // Lines: "You need to auth" + empty + banner + empty + success + empty + SSH key messages
                let term = Term::stdout();
                let _ = term.clear_last_lines(6);

                // After successful login, retry the original command
                self.execute_command(config).await
            }
            Ok(result) => Ok(result),
        }
    }

    /// Execute the actual command
    async fn execute_command(&self, config: &CliConfig) -> Result<(), CliError> {
        match &self.command {
            Commands::Login { device_code } => {
                handlers::auth::handle_login(*device_code, config).await?;
            }
            Commands::Logout => handlers::auth::handle_logout(config).await?,
            #[cfg(debug_assertions)]
            Commands::TestAuth { api } => {
                if *api {
                    handlers::test_auth::handle_test_api_auth(config).await?;
                } else {
                    handlers::test_auth::handle_test_auth(config).await?;
                }
            }

            // GPU rental operations
            Commands::Ls {
                gpu_type,
                filters,
                compute,
                output,
            } => {
                let output = crate::cli::commands::ResolvedOutput::resolve(self.json, *output)
                    .map_err(|message| CliError::Internal(color_eyre::eyre::eyre!(message)))?;
                handlers::gpu_rental::handle_ls(
                    gpu_type.clone(),
                    filters.clone(),
                    *compute,
                    output,
                    config,
                )
                .await?;
            }
            Commands::Up {
                target,
                options,
                compute,
            } => {
                handlers::gpu_rental::handle_up(target.clone(), options.clone(), *compute, config)
                    .await?;
            }
            Commands::Ps {
                compute,
                filters,
                output,
            } => {
                let output = crate::cli::commands::ResolvedOutput::resolve(self.json, *output)
                    .map_err(|message| CliError::Internal(color_eyre::eyre::eyre!(message)))?;
                handlers::gpu_rental::handle_ps(filters.clone(), *compute, output, config).await?;
            }
            Commands::Status { target } => {
                handlers::gpu_rental::handle_status(target.clone(), self.json, config).await?;
            }
            Commands::Logs { target, options } => {
                handlers::gpu_rental::handle_logs(target.clone(), options.clone(), config).await?;
            }
            Commands::Down {
                target,
                compute,
                all,
            } => {
                handlers::gpu_rental::handle_down(target.clone(), *compute, *all, config).await?;
            }
            Commands::Restart { target } => {
                handlers::gpu_rental::handle_restart(target.clone(), config).await?;
            }
            Commands::Exec {
                command,
                target,
                timeout,
            } => {
                handlers::gpu_rental::handle_exec(
                    target.clone(),
                    command.clone(),
                    *timeout,
                    config,
                )
                .await?;
            }
            Commands::Ssh { target, options } => {
                handlers::gpu_rental::handle_ssh(target.clone(), options.clone(), config).await?;
            }
            Commands::Cp {
                source,
                destination,
            } => {
                handlers::gpu_rental::handle_cp(source.clone(), destination.clone(), config).await?
            }

            // Token management
            Commands::Tokens { action } => {
                use crate::cli::commands::TokenAction;
                use crate::client::create_client;

                let list_output = match action {
                    TokenAction::List { output } => Some(
                        crate::cli::commands::ResolvedOutput::resolve(self.json, *output).map_err(
                            |message| CliError::Internal(color_eyre::eyre::eyre!(message)),
                        )?,
                    ),
                    _ => None,
                };

                // Create client with file-based auth (JWT required for token management)
                let client = create_client(config).await?;

                match action {
                    TokenAction::Create {
                        name,
                        inference,
                        trust_mode,
                        expires_in,
                    } => {
                        let options =
                            inference.then_some(handlers::tokens::InferenceCreateOptions {
                                trust_mode: *trust_mode,
                                expires_in: *expires_in,
                            });
                        handlers::tokens::handle_create_token(&client, name.clone(), options)
                            .await?;
                    }
                    TokenAction::List { .. } => {
                        handlers::tokens::handle_list_tokens(
                            &client,
                            list_output.unwrap_or(crate::cli::commands::ResolvedOutput::Auto),
                        )
                        .await?;
                    }
                    TokenAction::Revoke { name, yes } => {
                        handlers::tokens::handle_revoke_token(&client, name.clone(), *yes).await?;
                    }
                }
            }

            // SSH key management
            Commands::SshKeys { action } => {
                use crate::cli::commands::SshKeyAction;
                use crate::client::create_client;

                // Create client with file-based auth (JWT required for SSH key management)
                let client = create_client(config).await?;

                match action {
                    SshKeyAction::Add { name, file } => {
                        handlers::ssh_keys::handle_add_ssh_key(&client, name.clone(), file.clone())
                            .await?;
                    }
                    SshKeyAction::List => {
                        handlers::ssh_keys::handle_list_ssh_keys(&client, self.json).await?;
                    }
                    SshKeyAction::Delete { yes } => {
                        handlers::ssh_keys::handle_delete_ssh_key(&client, *yes).await?;
                    }
                }
            }

            // Bourse provider management
            Commands::Provider { action } => {
                use crate::client::create_client;

                handlers::provider::require_enabled()?;
                // Payout-address changes need a verified human session (JWT)
                let client = create_client(config).await?;
                handlers::provider::handle_provider(&client, action, self.json).await?;
            }

            // Fund management
            Commands::Fund { action, usd } => {
                use crate::cli::commands::FundAction;
                use crate::client::create_authenticated_client;

                let list_output = match action {
                    Some(FundAction::List { output, .. }) => Some(
                        crate::cli::commands::ResolvedOutput::resolve(self.json, *output).map_err(
                            |message| CliError::Internal(color_eyre::eyre::eyre!(message)),
                        )?,
                    ),
                    None => None,
                };

                if action.is_none() {
                    handlers::fund::validate(*usd, self.json)?;
                }

                // Create authenticated client
                let client = create_authenticated_client(config).await?;

                match action {
                    None => {
                        handlers::fund::card::handle_card_funding(&client, *usd, self.json).await?;
                    }
                    Some(FundAction::List {
                        limit,
                        offset,
                        output: _,
                    }) => {
                        handlers::fund::list::handle_list_payments(
                            &client,
                            *limit,
                            *offset,
                            list_output.unwrap_or(crate::cli::commands::ResolvedOutput::Auto),
                        )
                        .await?;
                    }
                }
            }

            // Balance check
            Commands::Balance => {
                use crate::client::create_authenticated_client;

                // Create authenticated client
                let client = create_authenticated_client(config).await?;

                handlers::balance::handle_check_balance(&client, self.json).await?;
            }

            // Deploy command
            Commands::Deploy(cmd) => {
                let mut cmd = *cmd.clone();
                cmd.json |= self.json;
                handlers::deploy::handle_deploy(cmd, config).await?;
            }

            // Distributed training (`basilica train ...`).
            Commands::Train(cmd) => {
                handlers::train::handle_train(*cmd.clone(), config).await?;
            }

            // Volume management
            Commands::Volumes { action } => {
                use crate::cli::commands::VolumeAction;
                use crate::client::create_client;

                let list_output = match action {
                    VolumeAction::List { output } => Some(
                        crate::cli::commands::ResolvedOutput::resolve(self.json, *output).map_err(
                            |message| CliError::Internal(color_eyre::eyre::eyre!(message)),
                        )?,
                    ),
                    _ => None,
                };

                // Create client with file-based auth (JWT required for volume management)
                let client = create_client(config).await?;

                match action {
                    VolumeAction::Create {
                        name,
                        size,
                        provider,
                        region,
                        description,
                    } => {
                        handlers::volumes::handle_create_volume(
                            &client,
                            name.clone(),
                            *size,
                            provider.clone(),
                            region.clone(),
                            description.clone(),
                            self.json,
                        )
                        .await?;
                    }
                    VolumeAction::List { .. } => {
                        handlers::volumes::handle_list_volumes(
                            &client,
                            list_output.unwrap_or(crate::cli::commands::ResolvedOutput::Auto),
                        )
                        .await?;
                    }
                    VolumeAction::Delete { volume, yes } => {
                        handlers::volumes::handle_delete_volume(
                            &client,
                            volume.clone(),
                            *yes,
                            self.json,
                        )
                        .await?;
                    }
                    VolumeAction::Attach { volume, rental } => {
                        handlers::volumes::handle_attach_volume(
                            &client,
                            volume.clone(),
                            rental.clone(),
                            self.json,
                        )
                        .await?;
                    }
                    VolumeAction::Detach { volume, yes } => {
                        handlers::volumes::handle_detach_volume(
                            &client,
                            volume.clone(),
                            *yes,
                            self.json,
                        )
                        .await?;
                    }
                }
            }

            Commands::Skills(cmd) => {
                handlers::skills::handle_skills(cmd.clone()).await?;
            }

            Commands::Sandbox(cmd) => {
                handlers::sandbox::handle_sandbox(*cmd.clone(), self.json, config).await?;
            }

            // Upgrade command is handled in main.rs before entering async runtime
            Commands::Upgrade { .. } => {
                unreachable!("Upgrade command should be handled in main.rs")
            }
        }
        Ok(())
    }
}

/// Decide whether to answer `err` with an interactive login. `Ok` means start
/// one, with the reason the saved login stopped working if there is one; `Err`
/// is the error to report instead.
fn login_reason(
    err: CliError,
    json: bool,
    interactivity: Interactivity,
) -> Result<Option<String>, CliError> {
    let reason = match err {
        // The login server refused the user, who has to act on its message first
        // (for example verify their email): a new login would be refused too.
        err @ CliError::Auth(AuthError::AuthorizationDenied(_)) => return Err(err),
        CliError::Auth(AuthError::InvalidToken(reason)) => Some(reason),
        CliError::Auth(_) => None,
        err => return Err(err),
    };

    // In non-interactive mode, never start an OAuth flow: the callback server /
    // device flow will block on user action (300s timeout). Surface a structured
    // error instead. The same goes for an expired login under `--json`, because
    // the login prints its own text to stdout.
    if interactivity == Interactivity::NonInteractive || (json && reason.is_some()) {
        return Err(CliError::MissingPrerequisite {
            field: "authentication".into(),
            hint: match reason {
                Some(reason) => format!(
                    "{reason} On headless hosts use `basilica login --device-code`, or set BASILICA_API_TOKEN."
                ),
                None => "Not authenticated. Run `basilica login` (or `basilica login --device-code` on headless hosts), or set BASILICA_API_TOKEN.".into(),
            },
        });
    }
    Ok(reason)
}

/// Expand tilde (~) in file paths to home directory
fn expand_tilde(path: &Path) -> PathBuf {
    if let Some(path_str) = path.to_str() {
        if let Some(stripped) = path_str.strip_prefix("~/") {
            if let Ok(strategy) = choose_base_strategy() {
                return strategy.home_dir().join(stripped);
            }
        }
    }
    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use Interactivity::{Interactive, NonInteractive};

    fn expired() -> CliError {
        AuthError::InvalidToken("the login expired.".to_string()).into()
    }

    fn assert_prerequisite(result: Result<Option<String>, CliError>, text: &str) {
        match result {
            Err(CliError::MissingPrerequisite { field, hint }) => {
                assert_eq!(field, "authentication");
                assert!(hint.starts_with(text), "{hint}");
            }
            other => panic!("expected a missing prerequisite, got {other:?}"),
        }
    }

    #[test]
    fn refused_users_are_not_sent_into_another_login() {
        for (json, mode) in [(false, Interactive), (true, NonInteractive)] {
            let err = AuthError::AuthorizationDenied("verify your email".to_string()).into();
            assert!(matches!(
                login_reason(err, json, mode),
                Err(CliError::Auth(AuthError::AuthorizationDenied(_)))
            ));
        }
    }

    #[test]
    fn an_expired_login_starts_a_new_one_only_for_a_person() {
        let reason = login_reason(expired(), false, Interactive).unwrap();
        assert_eq!(reason.as_deref(), Some("the login expired."));
        assert_prerequisite(
            login_reason(expired(), true, Interactive),
            "the login expired.",
        );
        assert_prerequisite(
            login_reason(expired(), false, NonInteractive),
            "the login expired.",
        );
    }

    #[test]
    fn a_missing_login_behaves_as_before() {
        for json in [false, true] {
            let err = || CliError::from(AuthError::UserNotLoggedIn);
            assert!(matches!(login_reason(err(), json, Interactive), Ok(None)));
            assert_prerequisite(
                login_reason(err(), json, NonInteractive),
                "Not authenticated.",
            );
        }
    }

    #[test]
    fn other_errors_are_passed_on() {
        let err = CliError::InvalidProvider("x".to_string());
        assert!(matches!(
            login_reason(err, false, Interactive),
            Err(CliError::InvalidProvider(_))
        ));
    }
}
