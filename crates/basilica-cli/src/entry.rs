//! Process entry point shared by the `tplr` and `basilica` binaries.
//!
//! The CLI is `tplr`. It still runs under its pre-rename names `basilica`
//! and `bs` (the installer keeps links with those names, and release
//! archives named `basilica-*` keep shipping for older installers and
//! `basilica upgrade`). Run under an old name it prints a one-line notice on
//! stderr, only when both stdout and stderr are terminals, never with
//! `--json`, and not at all when `TPLR_NO_DEPRECATION_WARNING` (or the
//! legacy `BASILICA_NO_DEPRECATION_WARNING`) is set.

use crate::cli::commands::Commands;
use crate::cli::Args;
use crate::update_check;
use clap::{CommandFactory, Parser};
use clap_complete::env::CompleteEnv;
use clap_verbosity_flag::{OffLevel, Verbosity, VerbosityFilter};
use color_eyre::eyre::{eyre, Result};
use std::ffi::OsStr;
use std::io::IsTerminal;
use std::path::Path;

/// The command name.
pub const CLI_NAME: &str = "tplr";

/// Pre-rename command names that keep working.
pub const LEGACY_CLI_NAMES: &[&str] = &["basilica", "bs"];

/// Suppresses the notice printed when the CLI runs under a legacy name.
pub const NO_DEPRECATION_WARNING_ENV: &str = "TPLR_NO_DEPRECATION_WARNING";

/// The name the process was started as (`argv[0]` without directory or
/// `.exe`), or [`CLI_NAME`] when it cannot be determined.
pub fn invoked_name(argv0: Option<&OsStr>) -> String {
    argv0
        .map(Path::new)
        .and_then(Path::file_stem)
        .and_then(OsStr::to_str)
        .filter(|name| !name.is_empty())
        .unwrap_or(CLI_NAME)
        .to_string()
}

/// Whether `name` is one of the pre-rename command names.
pub fn is_legacy_name(name: &str) -> bool {
    LEGACY_CLI_NAMES.contains(&name)
}

/// Everything [`deprecation_notice`] decides on, so it can be tested.
#[derive(Debug, Clone, Copy)]
pub struct NoticeContext<'a> {
    pub invoked_as: &'a str,
    pub json: bool,
    pub stdout_is_terminal: bool,
    pub stderr_is_terminal: bool,
    pub suppressed: bool,
}

/// The notice to print on stderr, if any.
pub fn deprecation_notice(ctx: NoticeContext<'_>) -> Option<String> {
    if !is_legacy_name(ctx.invoked_as)
        || ctx.json
        || ctx.suppressed
        || !ctx.stdout_is_terminal
        || !ctx.stderr_is_terminal
    {
        return None;
    }
    Some(format!(
        "note: `{old}` is now `{CLI_NAME}`; `{old}` keeps working. Use `{CLI_NAME}` (reinstall with \
         `curl -sSL https://tplr.ai/install.sh | bash` if it is not found), or set \
         {NO_DEPRECATION_WARNING_ENV}=1 to hide this.",
        old = ctx.invoked_as
    ))
}

fn print_deprecation_notice(invoked_as: &str, json: bool) {
    let ctx = NoticeContext {
        invoked_as,
        json,
        stdout_is_terminal: std::io::stdout().is_terminal(),
        stderr_is_terminal: std::io::stderr().is_terminal(),
        suppressed: basilica_sdk::env::is_present(NO_DEPRECATION_WARNING_ENV),
    };
    if let Some(notice) = deprecation_notice(ctx) {
        eprintln!("{}", console::style(notice).dim());
    }
}

/// Run the CLI. Called by every binary of the crate.
pub fn main() -> Result<()> {
    let invoked_as = invoked_name(std::env::args_os().next().as_deref());

    // Shell completions first (before argument parsing). Completions are
    // registered under the name the shell setup used (`COMPLETE=bash tplr`,
    // or `basilica` from shell setup written by older installers).
    CompleteEnv::with_factory(Args::command)
        .bin(invoked_as.clone())
        .complete();

    let args = Args::parse();
    print_deprecation_notice(&invoked_as, args.json);

    // Handle upgrade command WITHOUT Tokio runtime to avoid conflicts with self_update
    if let Commands::Upgrade { version, dry_run } = &args.command {
        use crate::cli::handlers;

        color_eyre::config::HookBuilder::default()
            .display_location_section(false)
            .display_env_section(false)
            .install()?;

        return handlers::upgrade::handle_upgrade(version.clone(), *dry_run).map_err(|e| match e {
            crate::CliError::Internal(report) => report,
            other => eyre!("{}", other),
        });
    }

    run_async(args)
}

#[tokio::main]
async fn run_async(args: Args) -> Result<()> {
    // Check cache for updates and show notification if a new version is available
    // This must happen BEFORE running the command to ensure notification appears first
    update_check::check_cache_and_show_notification();

    // Start background check for updates (non-blocking, will update cache for next run)
    update_check::check_and_notify_update();

    // Configure color-eyre with custom settings
    // Disable location display (file paths and line numbers)
    color_eyre::config::HookBuilder::default()
        .display_location_section(false)
        .display_env_section(false)
        .install()?;

    match args.verbosity.filter() {
        VerbosityFilter::Off | VerbosityFilter::Error => {}
        _ => {
            std::env::set_var("RUST_LIB_BACKTRACE", "1");
        }
    }

    // The CLI's own log target.
    let default_filter = format!("{CLI_NAME}=error");
    // The WebSocket library logs the sandbox upgrade request, token included,
    // at trace level: those targets stay off whatever RUST_LOG says.
    let forced: Vec<String> = basilica_sdk::sandbox::SENSITIVE_LOG_TARGETS
        .iter()
        .map(|target| format!("{target}=off"))
        .collect();
    let forced: Vec<&str> = forced.iter().map(String::as_str).collect();
    basilica_common::logging::init_logging_with_overrides(
        // disable verbosity by default for CLI, if needed it needs to be enabled with RUST_LOG
        &Verbosity::<OffLevel>::default(),
        CLI_NAME,
        &default_filter,
        &forced,
    )
    .map_err(|e| eyre!("Failed to initialize logging: {}", e))?;

    // Capture render-affecting flags before `args` is moved into `run()`.
    let json = args.json;

    // Run and handle errors explicitly to show suggestions
    if let Err(err) = args.run().await {
        let exit_code = err.exit_code();
        let mode = if json {
            crate::output::RenderMode::Json
        } else {
            crate::output::RenderMode::Human
        };
        let _ = crate::output::render_error(&err, mode, &mut std::io::stderr());
        std::process::exit(exit_code);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn ctx(invoked_as: &str) -> NoticeContext<'_> {
        NoticeContext {
            invoked_as,
            json: false,
            stdout_is_terminal: true,
            stderr_is_terminal: true,
            suppressed: false,
        }
    }

    #[test]
    fn invoked_name_strips_directory_and_extension() {
        let cases = [
            ("/home/u/.tplr/bin/tplr", "tplr"),
            ("/home/u/.basilica/bin/basilica", "basilica"),
            ("bs", "bs"),
            (r"C:\bin\basilica.exe", "basilica"),
        ];
        for (argv0, expected) in cases {
            let argv0 = OsString::from(argv0.replace('\\', "/"));
            assert_eq!(invoked_name(Some(&argv0)), expected);
        }
        assert_eq!(invoked_name(None), "tplr");
    }

    #[test]
    fn notice_only_for_legacy_names() {
        assert!(deprecation_notice(ctx("tplr")).is_none());
        assert!(deprecation_notice(ctx("anything-else")).is_none());
        let basilica = deprecation_notice(ctx("basilica")).expect("notice");
        assert!(basilica.contains("`basilica` is now `tplr`"));
        assert!(basilica.contains(NO_DEPRECATION_WARNING_ENV));
        assert!(!basilica.contains('\n'), "one line");
        assert!(deprecation_notice(ctx("bs"))
            .unwrap()
            .contains("`bs` is now `tplr`"));
    }

    #[test]
    fn notice_is_silent_for_json_pipes_and_when_suppressed() {
        let base = ctx("basilica");
        for quiet in [
            NoticeContext { json: true, ..base },
            NoticeContext {
                stdout_is_terminal: false,
                ..base
            },
            NoticeContext {
                stderr_is_terminal: false,
                ..base
            },
            NoticeContext {
                suppressed: true,
                ..base
            },
        ] {
            assert!(deprecation_notice(quiet).is_none(), "{quiet:?}");
        }
    }
}
