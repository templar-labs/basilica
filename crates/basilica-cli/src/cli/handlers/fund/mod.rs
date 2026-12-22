//! `basilica fund` command: fund the account with a card.

pub mod card;
pub mod list;

use std::io::IsTerminal;

use crate::error::CliError;

/// Reject a `basilica fund` that cannot proceed. Runs before login. Without
/// `--usd` the amount is prompted for when stdin is a TTY; otherwise
/// (including `--json` mode) it is required.
pub fn validate(amount_usd: Option<u32>, json: bool) -> Result<(), CliError> {
    check_request(amount_usd, !json && std::io::stdin().is_terminal())
}

fn check_request(amount_usd: Option<u32>, can_prompt: bool) -> Result<(), CliError> {
    if amount_usd.is_none() && !can_prompt {
        return Err(CliError::MissingInput {
            field: "amount".to_string(),
            hint: "pass --usd <amount> when stdin is not a TTY or --json is set".to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_fund_goes_to_card_when_it_can_prompt() {
        assert!(check_request(None, true).is_ok());
        assert!(check_request(Some(25), false).is_ok());
    }

    #[test]
    fn non_interactive_fund_requires_an_amount() {
        let err = check_request(None, false).unwrap_err();
        assert!(matches!(err, CliError::MissingInput { hint, .. } if hint.contains("--usd")));
    }
}
