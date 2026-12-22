//! `basilica fund list`: show card payment history.

use basilica_sdk::types::ListCardPurchasesResponse;
use basilica_sdk::BasilicaClient;
use color_eyre::Result as EyreResult;
use console::style;
use serde::Serialize;

use crate::{
    error::CliError,
    output::{json_output, print_info, table_output},
    progress::{complete_spinner_and_clear, complete_spinner_error, create_spinner},
};

pub async fn handle_list_payments(
    client: &BasilicaClient,
    limit: u32,
    offset: u32,
    output: crate::cli::commands::ResolvedOutput,
) -> EyreResult<(), CliError> {
    let spinner = create_spinner("Loading payment history...");
    let limit = i32::try_from(limit).unwrap_or(i32::MAX);
    let offset = i32::try_from(offset).unwrap_or(i32::MAX);
    let card_purchases = match client.list_card_purchases(Some(limit), Some(offset)).await {
        Ok(response) => {
            complete_spinner_and_clear(spinner);
            response
        }
        Err(err) => {
            complete_spinner_error(spinner, "Failed to load payment history");
            return Err(CliError::Api(err));
        }
    };

    if output.is_json() {
        json_output(&PaymentHistoryJson { card_purchases })?;
    } else if card_purchases.purchases.is_empty() {
        print_empty_state();
    } else {
        table_output::display_card_purchases(&card_purchases, output)?;
    }
    Ok(())
}

fn print_empty_state() {
    print_info("No card payments found for your account");
    println!();
    println!("{}", style("Quick Commands:").cyan().bold());
    println!(
        "  {} {}",
        style("basilica fund").yellow().bold(),
        style("- Add credits with a card").dim()
    );
    println!(
        "  {} {}",
        style("basilica balance").yellow().bold(),
        style("- Show your current credit balance").dim()
    );
}

/// The purchases stay under `card_purchases`, where scripts already read them.
#[derive(Serialize)]
struct PaymentHistoryJson {
    card_purchases: ListCardPurchasesResponse,
}
