//! Readable text for errors the login server (Auth0) returns.
//!
//! Shared with the CLI. Not part of the supported public API.

use super::types::AuthError;
use oauth2::{AsyncHttpClient, HttpClientError, HttpRequest, HttpResponse};
use reqwest::StatusCode;
use std::future::Future;
use std::pin::Pin;

/// Longest provider text shown to the user, in characters.
const MAX_PROVIDER_TEXT_CHARS: usize = 400;

const LOGIN_COMMAND: &str = "basilica login";

/// Whether an answer only means that the server cannot answer right now, so that
/// nothing in its body may be read as a verdict on the user.
///
/// True for 429 and every 5xx, with one exception: Auth0 answers a token refresh
/// that a post-login Action denies with status 500, `access_denied` and the
/// Action's message.
pub fn is_unavailable(status: StatusCode, body: &[u8]) -> bool {
    #[derive(serde::Deserialize)]
    struct OAuthError {
        error: String,
        error_description: String,
    }

    if status == StatusCode::INTERNAL_SERVER_ERROR {
        let denied = serde_json::from_slice::<OAuthError>(body).is_ok_and(|body| {
            body.error == "access_denied"
                && provider_description(Some(&body.error_description)).is_some()
        });
        return !denied;
    }
    status.is_server_error() || status == StatusCode::TOO_MANY_REQUESTS
}

/// Text for an [`is_unavailable`] answer.
pub fn unavailable_text(status: StatusCode) -> String {
    format!(
        "the login server is temporarily unavailable (HTTP {}). Try again shortly",
        status.as_u16()
    )
}

/// Why a token endpoint gave no answer about the user.
#[derive(Debug, thiserror::Error)]
pub enum TokenRequestError {
    #[error("{}", unavailable_text(*.0))]
    Unavailable(StatusCode),
    #[error(transparent)]
    Http(#[from] HttpClientError<reqwest::Error>),
}

/// Sends `oauth2` token requests, failing on an [`is_unavailable`] answer so that
/// its body is never read as an OAuth error about the user.
pub struct TokenHttpClient(pub reqwest::Client);

impl<'c> AsyncHttpClient<'c> for TokenHttpClient {
    type Error = TokenRequestError;
    type Future = Pin<Box<dyn Future<Output = Result<HttpResponse, Self::Error>> + Send + 'c>>;

    fn call(&'c self, request: HttpRequest) -> Self::Future {
        Box::pin(async move {
            let response = self.0.call(request).await?;
            if is_unavailable(response.status(), response.body()) {
                return Err(TokenRequestError::Unavailable(response.status()));
            }
            Ok(response)
        })
    }
}

/// Make provider-supplied text safe to print on a terminal.
///
/// Control characters (so escape sequences too) and invisible or
/// direction-changing characters become spaces, whitespace is collapsed to keep
/// the text on one line, and the length is bounded.
pub fn printable_provider_text(text: &str) -> String {
    let visible: String = text
        .chars()
        .map(|c| if is_unprintable(c) { ' ' } else { c })
        .collect();
    let line = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    match line.char_indices().nth(MAX_PROVIDER_TEXT_CHARS) {
        Some((end, _)) => format!("{}...", &line[..end]),
        None => line,
    }
}

fn is_unprintable(c: char) -> bool {
    c.is_control()
        || matches!(c,
            '\u{00AD}'
            | '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{2028}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{E0000}'..='\u{E007F}')
}

/// Whether an OAuth error code means the server refused this user. `access_denied`
/// is what an Auth0 Action denial sends; `unauthorized` is Auth0's own code for
/// the same thing (for example a blocked user).
pub fn is_refusal(code: &str) -> bool {
    matches!(code, "access_denied" | "unauthorized")
}

/// The provider's description made printable, or `None` when it says nothing.
pub fn provider_description(description: Option<&str>) -> Option<String> {
    description
        .map(printable_provider_text)
        .filter(|text| !text.is_empty())
}

/// Map an OAuth error response to a token refresh onto an [`AuthError`]:
///
/// - the user was refused: [`AuthError::AuthorizationDenied`]
/// - the saved login is no longer usable: [`AuthError::InvalidToken`]
/// - the server is temporarily unable to answer: [`AuthError::NetworkError`]
/// - anything else: [`AuthError::InvalidResponse`]
pub(super) fn refresh_error(code: &str, description: Option<&str>) -> AuthError {
    let description = provider_description(description);
    match code {
        code if is_refusal(code) => AuthError::AuthorizationDenied(with_login_step(
            description
                .unwrap_or_else(|| "The login server refused to renew your session".to_string()),
        )),
        "invalid_grant"
        | "login_required"
        | "interaction_required"
        | "consent_required"
        | "mfa_required" => AuthError::InvalidToken(with_login_step(match description {
            Some(text) => format!("Your saved login is no longer accepted: {text}"),
            None => "Your saved login is no longer accepted".to_string(),
        })),
        "server_error" | "temporarily_unavailable" | "too_many_requests" | "slow_down" => {
            AuthError::NetworkError(format!(
                "Token refresh failed: the login server is temporarily unavailable ({}). Try again shortly",
                code_and_description(code, description)
            ))
        }
        _ => AuthError::InvalidResponse(with_login_step(format!(
            "The login server rejected the token refresh ({})",
            code_and_description(code, description)
        ))),
    }
}

fn code_and_description(code: &str, description: Option<String>) -> String {
    let code = printable_provider_text(code);
    match description {
        Some(text) => format!("{code}: {text}"),
        None => code,
    }
}

/// Tell the user to log in again, unless the text already does.
fn with_login_step(text: String) -> String {
    if text.contains(LOGIN_COMMAND) {
        return text;
    }
    let text = text.trim_end_matches('.');
    format!("{text}. Run '{LOGIN_COMMAND}' to sign in again.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_text_cannot_control_the_terminal() {
        let text =
            printable_provider_text("\x1b]0;title\x07a\x1b[2Jb\r\nc\u{9b}1md\u{202e}e\u{200b}");
        assert_eq!(text, "]0;title a [2Jb c 1md e");
    }

    #[test]
    fn provider_text_is_bounded_on_a_character_boundary() {
        let text = printable_provider_text(&"é".repeat(MAX_PROVIDER_TEXT_CHARS + 1));
        assert_eq!(text, format!("{}...", "é".repeat(MAX_PROVIDER_TEXT_CHARS)));
        let exact = "é".repeat(MAX_PROVIDER_TEXT_CHARS);
        assert_eq!(printable_provider_text(&exact), exact);
    }

    #[test]
    fn blank_descriptions_count_as_missing() {
        assert_eq!(provider_description(None), None);
        assert_eq!(provider_description(Some(" \x1b\n")), None);
    }
}
