// Required Notice: Copyright (c) 2026 Orlando Jose Luque Moraira (Lander)
// Licensed under PolyForm Noncommercial 1.0.0 — see LICENSE file.

//! Lightweight GitHub release update checker.
//!
//! Checks the latest release tag from the GitHub API and compares it
//! with the current binary version. Designed to run in a background
//! thread so it never blocks startup.

use std::sync::mpsc;
use std::time::Duration;

use crate::http_client::{HttpClient, HttpRequest, UreqClient};

/// Information about an available update.
#[derive(Debug, Clone)]
pub struct UpdateInfo {
    /// Currently running version (e.g. "0.1.1").
    pub current: String,
    /// Latest release version on GitHub (e.g. "0.2.0").
    pub latest: String,
    /// URL to the release page.
    pub url: String,
}

const GITHUB_API_URL: &str =
    "https://api.github.com/repos/OrlandoLuque/ai_assistant/releases/latest";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(4);

/// Check GitHub releases for a newer version (blocking, with timeout).
///
/// Returns `Some(UpdateInfo)` if a newer version exists, `None` otherwise.
/// Silently returns `None` on any network or parsing error.
pub fn check_for_update(current_version: &str) -> Option<UpdateInfo> {
    check_for_update_with(&UreqClient, current_version)
}

/// [`check_for_update`] over another transport.
pub fn check_for_update_with(client: &dyn HttpClient, current_version: &str) -> Option<UpdateInfo> {
    let request = HttpRequest::get(GITHUB_API_URL)
        .header("User-Agent", "ai_assistant-update-checker")
        .timeout(REQUEST_TIMEOUT);
    let response = client.send(&request).ok()?;
    response.error_for_status().ok()?;
    let body = response.json().ok()?;
    let tag = body["tag_name"].as_str()?;
    let url = body["html_url"].as_str()?;

    let latest = tag.strip_prefix('v').unwrap_or(tag);

    if is_newer(latest, current_version) {
        Some(UpdateInfo {
            current: current_version.to_string(),
            latest: latest.to_string(),
            url: url.to_string(),
        })
    } else {
        None
    }
}

/// Whether a variable such as `AI_NO_EGRESS` is on: `1` or `true`.
pub(crate) fn is_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Spawn a background thread that checks for updates.
///
/// Returns a receiver that will contain an [`UpdateInfo`] if a newer
/// version is found. The receiver can be polled with `try_recv()`.
///
/// With `AI_NO_EGRESS=1` it asks nobody, and the receiver never has anything.
pub fn check_for_update_bg(current_version: &str) -> mpsc::Receiver<UpdateInfo> {
    let (tx, rx) = mpsc::channel();
    if is_on(std::env::var("AI_NO_EGRESS").ok().as_deref()) {
        return rx;
    }
    let version = current_version.to_string();
    std::thread::spawn(move || {
        if let Some(info) = check_for_update(&version) {
            let _ = tx.send(info);
        }
    });
    rx
}

/// Simple semver comparison: returns `true` if `latest` is strictly newer than `current`.
fn is_newer(latest: &str, current: &str) -> bool {
    let parse = |s: &str| -> (u32, u32, u32) {
        let parts: Vec<u32> = s.split('.').filter_map(|p| p.parse().ok()).collect();
        (
            parts.first().copied().unwrap_or(0),
            parts.get(1).copied().unwrap_or(0),
            parts.get(2).copied().unwrap_or(0),
        )
    };
    parse(latest) > parse(current)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_newer_release_is_told_and_a_refusal_is_not_one() {
        use crate::http_client::CannedHttpClient;
        let release = r#"{"tag_name":"v0.3.0","html_url":"https://x/r"}"#;
        let fine = CannedHttpClient::new(200, release);
        let found = check_for_update_with(&fine, "0.2.9").unwrap();
        assert_eq!(
            (found.latest.as_str(), found.url.as_str()),
            ("0.3.0", "https://x/r")
        );
        assert!(check_for_update_with(&fine, "0.3.0").is_none());
        let refusing = CannedHttpClient::new(403, release);
        assert!(check_for_update_with(&refusing, "0.2.9").is_none());
    }

    #[test]
    fn the_variable_is_on_with_one_or_true() {
        assert!(is_on(Some("1")) && is_on(Some("TRUE")));
        assert!(!is_on(Some("0")) && !is_on(Some("")) && !is_on(None));
    }

    #[test]
    fn test_is_newer() {
        assert!(is_newer("0.2.0", "0.1.1"));
        assert!(is_newer("0.1.2", "0.1.1"));
        assert!(is_newer("1.0.0", "0.9.9"));
        assert!(!is_newer("0.1.1", "0.1.1"));
        assert!(!is_newer("0.1.0", "0.1.1"));
        assert!(!is_newer("0.0.9", "0.1.0"));
    }

    #[test]
    fn test_is_newer_partial_versions() {
        assert!(is_newer("1.0", "0.9.9"));
        assert!(is_newer("2", "1.5.3"));
        assert!(!is_newer("0.1", "0.1.0"));
    }
}
