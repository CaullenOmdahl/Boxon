//! Conventional Commit, DCO, and AI-disclosure validation.
//!
//! Pure functions so the hook and the PR series check share exactly the same
//! rules. The CLI wrapper is in `main.rs`; the PR-body rules are in `pr.rs`.

use std::fmt;

/// Types accepted by the commit standard (`docs/contributing/commits.md`).
pub const ALLOWED_TYPES: &[&str] = &[
    "build", "chore", "ci", "docs", "feat", "fix", "perf", "refactor", "revert", "style", "test",
];

/// Types that must reference an issue in the commit message.
const ISSUE_REQUIRED_TYPES: &[&str] =
    &["build", "feat", "fix", "perf", "refactor", "revert", "test"];

/// Types whose body is mandatory.
const BODY_REQUIRED_TYPES: &[&str] = &["feat", "fix", "perf", "refactor", "revert"];

const MAX_SUBJECT_CHARS: usize = 72;
const MAX_BODY_LINE_CHARS: usize = 100;

/// Trailer keys the standard recognises. `BREAKING CHANGE` contains a space.
const TRAILER_KEYS: &[&str] = &[
    "Signed-off-by",
    "Co-Authored-By",
    "AI-Assisted",
    "Reviewed-by",
    "Acked-by",
    "Tested-by",
    "Reported-by",
    "Suggested-by",
    "Closes",
    "Fixes",
    "Refs",
    "Part of",
    "BREAKING CHANGE",
    "Change-Id",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Local commit-msg hook: development commits (`WIP`, `fixup!`) are allowed.
    Commit,
    /// PR series check: development commits must already be squashed.
    PullRequest,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    pub rule: &'static str,
    pub message: String,
}

impl Violation {
    pub(crate) fn new(rule: &'static str, message: impl Into<String>) -> Self {
        Self {
            rule,
            message: message.into(),
        }
    }
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.rule, self.message)
    }
}

/// Validate a full commit message. Comments (`# ...`) are ignored, because the
/// commit-msg hook runs before Git strips them from `COMMIT_EDITMSG`.
pub fn validate(message: &str, mode: Mode) -> Vec<Violation> {
    let text = strip_comments(message);
    let text = text.trim();
    let mut out = Vec::new();
    if text.is_empty() {
        out.push(Violation::new("C1", "empty commit message"));
        return out;
    }

    let header = text.lines().next().unwrap_or_default().trim_end();
    if is_merge(header) {
        // Merge commits are created by the maintainer's merge action, not by a
        // contributor. The PR series check rejects them on feature branches.
        return out;
    }

    if is_work_in_progress(header) {
        if mode == Mode::PullRequest {
            out.push(Violation::new(
                "C5",
                "WIP/fixup!/squash! commits must be squashed before a PR is ready",
            ));
        }
        return out;
    }

    let Some((prefix, summary)) = header.split_once(": ") else {
        out.push(Violation::new(
            "C1",
            "expected `<type>(<scope>): <summary>`, e.g. `fix(vkback): ...`",
        ));
        return out;
    };

    let (prefix, breaking) = match prefix.strip_suffix('!') {
        Some(prefix) => (prefix, true),
        None => (prefix, false),
    };
    let (kind, scope) = match prefix.split_once('(') {
        Some((kind, rest)) => match rest.strip_suffix(')') {
            Some(scope) => (kind, Some(scope)),
            None => {
                out.push(Violation::new(
                    "C1",
                    "unclosed scope; expected `<type>(<scope>): ...`",
                ));
                return out;
            }
        },
        None => (prefix, None),
    };

    if !ALLOWED_TYPES.contains(&kind) {
        out.push(Violation::new(
            "C1",
            format!(
                "unknown type `{kind}`; use one of {}",
                ALLOWED_TYPES.join(", ")
            ),
        ));
    }
    match scope {
        None => out.push(Violation::new(
            "C1",
            "a scope is required, e.g. `fix(vkback): ...`",
        )),
        Some("") => out.push(Violation::new("C1", "the scope is empty")),
        Some(scope) => {
            for part in scope.split(',') {
                if part.is_empty() {
                    out.push(Violation::new(
                        "C1",
                        "empty scope in a comma-separated list",
                    ));
                } else if !part.chars().all(|c| {
                    c.is_ascii_lowercase()
                        || c.is_ascii_digit()
                        || matches!(c, '_' | '-' | '.' | '/')
                }) {
                    out.push(Violation::new(
                        "C1",
                        format!("scope `{part}` must be lowercase ASCII: letters, digits, `_`, `-`, `.`, `/`"),
                    ));
                }
            }
        }
    }

    let subject_chars = header.chars().count();
    if subject_chars > MAX_SUBJECT_CHARS {
        out.push(Violation::new(
            "C2",
            format!("subject is {subject_chars} characters (max {MAX_SUBJECT_CHARS})"),
        ));
    }
    if summary.is_empty() {
        out.push(Violation::new("C2", "the summary is empty"));
    } else {
        let first = summary.chars().next().unwrap_or(' ');
        if !(first.is_ascii_lowercase() || first.is_ascii_digit() || first == '`') {
            out.push(Violation::new(
                "C2",
                "the summary must start lowercase (a digit or backtick is allowed)",
            ));
        }
    }
    if header.ends_with('.') {
        out.push(Violation::new(
            "C2",
            "the subject must not end with a period",
        ));
    }

    let mut lines = text.lines();
    let _header = lines.next();
    if lines.next().is_some_and(|line| !line.trim().is_empty()) {
        out.push(Violation::new(
            "C3",
            "separate the subject from the body/trailers with a blank line",
        ));
    }

    let (body, trailers) = split_trailers(text);
    let has_issue = contains_issue_ref(text);
    if ISSUE_REQUIRED_TYPES.contains(&kind) && !has_issue {
        out.push(Violation::new(
            "C6",
            "this commit type must reference its issue (`(#N)`, `Refs #N`, or `Part of #N`)",
        ));
    }

    if BODY_REQUIRED_TYPES.contains(&kind) && body.trim().chars().count() < 20 {
        out.push(Violation::new(
            "C3",
            "this commit type needs a body explaining why, what changed, risk, and evidence",
        ));
    }
    for line in body.lines() {
        let line = line.trim_end();
        if line.chars().count() > MAX_BODY_LINE_CHARS
            && line.contains(' ')
            && !line.trim_start().starts_with("http")
        {
            out.push(Violation::new(
                "C3",
                format!(
                    "body line is {} characters (max {MAX_BODY_LINE_CHARS}): {line:.40}...",
                    line.chars().count()
                ),
            ));
        }
    }

    let signoff = trailer_value(&trailers, "Signed-off-by");
    match signoff {
        None => out.push(Violation::new(
            "C4",
            "missing `Signed-off-by:`; commit with `git commit -s`",
        )),
        Some(value) if !valid_signoff(value) => out.push(Violation::new(
            "C4",
            "malformed `Signed-off-by:`; expected `Name <email@example.com>`",
        )),
        Some(_) => {}
    }

    match trailer_value(&trailers, "AI-Assisted") {
        None => out.push(Violation::new(
            "C4",
            "missing `AI-Assisted:` trailer; use `AI-Assisted: no` or `AI-Assisted: yes (<tool/model>; <scope>)`",
        )),
        Some(value) if !valid_ai_disclosure(value) => out.push(Violation::new(
            "C4",
            "malformed `AI-Assisted:`; expected `no` or `yes (<tool/model>; <what it touched>)`",
        )),
        Some(_) => {}
    }

    if breaking && !has_breaking_footer(text) {
        out.push(Violation::new(
            "C7",
            "a `!` marker requires a `BREAKING CHANGE:` footer describing the migration",
        ));
    }
    if kind == "revert" && !body.contains("This reverts commit ") {
        out.push(Violation::new(
            "C8",
            "a revert body must contain `This reverts commit <sha>.`",
        ));
    }

    out
}

fn strip_comments(message: &str) -> String {
    message
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_merge(header: &str) -> bool {
    // Only the messages Git itself writes for a merge are exempt. A contributor
    // cannot bypass the contract by starting an ordinary commit with "Merge".
    header.starts_with("Merge branch ")
        || header.starts_with("Merge branches ")
        || header.starts_with("Merge remote-tracking branch ")
        || header.starts_with("Merge pull request #")
        || header.starts_with("Merge tag ")
        || header.starts_with("Merge commit ")
}

fn is_work_in_progress(header: &str) -> bool {
    let lower = header.to_ascii_lowercase();
    lower.starts_with("wip:")
        || lower.starts_with("wip ")
        || header.starts_with("fixup!")
        || header.starts_with("squash!")
}

/// Returns the body (without the subject and trailer block) and the trailer
/// lines. A trailer block is a final paragraph made only of recognised keys.
fn split_trailers(text: &str) -> (String, Vec<String>) {
    let lines: Vec<&str> = text.lines().collect();
    let mut end = lines.len();
    while end > 0 && lines[end - 1].trim().is_empty() {
        end -= 1;
    }
    let mut start = end;
    while start > 0 {
        let line = lines[start - 1].trim();
        if line.is_empty() {
            break;
        }
        if !is_trailer(line) {
            break;
        }
        start -= 1;
    }
    if start == end {
        let body = lines.iter().skip(1).copied().collect::<Vec<_>>().join("\n");
        return (body, Vec::new());
    }
    let body = lines
        .iter()
        .take(start)
        .skip(1)
        .copied()
        .collect::<Vec<_>>()
        .join("\n");
    let trailers = lines[start..end]
        .iter()
        .map(|line| line.trim().to_string())
        .collect();
    (body, trailers)
}

fn is_trailer(line: &str) -> bool {
    let Some((key, value)) = line.split_once(": ") else {
        return false;
    };
    TRAILER_KEYS.contains(&key) && !value.trim().is_empty()
}

fn trailer_value<'a>(trailers: &'a [String], key: &str) -> Option<&'a str> {
    trailers.iter().find_map(|line| {
        let (line_key, value) = line.split_once(": ")?;
        (line_key == key).then_some(value.trim())
    })
}

fn valid_signoff(value: &str) -> bool {
    let Some(email_start) = value.rfind('<') else {
        return false;
    };
    let Some(email_end) = value.rfind('>') else {
        return false;
    };
    if email_end != value.len() - 1 || email_start >= email_end {
        return false;
    }
    let name = value[..email_start].trim();
    let email = &value[email_start + 1..email_end];
    !name.is_empty() && email.contains('@') && !email.contains(char::is_whitespace)
}

fn valid_ai_disclosure(value: &str) -> bool {
    if value.eq_ignore_ascii_case("no") {
        return true;
    }
    let lower = value.to_ascii_lowercase();
    if !lower.starts_with("yes") {
        return false;
    }
    let Some(open) = value.find('(') else {
        return false;
    };
    let Some(close) = value.rfind(')') else {
        return false;
    };
    open < close && value.trim_end().ends_with(')') && !value[open + 1..close].trim().is_empty()
}

pub(crate) fn contains_issue_ref(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes
        .windows(2)
        .any(|pair| pair[0] == b'#' && pair[1].is_ascii_digit())
}

fn has_breaking_footer(text: &str) -> bool {
    text.lines().any(|line| {
        line.strip_prefix("BREAKING CHANGE: ")
            .is_some_and(|value| !value.trim().is_empty())
    })
}

#[cfg(test)]
mod tests {
    use super::{Mode, validate};

    fn message() -> String {
        "feat(vkback): add stable SRV shadow cache (#312)\n\n\
         Cache read-only SRV storage in ReBAR slabs and invalidate a page on\n\
         CPU, remap, or GPU writes. The cache is opt-in until the live gate\n\
         passes.\n\n\
         Signed-off-by: A U Thor <author@example.com>\n\
         AI-Assisted: yes (Claude Sonnet 5.5; implementation, tests)\n"
            .to_string()
    }

    fn rules(message: &str, mode: Mode) -> Vec<&'static str> {
        validate(message, mode)
            .into_iter()
            .map(|v| v.rule)
            .collect()
    }

    #[test]
    fn accepts_a_valid_commit() {
        assert!(validate(&message(), Mode::Commit).is_empty());
    }

    #[test]
    fn accepts_a_human_only_docs_commit() {
        let msg = "docs(contributing): define the DCO trailer\n\n\
                   Explain how to sign off and why AI tools cannot sign.\n\n\
                   Signed-off-by: A U Thor <author@example.com>\n\
                   AI-Assisted: no\n";
        assert!(validate(msg, Mode::Commit).is_empty());
    }

    #[test]
    fn rejects_unknown_type_and_missing_scope() {
        let msg =
            "feature: add a thing (#1)\n\nbody\n\nSigned-off-by: A <a@b.co>\nAI-Assisted: no\n";
        let rules = rules(msg, Mode::Commit);
        assert!(rules.contains(&"C1"));
    }

    #[test]
    fn rejects_uppercase_summary_and_trailing_period() {
        let msg = "fix(vkback): Fix the crash. (#9)\n\nbody body body body body\n\nSigned-off-by: A <a@b.co>\nAI-Assisted: no\n";
        let rules = rules(msg, Mode::Commit);
        assert!(rules.contains(&"C2"));
    }

    #[test]
    fn rejects_a_long_subject() {
        let long = "a".repeat(80);
        let msg = format!(
            "fix(vkback): {long} (#9)\n\nbody body body body body\n\nSigned-off-by: A <a@b.co>\nAI-Assisted: no\n"
        );
        assert!(rules(&msg, Mode::Commit).contains(&"C2"));
    }

    #[test]
    fn rejects_missing_issue_body_and_trailers() {
        let msg = "fix(vkback): remove the stale slot\n";
        let rules = rules(msg, Mode::Commit);
        assert!(rules.contains(&"C6"), "{rules:?}");
        assert!(rules.contains(&"C3"), "{rules:?}");
        assert!(rules.contains(&"C4"), "{rules:?}");
    }

    #[test]
    fn rejects_bare_ai_yes_and_bad_signoff() {
        let msg = "fix(vkback): remove the stale slot (#7)\n\nA real body that explains the change.\n\nSigned-off-by: A <a@b.co>\nAI-Assisted: yes\n";
        let rules = rules(msg, Mode::Commit);
        assert!(rules.contains(&"C4"));
    }

    #[test]
    fn rejects_breaking_without_footer() {
        let msg = "refactor(vkback)!: remove the old bind path (#7)\n\nA real body that explains the change.\n\nSigned-off-by: A <a@b.co>\nAI-Assisted: no\n";
        assert!(rules(msg, Mode::Commit).contains(&"C7"));
    }

    #[test]
    fn accepts_breaking_with_footer() {
        let msg = "refactor(vkback)!: remove the old bind path (#7)\n\nA real body that explains the change.\n\nBREAKING CHANGE: `VKB_LEGACY_BIND` no longer has an effect.\n\nSigned-off-by: A <a@b.co>\nAI-Assisted: no\n";
        // The footer is its own paragraph before the DCO block, so the trailer
        // splitter sees the DCO block only. The footer is still in the body.
        assert!(validate(msg, Mode::Commit).is_empty());
    }

    #[test]
    fn rejects_revert_without_body_marker() {
        let msg = "revert(vkback): enable the cache (#7)\n\nThis change was bad and must be undone.\n\nSigned-off-by: A <a@b.co>\nAI-Assisted: no\n";
        assert!(rules(msg, Mode::Commit).contains(&"C8"));
    }

    #[test]
    fn wip_is_allowed_locally_but_not_in_a_pr_series() {
        let msg = "WIP: trying the descriptor split";
        assert!(validate(msg, Mode::Commit).is_empty());
        assert!(
            validate(msg, Mode::PullRequest).contains(&super::Violation::new(
                "C5",
                "WIP/fixup!/squash! commits must be squashed before a PR is ready"
            ))
        );
    }

    #[test]
    fn merge_commits_are_exempt() {
        let msg = "Merge pull request #315 from CaullenOmdahl/t3/issue-312\n\nTitle";
        assert!(validate(msg, Mode::PullRequest).is_empty());
    }

    #[test]
    fn a_subject_that_starts_with_merge_is_not_a_merge_commit() {
        let msg = "Merge whatever";
        assert!(!validate(msg, Mode::PullRequest).is_empty());
    }

    #[test]
    fn rejects_a_body_without_a_blank_line() {
        let msg = "fix(vkback): remove the stale slot (#7)\nA body that starts too soon.\n\nSigned-off-by: A <a@b.co>\nAI-Assisted: no\n";
        assert!(rules(msg, Mode::Commit).contains(&"C3"));
    }

    #[test]
    fn comments_are_ignored() {
        let msg = "# Please enter the commit message.\n#\n\
                   fix(vkback): remove the stale slot (#7)\n\n\
                   A real body that explains the change.\n\n\
                   Signed-off-by: A <a@b.co>\n\
                   AI-Assisted: no\n\
                   # ------------------------ >8 ------------------------\n\
                   # Do not modify or remove the line above.\n";
        assert!(validate(msg, Mode::Commit).is_empty());
    }
}
