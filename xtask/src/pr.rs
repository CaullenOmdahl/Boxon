//! Pull-request body validation for the template in
//! `.github/PULL_REQUEST_TEMPLATE.md`.
//!
//! The rules are in `docs/contributing/pull-requests.md`. This module checks
//! structure and mandatory content, not whether the evidence is true; the
//! reviewer owns that.

use crate::commit::{Violation, contains_issue_ref};

const REQUIRED_SECTIONS: &[&str] = &[
    "summary",
    "linked issue",
    "change type",
    "scope and risk",
    "validation",
    "ai disclosure",
    "asset policy",
    "checklist",
];

const CHANGE_TYPES: &[&str] = &[
    "fix", "feat", "perf", "refactor", "test", "docs", "build", "chore",
];

/// Validate a PR body. HTML comments are stripped so the template's guidance
/// cannot satisfy a check by accident.
pub fn validate_body(body: &str) -> Vec<Violation> {
    let text = strip_html_comments(body);
    let (sections, headings) = parse_sections(&text);
    let mut out = Vec::new();

    for required in REQUIRED_SECTIONS {
        if !headings.iter().any(|heading| heading == required) {
            out.push(Violation::new(
                "P4",
                format!("missing required section `## {}`", title_case(required)),
            ));
        }
    }
    for heading in &headings {
        if headings.iter().filter(|other| *other == heading).count() > 1 {
            out.push(Violation::new(
                "P4",
                format!("duplicate section `## {}`", title_case(heading)),
            ));
        }
    }

    let summary = section(&sections, "summary").unwrap_or_default();
    let summary = summary.trim();
    if summary.chars().count() < 40 {
        out.push(Violation::new(
            "P3",
            "`## Summary` must contain at least 40 characters explaining what changed and why",
        ));
    }

    let change = section(&sections, "change type").unwrap_or_default();
    let checked = checked_boxes(change);
    let kind = match checked.len() {
        0 => {
            out.push(Violation::new(
                "P5",
                "`## Change Type` must have exactly one checked box",
            ));
            None
        }
        1 => CHANGE_TYPES.iter().find_map(|kind| {
            let marker = format!("`{kind}`");
            checked[0].contains(&marker).then_some(*kind)
        }),
        _ => {
            out.push(Violation::new(
                "P5",
                "`## Change Type` must have exactly one checked box (it has more than one)",
            ));
            None
        }
    };
    if checked.len() == 1 && kind.is_none() {
        out.push(Violation::new(
            "P5",
            "the checked change type is not one of fix, feat, perf, refactor, test, docs, build, chore",
        ));
    }

    let linked = section(&sections, "linked issue").unwrap_or_default();
    if !contains_issue_ref(linked) {
        let docs_only = matches!(kind, Some("docs" | "chore"));
        let has_reason =
            linked.to_ascii_lowercase().contains("n/a") && linked.trim().chars().count() >= 20;
        if !(docs_only && has_reason) {
            out.push(Violation::new(
                "P1",
                "`## Linked Issue` must contain `Closes #N`, `Fixes #N`, or `Refs #N`; docs/chore PRs may use `N/A` with a reason",
            ));
        }
    }

    let scope = section(&sections, "scope and risk").unwrap_or_default();
    if scope.trim().chars().count() < 40 {
        out.push(Violation::new(
            "P6",
            "`## Scope and Risk` must name the subsystems, blast radius, and rollback plan",
        ));
    }

    let validation = section(&sections, "validation").unwrap_or_default();
    let validation_lower = validation.to_ascii_lowercase();
    if validation.trim().chars().count() < 40
        || !validation_lower.contains("pass")
        || !(validation.contains("cargo") || validation.contains("tools/"))
    {
        out.push(Violation::new(
            "P7",
            "`## Validation` must contain the commit, commands, and a real PASS result (at least one `cargo` or `tools/` command)",
        ));
    }

    let ai = section(&sections, "ai disclosure").unwrap_or_default();
    match ai_disclosure(ai) {
        None => out.push(Violation::new(
            "P8",
            "`## AI Disclosure` must contain `AI-Assisted: no` or `AI-Assisted: yes (<tool/model>; <scope>)`",
        )),
        Some(false) => out.push(Violation::new(
            "P8",
            "`AI-Assisted: yes` must name the tool/model and what it touched in parentheses",
        )),
        Some(true) => {}
    }
    if !ai.to_ascii_lowercase().contains("human reviewer") {
        out.push(Violation::new(
            "P8",
            "`## AI Disclosure` must name the human reviewer (`Human reviewer: @...`)",
        ));
    }

    let asset = section(&sections, "asset policy").unwrap_or_default();
    if checked_boxes(asset).is_empty() {
        out.push(Violation::new(
            "P9",
            "`## Asset Policy` confirmation must be checked",
        ));
    }
    let asset_lower = asset.to_ascii_lowercase();
    if !(asset_lower.contains("asset") || asset_lower.contains("proprietary")) {
        out.push(Violation::new(
            "P9",
            "`## Asset Policy` must confirm that no proprietary assets or target-derived data are included",
        ));
    }

    let checklist = section(&sections, "checklist").unwrap_or_default();
    let done = checked_boxes(checklist).len();
    let open = unchecked_boxes(checklist);
    if done < 8 {
        out.push(Violation::new(
            "P10",
            format!("`## Checklist` has {done} checked item(s); at least 8 are required"),
        ));
    }
    if open > 0 {
        out.push(Violation::new(
            "P10",
            format!("`## Checklist` has {open} unchecked item(s); every box must be checked"),
        ));
    }
    for needle in ["tools/ci-local.sh", "cargo xtask policy", "check-pr"] {
        if !checklist.contains(needle) {
            out.push(Violation::new(
                "P10",
                format!("`## Checklist` is missing the required `{needle}` item"),
            ));
        }
    }

    out
}

fn strip_html_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    loop {
        if let Some(start) = rest.find("<!--") {
            out.push_str(&rest[..start]);
            if let Some(end) = rest[start + 4..].find("-->") {
                rest = &rest[start + 4 + end + 3..];
            } else {
                break;
            }
        } else {
            out.push_str(rest);
            break;
        }
    }
    out
}

fn parse_sections(text: &str) -> (Vec<(String, String)>, Vec<String>) {
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut current: Option<(String, Vec<String>)> = None;
    for line in text.lines() {
        if let Some(heading) = line.strip_prefix("## ") {
            if let Some((name, lines)) = current.take() {
                sections.push((name, lines.join("\n")));
            }
            let name = heading
                .trim()
                .trim_end_matches('#')
                .trim()
                .to_ascii_lowercase();
            current = Some((name, Vec::new()));
        } else if let Some((_, lines)) = current.as_mut() {
            lines.push(line.to_string());
        }
    }
    if let Some((name, lines)) = current {
        sections.push((name, lines.join("\n")));
    }
    let headings = sections.iter().map(|(name, _)| name.clone()).collect();
    (sections, headings)
}

fn section<'a>(sections: &'a [(String, String)], name: &str) -> Option<&'a str> {
    sections
        .iter()
        .find(|(heading, _)| heading == name)
        .map(|(_, body)| body.as_str())
}

fn checked_boxes(section: &str) -> Vec<String> {
    section
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            line.strip_prefix("- [x] ")
                .or_else(|| line.strip_prefix("- [X] "))
                .map(|item| item.trim().to_string())
        })
        .collect()
}

fn unchecked_boxes(section: &str) -> usize {
    section
        .lines()
        .filter(|line| {
            let line = line.trim();
            line.starts_with("- [ ] ")
        })
        .count()
}

/// `Some(true)` = valid yes/no disclosure, `Some(false)` = malformed yes,
/// `None` = missing.
fn ai_disclosure(section: &str) -> Option<bool> {
    let value = section.lines().find_map(|line| {
        line.trim()
            .strip_prefix("AI-Assisted:")
            .map(|value| value.trim())
    })?;
    if value.eq_ignore_ascii_case("no") {
        return Some(true);
    }
    let lower = value.to_ascii_lowercase();
    if !lower.starts_with("yes") {
        return Some(false);
    }
    let open = value.find('(')?;
    let close = value.rfind(')')?;
    (open < close && !value[open + 1..close].trim().is_empty()).then_some(true)
}

fn title_case(heading: &str) -> String {
    if heading == "ai disclosure" {
        return "AI Disclosure".to_string();
    }
    heading
        .split_whitespace()
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::validate_body;

    fn body() -> String {
        r#"## Summary

Add a stable-SRV shadow cache and keep the old path behind an opt-in flag until the live gate passes.

## Linked Issue

Closes #312

## Change Type

- [x] `feat` — new capability, API, hardware path, platform parity
- [ ] `fix` — correctness, crash, hang, visual corruption, regression

## Scope and Risk

Touches `greenfield/vkback` descriptor and residency paths. The cache is opt-in, so rollback is unsetting `VKB_SRV_SHADOW`; no format or ABI change.

## Validation

Commit: 0123456789abcdef
Tier: T2
Commands: `tools/ci-local.sh`, `cargo xtask policy --staged`
Result: PASS, all steps green; live frame inspected with zero faults.

## AI Disclosure

AI-Assisted: no
Human reviewer: @CaullenOmdahl — reviewed every line and ran the validation.

## Asset Policy

- [x] I confirm this PR contains no proprietary assets, target binaries, extracted tables, captures, title names, save paths, or derived data, and that any logs/evidence are redacted per `docs/asset-policy.md`.

## Checklist

- [x] The linked issue passed the Definition of Ready.
- [x] One concern only.
- [x] `tools/ci-local.sh` passed in full.
- [x] `cargo xtask policy --staged` passed.
- [x] `cargo xtask check-pr` passed.
- [x] Tests were added or updated.
- [x] Rustdoc and docs were updated.
- [x] Every commit is signed off and carries `AI-Assisted:`.
- [x] A human reviewed every line.
- [x] No secrets or proprietary assets are included.
"#
        .to_string()
    }

    fn rules(body: &str) -> Vec<&'static str> {
        validate_body(body).into_iter().map(|v| v.rule).collect()
    }

    #[test]
    fn accepts_the_filled_template() {
        let violations = validate_body(&body());
        assert!(violations.is_empty(), "{violations:?}");
    }

    #[test]
    fn rejects_missing_section() {
        let broken = body().replace("## AI Disclosure", "## Notes");
        let rules = rules(&broken);
        assert!(rules.contains(&"P4"), "{rules:?}");
        assert!(rules.contains(&"P8"), "{rules:?}");
    }

    #[test]
    fn rejects_unchecked_checklist_item() {
        let broken = body().replace(
            "- [x] Tests were added or updated.",
            "- [ ] Tests were added or updated.",
        );
        assert!(rules(&broken).contains(&"P10"));
    }

    #[test]
    fn rejects_missing_issue_link() {
        let broken = body().replace("Closes #312", "Closes #");
        assert!(rules(&broken).contains(&"P1"));
    }

    #[test]
    fn permits_na_for_docs_only() {
        let mut docs = body()
            .replace(
                "- [x] `feat` — new capability, API, hardware path, platform parity",
                "- [ ] `feat` — new capability, API, hardware path, platform parity",
            )
            .replace(
                "- [ ] `fix` — correctness, crash, hang, visual corruption, regression",
                "- [x] `docs` — documentation, policy, or comment-only change",
            )
            .replace(
                "Closes #312",
                "N/A — docs-only change to the contributor policy",
            );
        docs = docs.replace(
            "Add a stable-SRV shadow cache and keep the old path behind an opt-in flag until the live gate passes.",
            "Document the pull-request evidence block and the AI disclosure trailer for contributors.",
        );
        assert!(
            validate_body(&docs).is_empty(),
            "{:?}",
            validate_body(&docs)
        );
    }

    #[test]
    fn rejects_na_for_a_code_change() {
        let broken = body().replace("Closes #312", "N/A — no issue");
        assert!(rules(&broken).contains(&"P1"));
    }

    #[test]
    fn rejects_multiple_change_types() {
        let broken = body().replace(
            "- [ ] `fix` — correctness, crash, hang, visual corruption, regression",
            "- [x] `fix` — correctness, crash, hang, visual corruption, regression",
        );
        assert!(rules(&broken).contains(&"P5"));
    }

    #[test]
    fn rejects_bare_ai_yes() {
        let broken = body().replace("AI-Assisted: no", "AI-Assisted: yes");
        assert!(rules(&broken).contains(&"P8"));
    }

    #[test]
    fn rejects_missing_human_reviewer() {
        let broken = body().replace(
            "Human reviewer: @CaullenOmdahl — reviewed every line and ran the validation.",
            "",
        );
        assert!(rules(&broken).contains(&"P8"));
    }

    #[test]
    fn rejects_validation_without_a_pass() {
        let broken = body().replace("Result: PASS, all steps green", "Result: maybe");
        assert!(rules(&broken).contains(&"P7"));
    }

    #[test]
    fn comments_do_not_satisfy_the_template() {
        let broken = format!("<!-- {} -->", body());
        let rules = rules(&broken);
        assert!(rules.contains(&"P4"), "{rules:?}");
    }
}
