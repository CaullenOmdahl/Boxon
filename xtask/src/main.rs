//! Repository maintenance. Run with `cargo xtask <command>`.

mod commit;
mod policy;
mod pr;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use commit::{Mode, Violation};

#[derive(Parser)]
#[command(name = "xtask")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Enforce the asset policy: the repository holds only small text files
    /// we wrote. Checks tracked and untracked-but-not-ignored files.
    Policy {
        /// Check only what is staged for commit (used by the pre-commit hook).
        #[arg(long)]
        staged: bool,
    },
    /// Point git at .githooks/ so every commit runs the policy and commit-message checks.
    InstallHooks,
    /// Validate one commit message (used by the commit-msg hook).
    CheckCommit {
        /// Path to the commit message file, normally `.git/COMMIT_EDITMSG`.
        #[arg(long)]
        file: PathBuf,
    },
    /// Validate a pull-request body and every commit in `<base>..HEAD`.
    CheckPr {
        /// The filled `.github/PULL_REQUEST_TEMPLATE.md`.
        #[arg(long)]
        body_file: PathBuf,
        /// The base revision to compare against.
        #[arg(long, default_value = "origin/main")]
        base: String,
    },
}

fn main() -> Result<()> {
    let root = workspace_root();
    match Cli::parse().command {
        Cmd::Policy { staged } => policy::run(&root, staged),
        Cmd::InstallHooks => install_hooks(&root),
        Cmd::CheckCommit { file } => check_commit(&file),
        Cmd::CheckPr { body_file, base } => check_pr(&root, &body_file, &base),
    }
}

fn install_hooks(root: &Path) -> Result<()> {
    let status = Command::new("git")
        .args(["config", "core.hooksPath", ".githooks"])
        .current_dir(root)
        .status()
        .context("running git")?;
    anyhow::ensure!(
        status.success(),
        "git config failed (is this a git repository?)"
    );
    println!("hooks installed: commits run asset-policy and commit-message checks");
    println!("  pre-commit:  cargo xtask policy --staged");
    println!("  commit-msg:  cargo xtask check-commit --file <message>");
    Ok(())
}

fn check_commit(file: &Path) -> Result<()> {
    let message = fs::read_to_string(file)
        .with_context(|| format!("reading the commit message at {}", file.display()))?;
    let violations = commit::validate(&message, Mode::Commit);
    report("commit", &violations)
}

fn check_pr(root: &Path, body_file: &Path, base: &str) -> Result<()> {
    let body = fs::read_to_string(body_file)
        .with_context(|| format!("reading the PR body at {}", body_file.display()))?;
    let mut violations = pr::validate_body(&body);

    let branch = git(root, &["rev-parse", "--abbrev-ref", "HEAD"])?
        .trim()
        .to_string();
    if branch == "HEAD" {
        violations.push(Violation::new(
            "W3",
            "check-pr needs a named branch; detach HEAD or check out the PR branch",
        ));
    } else if !allowed_branch(&branch) {
        violations.push(Violation::new(
            "W3",
            format!(
                "branch `{branch}` does not use a permitted prefix (feat/, fix/, perf/, refactor/, docs/, test/, chore/, build/, release/, t3/, dependabot/)"
            ),
        ));
    }

    let merges = git(root, &["rev-list", "--merges", &format!("{base}..HEAD")])?;
    if !merges.trim().is_empty() {
        violations.push(Violation::new(
            "C5",
            format!(
                "the PR series contains merge commit(s) from {base}; rebase instead of merging"
            ),
        ));
    }

    let log = git(
        root,
        &["log", "--format=%H%x1f%B%x1e", &format!("{base}..HEAD")],
    )?;
    let mut commits = 0usize;
    for record in log.split('\u{1e}') {
        let record = record.trim_start_matches('\n');
        if record.trim().is_empty() {
            continue;
        }
        let Some((sha, message)) = record.split_once('\u{1f}') else {
            violations.push(Violation::new(
                "C1",
                "could not parse a commit from `git log`; check the repository state",
            ));
            continue;
        };
        commits += 1;
        for violation in commit::validate(message, Mode::PullRequest) {
            violations.push(Violation::new(
                violation.rule,
                format!("{}: {}", short_sha(sha), violation.message),
            ));
        }
    }
    if commits == 0 {
        bail!("no commits found in {base}..HEAD; is the base correct?");
    }

    report("pr", &violations)
}

fn allowed_branch(branch: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "feat/",
        "fix/",
        "perf/",
        "refactor/",
        "docs/",
        "test/",
        "chore/",
        "build/",
        "release/",
        "t3/",
        "dependabot/",
    ];
    PREFIXES.iter().any(|prefix| branch.starts_with(prefix))
}

fn short_sha(sha: &str) -> &str {
    &sha[..sha.len().min(7)]
}

fn git(root: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .with_context(|| format!("running `git {}`", args.join(" ")))?;
    if !output.status.success() {
        bail!(
            "`git {}` failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn report(kind: &str, violations: &[Violation]) -> Result<()> {
    if violations.is_empty() {
        println!("{kind} check: ok");
        return Ok(());
    }
    for violation in violations {
        eprintln!("{kind} {}: {}", violation.rule, violation.message);
    }
    bail!("{kind} check: {} violation(s)", violations.len())
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives in the workspace")
        .into()
}
