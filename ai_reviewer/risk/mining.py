"""Mine a git repository into a labelled JIT defect-prediction dataset.

Labels come from a simplified SZZ algorithm (Sliwerski, Zimmermann & Zeller, 2005):

1. Find bug-fixing commits (subject mentions fix/bug/crash/...).
2. For each line a fix deletes or modifies, `git blame` the fix's parent to find
   the commit that last touched that line.
3. Those commits are labelled bug-inducing (1); every other commit is clean (0).

Refinements over the naive algorithm: whitespace-only blame noise is ignored
(`-w`), blank and comment-only lines are skipped, and huge "fix" commits (mass
refactors that mention a fix) are excluded because they blame everything.
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ai_reviewer.diff_parser import parse_unified_diff
from ai_reviewer.risk.features import FEATURES, FIX_RE, extract_features, is_generated, is_source

log = logging.getLogger(__name__)

COMMENT_ONLY_RE = re.compile(r"^\s*(#|//|/\*|\*|\"\"\"|'''|--)")
BLAME_SHA_RE = re.compile(r"^([0-9a-f]{40}) \d+ \d+")
MAX_FIX_FILES = 20  # fixes touching more files than this are too noisy to blame
MAX_COMMIT_CHURN = 5000  # bulk reformatting/vendoring commits are outliers


@dataclass
class Commit:
    sha: str
    timestamp: int
    author: str
    subject: str


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed: {result.stderr.strip()[:300]}")
    return result.stdout


def clone_or_update(url: str, dest: Path) -> Path:
    if (dest / ".git").exists():
        log.info("Using existing clone at %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Cloning %s -> %s", url, dest)
    subprocess.run(["git", "clone", "--quiet", url, str(dest)], check=True)
    return dest


def list_commits(repo: Path, max_commits: int) -> list[Commit]:
    """Most recent `max_commits` non-merge commits, oldest first."""
    out = git(repo, "log", "--no-merges", "--reverse", f"-n{max_commits}",
              "--format=%H%x1f%at%x1f%an%x1f%s")
    commits = []
    for line in out.splitlines():
        parts = line.split("\x1f")
        if len(parts) == 4:
            commits.append(Commit(parts[0], int(parts[1]), parts[2], parts[3]))
    return commits


def commit_diff(repo: Path, sha: str, context: int = 3) -> str:
    return git(repo, "show", "--format=", "--no-color", "--no-ext-diff", "--no-textconv",
               "-M", f"-U{context}", sha)


def _ranges(nums: list[int]) -> list[tuple[int, int]]:
    nums = sorted(set(nums))
    out: list[tuple[int, int]] = []
    for n in nums:
        if out and n == out[-1][1] + 1:
            out[-1] = (out[-1][0], n)
        else:
            out.append((n, n))
    return out


def bug_inducing_for_fix(repo: Path, fix_sha: str) -> set[str]:
    """Commits blamed for the lines a fix commit removed or changed."""
    files = parse_unified_diff(commit_diff(repo, fix_sha, context=0))
    files = [f for f in files if f.old_path and is_source(f.old_path) and not is_generated(f.old_path)]
    if not files or len(files) > MAX_FIX_FILES:
        return set()

    blamed: set[str] = set()
    for f in files:
        lines = [ln.old_lineno for ln in f.removed
                 if ln.old_lineno and ln.text.strip() and not COMMENT_ONLY_RE.match(ln.text)]
        if not lines:
            continue
        args = ["blame", "-w", "--porcelain"]
        for a, b in _ranges(lines):
            args += ["-L", f"{a},{b}"]
        args += [f"{fix_sha}^", "--", f.old_path]
        try:
            out = git(repo, *args)
        except RuntimeError as exc:  # root commit, path vanished, etc.
            log.debug("blame skipped for %s in %s: %s", f.old_path, fix_sha[:8], exc)
            continue
        for line in out.splitlines():
            m = BLAME_SHA_RE.match(line)
            if m:
                blamed.add(m.group(1))
    return blamed


def build_dataset(repo: Path, repo_name: str, max_commits: int = 3000) -> pd.DataFrame:
    commits = list_commits(repo, max_commits)
    log.info("[%s] %d commits", repo_name, len(commits))

    rows = []
    for i, c in enumerate(commits):
        if i % 500 == 0:
            log.info("[%s] features %d/%d", repo_name, i, len(commits))
        try:
            files = parse_unified_diff(commit_diff(repo, c.sha))
        except RuntimeError as exc:
            log.debug("skip %s: %s", c.sha[:8], exc)
            continue
        if not any(is_source(f.path) for f in files):
            continue  # docs/config-only commits are out of scope
        feats = extract_features(files, c.subject)
        if feats["churn"] == 0 or feats["churn"] > MAX_COMMIT_CHURN:
            continue
        rows.append({"repo": repo_name, "sha": c.sha, "timestamp": c.timestamp,
                     "subject": c.subject, **feats})

    df = pd.DataFrame(rows, columns=["repo", "sha", "timestamp", "subject", *FEATURES])
    in_window = set(df["sha"])

    fixes = [c for c in commits if FIX_RE.search(c.subject)]
    log.info("[%s] SZZ over %d fix commits", repo_name, len(fixes))
    inducing: set[str] = set()
    for i, c in enumerate(fixes):
        if i % 200 == 0:
            log.info("[%s] blame %d/%d", repo_name, i, len(fixes))
        inducing |= bug_inducing_for_fix(repo, c.sha) & in_window

    df["label"] = df["sha"].isin(inducing).astype(int)
    log.info("[%s] %d rows, %d bug-inducing (%.1f%%)", repo_name, len(df),
             df["label"].sum(), 100 * df["label"].mean() if len(df) else 0)
    return df
