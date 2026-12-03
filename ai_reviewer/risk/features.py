"""Feature extraction for just-in-time (JIT) defect prediction.

The same function turns a historical commit (training) and a pull request
(inference) into one feature vector, so the model sees identical inputs in both
settings. Features follow the classic JIT literature (Kamei et al., 2013:
size, diffusion, purpose) plus code-content signals taken from added lines.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter

from ai_reviewer.diff_parser import FileDiff

SOURCE_EXT = {
    ".py", ".pyx", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt", ".scala", ".go",
    ".rb", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".cs", ".php", ".swift",
    ".m", ".sh", ".sql",
}
DOC_EXT = {".md", ".rst", ".txt", ".adoc"}
GENERATED_NAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Pipfile.lock",
    "Cargo.lock", "go.sum", "composer.lock", "uv.lock", "Gemfile.lock",
}
GENERATED_RE = re.compile(r"(\.min\.(js|css)$|\.map$|(^|/)(dist|build|vendor|node_modules)/|_pb2\.py$)")
TEST_RE = re.compile(
    r"((^|/)(tests?|spec|__tests__|testing)(/|$)|(^|/)test_[^/]*$|_test\.\w+$|\.(spec|test)\.\w+$)",
    re.IGNORECASE,
)
FIX_RE = re.compile(
    r"\b(fix(e[sd]|ing)?|bugs?|defects?|patch(ed)?|crash(es|ed)?|regressions?|errors?|"
    r"issues?|broken|faults?|wrong|incorrect|typo)\b",
    re.IGNORECASE,
)

RISKY_PATTERNS: dict[str, re.Pattern[str]] = {
    "dangerous_calls": re.compile(
        r"\b(eval|exec)\s*\(|os\.system\(|subprocess\.|pickle\.loads?\(|yaml\.load\(|"
        r"shell\s*=\s*True|innerHTML\s*=|dangerouslySetInnerHTML"
    ),
    "broad_except": re.compile(
        r"except\s*:|except\s+(Exception|BaseException)\b|catch\s*\(\s*(Exception|Throwable)\b|catch\s*\(\s*\w*\s*\)\s*\{\s*\}"
    ),
    "todo_markers": re.compile(r"\b(TODO|FIXME|HACK|XXX)\b"),
    "suppressions": re.compile(
        r"#\s*(type:\s*ignore|noqa|pragma:\s*no\s*cover)|eslint-disable|@SuppressWarnings|//\s*nolint|@ts-ignore"
    ),
    "debug_prints": re.compile(
        r"^\s*(print\(|console\.log\(|System\.out\.print|fmt\.Print|pdb\.set_trace|breakpoint\(\)|debugger;)"
    ),
    "hardcoded_secrets": re.compile(
        r"(password|passwd|secret|api_?key|access_?token|private_?key)\w*\s*[:=]\s*['\"][^'\"\s]{6,}['\"]",
        re.IGNORECASE,
    ),
}
BRANCH_RE = re.compile(r"\b(if|elif|else|for|while|case|switch|catch|except|try|and|or)\b|&&|\|\|")

FEATURES: list[str] = [
    "la", "ld", "churn", "nf", "nd", "ns", "entropy", "n_hunks", "max_hunk_churn",
    "frac_deleted", "n_source_files", "frac_test_files", "has_test_changes",
    "n_new_files", "n_deleted_files", "branch_tokens_added", "branch_tokens_removed",
    "avg_added_line_len", "max_indent_added", *RISKY_PATTERNS.keys(), "is_fix", "msg_words",
]

FEATURE_LABELS: dict[str, str] = {
    "la": "Lines added",
    "ld": "Lines deleted",
    "churn": "Total lines changed",
    "nf": "Files changed",
    "nd": "Directories touched",
    "ns": "Top-level modules touched",
    "entropy": "Spread of change across files",
    "n_hunks": "Separate edit regions (hunks)",
    "max_hunk_churn": "Largest single hunk",
    "frac_deleted": "Share of lines that are deletions",
    "n_source_files": "Source files changed",
    "frac_test_files": "Share of files that are tests",
    "has_test_changes": "Touches tests",
    "n_new_files": "New files",
    "n_deleted_files": "Deleted files",
    "branch_tokens_added": "Branching logic added (if/for/try/...)",
    "branch_tokens_removed": "Branching logic removed",
    "avg_added_line_len": "Average added line length",
    "max_indent_added": "Deepest nesting in added code",
    "dangerous_calls": "Dangerous calls added (eval/exec/subprocess/...)",
    "broad_except": "Broad exception handlers added",
    "todo_markers": "TODO/FIXME markers added",
    "suppressions": "Lint/type-check suppressions added",
    "debug_prints": "Debug prints added",
    "hardcoded_secrets": "Possible hard-coded secrets",
    "is_fix": "Change is a bug fix",
    "msg_words": "Words in title/commit subject",
}


def ext_of(path: str) -> str:
    return os.path.splitext(path)[1].lower()


def is_generated(path: str) -> bool:
    return os.path.basename(path) in GENERATED_NAMES or bool(GENERATED_RE.search(path))


def is_source(path: str) -> bool:
    return ext_of(path) in SOURCE_EXT


def is_test(path: str) -> bool:
    return bool(TEST_RE.search(path))


def relevant_files(files: list[FileDiff]) -> list[FileDiff]:
    """Text files that are neither generated nor lock files."""
    return [f for f in files if not f.is_binary and not is_generated(f.path)]


def _indent_level(line: str) -> int:
    expanded = line.expandtabs(4)
    return (len(expanded) - len(expanded.lstrip(" "))) // 4


def extract_features(files: list[FileDiff], message: str = "") -> dict[str, float]:
    files = relevant_files(files)
    feats: dict[str, float] = {name: 0.0 for name in FEATURES}

    per_file_churn: list[int] = []
    dirs: set[str] = set()
    subsystems: set[str] = set()
    added_lens: list[int] = []
    max_indent = 0
    max_hunk = 0
    pattern_counts: Counter[str] = Counter()

    for f in files:
        added = f.added
        removed = f.removed
        la, ld = len(added), len(removed)
        feats["la"] += la
        feats["ld"] += ld
        per_file_churn.append(la + ld)
        feats["n_hunks"] += len(f.hunks)
        for h in f.hunks:
            max_hunk = max(max_hunk, sum(1 for ln in h.lines if ln.kind != " "))

        path = f.path
        dirs.add(os.path.dirname(path))
        subsystems.add(path.split("/", 1)[0] if "/" in path else ".")
        if is_source(path):
            feats["n_source_files"] += 1
        if is_test(path):
            feats["frac_test_files"] += 1
        if f.status == "added":
            feats["n_new_files"] += 1
        elif f.status == "deleted":
            feats["n_deleted_files"] += 1

        for ln in added:
            text = ln.text
            if text.strip():
                added_lens.append(len(text.strip()))
                max_indent = max(max_indent, _indent_level(text))
            feats["branch_tokens_added"] += len(BRANCH_RE.findall(text))
            for name, rx in RISKY_PATTERNS.items():
                if rx.search(text):
                    pattern_counts[name] += 1
        for ln in removed:
            feats["branch_tokens_removed"] += len(BRANCH_RE.findall(ln.text))

    nf = len(files)
    feats["nf"] = nf
    feats["nd"] = len(dirs)
    feats["ns"] = len(subsystems)
    feats["churn"] = feats["la"] + feats["ld"]
    feats["max_hunk_churn"] = max_hunk
    feats["frac_deleted"] = feats["ld"] / feats["churn"] if feats["churn"] else 0.0
    feats["has_test_changes"] = 1.0 if feats["frac_test_files"] > 0 else 0.0
    feats["frac_test_files"] = feats["frac_test_files"] / nf if nf else 0.0
    feats["avg_added_line_len"] = sum(added_lens) / len(added_lens) if added_lens else 0.0
    feats["max_indent_added"] = max_indent
    for name in RISKY_PATTERNS:
        feats[name] = pattern_counts[name]

    # Normalised Shannon entropy of churn across files (0 = one file, 1 = even spread).
    total = sum(per_file_churn)
    if total > 0 and nf > 1:
        h = -sum((c / total) * math.log2(c / total) for c in per_file_churn if c > 0)
        feats["entropy"] = h / math.log2(nf)

    subject = message.strip().splitlines()[0] if message.strip() else ""
    feats["is_fix"] = 1.0 if FIX_RE.search(subject) else 0.0
    feats["msg_words"] = len(subject.split())
    return feats
