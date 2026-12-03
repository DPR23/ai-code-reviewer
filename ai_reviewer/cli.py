"""Command-line entry point: `python -m ai_reviewer <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cmd_build_dataset(args: argparse.Namespace) -> int:
    from ai_reviewer.risk.mining import build_dataset, clone_or_update

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in args.repos:
        if spec.startswith(("http://", "https://", "git@")):
            name = spec.rstrip("/").removesuffix(".git").split("/")[-1]
            repo = clone_or_update(spec, Path(args.clone_dir) / name)
        else:
            repo = Path(spec)
            name = repo.resolve().name
        df = build_dataset(repo, name, max_commits=args.max_commits)
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"{name}: {len(df)} commits, {int(df['label'].sum())} bug-inducing -> {path}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from ai_reviewer.risk.train import train

    paths = [Path(p) for p in args.data]
    report = train(paths, Path(args.model_out), Path(args.reports_dir))
    best = report["selected_model"]
    print(json.dumps({"selected_model": best, "test": report["test"][best],
                      "baseline_churn": report["test"]["baseline_churn"]}, indent=2))
    return 0


def _load_change(args: argparse.Namespace):
    """Return (PullRequest | None, diff_text, title, description)."""
    if args.pr:
        from ai_reviewer.github_client import GitHubClient, parse_pr_ref

        gh = GitHubClient(os.environ.get("GITHUB_TOKEN"))
        owner, repo, number = parse_pr_ref(args.pr)
        pr = gh.get_pull_request(owner, repo, number)
        return pr, pr.diff, pr.title, pr.body
    if args.diff:
        text = sys.stdin.read() if args.diff == "-" else Path(args.diff).read_text(encoding="utf-8", errors="replace")
        return None, text, args.title or "", args.description or ""
    if args.git_range:
        text = subprocess.run(["git", "diff", "--no-color", "--no-ext-diff", "-M", args.git_range],
                              capture_output=True, text=True, check=True).stdout
        title = args.title or subprocess.run(["git", "log", "-1", "--format=%s"],
                                             capture_output=True, text=True).stdout.strip()
        return None, text, title, args.description or ""
    raise SystemExit("Give one of --pr, --diff or --git-range")


def _risk(files, title: str, model_path: str):
    from ai_reviewer.risk.model import RiskModel

    try:
        return RiskModel.load(model_path).score(files, title)
    except FileNotFoundError as exc:
        logging.warning("%s - continuing without a risk score.", exc)
        return None


def cmd_score(args: argparse.Namespace) -> int:
    from ai_reviewer.diff_parser import parse_unified_diff

    _, diff, title, _ = _load_change(args)
    report = _risk(parse_unified_diff(diff), title, args.model)
    if report is None:
        return 1
    print(report.to_prompt())
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    from ai_reviewer.diff_parser import parse_unified_diff
    from ai_reviewer.formatter import render_review
    from ai_reviewer.llm_reviewer import LLMReviewer, ReviewOutcome, ReviewRefused

    pr, diff, title, description = _load_change(args)
    files = parse_unified_diff(diff)
    if not files:
        print("The diff is empty - nothing to review.")
        return 0
    risk = None if args.no_risk else _risk(files, title, args.model)

    if args.no_llm:
        outcome = ReviewOutcome.risk_only()
    else:
        reviewer = LLMReviewer(model=args.llm_model, effort=args.effort, max_comments=args.max_comments)
        try:
            outcome = reviewer.review(files, title=title, description=description, risk=risk)
        except ReviewRefused as exc:
            print(f"The model declined to review this change: {exc}", file=sys.stderr)
            return 2

    body = render_review(outcome, risk)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(outcome.to_dict(risk), indent=2))

    if args.post:
        if pr is None:
            raise SystemExit("--post needs --pr")
        from ai_reviewer.github_client import GitHubClient

        gh = GitHubClient(os.environ.get("GITHUB_TOKEN"))
        url = gh.post_review(pr, body, outcome.inline_comments)
        print(f"Posted review: {url}")
    else:
        print(body)
        if outcome.inline_comments:
            print("\n---\nInline comments (pass --post to publish them on the PR):\n")
            for c in outcome.inline_comments:
                where = f"{c.path}:{c.start_line}-{c.line}" if c.start_line != c.line else f"{c.path}:{c.line}"
                print(f"[{c.severity.upper()}] {where} - {c.title}\n{c.body}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai_reviewer", description="AI GitHub code reviewer with an ML risk model.")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build-dataset", help="Mine git repos into a labelled dataset (SZZ).")
    b.add_argument("repos", nargs="+", help="Git URLs or local repo paths")
    b.add_argument("--max-commits", type=int, default=3000)
    b.add_argument("--out-dir", default=str(ROOT / "data"))
    b.add_argument("--clone-dir", default=str(ROOT / "data" / "repos"))
    b.set_defaults(func=cmd_build_dataset)

    t = sub.add_parser("train", help="Train and evaluate the risk model.")
    t.add_argument("--data", nargs="+", required=True, help="CSV files from build-dataset")
    t.add_argument("--model-out", default=str(ROOT / "models" / "risk_model.joblib"))
    t.add_argument("--reports-dir", default=str(ROOT / "reports"))
    t.set_defaults(func=cmd_train)

    def add_source(sp: argparse.ArgumentParser) -> None:
        src = sp.add_mutually_exclusive_group(required=True)
        src.add_argument("--pr", help="PR URL or owner/repo#123")
        src.add_argument("--diff", help="Path to a unified diff file, or - for stdin")
        src.add_argument("--git-range", help="Local git range, e.g. main...HEAD")
        sp.add_argument("--title", help="Change title (for --diff / --git-range)")
        sp.add_argument("--description", help="Change description (for --diff / --git-range)")
        sp.add_argument("--model", default=str(ROOT / "models" / "risk_model.joblib"), help="Risk model path")

    s = sub.add_parser("score", help="Risk-score a change with the ML model only.")
    add_source(s)
    s.set_defaults(func=cmd_score)

    r = sub.add_parser("review", help="Full review: risk model + Claude.")
    add_source(r)
    r.add_argument("--post", action="store_true", help="Publish the review on the GitHub PR")
    r.add_argument("--no-llm", action="store_true", help="Skip Claude; risk report only")
    r.add_argument("--no-risk", action="store_true", help="Skip the ML risk model")
    r.add_argument("--llm-model", default=os.environ.get("REVIEWER_MODEL", "claude-opus-5-5"))
    r.add_argument("--effort", default=os.environ.get("REVIEWER_EFFORT", "high"),
                   choices=["low", "medium", "high", "xhigh", "max"])
    r.add_argument("--max-comments", type=int, default=int(os.environ.get("REVIEWER_MAX_COMMENTS", "20")))
    r.add_argument("--json-out", help="Also write the structured review as JSON")
    r.set_defaults(func=cmd_review)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "httpx2", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    from ai_reviewer.llm_reviewer import ReviewError

    try:
        return args.func(args)
    except (ReviewError, RuntimeError, ValueError, FileNotFoundError) as exc:
        logging.getLogger("ai_reviewer").debug("failure", exc_info=True)
        print(f"error: {exc}", file=sys.stderr)
        return 1
