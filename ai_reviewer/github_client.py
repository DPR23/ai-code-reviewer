"""Minimal GitHub REST client: fetch a PR and its diff, post a review."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import requests

from ai_reviewer.llm_reviewer import ReviewComment

log = logging.getLogger(__name__)
API = "https://api.github.com"
PR_URL_RE = re.compile(r"github\.com/([^/]+)/([^/]+)/pull/(\d+)")
PR_SHORT_RE = re.compile(r"^([\w.-]+)/([\w.-]+)#(\d+)$")
MARKER = "<!-- ai-code-reviewer -->"


def parse_pr_ref(ref: str) -> tuple[str, str, int]:
    m = PR_URL_RE.search(ref) or PR_SHORT_RE.match(ref.strip())
    if not m:
        raise ValueError(f"Not a PR reference: {ref!r} (use a PR URL or owner/repo#123)")
    return m.group(1), m.group(2), int(m.group(3))


@dataclass
class PullRequest:
    owner: str
    repo: str
    number: int
    title: str
    body: str
    head_sha: str
    html_url: str
    diff: str


def format_comment(c: ReviewComment) -> str:
    icon = {"critical": "🔴", "major": "🟠", "minor": "🟡", "nit": "⚪"}[c.severity]
    text = f"{icon} **{c.severity.capitalize()} · {c.category}: {c.title}**\n\n{c.body.strip()}"
    if c.suggestion.strip():
        text += f"\n\n```suggestion\n{c.suggestion.rstrip()}\n```"
    return text


class GitHubClient:
    def __init__(self, token: str | None = None):
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ai-code-reviewer",
        })
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def _get(self, path: str, accept: str | None = None, **params) -> requests.Response:
        headers = {"Accept": accept} if accept else None
        r = self.session.get(f"{API}{path}", headers=headers, params=params, timeout=30)
        if r.status_code == 403 and "rate limit" in r.text.lower():
            raise RuntimeError("GitHub API rate limit hit; set GITHUB_TOKEN to raise the limit.")
        return r

    def get_pull_request(self, owner: str, repo: str, number: int) -> PullRequest:
        r = self._get(f"/repos/{owner}/{repo}/pulls/{number}")
        if not r.ok:
            raise RuntimeError(f"GitHub returned HTTP {r.status_code} for {owner}/{repo}#{number}: "
                               f"{_error_message(r)} (private repos need GITHUB_TOKEN)")
        meta = r.json()
        return PullRequest(
            owner=owner, repo=repo, number=number,
            title=meta.get("title") or "", body=meta.get("body") or "",
            head_sha=meta["head"]["sha"], html_url=meta["html_url"],
            diff=self.get_diff(owner, repo, number),
        )

    def get_diff(self, owner: str, repo: str, number: int) -> str:
        r = self._get(f"/repos/{owner}/{repo}/pulls/{number}", accept="application/vnd.github.diff")
        if r.ok:
            return r.text
        # Very large PRs: GitHub refuses the .diff media type (406), but the
        # paginated files endpoint still returns per-file patches.
        log.info("Full diff unavailable (HTTP %s); rebuilding it from the files endpoint", r.status_code)
        parts, page = [], 1
        while True:
            fr = self._get(f"/repos/{owner}/{repo}/pulls/{number}/files", per_page=100, page=page)
            fr.raise_for_status()
            batch = fr.json()
            for f in batch:
                parts.append(_patch_to_diff(f))
            if len(batch) < 100:
                break
            page += 1
        return "\n".join(parts)

    def post_review(self, pr: PullRequest, body: str, comments: list[ReviewComment]) -> str:
        url = f"{API}/repos/{pr.owner}/{pr.repo}/pulls/{pr.number}/reviews"
        payload = {
            "commit_id": pr.head_sha,
            "body": f"{MARKER}\n{body}",
            "event": "COMMENT",  # the bot never approves or blocks; humans decide
            "comments": [_comment_payload(c) for c in comments],
        }
        r = self.session.post(url, json=payload, timeout=60)
        if r.status_code == 422 and comments:
            # A line GitHub will not accept (e.g. the PR moved on). Keep the feedback
            # by folding every comment into the review body instead.
            log.warning("GitHub rejected inline comments (%s); posting them in the review body", r.text[:200])
            folded = "\n\n".join(f"`{c.path}:{c.line}`\n\n{format_comment(c)}" for c in comments)
            payload |= {"comments": [], "body": f"{payload['body']}\n\n### Line comments\n\n{folded}"}
            r = self.session.post(url, json=payload, timeout=60)
        if not r.ok:
            raise RuntimeError(f"Posting the review failed: HTTP {r.status_code} {_error_message(r)} "
                               "(the token needs pull-requests: write)")
        return r.json().get("html_url", pr.html_url)


def _error_message(r: requests.Response) -> str:
    try:
        return str(r.json().get("message", ""))[:200]
    except ValueError:
        return r.text[:200]


def _comment_payload(c: ReviewComment) -> dict:
    p = {"path": c.path, "line": c.line, "side": "RIGHT", "body": format_comment(c)}
    if c.start_line != c.line:
        p |= {"start_line": c.start_line, "start_side": "RIGHT"}
    return p


def _patch_to_diff(f: dict) -> str:
    path, old = f["filename"], f.get("previous_filename") or f["filename"]
    status = f.get("status")
    head = [f"diff --git a/{old} b/{path}"]
    if status == "added":
        head += ["new file mode 100644", "--- /dev/null", f"+++ b/{path}"]
    elif status == "removed":
        head += ["deleted file mode 100644", f"--- a/{old}", "+++ /dev/null"]
    else:
        if status == "renamed":
            head += [f"rename from {old}", f"rename to {path}"]
        head += [f"--- a/{old}", f"+++ b/{path}"]
    patch = f.get("patch")
    if patch is None:
        head.append(f"Binary files a/{old} and b/{path} differ")
        return "\n".join(head)
    return "\n".join(head) + "\n" + patch
