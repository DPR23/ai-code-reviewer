"""The live demo: score a public pull request or a pasted diff in the browser.

It runs the risk model only. The Claude review needs a paid API key, so it stays in the GitHub
Action and the command line. Start it with `uvicorn ai_reviewer.web:app`.
"""

from __future__ import annotations

import html
import logging
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ValidationError

from ai_reviewer.diff_parser import parse_unified_diff
from ai_reviewer.github_client import parse_pr_ref
from ai_reviewer.risk.model import RiskModel

log = logging.getLogger(__name__)

MAX_BYTES = 1_000_000
MAX_FILES_SHOWN = 8
TITLE_RE = re.compile(r"<title>(.*?) by \S+ · Pull Request #\d+", re.DOTALL)
PAGE = Path(__file__).with_name("web.html").read_text(encoding="utf-8")

app = FastAPI(title="PatchLens", openapi_url=None)
model = RiskModel.load()


class ScoreRequest(BaseModel):
    pr: str = ""
    diff: str = ""
    title: str = ""


@app.api_route("/", methods=["GET", "HEAD"])
def page() -> HTMLResponse:
    return HTMLResponse(PAGE)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/score")
async def score(request: Request) -> dict:
    # Counted while reading, so that a huge upload is refused before it fills the memory.
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(413, "That is too large for this demo. The limit is 1 MB.")
    try:
        change = ScoreRequest.model_validate_json(bytes(body))
    except ValidationError:
        raise HTTPException(400, "The request is not valid JSON.") from None
    return await run_in_threadpool(_score, change)


def _score(change: ScoreRequest) -> dict:
    title, url, diff = change.title.strip(), "", change.diff
    if change.pr.strip():
        title, url, diff = _load_pull_request(change.pr.strip())
    files = parse_unified_diff(diff)
    if not any(f.hunks for f in files):
        raise HTTPException(400, "No code changes found. Paste the output of git diff.")
    report = model.score(files, title)
    return {
        "title": title,
        "url": url,
        "level": report.level,
        "percentile": round(report.percentile),
        "factors": [f.describe() for f in report.factors],
        "files": [{"path": f.path, "percentile": round(f.percentile)} for f in report.files[:MAX_FILES_SHOWN]],
        "file_count": len(files),
        "added": sum(len(f.added) for f in files),
        "removed": sum(len(f.removed) for f in files),
    }


@lru_cache(maxsize=128)
def _load_pull_request(ref: str) -> tuple[str, str, str]:
    """The title, link and diff, read from GitHub's public pages.

    Not from its API, which allows 60 requests an hour per address without a token: free hosting
    shares its addresses, so that quota is usually used up by others.
    """
    try:
        owner, repo, number = parse_pr_ref(ref)
    except ValueError:
        raise HTTPException(400, "That is not a pull request link. Example: "
                                 "https://github.com/owner/repo/pull/123") from None
    url = f"https://github.com/{quote(owner, safe='')}/{quote(repo, safe='')}/pull/{number}"
    diff = _read(f"{url}.diff")
    if len(diff) > MAX_BYTES:
        raise HTTPException(413, "That pull request is too large for this demo. The limit is 1 MB.")
    # The title is a small input to the model, so a page without one is no reason to fail.
    found = TITLE_RE.search(_read(url).decode("utf-8", "replace"))
    return html.unescape(found[1]) if found else "", url, diff.decode("utf-8", "replace")


def _read(url: str) -> bytes:
    """The start of a page: enough to see whether it is over the limit, never more."""
    try:
        with requests.get(url, stream=True, timeout=20, headers={"User-Agent": "patchlens-demo"}) as r:
            if r.status_code == 404:
                raise HTTPException(404, "GitHub did not find that pull request. Is it public?")
            if r.status_code in (403, 429):
                raise HTTPException(429, "GitHub is limiting this demo right now. "
                                         "Try an example, or paste a diff.")
            r.raise_for_status()
            data = bytearray()
            for chunk in r.iter_content(64 * 1024):
                data += chunk
                if len(data) > MAX_BYTES:
                    break
            return bytes(data)
    except requests.RequestException as exc:
        log.warning("GitHub request failed: %s", exc)
        raise HTTPException(502, "GitHub did not answer. Please try again.") from exc
