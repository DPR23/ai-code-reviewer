"""LLM reviewer logic, tested against a fake Anthropic client (no network)."""

from types import SimpleNamespace

import pytest

from ai_reviewer.diff_parser import parse_unified_diff
from ai_reviewer.formatter import render_review
from ai_reviewer.llm_reviewer import (
    FALLBACK_BETA,
    LLMReviewer,
    ReviewComment,
    ReviewError,
    ReviewRefused,
    ReviewResult,
    validate_comments,
)


def comment(path="app/server.py", line=5, start_line=None, severity="major", suggestion="", **kw):
    return ReviewComment(
        path=path, line=line, start_line=start_line if start_line is not None else line,
        severity=severity, category=kw.get("category", "bug"), title=kw.get("title", "Problem"),
        body=kw.get("body", "Explanation."), suggestion=suggestion,
    )


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class FakeClient:
    """Mimics `client.beta.messages.stream(...)` and records each request."""

    def __init__(self, results, stop_reason="end_turn", model="claude-opus-5-5"):
        self.results = list(results)
        self.calls = []
        self.stop_reason = stop_reason
        self.model = model
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        result = self.results.pop(0) if self.results else None
        msg = SimpleNamespace(
            parsed_output=result, stop_reason=self.stop_reason, model=self.model,
            stop_details=SimpleNamespace(category="cyber") if self.stop_reason == "refusal" else None,
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200, iterations=None),
        )
        return FakeStream(msg)


@pytest.fixture
def files(sample_diff):
    return parse_unified_diff(sample_diff)


def test_validate_comments_anchors_and_folds(files):
    by_path = {f.path: f for f in files}
    inline, general = validate_comments([
        comment(line=5),                              # valid added line
        comment(path="./app/server.py", line=23),     # path normalised
        comment(line=40),                             # outside the diff -> general
        comment(path="nope.py", line=1),              # unknown file -> general
        comment(line=21, start_line=2, suggestion="x = 1"),  # range spans hunks -> collapsed
    ], by_path)
    assert [(c.path, c.start_line, c.line) for c in inline] == [
        ("app/server.py", 5, 5), ("app/server.py", 23, 23), ("app/server.py", 21, 21)]
    assert inline[2].suggestion == "" and "x = 1" in inline[2].body
    assert [c.line for c in general] == [40, 1]


def test_review_sends_expected_request_and_merges(files):
    result = ReviewResult(summary="Adds eval on user input.", verdict="request_changes",
                          comments=[comment(path="app/new_mod.py", line=3, severity="critical", category="security"),
                                    comment(line=2, severity="nit")])
    client = FakeClient([result])
    outcome = LLMReviewer(client=client).review(files, title="Add runner", description="desc")

    req = client.calls[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["thinking"] == {"type": "adaptive"}
    assert req["output_config"] == {"effort": "high"}
    assert req["output_format"] is ReviewResult
    assert req["fallbacks"] == "default" and req["betas"] == [FALLBACK_BETA]
    prompt = req["messages"][0]["content"]
    assert "<title>Add runner</title>" in prompt and "### app/new_mod.py (added)" in prompt
    assert "gone.py" in prompt  # deleted files are listed for context
    assert "logo.png" not in prompt.split("<diff>")[1]

    assert outcome.verdict == "request_changes"
    assert [c.severity for c in outcome.inline_comments] == ["critical", "nit"]  # sorted by severity
    assert {s.path for s in outcome.skipped} == {"logo.png"}
    body = render_review(outcome, None)
    assert "Found issues" in body and "1 critical, 1 nit" in body


def test_large_prs_are_split_into_batches(files):
    client = FakeClient([ReviewResult(summary=f"part {i}", verdict="approve", comments=[]) for i in range(5)])
    outcome = LLMReviewer(client=client, max_batch_chars=400).review(files)
    assert len(client.calls) > 1
    assert "This PR is large" in client.calls[0]["messages"][0]["content"]
    assert outcome.verdict == "approve"
    assert outcome.input_tokens == 1000 * len(client.calls)


def test_oversized_file_is_reported_not_truncated(files):
    client = FakeClient([ReviewResult(summary="ok", verdict="approve", comments=[]) for _ in range(5)])
    outcome = LLMReviewer(client=client, max_batch_chars=150).review(files)
    reasons = {s.path: s.reason for s in outcome.skipped}
    assert "too large" in reasons["app/server.py"]


def test_comment_cap(files):
    many = [comment(line=5, severity="minor", title=f"t{i}") for i in range(30)]
    client = FakeClient([ReviewResult(summary="s", verdict="comment", comments=many)])
    outcome = LLMReviewer(client=client, max_comments=10).review(files)
    assert len(outcome.inline_comments) == 10 and outcome.omitted_comments == 20


def test_refusal_raises(files):
    with pytest.raises(ReviewRefused, match="cyber"):
        LLMReviewer(client=FakeClient([None], stop_reason="refusal")).review(files)


def test_truncated_output_raises(files):
    with pytest.raises(ReviewError, match="token limit"):
        LLMReviewer(client=FakeClient([None], stop_reason="max_tokens")).review(files)


def test_no_fallback_param_for_models_without_it(files):
    client = FakeClient([ReviewResult(summary="s", verdict="approve", comments=[])])
    LLMReviewer(client=client, model="claude-haiku-5-5").review(files)
    assert "fallbacks" not in client.calls[0]
