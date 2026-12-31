import pytest
from fastapi.testclient import TestClient

from ai_reviewer import web
from ai_reviewer.github_client import PullRequest

DIFF = """\
diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1,2 +1,3 @@
 import os
-x = 1
+x = 2
+y = 3
"""


@pytest.fixture
def client():
    web._load_pull_request.cache_clear()
    return TestClient(web.app)


def fake_github(monkeypatch, result):
    calls = []

    class FakeClient:
        def get_pull_request(self, owner, repo, number):
            calls.append((owner, repo, number))
            if isinstance(result, Exception):
                raise result
            return result

    monkeypatch.setattr(web, "GitHubClient", FakeClient)
    return calls


def test_page_and_health(client):
    assert "PatchLens" in client.get("/").text
    assert client.get("/healthz").json() == {"status": "ok"}


def test_scores_a_pasted_diff(client):
    body = client.post("/api/score", json={"diff": DIFF, "title": "Change x"}).json()
    assert body["level"] in {"Low", "Medium", "High"}
    assert 0 <= body["percentile"] <= 100
    assert (body["title"], body["file_count"], body["added"], body["removed"]) == ("Change x", 1, 2, 1)
    assert [f["path"] for f in body["files"]] == ["app.py"]


def test_scores_a_pull_request_and_asks_github_once(client, monkeypatch):
    pr = PullRequest("o", "r", 7, "Fix x", "", "sha", "https://github.com/o/r/pull/7", DIFF)
    calls = fake_github(monkeypatch, pr)
    for _ in range(2):
        body = client.post("/api/score", json={"pr": "https://github.com/o/r/pull/7"}).json()
        assert (body["title"], body["url"]) == ("Fix x", pr.html_url)
    assert calls == [("o", "r", 7)]


@pytest.mark.parametrize("message, status", [("GitHub API rate limit hit", 429), ("HTTP 404", 404)])
def test_github_errors_become_clear_answers(client, monkeypatch, message, status):
    fake_github(monkeypatch, RuntimeError(message))
    response = client.post("/api/score", json={"pr": "o/r#1"})
    assert response.status_code == status
    assert "GITHUB_TOKEN" not in response.json()["detail"]


@pytest.mark.parametrize("payload", [{"pr": "not a link"}, {"diff": "hello"}, {}])
def test_unusable_input_is_a_400(client, payload):
    assert client.post("/api/score", json=payload).status_code == 400


def test_a_huge_body_is_refused(client):
    assert client.post("/api/score", json={"diff": "x" * (web.MAX_BYTES + 1)}).status_code == 413
