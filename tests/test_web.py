import pytest
import requests
from fastapi.testclient import TestClient

from ai_reviewer import web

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


def fake_github(monkeypatch, pages):
    """`pages` maps a URL to (status, text)."""
    calls = []

    class Response:
        def __init__(self, status, text):
            self.status_code, self.text = status, text

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(str(self.status_code))

        def iter_content(self, size):
            data = self.text.encode()
            return (data[i:i + size] for i in range(0, len(data), size))

    def get(url, **kwargs):
        calls.append(url)
        return Response(*pages[url])

    monkeypatch.setattr(web.requests, "get", get)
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


PR = "https://github.com/o/r/pull/7"
TITLE = "<html><title>Fix &lt;x&gt; by me · Pull Request #7 · o/r · GitHub</title>"


def test_scores_a_pull_request_and_asks_github_once(client, monkeypatch):
    calls = fake_github(monkeypatch, {f"{PR}.diff": (200, DIFF), PR: (200, TITLE)})
    for _ in range(2):
        body = client.post("/api/score", json={"pr": f"{PR}/files"}).json()
        assert (body["title"], body["url"], body["added"]) == ("Fix <x>", PR, 2)
    assert calls == [f"{PR}.diff", PR]


def test_a_page_without_a_title_is_still_scored(client, monkeypatch):
    fake_github(monkeypatch, {f"{PR}.diff": (200, DIFF), PR: (200, "<html>")})
    body = client.post("/api/score", json={"pr": "o/r#7"}).json()
    assert (body["title"], body["file_count"]) == ("", 1)


@pytest.mark.parametrize("status, expected", [(404, 404), (429, 429), (500, 502)])
def test_github_errors_become_clear_answers(client, monkeypatch, status, expected):
    fake_github(monkeypatch, {f"{PR}.diff": (status, "")})
    assert client.post("/api/score", json={"pr": PR}).status_code == expected


def test_a_huge_pull_request_is_refused(client, monkeypatch):
    fake_github(monkeypatch, {f"{PR}.diff": (200, "x" * (web.MAX_BYTES + 1))})
    assert client.post("/api/score", json={"pr": PR}).status_code == 413


@pytest.mark.parametrize("payload", [{"pr": "not a link"}, {"diff": "hello"}, {}])
def test_unusable_input_is_a_400(client, payload):
    assert client.post("/api/score", json=payload).status_code == 400


def test_a_huge_body_is_refused(client):
    assert client.post("/api/score", json={"diff": "x" * (web.MAX_BYTES + 1)}).status_code == 413
