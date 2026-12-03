"""SZZ labelling on a tiny, fully controlled git history."""

import subprocess
from pathlib import Path

import pytest

from ai_reviewer.risk.mining import bug_inducing_for_fix, build_dataset, list_commits


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for name, content in files.items():
        (repo / name).write_text(content)
        _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def history(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    shas = {}
    shas["initial"] = _commit(repo, {"calc.py": "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n"},
                              "Initial calculator")
    shas["bug"] = _commit(repo, {"calc.py": "def add(a, b):\n    return a + b + 1\n\n\ndef sub(a, b):\n    return a - b\n"},
                          "Tweak add implementation")
    shas["docs"] = _commit(repo, {"README.md": "# Calc\n"}, "Add readme")
    shas["feature"] = _commit(repo, {"calc.py": "def add(a, b):\n    return a + b + 1\n\n\ndef sub(a, b):\n    return a - b\n\n\n"
                                                "def mul(a, b):\n    return a * b\n"}, "Add mul")
    shas["fix"] = _commit(repo, {"calc.py": "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n\n\n"
                                            "def mul(a, b):\n    return a * b\n"}, "Fix off-by-one in add")
    return repo, shas


def test_list_commits_oldest_first(history):
    repo, shas = history
    commits = list_commits(repo, 10)
    assert [c.sha for c in commits] == [shas[k] for k in ("initial", "bug", "docs", "feature", "fix")]


def test_szz_blames_the_commit_that_introduced_the_line(history):
    repo, shas = history
    assert bug_inducing_for_fix(repo, shas["fix"]) == {shas["bug"]}


def test_build_dataset_labels_and_filters(history):
    repo, shas = history
    df = build_dataset(repo, "calc", max_commits=10)
    assert shas["docs"] not in set(df["sha"])  # docs-only commits are excluded
    labels = dict(zip(df["sha"], df["label"]))
    assert labels[shas["bug"]] == 1
    assert labels[shas["initial"]] == 0 and labels[shas["feature"]] == 0
    assert df.loc[df["sha"] == shas["fix"], "is_fix"].item() == 1
