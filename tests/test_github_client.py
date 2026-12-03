import pytest

from ai_reviewer.diff_parser import parse_unified_diff
from ai_reviewer.github_client import _comment_payload, _patch_to_diff, format_comment, parse_pr_ref
from ai_reviewer.llm_reviewer import ReviewComment


@pytest.mark.parametrize("ref,expected", [
    ("https://github.com/psf/requests/pull/6710", ("psf", "requests", 6710)),
    ("https://github.com/psf/requests/pull/6710/files", ("psf", "requests", 6710)),
    ("pallets/flask#5000", ("pallets", "flask", 5000)),
])
def test_parse_pr_ref(ref, expected):
    assert parse_pr_ref(ref) == expected


def test_parse_pr_ref_rejects_garbage():
    with pytest.raises(ValueError):
        parse_pr_ref("not a pr")


def test_files_endpoint_patches_rebuild_a_parseable_diff():
    files = [
        {"filename": "a.py", "status": "modified", "patch": "@@ -1,2 +1,2 @@\n x\n-y\n+z"},
        {"filename": "b.py", "status": "added", "patch": "@@ -0,0 +1 @@\n+new"},
        {"filename": "c.py", "previous_filename": "old_c.py", "status": "renamed", "patch": "@@ -1 +1 @@\n-p\n+q"},
        {"filename": "img.png", "status": "modified"},
    ]
    parsed = parse_unified_diff("\n".join(_patch_to_diff(f) for f in files))
    assert [(f.path, f.status) for f in parsed] == [
        ("a.py", "modified"), ("b.py", "added"), ("c.py", "renamed"), ("img.png", "modified")]
    assert parsed[0].added[0].new_lineno == 2
    assert parsed[2].old_path == "old_c.py"
    assert parsed[3].is_binary


def test_comment_payload_and_suggestion_block():
    c = ReviewComment(path="a.py", start_line=3, line=4, severity="major", category="bug",
                      title="Off by one", body="Use <=.", suggestion="for i in range(n + 1):\n    pass")
    payload = _comment_payload(c)
    assert payload["start_line"] == 3 and payload["line"] == 4 and payload["side"] == "RIGHT"
    assert "```suggestion\nfor i in range(n + 1):" in format_comment(c)
    single = c.model_copy(update={"start_line": 4, "suggestion": ""})
    assert "start_line" not in _comment_payload(single)
    assert "suggestion" not in format_comment(single)
