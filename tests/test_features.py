import math

import pytest

from ai_reviewer.diff_parser import parse_unified_diff
from ai_reviewer.risk.features import FEATURES, extract_features, is_generated, is_test


def test_size_and_diffusion_features(sample_diff):
    feats = extract_features(parse_unified_diff(sample_diff), "Add runner")
    assert set(feats) == set(FEATURES)
    # logo.png (binary) is ignored; 4 text files remain.
    assert feats["nf"] == 4
    assert feats["la"] == 4 + 3 + 1
    assert feats["ld"] == 2 + 1 + 2
    assert feats["churn"] == feats["la"] + feats["ld"]
    assert feats["n_new_files"] == 1 and feats["n_deleted_files"] == 1
    assert feats["nd"] == 2  # "app" and ""
    assert 0 < feats["entropy"] <= 1


def test_code_content_signals(sample_diff):
    feats = extract_features(parse_unified_diff(sample_diff), "Add runner")
    assert feats["dangerous_calls"] == 1  # `eval(`
    assert feats["todo_markers"] == 1
    assert feats["is_fix"] == 0


def test_fix_detection_uses_subject_only():
    assert extract_features([], "Fix crash when header missing\n\nlong body")["is_fix"] == 1
    assert extract_features([], "Add feature\n\nThis does not fix anything")["is_fix"] == 0


def test_entropy_even_spread_is_one():
    diff = "".join(
        f"diff --git a/{n}.py b/{n}.py\n--- a/{n}.py\n+++ b/{n}.py\n@@ -1 +1 @@\n-a\n+b\n" for n in "xyz"
    )
    assert extract_features(parse_unified_diff(diff))["entropy"] == pytest.approx(1.0)


def test_empty_change_has_all_zero_features():
    feats = extract_features([], "")
    assert all(v == 0 and not math.isnan(v) for v in feats.values())


@pytest.mark.parametrize("path,expected", [
    ("tests/test_api.py", True), ("src/api_test.go", True), ("web/app.spec.ts", True),
    ("src/testing_utils_impl.py", False), ("src/contest.py", False),
])
def test_is_test(path, expected):
    assert is_test(path) is expected


def test_generated_files():
    assert is_generated("frontend/package-lock.json")
    assert is_generated("static/app.min.js")
    assert not is_generated("src/app.js")
