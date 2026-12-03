from ai_reviewer.diff_parser import parse_unified_diff


def test_parses_all_files_and_statuses(sample_diff):
    files = parse_unified_diff(sample_diff)
    assert [f.path for f in files] == ["app/server.py", "app/new_mod.py", "new_name.py", "logo.png", "gone.py"]
    assert [f.status for f in files] == ["modified", "added", "renamed", "modified", "deleted"]
    assert files[2].old_path == "old_name.py"
    assert files[3].is_binary
    assert files[4].new_path is None and files[4].path == "gone.py"


def test_line_numbers_and_removed_line_starting_with_dashes(sample_diff):
    server = parse_unified_diff(sample_diff)[0]
    assert len(server.hunks) == 2
    added = [(ln.new_lineno, ln.text) for ln in server.added]
    assert added == [
        (2, "import subprocess"),
        (5, '    name = request.args.get("name")'),
        (22, "    b = 2"),
        (23, "    c = 3"),
    ]
    # "--- old SQL comment line" inside a hunk is a removed line, not a file header.
    removed = [(ln.old_lineno, ln.text) for ln in server.removed]
    assert removed == [(4, '    name = request.args["name"]'), (21, "-- old SQL comment line")]


def test_commentable_lines_are_new_side_only(sample_diff):
    server = parse_unified_diff(sample_diff)[0]
    assert server.commentable_lines() == {1, 2, 3, 4, 5, 6, 21, 22, 23, 24}
    assert server.hunk_index(2) == 0
    assert server.hunk_index(23) == 1
    assert server.hunk_index(100) is None


def test_annotated_render_shows_numbers_for_new_lines(sample_diff):
    text = parse_unified_diff(sample_diff)[0].to_annotated()
    assert text.splitlines()[0] == "### app/server.py (modified)"
    assert "    2 + import subprocess" in text
    assert "      - " in text  # removed lines carry no number


def test_plain_diff_without_git_header():
    diff = "--- a.py\n+++ a.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n--- b.py\n+++ b.py\n@@ -1 +1,2 @@\n y\n+z\n"
    files = parse_unified_diff(diff)
    assert [f.path for f in files] == ["a.py", "b.py"]
    assert files[1].added[0].new_lineno == 2


def test_empty_diff():
    assert parse_unified_diff("") == []
