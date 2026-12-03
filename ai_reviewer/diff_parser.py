"""Parse unified diffs (git / GitHub format) into structured per-file objects.

The parser tracks hunk lengths, so a removed line whose text starts with "--"
(rendered as "--- ...") is never mistaken for a file header.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)$")
DIFF_GIT_RE = re.compile(r'^diff --git "?a/(.*?)"? "?b/(.*?)"?$')


@dataclass
class DiffLine:
    kind: str  # "+" added, "-" removed, " " context
    text: str
    old_lineno: int | None
    new_lineno: int | None


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    header: str = ""
    lines: list[DiffLine] = field(default_factory=list)


@dataclass
class FileDiff:
    old_path: str | None
    new_path: str | None
    status: str = "modified"  # added | deleted | modified | renamed
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    @property
    def path(self) -> str:
        return self.new_path or self.old_path or ""

    @property
    def added(self) -> list[DiffLine]:
        return [ln for h in self.hunks for ln in h.lines if ln.kind == "+"]

    @property
    def removed(self) -> list[DiffLine]:
        return [ln for h in self.hunks for ln in h.lines if ln.kind == "-"]

    def commentable_lines(self) -> set[int]:
        """New-side line numbers GitHub accepts review comments on (side=RIGHT)."""
        return {
            ln.new_lineno
            for h in self.hunks
            for ln in h.lines
            if ln.kind in "+ " and ln.new_lineno is not None
        }

    def hunk_index(self, new_lineno: int) -> int | None:
        for i, h in enumerate(self.hunks):
            for ln in h.lines:
                if ln.new_lineno == new_lineno and ln.kind in "+ ":
                    return i
        return None

    def to_annotated(self) -> str:
        """Render the diff with explicit new-file line numbers for the LLM.

        Format per line: `<new line no> <marker> <code>`; removed lines carry no
        number because they cannot be commented on.
        """
        out = [f"### {self.path} ({self.status})"]
        if self.status == "renamed" and self.old_path:
            out[0] += f" - renamed from {self.old_path}"
        for h in self.hunks:
            out.append(f"@@ -{h.old_start},{h.old_len} +{h.new_start},{h.new_len} @@ {h.header}".rstrip())
            for ln in h.lines:
                num = f"{ln.new_lineno:>5}" if ln.new_lineno is not None else "     "
                out.append(f"{num} {ln.kind} {ln.text}")
        return "\n".join(out)


def _strip_prefix(path: str) -> str | None:
    path = path.strip().split("\t")[0]
    if path.startswith('"') and path.endswith('"'):
        path = path[1:-1]
    if path == "/dev/null":
        return None
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def parse_unified_diff(text: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    cur: FileDiff | None = None
    hunk: Hunk | None = None
    old_left = new_left = 0
    old_no = new_no = 0

    for raw in text.splitlines():
        # Inside a hunk: consume exactly as many lines as the header promised.
        if hunk is not None and (old_left > 0 or new_left > 0):
            if raw.startswith("\\"):  # "\ No newline at end of file"
                continue
            kind = raw[:1] if raw else " "
            body = raw[1:] if raw else ""
            if kind == "+":
                hunk.lines.append(DiffLine("+", body, None, new_no))
                new_no += 1
                new_left -= 1
            elif kind == "-":
                hunk.lines.append(DiffLine("-", body, old_no, None))
                old_no += 1
                old_left -= 1
            elif kind == " ":
                hunk.lines.append(DiffLine(" ", body, old_no, new_no))
                old_no += 1
                new_no += 1
                old_left -= 1
                new_left -= 1
            else:  # malformed: hunk shorter than declared; reparse as header
                hunk = None
                old_left = new_left = 0
            if hunk is not None:
                continue
        elif raw.startswith("\\"):
            continue

        m = DIFF_GIT_RE.match(raw)
        if m:
            cur = FileDiff(old_path=m.group(1), new_path=m.group(2))
            files.append(cur)
            hunk = None
            continue

        if raw.startswith("--- ") and (cur is None or cur.hunks):
            # Plain `diff -u` output without a "diff --git" line.
            cur = FileDiff(old_path=None, new_path=None)
            files.append(cur)
            hunk = None

        if cur is None:
            continue

        hm = HUNK_RE.match(raw)
        if hm:
            old_start, old_len = int(hm.group(1)), int(hm.group(2) or 1)
            new_start, new_len = int(hm.group(3)), int(hm.group(4) or 1)
            hunk = Hunk(old_start, old_len, new_start, new_len, hm.group(5).strip())
            cur.hunks.append(hunk)
            old_left, new_left = old_len, new_len
            old_no, new_no = old_start, new_start
            continue

        if raw.startswith("new file mode"):
            cur.status = "added"
        elif raw.startswith("deleted file mode"):
            cur.status = "deleted"
        elif raw.startswith("rename from "):
            cur.old_path = raw[len("rename from "):]
            cur.status = "renamed"
        elif raw.startswith("rename to "):
            cur.new_path = raw[len("rename to "):]
            cur.status = "renamed"
        elif raw.startswith("Binary files ") or raw.startswith("GIT binary patch"):
            cur.is_binary = True
        elif raw.startswith("--- "):
            cur.old_path = _strip_prefix(raw[4:])
            if cur.old_path is None:
                cur.status = "added"
        elif raw.startswith("+++ "):
            cur.new_path = _strip_prefix(raw[4:])
            if cur.new_path is None:
                cur.status = "deleted"

    for f in files:
        if f.status == "added":
            f.old_path = None
        elif f.status == "deleted":
            f.new_path = None
    return files
