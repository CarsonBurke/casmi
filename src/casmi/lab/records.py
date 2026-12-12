"""Experiment records: one append-only markdown file per experiment under docs/experiments/, in place of one shared
ABLATIONS.md that every line appended to (every merge between lines conflicted at its tail, and reading "the record"
meant reading megabytes).

A record is `docs/experiments/<date>_<line>_<arm>.md`, written by its line, and starts with a header:

    ---
    date: 2026-11-21
    line: maint
    arm: cpufast-key-gate
    status: completed
    result: the key gate's skeleton pass is 4.1x faster, bit-exact on 19.35M SMILES
    ---

`status` and `result` are the only fields rewritten in place, and only by the record's owner; everything below the
header is appended to, never edited (a correction is a new dated section citing its evidence). Optional fields:
topics (comma-separated tags from `TOPICS`), brief, code, runs, scratch, receipts. `find TERM...` searches the records,
the ideas (docs/ideas/, `casmi.ideas`) and the lead's notes, a module or file by its current and former names
alike (`casmi._moved`); `check` checks the ideas too. The index
(docs/experiments/README.md) is generated from the headers; a merge conflict in it is resolved by regenerating it.

    python -m casmi.records new maint cpufast-key-gate   # a record's skeleton, today's date
    python -m casmi.records index                        # regenerate the index
    python -m casmi.records check                        # what tests/lab/test_records.py checks
    python -m casmi.records convert                      # a branch: merge main, its ABLATIONS.md hunks as records

`split` made docs/experiments/ from ABLATIONS.md once (the cutover), moving text verbatim: every "### " entry under
"Completed ablations" and "Planned, in order", and every later "## " entry (its text before its first "### " one
record, each "### " in it another), named from its title's date (else the date git blame gives its heading), its
line (an "(agent X" tag, a known line name opening its title, its parent entry's, else "legacy") and its title;
a "###" whose title names another line than its "##" does is put under that line's latest "##" (lines all appended
to the tail, under whichever "##" was last).
MOVED.md maps each old heading to its file. ABLATIONS.md keeps what is not per-experiment: the queue, the plan's
list and the current-state table; its validation protocol moved to docs/validation.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from casmi import _moved

ROOT = Path(__file__).resolve().parents[3]  # every path below is relative to it, read when used
DIR = "docs/experiments"
INDEX = f"{DIR}/README.md"
MOVED = f"{DIR}/MOVED.md"
LOG = "ABLATIONS.md"
VALIDATION = "docs/validation.md"
FIELDS = ("date", "line", "arm", "status", "result")  # required, in this order
OPTIONAL = ("topics", "brief", "code", "runs", "scratch", "receipts", "parent", "moved_from")
TOPICS = ("domain-token", "instrument-shift", "spectrum-density", "catalogue-prior", "popularity", "shortcut-leakage",
          "dev-panels", "eval-protocol", "metric-key", "board-probes", "retrieval-recall", "shortlist", "formula-adduct",
          "library-matching", "analogs", "c3-absent-truth", "generation", "editsearch-guided", "forward-model", "omni",
          "inverse", "writer", "ranker-gbdt", "neural-ranker", "decision-layer-2q", "likelihood-q", "prior-shift",
          "np-chemistry", "e180", "data-sources", "training-recipe", "architecture", "checkpoints-ema",
          "kaggle-serving", "release", "compute-infra", "speed", "toy")  # `topics:` tags; `check` rejects others
# what `find` searches besides the records: the lead's notes, the project docs and the advisors' reports
NOTES = ("data/tmp/handoff_20261121/*.md", "data/tmp/handoff_20261121/inbox/*.md", "docs/*.md", "docs/ideas/*.md",
         "data/tmp/astra2/*.md", "data/tmp/neon/*.md")
STATUSES = ("planned", "running", "completed", "stopped", "invalidated", "legacy", "unknown")
CONTAINERS = ("Completed ablations", "Planned, in order")  # "##" sections whose "###" entries are records
STAY = ("Current state", "Queued", "Planned, in order")  # "##" sections ABLATIONS.md keeps
MOVED_OUT = "Validation protocol"  # to docs/validation.md
VALIDATION_HEADING = "## Historical validation protocol (moved from ABLATIONS.md, 2026-11-21)"
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
HEADING = re.compile(r"^(#{1,6}) (.*\S)\s*$")
DATE = re.compile(r"\b(20\d\d-\d\d-\d\d)\b")
AGENT = re.compile(r"\(agent `?([A-Za-z0-9][\w-]*)")
NAME = re.compile(r"^(\d{4}-\d\d-\d\d)_([a-z0-9][a-z0-9-]*)_([a-z0-9][a-z0-9-]*)\.md$")
CITE = re.compile(r"docs/experiments/[\w./-]+?\.md\b")
LINK = re.compile(r"(?:\.\./)*ABLATIONS\.md#([^)\s>`'\"]+)")  # a link to an anchor in ABLATIONS.md
ANCHOR = re.compile(r'<a (?:id|name)="([^"]+)"')
LINES = re.compile(r"[^\n]*\n|[^\n]+\Z")
CONFLICT = re.compile(r"^(<{7}|>{7}|\|{7})( |$)", re.M)
ATTRIBUTES = f"{INDEX} merge=union\n"  # .gitattributes: the index's rows from both sides; `index` then tidies
Lines = set[str] | dict[str, bool]  # line names, or `known_lines`' map of them to whether they are only archived


@dataclass
class Entry:
    """A unit of ABLATIONS.md: a record, the preamble, or a section it keeps or moves out (`kind`). `key` is its
    identity across versions of the file: (heading level, title, occurrence of that pair so far)."""

    kind: str  # "preamble", "record", "stay" (kept in ABLATIONS.md), "moved" (to docs/validation.md), "container"
    level: int
    title: str
    lines: list[str]
    start: int  # 0-based line of its heading in the file
    parent: str | None = None  # the "##" title above a "###" record
    key: tuple = field(default=())

    @property
    def text(self) -> str:
        return "".join(self.lines)


def lines_of(text: str) -> list[str]:
    """`text`'s lines with their newlines, split at "\n" only (as git counts lines; `str.splitlines` also splits at
    form feeds and other separators)."""
    return LINES.findall(text)


def headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """(line, level, title) of every ATX heading outside code fences (a fence closes at a run of its own character
    at least as long as its opening one)."""
    out, fence = [], None
    for i, line in enumerate(lines):
        if m := FENCE.match(line):
            run = m[1]
            if fence is None:
                fence = run
            elif run[0] == fence[0] and len(run) >= len(fence) and not line.strip()[len(run):]:
                fence = None
        elif fence is None and (m := HEADING.match(line)):
            out.append((i, len(m[1]), m[2]))
    return out


def split_log(text: str) -> list[Entry]:
    """ABLATIONS.md's text as its entries, in order, covering every line once."""
    lines = lines_of(text)
    marks = [(i, lv, t) for i, lv, t in headings(lines) if lv in (2, 3)]
    tops = [(i, t) for i, lv, t in marks if lv == 2]
    entries = [Entry("preamble", 1, "", lines[: tops[0][0] if tops else len(lines)], 0)]
    for n, (i, title) in enumerate(tops):
        end = tops[n + 1][0] if n + 1 < len(tops) else len(lines)
        subs = [(j, t) for j, lv, t in marks if lv == 3 and i < j < end]
        head_end = subs[0][0] if subs else end
        if title == MOVED_OUT:
            entries.append(Entry("moved", 2, title, lines[i:end], i))
            continue
        if title in STAY and title not in CONTAINERS:
            entries.append(Entry("stay", 2, title, lines[i:end], i))
            continue
        container = title in CONTAINERS
        kind = "stay" if title in STAY else "container" if container else "record"
        if kind == "container" and "".join(lines[i + 1 : head_end]).strip():
            raise ValueError(f"'## {title}' has text before its first entry, which a split would drop")
        entries.append(Entry(kind, 2, title, lines[i:head_end], i))
        for m, (j, sub) in enumerate(subs):
            stop = subs[m + 1][0] if m + 1 < len(subs) else end
            entries.append(Entry("record", 3, sub, lines[j:stop], j, parent=None if container else title))
    seen: Counter = Counter()
    for e in entries:
        seen[(e.level, e.title)] += 1
        e.key = (e.level, e.title, seen[(e.level, e.title)])
    return entries


def slug(title: str, limit: int = 60) -> str:
    """A file-name stem from a title: its dates, parentheticals and punctuation dropped, kebab-case."""
    t = DATE.sub(" ", re.sub(r"\([^)]*\)", " ", title)).lower()
    words = re.findall(r"[a-z0-9]+", t)
    out = ""
    for w in words:
        if len(out) + len(w) + (1 if out else 0) > limit:
            break
        out = f"{out}-{w}" if out else w
    return out or "entry"


def kebab(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "unknown"


def named_line(title: str, lines: Lines) -> str | None:
    """The line a title names: an "(agent X" tag, or a known line name opening it, before a colon or a "·" in any
    case ("2026-11-21 · ranker: ...", "Omni-full: ...") or before a space spelled as its branch is ("omni-scale m1
    diagnosis: ...", not "One model ..."). An archived line (`lines[name]` true, see `known_lines`) counts only
    spelled as its branch is before a colon or a "·": archived names include words that open other titles
    ("one cast-preserving ...", "Make-fast: ...")."""
    if m := AGENT.search(title):
        return m[1].lower()
    rest = DATE.sub("", title, count=1).strip(" ·:—-")

    def archived(name: str) -> bool:
        return isinstance(lines, dict) and lines[name]

    if (m := re.match(r"([A-Za-z0-9][\w-]*)\s*[:·]", rest)) and (name := m[1].lower()) in lines \
            and (m[1] == name or not archived(name)):
        return name
    if (m := re.match(r"([a-z0-9][a-z0-9-]*)(?=[\s,]|$)", rest)) and m[1] in lines and not archived(m[1]):
        return m[1]
    return None


def line_of(title: str, parent: str | None, lines: Lines) -> str | None:
    """The line an entry's title names, else the one its parent's names."""
    return named_line(title, lines) or (named_line(parent, lines) if parent else None)


def reparent(entries: list[Entry], lines: Lines) -> None:
    """A "###" record whose title names a line other than its "##" parent's is that line's: every line appended to
    the file's tail, so its entries sit under whichever line's "##" was last. Its parent becomes the nearest "##"
    before it that names its line, else none."""
    last: dict[str, str] = {}  # line -> the title of the latest "##" record naming it
    for e in entries:
        if e.level == 2 and e.kind == "record" and (line := named_line(e.title, lines)):
            last[line] = e.title
        elif e.level == 3 and e.parent and (line := named_line(e.title, lines)) \
                and named_line(e.parent, lines) not in (None, line):
            e.parent = last.get(line)


def header(fields: dict[str, str]) -> str:
    """A record's header: the required fields in order, the optional ones, then any other a line added, as given."""
    known = [k for k in FIELDS + OPTIONAL if k in fields]
    keys = known + [k for k in fields if k not in known]
    return "---\n" + "".join(f"{k}: {fields[k]}\n" for k in keys) + "---\n"


def parse(text: str) -> tuple[dict[str, str], str]:
    """A record's header fields and its body."""
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end < 0:
        return {}, text
    fields = {}
    for row in text[4:end].splitlines():
        k, sep, v = row.partition(":")
        if sep:
            fields[k.strip()] = v.strip()
    return fields, text[end + 5 :]


def at(rel: str) -> Path:
    return ROOT / rel


def git(*args: str, check: bool = True) -> str:
    # bytes decoded as they are: text mode would turn a CRLF into "\n"
    return subprocess.run(["git", *args], cwd=ROOT, check=check, capture_output=True).stdout.decode()


def blame_dates(rev: str, path: str = LOG) -> list[str]:
    """Per line of `path` at `rev`, the date of the commit that last wrote it, in its committer's time zone (git's
    `%cs`, the date its author would have written)."""
    out, stamp, day = [], {}, {}
    sha = None
    for row in git("blame", "--line-porcelain", rev, "--", path).splitlines():
        if re.match(r"^[0-9a-f]{40} ", row):
            sha = row[:40]
        elif row.startswith("committer-time "):
            stamp[sha] = int(row.split()[1])
        elif row.startswith("committer-tz "):
            tz = dt.datetime.strptime(row.split()[1], "%z").tzinfo
            day[sha] = dt.datetime.fromtimestamp(stamp[sha], tz).date().isoformat()
        elif row.startswith("\t"):
            out.append(day[sha])
    return out


def known_lines() -> dict[str, bool]:
    """The lines' names, each mapped to whether it is only archived: the branches and the worktrees (False), and
    the archived branches (refs/archive/<name>) that are neither (True)."""
    heads = git("for-each-ref", "--format=%(refname:short)", "refs/heads").split()
    trees = [p.name for p in (ROOT / ".worktrees").glob("*") if p.is_dir()]
    archived = [r.removeprefix("refs/archive/") for r in git("for-each-ref", "--format=%(refname)", "refs/archive").split()]
    return {n.lower(): True for n in archived} | {n.lower(): False for n in heads + trees}


def name_records(entries: list[Entry], dates: list[str] | None, lines: Lines, taken: set[str],
                 default_line: str = "legacy", today: str | None = None) -> dict[tuple, str]:
    """A file name per record entry (by key), unique against `taken` (which it extends)."""
    names = {}
    for e in entries:
        if e.kind != "record":
            continue
        m = DATE.search(e.title)
        date = m[1] if m else dates[e.start] if dates else today or dt.date.today().isoformat()
        line = kebab(line_of(e.title, e.parent, lines) or default_line)
        arm = slug(e.title)
        arm = arm[len(line) + 1 :] if arm.startswith(f"{line}-") else arm  # "omni2: ..." under line omni2
        stem = f"{date}_{line}_{arm}"
        name, n = f"{stem}.md", 1
        while name in taken:
            n += 1
            name = f"{stem}-{n}.md"
        taken.add(name)
        names[e.key] = name
    return names


def record_text(e: Entry, name: str, moved_from: str | None = None, status: str = "legacy") -> str:
    date, line, arm = NAME.match(name).groups()
    fields = {"date": date, "line": line, "arm": arm, "status": status, "result": "unknown"}
    if e.parent:
        fields["parent"] = e.parent
    if moved_from:
        fields["moved_from"] = moved_from
    return header(fields) + e.text


def kept_log(preamble: str, stays: list[Entry]) -> str:
    """ABLATIONS.md after the cutover: its preamble pointing at docs/experiments/, then the sections it keeps."""
    return preamble + "".join(e.text for e in stays)


def split(rev: str = "HEAD") -> None:
    """The cutover: docs/experiments/ from ABLATIONS.md at `rev`, verbatim (see the module docstring)."""
    text = git("show", f"{rev}:{LOG}")
    sha = git("rev-parse", "--short=8", rev).strip()
    entries = split_log(text)
    lines = known_lines()
    reparent(entries, lines)
    names = name_records(entries, blame_dates(rev), lines, set())
    at(DIR).mkdir(parents=True, exist_ok=True)
    for e in entries:
        if e.kind == "record":
            where = f"ABLATIONS.md line {e.start + 1} at {sha}"
            (at(DIR) / names[e.key]).write_text(record_text(e, names[e.key], where))
    rows = [f"| {'#' * e.level} {e.title.replace('|', chr(92) + '|')} | {e.key[2]} | {e.start + 1} | "
            f"[{names[e.key]}]({names[e.key]}) |\n" for e in entries if e.kind == "record"]
    at(MOVED).write_text(
        "# ABLATIONS.md, split into records\n\n"
        f"ABLATIONS.md was split into this directory after commit `{sha}`, the last to hold the whole file: "
        f"`git show {sha}:ABLATIONS.md` reads it, and `git blame -C -C {sha} -- ABLATIONS.md` gives authorship. "
        "Each heading below (with its occurrence, where a title repeats, and its line there) is now the file "
        "beside it; `python -m casmi.records convert` reads this table.\n\n"
        "| heading | occurrence | line | record |\n|---|---|---|---|\n" + "".join(rows))
    body = "".join("".join(e.lines[1:]) for e in entries if e.kind == "moved")
    if body:
        at(VALIDATION).write_text(at(VALIDATION).read_text().rstrip("\n") + "\n\n" + VALIDATION_HEADING + "\n" + body)
    stays = [e for e in entries if e.kind == "stay"]
    at(LOG).write_text(kept_log(PREAMBLE, stays))
    attributes = at(".gitattributes")
    existing = attributes.read_text() if attributes.exists() else ""
    if ATTRIBUTES not in existing:
        attributes.write_text(existing + ("\n" if existing and not existing.endswith("\n") else "") + ATTRIBUTES)
    log = at(LOG).read_text()
    for left in relink(anchor_targets(text, entries, names), kept_anchors(log))[1]:
        print(f"split: a link to an anchor ABLATIONS.md never had, left as it is: {left}")
    index()


PREAMBLE = """# Ablations

Experiment records live one per experiment in [docs/experiments/](docs/experiments/README.md) (index generated by
`python -m casmi.records index`; the record format and how to start one: `python -m casmi.records --help`). This file
keeps what is not per-experiment: the current state, the queue and the plan. Its old entries were moved there
verbatim on 2026-11-21 ([MOVED.md](docs/experiments/MOVED.md)); its validation protocol is in
[docs/validation.md](docs/validation.md).

"""


def anchor_slugs(text: str) -> list[tuple[int, str]]:
    """(line, anchor) of every heading in a markdown text, as GitHub renders them: lowercased, characters other than
    letters, digits, "_", "-" and spaces dropped, spaces as "-", a repeat suffixed "-1", "-2", ..."""
    out, seen = [], Counter()
    for i, _, title in headings(lines_of(text)):
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        out.append((i, f"{slug}-{seen[slug]}" if seen[slug] else slug))
        seen[slug] += 1
    return out


def anchor_targets(text: str, entries: list[Entry], names: dict[tuple, str]) -> dict[str, str]:
    """Where each anchor of the old ABLATIONS.md went, relative to the repository: a record (its heading's anchor,
    and any `<a id>` in it), or, for the moved validation protocol, docs/validation.md's heading for it. `names`:
    the record each entry key went to (an entry without one has no target)."""
    owner, out = {}, {}
    for e in entries:
        for i in range(e.start, e.start + len(e.lines)):
            owner[i] = e
    for i, slug in anchor_slugs(text):
        e = owner[i]
        if e.kind == "record" and e.key in names:
            out[slug] = f"{DIR}/{names[e.key]}"
        elif e.kind == "moved":
            out[slug] = f"{VALIDATION}#{anchor_slugs(VALIDATION_HEADING)[0][1]}"
    for e in entries:
        if e.kind == "record" and e.key in names:
            out |= {a: f"{DIR}/{names[e.key]}" for a in ANCHOR.findall(e.text)}
    return out


def kept_anchors(log: str) -> set[str]:
    """The anchors a (kept) ABLATIONS.md text has: its headings' and its `<a id>`s."""
    return {a for _, a in anchor_slugs(log)} | set(ANCHOR.findall(log))


def relink(targets: dict[str, str], kept: set[str]) -> tuple[list[str], list[str]]:
    """Point every tracked markdown file's links to moved ABLATIONS.md anchors (`targets`, from `anchor_targets`)
    where they went; return the files changed, and the links left that are not to an anchor ABLATIONS.md keeps
    (`kept`)."""
    changed, left = [], []
    for rel in git("ls-files", "*.md").split():
        path = at(rel)
        if rel.startswith(DIR + "/") or not path.is_file():
            continue
        text = path.read_text()
        here = path.parent

        def to(m: re.Match, here: Path = here) -> str:
            if (target := targets.get(m[1])) is None:
                return m[0]
            file, sep, frag = target.partition("#")
            return os.path.relpath(at(file), here) + sep + frag

        new = LINK.sub(to, text)
        if new != text:
            path.write_text(new)
            changed.append(rel)
        left += [f"{rel}: ABLATIONS.md#{a}" for a in LINK.findall(new) if a not in targets and a not in kept]
    return changed, left


def records(root: Path | None = None) -> dict[str, tuple[dict[str, str], str]]:
    """Every record under `root` (the repository's by default), by file name: its header fields and body."""
    d = (root or ROOT) / DIR
    return {p.name: parse(p.read_text()) for p in sorted(d.glob("*.md")) if NAME.match(p.name)}


def title_of(body: str) -> str:
    for line in body.splitlines():
        if m := HEADING.match(line):
            return m[2]
    return "(untitled)"


def render_index(recs: dict[str, tuple[dict[str, str], str]]) -> str:
    def cell(s: str) -> str:
        return s.replace("|", "/").replace("\n", " ")

    order = sorted(recs, key=lambda n: (recs[n][0].get("date", ""), n), reverse=True)
    rows = "".join(
        f"| {f.get('date', '')} | {cell(f.get('line', ''))} | {cell(f.get('status', ''))} | "
        f"[{cell(title_of(body))}]({n}) | {cell(f.get('result', ''))} | {cell(f.get('topics', ''))} |\n"
        for n in order for f, body in [recs[n]])
    return ("# Experiments\n\n"
            "One record per experiment, written and appended to by its line (`python -m casmi.records new <line> "
            "<arm>` starts one; the format: docs/history/README.md#record-format). A result is the offline headline "
            "(`casmi.eval.report`) unless its record says otherwise, under its record's own protocol "
            "([evaluation](../validation.md)). Preserve measurements; date interpretations, decisions and "
            "corrections, as new sections. Status is explicit in the header. Records moved from ABLATIONS.md on "
            "2026-11-21 have status `legacy` (their text says where they stand); [MOVED.md](MOVED.md) maps the old "
            "headings.\n\n"
            "This index is generated from the headers by `python -m casmi.records index`; don't edit it. Git merges "
            "it as a union of both sides' rows (.gitattributes), so after a merge regenerate it.\n\n"
            "`python -m casmi.records find TERM...` searches these records and the lead's notes; `--topic TAG` lists a "
            "topic's records.\n\n"
            "| date | line | status | experiment | result | topics |\n|---|---|---|---|---|---|\n" + rows)


def index() -> None:
    at(INDEX).write_text(render_index(records()))


def problems(root: Path | None = None) -> list[str]:
    """What `check` reports: a stale index, a record without a well-formed header, an ABLATIONS.md section that
    belongs in a record, a cited record that does not exist, and what `casmi.ideas.problems` reports."""
    from casmi import ideas  # it reads this module's parser
    root = root or ROOT
    d = root / DIR
    out = []
    recs = records(root)
    if (root / INDEX).read_text() != render_index(recs):
        out.append("docs/experiments/README.md is stale: run `python -m casmi.records index`")
    for n, (f, _) in recs.items():
        date, line, arm = NAME.match(n).groups()
        missing = [k for k in FIELDS if not f.get(k)]
        if missing:
            out.append(f"{n}: header lacks {', '.join(missing)}")
        elif (f["date"], f["line"], f["arm"]) != (date, line, arm):
            out.append(f"{n}: header date/line/arm differ from the file name")
        elif f["status"] not in STATUSES:
            out.append(f"{n}: status {f['status']!r} is none of {', '.join(STATUSES)}")
        elif bad := [t for t in topics_of(f) if t not in TOPICS]:
            out.append(f"{n}: topics {', '.join(bad)} are not in records.TOPICS (add a new tag there)")
    strays = [p.name for p in d.glob("*.md") if p.name not in ("README.md", "MOVED.md") and not NAME.match(p.name)]
    out += [f"docs/experiments/{s}: not named <date>_<line>_<arm>.md" for s in strays]
    out += [f"docs/experiments/{n}: an unresolved merge conflict" for n in recs if CONFLICT.search((d / n).read_text())]
    log = (root / LOG).read_text()
    extra = [(lv, t) for _, lv, t in headings(lines_of(log)) if (lv == 2 and t not in STAY) or lv == 3]
    out += [f"ABLATIONS.md: '{'#' * lv} {t}' is an experiment: make it a record (`python -m casmi.records new`)"
            for lv, t in extra]
    kept = kept_anchors(log)
    for path in ("AGENTS.md", "ABLATIONS.md", "docs", "src", "scripts"):  # where a reader follows a citation
        for p in [root / path] if (root / path).is_file() else sorted((root / path).rglob("*")):
            if p.suffix not in (".md", ".py", ".sh") or not p.is_file():
                continue
            text = p.read_text(errors="replace")
            if "docs/history" not in str(p):  # snapshots cite what was there when they were written
                out += [f"{p.relative_to(root)} cites {c}, which does not exist" for c in sorted(set(CITE.findall(text)))
                        if not (root / c).exists()]
            if p.suffix == ".md":
                out += [f"{p.relative_to(root)} links ABLATIONS.md#{a}, which is no heading there: link the record"
                        for a in sorted(set(LINK.findall(text))) if a not in kept]
    return out + ideas.problems(root)


def topics_of(fields: dict[str, str]) -> list[str]:
    return [t.strip() for t in fields.get("topics", "").split(",") if t.strip()]


@dataclass
class Hit:
    path: str
    date: str
    score: float
    head: str  # a record's result line, or a note's nearest heading
    lines: list[str] = field(default_factory=list)


def find(terms: list[str], topic: str | None = None, limit: int = 15, context: int = 3,
         root: Path | None = None) -> list[Hit]:
    """Records and notes holding every term (case-insensitive; a term may be a regex), best first: a match in a
    record's header (result, topics, title) counts most, then the number of matching lines, then recency. With
    `topic`, only records tagged with it, and no terms are needed."""
    root = root or ROOT
    # A module or file named either way matches text naming it the other way: records cite the paths of their day.
    pats = [re.compile("|".join([t, *map(re.escape, _moved.spellings(t))]), re.I) for t in terms]
    hits = []
    for n, (f, body) in records(root).items():
        if topic and topic not in topics_of(f):
            continue
        head = " ".join((f.get("result", ""), f.get("topics", ""), title_of(body), n))
        text = head + "\n" + body
        if not all(p.search(text) for p in pats):
            continue
        matched = [ln.strip() for ln in body.splitlines() if pats and any(p.search(ln) for p in pats)]
        score = 10 * sum(bool(p.search(head)) for p in pats) + min(len(matched), 20)
        hits.append(Hit(f"{DIR}/{n}", f.get("date", ""), score, f.get("result", ""), matched[:context]))
    if not topic:
        for pattern in NOTES:
            for p in sorted(root.glob(pattern)):
                if p.name == "README.md" and p.parent in (root / DIR, root / "docs/ideas"):
                    continue
                body = p.read_text(errors="replace")
                if not all(q.search(body) for q in pats):
                    continue
                heading, matched = "", []
                for ln in body.splitlines():
                    if m := HEADING.match(ln):
                        heading = heading if matched else m[2]
                    elif any(q.search(ln) for q in pats):
                        matched.append(ln.strip())
                date = DATE.search(p.name + body[:400])
                mtime = dt.date.fromtimestamp(p.stat().st_mtime).isoformat()
                hits.append(Hit(str(p.relative_to(root)), date[1] if date else mtime,
                                5 * sum(bool(q.search(p.name)) for q in pats) + min(len(matched), 20),
                                idea_head(body) or f"(note) {heading}", matched[:context]))
    return sorted(hits, key=lambda h: (h.score, h.date), reverse=True)[:limit]


def idea_head(text: str) -> str | None:
    """An idea's line in `find`: its status, title and pitch (docs/ideas/, `casmi.ideas`)."""
    f, _ = parse(text)
    return f"(idea, {f.get('status')}) {f['title']}: {f.get('pitch', '')}" if "idea" in f and "title" in f else None


def check() -> int:
    found = problems()
    print("\n".join(found) or "records: ok")
    return 1 if found else 0


def new(line: str, arm: str, date: str | None = None) -> Path:
    """A new record's skeleton (header and a title line), today's date unless given."""
    date = date or dt.date.today().isoformat()
    name = f"{date}_{line}_{arm}.md"
    if not NAME.match(name):
        raise SystemExit(f"{name}: line and arm are lowercase kebab-case")
    path = at(DIR) / name
    if path.exists():
        raise SystemExit(f"{path} exists")
    path.write_text(header({"date": date, "line": line, "arm": arm, "status": "planned", "result": "unknown"})
                    + f"\n## {date}: {arm} ({line})\n\nQuestion, prediction, treatment and control, data and code, "
                    "evaluation (docs/history/README.md#record-format).\n")
    index()
    return path


def similarity(a: Entry, b: Entry) -> float:
    """The share of two entries' lines in common, blank lines aside (they would make any two short entries alike)."""
    def content(e: Entry) -> list[str]:
        return [line for line in e.lines if line.strip()]

    return difflib.SequenceMatcher(a=content(a), b=content(b), autojunk=False).ratio()


def align(old: list[Entry], new: list[Entry], least: float = 0.5) -> dict[tuple, Entry]:
    """new entry's key -> the old entry it is, across two versions of the file. Equal keys in sequence are the same
    entry, unless their title repeats and their texts share under `least` of their lines; where the sequences
    differ, each new entry is the most similar old one there still unpaired, if at least `least` alike (a retitled
    heading, not a deletion beside an addition). An entry moved elsewhere in the file is found by its key, if as
    alike (a title alone can be reused: a "### Notes" under another section)."""
    repeats = {k for k, n in Counter((e.level, e.title) for e in old + new).items() if n > 2}
    out = {}
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=[e.key for e in old], b=[e.key for e in new],
                                                      autojunk=False).get_opcodes():
        if op == "equal":
            out |= {n.key: o for o, n in zip(old[i1:i2], new[j1:j2], strict=True)
                    if (n.level, n.title) not in repeats or similarity(o, n) >= least}
        elif op == "replace":
            pairs = sorted(((similarity(o, n), i, j) for i, o in enumerate(old[i1:i2]) for j, n in enumerate(new[j1:j2])
                            if o.kind == n.kind), reverse=True)
            used_old, used_new = set(), set()
            for score, i, j in pairs:
                if score >= least and i not in used_old and j not in used_new:
                    used_old.add(i)
                    used_new.add(j)
                    out[new[j1 + j].key] = old[i1 + i]
    free = {o.key: o for o in old}
    for o in out.values():
        free.pop(o.key, None)
    for n in new:  # what the opcodes left apart: entries the branch moved (they sit in a delete and an insert)
        if n.key not in out and (o := free.get(n.key)) is not None and o.kind == n.kind and similarity(o, n) >= least:
            out[n.key] = free.pop(n.key)
    return out


def same(a: str, b: str) -> bool:
    """Equal but for trailing blank lines (an entry appended after another adds one to it)."""
    return a.rstrip() == b.rstrip()


def merge3(ours: str, base: str, theirs: str) -> tuple[str, bool]:
    """`git merge-file` of three texts: the merged text, and whether it is clean."""
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for name, t in (("ours", ours), ("base", base), ("theirs", theirs)):
            (p := Path(d) / name).write_bytes(t.encode())
            paths.append(str(p))
        r = subprocess.run(["git", "merge-file", "-p", "--diff3", "-L", "branch", "-L", "base", "-L", "main", *paths],
                           capture_output=True)
    if not 0 <= r.returncode < 128:
        raise RuntimeError(f"git merge-file failed: {r.stderr.decode()}")
    return r.stdout.decode(), r.returncode == 0


def moved_table(text: str) -> tuple[str, dict[tuple, str]]:
    """MOVED.md's split commit, and its old heading keys -> record file names."""
    sha = re.search(r"after commit `([0-9a-f]+)`", text)
    out = {}
    for row in text.splitlines():
        if m := re.match(r"^\| (#{2,3}) (.*) \| (\d+) \| \d+ \| \[([^]]+)\]", row):
            out[(len(m[1]), m[2].replace("\\|", "|"), int(m[3]))] = m[4]
    return (sha[1] if sha else ""), out


HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)


def owners(base: str, rev: str = "HEAD", path: str = LOG) -> tuple[list[int], list[int]]:
    """Per line of `path` at `rev`: the line of `path` at `base` it is (-1 for a line `rev` added), and the added
    lines' indices."""
    lines = lines_of(git("show", f"{rev}:{path}"))
    same, added, prev_b, prev_r = [-1] * len(lines), [], 0, 0
    diff = git("diff", "--no-ext-diff", "--histogram", "-U0", base, rev, "--", path)
    for m in HUNK.finditer(diff):
        b, nb, r, nr = int(m[1]), int(m[2] or 1), int(m[3]), int(m[4] or 1)
        b0, r0 = (b if nb == 0 else b - 1), (r if nr == 0 else r - 1)  # 0-based start of each side's lines
        for k in range(r0 - prev_r):
            same[prev_r + k] = prev_b + k
        added += range(r0, r0 + nr)
        prev_b, prev_r = b0 + nb, r0 + nr
    for k in range(len(lines) - prev_r):
        same[prev_r + k] = prev_b + k
    return same, added


def written_under(rev: str, added: list[int], path: str = LOG) -> dict[int, tuple[str, int]]:
    """For each of `added` (0-based lines of `path` at `rev`): the commit that wrote it, and its 0-based line
    there (git blame)."""
    if not added:
        return {}
    spans, start = [], added[0]
    for a, b in zip(added, added[1:] + [None], strict=True):
        if b != a + 1:
            spans += ["-L", f"{start + 1},{a + 1}"]
            start = b
    out, sha = {}, None
    for row in git("blame", "--line-porcelain", *spans, rev, "--", path).splitlines():
        if m := re.match(r"^([0-9a-f]{40}) (\d+) (\d+)", row):
            sha, orig, final = m[1], int(m[2]) - 1, int(m[3]) - 1
            out[final] = (sha, orig)
    return out


def rewritten(parent: str, sha: str, path: str = LOG) -> tuple[dict[int, list[int]], list[range]]:
    """The 0-based lines of `path` at `sha` that rewrite lines of `parent`, each with the parent's lines it
    rewrites (a hunk's first new lines, as many as it took out), and the runs of lines it inserted (the rest)."""
    edits, inserted = {}, []
    for m in HUNK.finditer(git("diff", "--no-ext-diff", "--histogram", "-U0", parent, sha, "--", path)):
        b, nb, r, nr = int(m[1]), int(m[2] or 1), int(m[3]), int(m[4] or 1)
        r0 = r if nr == 0 else r - 1
        for k in range(min(nb, nr)):
            edits[r0 + k] = list(range(b - 1, b - 1 + nb))
        if nr > nb:
            inserted.append(range(r0 + nb, r0 + nr))
    return edits, inserted


@dataclass
class Made:
    """What a branch's reflog says was made on it: commits it made (`made`; a cherry-pick among them also in
    `picked`), and commits it took by a fast-forward (`forwarded`), which are its own when no branch made them
    (made detached, then attached)."""
    made: set[str] = field(default_factory=set)
    picked: set[str] = field(default_factory=set)
    forwarded: set[str] = field(default_factory=set)


def made_on(ref: str) -> Made:
    """`ref`'s reflog read as `Made`: each commit, amend, cherry-pick, revert and non-fast-forward merge or pull
    (the merge commit, not what it brought), the commits a rebase or `pull --rebase` replayed, and what a
    fast-forward brought. Empty without a reflog (a fresh clone)."""
    out = Made()
    rows = [r.partition(" ") for r in git("reflog", "show", "--format=%H %gs", ref, "--", check=False).splitlines()]
    for n, (sha, _, what) in enumerate(rows):
        old = rows[n + 1][0] if n + 1 < len(rows) else None
        if m := re.match(r"(?:rebase(?: -i)?|pull --rebase) \(finish\): \S+ onto ([0-9a-f]{40})", what):
            out.made.update(git("rev-list", sha, "--not", m[1]).split())
        elif re.match(r"(commit|cherry-pick|revert)\b", what) or (re.match(r"(merge|pull)\b", what)
                                                                   and "fast-forward" not in what.lower()):
            out.made.add(sha)
            if "cherry-pick" in what:
                out.picked.add(sha)
        elif re.match(r"(merge|pull)\b", what) and old:
            out.forwarded.update(git("rev-list", sha, "--not", old).split())
    return out


def makers(base: str, line: str, rev: str = "HEAD") -> dict[str, str | None]:
    """For each commit since `base` on `rev`, the line that made it, or None where that can't be known. A
    branch's reflog (`made_on`) names what was made on it: a branch is the line it names, or the line its name
    extends (`npchem-merge` is npchem's). A cherry-pick is its original's maker's, and a commit no branch made is
    the line's that fast-forwarded to it. Any other commit is this line's when no other line's ref holds it (a
    clone has no reflogs), else unknown: its text stays where it is."""
    branch = git("rev-parse", "--abbrev-ref", rev).strip()
    known = set(known_lines()) | {line}
    selves = {line, kebab(branch)}

    def owner_of(ref: str) -> str:
        name = kebab(ref)
        if name in selves:
            return line
        return next((k for k in sorted(known, key=len, reverse=True) if name.startswith(f"{k}-")), name)

    heads = git("for-each-ref", "--format=%(refname)", "refs/heads").split()
    logs = {h: made_on(h) for h in heads}
    made: dict[str, str] = {}
    for h, m in logs.items():
        for s in m.made:
            made.setdefault(s, owner_of(h.removeprefix("refs/heads/")))
    for h, m in logs.items():
        for s in m.forwarded:
            made.setdefault(s, owner_of(h.removeprefix("refs/heads/")))
    ours = git("rev-list", rev, "--not", base).split()
    picks = {s for m in logs.values() for s in m.picked} & set(ours)
    for s in picks:  # the original: another commit of the same subject and patch
        subject = git("log", "-1", "--format=%s", s).strip()
        same = [c for c in git("log", "--all", "--format=%H", "-F", f"--grep={subject}").split()
                if c != s and git("log", "-1", "--format=%s", c).strip() == subject]
        pid = _patch_id(s)
        if original := next((c for c in same if _patch_id(c) == pid), None):
            made[s] = made.get(original)
    others = [r for r in git("for-each-ref", "--format=%(refname)", "refs/heads", "refs/archive").split()
              if owner_of(r.removeprefix("refs/heads/").removeprefix("refs/archive/")) != line]
    unheld = set(git("rev-list", rev, "--not", base, *others).split())
    return {s: made[s] if s in made else line if s in unheld else None for s in ours}


def _patch_id(sha: str) -> str:
    diff = subprocess.run(["git", "show", "--format=", sha], cwd=ROOT, capture_output=True).stdout
    out = subprocess.run(["git", "patch-id", "--stable"], cwd=ROOT, input=diff, capture_output=True).stdout.decode()
    return out.split()[0] if out else ""


def rehome(base: str, based: list[Entry], line: str, lines: Lines, rev: str = "HEAD") -> tuple[str, list[str]]:
    """ABLATIONS.md at `rev` with every line under the entry it was written for. A line `base` has goes under its
    entry there. A line the branch added goes where the line that made its commit (`makers`) meant it: if it sits
    in an entry not that line's, and its commit appended it at the file's tail or at the end of that line's own
    section, it goes back under the nearest entry above it, in that commit, that is that line's. Every line went to
    the tail, so the heading above an addendum was whichever line's had last written there, and a merge of main
    interleaves: main's entries land between a line's heading and its later addenda, and a line's new heading
    between main's entry and the rest of it. A run of a line's own text goes with what of it moved (a later fix or
    insertion in an addendum). Anything else stays: an edit or an insertion inside an entry is where its writer
    meant it, and so is text a later commit moved. Judged from the maker's side, a fork places its origin's text as
    the origin does. An entry is found at `rev` by where its heading line went (a diff), not by its title, which
    may repeat. Returns the text, and what moved or stayed under another line's entry."""
    text = git("show", f"{rev}:{LOG}")
    rows, entries = lines_of(text), split_log(text)
    same, added = owners(base, rev)
    owner = [None] * len(rows)
    for e in entries:
        for i in range(e.start, e.start + len(e.lines)):
            owner[i] = e
    starting = {e.start: e for e in entries if e.kind != "preamble"}
    by_key = {e.key: e for e in entries}
    to_base = align(based, entries)
    from_base = {b.key: by_key[k] for k, b in to_base.items()}
    base_owner = {}
    for b in based:
        for i in range(b.start, b.start + len(b.lines)):
            base_owner[i] = b
    home = list(owner)
    for i, j in enumerate(same):
        if j >= 0 and (b := base_owner.get(j)) is not None and (e := from_base.get(b.key)) is not None:
            home[i] = e
    writers = written_under(rev, added)
    maker = makers(base, line, rev)
    heads = sorted(e.start for e in entries if e.kind == "record")
    head_by = written_under(rev, heads)

    diffs: dict[str, tuple[list[str], dict[str, tuple[dict[int, list[int]], list[range], dict]], set[int]]] = {}

    def edited(sha: str) -> tuple[list[str], dict[str, tuple[dict[int, list[int]], list[range], dict]], set[int]]:
        """`sha`'s parents; per parent, its diff from it (`rewritten`) and who wrote the parent's lines it
        rewrote (`written_under`); and its lines rewriting text another line wrote."""
        if sha not in diffs:
            parents = git("rev-list", "--parents", "-n1", sha).split()[1:]
            by, others = {}, set()
            for parent in parents:
                edits, inserted = rewritten(parent, sha)
                was = written_under(parent, sorted({j for js in edits.values() for j in js}))
                by[parent] = (edits, inserted, was)
                others |= {k for k, js in edits.items()
                           if any(maker.get(was.get(j, ("",))[0]) != maker.get(sha) for j in js)}
            diffs[sha] = (parents, by, others)
        return diffs[sha]

    shown: dict[str, list[str]] = {}

    def rows_at(sha: str) -> list[str]:
        if sha not in shown:
            shown[sha] = lines_of(git("show", f"{sha}:{LOG}", check=False))
        return shown[sha]

    heading_writer: dict[int, str | None] = {}

    def written_by(e: Entry) -> str | None:
        """The line that first wrote `e`'s heading: past each edit of another line's text (a typo fix, a status
        word, a snapshot of a newer heading) to the line it rewrote, the most like it of the lines its hunk took
        out. A heading unlike every line it replaced (written where another's note or placeholder was deleted)
        is its writer's own."""
        if e.start not in heading_writer:
            sha, orig = head_by.get(e.start, ("", -1))
            for _ in range(64):  # (a heading is edited a few times at most)
                if not sha or orig not in (d := edited(sha))[2]:
                    break
                now = rows_at(sha)[orig].strip()
                alike, parent, j = max((difflib.SequenceMatcher(a=now, b=rows_at(parent)[j].strip()).ratio(), parent, j)
                                       for parent in d[0] for j in d[1][parent][0].get(orig, []))
                if alike < 0.5:
                    break
                sha, orig = d[1][parent][2].get(j, ("", -1))
            heading_writer[e.start] = maker.get(sha)
        return heading_writer[e.start]

    def foreign(e: Entry, who: str) -> bool:
        """An entry not line `who`'s: one naming another line or none, whose heading `who` did not first write.
        A line's own heading naming another (librival's entries on the line that ran it) is its own, and an edit
        of another's heading (a typo fix) does not make it the editor's."""
        if e.kind != "record" or named_line(e.title, lines) == who:
            return False
        return written_by(e) != who

    # per commit: its entries, its line -> rev's, where its appends start, its lines rewriting others' text, and
    # its insertions that end an entry
    then: dict[str, tuple[list[Entry], dict[int, int], int, set[int], set[int]]] = {}

    def version(sha: str) -> tuple[list[Entry], dict[int, int], int, set[int], set[int]]:
        if sha not in then:
            # Where its appends start: after each parent's last surviving line, and after as many lines as the
            # parent had past that (an edit of the last line, a missing final newline). A line a merge wrote is
            # an append only past every parent's.
            tail = 0
            past = git("show", f"{sha}:{LOG}")
            past_rows, past_entries = lines_of(past), split_log(past)
            parents, by, others = edited(sha)
            for parent in parents:
                kept, _ = owners(parent, sha)
                prow = rows_at(parent)
                last_k = max((k for k, j in enumerate(kept) if j >= 0), default=-1)
                last_j = max((j for j in kept if j >= 0), default=-1)
                ext = 0
                for a, b in zip(prow[last_j + 1:], past_rows[last_k + 1:], strict=False):  # (as far as both go)
                    if difflib.SequenceMatcher(a=a.strip(), b=b.strip()).ratio() < 0.5:
                        break
                    ext += 1
                tail = max(tail, 1 + last_k + ext)
            ends, ins = {}, set()
            if len(parents) == 1:
                inserted = by[parents[0]][1]
                ins = {o for run in inserted for o in run}
                # An insertion with only blank lines between it and the next heading ends its entry: where a line
                # appends to its section once a merge has put another entry after it.
                starts = {e.start for e in past_entries}
                for run in inserted:
                    k = run.stop
                    while k < len(past_rows) and k not in starts and not past_rows[k].strip():
                        k += 1
                    if k == len(past_rows) or k in starts:
                        c = next(c for c in past_entries if c.start <= run.start < c.start + len(c.lines))
                        above = [d for d in past_entries if d.start <= c.start and d.kind != "preamble"
                                 and d.level < c.level]
                        nxt = next((d for d in past_entries if d.start == k), None)
                        if above and (nxt is None or nxt.level <= above[-1].level):
                            ends |= {o: above[-1] for o in run}
            to_sha, _ = owners(sha, rev)
            then[sha] = (past_entries, {j: i for i, j in enumerate(to_sha) if j >= 0}, tail, others, ends, ins)
        return then[sha]

    def locate(c: Entry, to_rev: dict[int, int]) -> Entry | None:
        """A past entry at `rev`: the one its heading line went to, or, for a heading since retitled, the one most
        of its text went to."""
        if (e := starting.get(to_rev.get(c.start, -1))) is not None:
            return e
        went = Counter(owner[to_rev[j]].key for j in range(c.start + 1, c.start + len(c.lines))
                       if j in to_rev and rows[to_rev[j]].strip())
        return by_key[went.most_common(1)[0][0]] if went else None

    why: dict[int, str] = {}  # a line left under an entry not its maker's, and why
    for i, (sha, orig) in writers.items():
        if (who := maker.get(sha)) is None:
            if foreign(owner[i], line):
                why[i] = "written by a commit no line's reflog names, which another line's ref holds"
            continue
        if not foreign(owner[i], who):
            continue
        past, to_rev, tail, _, ends, _ = version(sha)
        if orig < tail and not (orig in ends and (s := locate(ends[orig], to_rev)) is not None
                                and not foreign(s, who)):
            why[i] = "an edit or an insertion, not an append at the tail"
            continue
        k = next(k for k, c in enumerate(past) if c.start <= orig < c.start + len(c.lines))
        for c in reversed(past[:k + 1]):
            e = None if c.kind == "preamble" else locate(c, to_rev)
            if e is None:
                why[i] = "written under an entry since retitled or removed"
                break
            if not foreign(e, who):
                if e.kind == "record":
                    home[i] = e
                else:
                    why[i] = "with no entry of the line's above it"
                break
    # A run of a line's own text goes where its appended part went: a later fix or insertion in its addendum,
    # or text it went on writing there once a merge had put another entry after it.
    def mine(i: int) -> str | None:  # the line whose own text this is, outside its entries; not an edit of another's
        if i == owner[i].start or i not in writers or (who := maker.get(writers[i][0])) is None:
            return None
        return who if foreign(owner[i], who) and writers[i][1] not in version(writers[i][0])[3] else None

    runs: list[list[int]] = []
    last = None
    for i in range(len(rows)):
        if (who := mine(i)) is not None:
            if runs and runs[-1][-1] == i - 1 and owner[i - 1] is owner[i] and who == last:
                runs[-1].append(i)
            else:
                runs.append([i])
        last = who
    for run in runs:
        first = next((n for n, k in enumerate(run) if home[k] is not owner[k] and rows[k].strip()), len(run))
        run = [k for n, k in enumerate(run) if n >= first or writers[k][1] not in version(writers[k][0])[5]]
        if len(went := {home[k].key for k in run if home[k] is not owner[k]}) == 1:
            to = by_key[went.pop()]
            for k in run:
                home[k] = to
    stayed = Counter(why[i] for i in why if home[i] is owner[i] and rows[i].strip())  # blank lines go uncounted
    for e in starting.values():  # a heading stays its own entry's
        home[e.start] = e
    held: dict[tuple, list[int]] = {e.key: [] for e in entries}
    for i, e in enumerate(home):
        held[e.key].append(i)
    moves = Counter((owner[i].title, home[i].title) for i in range(len(rows)) if home[i] is not owner[i]
                    and rows[i].strip())
    out = "".join(rows[i] for e in entries for i in ([] if e.kind == "preamble" else [e.start])
                  + [i for i in held[e.key] if i != e.start or e.kind == "preamble"])
    return out, [f"{n} line{'s' * (n > 1)} written under {b!r} moved there from under {a!r}"
                 for (a, b), n in moves.items()] + [
        f"{n} line{'s' * (n > 1)} left under another line's entry: {why}" for why, n in stayed.items() if n]


def convert(main: str = "main", line: str | None = None) -> int:
    """On a line's branch: merge `main` (holding the cutover) and turn the branch's ABLATIONS.md changes into
    records. First each line of the branch's file goes back under the entry it was written for (`rehome`), and a
    "###" naming a line goes under that line's "##" (`reparent`). `line` names the branch's line (default: the
    branch's name). An entry the branch changed is merged three ways into its record: base is the entry at the branch's
    merge base, or, where that lacks it (the branch had it from main), at the cutover; main's side is the record as
    main has it now. An entry in neither is a new record of the branch's line. The kept sections of ABLATIONS.md
    are merged three ways in place. The merge is left staged, for the line to look over and commit; what it cannot
    place is listed, and the return is 1 when anything is."""
    if git("status", "--porcelain", "--untracked-files=no").strip():
        raise SystemExit("commit or set aside the working tree's changes first")
    table = git("show", f"{main}:{MOVED}", check=False)
    pre, moved = moved_table(table)
    if not pre:
        raise SystemExit(f"{main} has no cutover ({MOVED})")
    cut = git("log", "-1", "--format=%H", "--diff-filter=A", main, "--", MOVED).strip()

    def ancestor(a: str, b: str) -> bool:
        return subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=ROOT).returncode == 0

    past = ancestor(cut, "HEAD")  # then the branch's ABLATIONS.md is the kept one, and only additions to it convert
    base = git("merge-base", "HEAD", main if past else pre).strip()
    based = split_log(git("show", f"{base}:{LOG}"))
    branch = kebab(line or git("rev-parse", "--abbrev-ref", "HEAD").strip())
    lines = known_lines()
    ours_text, rehomed = rehome(base, based, branch, lines)
    ours = split_log(ours_text)
    reparent(ours, lines)
    before_text = git("show", f"{pre}:{LOG}")
    before = split_log(before_text)
    if not ancestor(main, "HEAD"):
        r = subprocess.run(["git", "merge", "--no-commit", "--no-ff", main], cwd=ROOT, capture_output=True)
        if not (ROOT / git("rev-parse", "--git-path", "MERGE_HEAD").strip()).exists():
            raise SystemExit(f"git merge {main} did not start, nothing was changed:\n{r.stdout.decode()}{r.stderr.decode()}")
    unmerged = set(git("diff", "--name-only", "--diff-filter=U").split())
    git("checkout", main, "--", LOG)

    to_base = align(based, ours)
    # an entry the branch has from main but its base lacks: its base is the cutover's (pre-split) version
    to_before = {} if past else {k: b for k, b in align(before, ours).items() if k not in to_base}
    base_to_before = {} if past else align(before, based)  # the branch's base entries in the cutover's file
    taken = {p.name for p in at(DIR).glob("*.md")}
    news = [e for e in ours if e.kind == "record" and e.key not in to_base and e.key not in to_before]
    new_names = name_records(news, None, lines, taken, default_line=branch)
    report, unclean, written = rehomed, [], []
    placed = {}  # the branch's entry key -> the record it is now, for its links
    kept = {e.key for e in to_base.values()}
    report += [f"the branch deleted {e.title!r}; its record stays" for e in based
               if e.kind == "record" and e.key not in kept]
    log = at(LOG).read_text()
    stash = ROOT / git("rev-parse", "--git-path", "casmi-records").strip()
    for e in ours:
        b = to_base.get(e.key) or to_before.get(e.key)
        at_cut = to_before.get(e.key) or (base_to_before.get(b.key) if b is not None else None)
        if e.kind == "record" and (name := new_names.get(e.key) or (moved.get(at_cut.key) if at_cut else None)):
            placed[e.key] = name
        if e.kind == "container" or (b is not None and same(b.text, e.text)):
            continue
        if e.kind == "preamble" and not past:
            unclean.append("the branch changed ABLATIONS.md's preamble, which the cutover replaced: carry its "
                           f"change by hand (`git diff {base[:12]} HEAD -- {LOG}`)")
        elif e.kind == "record" and b is None:
            name = new_names[e.key]
            (at(DIR) / name).write_text(record_text(e, name, status="unknown"))
            written.append(f"{DIR}/{name}")
            report.append(f"new record {name}")
        elif e.kind == "record":
            name = moved.get(at_cut.key) if at_cut is not None else None  # its record, by its key at the cutover
            path = at(DIR) / name if name else None
            if path is None or not path.exists():
                name = placed[e.key] = name_records([e], None, lines, taken, default_line=branch)[e.key]
                (at(DIR) / name).write_text(record_text(e, name, status="unknown"))
                written.append(f"{DIR}/{name}")
                unclean.append(f"changed entry {e.title!r} has no record on {main}: wrote it whole as {name}")
                continue
            fields, theirs = parse(path.read_text())
            merged, clean = merge3(e.text, b.text, theirs)
            path.write_text(header(fields) + merged)
            written.append(f"{DIR}/{name}")
            (report if clean else unclean).append(f"{'merged' if clean else 'CONFLICT in'} {DIR}/{name}")
        elif e.kind in ("stay", "preamble"):  # past the cutover, the preamble is the kept file's own
            current = next((s for s in split_log(log) if s.key == e.key), None)
            what = repr(e.title) if e.title else "preamble"
            if current is None:
                unclean.append(f"ABLATIONS.md section {what}: not on {main}; merge it by hand")
                continue
            merged, clean = merge3(e.text, b.text if b else "", current.text)
            log = log.replace(current.text, merged, 1)
            (report if clean else unclean).append(f"{'merged' if clean else 'CONFLICT in'} ABLATIONS.md {what}")
        else:  # moved to docs/validation.md
            stash.mkdir(exist_ok=True)
            mine = stash / f"{slug(e.title)}.branch.md"
            mine.write_text(e.text)
            (stash / f"{slug(e.title)}.base.md").write_text(b.text if b else "")
            unclean.append(f"{e.title!r} moved to docs/validation.md on {main}: the branch's version is {mine} "
                           f"(its base beside it); carry the change there by hand")
    at(LOG).write_text(log)
    # links into the old ABLATIONS.md in files the merge brings: by the branch's own file first (its anchors are
    # the ones its links were written against), then the cutover's
    targets = anchor_targets(before_text, before, moved) | anchor_targets(ours_text, ours, placed)
    relinked, left = relink(targets, kept_anchors(log))
    report += [f"relinked {r}" + (" (git left it unmerged: resolve it, then add it)" if r in unmerged else "")
               for r in relinked]
    unclean += [f"{x}: no heading there and no record: point it by hand" for x in left]
    written += relinked
    index()
    git("add", "--", LOG, INDEX, *[w for w in written if w not in unmerged])
    unmerged -= {LOG, INDEX}
    print("\n".join(report + unclean + [f"CONFLICT, left unmerged by git: {p}" for p in sorted(unmerged)]
                    + ["records: the merge is staged; resolve anything above marked CONFLICT, then "
                       "`python -m casmi.records index && python -m casmi.records check`, add and commit"]))
    return 1 if unclean or unmerged else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", help="regenerate docs/experiments/README.md")
    sub.add_parser("check", help="what tests/lab/test_records.py checks")
    n = sub.add_parser("new", help="a new record's skeleton")
    n.add_argument("line")
    n.add_argument("arm")
    n.add_argument("--date")
    s = sub.add_parser("split", help="the cutover (done once, 2026-11-21)")
    s.add_argument("--rev", default="HEAD")
    c = sub.add_parser("convert", help="on a branch: merge main and turn its ABLATIONS.md changes into records")
    c.add_argument("--main", default="main")
    c.add_argument("--line", help="the line's name, where it is not its branch's")
    q = sub.add_parser("find", help="search the records and the lead's notes for every term, best first")
    q.add_argument("terms", nargs="*", help="case-insensitive regexes, all of which must match")
    q.add_argument("--topic", choices=TOPICS, help="only records tagged with this topic")
    q.add_argument("-n", type=int, default=15, help="how many hits")
    q.add_argument("-C", type=int, default=3, help="matching lines shown per hit")
    a = ap.parse_args()
    if a.cmd == "index":
        index()
    elif a.cmd == "check":
        return check()
    elif a.cmd == "new":
        print(new(a.line, a.arm, a.date))
    elif a.cmd == "split":
        split(a.rev)
    elif a.cmd == "find":
        if not a.terms and not a.topic:
            ap.error("find needs a term or --topic")
        for h in find(a.terms, a.topic, a.n, a.C):
            print(f"{h.date}  {h.path}\n    {h.head}")
            for ln in h.lines:
                print(f"      > {ln[:200]}")
    else:
        return convert(a.main, a.line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
