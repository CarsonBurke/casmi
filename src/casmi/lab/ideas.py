"""Ideas: one file per idea under docs/ideas/, so an idea keeps its full strength while attempts at it accumulate.

The notepad this replaces (docs/history/ideas-notepad-2026-11-23.md) lost ideas in two ways. A bracketed verdict
beside an idea ("[dead: red team]", "5 drop") came to stand for the idea, and kill notes were written into the
idea's own text until what remained read as its failure. A result is a fact about one implementation; it constrains
that implementation and goes below the idea, not into it.

An idea is `docs/ideas/<slug>.md` and starts with a header:

    ---
    idea: lattice-forward
    title: Shared-lattice structure-conditioned forward model
    status: open
    since: 2026-11-27
    pitch: calibrated intensities over the precursor's subformula lattice, structure the only path into the logits
    topics: forward-model, architecture
    ---

followed by `## Claim`: the idea at full strength, what it would buy at the ceiling, and why it should work. Then
an optional `## First test` (what would show an implementation of it failing, kept apart so it does not read as the
idea) and `## Attempts`, one `### <date>: <what>` entry per implementation, each with a `Failure locus:` line naming
what the attempt's result is about (`LOCI`; `pending` while it has none). A sharper or wider statement is a
`## Revision <date>` section, appended where it is written, never an edit of the claim.

Every line already committed stays: the file is appended to, never edited. `check` compares every committed change
to an idea, in any commit reachable from HEAD, and the working tree against HEAD, so an edit is caught whenever it
was made. Whitespace aside, the old text's lines must appear in the new text in order. The header's `status` (and
`parked`) are the only fields rewritten; `idea`, `title`, `since` and `pitch` are as frozen as the claim. When an
edit is genuinely needed (a factual slip), the commit says so with a trailer `Idea-edit: <slug>: <why>`, or a later
commit excuses an earlier one with `Idea-edit: <slug>@<commit>: <why>`, so the history records why.

Status is `open`, `building` or `parked`. There is no `dead`: an idea is parked only when an attempt has explained
why it cannot work. Its header then says so (`parked: <locus>: <reason>`, the locus one of `EXPLAINED`), and an
attempt with that `Failure locus:` must exist. A loss whose cause is unexplained, or a review's argument without a
measurement, leaves the idea open. `new` writes a skeleton whose placeholder pitch and claim `check` rejects.

    python -m casmi.ideas new lattice-forward "Shared-lattice structure-conditioned forward model"
    python -m casmi.ideas index      # regenerate docs/ideas/README.md
    python -m casmi.ideas check      # what tests/lab/test_ideas.py checks; `casmi.records check` runs it too

`python -m casmi.records find TERM...` searches the ideas with the records and notes. Git merges idea files as a
union of both sides' lines (.gitattributes), which is right for appended attempts; a status both sides changed
then appears twice, and `check` reports it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from casmi import records

DIR = "docs/ideas"
INDEX = f"{DIR}/README.md"
NAME = re.compile(r"^([a-z0-9][a-z0-9-]*)\.md$")
REPORT_NAME = re.compile(r"\d{4}-\d{2}-\d{2}_ideation_[a-z0-9][a-z0-9_-]*\.md")
FIELDS = ("idea", "title", "status", "since", "pitch")  # required, in this order
OPTIONAL = ("topics", "parked", "supersedes", "records", "code")
STATUSES = ("open", "building", "parked")
FROZEN = ("idea", "title", "since", "pitch")  # header fields that keep their first committed value
# what an attempt's result is about: the part of the attempt it constrains
LOCI = ("implementation", "objective", "inputs", "training-signal", "negatives", "comparison", "budget",
        "data", "review", "unexplained", "pending", "none")
# `review`: an argument, not a measurement; `pending`: no result yet; `none`: it worked
EXPLAINED = tuple(x for x in LOCI if x not in ("review", "unexplained", "pending", "none"))  # loci that can park
CLAIM = "## Claim"
ATTEMPTS = "## Attempts"
LOCUS = re.compile(r"^Failure locus: *([a-z-]+)", re.M)
ATTEMPT = re.compile(r"^### (20\d\d-\d\d-\d\d): \S", re.M)
REVISION = re.compile(r"^## Revision 20\d\d-\d\d-\d\d\b")
HEADING = re.compile(r"^#{2,3} .*", re.M)
# the skeleton `new` writes: check rejects it, and it is the one text that may be replaced
PITCH = "(one line: the idea at full strength)"
SKELETON = ("The idea at full strength: the mechanism, what it would buy at the ceiling, and why it should work on "
            "this problem. No hedging and no kill criteria here; those belong to an attempt.")
# a commit may edit an idea's committed text only by saying so: a trailer `Idea-edit: <slug>: <why>` per file
TRAILER = "Idea-edit"


def header(fields: dict[str, str]) -> str:
    known = [k for k in FIELDS + OPTIONAL if k in fields]
    return "---\n" + "".join(f"{k}: {fields[k]}\n" for k in known + [k for k in fields if k not in known]) + "---\n"


def ideas(root: Path | None = None) -> dict[str, tuple[dict[str, str], str]]:
    """Every idea under `root` (the repository's by default), by file name: its header fields and body."""
    d = (root or records.ROOT) / DIR
    return {p.name: records.parse(p.read_text()) for p in sorted(d.glob("*.md")) if p.name != "README.md" and not REPORT_NAME.fullmatch(p.name)}


def attempts(body: str) -> list[tuple[str, str]]:
    """An idea's attempts in order: (date, locus), the locus `?` where the entry names none. An entry runs to the
    next `##`/`###` heading, so a revision appended after it is not read as part of it."""
    _, sep, tail = body.partition(f"\n{ATTEMPTS}\n")
    if not sep:
        return []
    heads = [m for m in HEADING.finditer(tail)]
    out = []
    for m, nxt in zip(heads, heads[1:] + [None]):
        if a := ATTEMPT.match(m[0]):
            entry = tail[m.start() : nxt.start() if nxt else len(tail)]
            loc = LOCUS.search(entry)
            out.append((a[1], loc[1] if loc else "?"))
    return out


def render_index(found: dict[str, tuple[dict[str, str], str]]) -> str:
    def cell(s: str) -> str:
        return s.replace("|", "/").replace("\n", " ")

    def row(n: str) -> str:
        f, body = found[n]
        tried = attempts(body)
        last = f"{tried[-1][0]} ({tried[-1][1]})" if tried else ""
        status = f.get("status", "") + (f": {f['parked']}" if f.get("parked") else "")
        return (f"| [{cell(f.get('title', n))}]({n}) | {cell(status)} | {cell(f.get('pitch', ''))} | {len(tried)} | "
                f"{cell(last)} | {cell(f.get('topics', ''))} |\n")

    rank = {s: i for i, s in enumerate(("building", "open", "parked"))}
    order = sorted(found, key=lambda n: (rank.get(found[n][0].get("status"), 9), found[n][0].get("since", ""), n))
    return ("# Ideas\n\n"
            "One file per idea (`python -m casmi.ideas new <slug> <title>`). The claim states the idea at full "
            "strength and is never edited; a sharper or wider statement is a dated revision below it. Attempts are "
            "appended, each naming what its result is about (`Failure locus:` one of "
            f"{', '.join(f'`{x}`' for x in LOCI)}). A result constrains the attempt, not the idea: an idea is "
            "`parked` only once an attempt has explained why it cannot work, and a loss with an unexplained cause "
            "leaves it `open`. Rules and reasons: `src/casmi/lab/ideas.py`.\n\n"
            "Before proposing, search: `python -m casmi.records find TERM...` covers these files. Before building, "
            "read the idea's attempts. When an attempt ends, append it here as well as in its experiment record.\n\n"
            "This index is generated by `python -m casmi.ideas index`; don't edit it.\n\n"
            "| idea | status | pitch | attempts | last attempt (locus) | topics |\n|---|---|---|---|---|---|\n"
            + "".join(row(n) for n in order))


def index(root: Path | None = None) -> None:
    root = root or records.ROOT
    (root / INDEX).write_text(render_index(ideas(root)))


def _git(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    """git's output; a failure raises, so a broken checkout cannot pass the history checks by returning nothing."""
    r = subprocess.run(["git", "-c", "core.quotePath=false", *args], cwd=root, input=stdin, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.decode().strip()}")
    return r.stdout


def _has_head(root: Path) -> bool:
    """Whether `root` is a git checkout with a commit (outside one, or before the first commit, there is no history)."""
    r = subprocess.run(["git", "rev-parse", "--verify", "-q", "HEAD"], cwd=root, capture_output=True)
    return r.returncode == 0


def _blobs(root: Path, specs: list[str]) -> dict[str, str]:
    """The text of each `<rev>:<path>` or blob id that exists, by spec."""
    out = _git(root, "cat-file", "--batch", stdin="".join(s + "\n" for s in specs).encode())
    texts, pos = {}, 0
    for spec in specs:  # "<sha> blob <size>\n<bytes>\n", or "<spec> missing\n"
        nl = out.index(b"\n", pos)
        head = out[pos:nl].split()
        if head[-1] == b"missing":
            pos = nl + 1
            continue
        size = int(head[2])
        texts[spec] = out[nl + 1 : nl + 1 + size].decode()
        pos = nl + 2 + size
    return texts


def _is_idea(path: str) -> bool:
    return path.startswith(f"{DIR}/") and path.count("/") == DIR.count("/") + 1 and bool(NAME.match(path[len(DIR) + 1:]))


def revisions(root: Path) -> list[tuple[str, str, list[str | None], str | None, bool]]:
    """Every commit reachable from HEAD that changed an idea: (commit, file name, its text in each parent, its text
    in the commit, whether the change is excused). None is a side without the file. A change is excused by its own
    commit's trailer `Idea-edit: <slug>: <why>`, or after the fact by a later commit to the ideas with
    `Idea-edit: <slug>@<commit>: <why>` (the commit named by at least 7 hex digits; history is not rewritten, so a
    slip is excused rather than fixed). Empty outside a git checkout or before its first commit."""
    if not _has_head(root):
        return []
    log = _git(root, "log", "--topo-order", "--diff-merges=separate", "--full-history", "--no-renames",
               "--no-ext-diff", "--name-only",
               f"--format=%x00%H %P%x01%(trailers:key={TRAILER},valueonly,separator=%x02)%x01", "--", DIR).decode()
    touched: dict[tuple[str, str], None] = {}  # (commit, path), newest first (a merge lists once per parent)
    parents, own, later = {}, {}, []  # later: (slug, commit prefix, excusing commit)
    for block in log.split("\0")[1:]:
        shas, trailers, names = block.split("\x01", 2)
        sha, *ps = shas.split()
        parents[sha] = ps
        own.setdefault(sha, set())
        for t in trailers.split("\x02"):
            slug, _, commit = t.partition(":")[0].strip().partition("@")
            if slug and commit:
                if len(commit) >= 7:
                    later.append((slug, commit, sha))
            elif slug:
                own[sha].add(slug)
        for path in names.split():
            if _is_idea(path):
                touched.setdefault((sha, path), None)
    order = {sha: i for i, sha in enumerate(parents)}  # topo order: a descendant comes before its ancestors
    specs = sorted({f"{r}:{path}" for sha, path in touched for r in [sha, *parents[sha]]})
    texts = _blobs(root, specs)
    out = []
    for sha, path in touched:
        slug = Path(path).name[:-3]
        excused = slug in own[sha] or any(s == slug and sha.startswith(c) and order[waiver] < order[sha]
                                        for s, c, waiver in later)
        out.append((sha, Path(path).name, [texts.get(f"{p}:{path}") for p in parents[sha]], texts.get(f"{sha}:{path}"),
                    excused))
    return out


def committed(root: Path) -> dict[str, str]:
    """Each idea's text at HEAD, by file name; empty outside a git checkout or before its first commit."""
    if not _has_head(root):
        return {}
    paths = [p for p in _git(root, "ls-tree", "--name-only", "HEAD", f"{DIR}/").decode().splitlines() if _is_idea(p)]
    texts = _blobs(root, [f"HEAD:{p}" for p in paths])
    return {Path(p).name: texts[f"HEAD:{p}"] for p in paths if f"HEAD:{p}" in texts}


def _norm(line: str) -> str:
    return " ".join(line.split())


def removed(old: str, new: str) -> list[str]:
    """Lines of `old` that `new` does not hold in the same order (an edit, not an insertion): `old`'s nonblank lines
    must be a subsequence of `new`'s. Whitespace is normalised, so reflowing indentation or spacing is not an edit;
    the skeleton text `new` writes may be replaced."""
    b = [_norm(ln) for ln in new.splitlines() if ln.strip()]
    out, j = [], 0
    for ln in old.splitlines():
        key = _norm(ln)
        if not key or key == SKELETON:
            continue
        k = j
        while k < len(b) and b[k] != key:
            k += 1
        if k == len(b):
            out.append(ln)  # not consumed: the lines after it may still match where it would have been
        else:
            j = k + 1
    return out


def changed(old: str, new: str) -> tuple[list[str], list[str]]:
    """Between two texts of one idea: its body lines removed or edited, and its frozen header fields changed (a
    field still the skeleton's placeholder is not yet frozen)."""
    of, obody = records.parse(old)
    nf, nbody = records.parse(new)
    return removed(obody, nbody), [k for k in FROZEN if of.get(k) and of[k] != PITCH and nf.get(k) != of[k]]


def _structure(where: str, f: dict[str, str], body: str) -> list[str]:
    out = []
    if f["idea"] != where.rsplit("/", 1)[1][:-3]:
        out.append(f"{where}: header idea {f['idea']!r} differs from the file name")
    if f["pitch"] == PITCH or _norm(SKELETON) in _norm(body):
        out.append(f"{where}: still the skeleton's placeholder pitch or claim: state the idea")
    if f["status"] not in STATUSES:
        out.append(f"{where}: status {f['status']!r} is none of {', '.join(STATUSES)} (there is no `dead`)")
    tried = attempts(body)
    if f["status"] == "parked":
        locus, _, why = (x.strip() for x in f.get("parked", "").partition(":"))
        if locus not in EXPLAINED or not why:
            out.append(f"{where}: parked needs `parked: <locus>: <why it cannot work>`, the locus one of "
                       f"{', '.join(EXPLAINED)}")
        elif locus not in {loc for _, loc in tried}:
            out.append(f"{where}: parked on `{locus}` but no attempt's `Failure locus:` is {locus}: the attempt that "
                       "explained it comes first")
    elif f.get("parked"):
        out.append(f"{where}: a `parked:` field on a {f['status']} idea")
    if bad := [t for t in records.topics_of(f) if t not in records.TOPICS]:
        out.append(f"{where}: topics {', '.join(bad)} are not in records.TOPICS")
    if f"\n{CLAIM}\n" not in "\n" + body:
        out.append(f"{where}: no `{CLAIM}` section")
    _, sep, tail = body.partition(f"\n{ATTEMPTS}\n")
    for m in HEADING.finditer(tail) if sep else ():
        if not (ATTEMPT.match(m[0]) or REVISION.match(m[0])):
            out.append(f"{where}: heading {m[0][:80]!r} under {ATTEMPTS} is neither `### YYYY-MM-DD: <what>` nor "
                       "`## Revision YYYY-MM-DD`")
    for date, locus in tried:
        if locus not in LOCI:
            out.append(f"{where}: attempt {date} has no `Failure locus:` line naming one of {', '.join(LOCI)}")
    if records.CONFLICT.search(body):
        out.append(f"{where}: an unresolved merge conflict")
    return out


def problems(root: Path | None = None) -> list[str]:
    """What `check` reports: a stale index; a malformed header or body; a placeholder; a parked idea whose cause no
    attempt explained; and any committed body line or frozen header field that a later text edited or removed,
    whether in the working tree or in any commit reachable from HEAD (unless that commit's `Idea-edit` trailer
    names the idea), or an idea deleted."""
    root = root or records.ROOT
    if not (root / DIR).is_dir():
        return []
    out = []
    found = ideas(root)
    if not (root / INDEX).exists() or (root / INDEX).read_text() != render_index(found):
        out.append(f"{INDEX} is stale: run `python -m casmi.ideas index`")
    for n, (f, body) in found.items():
        where = f"{DIR}/{n}"
        rows = (root / DIR / n).read_text().split("\n---\n", 1)[0].splitlines()[1:]
        if dup := sorted(k for k, c in Counter(r.partition(":")[0] for r in rows if ":" in r).items() if c > 1):
            out.append(f"{where}: header repeats {', '.join(dup)} (a union merge kept both sides': keep one)")
        if not NAME.match(n):
            out.append(f"{where}: not named <slug>.md (lowercase kebab-case)")
        elif missing := [k for k in FIELDS if not f.get(k)]:
            out.append(f"{where}: header lacks {', '.join(missing)}")
        else:
            out += _structure(where, f, body)

    def edits(where: str, old: str, new: str) -> list[str]:
        gone, frozen = changed(old, new)
        return ([f"{where}: {len(gone)} committed line(s) edited or removed (append instead), first: "
                 f"{gone[0][:120]!r}"] if gone else []) + \
               [f"{where}: frozen `{k}` changed (add a revision instead)" for k in frozen]

    hint = (f" (if it must, its commit says so with a trailer `{TRAILER}: <slug>: <why>`, or a later commit with "
            f"`{TRAILER}: <slug>@<commit>: <why>`)")
    for sha, n, olds, new, excused in revisions(root):
        # A merge answers only for what every parent held: a line or field a branch already changed was checked
        # (or excused) in that branch's own commit.
        had = [o for o in olds if o is not None]
        if excused or not had:
            continue
        where = f"{DIR}/{n} in {sha[:10]}"
        if new is None:
            if len(had) == len(olds):  # a merge keeping one side's deletion was checked in that side's commit
                out.append(f"{where}: deleted: ideas are never removed (park it, or supersede it with a new idea)")
            continue
        olds = had
        held = set.intersection(*({_norm(ln) for ln in o.splitlines()} for o in olds))
        fields = [records.parse(o)[0] for o in olds]
        for old in olds:
            gone, frozen = changed(old, new)
            gone = [ln for ln in gone if _norm(ln) in held]
            frozen = [k for k in frozen if all(f.get(k) == records.parse(old)[0].get(k) for f in fields)]
            if gone:
                out.append(f"{where}: {len(gone)} committed line(s) edited or removed (append instead), first: "
                           f"{gone[0][:120]!r}{hint}")
            out += [f"{where}: frozen `{k}` changed (add a revision instead){hint}" for k in frozen]
            if gone or frozen:
                break
    for n, old in committed(root).items():
        where = f"{DIR}/{n}"
        if n not in found:
            out.append(f"{where} was deleted: ideas are never removed (park it, or supersede it with a new idea)")
        else:
            out += [p + hint for p in edits(f"{where} (uncommitted)", old, (root / DIR / n).read_text())]
    return out


def check() -> int:
    found = problems()
    print("\n".join(found) or "ideas: ok")
    return 1 if found else 0


def new(slug: str, title: str, since: str | None = None, root: Path | None = None) -> Path:
    """A new idea's skeleton, today's date unless given."""
    root = root or records.ROOT
    if not NAME.match(f"{slug}.md"):
        raise SystemExit(f"{slug}: lowercase kebab-case")
    path = root / DIR / f"{slug}.md"
    if path.exists():
        raise SystemExit(f"{path} exists")
    since = since or dt.date.today().isoformat()
    path.write_text(header({"idea": slug, "title": title, "status": "open", "since": since,
                            "pitch": "(one line: the idea at full strength)"})
                    + f"\n# {title}\n\n{CLAIM}\n\nThe idea at full strength: the mechanism, what it would buy at the "
                    "ceiling, and why it should work on this problem. No hedging and no kill criteria here; those "
                    f"belong to an attempt.\n\n{ATTEMPTS}\n")
    index(root)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", help=f"regenerate {INDEX}")
    sub.add_parser("check", help="what tests/lab/test_ideas.py checks")
    n = sub.add_parser("new", help="a new idea's skeleton")
    n.add_argument("slug")
    n.add_argument("title")
    n.add_argument("--since")
    a = ap.parse_args()
    if a.cmd == "index":
        index()
    elif a.cmd == "check":
        return check()
    else:
        print(new(a.slug, a.title, a.since))
    return 0


if __name__ == "__main__":
    sys.exit(main())
