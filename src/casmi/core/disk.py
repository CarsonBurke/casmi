"""The repository's disk: trees shared rather than copied, and what references data.

**Sharing.** A copy of a data tree (an isolated cache for a comparison, a store to extend without touching its source)
is a `clone`: on a copy-on-write filesystem (btrfs, which holds data/) it shares the source's extents, so it costs
metadata, not bytes, until either side is written. Where the filesystem can't share, the clone fails rather than
silently writing a full copy, unless the caller asked for that (`fallback`: code that also runs on other filesystems,
such as a test's tmpfs or a Kaggle disk).

**Liveness by reference.** /home is mounted noatime, so nothing records reads; what keeps data is what refers to it
(`References`). A data/tmp entry (`data/tmp/<topic>_<date>`) is kept whole when anything live or any code refers to
anything in it, since a job or a script reaches files under the directories it names:
- mlq's live and queued jobs, and those failed or lost in the last 3 days (`mlq retry` may queue them again): the paths
  in their command lines, environments (`--env`), working directories and contexts, entries those name by a whole
  word, and the same of the scripts and configs they name, theirs in turn;
- any process's open or mapped files and working directory, and the same as a job's of its command line and
  environment (a shell between two submissions);
- code: string literals (paths in them, `data/...` or `tmp/...`, and their path segments) and f-string templates in
  the main checkout, every worktree (live branches) and every live job's snapshot;
- a `.keep` file in the entry or below it.

A compile cache in data/tmp (`regenerable`: an Inductor, Triton or Numba cache directory, or a directory holding only
those) is rebuilt by its next use, so only what is using it now keeps it: a live or queued job that names it or its
entry, an open file in it, or a `.keep` inside it. Code naming it, a citation, a link, and a failed job that may be
retried don't (a compile site uses the one shared cache, `casmi.compile_cache`; a retried job recompiles).

A citation in text (docs/ and AGENTS.md in every checkout, and the notes and scripts under data/tmp) keeps the cited
file, or a cited directory below an entry's top and everything under it; a citation of an entry itself keeps nothing,
since records cite a run's directory for the small text beside its binaries, and nor does an entry's own note citing
it. A symlink under data/ or runs/ keeps its target.

Nothing is deleted on a schedule or by policy. Data is kept in order at its source: a producer that builds a new
version of a product deletes the version it supersedes in the same change, and a run that needs its own copy of a
tree clones it. `report` shows what is left: data/tmp by line (an entry's name less its date) and the entries
nothing keeps, data/cache's stores (current, superseded, named by code, or garbage) and the other products, each
with what references it. `gc` deletes the targets it is given, each whole, once it has checked that nothing keeps
it and nothing in it changed in the last 12 hours; it reads the jobs and processes again just before deleting, and
logs each deletion to `LOG`.

    python -m casmi.disk clone SRC DST [--keep-times]
    python -m casmi.disk report [--json PATH] [--dupes DIR ...]
    python -m casmi.disk gc PATH... [--do]
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import os
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

DATA = (Path(__file__).resolve().parents[3] / "data").resolve()  # a worktree's data/ links to the main checkout's
REPO = DATA.parent
TMP = DATA / "tmp"
LOG = TMP / "disk_gc" / "log.jsonl"
KEEP = ".keep"
RECENT_H = 12.0  # a target changed this recently is not deleted: something may be writing it
TEXT = {".md", ".json", ".csv", ".tsv", ".txt", ".log", ".py", ".sh", ".yaml", ".yml", ".toml", ".jsonl", ".html",
        ".svg", ".png", ".err", ".out"}
SCRIPT = {".sh", ".py", ".json", ".yaml", ".yml", ".toml", ".txt", ".cfg"}  # a job's files whose paths it reaches
TERMINAL = {"succeeded", "failed", "cancelled"}
RETRY = {"failed", "lost"}  # a job in these may be queued again (`mlq retry`), but runs nothing now
DIGEST = re.compile(r"^(.*?)_?([0-9a-f]{12})$")  # a store named by a code digest: its family, the digest
DATED = re.compile(r"[_-]20\d{6}.*$")  # an entry's date and what follows: the rest names its line
_SEG = r"[A-Za-z0-9_.+@=-]+"
# A path may follow `=`, `,`, `@`, `:` (`--out=data/...`, `a2=data/....pt@fp16`, `a.pt,data/...`)
_DATA_PATH = re.compile(rf"(?<![A-Za-z0-9_.-])data/{_SEG}(?:/{_SEG})*")
_TMP_PATH = re.compile(rf"(?<![A-Za-z0-9_./-])tmp/{_SEG}(?:/{_SEG})*")  # relative to data/; not /var/tmp/...
_TOKEN = re.compile(r"[A-Za-z0-9_.+-]+")
MLQ_DB = Path.home() / ".local" / "state" / "mlqueue" / "mlqueue.db"
# The directories a compiler writes its cache to: rebuilt on a miss, so nothing but a current use keeps one.
COMPILE_CACHE = re.compile(r"(torch)?inductor(_.*)?|triton(_cache)?|numba(_cache)?")
RETRYABLE_DAYS = 3.0  # a failed or lost job this recent may be retried (`mlq retry`): its inputs are kept
_CUT = set("<*{$[(%")  # a path cut off by a placeholder, a glob or a variable: what follows is not known


def clone(src: Path | str, dst: Path | str, *, keep_times: bool = False, fallback: bool = False) -> None:
    """`dst` a copy of the file or tree `src`, sharing its extents (`cp --reflink=always`). `dst` must not exist.
    A `src` that is a link is copied as what it names; links inside a tree stay links.

    Modes are kept. `keep_times` keeps modification times too (`cp -a`). A `casmi.cache` store's `generation()` is its
    first index part's name, size and mtime, so a clone with the times kept has its source's generation, and the
    receipts that pin that generation hold in it. That is right for a frozen copy read beside its source (a comparison's
    isolated cache), but wrong for a copy that will take appends of its own: the two would then differ under one
    generation. Without `keep_times` the clone's generation is its own.

    `fallback` copies bytes where the filesystem can't share extents (`--reflink=auto`); without it such a clone fails
    (`CloneError`, a `subprocess.CalledProcessError` showing cp's message), and what it had copied is removed."""
    src, dst = Path(src), Path(dst)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    preserve = "--preserve=mode,timestamps,links" if keep_times else "--preserve=mode,links"
    tree = ["-R", "-H"] if src.is_dir() else []  # -H: `src` itself followed if a link; links inside it kept
    cmd = ["cp", *tree, preserve, f"--reflink={'auto' if fallback else 'always'}", "--", str(src), str(dst)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink(missing_ok=True)
        raise CloneError(e.returncode, e.cmd, e.output, e.stderr) from None


def mkdir_uncompressed(path: Path | str, *, parents: bool = False) -> Path:
    """Create directory `path` whose new files and subdirectories btrfs stores uncompressed (`chattr +m`; elsewhere a
    no-op). For banks read at random in small pieces: a 4 KiB fault on a zstd extent decompresses all of its 128 KiB
    and, without readahead (`casmi.cache.random_access`), caches only the one page, so every read is a decompression
    and a reread faults again. Data written later inherits the flag; a reflinked `clone` keeps its source's extents."""
    path = Path(path)
    path.mkdir(parents=parents)
    subprocess.run(["chattr", "+m", str(path)], capture_output=True)
    return path


class CloneError(subprocess.CalledProcessError):
    def __str__(self) -> str:
        return f"{super().__str__()}: {(self.stderr or '').strip()}"


# --- references --------------------------------------------------------------------------------------------------


def data_paths(text: str, partial: bool = False) -> set[str]:
    """The data paths `text` names, normalised, as `data/...`: absolute ones (through any checkout's data/ link),
    `data/...` relative to a checkout, and `tmp/...` relative to data/ (as `bench.build`'s and the records' are).

    A path cut off by a placeholder, glob or variable (`data/tmp/<topic>_<date>/`, `data/tmp/kaggle_${D}`) names no
    path: it is dropped, or with `partial` given as its known prefix and a trailing `*` (`data/tmp/kaggle_*`), which
    `References` reads as every entry that begins so."""
    text = text.replace(str(DATA), "data")
    out = set()
    for regex, prefix in ((_DATA_PATH, ""), (_TMP_PATH, "data/")):
        for m in regex.finditer(text):
            after = text[m.end():m.end() + 2]
            slash = after[:1] == "/" and after[1:] in _CUT and after[1:] != ""
            cut = slash or after[:1] in _CUT and after[:1] != ""
            path = prefix + m.group(0) + ("/" if slash else "")
            if cut and not partial:
                continue
            path = posixpath.normpath(path if cut else path.rstrip(".,")) + ("/" if slash else "")
            if not path.startswith("data/") and path != "data":
                continue  # .. past data/
            out.add(path + "*" if cut else path)
    return out


def _entry(rel: str) -> str | None:
    """The data/tmp entry (its name) holding data path `rel`, or None outside data/tmp."""
    parts = rel.split("/")
    return parts[2] if len(parts) > 2 and parts[1] == "tmp" else None


def checkouts() -> list[Path]:
    """The main checkout and every worktree: the live branches' code."""
    out = subprocess.run(["git", "-C", str(REPO), "worktree", "list", "--porcelain"], capture_output=True, text=True,
                         check=True).stdout
    return [Path(line.split(" ", 1)[1]) for line in out.splitlines() if line.startswith("worktree ")]


def live_jobs() -> list[dict]:
    """mlq's jobs not yet finished, and those failed or lost in the last `RETRYABLE_DAYS` (which `mlq retry` may
    queue again), each with its environment (`--env`: mlq's status omits it; its database, read-only, has it).
    Raises when mlq can't say: nothing is deleted without them."""
    try:
        out = subprocess.run(["mlq", "status", "--json"], capture_output=True, text=True, check=True, timeout=60).stdout
        jobs = [j for j in json.loads(out)["jobs"] if j["state"] not in TERMINAL]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as e:
        why = f"{e}: {e.stderr.strip()}" if isinstance(e, subprocess.CalledProcessError) and e.stderr else str(e)
        raise RuntimeError(f"mlq's live jobs are unknown ({why}): nothing is deleted without them") from e
    import sqlite3

    try:
        db = sqlite3.connect(f"file:{MLQ_DB}?mode=ro", uri=True, timeout=30)
        with contextlib.closing(db):
            cols = ("id", "state", "cwd", "args", "env", "context")
            since = int((time.time() - RETRYABLE_DAYS * 86400) * 1000)
            rows = db.execute(f"SELECT {', '.join(cols)} FROM jobs WHERE id IN ({','.join('?' * len(jobs))}) "
                              "OR (state IN ('failed', 'lost') AND updated_at > ?)",
                              [*(j["id"] for j in jobs), since]).fetchall()
            started = dict(db.execute(f"SELECT job_id, MAX(created_at) FROM attempts WHERE job_id IN "
                                      f"({','.join('?' * len(rows))}) GROUP BY job_id", [r[0] for r in rows]))
    except sqlite3.Error as e:
        raise RuntimeError(f"mlq's jobs' environments are unknown ({MLQ_DB}: {e}): nothing is deleted without them") from e
    by_id = {j["id"]: j for j in jobs}
    for row in rows:
        j = dict(zip(cols, row, strict=True))
        by_id[j["id"]] = by_id.get(j["id"], j) | {"env": j["env"], "started_at": started.get(j["id"])}
    by_id.pop(int(os.environ.get("MLQ_JOB_ID") or -1), None)  # this one: what it names is what it was asked to check
    return list(by_id.values())


def _job_root(job: dict) -> Path | None:
    """The code a job runs: its worktree, or the snapshot under it."""
    ctx = job.get("context")
    if isinstance(ctx, str):
        with contextlib.suppress(ValueError, SyntaxError):
            ctx = json.loads(ctx)
    if isinstance(ctx, str):
        with contextlib.suppress(ValueError, SyntaxError):
            ctx = ast.literal_eval(ctx)
    if not isinstance(ctx, dict) or not ctx.get("worktree"):
        return None
    root = Path(ctx["worktree"]) / (ctx.get("subdirectory") or "")
    return root if root.is_dir() and root.resolve().is_relative_to(REPO) else None


def _words(text: str, bases: list[Path]) -> set[Path]:
    """The existing files and directories `text`'s words name, as given or relative to any of `bases`, resolved
    (through symlinks), with `--flag=value`, `a:b`, `a,b` and `path@fp16` split."""
    out = set()
    for word in set(re.findall(r"[A-Za-z0-9_./+@,~:=-]+", text)):
        for piece in re.split(r"[=:,@]", word):
            if len(piece) < 2 or piece.startswith("-") and "/" not in piece:
                continue
            with contextlib.suppress(OSError, ValueError, RuntimeError):
                p = Path(piece).expanduser()
                for q in [p] if p.is_absolute() else [b / p for b in bases]:
                    q = q.resolve()
                    if q.exists():
                        out.add(q)
    return out


def _rel(path: Path | str) -> str | None:
    """The data path (`data/...`) of an absolute path at or under data/, or None."""
    path = posixpath.normpath(str(path))
    if path == str(DATA):
        return "data"
    return "data/" + path[len(str(DATA)) + 1:] if path.startswith(str(DATA) + "/") else None


CODE_DIRS = ("src", "scripts", "configs", "tests")  # what `Code.scan` reads in each checkout and snapshot


def _is_code(path: Path) -> bool:
    """Whether `path` is code `Code.scan` reads (under a checkout's, worktree's or snapshot's src/, scripts/, ...):
    what it names counts as code's; read as a job's text, the names in a whole source tree would be the job's."""
    if not path.is_relative_to(REPO):
        return False
    parts = path.relative_to(REPO).parts
    if parts[:1] == (".worktrees",):
        parts = parts[2:]
    if parts[:1] == (".snap",):
        parts = parts[2:]
    return parts[:1] != () and parts[0] in CODE_DIRS


def _entry_names() -> set[str]:
    """data/tmp's entry names a bare word can be taken to name: dated ones, or 8 characters or more."""
    with contextlib.suppress(OSError):
        return {e.name for e in TMP.iterdir() if DATED.search(e.name) or len(e.name) >= 8}
    return set()


_OUTPUT = re.compile(r"(?:\d?>>?|&>|\btee(?:\s+-a)?)\s*['\"]?([^\s'\";|&)]+)")  # `> out.txt`, `| tee -a run.log`


def _text_refs(text: str, bases: list[Path], names: set[str], depth: int = 3, budget: int = 400,
               before: float | None = None) -> set[str]:
    """The data paths text that runs (a job's command line, environment and context; a process's) reaches: the paths
    in it, cut off ones as prefixes; the files and directories its words resolve to; data/tmp entries it names by a
    whole word (`N=omniscale_20261121; ... $R/data/tmp/$N/`); and the same of the scripts and configs it names, theirs
    in turn (`depth` deep, `budget` files), resolved against `bases` and the script's own directory. What it writes is
    not read as a script: a redirect's or `tee`'s target, or (`before`: when its latest attempt started) a file changed
    since. Its data paths still count."""
    paths: set[str] = set()
    todo, seen = [(text, bases, 0)], set()
    while todo:
        text, here, level = todo.pop()
        paths |= data_paths(text, partial=True)
        paths |= {f"data/tmp/{t}" for t in set(_TOKEN.findall(text)) & names}
        written = {p for m in _OUTPUT.finditer(text) for p in _words(m.group(1), here)}
        for p in _words(text, here):
            if (r := _rel(p)) is not None:
                paths.add(r)
            if (p in seen or p in written or level >= depth or len(seen) >= budget or p.suffix not in SCRIPT
                    or not p.is_file() or _is_code(p)):
                continue
            seen.add(p)
            with contextlib.suppress(OSError):
                st = p.stat()
                if st.st_size < 4 << 20 and (before is None or st.st_mtime <= before):
                    todo.append((p.read_text(errors="ignore"), [*bases, p.parent], level + 1))
    return paths


def _job_paths(job: dict, names: set[str] | None = None) -> set[str]:
    """The data paths a job reaches (`_text_refs` of its command line, environment, working directory and context; a
    file changed since its latest attempt started is taken to be its output)."""
    env = job.get("env")
    if isinstance(env, str):
        with contextlib.suppress(ValueError):
            env = json.loads(env)
    env = " ".join(f"{k}={v}" for k, v in env.items()) if isinstance(env, dict) else str(env or "")
    text = " ".join(map(str, (job.get("args"), job.get("cwd"), job.get("context"), env)))
    started = job.get("started_at")  # a job not yet started reads its scripts as they are now, edits included
    before = started / 1000 if isinstance(started, int | float) else None
    return _text_refs(text, [Path(job.get("cwd") or "/")], _entry_names() if names is None else names, before=before)


def _ancestors() -> set[int]:
    """This process and those above it: their command lines name what this was asked to check."""
    out, pid = set(), os.getpid()
    while pid > 1 and pid not in out:
        out.add(pid)
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    return out


def open_paths(names: set[str] | None = None) -> set[str]:
    """Data paths of any process this user can see: open or mapped files, its working directory, and what its command
    line and environment reach (`_text_refs`: a shell between two submissions holds its paths only there)."""
    names = _entry_names() if names is None else names
    out, mine = set(), _ancestors()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) in mine:
            continue
        with contextlib.suppress(OSError):
            cwd = os.readlink(proc / "cwd")
            files = [cwd]
            for fd in (proc / "fd").iterdir():
                with contextlib.suppress(OSError):
                    files.append(os.readlink(fd))
            with open(proc / "maps") as maps:
                files += [line.split(None, 5)[5].strip() for line in maps if line.count(" ") >= 5 and "/" in line]
            out |= {r for f in files if (r := _rel(f.removesuffix(" (deleted)")))}
            text = " ".join((proc / part).read_bytes().replace(b"\0", b" ").decode(errors="ignore")
                            for part in ("cmdline", "environ"))
            out |= _text_refs(text, [Path(cwd)], names, depth=2, budget=50)
    return out


NOTES = {".md"} | SCRIPT  # under data/tmp: a note's or a script's citations of other entries' paths


def _kept_by(path: str, own: str | None, link: bool = False) -> bool:
    """Whether a citation or (`link`) a symlink of `path` from inside entry `own` (None: from outside data/tmp) keeps
    it: not into its own entry, and deeper than data/x; a citation deeper than an entry too (`data/tmp/x` cited names
    a run whose small text is what is cited), while a link to an entry (`runs/v13`) names the run itself."""
    return path.count("/") >= (3 if _entry(path) and not link else 2) and not (own and _entry(path) == own)


def _cited_and_linked(roots: list[Path]) -> tuple[set[str], set[str]]:
    """(cited, linked): the data paths cited in docs/ and AGENTS.md of every checkout and in the notes and scripts
    under data/tmp, and those symlinks under data/ (outside cache/) and runs/ point to; each as `_kept_by` keeps it.
    One walk of data/."""
    cited: set[str] = set()
    linked: set[str] = set()

    def cite(f: Path, own: str | None) -> None:
        with contextlib.suppress(OSError):
            if f.is_file() and f.stat().st_size <= (4 << 20 if f.suffix == ".md" else 1 << 20):
                cited.update(p for p in data_paths(f.read_text(errors="ignore")) if _kept_by(p, own))

    for root in roots:
        for f in [root / "AGENTS.md", *root.glob("docs/**/*.md")]:
            cite(f, None)
    for alias in (DATA / "cache").glob("*/*"):  # a store's aliases (cache/ isn't walked: it is the stores' bytes)
        with contextlib.suppress(OSError, RuntimeError):
            if alias.is_symlink() and (t := _rel(alias.resolve())):
                linked.add(t)
    tops = [t for t in DATA.iterdir() if t.name != "cache" and t.is_dir() and not t.is_symlink()]
    tops += [REPO / "runs"] if (REPO / "runs").is_dir() else []
    for top in tops:
        for e in _entries_of(top):
            path = Path(e.path)
            own = _entry(r) if (r := _rel(path)) else None
            if e.is_symlink():
                with contextlib.suppress(OSError, RuntimeError):
                    if (t := _rel(path.resolve())) and _kept_by(t, own, link=True):
                        linked.add(t)
            elif own and path.suffix in NOTES:
                cite(path, own)
    return cited, linked


@dataclass
class Code:
    """What code names: string literals; the data paths in them (`paths`, with an f-string's that its leading text spells
    as a prefix: `f"data/tmp/kaggle_{d}"` gives `data/tmp/kaggle_*`); every run of whole path segments in them
    (`segments`: "a/b/c" gives a, b, c, a/b, b/c and a/b/c); and the f-strings that begin with 4 characters or more of
    text as templates (one beginning with a value, `f"{name}_v1"`, would name too much)."""

    literals: set[str] = field(default_factory=set)
    paths: set[str] = field(default_factory=set)
    segments: set[str] = field(default_factory=set)
    templates: list[re.Pattern] = field(default_factory=list)

    @classmethod
    def scan(cls, roots: list[Path]) -> Code:
        code, seen = cls(), set()
        for root in roots:
            for sub in ("src", "scripts", "configs", "tests"):
                for path in (root / sub).rglob("*"):
                    if path.suffix not in {".py", ".sh", ".yaml", ".yml", ".toml", ".json"} or not path.is_file():
                        continue
                    with contextlib.suppress(OSError):
                        text = path.read_text(errors="ignore")
                        digest = hashlib.blake2b(text.encode(), digest_size=16).digest()
                        if digest in seen:  # the same file in many checkouts
                            continue
                        seen.add(digest)
                        code.paths |= data_paths(text)
                        if path.suffix == ".py":
                            code._python(text)
                        else:
                            code.literals.update(re.findall(r"[A-Za-z0-9_./+@=,-]{3,}", text))
        code.literals = {s for s in code.literals if 3 <= len(s) <= 300}
        for s in code.literals:
            parts = [p for p in s.split("/") if p]
            if 1 < len(parts) <= 12:
                code.segments.update("/".join(parts[i:j]) for i in range(len(parts)) for j in range(i + 1, len(parts) + 1))
        for p in code.paths:
            parts = p.split("/")
            code.segments.update("/".join(parts[i:j]) for i in range(1, len(parts)) for j in range(i + 1, len(parts) + 1))
        code.templates = list({t.pattern: t for t in code.templates}.values())
        return code

    def _python(self, text: str) -> None:
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            self.literals.update(re.findall(r"""["']([^"'\n]{3,300})["']""", text))
            return
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.literals.add(node.value)
            elif isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
                lead = str(node.values[0].value)
                if len(node.values) > 1:
                    self.paths |= {p for p in data_paths(lead + "{", partial=True) if p.endswith("*")}
                if len(lead) >= 4:
                    parts = [re.escape(str(v.value)) if isinstance(v, ast.Constant) else "[^/]+?" for v in node.values]
                    self.templates.append(re.compile("".join(parts)))

    def merge(self, other: Code) -> None:
        self.literals |= other.literals
        self.paths |= other.paths
        self.segments |= other.segments
        self.templates += [t for t in other.templates if t.pattern not in {u.pattern for u in self.templates}]

    def names(self, name: str, templates: bool = True) -> bool:
        """Whether code names `name` (a store's directory, a product's, a data/tmp entry's): as a literal, a path
        segment of one, or (with `templates`) a template it fills."""
        return (name in self.literals or name in self.segments
                or templates and any(t.fullmatch(name) for t in self.templates))

    def names_path(self, rel: str) -> bool:
        """Whether code names data path `rel` (`data/e2s/kmine`) or anything under it: its path after data/ as whole
        segments of a literal, a data path in one at or under it, or its last component by `names` (by templates
        too outside data/tmp, whose names are too generic for a template to tell)."""
        return (rel.removeprefix("data/") in self.segments or any(p == rel or p.startswith(rel + "/") for p in self.paths)
                or any(_partial_holds(p, rel) for p in self.paths if p.endswith("*"))
                or self.names(Path(rel).name, templates=_entry(rel) is None))


def _partial_holds(partial: str, rel: str) -> bool:
    """Whether the cut-off path `partial` (`data/judge/pack_*`) may name `rel`: `rel` begins with it, and it spells out
    3 characters or more of its last name."""
    stem = partial[:-1]
    return rel.startswith(stem) and len(stem.rsplit("/", 1)[-1]) >= 3


def _above(paths: set[str]) -> set[str]:
    """Every proper ancestor of each path (`data/tmp/x/y`: data, data/tmp, data/tmp/x)."""
    return {"/".join(p.split("/")[:i]) for p in paths for i in range(1, p.count("/") + 1)}


@dataclass
class References:
    """What refers to data paths (as `data/...`)."""

    jobs: dict[str, set[int]]  # a data path a live job names (itself or in its scripts): the jobs
    open: set[str]  # data paths open or mapped, and processes' working directories
    cited: set[str]  # data paths cited in docs and notes
    links: set[str]  # data paths a symlink under data/ or runs/ points to
    code: Code
    roots: set[Path] = field(default_factory=set)  # the checkouts and snapshots whose code `code` read
    retryable: set[int] = field(default_factory=set)  # jobs in `jobs` failed or lost: not running, but may be retried

    def __post_init__(self):
        self._names = sorted(e.name for e in TMP.iterdir()) if TMP.is_dir() else []
        self.held_entries = self._entries()
        self._kept = self.cited | self.links
        self._kept_above = _above(self._kept)

    def _held(self, path: str) -> list[str]:
        """The data/tmp entries data path `path` keeps whole: its entry, or for a cut-off path (`data/tmp/kaggle_*`)
        every entry that begins with what it spells, if that is 4 characters or more."""
        if not path.endswith("*"):
            return [e] if (e := _entry(path)) else []
        parts = path[:-1].split("/")
        if len(parts) < 3 or parts[:2] != ["data", "tmp"]:
            return []
        if len(parts) > 3:
            return [parts[2]]  # the entry spelled out in full, a path under it cut off
        return [n for n in self._names if n.startswith(parts[2])] if len(parts[2]) >= 4 else []

    def _entries(self) -> dict[str, set[str]]:
        """The data/tmp entries kept whole, by name: why."""
        out: dict[str, set[str]] = defaultdict(set)
        for path, jobs in self.jobs.items():
            for e in self._held(path):
                out[e].update(f"job {j}" for j in jobs)
        for path in self.open:
            for e in self._held(path):
                out[e].add("open")
        for path in self.code.paths:
            for e in self._held(path):
                out[e].add("code")
        for e in self._names:
            if e not in out and DATED.search(e) and self.code.names(e, templates=False):
                out[e].add("code")  # a dated name code spells out (an undated one is too generic to tell)
        return out

    @classmethod
    def gather(cls, roots: list[Path] | None = None) -> References:
        jobs_list = live_jobs()
        roots = set(checkouts() if roots is None else roots) | {r for j in jobs_list if (r := _job_root(j))}
        jobs: dict[str, set[int]] = defaultdict(set)
        names = _entry_names()
        for j in jobs_list:
            for p in _job_paths(j, names):
                jobs[p].add(j["id"])
        return cls(dict(jobs), open_paths(names), *_cited_and_linked(sorted(roots)), Code.scan(sorted(roots)), roots,
                   _retryable(jobs_list))

    def refresh_live(self) -> None:
        """Reads the jobs and open files again: a job queued, or a file opened, since `gather`; and the code of a job's
        snapshot not read then."""
        jobs, names = live_jobs(), _entry_names()
        self.retryable = (self.retryable | _retryable(jobs)) - {j["id"] for j in jobs if j.get("state") not in RETRY}
        for j in jobs:
            for p in _job_paths(j, names):
                self.jobs.setdefault(p, set()).add(j["id"])
        if new := {r for j in jobs if (r := _job_root(j))} - self.roots:
            self.code.merge(Code.scan(sorted(new)))
            self.roots |= new
        self.open |= open_paths(names)
        self.held_entries = self._entries()

    def using(self, reasons) -> set[str]:
        """Of `reasons` (`holders`, `held_entries`), those of a current use: an open file, a live or queued job."""
        return {r for r in reasons if r == "open" or (r.startswith("job ") and int(r[4:]) not in self.retryable)}

    def holders(self, rel: str, *, tree: bool) -> list[str]:
        """What keeps a store or a product: a live job or open file at or (`tree`) under it; a citation or link of it or
        of anything under it; code naming it."""
        why = set()
        for p, jobs in self.jobs.items():  # a job naming only a directory above it (data/cache) doesn't keep it
            if p == rel or (tree and p.startswith(rel + "/")) or (p.endswith("*") and _partial_holds(p, rel)):
                why.update(f"job {j}" for j in jobs)
        if any(o == rel or (tree and o.startswith(rel + "/")) for o in self.open):
            why.add("open")
        if rel in self._kept or (tree and rel in self._kept_above):
            why.add("cited or linked")
        if self.code.names_path(rel):
            why.add("code")
        return sorted(why)


def _retryable(jobs: list[dict]) -> set[int]:
    return {j["id"] for j in jobs if j.get("state") in RETRY}


def regenerable(path: Path) -> bool:
    """Whether `path` is a compile cache in data/tmp: a directory named as one (`COMPILE_CACHE`), or a directory
    holding only those (`compiler/{inductor,triton,numba}`). Not one in data/cache: the frozen caches published
    beside their archives (`casmi.compile_cache`) are the ones shipped, not rebuilt."""
    if path.is_symlink() or not path.is_dir() or not path.resolve().is_relative_to(TMP) or path == TMP / path.name:
        return False
    if COMPILE_CACHE.fullmatch(path.name):
        return True
    children = list(path.iterdir())
    return bool(children) and all(c.is_dir() and not c.is_symlink() and COMPILE_CACHE.fullmatch(c.name) for c in children)


def _parents(rel: str) -> list[str]:
    """`rel`'s directories below data/ (data/tmp/x/y/z: data/tmp, data/tmp/x, data/tmp/x/y)."""
    parts = rel.split("/")
    return ["/".join(parts[:i]) for i in range(2, len(parts))]


# --- walking -----------------------------------------------------------------------------------------------------


def _entries_of(root: Path):
    """os.DirEntry of everything under `root`, without following links or leaving the filesystem."""
    dev = root.lstat().st_dev
    stack = [root]
    while stack:
        try:
            entries = list(os.scandir(stack.pop()))
        except OSError:
            continue
        for e in entries:
            with contextlib.suppress(OSError):
                if e.is_dir(follow_symlinks=False):
                    if e.stat(follow_symlinks=False).st_dev == dev:
                        stack.append(Path(e.path))
                else:
                    yield e


def _walk(root: Path):
    """(path, lstat) of every regular file under `root`."""
    for e in _entries_of(root):
        with contextlib.suppress(OSError):
            if e.is_file(follow_symlinks=False):
                yield Path(e.path), e.stat(follow_symlinks=False)


def _size(root: Path) -> tuple[int, int]:
    """(apparent bytes, newest mtime) of the files under `root` (or of the file)."""
    if root.is_file():
        st = root.lstat()
        return st.st_size, int(st.st_mtime)
    total = newest = 0
    for _, st in _walk(root):
        total += st.st_size
        newest = max(newest, int(st.st_mtime))
    return total, newest


def line_of(name: str) -> str:
    return DATED.sub("", name) or name


# --- data/tmp ----------------------------------------------------------------------------------------------------


def _tmp_sizes() -> tuple[dict[str, list[int]], set[str]]:
    """One walk of data/tmp: each entry's [apparent bytes, newest change (mtime or ctime)], and the entries holding a
    `.keep` at any depth."""
    sizes: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    keeps = set()
    for e in _entries_of(TMP):
        path = Path(e.path)
        top = path.relative_to(TMP).parts[0]
        if e.name == KEEP:
            keeps.add(top)
        try:
            if not e.is_file(follow_symlinks=False):
                continue
            st = e.stat(follow_symlinks=False)
        except OSError:
            continue
        size = sizes[top]
        size[0] += st.st_size
        size[1] = max(size[1], int(st.st_mtime), int(st.st_ctime))
    return dict(sizes), keeps


def _survey(path: Path) -> tuple[float, bool]:
    """(newest change, whether another filesystem is mounted inside) at or under `path`: the newest by mtime or
    ctime (a copy keeping its source's times is new by its ctime); a mount inside is a tree the checks didn't see."""
    st = path.lstat()
    newest, dev, other = max(st.st_mtime, st.st_ctime), st.st_dev, False
    stack = [path] if stat.S_ISDIR(st.st_mode) else []
    while stack:
        with contextlib.suppress(OSError), os.scandir(stack.pop()) as entries:
            for e in entries:
                with contextlib.suppress(OSError):
                    st = e.stat(follow_symlinks=False)
                    newest = max(newest, st.st_mtime, st.st_ctime)
                    if e.is_dir(follow_symlinks=False):
                        if st.st_dev != dev:
                            other = True
                        else:
                            stack.append(Path(e.path))
    return newest, other


def target_holders(refs: References, rel: str, path: Path, store_status: str | None = None) -> list[str]:
    """What keeps data path `rel` (a file or a tree): a live or retryable job, an open file, a citation or link, or
    code, at or under it (`References.holders`); for one in data/tmp, its entry kept whole, a `.keep` in the entry,
    or a citation or link of a directory above it. A data/cache store is kept unless it is superseded or garbage
    (`store_status`): code naming a store's family (`f"edit_products_{digest}"`) names every digest of it. A compile
    cache (`regenerable`) is kept only by a current use: a live or queued job naming it or its entry, an open file,
    or a `.keep` inside it."""
    if regenerable(path):
        why = refs.using(refs.holders(rel, tree=True))
        if e := _entry(rel):
            why |= refs.using(refs.held_entries.get(e, ()))
        if any(f.name == KEEP for f in _entries_of(path)):
            why.add(KEEP)
        return sorted(why)
    why = set(refs.holders(rel, tree=path.is_dir() and not path.is_symlink()))
    if store_status is not None:
        if store_status.startswith(("superseded", "garbage")):
            why.discard("code")
        else:
            why.add(f"store {store_status}")
    if e := _entry(rel):
        why |= refs.held_entries.get(e, set())
        if any(a in refs._kept for a in _parents(rel)):
            why.add("cited or linked above")
        if (TMP / e).is_dir() and any(f.name == KEEP for f in _entries_of(TMP / e)):
            why.add(KEEP)
    return sorted(why)


def _target(arg: str | Path) -> tuple[str, Path]:
    """A named target's data path and path: its directory resolved (a checkout's data/ link, `..`), itself not (a
    link named is the link). Raises ValueError for anything not below data/x, or gc's own log."""
    p = Path(arg).absolute()
    p = p.resolve() if p.name in {"", ".", ".."} else p.parent.resolve() / p.name  # what is checked is what goes
    rel = _rel(p)
    if rel is None or rel.count("/") < 2:
        raise ValueError(f"{arg}: not a data path below data/x (data/tmp/<entry>, data/e2s/<product>, ...)")
    if p == LOG.parent or p.is_relative_to(LOG.parent):
        raise ValueError(f"{arg}: gc's own log")
    if not (p.exists() or p.is_symlink()):
        raise FileNotFoundError(arg)
    return rel, p


def gc(targets: list[str | Path], do: bool = False, refs: References | None = None, out=sys.stdout) -> dict:
    """Deletes (with `do`) each named target, a file or a tree under data/, whole, if nothing keeps it
    (`target_holders`) and nothing in it changed in the last `RECENT_H` hours; otherwise names what keeps it. With
    `do` the jobs and processes are read again just before deleting, and each deletion is logged to `LOG`.
    Nothing is deleted by policy: this deletes what a person or an agent names, after checking it."""
    import rdkit

    named = [_target(t) for t in targets]
    refs = References.gather() if refs is None else refs
    current = errors = families = None
    if any(rel.startswith("data/cache/") for rel, _ in named):
        current, errors = current_stores(sorted(refs.roots))
        current = _with_aliases(current)
        families = _families(current)
    if do:
        refs.refresh_live()  # what started since the gather, the stores' processes included
    freed, kept, failed = 0, {}, {}
    if do:
        LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") if do else contextlib.nullcontext() as log:
        for rel, path in named:
            status = None
            parts = rel.split("/")
            if parts[1] == "cache":
                status = ("other" if len(parts) < 4 or not parts[2].startswith("rdkit-") or path.is_symlink() else
                          _store_status(DATA / "/".join(parts[1:4]), current, families, errors, refs, rdkit.__version__))
            why = target_holders(refs, rel, path, status)
            newest, mounted = _survey(path)
            age_h = (time.time() - newest) / 3600
            if age_h < RECENT_H:
                why.append(f"changed {age_h:.1f} h ago")
            if mounted:
                why.append("another filesystem mounted inside")
            size = 0 if path.is_symlink() else _size(path)[0]
            if why:
                kept[rel] = why
                print(f"kept     {size / 2**30:8.2f}G  {rel}: {', '.join(why)}", file=out)
                continue
            if do:
                try:
                    if path.is_dir() and not path.is_symlink():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
                except OSError as e:  # what went is logged; the rest of the targets still go
                    left = 0 if not path.exists() or path.is_symlink() else _size(path)[0]
                    failed[rel] = str(e)
                    log.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "path": rel,
                                          "bytes": size - left, "error": str(e)}) + "\n")
                    print(f"failed   {(size - left) / 2**30:8.2f}G  {rel}: {e} (deleted in part)", file=out)
                    freed += size - left
                    continue
                log.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "path": rel, "bytes": size}) + "\n")
            print(f"{'deleted ' if do else 'would go'} {size / 2**30:8.2f}G  {rel}", file=out)
            freed += size
    print(f"{'deleted' if do else 'would delete'} {freed / 2**30:.2f} GiB; kept {len(kept)} of {len(named)}"
          + (f", {len(failed)} failed" if failed else ""), file=out)
    return {"deleted" if do else "would_delete": freed, "kept": kept, "failed": failed}


# --- data/cache and products -------------------------------------------------------------------------------------

_CURRENT = """
import importlib, json
out, errors = [], []
for module, expr in [("casmi.molstore", "mol_cache().root.name"), ("casmi.structure.graph", "graph_cache().root.name"),
                     ("casmi.generate.pipeline", "EDIT_CACHE.name"), ("casmi.generate.couple", "HYDROLYSIS_CACHE.name"),
                     ("casmi.generate.couple", "SITES_CACHE.name"), ("casmi.generate.couple", "COUPLE_CACHE.name"),
                     ("casmi.generate.repair", "ISOMER_CACHE.name"), ("casmi.studies.observe", "annotation_cache_name()")]:
    try:
        out.append(eval(expr, vars(importlib.import_module(module))))
    except Exception as e:
        errors.append(f"{module}.{expr}: {type(e).__name__}: {e}")
print(json.dumps([out, errors]))
"""


def _current_in(root: Path) -> tuple[list[str], list[str]]:
    """The store names `root`'s code gives (in a process importing `root`'s casmi alone), and its errors."""
    env = {k: v for k, v in os.environ.items() if k != "CASMI_SRC"}
    env |= {"PYTHONPATH": str(root / "src"), "CASMI_PARENT_SRC": str(root / "src"), "PYTHONSAFEPATH": "1"}
    try:
        r = subprocess.run([sys.executable, "-c", _CURRENT], capture_output=True, text=True, env=env, timeout=300,
                           check=True, cwd=root)
        found, errs = json.loads(r.stdout.strip().splitlines()[-1])
    except subprocess.CalledProcessError as e:
        return [], [f"{root}: exit {e.returncode}: {(e.stderr or '').strip()[-500:]}"]
    except (subprocess.SubprocessError, OSError, ValueError, IndexError) as e:
        return [], [f"{root}: {e}"]
    return found, [f"{root}: {e}" for e in errs]


def current_stores(roots: list[Path]) -> tuple[set[str], list[str]]:
    """The names each checkout's (and live job snapshot's) code gives the stores named by a code digest (the families
    a newer digest supersedes), and the errors of those it couldn't compute. Each tree is asked in a process of its
    own (its own casmi), four at a time."""
    from concurrent.futures import ThreadPoolExecutor

    names, errors = set(), []
    with ThreadPoolExecutor(4) as pool:
        for found, errs in pool.map(_current_in, [r for r in roots if (r / "src" / "casmi").is_dir()]):
            names.update(found)
            errors += errs
    return names, errors


def _with_aliases(current: set[str]) -> set[str]:
    """`current` with the stores its aliases name: a current store's name may be a link
    (`molstore_..._901c868be249 -> ..._b370d7adc364`, from `SAME_RECORDS`), and what it names is current too."""
    out = set(current)
    for version in (DATA / "cache").glob("rdkit-*"):
        for name in current:
            link = version / name
            with contextlib.suppress(OSError):
                if link.is_symlink():
                    out.add(link.resolve().name)
    return out


def _families(current: set[str]) -> dict[str, set[str]]:
    """The current stores named by a code digest, by family (`edit_products`)."""
    families = defaultdict(set)
    for n in current:
        if m := DIGEST.match(n):
            families[m.group(1)].add(n)
    return families


def _store_status(store: Path, current: set[str], families: dict[str, set[str]], errors: list[str], refs: References,
                  rdkit_version: str) -> str:
    """A data/cache/rdkit-*/ store's status: garbage (another RDKit's, or no code names it), current (some checkout's
    code computes its name), superseded (another digest of its family is current), or named (code names it)."""
    m = DIGEST.match(store.name)
    if store.parent.name != f"rdkit-{rdkit_version}":
        return "garbage: another RDKit's"
    if store.name in current:
        return "current"
    if m and m.group(1) in families:
        every = "every checkout that answered" if errors else "every checkout"
        return f"superseded by {', '.join(sorted(families[m.group(1)]))} in {every}"
    return "named" if refs.code.names(store.name) else "garbage: no code names it"


def cache_report(refs: References, roots: list[Path]) -> list[dict]:
    import rdkit

    current, errors = current_stores(roots)
    current = _with_aliases(current)
    families = _families(current)
    rows = []
    for version in sorted((DATA / "cache").iterdir()):
        if not version.is_dir() or version.is_symlink():
            continue
        if not version.name.startswith("rdkit-"):
            rows.append({"store": version.name, "status": "other", "bytes": _size(version)[0]})
            continue
        for store in sorted(version.iterdir()):
            rel = "data/" + str(store.relative_to(DATA))
            row = {"store": f"{version.name}/{store.name}"}
            if store.is_symlink():
                row |= {"status": "alias", "bytes": 0, "target": os.readlink(store)}
            else:
                row["bytes"], row["newest"] = _size(store)
                row["status"] = _store_status(store, current, families, errors, refs, rdkit.__version__)
                row["held"] = target_holders(refs, rel, store, row["status"])
            rows.append(row)
    if errors:
        rows.append({"store": "(errors)", "status": "; ".join(errors), "bytes": 0})
    return rows


def product_report(refs: References) -> list[dict]:
    """Each entry two levels under data/ outside tmp/ and cache/ (`e2s/kmine`), or one where data/x is a file."""
    rows = []
    for top in sorted(DATA.iterdir()):
        if top.name in {"tmp", "cache"} or top.is_symlink():
            continue
        for e in sorted(top.iterdir()) if top.is_dir() else [top]:
            rel = "data/" + str(e.relative_to(DATA))
            size, newest = (0, 0) if e.is_symlink() else _size(e)
            rows.append({"path": rel, "bytes": size, "newest": newest,
                         "held": refs.holders(rel, tree=e.is_dir()) if not e.is_symlink() else ["link"]})
    return rows


def tmp_report(refs: References) -> dict:
    """data/tmp by line (an entry's name less its date: bytes, entries, newest change, entries kept whole, bytes of
    entries nothing keeps), and its entries, largest first: those nothing keeps (`target_holders`: what `gc` would
    take), and the rest with what keeps each (what a person can weigh)."""
    sizes, keeps = _tmp_sizes()
    lines: dict[str, dict] = {}
    free, kept = [], []
    for e in sorted(TMP.iterdir()):
        if e.is_symlink() or e == LOG.parent:
            continue
        size, newest = sizes.get(e.name, (0, 0))
        rel = f"data/tmp/{e.name}"
        held = sorted(refs.held_entries.get(e.name, set()) | ({KEEP} if e.name in keeps else set())
                      | set(refs.holders(rel, tree=e.is_dir())))
        r = lines.setdefault(line_of(e.name), {"line": line_of(e.name), "bytes": 0, "entries": 0, "newest": 0,
                                               "held": 0, "free_bytes": 0})
        r["bytes"] += size
        r["entries"] += 1
        r["newest"] = max(r["newest"], newest)
        r["held"] += bool(held)
        if not held:
            r["free_bytes"] += size
        (kept if held else free).append({"path": rel, "bytes": size, "newest": newest, "held": held})
    return {"lines": sorted(lines.values(), key=lambda r: -r["bytes"]), "free": sorted(free, key=lambda r: -r["bytes"]),
            "kept": sorted(kept, key=lambda r: -r["bytes"])}


def dupes(roots: list[Path], min_bytes: int = 1 << 20) -> dict:
    """Identical file contents across `roots` (size, then a hash of all bytes), and the bytes an extent-dedup pass
    could reclaim from those not already sharing their first extent."""
    by_size: dict[int, list[Path]] = defaultdict(list)
    for root in roots:
        for path, st in _walk(root):
            if st.st_size >= min_bytes and st.st_nlink == 1:
                by_size[st.st_size].append(path)
    groups, reclaim = 0, 0
    for size, paths in by_size.items():
        if len(paths) < 2:
            continue
        by_hash: dict[bytes, list[Path]] = defaultdict(list)
        for p in paths:
            h = hashlib.blake2b(digest_size=16)
            with open(p, "rb") as f:
                while chunk := f.read(1 << 22):
                    h.update(chunk)
            by_hash[h.digest()].append(p)
        for same in by_hash.values():
            if len(same) > 1:
                groups += 1
                reclaim += size * (len({_first_extent(p) for p in same}) - 1)
    return {"groups": groups, "reclaimable_bytes": reclaim,
            "command": "duperemove -dr --hashfile=/var/tmp/duperemove.hash " + " ".join(map(str, roots))}


def _first_extent(path: Path) -> str:
    """The physical start of `path`'s first extent (equal for files sharing it), or the path where FIEMAP can't say."""
    out = subprocess.run(["filefrag", "-v", str(path)], capture_output=True, text=True).stdout.splitlines()
    for line in out:
        cols = line.split()
        if cols and cols[0] == "0:":
            return cols[3]
    return str(path)


def report(json_path: Path | None = None, dupe_roots: list[Path] | None = None, out=sys.stdout) -> dict:
    refs = References.gather()
    rep = {"tmp": tmp_report(refs), "cache": cache_report(refs, sorted(refs.roots)), "products": product_report(refs)}
    if dupe_roots:
        rep["dupes"] = dupes(dupe_roots)
    g = 2**30
    now = time.time()
    print("data/tmp by line (GiB: total, in entries nothing keeps; entries, of them kept):", file=out)
    for r in rep["tmp"]["lines"][:40]:
        print(f"  {r['bytes'] / g:8.1f} {r['free_bytes'] / g:7.1f}  {r['line']} ({r['entries']}, {r['held']})", file=out)
    free = rep["tmp"]["free"]
    print(f"data/tmp entries nothing keeps ({len(free)}, {sum(r['bytes'] for r in free) / g:.1f} GiB; the largest, "
          "with days since their last change; `gc PATH...` checks and deletes the ones named):", file=out)
    for r in free[:40]:
        recent = "  (changed < 12 h: gc keeps it)" if now - r["newest"] < RECENT_H * 3600 else ""
        print(f"  {r['bytes'] / g:8.1f}  {(now - r['newest']) / 86400:5.1f}d  {r['path']}{recent}", file=out)
    print("the largest data/tmp entries something keeps, and what:", file=out)
    for r in rep["tmp"]["kept"][:30]:
        why = ", ".join(r["held"][:6]) + (f", +{len(r['held']) - 6}" if len(r["held"]) > 6 else "")
        print(f"  {r['bytes'] / g:8.1f}  {(now - r['newest']) / 86400:5.1f}d  {r['path']}: {why}", file=out)
    print("data/cache stores:", file=out)
    for r in sorted(rep["cache"], key=lambda r: -r["bytes"]):
        held = ",".join(r.get("held") or [])
        print(f"  {r['bytes'] / g:8.1f}  {r['store']}: {r['status']}{' [' + held + ']' if held else ''}", file=out)
    print("products nothing references (garbage unless a person knows otherwise):", file=out)
    for r in sorted(rep["products"], key=lambda r: -r["bytes"]):
        if not r["held"] and r["bytes"] > 1 << 20:
            print(f"  {r['bytes'] / g:8.1f}  {r['path']}", file=out)
    if dupe_roots:
        d = rep["dupes"]
        print(f"duplicates: {d['groups']} groups, {d['reclaimable_bytes'] / g:.1f} GiB reclaimable by `{d['command']}`",
              file=out)
    if json_path:
        Path(json_path).write_text(json.dumps(rep, indent=1, default=str))
    return rep


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m casmi.disk", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("clone", help="copy a file or tree sharing its extents (fails where the filesystem can't)")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--keep-times", action="store_true", help="keep modification times (and so cache generations)")
    p = sub.add_parser("report", help="sizes and references of data/tmp, data/cache and the products")
    p.add_argument("--json", type=Path, help="also write the report here")
    p.add_argument("--dupes", type=Path, nargs="*", default=[], help="measure identical content across these trees")
    p = sub.add_parser("gc", help="delete the named files or trees under data/ that nothing keeps")
    p.add_argument("targets", nargs="+", help="data paths (data/tmp/<entry>, a store, a product, a file in one)")
    p.add_argument("--do", action="store_true", help="delete (otherwise say what would go and what keeps the rest)")
    args = parser.parse_args(argv)
    if args.command == "clone":
        clone(args.src, args.dst, keep_times=args.keep_times)
    elif args.command == "report":
        report(args.json, args.dupes)
    else:
        gc(args.targets, args.do)


if __name__ == "__main__":
    main()
