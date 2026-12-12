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

DATA = (Path(__file__).resolve().parents[3] / "data").resolve()
REPO = DATA.parent
TMP = DATA / "tmp"
LOG = TMP / "disk_gc" / "log.jsonl"
KEEP = ".keep"
RECENT_H = 12.0
TEXT = {".md", ".json", ".csv", ".tsv", ".txt", ".log", ".py", ".sh", ".yaml", ".yml", ".toml", ".jsonl", ".html",
        ".svg", ".png", ".err", ".out"}
SCRIPT = {".sh", ".py", ".json", ".yaml", ".yml", ".toml", ".txt", ".cfg"}
TERMINAL = {"succeeded", "failed", "cancelled"}
RETRY = {"failed", "lost"}
DIGEST = re.compile(r"^(.*?)_?([0-9a-f]{12})$")
DATED = re.compile(r"[_-]20\d{6}.*$")
_SEG = r"[A-Za-z0-9_.+@=-]+"
_DATA_PATH = re.compile(rf"(?<![A-Za-z0-9_.-])data/{_SEG}(?:/{_SEG})*")
_TMP_PATH = re.compile(rf"(?<![A-Za-z0-9_./-])tmp/{_SEG}(?:/{_SEG})*")
_TOKEN = re.compile(r"[A-Za-z0-9_.+-]+")
MLQ_DB = Path.home() / ".local" / "state" / "mlqueue" / "mlqueue.db"
COMPILE_CACHE = re.compile(r"(torch)?inductor(_.*)?|triton(_cache)?|numba(_cache)?")
RETRYABLE_DAYS = 3.0
_CUT = set("<*{$[(%")


def clone(src: Path | str, dst: Path | str, *, keep_times: bool = False, fallback: bool = False) -> None:
    src, dst = Path(src), Path(dst)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    preserve = "--preserve=mode,timestamps,links" if keep_times else "--preserve=mode,links"
    tree = ["-R", "-H"] if src.is_dir() else []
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
    path = Path(path)
    path.mkdir(parents=parents)
    subprocess.run(["chattr", "+m", str(path)], capture_output=True)
    return path


class CloneError(subprocess.CalledProcessError):
    def __str__(self) -> str:
        return f"{super().__str__()}: {(self.stderr or '').strip()}"


def data_paths(text: str, partial: bool = False) -> set[str]:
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
                continue
            out.add(path + "*" if cut else path)
    return out


def _entry(rel: str) -> str | None:
    parts = rel.split("/")
    return parts[2] if len(parts) > 2 and parts[1] == "tmp" else None


def checkouts() -> list[Path]:
    out = subprocess.run(["git", "-C", str(REPO), "worktree", "list", "--porcelain"], capture_output=True, text=True,
                         check=True).stdout
    return [Path(line.split(" ", 1)[1]) for line in out.splitlines() if line.startswith("worktree ")]


def live_jobs() -> list[dict]:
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
    by_id.pop(int(os.environ.get("MLQ_JOB_ID") or -1), None)
    return list(by_id.values())


def _job_root(job: dict) -> Path | None:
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
    path = posixpath.normpath(str(path))
    if path == str(DATA):
        return "data"
    return "data/" + path[len(str(DATA)) + 1:] if path.startswith(str(DATA) + "/") else None


CODE_DIRS = ("src", "scripts", "configs", "tests")


def _is_code(path: Path) -> bool:
    if not path.is_relative_to(REPO):
        return False
    parts = path.relative_to(REPO).parts
    if parts[:1] == (".worktrees",):
        parts = parts[2:]
    if parts[:1] == (".snap",):
        parts = parts[2:]
    return parts[:1] != () and parts[0] in CODE_DIRS


def _entry_names() -> set[str]:
    with contextlib.suppress(OSError):
        return {e.name for e in TMP.iterdir() if DATED.search(e.name) or len(e.name) >= 8}
    return set()


_OUTPUT = re.compile(r"(?:\d?>>?|&>|\btee(?:\s+-a)?)\s*['\"]?([^\s'\";|&)]+)")


def _text_refs(text: str, bases: list[Path], names: set[str], depth: int = 3, budget: int = 400,
               before: float | None = None) -> set[str]:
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
    env = job.get("env")
    if isinstance(env, str):
        with contextlib.suppress(ValueError):
            env = json.loads(env)
    env = " ".join(f"{k}={v}" for k, v in env.items()) if isinstance(env, dict) else str(env or "")
    text = " ".join(map(str, (job.get("args"), job.get("cwd"), job.get("context"), env)))
    started = job.get("started_at")
    before = started / 1000 if isinstance(started, int | float) else None
    return _text_refs(text, [Path(job.get("cwd") or "/")], _entry_names() if names is None else names, before=before)


def _ancestors() -> set[int]:
    out, pid = set(), os.getpid()
    while pid > 1 and pid not in out:
        out.add(pid)
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    return out


def open_paths(names: set[str] | None = None) -> set[str]:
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


NOTES = {".md"} | SCRIPT


def _kept_by(path: str, own: str | None, link: bool = False) -> bool:
    return path.count("/") >= (3 if _entry(path) and not link else 2) and not (own and _entry(path) == own)


def _cited_and_linked(roots: list[Path]) -> tuple[set[str], set[str]]:
    cited: set[str] = set()
    linked: set[str] = set()

    def cite(f: Path, own: str | None) -> None:
        with contextlib.suppress(OSError):
            if f.is_file() and f.stat().st_size <= (4 << 20 if f.suffix == ".md" else 1 << 20):
                cited.update(p for p in data_paths(f.read_text(errors="ignore")) if _kept_by(p, own))

    for root in roots:
        for f in [root / "AGENTS.md", root / "src/casmi/core/cited.txt", *root.glob("results/*.md")]:
            cite(f, None)
    for alias in (DATA / "cache").glob("*/*"):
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
                        if digest in seen:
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
        return (name in self.literals or name in self.segments
                or templates and any(t.fullmatch(name) for t in self.templates))

    def names_path(self, rel: str) -> bool:
        return (rel.removeprefix("data/") in self.segments or any(p == rel or p.startswith(rel + "/") for p in self.paths)
                or any(_partial_holds(p, rel) for p in self.paths if p.endswith("*"))
                or self.names(Path(rel).name, templates=_entry(rel) is None))


def _partial_holds(partial: str, rel: str) -> bool:
    stem = partial[:-1]
    return rel.startswith(stem) and len(stem.rsplit("/", 1)[-1]) >= 3


def _above(paths: set[str]) -> set[str]:
    return {"/".join(p.split("/")[:i]) for p in paths for i in range(1, p.count("/") + 1)}


@dataclass
class References:
    jobs: dict[str, set[int]]
    open: set[str]
    cited: set[str]
    links: set[str]
    code: Code
    roots: set[Path] = field(default_factory=set)
    retryable: set[int] = field(default_factory=set)

    def __post_init__(self):
        self._names = sorted(e.name for e in TMP.iterdir()) if TMP.is_dir() else []
        self.held_entries = self._entries()
        self._kept = self.cited | self.links
        self._kept_above = _above(self._kept)

    def _held(self, path: str) -> list[str]:
        if not path.endswith("*"):
            return [e] if (e := _entry(path)) else []
        parts = path[:-1].split("/")
        if len(parts) < 3 or parts[:2] != ["data", "tmp"]:
            return []
        if len(parts) > 3:
            return [parts[2]]
        return [n for n in self._names if n.startswith(parts[2])] if len(parts[2]) >= 4 else []

    def _entries(self) -> dict[str, set[str]]:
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
                out[e].add("code")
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
        return {r for r in reasons if r == "open" or (r.startswith("job ") and int(r[4:]) not in self.retryable)}

    def holders(self, rel: str, *, tree: bool) -> list[str]:
        why = set()
        for p, jobs in self.jobs.items():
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
    if path.is_symlink() or not path.is_dir() or not path.resolve().is_relative_to(TMP) or path == TMP / path.name:
        return False
    if COMPILE_CACHE.fullmatch(path.name):
        return True
    children = list(path.iterdir())
    return bool(children) and all(c.is_dir() and not c.is_symlink() and COMPILE_CACHE.fullmatch(c.name) for c in children)


def _parents(rel: str) -> list[str]:
    parts = rel.split("/")
    return ["/".join(parts[:i]) for i in range(2, len(parts))]


def _entries_of(root: Path):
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
    for e in _entries_of(root):
        with contextlib.suppress(OSError):
            if e.is_file(follow_symlinks=False):
                yield Path(e.path), e.stat(follow_symlinks=False)


def _size(root: Path) -> tuple[int, int]:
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


def _tmp_sizes() -> tuple[dict[str, list[int]], set[str]]:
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
    p = Path(arg).absolute()
    p = p.resolve() if p.name in {"", ".", ".."} else p.parent.resolve() / p.name
    rel = _rel(p)
    if rel is None or rel.count("/") < 2:
        raise ValueError(f"{arg}: not a data path below data/x (data/tmp/<entry>, data/e2s/<product>, ...)")
    if p == LOG.parent or p.is_relative_to(LOG.parent):
        raise ValueError(f"{arg}: gc's own log")
    if not (p.exists() or p.is_symlink()):
        raise FileNotFoundError(arg)
    return rel, p


def gc(targets: list[str | Path], do: bool = False, refs: References | None = None, out=sys.stdout) -> dict:
    import rdkit

    named = [_target(t) for t in targets]
    refs = References.gather() if refs is None else refs
    current = errors = families = None
    if any(rel.startswith("data/cache/") for rel, _ in named):
        current, errors = current_stores(sorted(refs.roots))
        current = _with_aliases(current)
        families = _families(current)
    if do:
        refs.refresh_live()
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
                except OSError as e:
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
    from concurrent.futures import ThreadPoolExecutor

    names, errors = set(), []
    with ThreadPoolExecutor(4) as pool:
        for found, errs in pool.map(_current_in, [r for r in roots if (r / "src" / "casmi").is_dir()]):
            names.update(found)
            errors += errs
    return names, errors


def _with_aliases(current: set[str]) -> set[str]:
    out = set(current)
    for version in (DATA / "cache").glob("rdkit-*"):
        for name in current:
            link = version / name
            with contextlib.suppress(OSError):
                if link.is_symlink():
                    out.add(link.resolve().name)
    return out


def _families(current: set[str]) -> dict[str, set[str]]:
    families = defaultdict(set)
    for n in current:
        if m := DIGEST.match(n):
            families[m.group(1)].add(n)
    return families


def _store_status(store: Path, current: set[str], families: dict[str, set[str]], errors: list[str], refs: References,
                  rdkit_version: str) -> str:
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
    parser = argparse.ArgumentParser(prog="python -m casmi.disk")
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
