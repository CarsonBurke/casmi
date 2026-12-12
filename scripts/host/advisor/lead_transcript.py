#!/usr/bin/env -S python3 -I
"""Read an Antigravity (agy) lead's conversation from its on-disk store, newest last.

    scripts/host/advisor/lead_transcript.py                 # the lead: last 3 h of messages, replies, tool calls
    scripts/host/advisor/lead_transcript.py --hours 1 --full --results
    scripts/host/advisor/lead_transcript.py --list          # recent casmi conversations (the lead and its subagents)
    scripts/host/advisor/lead_transcript.py --db ID         # one conversation by ID prefix
    scripts/host/advisor/lead_transcript.py --status        # the lead's ID, last step age, last user message
    scripts/host/advisor/lead_transcript.py --status --gate 45   # the advisor's precheck: exit 0 = fire

Why: `cagents transcript` cannot read an agy terminal session ("does not know which conversation this terminal's
agent is in"), and the advisor has to judge the lead by what it did, not by its summaries. agy keeps each
conversation (the lead's and each subagent's) as a SQLite file of protobuf steps under
~/.gemini/antigravity-cli/conversations. The fields read here were mapped by decoding steps (no schema ships):

    step metadata 1.1           creation time, Unix s
    14  input       19.3.1      incoming text (the user, a cagents message, or a cagents notice: no sender field)
                    19.12.12    workspace URI
    15  model turn  20.1        reply prose; 20.3 thought summary; 20.7.{2,3} tool calls (name, JSON arguments)
    132 tool run    140.1       argument key/values; 140.2.1 result text
    23  compaction  30.5        the summary; 30.20.{4.2,5.1} subagent titles and conversation IDs

The lead is the most recently written casmi conversation with at least two inputs; subagents get none. Incoming text
is tagged ADVISOR when it carries the advisor's `[advisor` marker, CAGENTS when it is a cagents message or notice,
and USER otherwise. Read-only (mode=ro). Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

STORE = Path.home() / ".gemini/antigravity-cli/conversations"
WORKSPACE = ("file://" + str(Path(__file__).resolve().parents[3])).encode()
INPUT, TURN, TOOL, COMPACT = 14, 15, 132, 23


def varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def fields(b: bytes) -> list[tuple[int, int | bytes]]:
    """One message level as (field, value). Raises ValueError on bytes that are not a message."""
    out, i = [], 0
    try:
        while i < len(b):
            key, i = varint(b, i)
            field, wire = key >> 3, key & 7
            if field == 0:
                raise ValueError("field 0")
            if wire == 0:
                v, i = varint(b, i)
            elif wire == 1:
                v, i = b[i : i + 8], i + 8
            elif wire == 5:
                v, i = b[i : i + 4], i + 4
            elif wire == 2:
                n, i = varint(b, i)
                v, i = b[i : i + n], i + n
            else:
                raise ValueError(f"wire type {wire}")
            if i > len(b):
                raise ValueError("truncated")
            out.append((field, v))
    except IndexError as e:
        raise ValueError("truncated") from e
    return out


def get(b: bytes | None, *path: int) -> list[bytes | int]:
    """Every value at a field path; repeated fields fan out."""
    level: list[bytes | int] = [b] if b else []
    for f in path:
        nxt: list[bytes | int] = []
        for msg in level:
            if isinstance(msg, bytes):
                try:
                    nxt += [v for field, v in fields(msg) if field == f]
                except ValueError:
                    pass
        level = nxt
    return level


def text(b: bytes | None, *path: int) -> str:
    return next((v.decode("utf-8", "replace") for v in get(b, *path) if isinstance(v, bytes)), "")


def created(meta: bytes | None) -> int | None:
    return next((v for v in get(meta, 1, 1) if isinstance(v, int)), None)


def connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)


def written(db: Path) -> float:
    wal = db.with_name(db.name + "-wal")
    return max(db.stat().st_mtime, wal.stat().st_mtime if wal.exists() else 0)


def survey(hours: float) -> list[dict]:
    """casmi conversations with a step in the window, newest first. agy touches the WAL of every conversation it
    holds open, so file times only prefilter; the last step's own creation time decides."""
    cutoff = time.time() - hours * 3600
    rows = []
    for db in STORE.glob("*.db"):
        if written(db) < cutoff:
            continue
        try:
            with connect(db) as c:
                last = c.execute("select metadata from steps order by idx desc limit 1").fetchone()
                when = created(last[0]) if last else None
                if when is None or when < cutoff:
                    continue
                counts = dict(c.execute("select step_type, count(*) from steps group by 1").fetchall())
                blobs = [r[0] for r in c.execute("select step_payload from steps order by idx limit 3")]
                blobs += [r[0] for r in c.execute(
                    "select step_payload from steps where step_type=? order by idx desc limit 1", (INPUT,))]
        except sqlite3.Error:
            continue
        if not any(b and WORKSPACE in b for b in blobs):
            continue
        rows.append({"id": db.stem, "path": db, "mtime": when, "steps": sum(counts.values()),
                     "inputs": counts.get(INPUT, 0), "compactions": counts.get(COMPACT, 0)})
    return sorted(rows, key=lambda r: r["mtime"], reverse=True)


def lead(found: list[dict]) -> dict | None:
    return next((r for r in found if r["inputs"] >= 2), None)


def sender(msg: str) -> str:
    head = msg[:200]
    if "[advisor" in head:
        return "ADVISOR"
    if head.lstrip().startswith("[cagents") or head.startswith("cagents was updated"):
        return "CAGENTS"
    return "USER"


def clip(s: str, n: int, full: bool) -> str:
    s = s.strip()
    return s if full or len(s) <= n else s[:n] + f" […{len(s) - n} chars]"


def tool_call(name: str, raw: str, full: bool) -> str:
    try:
        args = json.loads(raw)
    except ValueError:
        return f"{name}: {clip(' '.join(raw.split()), 300, full)}"
    summary = args.pop("toolSummary", "")
    key = next((k for k in ("CommandLine", "Prompt", "Message", "AbsolutePath", "TargetFile", "Query") if k in args),
               None)
    detail = str(args[key]) if key else json.dumps(args)
    if not full:
        detail = " ".join(detail.split())
    to = f" -> {args['Recipient']}" if "Recipient" in args else ""
    return f"{name}{to}" + (f" [{summary}]" if summary else "") + f": {clip(detail, 300, full)}"


def render(path: Path, hours: float, full: bool, results: bool, width: int) -> None:
    cutoff = time.time() - hours * 3600
    with connect(path) as c:
        rows = c.execute(
            "select idx, step_type, metadata, step_payload from steps where step_type in (?,?,?,?) order by idx",
            (INPUT, TURN, TOOL, COMPACT),
        ).fetchall()
    shown: Counter[str] = Counter()
    print(f"# agy conversation {path.stem}, last {hours:g} h (local times)")
    for idx, kind, meta, payload in rows:
        t = created(meta)
        if t is None or t < cutoff:
            continue
        stamp = datetime.fromtimestamp(t).strftime("%m-%d %H:%M")
        if kind == INPUT:
            msg = text(payload, 19, 3, 1) or text(payload, 19, 2)
            who = sender(msg)
            shown[who] += 1
            print(f"\n[{stamp}] >>> {who} (step {idx}):\n{clip(msg, 4000, full)}")
        elif kind == TURN:
            reply, thought = text(payload, 20, 1), text(payload, 20, 3)
            if reply:
                shown["LEAD"] += 1
                print(f"\n[{stamp}] LEAD (step {idx}):\n{clip(reply, width, full)}")
            elif thought and full:
                print(f"\n[{stamp}] (lead thought, step {idx}): {thought.strip()}")
            for call in get(payload, 20, 7):
                print(f"[{stamp}]   call {tool_call(text(call, 2), text(call, 3), full)}")
        elif kind == TOOL and results:
            out = text(payload, 140, 2, 1)
            if out:
                print(f"[{stamp}]   result (step {idx}): {clip(' '.join(out.split()), 400, full)}")
        elif kind == COMPACT:
            print(f"\n[{stamp}] ---- context compacted (step {idx}) ----")
            if full:
                print(text(payload, 30, 5))
    tally = ", ".join(f"{k} {v}" for k, v in sorted(shown.items()))
    print(f"\n# shown: {tally or 'nothing in the window'}")


def status(found: list[dict], gate: float | None) -> int:
    row = lead(found)
    if not row:
        print("lead: none (no casmi agy conversation with inputs written in the last 24 h)")
        return 1
    with connect(row["path"]) as c:
        last = c.execute("select metadata from steps order by idx desc limit 1").fetchone()
        inputs = c.execute(
            "select metadata, step_payload from steps where step_type=? order by idx desc limit 30", (INPUT,)
        ).fetchall()
    now = time.time()
    age = (now - (created(last[0]) or row["mtime"])) / 60
    user = next(((created(m), msg) for m, p in inputs if sender(msg := text(p, 19, 3, 1)) == "USER"), (None, ""))
    when = f"{(now - user[0]) / 60:.0f} min ago" if user[0] else "not among the last 30 inputs"
    print(f"lead: {row['id']}  last step {age:.0f} min ago  steps {row['steps']}  compactions {row['compactions']}\n"
          f"last USER message {when}: {' '.join(user[1].split())[:300]}")
    if gate is not None and user[0] and (now - user[0]) / 60 < gate:
        print(f"gate: the user wrote within {gate:g} min; the advisor skips this firing")
        return 3
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--list", action="store_true", help="list casmi conversations written in the window")
    ap.add_argument("--status", action="store_true", help="the lead's liveness and last user message")
    ap.add_argument("--gate", type=float, metavar="MIN",
                    help="with --status: exit 3 if the user wrote to the lead within MIN minutes (the precheck)")
    ap.add_argument("--db", help="conversation ID prefix (default: the lead)")
    ap.add_argument("--full", action="store_true", help="do not clip; also show thoughts and compaction summaries")
    ap.add_argument("--results", action="store_true", help="also show tool results, clipped")
    ap.add_argument("--width", type=int, default=1500, help="reply characters shown without --full")
    args = ap.parse_args()

    if args.list:
        for r in survey(args.hours):
            when = datetime.fromtimestamp(r["mtime"]).strftime("%m-%d %H:%M")
            print(f"{r['id']}  {when}  steps={r['steps']:<5} inputs={r['inputs']:<4} compactions={r['compactions']}")
        print("# the lead is the newest with inputs >= 2; subagents have none. The lead's latest compaction summary "
              "(--full) names its subagents and their conversation IDs.")
        return 0
    found = survey(max(args.hours, 24.0))
    if args.status:
        return status(found, args.gate)
    if args.db:
        match = list(STORE.glob(f"{args.db}*.db"))
        if len(match) != 1:
            print(f"--db {args.db}: {len(match)} matches", file=sys.stderr)
            return 2
        path = match[0]
    else:
        row = lead(found)
        if not row:
            print("no casmi agy conversation with inputs written in the last 24 h", file=sys.stderr)
            return 1
        path = row["path"]
    render(path, args.hours, args.full, args.results, args.width)
    return 0


if __name__ == "__main__":
    sys.exit(main())
