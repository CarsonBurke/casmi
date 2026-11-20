"""Rewrite existing runs' tb/ dirs with `casmi.tb.flat_tag`'s tags, so they match what the trainers write now.

    PYTHONPATH=src python scripts/tb_flatten.py stage runs [--skip RUN ...]   # each tb/ -> a verified sibling tb.new/
    PYTHONPATH=src python scripts/tb_flatten.py swap runs                      # tb/ -> tb.orig/, tb.new/ -> tb/
    PYTHONPATH=src python scripts/tb_flatten.py clean runs                     # delete the tb.orig/ dirs

A run with JSONL logs and a ktrain or omni board is rebuilt from them (`casmi.e2s.ktrain.Board`, `OmniBoard` for an
omni run, which reads its config's `ladder`); any other tb/ has its event files rewritten (`casmi.tb.rewrite`). Either
way tb.new/ is verified against tb/ before it can be swapped in: every new series is exactly one old series renamed
by `flat_tag`, point for point (steps and values, and wall times when rewritten), and every old series is either in it
or dropped, each drop listed. `stage` prints one JSON line per run and writes tb.new/VERIFIED only when it passes;
`swap` moves only verified dirs. Skip runs still being written: a live run's tb/ changes under the rewrite.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from casmi.tb import flat_tag, is_events, rewrite

NEW, VERIFIED = "tb.new", "VERIFIED"


def tb_dirs(root: Path) -> list[Path]:
    """Every tb/ under `root`, following symlinks (`find -L`), each once."""
    found, seen = [], set()
    for d, subdirs, _ in os.walk(root, followlinks=True):
        if Path(d).name == "tb" and (real := os.path.realpath(d)) not in seen:
            seen.add(real)
            found.append(Path(d))
            subdirs.clear()
    return sorted(found)


def series(tb: Path) -> tuple[dict[str, list[tuple[int, float, bytes]]], int]:
    """Each tag's points as (step, wall time, value bytes) in file order, and the count of non-summary events."""
    from tensorboard.backend.event_processing.event_file_loader import EventFileLoader

    out, other = defaultdict(list), 0
    for path in sorted(p for p in tb.iterdir() if is_events(p)):
        for event in EventFileLoader(str(path)).Load():
            if not event.HasField("summary"):
                other += 1
            for value in event.summary.value:
                out[value.tag].append((event.step, event.wall_time, value.tensor.SerializeToString()))
    return out, other


def fingerprint(tb: Path) -> list:
    """What `stage` read: tb/'s files and the run's JSONL logs, by name, size and mtime. `swap` refuses a run whose
    fingerprint has changed since (it was written to)."""
    paths = [*sorted(tb.iterdir()), *(tb.parent / name for name in ("log.jsonl", "reads.jsonl"))]
    return [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in paths if p.exists()]


def board(run: Path):
    if json.loads((run / "config.json").read_text()).get("ladder") is not None:
        from casmi.omni.train import OmniBoard

        return OmniBoard
    from casmi.e2s.ktrain import Board

    return Board


def stage(tb: Path) -> dict:
    try:
        return _stage(tb)
    except Exception as e:  # noqa: BLE001  (reported, and the dir stays unverified)
        return {"tb": str(tb), "problems": [f"{type(e).__name__}: {e}"]}


def _stage(tb: Path) -> dict:
    run, new = tb.parent, tb.parent / NEW
    shutil.rmtree(new, ignore_errors=True)
    before = fingerprint(tb)
    rebuilt = (run / "log.jsonl").exists() and (run / "config.json").exists()
    if rebuilt:
        board(run)(run, new).close()
    else:
        rewrite(tb, new)
    old, old_other = series(tb)
    got, got_other = series(new)
    by_new = defaultdict(list)
    for tag in old:
        if (flat := flat_tag(tag)) is not None:
            by_new[flat].append(tag)
    problems = []
    for flat, points in got.items():
        sources = by_new.get(flat, [])
        if len(sources) != 1:
            problems.append(f"{flat}: from {sources}")
            continue
        want = old[sources[0]]
        same = (len(want) == len(points) and [(s, v) for s, _, v in want] == [(s, v) for s, _, v in points]
                and (rebuilt or [w for _, w, _ in want] == [w for _, w, _ in points]))
        if not same:
            problems.append(f"{flat}: {len(points)} points differ from {sources[0]}'s {len(want)}")
    dropped = sorted(t for t in old if flat_tag(t) not in got)
    missing = [t for t in dropped if flat_tag(t) is not None]
    if rebuilt:  # read_scalars leaves out the read fields val/ or another read field already carries
        from casmi.e2s.ktrain import READ_RESTATED, READ_TAGS

        restated = tuple(f"read/{path}/" for path in READ_RESTATED)
        missing = [t for t in missing if t.removeprefix("read/") not in READ_TAGS and not f"{t}/".startswith(restated)]
    if missing:
        problems.append(f"lost {missing}")
    if not rebuilt and old_other != got_other:
        problems.append(f"{old_other} non-summary events became {got_other}")
    others = sorted(p.name for p in tb.iterdir() if not is_events(p))
    if rebuilt and others:
        problems.append(f"a rebuild leaves out {others}")
    if not rebuilt:
        if sorted(p.name for p in new.iterdir()) != sorted(p.name for p in tb.iterdir()):
            problems.append("file names differ")
        problems += [f"{name} differs" for name in others if (new / name).read_bytes() != (tb / name).read_bytes()]
    if fingerprint(tb) != before:
        problems.append("tb/ or the logs changed while staging")
    if not problems:
        (new / VERIFIED).write_text(json.dumps(before))
    return {"tb": str(tb), "how": "jsonl" if rebuilt else "rewrite", "tags_before": len(old), "tags_after": len(got),
            "points": sum(len(p) for p in got.values()), "dropped": dropped, "problems": problems}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("stage", "swap", "clean"))
    ap.add_argument("root", type=Path)
    ap.add_argument("--skip", type=Path, nargs="*", default=[], help="run dirs to leave alone (still being written)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    skip = {os.path.realpath(p) for p in args.skip}
    dirs = [tb for tb in tb_dirs(args.root) if os.path.realpath(tb.parent) not in skip]
    if args.action == "stage":
        with ProcessPoolExecutor(args.workers) as pool:
            for result in pool.map(stage, dirs):
                print(json.dumps(result), flush=True)
    elif args.action == "swap":
        for tb in dirs:
            new, real = tb.parent / NEW, tb.resolve()  # a symlinked tb/ is swapped where it points, the link kept
            orig = real.with_name(real.name + ".orig")
            if not (new / VERIFIED).exists() or orig.exists():
                continue
            if json.loads((new / VERIFIED).read_text()) != fingerprint(tb):
                print(f"NOT swapped {tb}: written to since it was staged; stage it again")
            else:
                (new / VERIFIED).unlink()
                real.rename(orig)
                shutil.move(new, real)
                print(f"swapped {tb}")
    else:
        for tb in dirs:
            real = tb.resolve()
            if (orig := real.with_name(real.name + ".orig")).exists():
                shutil.rmtree(orig)
                print(f"deleted {orig}")

if __name__ == "__main__":
    main()
