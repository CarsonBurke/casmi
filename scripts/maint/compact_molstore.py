"""Compacts a shared molecule store (`casmi.molstore.mol_cache`) in place to its graph columns
(`molstore.STORED_GROUPS`), with its fragment and formula columns computed on read (`molstore.computed_record`).

    python scripts/maint/compact_molstore.py verify ROOT --out DIR [--workers 8]
    python scripts/maint/compact_molstore.py swap ROOT --out DIR [--workers 8]
    python scripts/maint/compact_molstore.py rollback ROOT --out DIR

verify: writes the hydrogens column (each atom's from `atom_feat`, which clips it at 4) to `hydrogens.bin.partial`
for the rows committed now, then checks every one of those rows' computed records against their stored ones:
every column, byte for byte, and each group's row length. The rows are immutable, so this runs without the
store's lock. Rows that differ go to `DIR/exceptions.parquet`; `DIR/verify.json` holds the tallies.

swap: under the store's lock, so appends wait and readers keep reading, verifies the rows appended since `verify`
the same way. Only with no exceptions, it then:
- writes `canary.json`, which `MolStore.check_canary` checks on a store's first computed record;
- moves `hydrogens.bin.partial` to `hydrogens.bin`;
- moves each computed column's file into `DIR/rollback/`, `frag_lo.bin` first, which switches the layout
  (`molstore.stored_groups`);
- leaves a directory at each moved path, so code from before this change fails to open or append to the store
  rather than read zeros.
A reader that mapped the old files keeps its view (the files live on, moved). Moving is free on one filesystem;
the old columns' space comes back when `DIR/rollback/` is deleted.

rollback: under the lock, appends the computed records of rows committed since the swap to the moved files, moves
them back (`frag_lo.bin` last, which switches the layout back), removes `canary.json` and leaves a directory at
`hydrogens.bin` (so a process that opened the compact store fails to append to it): the store as `GROUPS` holds it.
Its records are computed, so run it with the numpy and numba of the swap (`DIR/rollback/compacted.json`).

swap and rollback are reruns of themselves: one stopped part way (a crash, a kill) finishes on a second run, and
what it does is the layout's to say. Before the switch, a swap starts again (the rows appended meanwhile are
verified); after it, it finishes its renames; a rollback the same in reverse. Each step leaves the store readable:
the layout switches with one rename (`frag_lo.bin`), the columns it reads are whole on either side of it, and each
rename is an exchange with a directory (`_exchange`), so no column's path is ever free for old code to create.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import mmap
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import CSRCache, _fsync_dir, _imap_tasks, locked, write_durable
from casmi.molstore import (
    COLUMNS,
    COMPUTED,
    GROUPS,
    STORED_GROUPS,
    MolStore,
    _columns,
    _computed_arrays,
    computed_record,
    fill_computed,
    record_digest,
    stored_groups,
)

CHUNK = 4096  # rows a verify task checks
CANARY = 48  # rows `canary.json` names


def _hydrogens(root: Path, path: Path, rows: tuple[int, int]) -> None:
    """Appends the hydrogens column of rows [rows[0], rows[1]) to `path` (which holds the rows before them)."""
    cols = CSRCache(root, None, GROUPS).columns()
    a0, a1 = int(cols["atom_off"][rows[0]]), int(cols["atom_off"][rows[1]])
    if a0 and (not path.is_file() or path.stat().st_size < a0):
        raise SystemExit(f"{path} holds fewer than the {a0} atoms of the rows before row {rows[0]}: verify again")
    with open(path, "r+b" if path.exists() else "wb") as f:
        f.truncate(a0)
        f.seek(a0)
        step = 1 << 26
        for a in range(a0, a1, step):
            f.write(np.ascontiguousarray(cols["atom_feat"][a:min(a1, a + step), 2]).astype(np.int8).tobytes())
        f.flush()
        os.fsync(f.fileno())
        assert f.tell() == a1


_OPEN: dict = {}


def _verify(task: tuple[str, str, int, int]) -> dict:
    """Rows [r0, r1) of the store at `root`: each row whose computed record (from its stored graph columns, the
    hydrogens at `hpath` and its status) differs from its stored one in any column or row length. Computed as a
    reader computes it (`molstore.fill_computed`); a chunk with a row whose counts differ is computed again a
    record at a time (`computed_record`), to name its rows."""
    root, hpath, r0, r1 = task
    key = (root, hpath)
    if key not in _OPEN or len(_OPEN[key][0]["status"]) < r1:
        cols = CSRCache(Path(root), None, GROUPS).columns()
        hyd = np.memmap(hpath, np.int8, "r", shape=(os.path.getsize(hpath),))
        assert len(hyd) >= int(cols["atom_off"][r1]), f"{hpath} is shorter than the rows it is to verify"
        fds = {name: os.open(Path(root) / f"{name}.bin", os.O_RDONLY) for name in COLUMNS}
        _OPEN[key] = (cols, hyd, fds)
    cols, hyd, fds = _OPEN[key]
    ao, bo, fo, uo = (cols[g] for g in ("atom_off", "bond_off", "frag_off", "formula_off"))
    rows = np.arange(r0, r1, dtype=np.int64)
    lengths = {g: np.diff(np.asarray(cols[g][r0:r1 + 1])) for g in GROUPS if g is not None}
    values = _computed_arrays(int(lengths["frag_off"].sum()), int(lengths["formula_off"].sum()))
    compared = COMPUTED  # the graph columns and status are the stored ones
    try:
        fill_computed(cols | {"hydrogens": hyd}, rows, values, np.r_[0, np.cumsum(lengths["frag_off"])[:-1]],
                      np.r_[0, np.cumsum(lengths["formula_off"])[:-1]], root)
    except ValueError:  # a row's counts differ: which, a record at a time
        recs = []
        for i in range(r0, r1):
            a, b = slice(ao[i], ao[i + 1]), slice(bo[i], bo[i + 1])
            recs.append(computed_record(cols["atom_feat"][a], cols["bonds"][b], cols["bond_feat"][b], hyd[a],
                                        cols["status"][i]))
        values, lengths = _columns(recs)
        compared = list(COLUMNS)
    group_of = {name: g for g, names in GROUPS.items() for name in names}
    bad, why = set(), {}
    for g, n in lengths.items():
        stored = np.diff(np.asarray(cols[g][r0:r1 + 1]))
        for j in np.flatnonzero(stored != n):
            bad.add(r0 + int(j))
            why.setdefault(r0 + int(j), []).append(g)
    if not bad:  # every row's lengths agree: compare each column of the chunk whole, then row by row where it differs
        for name in compared:
            dtype, g = COLUMNS[name][0], group_of[name]
            lo, hi = (r0, r1) if g is None else (int(cols[g][r0]), int(cols[g][r1]))
            stored = np.asarray(cols[name][lo:hi])
            if stored.tobytes() != np.ascontiguousarray(values[name], dtype).tobytes():
                off = None if g is None else np.r_[0, np.cumsum(lengths[g])]
                for j in range(r1 - r0):
                    s = slice(j, j + 1) if g is None else slice(off[j], off[j + 1])
                    st = stored[s] if g is None else stored[off[j]:off[j + 1]]
                    if st.tobytes() != np.ascontiguousarray(values[name][s], dtype).tobytes():
                        bad.add(r0 + j)
                        why.setdefault(r0 + j, []).append(name)
    # the chunk's pages: out of this process, then out of the page cache (other readers' pages are read again)
    for name, (dtype, shape) in COLUMNS.items():
        g = group_of[name]
        lo, hi = (r0, r1) if g is None else (int(cols[g][r0]), int(cols[g][r1]))
        width = np.dtype(dtype).itemsize * int(np.prod(shape, dtype=np.int64))
        os.posix_fadvise(fds[name], lo * width, (hi - lo) * width, os.POSIX_FADV_DONTNEED)
    for m in (*(cols[n] for n in COLUMNS), hyd):
        mapped = getattr(m, "_mmap", None)
        if mapped is not None:
            mapped.madvise(mmap.MADV_DONTNEED)
    return {"rows": r1 - r0, "fragments": int(lengths["frag_off"].sum()), "bad": sorted(bad),
            "why": {str(k): v for k, v in why.items()}}


def verify_rows(root: Path, hpath: Path, r0: int, r1: int, workers: int, log) -> tuple[dict, list[dict]]:
    tasks = [(str(root), str(hpath), a, min(r1, a + CHUNK)) for a in range(r0, r1, CHUNK)]
    t0, done, frags, bad = time.monotonic(), 0, 0, []
    for k, res in enumerate(_imap_tasks(_verify, tasks, workers, "verify")):
        done, frags = done + res["rows"], frags + res["fragments"]
        bad += [{"row": r, "differs": ",".join(res["why"][str(r)])} for r in res["bad"]]
        if k % 256 == 0:
            log({"verified": done, "of": r1 - r0, "exceptions": len(bad), "seconds": round(time.monotonic() - t0)})
    return {"rows": [r0, r1], "verified": done, "fragments": frags, "exceptions": len(bad),
            "seconds": round(time.monotonic() - t0, 1)}, bad


def _write_exceptions(out: Path, bad: list[dict]) -> None:
    pl.DataFrame(bad, schema={"row": pl.Int64, "differs": pl.String}).write_parquet(out / "exceptions.parquet")


def verify(root: Path, out: Path, workers: int, log=print) -> dict:
    """`verify` above: the rows committed now. Returns the tallies (also `out/verify.json`)."""
    assert stored_groups(root) is GROUPS, f"{root} is compact already"
    out.mkdir(parents=True, exist_ok=True)
    (out / "verify.json").unlink(missing_ok=True)  # a swap only ever follows a verify that finished
    n = len(CSRCache(root, None, GROUPS))
    hpath = root / "hydrogens.bin.partial"
    if hpath.is_dir():  # as in `swap`
        hpath.rmdir()
    t0 = time.monotonic()
    _hydrogens(root, hpath, (0, n))
    log({"hydrogens": n, "seconds": round(time.monotonic() - t0, 1)})
    tally, bad = verify_rows(root, hpath, 0, n, workers, log)
    _write_exceptions(out, bad)
    tally |= {"store": str(root), "generation": CSRCache(root, None, GROUPS).generation(),
              "hydrogens_bytes": hpath.stat().st_size, "total_seconds": round(time.monotonic() - t0, 1)}
    write_durable(json.dumps(tally, indent=1) + "\n", out / "verify.json")
    return tally


def _versions() -> dict:
    """What computes the records (`molstore.computed_record`): the canary is checked against it."""
    return {m: importlib.metadata.version(m) for m in ("numpy", "numba")}


_LIBC = ctypes.CDLL(None, use_errno=True)


def _exchange(a: Path, b: Path) -> None:
    """Swaps the entries at `a` and `b` in one step (renameat2 RENAME_EXCHANGE): a file and a directory trade
    places with neither path ever empty."""
    if _LIBC.renameat2(-100, os.fsencode(a), -100, os.fsencode(b), 2) != 0:  # AT_FDCWD, RENAME_EXCHANGE
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(a), None, str(b))


def _move_leaving_directory(src: Path, dst: Path) -> None:
    """Moves the file at `src` to `dst` (absent, or a directory), leaving a directory at `src`; a rerun after a stop
    anywhere in it finishes it."""
    if src.is_file():
        if dst.is_file():
            raise SystemExit(f"{src.name} is at both {src.parent} and {dst.parent}: one of them is not this store's")
        dst.mkdir(exist_ok=True)
        _exchange(src, dst)
    src.mkdir(exist_ok=True)


def _discard_hydrogens(root: Path) -> None:
    """Leaves a directory at `hydrogens.bin` (removing the file there): a process holding the compact layout fails to
    append to the store rather than corrupt it."""
    gone, path = root / ".hydrogens.bin.gone", root / "hydrogens.bin"
    if gone.is_file():
        gone.unlink()
    _move_leaving_directory(path, gone)
    if gone.is_file():
        gone.unlink()
    if gone.is_dir():
        gone.rmdir()


def _finish_swap(root: Path, rollback: Path) -> None:
    """The renames of `swap`, from wherever a stopped one left them: each moved column has a directory in its place."""
    for name in ["frag_lo", *(c for c in COMPUTED if c != "frag_lo")]:  # frag_lo first: the layout switches with it
        _move_leaving_directory(root / f"{name}.bin", rollback / f"{name}.bin")
    _fsync_dir(root)
    _fsync_dir(rollback)
    assert stored_groups(root) is STORED_GROUPS
    MolStore(CSRCache(root, None, STORED_GROUPS)).check_canary()


def swap(root: Path, out: Path, workers: int, log=print) -> dict:
    """`swap` above. Returns its tallies (also `out/swap.json`); refuses with exceptions, its own or `verify`'s."""
    done = json.loads((out / "verify.json").read_text())
    if done["exceptions"]:
        raise SystemExit(f"{done['exceptions']} rows differ (exceptions.parquet): not swapped")
    rollback = out / "rollback"
    with locked(root / "lock"):
        if stored_groups(root) is STORED_GROUPS:  # past the switch: a stopped swap's renames to finish, if any
            if not (rollback / "compacted.json").is_file():
                raise SystemExit(f"{root} is compact already, and not by a swap to {out}")
            meta = json.loads((rollback / "compacted.json").read_text())
            _finish_swap(root, rollback)
            log({"finished": "a stopped swap", "rows_at_swap": meta["rows_at_swap"]})
            tally = {"rows_at_swap": meta["rows_at_swap"], "finished": True}
            write_durable(json.dumps(tally, indent=1) + "\n", out / "swap.json")
            return tally
        cache = CSRCache(root, None, GROUPS)
        if cache.generation() != done["generation"]:
            raise SystemExit("the store's generation moved since verify: its rows are not the verified ones")
        n0, n = done["rows"][1], len(cache)
        hpath = root / "hydrogens.bin.partial"
        if hpath.is_dir():  # a tombstone, exchanged into its place by a swap stopped before its rmdir
            hpath.rmdir()
        if (root / "hydrogens.bin").is_file():  # a stopped swap's, or a stopped rollback's: unread before the switch
            if hpath.is_file():
                _discard_hydrogens(root)  # a verify since wrote its own
            else:
                (root / "hydrogens.bin").replace(hpath)  # its verified rows' bytes; those after are written again
        atoms = int(cache.columns()["atom_off"][n0])  # one byte per atom of the verified rows
        if done.get("hydrogens_bytes", atoms) != atoms or not hpath.is_file() or hpath.stat().st_size < atoms:
            raise SystemExit(f"{hpath} is not the file verify wrote: verify again")
        _hydrogens(root, hpath, (n0, n))
        tally, bad = verify_rows(root, hpath, n0, n, workers, log)
        if bad:
            _write_exceptions(out, bad)
            raise SystemExit(f"{len(bad)} rows appended since verify differ (exceptions.parquet): not swapped")
        store = MolStore(cache)
        status = np.asarray(store.status)
        usable = np.flatnonzero(status != 2)
        picks = usable[np.linspace(0, len(usable) - 1, CANARY).astype(np.int64)]
        widest = usable[np.argsort(np.diff(store.frag_off)[usable])[-4:]]
        rows = sorted(set(picks.tolist()) | set(widest.tolist()) | set(np.flatnonzero(status == 1)[:4].tolist()))
        canary = {"records": {str(r): record_digest(store.record(r)) for r in rows}, "rows_at_swap": n}
        write_durable(json.dumps(canary, indent=1) + "\n", root / "canary.json")
        if any((rollback / f"{c}.bin").is_file() for c in COMPUTED):
            raise SystemExit(f"{rollback} holds the columns of another swap: roll it back, or delete them")
        rollback.mkdir(parents=True, exist_ok=True)  # a rolled-back swap's, or a stopped one's from before its switch
        write_durable(json.dumps({"store": str(root), "rows_at_swap": n, "generation": cache.generation(),
                                  "versions": _versions()}) + "\n", rollback / "compacted.json")
        _fsync_dir(rollback.parent)
        if (root / "hydrogens.bin").is_dir():  # a rolled-back store's tombstone
            _exchange(hpath, root / "hydrogens.bin")
            hpath.rmdir()
        else:
            os.replace(hpath, root / "hydrogens.bin")  # unread until frag_lo.bin moves
        _fsync_dir(root)
        _finish_swap(root, rollback)
    tally |= {"rows_at_swap": n, "canary_rows": len(rows)}
    write_durable(json.dumps(tally, indent=1) + "\n", out / "swap.json")
    return tally


def rollback(root: Path, out: Path, log=print) -> dict:
    """`rollback` above."""
    moved = out / "rollback"
    meta = json.loads((moved / "compacted.json").read_text())
    if meta.get("versions", _versions()) != _versions():
        raise SystemExit(f"the swap computed records with {meta['versions']}, this is {_versions()}: roll back with those")
    with locked(root / "lock"):
        if stored_groups(root) is GROUPS:  # a stopped rollback, past its layout switch: finish it
            assert not any((moved / f"{c}.bin").is_file() for c in COMPUTED), f"{moved} still holds columns"
            n = n0 = len(CSRCache(root, None, GROUPS))
        else:
            cache = CSRCache(root, None, STORED_GROUPS)
            store, n0, n = MolStore(cache), meta["rows_at_swap"], len(cache)
        group_of = {name: g for g, names in GROUPS.items() for name in names}

        def where(name: str) -> Path:  # a stopped rollback may have moved some back
            return root / f"{name}.bin" if (root / f"{name}.bin").is_file() else moved / f"{name}.bin"

        if n > n0:  # the rows appended since the swap, computed, onto the moved files
            with ExitStack() as stack:
                files = {name: stack.enter_context(open(where(name), "r+b")) for name in COMPUTED}
                for name, f in files.items():
                    dtype, shape = COLUMNS[name]
                    width = np.dtype(dtype).itemsize * int(np.prod(shape, dtype=np.int64))
                    f.truncate(int(getattr(store, group_of[name])[n0]) * width)
                    f.seek(0, os.SEEK_END)
                for values, _ in store.records(np.arange(n0, n), threads=1):
                    for name, f in files.items():
                        f.write(np.ascontiguousarray(values[name], COLUMNS[name][0]).tobytes())
                for f in files.values():
                    f.flush()
                    os.fsync(f.fileno())
        for name in [*(c for c in COMPUTED if c != "frag_lo"), "frag_lo"]:  # frag_lo last: the layout switches with it
            src, dst = moved / f"{name}.bin", root / f"{name}.bin"
            if src.is_file():
                if dst.is_dir():
                    _exchange(src, dst)
                else:
                    assert not dst.exists(), f"{dst} is a file and so is {src}"
                    os.replace(src, dst)
            if src.is_dir():
                src.rmdir()
        _fsync_dir(root)
        assert stored_groups(root) is GROUPS
        _discard_hydrogens(root)
        (root / "canary.json").unlink(missing_ok=True)
        _fsync_dir(root)
    log({"rolled_back": str(root), "rows": n, "recomputed": n - n0})
    return {"rows": n, "recomputed": n - n0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["verify", "swap", "rollback"])
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    def log(x):
        print(json.dumps(x), flush=True)

    if args.step == "verify":
        log(verify(args.root, args.out, args.workers, log))
    elif args.step == "swap":
        log(swap(args.root, args.out, args.workers, log))
    else:
        log(rollback(args.root, args.out, log))


if __name__ == "__main__":
    sys.exit(main())
