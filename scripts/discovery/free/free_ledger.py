"""Opt-in Writer issuance with a compact disposition ledger and independent replay.

Use issue --draw-root DIR --release NEW --native-sha256 ... --free-sha256 ...
on an authorized paired V5 tape. Verify with verify --draw-root DIR --release NEW
--sha256 ... using the issued resolution digest. The ordinary writer is unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import re
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from enum import IntEnum
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, receipt, usage
from casmi.compile_cache import grant
from scripts.discovery import free_resolve as r
from scripts.discovery import free_verification as audit
from scripts.discovery import resolve_fast
from scripts.discovery.issue_blind import check


class State(IntEnum):
    INVALID = 0  # No parsed molecule
    MISMATCH = 1  # Measured formula excluded every request, no key computed
    WARM_MISMATCH = 2  # Same exclusion, exact key already in the cache
    WARM_NEGATIVE = 3  # A cached empty key
    WARM_ONLY = 4  # Formula unnecessary unless this key opens a new slot
    WARM_MATCH = 5  # Accepted composition with cached key
    NEW_KEY = 6  # Computed key (possibly empty) after formula check


SCHEMA = {"ordinal": pl.UInt32, "state": pl.UInt8, "formula": pl.String, "key": pl.String}
FORMAT = "casmi.discovery.free-ledger.v1"
ANCHORS = {
    resolve_fast: "f183a9aac672bff8574322448c65c98a7a914fb868844fae7fc5873afa790c44",
    audit: "44ccf9c2973227f4c14be0cf61611a2e5568420cd7b5be7b6d01b136f903f71b",
    r: audit.RESOLVER,
}


def source():
    for module, sha in ANCHORS.items():
        audit.verify(Path(module.__file__), sha)
    return dict(
        ledger=receipt.file_digest(Path(__file__)),
        resolver=r.source(),
        modules={m.__name__: sha for m, sha in ANCHORS.items()},
    )


def axis(literals):
    """Lexical ordinals make replay independent of scheduling and decoder iteration order."""
    names = sorted(literals)
    digest = hashlib.sha256()
    for s in names:
        encoded = s.encode()
        digest.update(len(encoded).to_bytes(4, "little"))
        digest.update(encoded)
    return names, digest.hexdigest()


class Capture:
    """Observe the frozen resolver through its two call interfaces, without wrapping a worker."""

    def __init__(self, pool, store):
        self.pool = pool
        self.store = store
        self.projection = None
        self.futures = []

    def held(self, names):
        check(self.projection is None, "repeated key scan")
        self.projection = self.store.held(names)
        return self.projection

    def add(self, *args):
        return self.store.add(*args)

    def submit(self, fn, jobs):
        check(fn is r.describe, "unexpected chemistry worker")
        future = self.pool.submit(fn, jobs)
        # Keep references to the existing result dictionaries. The resolver already
        # waits on these futures, so collect() does no work in the submission loop.
        self.futures.append(future)
        return future

    def collect(self, targets, stats):
        held = {s: key.decode("ascii") for s, key in self.projection.iter_rows()}
        observed = {
            s: (State.WARM_ONLY if key else State.WARM_NEGATIVE, "", key or None) for s, key in held.items()
        }
        n = 0
        for f in self.futures:
            records, _ = f.result()
            for literal, (key, drawing, formula) in records.items():
                warm = held.get(literal)
                if not formula:
                    check(not drawing and not key and warm is None, "invalid cached positive")
                    state = State.INVALID
                elif not drawing:
                    check(not key, "filtered literal returned a key")
                    state = State.WARM_MISMATCH if warm else State.MISMATCH
                    key = warm
                elif warm is None:
                    state = State.NEW_KEY
                else:
                    check(key and key == warm, "contradictory worker key")
                    state = State.WARM_MATCH
                observed[literal] = (state, formula, key or None)
                n += 1
        self.futures.clear()
        check(n == stats["described"] and len(held) == stats["held"], "descriptor count disagreement")
        names, digest = axis(targets)
        rows = [(i, *observed[s]) for i, s in enumerate(names) if s in observed]
        check(len(rows) == len(observed), "foreign literal")
        return pl.DataFrame(rows, schema=SCHEMA, orient="row"), digest


def capture(arms, vocab, roster, pool, n_workers, store):
    """The drop-in operation for a caller that already has verified paired tapes."""
    check(set(arms) == set(r.ARMS), "incomplete pair")
    fronts, targets = resolve_fast.prepare(arms, vocab)
    observer = Capture(pool, store)
    stats = r.resolve(fronts, targets, observer, n_workers, observer)
    table, digest = observer.collect(targets, stats)
    outputs = {}
    for arm, raw in arms.items():
        frames = r.publish(roster, raw, fronts[arm])
        r.validate(frames, roster)
        outputs[arm] = frames
    return outputs, table, dict(stats, axis=digest)


def streams(arms, vocab, frames, n):
    """Decode directly from finite completed trajectories, independently of issuer preparation."""
    decoder = audit.Decoder(list(vocab.tokens))
    requests = defaultdict(set)
    result = {}
    for arm in audit.ARMS:
        raw = arms[arm]
        check(raw.routes.equals(frames[arm]["routes"]), "changed formula menus")
        check(
            raw.done.shape == raw.scores.shape == (n, 256) and raw.ids.shape[:2] == raw.done.shape,
            "wrong tape",
        )
        menus = [[None] * 3 for _ in range(n)]
        check(len(raw.routes) == 3 * n, "missing routes")
        for j, (q, i, f, w) in enumerate(
            raw.routes.select("qid", "route", "formula", "planned_draws").iter_rows()
        ):
            check(divmod(j, n) == (i, q) and w == audit.WIDTHS[i], "wrong route")
            menus[q][i] = audit.signature(f)
        ordinal = np.full((n, 256), -1, np.int32)
        for q in range(n):
            for j in np.flatnonzero(raw.done[q] & np.isfinite(raw.scores[q])).tolist():
                token = decoder.decode(raw.ids[q, j])
                ordinal[q, j] = token
                requests[token].add(menus[q][audit.route(j)[0]])
        result[arm] = audit.Stream(menus, raw.scores, ordinal, frames[arm])
    return result, decoder.index, requests


def dispositions(table, stats, index, requests, store):
    """Bind each key to its own exact spelling. Never fill misses during verification."""
    names, digest = axis(index)
    check(stats["axis"] == digest and stats["literals"] == len(names), "changed literal axis")
    check(
        table.schema == SCHEMA
        and not table["ordinal"].null_count()
        and table["ordinal"].is_sorted()
        and table["ordinal"].n_unique() == len(table)
        and (not len(table) or table["ordinal"][-1] < len(names)),
        "malformed ledger",
    )
    labels = [names[i] for i in table["ordinal"]]
    cached = store.held(pl.Series("smiles", labels, dtype=pl.String))
    warm = {s: k.decode("ascii") for s, k in cached.iter_rows()}
    check(len(warm) == len(cached), "multiple current keys for a literal")
    keys = [None] * len(names)
    formulas = {}
    expected = defaultdict(int)
    for name, (_, code, formula, key) in zip(labels, table.iter_rows(), strict=True):
        token = index[name]
        kind = State(code)
        current = warm.get(name)
        check(key is None or re.fullmatch("[A-Z]{14}", key), "malformed metric key")
        if kind in (State.WARM_ONLY, State.WARM_MATCH, State.WARM_MISMATCH):
            check(key and current == key, "missing or stale positive key")
        elif kind == State.NEW_KEY:
            check(current == (key or ""), "missing or stale computed key")
        elif kind == State.WARM_NEGATIVE:
            check(current == "" and not key, "missing or stale negative key")
        else:
            check(not key, "key on unkeyed disposition")
        expected["held"] += kind in (
            State.WARM_ONLY,
            State.WARM_MATCH,
            State.WARM_MISMATCH,
            State.WARM_NEGATIVE,
        )
        expected["new_keys"] += kind == State.NEW_KEY
        expected["described"] += kind not in (State.WARM_ONLY, State.WARM_NEGATIVE)
        if kind in (State.INVALID, State.WARM_ONLY, State.WARM_NEGATIVE):
            check(formula == "", "spurious formula")
            check(kind != State.INVALID or not current, "parse failure contradicts positive key")
            keys[token] = key or ""
        elif kind in (State.MISMATCH, State.WARM_MISMATCH):
            # Later cache growth can supply a key. The signed formula still
            # cannot fit any of the routes on these particular tapes.
            check(formula and audit.signature(formula) not in requests[token], "false formula exclusion")
            expected["skipped_for_formula"] += 1
            keys[token] = ""
        else:
            check(formula and audit.signature(formula) in requests[token], "unrequested resolved formula")
            keys[token] = key or ""
            formulas[token] = (formula, "")
    for k in ("held", "new_keys", "described", "skipped_for_formula"):
        check(stats[k] == expected[k], "incomplete disposition accounting")
    return keys, formulas


def verify(arms, vocab, roster, frames, table, stats, store):
    """Refuse any earlier unaccounted draw, even with a correct and backed top K."""
    names = roster["molecule_id"].to_list()
    check(len(set(names)) == len(names), "repeated owner")
    views, index, requested = streams(arms, vocab, frames, len(names))
    keys, known = dispositions(table, stats, index, requested, store)
    outputs = {}
    signed = {}
    for arm, view in views.items():
        for budget in audit.BUDGETS:
            claims = audit.trace(view, names, budget, keys, signed)
            summary = audit.replay(view, claims, budget, keys, known, set(), set())
            check(summary["uncontested_rows"] == len(names), "unresolved predecessor")
            outputs[f"{arm}_{budget}"] = summary
    for token, (formula, _) in signed.items():
        check(token in known and formula == known[token][0], "changed winning formula")
    return outputs


def raw_inputs(root, pins):
    """Read the frozen V5 paired protocol from a caller-selected, signed input directory."""
    check(set(pins) == set(r.ARMS) and not root.is_symlink(), "bad input pair")
    vocab, roster = r.inputs()
    arms = {}
    for arm, sha in pins.items():
        folder = root / arm
        check(not folder.is_symlink(), "redirected inputs")
        raw = audit.read_json(folder / "receipt.json", sha)
        stats = raw["measurements"]
        check(
            raw["version"] == 2
            and raw["arm"] == arm
            and raw["zero_donors"] is (arm == "free")
            and raw["manifest"] == r.ref.MANIFEST
            and raw["revision"] == audit.TREE
            and raw["issuer"]["sha256"] == r.PINS[r.issue_blind]
            and raw["inputs"]["sha256"] == audit.ISSUER
            and raw["draws"] == list(audit.WIDTHS)
            and raw["seed"] == 173
            and raw["width"] == raw["slab"] == raw["batch"] == 32
            and stats["queries"] == stats["eligible"] == len(roster)
            and stats["scans"] == stats["scans_used"] == 2053
            and stats["dtype"] == "bf16"
            and stats["donors"] == (13488 if arm == "native" else 0),
            "unknown issue protocol",
        )
        check(
            set(raw["files"]) == {"routes.parquet", *(name for name, *_ in r.chunks(len(roster)))},
            "wrong slabs",
        )
        for name, meta in raw["files"].items():
            audit.verify(folder / name, meta)
        arms[arm] = r.tape(folder, len(roster))
    return arms, vocab, roster


def save(out, pins, outputs, ledger, stats, code):
    """Commit the ledger, both arm tables and their common manifest together."""
    check(not out.exists() and not out.is_symlink(), "release exists")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        path = stage / "dispositions.parquet"
        ledger.write_parquet(path, compression="zstd")
        proof = dict(
            schema=FORMAT, source=code, draws=pins, stats=stats, ledger=receipt.file_digest(path), arms={}
        )
        for arm, frames in outputs.items():
            folder = stage / f"{arm}-offers"
            folder.mkdir()
            files = proof["arms"][arm] = {}
            for k, frame in frames.items():
                path = folder / f"{k}.parquet"
                frame.write_parquet(path)
                files[k] = receipt.file_digest(path)
        receipt.write(stage / "resolution.json", proof)
        pin = receipt.file_digest(stage / "resolution.json")["sha256"]
        stage.rename(out)
    return pin


def load(out, sha):
    check(not out.is_symlink(), "redirected output")
    doc = audit.read_json(out / "resolution.json", sha)
    check(
        doc["schema"] == FORMAT and doc["source"] == source() and set(doc["arms"]) == set(r.ARMS),
        "wrong lock",
    )
    ledger = audit.read_frame(out / "dispositions.parquet", doc["ledger"])
    frames = {}
    for arm, files in doc["arms"].items():
        folder = out / f"{arm}-offers"
        check(not folder.is_symlink() and set(files) == audit.OUTPUTS, "wrong response set")
        frames[arm] = {k: audit.read_frame(folder / f"{k}.parquet", meta) for k, meta in files.items()}
    return doc["draws"], frames, ledger, doc["stats"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("issue", "verify"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--draw-root", type=Path, required=True)
        cmd.add_argument("--release", type=Path, required=True)
        for pin in ("native-sha256", "free-sha256") if action == "issue" else ("sha256",):
            cmd.add_argument("--" + pin, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.command == "issue":
            check(not args.release.exists() and not args.release.is_symlink(), "release exists")
            code = source()
            pins = {"native": args.native_sha256, "free": args.free_sha256}
            inputs = raw_inputs(args.draw_root, pins)
            n = min(4, grant())
            with ProcessPoolExecutor(n, mp_context=mp.get_context("forkserver")) as pool:
                tables, ledger, stats = capture(*inputs, pool, n, chem.MetricKeys())
            check(source() == code, "source drift")
            sha = save(args.release, pins, tables, ledger, stats, code)
            print("resolution", sha, stats, flush=True)
        else:
            pins, frames, ledger, stats = load(args.release, args.sha256)
            print(
                "verified",
                verify(*raw_inputs(args.draw_root, pins), frames, ledger, stats, chem.MetricKeys()),
            )
        print(scope.report(), usage.process(), flush=True)


if __name__ == "__main__":
    main()
