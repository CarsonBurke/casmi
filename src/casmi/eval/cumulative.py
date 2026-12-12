"""Cumulative paired development intervals with one bootstrap draw per chemistry family.

Each grade extends a common max-t envelope. The input to the envelope is a
contrast, never scores that could be pooled across different proposal policies.
The register stores no query scores or labels. Its intervals are conditional on
the observed predictions and menu, and cannot confer holdout status.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.eval.replay import require

ROOT = Path("tmp/cumulative_screen_20261211")
PREFIX = "posterior.json"
PREFIX_SHA = "a53bf294887e9a25d3423dba816b63a4640891ad4e893e58187b5649c1d79e69"
DRAW_SHA = "b9d460bfee2d6290bfa55a18ad194d28841b8801de9c4d8d9532d04ec4700071"
DRAWS = 8192
SEED = 814037
RAW_KINDS = {
    "raw/" + name
    for name in ("weights", "writer", "coverage-v1", "declared-only", "observed-ion-v1", "isorefine-acquisition-v1")
}
PANEL_ARMS = ("ll_total", "ll_phys", "cleared_ll_total")
PANEL_REFS = ("v13_oracle", "v13_raw_window", "v32")
ISSUE_ARMS = (*PANEL_ARMS, "ll_fwd", "cleared_ll_phys")
HEADLINES = ("ll_total", "ll_phys", "ll_fwd")
POLICY = ("policy_ll_total", "policy_ll_phys")
ISSUE = "panel/issue"
# Only this exact, already published evaluator predates per-issuance registration.
LEGACY_EVALUATOR = "699281658dc0cd604c3e19a7095c36c521aa8e5f43aaa8515d3602d7faea607c"
MENUS = {
    "panel": {*PANEL_ARMS, *("vs_" + name for name in PANEL_REFS)},
    ISSUE: {*ISSUE_ARMS, *("headline_" + name for name in HEADLINES)},
    **{kind: {"rr"} for kind in RAW_KINDS},
}
SCOPE = (
    "Paired exact-mix development RR. Simultaneous over the registered contrasts at this read. "
    "Conditional on the observed menu. Adaptive design, earlier unregistered trials and transfer "
    "are outside these intervals."
)


def encode(obj) -> bytes:
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def grade(values) -> str:
    return digest(np.ascontiguousarray(values, dtype="<f8").tobytes())


@dataclass(frozen=True)
class Design:
    roster: str
    families: np.ndarray
    member: np.ndarray
    draws: int = DRAWS
    draw_sha: str | None = None

    @classmethod
    def build(cls, ids, groups, member, draws=DRAWS):
        ids = list(ids)
        groups = np.asarray(groups)
        member = np.asarray(member)
        require(len(ids) > 0 and len(set(ids)) == len(ids) and all(ids), "invalid owners")
        require(
            member.dtype == np.bool_
            and member.shape == groups.shape == (len(ids),)
            and member.any()
            and not member.all(),
            "invalid class mix",
        )
        families = np.unique(groups, return_inverse=True)[1].reshape(-1)
        return cls(digest(encode(ids)), families, member, draws)

    def measure(self, contrasts: dict[str, np.ndarray]):
        """Recompute each stratum mean in each resample, including varying stratum sizes."""
        require(bool(contrasts), "empty menu")
        x = np.column_stack(list(contrasts.values())).astype(np.float64, copy=False)
        require(
            x.shape == (len(self.member), len(contrasts)) and np.isfinite(x).all() and np.max(np.abs(x)) <= 1,
            "invalid paired contrast",
        )
        size = int(self.families.max()) + 1
        sizes = np.bincount(self.families, minlength=size)
        members = np.bincount(self.families[self.member], minlength=size)
        totals = np.zeros((size, 2, x.shape[1]))
        np.add.at(totals, (self.families, (~self.member).astype(int)), x)
        totals = totals.reshape(size, -1)
        point = totals.sum(axis=0).reshape(2, -1)
        point = 0.85 * point[0] / members.sum() + 0.15 * point[1] / (sizes - members).sum()
        errors = np.empty((self.draws, len(contrasts)))
        rng = np.random.default_rng(SEED)
        stream = hashlib.sha256()
        for i in range(0, self.draws, 512):
            out = errors[i : i + 512]
            # Each row is an ordinary draw of 'size' families with replacement.
            sample = rng.integers(0, size, (len(out), size))
            stream.update(sample.tobytes())
            sample += size * np.arange(len(out))[:, None]
            w = np.bincount(sample.ravel(), minlength=sample.size).reshape(sample.shape).astype(float)
            nm = w @ members
            nc = w @ (sizes - members)
            require(nm.min() > 0 and nc.min() > 0, "bootstrap lost a class")
            values = (w @ totals).reshape(len(out), 2, -1)
            out[:] = (0.85 / nm[:, None]) * values[:, 0] + (0.15 / nc[:, None]) * values[:, 1] - point
        if self.draw_sha is not None:
            require(stream.hexdigest() == self.draw_sha, "changed family draw sequence")
        se = errors.std(axis=0, ddof=1)
        se[se < 1e-14] = 0
        # An invariant contrast contributes no sampling noise to the maximum.
        z = np.divide(errors, se, out=np.zeros_like(errors), where=se > 0)
        maximum = abs(z).max(axis=1)
        rows = {}
        for j, name in enumerate(contrasts):
            rows[name] = dict(
                delta=round(float(point[j]), 13),
                se=round(float(se[j]), 13),
                grade=grade(x[:, j]),
            )
        return rows, maximum


def intervals(rows, critical):
    return {
        k: dict(
            delta=v["delta"],
            paired_se=v["se"],
            simultaneous95=[v["delta"] - critical * v["se"], v["delta"] + critical * v["se"]],
        )
        for k, v in rows.items()
    }


def load_design(path: Path):
    raw = path.read_bytes()
    require(digest(raw) == PREFIX_SHA, "changed cumulative screen initialization")
    d = json.loads(raw)
    design = Design(d["roster"], np.asarray(d["families"]), np.asarray(d["member"], bool), draw_sha=DRAW_SHA)
    return design, d["rows"], np.asarray(d["maxima"])


def _checksum(parent, maxima):
    return digest(parent.encode() + maxima)


def _history(db, seal):
    """Detect changes, missing records and a stale head even on a reread."""
    head = db.execute("SELECT seal, n, tail, maxima FROM state").fetchall()
    require(len(head) == 1 and head[0][0] == seal, "different cumulative screen design")
    _, n, expected, blob = head[0]
    records, tail, heads = {}, seal, {}
    for key, raw in db.execute("SELECT key, body FROM grades ORDER BY rowid"):
        tail = digest(tail.encode() + key.encode() + raw)
        records[key] = json.loads(raw)
        heads[tail] = len(records)
    require(len(records) == n and _checksum(tail, blob) == expected, "changed screen history")
    return records, tail, np.frombuffer(blob, dtype="<f8"), heads


def _save_head(db, seal, count, tail, maximum):
    blob = np.asarray(maximum, dtype="<f8").tobytes()
    db.execute("DELETE FROM state")
    db.execute("INSERT INTO state VALUES (?, ?, ?, ?)", (seal, count, _checksum(tail, blob), blob))


def initialize(path, initial, seal=PREFIX_SHA):
    """Called by the seed builder only. Never resume from a missing history."""
    with path.open("xb"):
        pass
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE grades (key TEXT PRIMARY KEY, body BLOB NOT NULL)")
        db.execute("CREATE TABLE state (seal TEXT, n INTEGER, tail TEXT, maxima BLOB)")
        _save_head(db, seal, 0, seal, initial)


def _journal(path, initial, *, key=None, body=None, maxima=None, seal=PREFIX_SHA, verify=None):
    """Serialize compare-and-append. Concurrent grades cannot lose earlier maxima."""
    require(path.is_file() and path.stat().st_size > 0, "missing cumulative history")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        require(tables == {"grades", "state"}, "incomplete cumulative history")
        records, tail, current, heads = _history(db, seal)
        require(current.shape == initial.shape and np.all(current >= initial), "invalid running maximum")
        if verify is not None:
            verify(records, heads)
        if key in records:
            require(records[key] == body, "same receipts graded differently")
        elif key is not None:
            require(maxima.shape == current.shape and np.isfinite(maxima).all(), "invalid new maxima")
            current = np.maximum(current, maxima)
            raw = encode(body)
            db.execute("INSERT INTO grades VALUES (?, ?)", (key, raw))
            records[key] = body
            tail = digest(tail.encode() + key.encode() + raw)
            _save_head(db, seal, len(records), tail, current)
    critical = float(np.quantile(current, 0.95))
    return records, critical, tail


def _report(records, critical, tail, prefix):
    return dict(
        scope=SCOPE,
        allow_promotion=False,
        prefix_contrasts=len(prefix),
        comparisons=len(records),
        panel_publications=sum(r["kind"] == ISSUE for r in records.values()),
        contrasts=len(prefix) + sum(len(v["rows"]) for v in records.values()),
        critical95=critical,
        as_of=tail,
    )


def _check_publications(records, heads, publications, contrasts):
    # Check the receipt's original head as an ancestor. A different valid
    # database with the same seed must not silently omit the issued attempt.
    positions = {key: i for i, key in enumerate(records, 1)}
    for issued, values in publications:
        key = issued["comparison"]
        require(
            key in positions
            and positions[key] <= heads.get(issued["as_of"], 0)
            and records[key]["kind"] == ISSUE
            and issued["allow_promotion"] is False,
            "panel publication missing from this history",
        )
        rows = records[key]["rows"]
        require(
            values.keys() == set(PANEL_ARMS) and all(rows[k]["grade"] == grade(v) for k, v in values.items()),
            "owner grades differ from panel publication",
        )
    (a, control), (b, trial) = publications
    # Both publication vectors subtract v32, so the shared reference cancels
    # to float64 precision. Catch reversed arms and the wrong cleared stream.
    require(
        a["comparison"] != b["comparison"]
        and np.array_equal(contrasts["vs_v32"], trial["ll_total"])
        and all(np.allclose(contrasts[k], trial[k] - control[k], atol=1e-15, rtol=0) for k in PANEL_ARMS),
        "paired deltas differ from published owner grades",
    )


def record(data, ids, member, kind, control, trial, contrasts, *, publications=(), evaluator=None):
    """Register only after the issuing grader has verified the pair's receipts."""
    root = data / ROOT
    design, prefix, initial = load_design(root / PREFIX)
    require(
        digest(encode(list(ids))) == design.roster and np.array_equal(design.member, member),
        "different owner order or membership",
    )
    require(control != trial and control and trial, "missing distinct receipts")
    require(
        kind in MENUS
        and (
            contrasts.keys() == MENUS[kind]
            or (kind == ISSUE and contrasts.keys() == MENUS[kind].union(POLICY))
        ),
        "unknown intervention or incomplete contrast menu",
    )
    if kind == "panel":
        require(
            len(publications) == (0 if evaluator == LEGACY_EVALUATOR else 2),
            "incomplete publication pair",
        )
    if kind in RAW_KINDS:
        # Keep zero positive in both directions so a reread after a reversal
        # hashes identically whether the difference was negated or recomputed.
        contrasts = {"rr": np.asarray(contrasts["rr"], dtype=float) + 0.0}
    key = digest(encode([kind, control, trial]))
    rows, maxima = design.measure(contrasts)
    body = dict(kind=kind, control=control, trial=trial, rows=rows)

    def verify(records, heads):
        if publications:
            _check_publications(records, heads, publications, contrasts)
        if kind in RAW_KINDS:
            for previous in records.values():
                if {control, trial} == {previous["control"], previous["trial"]}:
                    require(kind == previous["kind"], "same receipts under different interventions")
                    if trial == previous["control"]:
                        reverse = 0.0 - contrasts["rr"]
                        require(
                            previous["rows"]["rr"]["grade"] == grade(reverse), "inconsistent reverse grade"
                        )

    records, critical, tail = _journal(
        root / "history.sqlite",
        initial,
        key=key,
        body=body,
        maxima=maxima,
        verify=verify,
    )
    return dict(**_report(records, critical, tail, prefix), comparison=key, scores=intervals(rows, critical))


def history(data):
    root = data / ROOT
    _, prefix, initial = load_design(root / PREFIX)
    records, critical, tail = _journal(root / "history.sqlite", initial)
    return dict(
        **_report(records, critical, tail, prefix),
        prefix=intervals(prefix, critical),
        runs={k: dict(**r, scores=intervals(r["rows"], critical)) for k, r in records.items()},
    )


if __name__ == "__main__":
    print(json.dumps(history(Path("data")), indent=2, allow_nan=False))
