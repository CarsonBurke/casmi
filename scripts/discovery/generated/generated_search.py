"""Physical donor projections for compact training queries. No learned parameters or labels."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import polars as pl

from casmi.disk import clone
from scripts.discovery import sibling
from scripts.discovery.assembly_union import LIMIT
from scripts.discovery.cross_source_grammar import INDEX, TABLES
from scripts.discovery.cross_source_grammar import ROOT as UNIT
from scripts.discovery.cross_source_index import LOCK, SITES
from scripts.discovery.cross_source_mixed_run import SIDES, expanded
from scripts.discovery.cross_source_search import FIELDS, SITE_PROOF
from scripts.discovery.far_proposer import INDEX_SHA, owner_index
from scripts.discovery.far_proposer_contacts import incidences, subset
from scripts.discovery.far_proposer_grammar import BASE, FIT, OWNER_SHA, SCAN_SHA, load_index, require, sha
from scripts.discovery.far_proposer_stress import PARTNER, partner, project_signal
from scripts.discovery.generated_search_issue import COLUMNS, FILES
from scripts.discovery.parent_rank_run import signal
from scripts.discovery.ring_assembly_search import SIGNAL_SHA

ROOT = Path("data/tmp/discovery_generated_search_20261211")
WORKER = Path(__file__).with_name("generated_search_issue.py").resolve()
COUNT = 4492
PINS = {
    "owners": OWNER_SHA,
    "scans": SCAN_SHA,
    "measured": INDEX_SHA,
    "contacts": PARTNER,
    "mixed": SIDES,
    "primitive": LOCK,
    "sites": SITE_PROOF,
    "signal": SIGNAL_SHA,
}


def hashes():
    return {
        k: sha(sibling(k + ".py"))
        for k in (
            "generated_search",
            "generated_search_issue",
            "assembly_search",
            "assembly_union",
            "cross_source_search",
            "cross_source_mixed",
            "cross_source_mixed_run",
            "far_proposer",
            "far_proposer_grammar",
            "far_proposer_contacts",
            "far_proposer_stress",
            "parent_rank_run",
            "parent_rank",
            "ring_assembly",
            "ring_assembly_search",
        )
    }


def digest(vector):
    """Bind shapes, dtype and all signed coordinates. Object arrays are never admissible."""
    values = np.asarray(vector)
    require(values.dtype.kind in "biuUS", "unsupported axis")
    h = hashlib.sha256()
    h.update(str((values.shape, values.dtype.str)).encode())
    h.update(np.ascontiguousarray(values).tobytes())
    return h.hexdigest()


def projections(ordinals, train_keep, source_ids, disjoint, family):
    n = len(train_keep)
    require(train_keep.dtype == bool and train_keep.shape == (n,) and train_keep.any(), "invalid fit pool")
    require(
        ordinals.dtype.kind in "iu"
        and ordinals.ndim == 1
        and len(ordinals)
        and ordinals.min() >= 0
        and ordinals.max() < n
        and len(np.unique(ordinals)) == len(ordinals),
        "invalid query ids",
    )
    require(source_ids.shape == family.shape == (n,) and source_ids.dtype.kind in "iu", "unregistered roles")
    require(
        disjoint.dtype == bool
        and disjoint.ndim == 2
        and disjoint.shape[1] == n
        and source_ids.min() >= 0
        and source_ids.max() < len(disjoint),
        "invalid source projection",
    )
    require(not disjoint[source_ids, np.arange(n)].any(), "self-source exposure")
    permitted = disjoint[source_ids[ordinals]] & train_keep & (family[ordinals, None] != family)
    require(not permitted[np.arange(len(ordinals)), ordinals].any(), "query entered donor bank")
    require(not (permitted & ~train_keep).any(), "owner outside training")
    return np.unique(permitted, axis=0, return_inverse=True)


def bank(table, labels, keep):
    """Subset labels as well as records, preserving original incidence order and local IDs."""
    owners, _ = incidences(table)
    require(len(labels) == len(owners), "unaligned incidence")
    active = keep[owners]
    if active.any():
        projected = subset(table, labels, keep)
        local, _ = incidences(projected)
        require(np.array_equal(np.flatnonzero(keep)[local], owners[active]), "inconsistent role shrinkage")
    else:
        projected = table.head(0)
    return projected, labels[active]


def queries():
    require(
        sha(FIT / "owners.parquet") == OWNER_SHA and sha(FIT / "scans.parquet") == SCAN_SHA,
        "compact inputs changed",
    )
    roster = pl.read_parquet(FIT / "owners.parquet", columns=["molecule_id"])["molecule_id"]
    raw = pl.read_parquet(FIT / "scans.parquet", columns=list(FIELDS)).select(*FIELDS)
    names, owner = owner_index(raw)
    require(len(roster) == COUNT and names.equals(roster), "owner axis mismatch")
    return raw, owner


def anonymous(raw, owner, ids):
    """Bind ordinal to a group-local physical row; no real query identifier leaves this process."""
    require(np.all(ids[1:] > ids[:-1]), "unsorted group")
    which = np.isin(owner, ids)
    selected = raw.filter(pl.Series(which))
    names, labels = owner_index(selected)
    require(len(names) == len(ids) and np.array_equal(owner[which], ids[labels]), "query axes changed")
    names = pl.Series("molecule_id", [str(i) for i in range(len(ids))])
    return selected.with_columns(names.gather(labels)), names


@contextmanager
def worker(root):
    chem = root / "chemistry"
    chem.mkdir()
    (root / "batch").mkdir()
    for src in [*(INDEX / k for k in (*TABLES, "index.json")), SITES, UNIT / "sites.json"]:
        clone(src, chem / src.name)
    env = {
        k: os.environ[k]
        for k in ("PATH", "POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        if k in os.environ
    }
    env.update(CUDA_VISIBLE_DEVICES="", CASMI_CACHE_ROOT=str(root / "empty"))
    with subprocess.Popen(
        [sys.executable, "-I", str(WORKER)],
        cwd=root,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            yield child
        finally:
            child.stdin.close()
            require(child.wait() == 0, "generation failed")


def prepare(root, banks, transform, keep, active, query):
    """Serialize only retained records, recomputing owner-level chemistry after each veto."""
    query.write_ipc(root / "query.arrow")
    if keep.any():
        project_signal(*transform, keep, root / "signal.npz")
    else:
        np.savez(root / "signal.npz", owner=np.empty(0, dtype=np.int32))
    for name, (table, labels) in zip(("base.arrow", "mixed.arrow"), banks, strict=True):
        projected, _ = bank(table, labels, keep[active])
        projected.write_ipc(root / name)
    return {k: sha(root / k) for k in sorted(FILES)}


def run_group(child, root, ids, keep, active, banks, transform, raw, owner):
    query, anonymous_ids = anonymous(raw, owner, ids)
    record = {"ordinals": ids.tolist(), "mask": digest(keep), "donors": int(keep.sum())}
    record["input"] = prepare(root, banks, transform, keep, active, query)
    child.stdin.write("issue\n")
    child.stdin.flush()
    reply = child.stdout.readline().split()
    require(len(reply) == 3 and reply[0] == "done", "no response")
    path = root / "answer.arrow"
    frame = pl.read_ipc(path, memory_map=False)
    require(
        tuple(frame.columns) == ("molecule_id", *COLUMNS) and frame["molecule_id"].equals(anonymous_ids),
        "invalid predictions",
    )
    record.update(output=sha(path), cpu_s=float(reply[1]), rss=float(reply[2]))
    for k in COLUMNS:
        require(
            frame[k].dtype == pl.List(pl.String)
            and not frame[k].null_count()
            and (frame[k].list.len() == LIMIT).all(),
            "unpaid positions",
        )
    for path in root.iterdir():
        path.unlink()
    return frame.drop("molecule_id").insert_column(0, pl.Series("owner_idx", ids, dtype=pl.Int64)), record


def generate(ordinals, train_keep, source_ids, disjoint, *, family, depth=LIMIT):
    require(depth == LIMIT and train_keep.shape == (COUNT,), "unsupported generation scope")
    roles, group = projections(ordinals, train_keep, source_ids, disjoint, family)
    active = roles.any(axis=0)
    raw, owner = queries()
    transform = signal()
    require(np.array_equal(transform[1], owner), "donor profile ownership mismatch")
    expanded_table, bits = expanded()
    banks = [
        bank(load_index(BASE, INDEX_SHA).drop("skeleton"), partner(), active),
        bank(expanded_table.drop("skeleton"), bits, active),
    ]
    del expanded_table, bits
    records = []
    outputs = []
    ROOT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        root = Path(tmp).resolve()
        with worker(root) as proc:
            for idx, keep in enumerate(roles):
                ids = np.sort(ordinals[group == idx])
                frame, record = run_group(
                    proc, root / "batch", ids, keep, active, banks, transform, raw, owner
                )
                outputs.append(frame)
                records.append(record)
    joined = pl.concat(outputs).sort("owner_idx")
    out = joined[np.searchsorted(joined["owner_idx"].to_numpy(), ordinals)]
    require(np.array_equal(out["owner_idx"].to_numpy(), ordinals), "changed ordinal order")
    axes = {
        k: digest(v)
        for k, v in (
            ("train_keep", train_keep),
            ("ordinals", ordinals),
            ("source_ids", source_ids),
            ("disjoint", disjoint),
            ("family", family),
        )
    }
    return out, {"code": hashes(), "pins": PINS, "axes": axes, "depth": depth, "groups": records}
