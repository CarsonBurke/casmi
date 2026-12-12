"""Grade a single frozen inverse on all generated and indexed rivals, including displacement."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from casmi import cache, metric, usage
from casmi.structure.digests import DigestStore
from scripts.discovery import catalogue_replay as catalogue
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent_grade as certificates
from scripts.discovery import inverse_writer_comp_issue as physical
from scripts.discovery import inverse_writer_compete as database
from scripts.discovery import panel_targets
from scripts.discovery.frontier_real import require

ROTATION = Path("data/tmp/discovery_rotation_grade_20261211")
FIT = "00dda81bf0d99128360327022907c3360223cd9ba2590e7e643ac87a4f422afc"
DB = "27bcc3dbd13ce646869c12d533415c137e311db876208ee74f0098f640ded3ee"
REFERENCE = "9b8033f2e94e316d5ad26a84d610c7377f05fa234181e365e50f396b7f80e6ae"
DEDUP = "85807a6d4c0468e9ebe29fdc3f97ace6742ffba1be4bbbcaeaf6978da666f228"
METRICS = ("rr25", "first", "recall25")
ARMS = ("indexed", "generated", "union")
DRAWS = 4096


def sample(owners, missing, size=1024):
    """Independently reconstruct the approved selection before looking at any grades."""
    def order(j):
        owner = int(owners[j])
        h = hashlib.blake2b(owner.to_bytes(8, "little"), digest_size=16, person=b"casmi-unified-v1")
        return h.digest(), owner

    present = np.flatnonzero(~missing)
    require(len(present) >= size > 0 and missing.dtype == bool and missing.shape == owners.shape, "bad sample")
    selected = sorted(present, key=order)[:size]
    return np.sort(np.r_[np.flatnonzero(missing), selected])


def verified(path, digest):
    require(path.is_file() and not path.is_symlink() and grammar.digest(path) == digest, f"invalid {path}")
    return path


def controls(bank, layout):
    """Require exact agreement with the issue and grade that established the DB reference."""
    root = ROTATION / "issue"
    signed = json.loads(verified(root / "scores.json", DB).read_bytes())
    b = signed["binding"]
    axes = dict(
        owners=bank.owners, groups=bank.group, representatives=bank.rep_start,
        formula=bank.formula, candidates=bank.off, offsets=layout.scores,
    )
    require(
        b["arms"] == ["rot_catalogue", "rot_pair"] and b["shape"] == [2, int(layout.scores[-1])]
        and b["fit"] == FIT and b["catalogue"] == catalogue.RECEIPT_SHA
        and all(b[k] == grammar.sha(v) for k, v in axes.items())
        and b["allow_promotion"] is False, "mismatched DB scores",
    )
    path = verified(root / "scores.f32", signed["sha256"])
    tape = np.memmap(path, mode="r", dtype="<f4").reshape(b["shape"])[1]
    root = ROTATION / "grade"
    old = json.loads(verified(root / "grade.json", REFERENCE).read_bytes())
    require(
        old["issued"] == DB and old["fit"] == FIT and old["answers"] == catalogue.ANSWER_SHA
        and old["catalogue"] == catalogue.RECEIPT_SHA and old["allow_promotion"] is False
        and old["arms"] == ["catalogue", "pair", "rot_catalogue", "rot_pair"],
        "mismatched reference grade",
    )
    shape = old["payload_shapes"]["counts"]
    require(shape == [2, len(bank.owners), 4, 2], "unexpected reference shape")
    counts = np.fromfile(verified(root / "counts.i32", old["counts"]), dtype="<i4").reshape(shape)[0, :, 3]
    totals = credit(counts).mean(0)
    truth = old["cells"]["all"]["scores"]["rot_pair"]
    require(np.allclose(totals, [truth[k] for k in METRICS], rtol=0, atol=1e-12), "changed 38232 control")
    return tape, counts


def check_menu(menu, owners, formula, scores):
    ptr, slots = menu["ptr"], menu["slots"]
    rows = menu["exact"]
    off, group = menu["off"], menu["group"]
    unique, mapping = np.unique(formula, axis=0, return_inverse=True)
    require(
        np.array_equal(owners, menu["owners"]) and np.array_equal(formula, menu["formula"])
        and np.array_equal(group, mapping.ravel()) and len(off) == len(unique) + 1
        and len(ptr) == len(owners) + 1 and rows.ndim == 2 and rows.dtype == np.int32
        and ptr[0] == off[0] == 0 and ptr[-1] == len(slots) and off[-1] == len(rows)
        and np.all(np.diff(off) >= 0) and np.all((np.diff(ptr) >= 0) & (np.diff(ptr) <= 1024))
        and scores.shape == slots.shape and scores.ndim == 1 and scores.dtype == np.float32
        and np.isfinite(scores).all()
        and all(v.ndim == 1 and v.dtype.kind == "i" for v in (ptr, slots, off, group)),
        "changed owners, formula, addresses or scores",
    )
    for j, k in enumerate(group):
        ids = slots[ptr[j]:ptr[j + 1]]
        require(not len(ids) or (off[k] <= ids[0] <= ids[-1] < off[k + 1] and (np.diff(ids) > 0).all()), "foreign or repeated slot")
    for a, b in zip(off[:-1], off[1:], strict=True):
        chunk = rows[a:b]
        view = chunk.view(f"V{chunk.shape[1] * chunk.itemsize}").ravel()
        require(
            np.array_equal(view, np.unique(view)) and ((chunk[:, -1] > 0) & (chunk[:, -1] < chunk.shape[1])).all(),
            "unordered or duplicate graph",
        )


def cached_repeats(menu):
    """Reuse only previously verified exact graph checks. Never read prior model prices."""
    old = physical.previous()
    doc = json.loads(verified(database.ROOT / "competition.json", DEDUP).read_bytes())
    require(doc["allow_promotion"] is False and doc["code"] == grammar.digest(database.__file__), "changed dedup")
    with np.load(verified(database.ROOT / "competition.npz", doc["outputs"]), allow_pickle=False) as f:
        mask = f["repeated"]
        require(mask.shape == (len(old["exact"]),) and mask.dtype == bool, "wrong identity axis")
    known = np.zeros_like(mask)
    known[old["slots"][old["sources"] & 1 != 0]] = True
    indices = menu["old"]
    require(
        len(indices) == len(menu["exact"]) and (indices >= -1).all() and (indices < len(mask)).all(),
        "invalid cached address",
    )
    ids = np.flatnonzero(indices >= 0)
    for start in range(0, len(ids), 8192):
        sl = ids[start:start + 8192]
        require(np.array_equal(old["exact"][indices[sl]], menu["exact"][sl]), "stale certificate")
    checked = (indices >= 0) & known[indices]
    return checked, checked & mask[indices]


def duplicates(menu, bank, query, columns):
    archive = DigestStore()
    archive.check()
    identity = archive.identity
    checked, repeated = cached_repeats(menu)
    for k, (a, b) in enumerate(zip(menu["off"][:-1], menu["off"][1:], strict=True)):
        fresh = np.flatnonzero(~checked[a:b]) + a
        if not len(fresh):
            continue
        j = query[np.flatnonzero(menu["group"] == k)[0]]
        group = bank.group[j]
        start = bank.rep_start[group]
        rows = np.arange(start, start + bank.off[group + 1] - bank.off[group])
        repeated[fresh] = database.duplicates(menu["exact"][fresh], rows, identity, columns)
        if k % 32 == 31:
            cache.release_random()
    cache.release_random()
    return repeated, int(checked.sum())


def rank(scores, truth):
    """Count competing negatives only. Any correct occurrence at the highest score suffices."""
    if not truth.any():
        return metric.MAX_RANK, 0
    above, ties = metric.place(scores, scores[truth].max())
    return int((above & ~truth).sum()), int((ties & ~truth).sum())


def compare(db, answer, prices, correct, repeats):
    require(
        -1 <= answer < len(db) and np.isfinite(db).all() and prices.shape == correct.shape == repeats.shape
        and correct.dtype == repeats.dtype == bool and correct.sum() <= 1,
        "invalid target or duplicate axis",
    )
    db_truth = np.arange(len(db)) == answer
    require(answer >= 0 or not (correct & repeats).any(), "absent witness already in catalogue")
    merged = np.r_[db, prices[~repeats]]
    target = np.r_[db_truth, correct[~repeats]]
    return [rank(db, db_truth), rank(prices, correct), rank(merged, target)]


def credit(counts):
    higher, tied = counts[..., 0], counts[..., 1]
    first = (higher == 0) / (tied + 1)
    recall = np.clip((metric.MAX_RANK - higher) / (tied + 1), 0, 1)
    return np.stack((metric.expected_rr(higher, tied), first, recall), axis=-1)


def evaluate(menu, prices):
    bank, layout = catalogue.open_bank(catalogue.RECEIPT_SHA)
    tape, reference = controls(bank, layout)
    answers, _, families = catalogue.receiver(bank)
    absent = answers < 0
    query = sample(bank.owners, absent)
    require(absent.sum() == 446 and len(query) == 1470, "unexpected index coverage")
    check_menu(menu, bank.owners[query], bank.formula[bank.group[query]], prices)
    labels = panel_targets.load()
    train = np.flatnonzero(labels.fold != 0)
    ix = labels.indices(menu["owners"])
    family = families[query]
    require(
        np.array_equal(family, labels.family[ix]) and (labels.fold[ix] == 0).all()
        and len(train) == 70902 and not np.intersect1d(labels.keys[ix], labels.keys[train]).size
        and not np.intersect1d(family, labels.family[train]).size,
        "training contact",
    )
    columns = grammar.model.store_columns()
    repeated, cached = duplicates(menu, bank, query, columns)
    audit, counts = [], []
    for i, j in enumerate(query):
        db = tape[layout.scores[j]:layout.scores[j + 1]]
        sl = slice(*menu["ptr"][i:i + 2])
        ids = menu["slots"][sl]
        row = grammar.graph_arrays(columns, labels.rows[ix[i]])
        target = certificates.key(row)
        hits = certificates.grade.locate(menu["exact"][ids], target)
        local = -1 if absent[j] else answers[j] - layout.starts[j]
        same = repeated[ids]
        counts.append(compare(db, local, prices[sl], hits, same))
        best = np.max(prices[sl][~same], initial=-np.inf)
        audit.append([len(ids), len(db), same.sum(), hits.sum(), (hits & same).sum(), best > db.max(), target is None])
        if i % 128 == 127:
            cache.release_random()
    cache.release_random()
    counts = np.asarray(counts, np.int32)
    require(np.array_equal(counts[:, 0], reference[query]), "changed DB grades")
    return dict(
        owners=menu["owners"], family=family, missing=absent[query], counts=counts, audit=np.asarray(audit, np.int32)
    ), credit(reference), absent, cached
