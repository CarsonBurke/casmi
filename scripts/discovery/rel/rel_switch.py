"""Move complete ion observations between isomers at fixed retrieval prices and graph menus."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    refit_model,
    rel_ions,
    rel_issue,
    rel_reader_data,
    rel_reader_fit,
    rel_reader_issue,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_rel_switch_20261212")
FIT = "14db37500e09a07444b3409dd954221fc9fe315325ce867cafcfefe44c725e0f"
ISSUE = "c0359520b0624e9980de2b81546d7c1480c44453118f3abe2e34c9452edaa096"
NEW = ("swap", "swap_sites", "prior_sites")


@dataclass(frozen=True)
class Assignment:
    source: np.ndarray
    matched: np.ndarray
    adduct: np.ndarray

    @property
    def exchanged(self):
        return self.source != np.arange(len(self.source))


def acquisition(ions):
    """One metadata tuple per scan, then unordered multisets per owner.

    A scan is represented by multiple ion rows. Only use it once, preserving
    multiplicity *between* scans. Exclude incomplete bags from exact matches.
    """
    x, valid = ions.values, ions.valid
    require(valid.any(1).all(), "owner lacks an ion")
    scans = np.where(valid, x[..., 5], np.inf)
    order = np.argsort(scans, axis=1, kind="stable")
    ordered = np.take_along_axis(scans, order, axis=1)
    first = np.isfinite(ordered)
    first[:, 1:] &= ordered[:, 1:] != ordered[:, :-1]
    row, col = np.nonzero(first)
    records = x[row, order[row, col]]
    reported = x[np.arange(len(x)), order[:, 0], 9].astype(int)
    count = first.sum(1)
    require((records[:, 9] == reported[row]).all() and (count <= reported).all(), "bad scan count")
    # No measured mass, abundance or graph identifier participates in matching.
    scan_type = np.unique(records[:, [6, 7, 8, 10, 11, 12, 13, 14, 15]], axis=0, return_inverse=True)[
        1
    ].ravel()
    signatures = np.full((len(x), count.max()), -1, np.int32)
    signatures[row, np.arange(len(row)) - (count.cumsum() - count)[row]] = scan_type
    signatures.sort(axis=1)
    code = np.unique(signatures, axis=0, return_inverse=True)[1].ravel()
    partial = count < reported
    code[partial] = len(x) + np.flatnonzero(partial)
    adduct = np.zeros(len(x), np.uint32)
    np.bitwise_or.at(adduct, row, np.uint32(1) << records[:, 6].astype(np.uint32))
    return code, adduct


def rotate(group, code, adduct):
    """Maximize complete acquisition matches subject to one non-self donor per row.

    Rotate repeated signatures locally. Rotate singleton signatures together.
    If exactly one is unmatched, insert it into a local cycle, losing one
    complete match. This extra mismatch is necessary for a permutation.
    """
    n = len(group)
    require(code.shape == adduct.shape == group.shape == (n,) and n > 0, "wrong donor axes")
    ids = np.arange(n)
    order = np.lexsort((ids, code, adduct, group))
    spans = np.r_[0, np.where(np.diff(group[order]))[0] + 1, n]
    donor = ids.copy()
    optimum = 0
    for lo, hi in zip(spans[:-1], spans[1:], strict=True):
        if hi - lo < 2:
            continue
        block = order[lo:hi]
        kinds = code[block]
        cuts = np.r_[0, np.where(np.diff(kinds))[0] + 1, len(block)]
        single = []
        for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
            part = block[start:stop]
            if len(part) == 1:
                single.append(part[0])
            else:
                donor[part] = np.roll(part, -1)
        if len(single) > 1:
            donor[single] = np.roll(single, -1)
        elif single:
            lone = single[0]
            eligible = block[block != lone]
            j = eligible[np.argmax(adduct[eligible] == adduct[lone])]
            donor[lone], donor[j] = donor[j], lone
        optimum += len(block) - len(single) - int(len(single) == 1)
    eligible = np.repeat(np.diff(spans) > 1, np.diff(spans))
    moved = donor != ids
    matched = moved & (code == code[donor])
    require(
        np.array_equal(np.sort(donor), ids)
        and np.array_equal(group[donor], group)
        and np.array_equal(moved[order], eligible)
        and matched.sum() == optimum,
        "donor reused, foreign, unmatched or nonoptimal",
    )
    return Assignment(donor, matched, moved & (adduct == adduct[donor]))


def pairing(menu):
    ions = rel_ions.load_receiver()
    require(np.array_equal(menu.owners, ions.owners), "changed ion axis")
    return rotate(menu.bits.bank.group, *acquisition(ions))


def binding(menu, assignment):
    return dict(
        schema="casmi.discovery.rel-switch.v1",
        base=ISSUE,
        fit=FIT,
        upstream=rel_reader_issue.binding(FIT),
        arms=list(NEW),
        menu=menu.sha256,
        owners=data.sha(menu.owners),
        keys=data.sha(menu.sid),
        energy=data.sha(menu.scores),
        groups=data.sha(menu.bits.bank.group),
        donor=data.sha(assignment.source),
        matched=data.sha(assignment.matched),
        adduct=data.sha(assignment.adduct),
        exchanged=int(assignment.exchanged.sum()),
        equal_scan=int(assignment.matched.sum()),
        equal_adduct=int(assignment.adduct.sum()),
        producer=data.digest(__file__),
        allow_promotion=False,
    )


def check(logits, null, menu, base, assignment):
    require(
        logits.dtype == null.dtype == np.float32
        and logits.shape == (len(NEW), *menu.sid.shape)
        and null.shape == logits.shape[:2]
        and np.isfinite(null).all()
        and np.isfinite(logits[:, menu.valid]).all()
        and np.isneginf(logits[:, ~menu.valid]).all(),
        "changed intervention support",
    )
    identity = ~assignment.exchanged
    require(identity.any() and assignment.exchanged.any(), "missing exchange controls")
    for i, k in enumerate(("joint", "sites")):
        arm = base.arms.index(k)
        require(
            np.array_equal(logits[i, identity], base.logits[arm, identity])
            and np.array_equal(null[i, identity], base.miss[arm, identity]),
            "single-owner formula changed",
        )


@torch.inference_mode()
def predict(models, table, assignment, base):
    # Use exactly the original query batches, moving only ions and validity.
    batch = rel_reader_issue.BATCH
    source = torch.as_tensor(assignment.source, device="cuda")
    require(
        len(table) == len(source) and models["prior"].prior and not models["joint"].prior,
        "wrong models or query count",
    )
    logits = torch.empty((len(NEW), len(table), rel_issue.DEPTH), device="cuda")
    null = torch.empty(logits.shape[:2], device="cuda")
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(table), batch):
            sl = slice(i, i + batch)
            x = table.batch(sl)
            moved = (table.ions[source[sl]], table.valid[source[sl]], *x[2:])
            if i == 0:
                # Check the full natural batch as well as ion-independence of
                # the graph prior on a genuine exchange. No new fitted weights.
                for name, model, inputs, intervention in (
                    ("joint", "joint", x, "none"),
                    ("sites", "joint", x, "sites"),
                    ("prior", "prior", moved, "none"),
                ):
                    original, outside = models[model].read(*inputs, intervention=intervention)
                    j = base.arms.index(name)
                    require(
                        np.array_equal(original.cpu().numpy(), base.logits[j, sl])
                        and np.array_equal(outside.cpu().numpy(), base.miss[j, sl]),
                        "misaligned replay or prior reads ions",
                    )
            for j, (model, inputs, mode) in enumerate(
                (("joint", moved, "none"), ("joint", moved, "sites"), ("prior", x, "sites"))
            ):
                logits[j, sl], null[j, sl] = models[model].read(*inputs, intervention=mode)
    end.record()
    values = logits.cpu().numpy(), null.cpu().numpy()
    return *values, start.elapsed_time(end) * 1e-3


def publish(scope):
    root = ROOT / "issue"
    require(not root.exists() and not root.is_symlink(), "already issued")
    refit_model.configure()
    start = perf_counter()
    base = rel_reader_issue.load(ISSUE, FIT)
    menu = rel_issue.load_receiver()
    assigned = pairing(menu)
    proof = binding(menu, assigned)
    models = rel_reader_fit.load(FIT)
    table = rel_reader_data.Table("receiver")
    require(
        table.proof["menu"] == menu.sha256 == base.menu
        and table.proof["owners"] == proof["owners"]
        and np.array_equal(table.scores.cpu().numpy(), menu.scores)
        and np.array_equal(table.live.cpu().numpy(), menu.valid),
        "wrong offer prices or order",
    )
    logits, null, compute = predict(models, table, assigned, base)
    check(logits, null, menu, base, assigned)
    require(binding(menu, assigned) == proof, "source changed")
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp) / "issue"
        stage.mkdir()
        for k, v in (("logits", logits), ("miss", null), ("donor", assigned.source)):
            v.tofile(stage / k)
        doc = dict(
            binding=proof,
            logits=data.sha(logits),
            miss=data.sha(null),
            compute_s=compute,
            elapsed_s=perf_counter() - start,
            process=usage.process(),
            scope=scope.report(),
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        (stage / "scores.json").write_bytes(json.dumps(doc, indent=2, allow_nan=False).encode())
        stage.rename(root)
    print("Issued", data.digest(root / "scores.json"), json.dumps(doc, allow_nan=False))


def load(pin):
    root = ROOT / "issue"
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"logits", "miss", "donor", "scores.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "unexpected switch files",
    )
    doc = json.loads(rel_issue._read(root / "scores.json", pin, 16384))
    base = rel_reader_issue.load(ISSUE, FIT)
    menu = rel_issue.load_receiver()
    assigned = pairing(menu)
    proof = binding(menu, assigned)
    require(doc["binding"] == proof and base.menu == menu.sha256, "changed exchange binding")
    raw = rel_issue._read(root / "donor", proof["donor"], assigned.source.nbytes)
    require(assigned.source.tobytes() == raw, "changed pairing")

    def array(name, shape):
        blob = rel_issue._read(root / name, doc[name], 4 * np.prod(shape))
        return np.frombuffer(blob, "<f4").reshape(shape)

    shape = (len(NEW), *menu.sid.shape)
    logits, null = array("logits", shape), array("miss", shape[:2])
    check(logits, null, menu, base, assigned)
    return menu, assigned, base, rel_reader_issue.Tape(menu.sha256, pin, NEW, logits, null)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
