"""One receptor-free projection for each active neutral part, reusing verified terminal bits."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import fit_structure_issue_release as structure
from scripts.discovery import inverse_writer as io
from scripts.discovery import rel_completion_branch_partition as receipt
from scripts.discovery import rel_completion_raw_lex as cache
from scripts.discovery import valence_assembly as va
from scripts.discovery import valence_assembly_bank as market
from scripts.discovery import valence_assembly_graph as graph
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = va.ROOT / "caps"
BANK = "21b70ec19cfe0f1fc4dc18e5db519d15a0aa35f2564d5ceb6c6afac90efcf503"
VOCAB = "75dd04dcb93b4d0e928299de1547f1c2eac56fc3802b1431dd3b817efac07a50"
# Each count reserves one exclusive borrow bit for exact subset comparisons.
WIDTHS = np.array([6, 7, 4, 5, 2, 3, 6, 3, 2, 2], np.int64)
BASIS = 1 << np.r_[0, np.cumsum(WIDTHS + 1)[:-1]]
MASK = int((BASIS << WIDTHS).sum())


def formula(x):
    require((x >= 0).all() and (x[:, :10] < (1 << WIDTHS)).all() and not x[:, 10:].any(), "foreign inventory")
    return np.asarray(x[:, :10], np.int64) @ BASIS


def subset(target, parts):
    return (((target | MASK) - parts) & MASK) == MASK


def binding():
    return dict(
        role="fit",
        bank=BANK,
        source=market.binding(),
        allow_promotion=False,
        allow_evaluation=False,
        roster=receipt.PREVIOUS,
        fit=structure.OOF,
        terminal=VOCAB,
        issuer=io.digest(__file__),
        graph=io.digest(graph.__file__),
        projection=io.digest(graph.descriptor.__file__),
        lex=io.digest(cache.__file__),
    )


def observations():
    profile = receipt.pilot.read("profile", receipt.PREVIOUS)
    layout = receipt.inputs.read("profile", receipt.pilot.PROFILE)
    require(
        profile["features"] == receipt.pilot.PROFILE
        and profile["binding"]["teacher"]["fit"] == structure.OOF,
        "unrelated query authority",
    )
    with np.load(
        checked(receipt.inputs.ROOT / "profile" / "axes.npz", layout["axes"]), allow_pickle=False
    ) as f:
        who = f["who"].astype(np.int64)
    require(
        len(who) == 3329 and len(np.unique(who)) == len(who) and (who >= 0).all() and (who < va.N).all(),
        "changed observation assignments",
    )
    path = checked(receipt.pilot.ROOT / "profile" / "queries", profile["queries"])
    q = np.memmap(path, mode="c", dtype="<f4").reshape(len(who), 10240)
    return who, q


def load(pin):
    doc = read_receipt(ROOT / "receipt.json", pin)
    require(doc["binding"] == binding(), "foreign cap features")
    with np.load(checked(ROOT / "plan.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f), doc


def matrices(doc):
    old = cache.proxy.verified()
    cap = cache.source.read_receipt(cache.LEX / "receipt.json", VOCAB)
    require(cap["binding"] == cache.binding(), "changed cap supplier")
    extra = np.memmap(
        checked(cache.LEX / "additional.u8", cap["additional"]), mode="c", dtype=np.uint8
    ).reshape(-1, graph.WIDTH)
    new = np.memmap(checked(ROOT / "new.u8", doc["new"]), mode="c", dtype=np.uint8).reshape(-1, graph.WIDTH)
    return old, extra, new


def reference(keys, table):
    # No reference frequencies, donor identities or measurements are consumed.
    cap = cache.source.read_receipt(cache.LEX / "receipt.json", VOCAB)
    require(cap["binding"] == cache.binding(), "foreign projection")
    path = checked(cache.LEX / "donors.npz", cap["donors"])
    with np.load(path, allow_pickle=False) as f:
        names = {
            row[:n].tobytes(): int(index)
            for row, n, index in zip(f["key"], f["length"], f["reference"], strict=True)
        }
    return np.fromiter((names.get(va.key(table, j).tobytes(), -(2**31)) for j in keys), np.int32, len(keys))


@njit(cache=True)
def uses(target, unique):
    count = np.zeros(len(unique), np.int32)
    for k in range(len(unique)):
        j = unique[k]
        for t in target:
            if ((t | MASK) - j) & MASK == MASK and j < t:
                count[k] += 1
    return count


def align(table, bank, who):
    have = bank["inventory"]
    distinct = (bank["arity"] >= 1) & (bank["arity"] <= 3) & (have[:, -1] == 0)
    original = np.flatnonzero(distinct)
    counts = bank["counts"][:, original]
    mass = formula(have[original, :16])
    unique, index = np.unique(mass, return_inverse=True)
    target = formula(table["formula"][who])
    role = table["route"][who]
    frequencies = np.stack([uses(target[role == r], unique) for r in (0, 1)])[:, index.ravel()]
    ok = (counts > 0) & (frequencies > 0)
    available = ok.any(0)
    ordered = original[available]
    widths = (ok * frequencies).sum(1)
    return dict(
        who=who,
        slot=ordered,
        keys=bank["keys"][ordered],
        target=target,
        mass=mass[available],
        role=role,
        arity=bank["arity"][ordered],
        eligible=ok[:, available],
        widths=widths,
        atom_count=table["data"][table["off"][bank["keys"][ordered]]],
    )


def run(root):
    who, _ = observations()
    table = va.load(market.ARCHIVE)
    bank = market.load(BANK)
    plan = align(table, bank, who)
    keys = plan["keys"]
    references = reference(keys, table)
    fresh = references == -(2**31)
    require(np.all(fresh[plan["arity"] >= 2]), "nonterminal cap reuse")
    new = graph.project_caps(table["data"], table["off"], keys[fresh])
    with (root / "new.u8").open("xb") as f:
        new.tofile(f)
    # Distinguish the two archives and the new shard by explicit source and local address.
    plan["source"] = np.where(fresh, 2, references < 0).astype(np.uint8)
    references[fresh] = np.arange(fresh.sum(), dtype=np.int32)
    plan["reference"] = np.where(references >= 0, references, -1 - references)
    with (root / "plan.npz").open("xb") as f:
        np.savez(f, **plan)
    return dict(
        binding=binding(),
        sha=io.digest(root / "plan.npz"),
        new=io.digest(root / "new.u8"),
        sources=np.bincount(plan["source"]).tolist(),
        eligible=plan["eligible"].sum(1).tolist(),
        widths=plan["widths"].tolist(),
        routes=np.bincount(plan["role"]).tolist(),
        arities=np.bincount(plan["arity"]).tolist(),
    )


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        out = Path(folder) / "release"
        out.mkdir()
        with usage.Scope() as scope:
            doc = run(out)
        doc.update(scope=scope.report(), usage=usage.process())
        print({k: v for k, v in doc.items() if k != "binding"})
        io.stamp(out / "receipt.json", doc)
        out.rename(ROOT)
