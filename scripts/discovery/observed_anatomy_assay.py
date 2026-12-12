"""Read fixed-composition assay interventions and same-pool chemistry diagnostics."""

from __future__ import annotations

import argparse
import json
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
from numba import njit

from casmi import chem, metric, usage
from casmi.structure.graph import graph_cache
from scripts.discovery import observed_anatomy as study
from scripts.discovery import observed_anatomy_scan as scan
from scripts.discovery import observed_issue as issue
from scripts.discovery import observed_issue_release as release
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_sites
from scripts.discovery.refit_model_data import require

FIT = "68505e62593d54440980ed9c8b84cb386989dd8bd3884ee5b29af94ce9a20f91"
SCORES = "c3998a97ef631a733085bfd055c8d007afa85dd99ce01e84e82451849e338e49"
E = chem.ELEMENT_INDEX
F, CL, BR, IODINE, S, N, OXYGEN = map(E.__getitem__, ("F", "Cl", "Br", "I", "S", "N", "O"))


@njit(cache=True)
def descriptors(row, offsets, atoms):
    out = np.zeros((len(row), 7), np.int16)
    for j in range(len(row)):
        i = row[j]
        for k in range(offsets[i], offsets[i + 1]):
            element = atoms[k, 0]
            out[j, 0] += 1
            out[j, 1] += atoms[k, 4]
            out[j, 2] += atoms[k, 5] > 0
            out[j, 3] += element == N
            out[j, 4] += element == OXYGEN
            out[j, 5] += element == S
            out[j, 6] += element in (F, CL, BR, IODINE)
    return out


def chemistry(role, x, t, profile):
    store = graph_cache()
    require(
        store.root.name == rel_sites.GRAPH
        and data.digest(store.root / "database.json") == rel_sites.DATABASE,
        "different physical graph layout",
    )
    arrays = store.columns()
    offsets = arrays["atom_off"]
    atoms = arrays["atom"]
    root = issue.ROOT / role / "issue"
    pin = release.PINS[role][1]
    doc = issue.read_receipt(root / "scores.json", pin)
    z = issue.round_grade_issue.open_prices(root, pin, doc["binding"])
    before = perf_counter()
    order = np.argsort(x.group)
    if profile:
        order = order[np.linspace(0, len(order) - 1, 64, dtype=int)]
    result = [None] * len(x.owner)
    last = -1
    count = 0
    seen = 0
    for i in order:
        j = x.group[i]
        if j != last:
            a, b = x.off[j : j + 2]
            sid = x.physical[a:b]
            v = descriptors(sid, offsets, atoms)
            require(
                (v[:, 0] > 0).all() and (v[:, [0, 3, 4, 5, 6]] == v[0, [0, 3, 4, 5, 6]]).all(),
                "formula mismatch",
            )
            count += len(sid)
            seen += len(sid)
            last = j
        p = x.target[i]
        scores = z[0, x.original[i] : x.original[i] + len(sid)]
        leader = scores.argmax()
        nr, ar, ring, n, o, s, halogen = map(int, v[p])
        require(t["sid"][int(i)] == sid[p] and t["winner"][int(i)] == sid[leader], "different authority")
        arom = v[:, 1]
        has_arom = arom > 0
        same = arom == ar
        match_ring = v[:, 2] == ring
        mask = same & match_ring
        above, tie = metric.place(scores, scores[p])

        def oracle(g, above=above, tie=tie):
            return float(
                metric.expected_rr(np.array([(above & g).sum()]), np.array([(tie & g).sum() - 1]))[0]
            )

        result[i] = dict(
            atoms=nr,
            arom=ar,
            ring=ring,
            nitrogen=n,
            oxygen=o,
            sulfur=s,
            halogen=halogen,
            arom_frac=ar / nr,
            hetero_frac=(n + o + s + halogen) / nr,
            winner_arom=int(arom[leader]),
            winner_ring=int(v[leader, 2]),
            rival_arom=float(arom.mean()),
            any_arom_pool=float(has_arom.mean()),
            equal_arom_pool=float(same.mean()),
            equal_arom_ring_pool=float(mask.mean()),
            oracle_arom=oracle(same),
            oracle_arom_ring=oracle(mask),
            oracle_binary=oracle(has_arom == bool(ar)),
        )
        if count >= 500000:
            atoms._mmap.madvise(mmap.MADV_DONTNEED)
            offsets._mmap.madvise(mmap.MADV_DONTNEED)
            count = 0
    print(
        role,
        "physically examined",
        seen,
        "groups",
        len(np.unique(x.group[order])),
        perf_counter() - before,
        flush=True,
    )
    return pl.DataFrame([r for r in result if r is not None])


def assay(x, higher, tied, winner):
    n = len(x.owner)
    rr = metric.expected_rr(higher, tied) * x.live
    out = {}
    for j, key in enumerate(scan.KINDS[:-1]):
        mask = x.kind == j
        require(np.array_equal(x.local[mask], np.arange(n)), "wrong intervention ordering")
        out[key] = rr[mask]
        out[f"{key}_retained"] = x.live[mask]
    raw = x.kind == len(scan.KINDS) - 1
    ids = x.local[raw]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    require(np.array_equal(ids[starts], np.arange(n)), "an owner lost all acquisitions")
    out["single_best"] = np.maximum.reduceat(rr[raw], starts)
    out["single_average"] = np.add.reduceat(rr[raw], starts) / np.bincount(ids)
    out["single_first"] = rr[raw][starts]
    out["single_count"] = np.bincount(ids)
    out["pooled_paid"] = out["pooled"] > 0
    out["single_paid"] = out["single_best"] > 0
    out["single_hits"] = np.add.reduceat((rr[raw] > 0).astype(int), starts)
    out["agree_pool"] = np.add.reduceat((winner[raw] == winner[:n][ids]).astype(int), starts) / np.bincount(
        ids
    )
    # Take the first acquisition of the declared condition irrespective of the answer.
    out["ce40_count"] = np.bincount(x.local[x.p40], minlength=n)
    out["ce40"] = np.full(n, np.nan)
    matched, ix = np.unique(x.local[x.p40], return_index=True)
    out["ce40"][matched] = rr[x.p40][ix]
    return pl.DataFrame(out)


def assemble(role, profile):
    a = study.ROOT / "fit"
    fit = issue.read_receipt(a / "receipt.json", FIT)
    path = a / f"{role}.parquet"
    require(data.digest(path) == fit["outputs"][role], "changed neighborhood")
    t = pl.read_parquet(path)
    raw = scan.ROOT / "scores"
    doc = issue.read_receipt(raw / "receipt.json", SCORES)
    x, _, _ = scan.open_role(role, doc["projection"])
    require(
        np.array_equal(t["owner"].to_numpy(), x.owner)
        and data.digest(raw / f"{role}.npz") == doc["roles"][role]["sha256"],
        "shifted ownership",
    )
    with np.load(raw / f"{role}.npz", allow_pickle=False) as z:
        measures = assay(x, **z)
    require(np.allclose(t["within_rr"], measures["pooled"], atol=1e-10), "changed original credit")
    graph = chemistry(role, x, t, profile)
    if not profile:
        return t.hstack(measures).hstack(graph)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("profile", "measure"))
    args = p.parse_args()
    profile = args.command == "profile"
    root = study.ROOT / "assay"
    require(not root.exists() and not root.is_symlink(), "already issued")
    with usage.Scope() as scope, TemporaryDirectory(dir=study.ROOT) as tmp:
        stage = Path(tmp) / "assay"
        stage.mkdir()
        outputs = {}
        for role in study.PINS:
            t = assemble(role, profile)
            if profile:
                continue
            path = stage / f"{role}.parquet"
            t.write_parquet(path)
            outputs[role] = data.digest(path)
        if not profile:
            doc = dict(
                fit=FIT,
                interventions=SCORES,
                issuer=data.digest(__file__),
                outputs=outputs,
                usage=usage.process(),
                scope=scope.report(),
                allow_promotion=False,
            )
            (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
            stage.rename(root)
            print("Read", data.digest(root / "receipt.json"))
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
