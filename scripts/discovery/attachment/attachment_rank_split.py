"""Fit-only connected groups and registered rooted part pairs. No evaluation-arm lookup."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import ELEMENT_MASSES, tanimoto
from casmi.eval.transfer import checked
from casmi.retrieval.reflib_v2 import (
    COPY_ADDUCT_DELTAS_NEG,
    COPY_ADDUCT_DELTAS_POS,
    COPY_ADDUCT_TOL,
    COPY_PREC,
    Reflib,
    is_query_copy_mask,
)
from casmi.structure.certify import certificate, csr_of
from casmi.usage import Scope, process
from scripts.discovery import far_panel_release as release
from scripts.discovery import far_proposer as proposer
from scripts.discovery import far_proposer_contacts as contacts
from scripts.discovery import far_proposer_grammar as grammar
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.lineage import cached_bits

ROOT = Path("data/tmp/discovery_attachment_rank_20261211")
INDEX = ROOT / "cuts.npz"
RECEIPT = ROOT / "cuts.json"
CONTACT = "e0d06b9ffb27ae0e9a0513baaec6de4680d1c9106ac7630269a442e66bf0171f"


class Components:
    def __init__(self, n):
        self.links = list(range(n))

    def root(self, i):
        while self.links[i] != i:
            self.links[i] = self.links[self.links[i]]
            i = self.links[i]
        return i

    def merge(self, a, b):
        a, b = self.root(int(a)), self.root(int(b))
        self.links[max(a, b)] = min(a, b)

    def common(self, groups):
        first = {}
        for i, values in enumerate(groups):
            for key in values:
                if key is not None and key != "":
                    self.merge(i, first.setdefault(key, i))

    def ids(self):
        return np.array([self.root(i) for i in range(len(self.links))], np.int32)


def balance(family, names, k=4):
    ids, counts = np.unique(family, return_counts=True)
    loads = np.zeros(k, int)
    assignment = np.full(len(names), -1, int)
    tie = [hashlib.sha256(str(names[int(i)]).encode()).digest() for i in ids]
    for g in sorted(range(len(ids)), key=lambda i: (-counts[i], tie[i])):
        block = int(loads.argmin())
        assignment[ids[g]] = block
        loads[block] += counts[g]
    return assignment[family]


def copy_edges(scans, owner):
    """Use the same physical duplicate rule and mass windows as the compact release."""
    query = release.observed(scans)
    bank = release.library(scans)
    bank._sims = Reflib._sims.__get__(bank)
    for neg, deltas in ((False, COPY_ADDUCT_DELTAS_POS), (True, COPY_ADDUCT_DELTAS_NEG)):
        pool = np.flatnonzero(bank.is_neg == neg)
        order = pool[np.argsort(bank.precursor_mz[pool])]
        mz = bank.precursor_mz[order]
        shifts = np.r_[0.0, -deltas, deltas]
        tol = np.full(len(shifts), COPY_ADDUCT_TOL)
        tol[0] = COPY_PREC
        for j in pool:
            center = query.pmz[j] + shifts
            lo = mz.searchsorted(center - tol - 1e-9)
            hi = mz.searchsorted(center + tol + 1e-9)
            choices = np.unique(np.concatenate([order[a:b] for a, b in zip(lo, hi, strict=True) if a < b]))
            # Run both directions since the reference and query implementations differ.
            choices = choices[owner[choices] != owner[j]]
            for other in choices[is_query_copy_mask(bank, query, choices, scan_idx=int(j))]:
                yield int(owner[j]), int(owner[other])


def split(owners, scans):
    ids = owners["molecule_id"]
    meta = json.loads(checked(release.ROOT / "population.json", release.POPULATION).read_bytes())
    path = checked(release.ROOT / "population.parquet", meta["population"]["sha256"])
    fit = (
        pl.scan_parquet(path)
        .filter(pl.col("opaque").is_in(ids.implode()))
        .select("opaque", "closure", "skeleton", "scaffold", "family_id")
        .sort("opaque")
        .collect()
    )
    require(fit["opaque"].equals(ids) and len(ids) == 4492, "fit-only projection changed")
    union = Components(len(ids))
    counts = {}
    union.common(fit["closure"])
    counts["alias"] = int(np.unique(union.ids()).size)
    for name, source in (
        ("truth_key", owners),
        ("family_id", fit),
        ("skeleton", fit),
        ("scaffold", fit),
        ("truth_formula", owners),
    ):
        union.common([x] for x in source[name])
        counts[name] = int(np.unique(union.ids()).size)
    bits = cached_bits(owners["smiles"])
    for hi in range(len(bits), 0, -256):
        lo = max(0, hi - 256)
        row, col = np.nonzero(tanimoto(bits[lo:hi], bits[:hi]) >= release.THRESHOLD)
        for i, j in zip(row + lo, col, strict=True):
            if j < i:
                union.merge(i, j)
    counts["similarity"] = int(np.unique(union.ids()).size)
    groups, owner = proposer.owner_index(scans)
    require(groups.equals(ids) and scans["spectrum_id"].is_unique().all(), "invalid fit scans")
    copies = {tuple(sorted(p)) for p in copy_edges(scans, owner)}
    for i, j in copies:
        union.merge(i, j)
    family = union.ids()
    fold = balance(family, ids)
    counts["copy"] = int(np.unique(family).size)
    return (
        family,
        fold,
        dict(
            components=counts,
            copy_owner_pairs=len(copies),
            max_family=int(np.bincount(family).max()),
            blocks=np.bincount(fold).tolist(),
        ),
    )


def parent_code(graph):
    atoms, ends, feat = graph
    label = atoms[:, 0] | atoms[:, 2] << 4 | (atoms[:, 3] + 16) << 8 | atoms[:, 4] << 14
    code = certificate(label, *csr_of(len(atoms), ends, feat[:, 0]))
    require(len(code) > 0, "unresolved parent")
    return code.tobytes()


def witnesses(owners, table):
    """A neutral rooted part and its mass complement identify a registered bridge.

    Resolve ambiguous complements by exact parent identity. Omit whole
    drawings with a hydrogen removed. Keep unique conditional tasks.
    """
    ids, part = contacts.incidences(table)
    observed = np.load(checked(contacts.MASK, CONTACT), allow_pickle=False)
    require(len(observed) == len(ids), "wrong contact tape")
    order = np.argsort(ids, kind="stable")
    off = np.r_[0, np.bincount(ids, minlength=len(owners)).cumsum()]
    raw = table["drawing"].to_list()
    sizes = np.fromiter((int.from_bytes(s[:4], "little") for s in raw), int)
    mass = table["mass"].to_numpy()
    atom = table["atom"].to_numpy()
    rows, counts = [], Counter()
    for i, graph in enumerate(grammar.drawings(owners["smiles"])):
        require(graph is not None, "missing fit graph")
        atoms = graph[0]
        if atoms[:, 3].sum():
            counts["charged_parent"] += 1
            continue
        n = len(atoms)
        parent = ELEMENT_MASSES[atoms[:, 0]].sum() + atoms[:, 2].sum() * ELEMENT_MASSES[1]
        record = order[off[i] : off[i + 1]]
        sides = part[record]
        a = sides[(2 * sizes[sides] >= n) & (sizes[sides] < n)]
        counts["larger"] += len(a)
        keep = (sizes[a] >= 6) & (sizes[a] <= 63)
        counts["size_out"] += int((~keep).sum())
        a = a[keep]
        if not len(a):
            continue
        masks = observed[record]
        match = (np.abs(mass[sides][None, :] + mass[a][:, None] - parent) < 1e-7) & (
            sizes[sides][None, :] + sizes[a][:, None] == n
        )
        match &= ((masks[None, :] >> atom[a][:, None]) & 1) != 0
        match &= ((masks[np.searchsorted(sides, a)][:, None] >> atom[sides][None, :]) & 1) != 0
        ref = None
        for x, good in zip(a, match, strict=True):
            b = sides[good]
            require(len(b), "no complement")
            if len(b) > 1:
                counts["ambiguous"] += 1
                if ref is None:
                    ref = parent_code(graph)
                b = [k for k in b if proposer.identity(raw[x], raw[k]) == ref]
                require(len(b), "no exact rooted pair")
            for y in b:
                rows.append((i, int(x), int(y)))
    return np.array(rows, np.int32).reshape(-1, 3), dict(counts)


def load_fit():
    table = grammar.load_index(grammar.BASE, proposer.INDEX_SHA)
    owners = pl.read_parquet(checked(grammar.FIT / "owners.parquet", grammar.OWNER_SHA))
    scans = pl.read_parquet(checked(grammar.FIT / "scans.parquet", grammar.SCAN_SHA))
    return owners, scans, table


def prepare():
    owners, scans, table = load_fit()
    family, fold, support = split(owners, scans)
    print("split", support, process(), flush=True)
    cuts, counts = witnesses(owners, table)
    require(len(cuts) == len(np.unique(cuts, axis=0)), "repeated cut")
    np.savez(INDEX, family=family, fold=fold, cuts=cuts)
    return {
        "support": support,
        "counts": counts,
        "questions_before_symmetry": len(cuts),
        "owners_before_symmetry": len(np.unique(cuts[:, 0])),
        "scans": len(scans),
        "index": sha(INDEX),
        "grammar": proposer.INDEX_SHA,
        "contacts": CONTACT,
        "split_source": sha(Path(__file__)),
    }


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    require(not INDEX.exists() and not RECEIPT.exists(), "existing split")
    with Scope() as usage:
        result = prepare()
    result.update(process=process(), scope=usage.report())
    with RECEIPT.open("x") as f:
        f.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(sha(RECEIPT), result)
