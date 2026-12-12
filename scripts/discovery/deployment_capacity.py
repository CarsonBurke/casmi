"""Price a separate production-only B4 supplement, behind opaque role controls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.e2s import isomers
from scripts.discovery import external_prior as base
from scripts.discovery import external_prior_attribution as attr
from scripts.discovery import external_prior_family as family
from scripts.discovery import fit_projection, observed_search
from scripts.discovery import multiplex_custody as aliases
from scripts.discovery import multiplex_measurements as multiplex
from scripts.discovery import prospective_families as graph
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_deployment_measurements_20261212")
INDEX = observed_search.CATALOGUE
AXIS = {
    INDEX / "formula_key.npy": "5091c6f83561a8d0c055ab82ae934c2868a2f44fe9ec3c1ead54c8a54c5dc71d",
    INDEX / "formula_group.npy": "7ef44a5a6a8ebc5680fd794bed22a8eb0f51d18aac7fe4c930dbecb8762b765c",
    **{INDEX / f"group_{k}.npy": observed_search.PINS[k] for k in ("formula", "rep")},
}
LEDGER = {
    attr.INDEX: attr.INDEX_SHA,
    **{p: base.c.PINS[p] for p in (base.c.MIRRORS, base.c.COPIES)},
}


def public_sources():
    family.verify()
    for p, pin in LEDGER.items():
        multiplex.file(p, pin)
    return dict(
        inputs=family.sources(),
        ledger={str(k): v for k, v in LEDGER.items()},
        fit=fit_projection.PAIRS_SHA,
        code={m.__name__: sha(m.__file__) for m in (aliases, graph, multiplex, isomers, chem)},
        producer=sha(__file__),
    )


def source_rows():
    public = pl.read_parquet(
        base.LIB / "meta.parquet",
        columns=["mol_id", "lib", "domain", "adduct", "mode", "high_res", "n_peaks"],
    )
    licensed = pl.read_parquet(family.B4 / "scan_meta.parquet").rename({"scan_id": "scan"})
    licensed = licensed.sort("scan")
    rows = licensed["scan"].to_numpy()
    require(
        len(public) == base.N and len(rows) == 1547387 and rows[-1] < base.N and np.all(rows[1:] > rows[:-1]),
        "unexpected physical axis",
    )
    native = public[rows]
    require(
        native["high_res"].all()
        and native["n_peaks"].min() > 0
        and all(native[k].equals(licensed[k]) for k in ("mol_id", "lib", "domain", "adduct")),
        "physical source drift",
    )
    return public["mol_id"].to_numpy(), native.with_columns(licensed["scan"])


def eligible_formula(names, charge):
    """Map composition before seeing the catalogue. Never drop a valid missing composition."""
    words, ix = np.unique(names, return_inverse=True)
    words = words.tolist()
    matrix = np.zeros((len(words), len(chem.ELEMENTS)), np.int16)
    for j, text in enumerate(words):
        counts = chem.parse_formula(text)
        if (
            counts
            and min(counts.values()) > 0
            and max(counts.values()) <= 32767
            and not ("+" in text or "-" in text)
            and set(counts) <= set(chem.ELEMENTS)
        ):
            matrix[j] = chem.formula_vector(counts)
    vectors = matrix[ix]
    return vectors, vectors.any(axis=1) & (charge == 0)


def ledger(mol):
    """Known acquisition aliases on *all* siblings, including discarded and contradictory rows."""
    prefix = mol[: base.ROW]
    mirror = np.load(base.c.MIRRORS, mmap_mode="r", allow_pickle=False)
    with np.load(base.c.COPIES, allow_pickle=False) as p:
        scan = p["scan"]
        roots = p["root"]
    rejected = pl.read_parquet(attr.INDEX, columns=["scan_id", "mol_id", "cluster_id"])
    require(
        len(mirror) >= len(prefix)
        and len(roots) == len(scan)
        and min(scan.min(), roots.min()) >= 0
        and max(scan.max(), roots.max()) < len(prefix)
        and rejected["scan_id"].max() < len(mol)
        and np.array_equal(mol[rejected["scan_id"].to_numpy()], rejected["mol_id"].to_numpy()),
        "misaligned physical acquisition ledger",
    )
    return [
        graph.links(prefix, mirror[: len(prefix)]),
        graph.links(prefix[scan], roots),
        graph.links(rejected["mol_id"].to_numpy(), rejected["cluster_id"].to_numpy()),
    ]


def merge(group, links):
    return graph.closure(len(group), [graph.links(np.arange(len(group)), group), *links])


def metric_axis(canonical, vectors, allowed):
    """Reject every inconsistent key, even when the conflicting drawing has no permitted scan."""
    _, first, group = np.unique(canonical, return_index=True, return_inverse=True)
    same = (vectors == vectors[first[group]]).all(axis=1)
    return group, ~graph.touches(group, ~allowed | ~same)


def counts(mol, mask, keys, vectors):
    use = mask[mol]
    ids = np.unique(mol[use])
    ix = ids[np.unique(keys[ids], return_index=True)[1]]
    nitrogen = vectors[ix, chem.ELEMENT_INDEX["N"]] == 0
    rich = nitrogen & (vectors[ix, chem.ELEMENT_INDEX["O"]] >= 4)
    return dict(
        scans=int(use.sum()), owners=len(ids), keys=len(ix), no_n=int(nitrogen.sum()), rich=int(rich.sum())
    )


def catalogue(matrix):
    arrays = [np.load(multiplex.file(p, pin), mmap_mode="r", allow_pickle=False) for p, pin in AXIS.items()]
    key, group, formula, rep = arrays
    codes = isomers.formula_keys(matrix)
    at = np.minimum(np.searchsorted(key, codes), len(key) - 1)
    g = group[at]
    valid = (key[at] == codes) & (formula[g] == matrix).all(axis=1)
    return np.where(valid, rep[g], 0).astype(np.int64)


def pricing(keys, formula, rows):
    ids = rows["mol_id"].to_numpy()
    metric, first, size = np.unique(keys[ids], return_index=True, return_counts=True)
    unique, reverse, freq = np.unique(formula[ids[first]], axis=0, return_inverse=True, return_counts=True)
    count = catalogue(unique)
    no_n = unique[:, chem.ELEMENT_INDEX["N"]] == 0
    rich = no_n & (unique[:, chem.ELEMENT_INDEX["O"]] >= 4)
    slices = {}
    for label, ok in (("all", np.ones(len(unique), bool)), ("free", no_n), ("rich", rich)):
        n, repeats = count[ok], freq[ok]
        measured = size[ok[reverse]]
        slices[label] = dict(
            formulas=len(n),
            owners=int(repeats.sum()),
            scans=int(measured.sum()),
            same_composition=int(repeats[repeats > 1].sum()),
            peers=int(np.sum(repeats * (repeats - 1) // 2)),
            multiscan=int((measured > 1).sum()),
            zero_catalogue=int(repeats[n == 0].sum()),
            catalogue=int(n.sum()),
            owner_exposure=int(n @ repeats),
            disjoint24=int(np.minimum(n, 24 * 32).sum()),
            menu128=int(np.minimum(n, 128) @ repeats),
        )
    require(slices["all"]["owners"] == len(metric), "missing owner")
    return dict(
        compositions=slices,
        measurements={
            k: dict(rows.group_by(k).len().sort(k).iter_rows()) for k in ("domain", "adduct", "mode", "lib")
        },
        peaks=int(rows["n_peaks"].cast(pl.Int64).sum()),
    )


def stage(opaque):
    table = base.owners()
    owner, raw = source_rows()
    names = table["smiles"]
    metric = chem._held_keys(names)
    cert, missing = family.skeleton.certificates(names)
    require(not len(missing), "unresolved heavy skeleton")
    vectors, valid = eligible_formula(table["formula"].to_numpy(), table["charge"].to_numpy())
    keys, unambiguous = metric_axis(metric, vectors, valid)
    active = np.zeros(base.SIZE, bool)
    pairs = fit_projection.fit_rows()
    require(np.array_equal(owner[pairs[:, 0]], pairs[:, 1]), "wrong FIT namespace")
    active[pairs[:, 1]] = True
    deny = active | opaque
    aliased, blocked = aliases.hard(table, metric, cert, deny)
    edges = ledger(owner)
    known = merge(aliased, edges)
    final = graph.touches(known, blocked)
    require(final[deny].all() and final[blocked].all(), "incomplete closure")
    ids = raw["mol_id"].to_numpy()
    primary = (raw["lib"] != multiplex.LIB).to_numpy()
    report = {
        "b4": counts(ids, np.ones(len(table), bool), keys, vectors),
        "nonfit": counts(ids, ~active, keys, vectors),
        "custody": counts(ids, ~deny, keys, vectors),
        "aliases": counts(ids, ~blocked, keys, vectors),
        "ledger": counts(ids, ~final, keys, vectors),
        "neutral": counts(ids, ~final & unambiguous, keys, vectors),
        "single": counts(ids[primary], ~final & unambiguous, keys, vectors),
        "components": len(np.unique(known)),
        "edges": [len(e[0]) for e in edges],
    }
    approved = raw.filter(pl.Series(primary & (~final & unambiguous)[ids]))
    return table, owner, keys, vectors, known, final, approved, report


def execute(scope):
    path = ROOT / "capacity.json"
    require(not path.exists(), "capacity already measured")
    proof = public_sources()
    veto = custody()
    _, _, keys, formula, _, _, rows, report = stage(veto)
    print(report, flush=True)
    quote = pricing(keys, formula, rows)
    doc = dict(
        sources=proof,
        axis={str(k): v for k, v in AXIS.items()},
        control=CONTROL,
        counts=report,
        pricing=quote,
        role="deployment_capacity",
        allow_training=False,
        allow_evaluation=False,
        allow_promotion=False,
        process=usage.process(),
        cost=scope.report(),
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(sha(path), quote["compositions"], usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as budget:
        execute(budget)
    print(budget.report())
