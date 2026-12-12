"""Apply the TRAIN mass frontier to raw historical queries and a globally masked index."""

import json

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.e2s.isomers import formula_keys
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import precursor_rescue as source
from scripts.discovery import raw_gate as gate
from scripts.discovery.refit_model_data import require

BASE = "16efb6e17a12dd88e0ed399b121493763bbf139f7919bdb4a181becb36b6b454"


def masked():
    pin = source.PINS["catalogue_exclusions_sha256"]
    policy = json.loads(source.checked(source.INPUTS / "catalogue.json", pin).read_bytes())
    grid = gate.Grid.load()
    require(policy["sha256"]["isomers/group_mass.npy"] == gate.MASS_PIN, "different inventory")
    off = gate.groups._read("group_off")
    banned = np.array(policy["isomer_rows"], np.int64)
    g = np.searchsorted(off, banned, side="right") - 1
    used = g[(banned - off[g]) < grid.reps[g]]
    reps = grid.reps.astype(np.int64)
    np.subtract.at(reps, used, 1)
    require((reps >= 0).all() and np.all(np.diff(banned) > 0), "invalid exclusion")
    return gate.Grid(grid.mass, reps, grid.formula)


def propose(grid, bags):
    centers = []
    all_h = []
    wide = []
    for i, b in enumerate(bags):
        declared = []
        for h in source.hypotheses(b):
            row = (i, h.neutral_mass, h.elem_filter)
            all_h.append(row)
            if not h.is_alt:
                declared.append(row)
        wide.append(len(b.scans) == 1 or len(b.neutral_mass_clusters) > 1)
        centers.extend(declared)
    wide = np.array(wide)
    n = len(grid.mass)
    raw, err = gate.windows(grid, centers)
    narrow = gate.windows(grid, centers, 5, 0.001)[0]
    raw_choices = dict(
        declared=raw,
        narrow=narrow,
        policy=gate.windows(grid, all_h)[0],
        selective=np.sort(np.r_[raw[wide[raw // n]], narrow[~wide[narrow // n]]]),
    )
    visible = {k: c[grid.reps[c % n] > 0] for k, c in raw_choices.items()}
    kept = grid.reps[raw % n] > 0
    eligible = raw[kept]
    for method, cost in (
        ("near", err[kept]),
        ("size", 0.5 * err[kept] ** 2 - np.log(grid.reps[eligible % n])),
    ):
        ranks = gate.heads(eligible, cost, n)
        for k in (1, 3, 5):
            visible[f"{method}{k}"] = eligible[ranks <= k]
    return raw_choices, visible


def evaluate(grid, bags, raw, visible):
    frame = pl.read_parquet(source.checked(source.OWNERS, source.OWNER_SHA)).filter(pl.col("cell") != "extra")
    lookup = {source.opaque(r["uid"]): r for r in frame.iter_rows(named=True)}
    require(
        set(lookup) == {b.molecule_id for b in bags} and len(bags) == len(lookup) == 845, "different owners"
    )
    labels = [lookup[b.molecule_id] for b in bags]
    v = np.stack([chem.formula_vector(chem.parse_formula(r["formula"])) for r in labels])
    k = formula_keys(v)
    key = gate.groups._read("formula_key")
    group = gate.groups._read("formula_group")
    g = group[np.minimum(np.searchsorted(key, k), len(key) - 1)]
    exists = (v == grid.formula[g]).all(1)
    n = len(grid.mass)
    target = np.arange(len(bags)) * n + g
    admitted = {name: np.isin(target, codes, assume_unique=True) & exists for name, codes in raw.items()}
    old = np.array([r["declared_formula"] for r in labels])
    require(np.array_equal(old & exists, admitted["declared"]), "policy drift")
    hits = {name: np.isin(target, codes, assume_unique=True) & exists for name, codes in visible.items()}
    tims = np.array([r["instrument"].lower() == "timstof" for r in labels])
    c3 = np.array([r["cell"] == "C3" for r in labels])
    pub = np.array([r["pool"] == "pub" for r in labels])
    covered = exists & (grid.reps[g] > 0)
    policy = {}
    for name, mask in dict(
        all=np.ones(len(bags), bool), tims=tims, other=~tims, members=~c3, masked=c3, pub=pub
    ).items():
        policy[name] = dict(
            n=int(mask.sum()),
            has_formula=int((mask & exists).sum()),
            visible=int((mask & covered).sum()),
            hits={t: int((mask & ok).sum()) for t, ok in hits.items()},
            compared={t: int(grid.reps[c[mask[c // n]] % n].sum()) for t, c in visible.items()},
            hidden={t: int((mask & ok & ~covered).sum()) for t, ok in admitted.items()},
        )
    missed = hits["declared"] & ~hits["narrow"]
    examples = []
    for i in np.flatnonzero(missed):
        b = bags[i]
        r = labels[i]
        examples.append(
            dict(
                uid=r["uid"],
                cell=r["cell"],
                instrument=b.instrument,
                formula=r["formula"],
                target_mass=float(grid.mass[g[i]]),
                centers=b.neutral_mass_clusters,
                ppm=float(r["raw_ppm"]),
                adduct=b.adduct,
                pmz=b.precursor_mz,
                widens=bool(hits["selective"][i]),
                historical_hit=r["final_hit"],
            )
        )
    return dict(groups=policy, examples=examples)


def main():
    source.checked(gate.ROOT / "grade.json", BASE)
    with usage.Scope() as scope:
        grid = masked()
        bags = source.load_test_bags(
            source.checked(source.INPUTS / "test.parquet", source.PINS["test_sha256"])
        )
        raw, visible = propose(grid, bags)
        sha = {k: grammar.sha(v) for k, v in visible.items()}
        print("Routes", sha, flush=True)
        report = evaluate(grid, bags, raw, visible)
    report.update(
        sha=sha,
        source=grammar.digest(__file__),
        base=BASE,
        pins=source.PINS,
        owners=source.OWNER_SHA,
        allow_promotion=False,
        scope=scope.report(),
        process=usage.process(),
    )
    grammar.stamp(gate.ROOT / "historical.json", report)
    print(report["groups"], report["process"], report["scope"])


if __name__ == "__main__":
    main()
