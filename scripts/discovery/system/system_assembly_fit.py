"""Apply the historical compact-only learning rule to authenticated deployment vetoes."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import assembly_rank_fit as trained
from scripts.discovery import frozen_assembly_contract as contract
from scripts.discovery import system_donors as donors
from scripts.discovery.far_proposer_grammar import require, sha

ROOT = Path("data/tmp/discovery_system_assembly_20261211")
PARAMS = ROOT / "fit.npz"
PROOF = PARAMS.with_suffix(".json")
CONTRACT = "5c30b16b8210532cf89129c7220f089e611a4cef02e2cad52856fea6f1ccf59a"
MASKS = "63d2ead3ec12c34a8ccab1a0f992de1dfd257d17b689feb4d0439a460d1ffe77"
QUERY = "527e90bf7f1462c9aab735eee377608f2a2b5bff9b8db4fa5d405f1666d14a8e"


def frozen_inputs():
    checked(Path(contract.__file__), CONTRACT)
    require(donors.RELEASE_SHA == MASKS and donors.QUERY_SHA == QUERY, "wrong donor or measurement release")
    return contract.load().bind(trained.PARAMS.read_bytes()), donors.load()


def training_design(old, ids):
    """Replicate fit_one inputs and recover supervision eligibility even for previously absent sources."""
    cohort = trained.cohort
    owners, scans, idx, disjoint, training, deployment = cohort.cohorts()
    doc = json.loads(checked(cohort.sites.split.RECEIPT, cohort.sites.ROLES).read_bytes())
    checked(Path(cohort.sites.split.__file__), doc["split_source"])
    with np.load(checked(cohort.sites.split.INDEX, doc["index"]), allow_pickle=False) as controls:
        fold = controls["fold"]
    require(fold.shape == training.shape and fold.dtype.kind in "iu", "invalid controls")
    base = training & (fold != 0)
    require(
        np.array_equal(ids, owners["molecule_id"].to_numpy())
        and np.array_equal(old.deployment, deployment)
        and np.array_equal(old.eligible, deployment & base),
        "training owner order or eligibility changed",
    )
    formula = owners["truth_formula"].to_list()
    rows = cohort.pair_rows(formula, idx, disjoint, base)
    subset = np.unique(rows)
    graphs, _ = trained.graphs.project(owners["smiles"][subset])
    paths = {i: np.frombuffer(p, np.int64) for i, p in zip(subset, graphs["paths"], strict=True)}
    require(all(len(v) for v in paths.values()), "missing fit structure")
    grouped = scans.partition_by("molecule_id", maintain_order=True)
    design = np.empty((len(rows), trained.evidence.N_FEATURES))
    for i, (a, b) in enumerate(rows):
        if a == b:
            spectrum = trained.evidence.measurements(grouped[a])
        else:
            require(disjoint[idx[a], b] and formula[a] == formula[b], "ineligible contrast")
        design[i] = trained.evidence.features(paths[b], spectrum)
    return base, design, rows, formula


def solve(old, masks, base, design, rows, formula):
    """Verify every old solution first. Never interpolate or fall back between masks."""
    for keep, expected in zip(old.eligible, old.weights, strict=True):
        actual, _ = trained.fit_one(design, rows, keep, formula)
        require(actual.tobytes() == expected.tobytes(), "historical replay mismatch")
    arrays = {k: masks[k] for k in ("deployment", "group", "historical")}
    eligible = arrays["deployment"] & base
    indices = old.indices(arrays["deployment"])
    require(np.array_equal(indices, arrays["historical"]), "untrusted prior index")
    result = np.empty((len(indices), old.weights.shape[1]))
    stats = {}
    for i, index in enumerate(indices):
        if index < 0:
            result[i], stats[str(i)] = trained.fit_one(design, rows, eligible[i], formula)
        else:
            result[i] = old.weights[index]
    arrays.update(eligible=eligible, weights=result)
    missing = old.verify_projection(**arrays, matched=masks["matched"])
    require(missing.tolist() == list(map(int, stats)), "unverified new deployment")
    return arrays, stats


def main():
    require(not PROOF.exists() and not PARAMS.exists(), "existing fit")
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, threadpool_limits(1):
        old, masks = frozen_inputs()
        base, design, rows, formula = training_design(old, masks["owners"])
        arrays, stats = solve(old, masks, base, design, rows, formula)
        np.savez(PARAMS, **arrays)
        with np.load(PARAMS, allow_pickle=False) as f:
            old.verify_projection(**f, matched=masks["matched"])
    report = dict(
        training=contract.FIT,
        issue=contract.ISSUE,
        query=QUERY,
        masks=MASKS,
        parameters=receipt.file_digest(PARAMS),
        contract=CONTRACT,
        builder=sha(Path(__file__)),
        verified=len(old.weights),
        replay="exact bytes",
        unseen=stats,
        eligible=arrays["eligible"].sum(axis=1).tolist(),
        historical=arrays["historical"].tolist(),
        queries=np.bincount(arrays["group"]).tolist(),
        rows=len(design),
        structures=len(np.unique(rows)),
        usage=scope.report(),
        process=usage.process(),
        allow_promotion=False,
    )
    receipt.write(PROOF, report)
    print(sha(PROOF), report)


if __name__ == "__main__":
    main()
