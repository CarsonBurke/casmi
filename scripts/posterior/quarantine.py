"""Find owner-level masked training exposures before candidate reduction.

Run under cpujob as python -m scripts.posterior.quarantine. The resulting
receipt contains indices only for selection. No training identity or donor
metadata enters a candidate tensor.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.posterior import prepare as prep
from scripts.posterior.protocol import TENSORS, verify_group_inputs, verify_inputs

ROOT = Path("data/tmp/rival_attention_20261211/canonical")
SOURCE = Path("data/tmp")
DONOR_POOLS = ("brics_analog_seeds_by_uid", "brics_spec2fp_seeds_by_uid")


def owner_closure(meta: dict, exposed: set[str]) -> set[str]:
    """Include every training view of affected owners, including transitive aliases."""
    owners = {
        u: {mk, meta["truth_ik14_by_uid"][u], meta["uid_to_family"][u].split(":")[-1]}
        for u, mk in meta["truth_key_by_uid"].items()
    }
    require(all(all(keys) for keys in owners.values()), "unknown training identity")
    bad = set(exposed)
    while True:
        identities = {key for u in bad for key in owners[u]}
        expanded = {u for u, keys in owners.items() if keys & identities}
        if expanded == bad:
            return bad
        bad = expanded


def training_order(source: Path, root: Path) -> tuple[list[str], np.ndarray]:
    """Recover and check exact row order, without trusting emitted is_true."""
    panel = pl.read_parquet(source / prep.PANEL, columns=["truth_key", "truth_ik14", "family", "smiles"])
    audit = {}
    frame = prep.train_rows(source, panel, audit)
    require(audit == prep.TRAIN_COUNTS, "changed training exclusions")
    uids = frame["query_id"].unique(maintain_order=True).to_list()
    restored = prep.tensors(frame)
    with np.load(checked(root / "train.npz", TENSORS["train.npz"]), allow_pickle=False) as z:
        for name, a in restored.items():
            require(np.array_equal(z[name], a), f"changed training {name}")
    return uids, restored["target"] < restored["valid"].shape[1]


def candidate_exposures(source: Path, meta: dict, masked: list[str]) -> tuple[int, list[dict]]:
    """Check catalogue candidates on every precursor, including all discarded drawings."""
    candidates = pl.read_parquet(
        source / prep.SPLIT / prep.TRAIN / "assembled_candidates.parquet",
        columns=[*prep.KEY, "smiles", "ik14", "is_alt_precursor_hyp", "is_c3", "is_true", "route"],
    ).filter(pl.col("query_id").is_in(masked))
    require(set(candidates["query_id"]) == set(masked), "lost masked question")
    require(candidates["is_c3"].is_in([0, 1]).fill_null(False).all(), "unassigned source")
    rows = candidates.filter(pl.col("is_c3") == 0)
    targets = (
        pl.read_parquet(source / prep.EXTRA, columns=["eval_uid", "smiles", "truth_key"])
        .filter(pl.col("eval_uid").is_in(masked))
        .sort("eval_uid")
    )
    require(targets["eval_uid"].to_list() == sorted(masked), "changed training truth census")
    require(
        targets["truth_key"].to_list() == [meta["truth_key_by_uid"][u] for u in sorted(masked)],
        "changed training truth identity",
    )
    canonical = chem.keys_sharing(
        rows["smiles"],
        targets["smiles"],
        workers=3,
        groups=rows["query_id"].to_numpy(),
        target_groups=targets["eval_uid"].to_numpy(),
    )
    lookup = targets.select(
        query_id="eval_uid",
        truth="truth_key",
        truth_ik=pl.Series([meta["truth_ik14_by_uid"][u] for u in targets["eval_uid"]]),
    )
    records = rows.with_columns(mk=pl.Series(canonical, dtype=pl.Binary).cast(pl.String)).join(
        lookup, on="query_id", how="left", validate="m:1", maintain_order="left"
    )
    hits = records.filter(
        pl.any_horizontal(
            pl.col(k) == pl.col(ref) for k in ("metric_key", "ik14", "mk") for ref in ("truth", "truth_ik")
        )
    )
    return rows.height, hits.drop("smiles", "is_c3").sort(prep.KEY).to_dicts()


def donor_exposures(meta: dict, masked: list[str]) -> dict:
    result = {}
    for pool in DONOR_POOLS:
        seeds = [(u, s) for u in masked for s, _ in meta[pool][u]]
        hits = []
        if seeds:
            keys = chem._held_keys(pl.Series("smiles", [s for u, s in seeds]))
            require((keys != b"").all(), "unresolved masked donor")
            hits = [
                u
                for (u, _), key in zip(seeds, keys, strict=True)
                if key.decode() in (meta["truth_key_by_uid"][u], meta["truth_ik14_by_uid"][u])
            ]
        result[pool] = {"n": len(seeds), "hits": sorted(hits)}
    return result


def audit(root: Path, source: Path) -> dict:
    _, receipt = verify_inputs(root)
    verify_group_inputs(root, receipt)
    for name, sha in prep.INPUTS.items():
        checked(source / name, sha)
    meta = json.loads((source / prep.SPLIT / prep.TRAIN / "panel_meta.json").read_bytes())
    uids, present = training_order(source, root)
    masked = [u for u in uids if meta["uid_is_c3_query"][u]]
    n, catalogue = candidate_exposures(source, meta, masked)
    donors = donor_exposures(meta, masked)
    exposed = {r["query_id"] for r in catalogue} | {u for d in donors.values() for u in d["hits"]}
    quarantine = owner_closure(meta, exposed)
    dropped = [i for i, u in enumerate(uids) if u in quarantine]
    keep = np.ones(len(uids), dtype=bool)
    keep[dropped] = False
    return {
        "receipt": receipt,
        "source_sha256": prep.digest(Path(__file__)),
        "uids_sha256": hashlib.sha256(json.dumps(uids).encode()).hexdigest(),
        "n_masked": len(masked),
        "n_catalogue": n,
        "catalogue": catalogue,
        "donors": donors,
        "dropped": dropped,
        "uids": [uids[i] for i in dropped],
        "n_train": int(keep.sum()),
        "n_supported": int(present[keep].sum()),
    }


if __name__ == "__main__":
    report = audit(ROOT, SOURCE)
    with (ROOT / "quarantine.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report, prep.digest(ROOT / "quarantine.json"), usage.process())
