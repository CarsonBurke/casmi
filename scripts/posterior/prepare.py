"""Freeze fixed-reach experiment inputs. Keep the evaluation labels out of the training payload."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.eval.transfer import checked

TRAIN = "extra_2148"
TEST = "eval_1012_v13cond"
SCORE = "v32_e_grid_20261211/arm_64L2_100pct_d16_nofrag/panel_zeroshot"
RUN = "v32_full_run_20261211"
SPLIT = f"{RUN}/slates"
PANEL = "reach_vs_order_20261211/panel.parquet"
CANON = "reach_vs_order_20261211/v32_rows.parquet"
EXTRA = "set_attn_v3_extra_20261210/extra_queries.parquet"
FILTER = f"{RUN}/extra_2148_oof_filter.json"
INPUTS = {
    PANEL: "6acb7db99139e5f9200b355815ad34049c2a2025f18db1eb78febda11d14e6c6",
    CANON: "d0e66bc4848222c3cf2f223e33f5c4597ed65a9316f49940b39351830d3ec8ee",
    EXTRA: "76929265e4bdd49e9f757fbc24a822b39fe655c028c6ea82b8e1d8f6b94e9e72",
    FILTER: "7628ee4577b26a5090f805873a3143625d69743aac78429866511fbb18560ec1",
    f"{SPLIT}/{TEST}/panel_meta.json": "6195be3350d09e12755e8d7b317d111873b0a8e9a69a6e4825752beb9e5d228b",
    f"{SPLIT}/{TRAIN}/panel_meta.json": "e0754f2353592130e537c710bf64d06b779296d26edb7a6c6359511d5e8d3243",
    f"{SPLIT}/{TEST}/assembled_candidates.parquet": "e7b3948cedc6d8e83eb42174ad2fb3820999bc09c86dcf0113ecc0b7bd8e9c6d",
    f"{SPLIT}/{TRAIN}/assembled_candidates.parquet": "c7aa5a08825b1ba23e06083ab625764965d9352aed707a8e2abee6616eca0da7",
    f"{SCORE}/oof_{TEST}.parquet": "74c0def01290c460034b0d92bc81c27d58da08afc44049d5e68f9682e5b42d15",
    f"{SCORE}/oof_{TRAIN}.parquet": "c8ec0cf449612f08835bf8cacdef4ecf7365e4bd0f04db74972afc516bb53932",
}
# Fixed allowlist. No candidate order, ranks, source file, folds, labels or query classes.
OBS = [
    "log_L_E",
    "delta_ll_E",
    "s_ret",
    "log_p_ppm",
    "log_p_iso",
    "s_c1",
    "c1_frag_max",
    "c1_n_matched_peaks",
]
PRIOR = [
    "in_coconut",
    "in_lotus",
    "n_curated_dbs",
    "pc_lit",
    "synonyms",
    "n_cids",
    "organism_count",
    "patents",
]
KEY = ["query_id", "metric_key"]
TRAIN_SHA = "ae67b5ec954497cf508f1acbeefeb5a36eaffc538b6109b69f38e949a98260a7"
TRAIN_COUNTS = {
    "train_source": 2146,
    "train_excluded": 119,
    "rival_quarantine": 219,
    "train": 1808,
    "train_supported": 1581,
    "train_duplicates": 193,
}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def exclusions(meta: dict, panel: pl.DataFrame, drops: set[str]) -> set[str]:
    aliases = set(panel["truth_key"]) | set(panel["truth_ik14"])
    fam = {f.split(":")[-1] for f in panel["family"]}
    return {
        u
        for u, k in meta["truth_key_by_uid"].items()
        if u in drops
        or k in aliases
        or meta["truth_ik14_by_uid"][u] in aliases
        or meta["uid_to_family"][u].split(":")[-1] in fam
    }


def candidates(root: Path, split: str) -> pl.DataFrame:
    df = pl.read_parquet(
        root / f"{SPLIT}/{split}/assembled_candidates.parquet",
        columns=KEY + ["ik14", "smiles", "is_alt_precursor_hyp", "is_c3"] + OBS[2:] + PRIOR,
    )
    scores = pl.read_parquet(root / f"{SCORE}/oof_{split}.parquet", columns=KEY + OBS[:2])
    df = df.join(scores, on=KEY, how="left", validate="1:1")
    require(
        df.height == scores.height and not df["log_L_E"].null_count(), "candidate/score universe mismatch"
    )
    return df.filter(pl.col("is_alt_precursor_hyp") == 0).sort(KEY)


def train_rows(root: Path, panel: pl.DataFrame, audit: dict) -> pl.DataFrame:
    meta = json.loads((root / f"{SPLIT}/{TRAIN}/panel_meta.json").read_text())
    extra = pl.read_parquet(root / EXTRA).rename({"eval_uid": "query_id"})
    omit = exclusions(meta, panel, set(json.loads((root / FILTER).read_text())["distill_only_overlap_uids"]))
    keep = set(meta["truth_key_by_uid"]) - omit
    extra = extra.filter(pl.col("query_id").is_in(keep))
    require(
        extra.height == len(keep)
        and dict(extra.select("query_id", "truth_key").iter_rows())
        == {u: meta["truth_key_by_uid"][u] for u in keep},
        "training truth mismatch",
    )
    df = candidates(root, TRAIN).filter(pl.col("query_id").is_in(keep))
    # Canonicalize only skeletons that can share a key with *any* train/eval truth.
    targets = pl.concat([panel["smiles"], extra["smiles"]]).unique()
    shared = chem.keys_sharing(df["smiles"], targets, workers=3)
    df = df.with_columns(mk=pl.Series(shared, dtype=pl.Binary).cast(pl.String))
    forbidden = set(panel["truth_key"]) | set(panel["truth_ik14"])
    conflict = df.filter(pl.any_horizontal(pl.col(c).is_in(forbidden) for c in ["ik14", "metric_key", "mk"]))[
        "query_id"
    ].unique()
    keep -= set(conflict)
    df = df.filter(pl.col("query_id").is_in(keep))
    require(set(df["query_id"]) == keep and keep, "lost train queries")
    # At fixed evidence dedupe competing spellings, retaining highest spectral likelihood.
    df = df.sort(["query_id", "log_L_E", "metric_key"], descending=[False, True, False])
    dup = chem.key_duplicates(df["smiles"], df["query_id"].to_numpy(), workers=3)
    df = df.filter(pl.Series(~dup)).join(
        extra.select("query_id", "truth_key"), on="query_id", how="left", validate="m:1"
    )
    df = df.with_columns(target=pl.col("mk") == pl.col("truth_key")).sort(KEY)
    audit.update(
        train_source=len(meta["truth_key_by_uid"]),
        train_excluded=len(omit),
        rival_quarantine=len(conflict),
        train=len(keep),
        train_supported=int(df["target"].sum()),
        train_duplicates=int(dup.sum()),
    )
    return df


def tensors(df: pl.DataFrame) -> dict:
    """Features are deterministic functions of the unlabeled candidate set."""
    sizes = df.group_by("query_id", maintain_order=True).len()["len"].to_numpy().astype(np.int64)
    n = len(sizes)
    width = int((sizes.max() + 15) // 16) * 16
    row = np.repeat(np.arange(n), sizes)
    col = np.arange(df.height) - np.repeat(sizes.cumsum() - sizes, sizes)
    x = np.zeros((n, width, len(OBS) + len(PRIOR)), np.float32)
    gen = np.zeros((n, width), bool)
    valid = np.zeros_like(gen)
    gen[row, col] = df["is_c3"].to_numpy().astype(bool)
    valid[row, col] = True
    a = df.select(OBS + PRIOR).to_numpy(order="c").astype(np.float32)
    require(np.isfinite(a).all(), "missing feature")
    # Relative evidence in nats, with monotone compression for sentinel-scale penalties.
    for j in (0, 2):
        a[:, j] -= np.maximum.reduceat(a[:, j], sizes.cumsum() - sizes)[row]
    a[:, :5] = np.arcsinh(a[:, :5])
    a[:, 7] = np.log1p(a[:, 7])
    a[:, 10:] = np.log1p(a[:, 10:])
    a[gen[row, col], 8:] = 0
    require(np.isfinite(a).all(), "invalid transformed feature")
    x[row, col] = a
    result = dict(x=x, gen=gen, valid=valid)
    if "target" in df.columns:
        target = np.full(n, width, np.int64)
        hit = df["target"].to_numpy()
        require(len(set(row[hit])) == hit.sum(), "ambiguous training key")
        target[row[hit]] = col[hit]
        result["target"] = target
    return result


def canonical_slots(test: pl.DataFrame, mapping: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Run attention once per key. Keep all raw slots for external judging."""
    test = (
        test.sort(KEY)
        .with_row_index("slot")
        .join(mapping.select(*KEY, "mk"), on=KEY, how="left", validate="1:1", maintain_order="left")
    )
    require(not test["mk"].null_count(), "missing canonical mapping")
    group = ["query_id", "mk"]
    # Same tiebreak as train_rows, before *any* within-query normalization.
    reps = test.sort(["log_L_E", "slot"], descending=[True, False]).unique(group, keep="first").sort("slot")
    ledger = test.select("slot", *KEY, "mk").join(
        reps.select(*group, representative="slot"), on=group, validate="m:1", maintain_order="left"
    )
    result = tensors(reps)
    index = np.full_like(result["valid"], -1, dtype=np.int64)
    index[result["valid"]] = reps["slot"].to_numpy()
    result["slots"] = index
    # Carry the first raw ledger slot for each query, including the outside event.
    result["questions"] = test["slot"].to_numpy()[test["query_id"].is_first_distinct()].astype(np.int64)
    return ledger, result


def main(out: Path, root: Path = Path("data/tmp"), *, reuse_train: Path | None = None):
    out.mkdir(exist_ok=False, parents=True)
    for path, sha in INPUTS.items():
        checked(root / path, sha)
    panel = pl.read_parquet(root / PANEL)
    audit = {"inputs": INPUTS, "features": OBS + PRIOR}
    if reuse_train:
        (out / "train.npz").symlink_to(checked(reuse_train, TRAIN_SHA).resolve())
        audit.update(TRAIN_COUNTS)
    else:
        train = train_rows(root, panel, audit)
        require(all(audit[k] == n for k, n in TRAIN_COUNTS.items()), "changed train roster")
        np.savez(out / "train.npz", **tensors(train))
        del train
    checked(out / "train.npz", TRAIN_SHA)
    test = candidates(root, TEST)
    require(set(test["query_id"]) == set(panel["uid"]), "incomplete panel")
    mapping = pl.read_parquet(root / CANON, columns=["uid", "metric_key", "mk"]).rename({"uid": "query_id"})
    ledger, test_set = canonical_slots(test, mapping)
    ledger.write_parquet(out / "rows.parquet")
    np.savez(out / "test.npz", **test_set)
    audit["raw_slots"] = ledger.height
    audit["eval_duplicates"] = ledger.height - int(test_set["valid"].sum())
    audit["outputs"] = {name: digest(out / name) for name in ["train.npz", "test.npz", "rows.parquet"]}
    audit["usage"] = usage.process()
    (out / "prepare.json").write_text(json.dumps(audit, indent=2))
    print(audit["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reuse-train", type=Path)
    args = parser.parse_args()
    main(args.out, reuse_train=args.reuse_train)
