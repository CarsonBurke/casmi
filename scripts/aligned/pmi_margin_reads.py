"""Matched native Writer DB panels and acquisition/analog controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.chem import morgan_cache, pack_morgan
from scripts.aligned.pmi_margin_pack import WRITER
from scripts.aligned.score_analog_panels import _load_analog_map
from scripts.aligned.read_analog_ab import _boot_ci, _query_rr_from_df, read_clean_z, read_h1

NP_LABELS = Path("data/tmp/verifier_20261122/np500/rows.parquet")
ANALOG = WRITER / "analog_store_v4_clean/eval_analogs/np500.parquet"
FP = WRITER / "analog_store/m_fp2048_bits.npy"


def tani_stratum() -> tuple[np.ndarray, np.ndarray, int]:
    """Compare exact Morgan r2/2048 fingerprints to the writer's own top four donor rows."""
    queries = (pl.scan_parquet(NP_LABELS).filter("is_true").select("qid", "smiles")
               .unique("qid").sort("qid").collect())
    cache = morgan_cache()
    matches = cache.found(queries["smiles"])
    query = queries.join(matches, on="smiles", how="left", validate="m:1", maintain_order="left")
    present = query["row"].is_not_null().to_numpy()
    supported = query.filter(pl.Series(present))
    idx, _, off = cache.arrays()
    packed = pack_morgan(idx, off, supported["row"].to_numpy().astype(np.int64))
    by_q = _load_analog_map(ANALOG.parents[1], "np500")
    donors = np.load(FP, mmap_mode="r", allow_pickle=False).view(np.uint64)
    max_tani = np.empty(len(supported))
    for i, identifier in enumerate(supported["qid"]):
        rows = np.asarray(by_q.get(int(identifier), ([], []))[0], dtype=int)[:4]
        valid = donors[rows[rows >= 0]]
        q = packed[i]
        inter = np.bitwise_count(valid & q).sum(1)
        union = np.bitwise_count(valid | q).sum(1)
        max_tani[i] = np.divide(inter, np.maximum(union, 1)).max(initial=0.)
    return supported["qid"].to_numpy(), max_tani, int((~present).sum())


def rank_pair(a: pl.DataFrame, b: pl.DataFrame, field: str, *, subset=None) -> dict:
    left_q, left, _ = _query_rr_from_df(a, field)
    right_q, right, _ = _query_rr_from_df(b, field)
    if not np.array_equal(left_q, right_q):
        raise ValueError(f"the matched {field} read changed query denominators")
    take = np.ones(len(left_q), dtype=bool) if subset is None else np.isin(left_q, subset)
    return {"n": int(take.sum()), "parent": _boot_ci(left[take]), "treatment": _boot_ci(right[take]),
            "delta": _boot_ci(right[take] - left[take])}


def compare(parent: Path, treatment: Path) -> tuple[dict, dict]:
    parents, models = ({mode: root / mode for mode in ("analog_mixed", "blind", "placebo")}
                       for root in (parent, treatment))
    np_paths = {f"{model}_{mode}": dirs[mode] / "np500_db.parquet"
                for model, dirs in (("parent", parents), ("treatment", models)) for mode in dirs}
    np_tapes = {key: pl.read_parquet(path) for key, path in np_paths.items()}
    report = {"np500": {"controls": {}}}
    for mode in parents:
        a, b = (np_tapes[f"{model}_{mode}"] for model in ("parent", "treatment"))
        if not a.select("qid", "ik14", "is_true").equals(b.select("qid", "ik14", "is_true")):
            raise ValueError("analog control changed exact candidate identity")
        report["np500"]["controls"][mode] = rank_pair(a, b, "writer_canon")
    a, b = np_tapes["parent_analog_mixed"], np_tapes["treatment_analog_mixed"]
    qid, similarity, missing = tani_stratum()
    report["np500"]["top30"] = rank_pair(a, b, "writer_top30")
    report["np500"]["low_tani"] = rank_pair(a, b, "writer_canon", subset=qid[similarity < .3]) | {
        "fingerprint_misses": missing,
    }

    model_dir = {side: dirs["analog_mixed"] for side, dirs in (("parent", parents), ("treatment", models))}
    report["h1"] = read_h1(model_dir)["arms"]
    report["clean_z"] = read_clean_z(model_dir)["arms"]
    inputs = np_paths | {"np500_truth_rows": NP_LABELS, "np500_analogs": ANALOG, "prior_fingerprints": FP,
                         "h1": [d / "h1.parquet" for d in model_dir.values()],
                         "clean_z": [d / "clean_z.parquet" for d in model_dir.values()]}
    return report, inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report, inputs = compare(args.parent, args.treatment)
    receipt.write(args.out, receipt.receipt(inputs, report))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
