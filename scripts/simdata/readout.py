"""Read strict expected MRR@25 and held simulated-spectrum fidelity across resident shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.refit import signed
from casmi.one.fsynth import ion_cosine
from casmi.spectral import entropy_similarity
from scripts.simdata.evaluate import paired_read


def fidelity(stage: Path, run: Path, manifest: dict) -> pl.DataFrame:
    data = PackedSpectra.load(stage / "replay/spectra")
    path = signed(run / "truth-ions.npz", manifest["fidelity_ions"])
    with np.load(path, allow_pickle=False) as ions:
        scans, queries = (ions[k] for k in ("scan", "qid"))
        observed_mz, observed_w = np.zeros((len(scans), 128)), np.zeros((len(scans), 128))
        for i, scan in enumerate(scans):
            lo, hi = data.off[scan:scan + 2]
            n = hi - lo
            observed_mz[i, :n], observed_w[i, :n] = data.mz[lo:hi], data.w[lo:hi]
        results = []
        for arm in manifest["checkpoints"]:
            predicted_mz, predicted_w = ions[f"{arm}_mz"], np.exp(ions[f"{arm}_log_mass"].astype(np.float64))
            cosine = ion_cosine(predicted_mz, predicted_w, observed_mz, observed_w, .01)
            entropy = []
            for mz, w, ref_mz, ref_w in zip(predicted_mz, predicted_w, observed_mz, observed_w, strict=True):
                truth = ref_mz > 0
                ids = np.flatnonzero(mz > 0)
                order = ids[np.argsort(mz[ids])]
                entropy.append(entropy_similarity(mz[order], w[order] ** 2, ref_mz[truth], ref_w[truth] ** 2, .003, 30.0))
            results.append(pl.DataFrame({"qid": queries, "cosine": cosine, "entropy": entropy, "arm": arm}))
    return pl.concat(results)


def read(pairs: list[tuple[Path, Path]], incumbent: Path | None = None) -> dict:
    scores, queries, spectra = [], [], []
    panel = None
    arms = None
    shards = []
    for stage, result in pairs:
        index = json.loads((stage / "manifest.json").read_text())
        if panel is not None and index["panel"] != panel:
            raise ValueError("all subsets in a read must be from the same panel")
        panel = index["panel"]
        manifest = json.loads((result / "manifest.json").read_text())
        if manifest["prep"] != receipt.file_digest(stage / "manifest.json"):
            raise ValueError("the score output addresses another held roster")
        shards.append(tuple(index["shard"]))
        if arms is not None and manifest["checkpoints"] != arms:
            raise ValueError("held shards use different model checkpoints")
        arms = manifest["checkpoints"]
        scored = pl.read_parquet(signed(result / "scores.parquet", manifest["scores"]))
        query_rows = pl.read_parquet(signed(stage / "queries.parquet", index["inputs"]["queries.parquet"]))
        if len(scored) != index["candidates"] or len(query_rows) != index["queries"]:
            raise ValueError("held scored rows disagree with the staged counts")
        scores.append(scored)
        queries.append(query_rows)
        if manifest.get("fidelity_ions") is not None:
            spectra.append(fidelity(stage, result, manifest))
    if sorted(shards) != [(i, len(shards)) for i in range(len(shards))]:
        raise ValueError("the read requires the complete held shard partition")
    if spectra and len(spectra) != len(shards):
        raise ValueError("held fidelity is missing a shard")
    table = pl.concat(scores)
    query_table = pl.concat(queries).sort("qid")
    qids = query_table["qid"]
    if qids.n_unique() != len(qids) or table.select("qid", "ik14").n_unique() != len(table):
        raise ValueError("the intended shard partition repeats a query or physical candidate")
    if incumbent is not None:
        manifest = json.loads((incumbent / "manifest.json").read_text())
        keys = ("qid", "ik14", "mkey", "is_true")
        old = pl.read_parquet(signed(incumbent / "scores.parquet", manifest["scores"]), columns=[*keys, "fwd_ll", "cut_only"])
        if not table.select(*keys).sort("qid", "ik14").equals(old.select(*keys).sort("qid", "ik14")):
            raise ValueError("the old and new score tables do not address identical candidate rows")
        table = table.join(old, on=list(keys), validate="1:1")
    result = {"queries": len(qids)} if panel == "clean-z" else paired_read(table, qids.to_numpy())
    if spectra:
        scans = pl.concat(spectra)
        per_owner = scans.group_by("arm", "qid").agg(pl.col("cosine", "entropy").mean())
        measures = (pl.len().alias("queries"), pl.col("cosine", "entropy").mean(),
                    pl.col("cosine", "entropy").median().name.suffix("_median"))
        result["fidelity"] = per_owner.group_by("arm").agg(*measures).sort("arm").to_dicts()
        if "pool" in query_table.columns:
            pooled = per_owner.join(query_table.select("qid", "pool"), on="qid", validate="m:1")
            result["fidelity_by_pool"] = pooled.group_by("arm", "pool").agg(*measures).sort("arm", "pool").to_dicts()
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pair", nargs=2, action="append", required=True, type=Path, metavar=("STAGE", "RESULT"))
    ap.add_argument("--incumbent", type=Path)
    args = ap.parse_args()
    with usage.Scope() as scope:
        result = read(args.pair, args.incumbent)
        result["usage"] = scope.report()
        receipt.write(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
