"""Remove held physical and mirror scans from LR inputs used in new ranker fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from likelihood import pair_features, score
from opportunities import metadata, structures

from casmi import usage
from casmi.data.held_panels import CLEAN_SERIES, exclusion
from casmi.receipt import file_digest


def guarded_subset(frame: pl.DataFrame, held_ref: np.ndarray) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    usable = ~held_ref[frame["rrow"].to_numpy()]
    modified = frame.filter(~pl.Series(usable)).select("li", "key_id").unique()
    survivors = frame.filter(pl.Series(usable)).join(modified, on=["li", "key_id"], how="semi")
    return modified, survivors, int((~usable).sum())


def bind_keys(frame: pl.DataFrame, keys: pl.Series, queries: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(key=keys.gather(frame["key_id"])).join(
        queries.cast({"li": frame.schema["li"]}), on="li", validate="m:1",
    ).drop("li", "key_id")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--opportunities", type=Path, required=True)
    args = parser.parse_args()
    data, model_dir, opp_path = args.data, args.model_dir, args.opportunities
    base_path = model_dir / "bench_lr.parquet"
    support_path = model_dir / "support.parquet"
    model_path = model_dir / "likelihood.txt"
    lr_report_path = model_dir / "lr.json"
    meta_path = data / "libmatch/lists/bench_rivals_v2/meta.parquet"
    with usage.Scope(whole=True) as scope:
        report = json.loads(lr_report_path.read_text())
        if report["inputs"].get(str(opp_path)) != file_digest(opp_path):
            raise ValueError("opportunity rows differ from the model's frozen read binding")
        held = exclusion(CLEAN_SERIES, data / "corpus", bench=data / "bench")
        mirrors = metadata(data)["mirrors"]
        hold_refs = np.isin(mirrors, mirrors[np.flatnonzero(held.spectra)])
        modified, survivors, n_excluded = guarded_subset(pl.read_parquet(opp_path), hold_refs)
        base = pl.read_parquet(base_path)
        _, ids = structures(data)
        queries = pl.read_parquet(meta_path, columns=["list_id", "qid"]).rename({"list_id": "li"}).cast({"qid": pl.UInt32})
        changed = bind_keys(modified, ids["key"], queries)
        guarded = base.join(changed, on=["qid", "key"], how="anti")
        if len(survivors):
            feature, _ = pair_features(survivors, data / "library/spectra_store")
            model = lgb.Booster(model_file=str(model_path))
            scores = score(feature, model, report["validation"]["scale"], pl.read_parquet(support_path), 2)
            guarded = pl.concat([guarded, bind_keys(scores, ids["key"], queries).select(base.columns)])
        guarded.sort("qid", "key").write_parquet(model_dir / "bench_lr_fit.parquet")
    result = {
        "excluded_opportunity_rows": n_excluded, "changed_query_key_pairs": len(modified),
        "remaining_lr_pairs": len(guarded), "usage": scope.report(), "process": usage.process(),
        "inputs": {str(p): file_digest(p) for p in (base_path, lr_report_path, model_path, support_path, opp_path, Path(__file__))},
    }
    (model_dir / "fit_guard.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
