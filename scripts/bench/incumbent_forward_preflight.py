"""Exercise real forward densities, readout and final stage-two writes on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl


def main() -> None:
    import torch
    from incumbent_forward import bind, prepare_readout, readout, stage
    from incumbent_replay import KEYS, rank_stage2

    from casmi import usage
    from casmi.forward import score
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "test", "shortlist", "prior-forward", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    paths = {name: a.out / name for name in ("shortlist", "pack-forward", "stage2", "readout-pack", "readout", "rank-stage2")}
    for path in paths.values():
        path.mkdir()
    with usage.Scope(whole=True) as scope:
        available = pl.read_parquet(a.prior_forward, columns=[*KEYS, "fwd_ll"]).filter(pl.col("fwd_ll").is_finite())
        qid = available.filter(pl.len().over("qid") >= 2)["qid"][0]
        cands = pl.read_parquet(a.shortlist).join(available.filter(pl.col("qid") == qid).select(KEYS),
                                                on=KEYS, how="semi", maintain_order="left").head(2)
        cands.write_parquet(paths["shortlist"] / "shortlist.parquet")
        cands.select(*KEYS, "smiles", "formula", "score", pl.lit(True).alias("shortlist")).write_parquet(
            paths["shortlist"] / "stage1.parquet",
        )
        q = read_queries(a.test / "queries.parquet").filter(pl.col("qid") == qid)
        specs = dict(q.select("qid", "spectra").iter_rows())
        spectra = SpectrumStore(a.test / "spectra_store")
        models = a.runtime / "data/models"
        model, config = score.load_model(models / "forward.pt", torch.device("cpu"))
        config.pair_budget = 100_000
        score.load_model = lambda *_: (model, config)
        features = cands.select(*KEYS, "smiles")
        staged = stage(paths["pack-forward"], models / "forward.pt", features, spectra, specs, workers=1)
        bind(paths["pack-forward"])
        raw = score.forward_scores(models / "forward.pt", features, specs, spectra, workers=1,
                                   lib_as={}, peaks=paths["stage2"] / "features")
        raw.write_parquet(paths["stage2"] / "forward.parquet")
        prepare_readout(paths["readout-pack"], paths["stage2"], paths["pack-forward"])
        readout(paths["readout"], paths["stage2"], paths["readout-pack"], models / "readout.pt", device_name="cpu")
        rank_stage2(SimpleNamespace(work=a.out, w1=a.runtime, workers=1), paths["rank-stage2"])
        ranked = pl.read_parquet(paths["rank-stage2"] / "stage2.parquet")
        if not ranked.select(KEYS).equals(cands.select(KEYS)) or not ranked["score"].is_finite().all():
            raise ValueError("the real forward preflight lost physical rows or scores")
    print(json.dumps({"qid": qid, "rows": len(ranked), "staging": staged, "scope": scope.report()}, indent=2))


if __name__ == "__main__":
    main()
