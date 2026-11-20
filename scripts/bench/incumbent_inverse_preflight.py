"""Exercise the staged inverse read and final Parquet write on two real rows on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl


def main() -> None:
    import torch
    from incumbent_blocks import native_blocks, packed_reader, save_block

    from casmi import usage
    from casmi.inverse import score
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore
    from casmi.submit import unseen_lib_default

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("test", "pool", "checkpoint", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with usage.Scope(whole=True) as scope:
        source = pl.scan_parquet(args.pool)
        qid = source.select("qid").head(1).collect().item()
        cands = source.filter(pl.col("qid") == qid).select("qid", "ik14", "smiles", "formula").head(2).collect()
        if len(cands) != 2:
            raise ValueError("the preflight needs two real inverse candidates")
        queries = read_queries(args.test / "queries.parquet").filter(pl.col("qid") == qid)
        spectra = SpectrumStore(args.test / "spectra_store")
        device = torch.device("cpu")
        model, config = score.load_inverse(args.checkpoint, device, unseen_lib_default())
        score.MOL_CHUNK, score.MOL_ENTRIES, score.GRAPH_ROWS, score.PAIR_CHUNK = 4, 2048, 4, 16
        blocks, limit = native_blocks(score, cands, queries, spectra, model.cfg, config["max_peaks"])
        path = args.out / "blocks"
        path.mkdir(parents=True, exist_ok=False)
        for name in ("ann", "query_mz", "query_n", "spec_lo", "spec_hi", "spec_deltas"):
            np.save(args.out / f"{name}.npy", getattr(blocks, name))
        leaves = []
        for i in range(len(blocks)):
            batch = blocks[i]
            batch["chunks"] = [(buf, int(n)) for buf, n in batch["chunks"]]
            leaves.append(save_block(batch, path / f"{i:06d}.pt"))
        (args.out / "blocks.json").write_text(json.dumps({
            "rows": len(cands), "block_rows": limit, "cross_peaks": model.cfg.cross_peaks,
            "fragment_cuts": model.cfg.fragment_cuts, "blocks": leaves,
        }))
        score.JointBlocks = packed_reader(args.out, score.tower_shape)
        result = score.score_candidates(model, config, cands, queries, spectra, device, workers=0, compiled=False)
        result.write_parquet(args.out / "inverse.parquet")
        restored = pl.read_parquet(args.out / "inverse.parquet")
        if not restored.select("qid", "ik14").equals(cands.select("qid", "ik14")) or not restored["joint_mean"].is_finite().all():
            raise ValueError("the real inverse preflight lost rows or scores")
    print(json.dumps({"qid": qid, "rows": len(restored), "scans": len(queries["spectra"][0]), "scope": scope.report()}, indent=2))


if __name__ == "__main__":
    main()
