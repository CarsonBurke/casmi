"""Writer A's reads of the attachment test's products (`casmi.studies.assembly_attach`): per (panel, truth, product
key) its teacher-forced log-likelihood under the truth's bag (`canon_true`), under the same-formula swap bag
(`canon_swap`) and under the formula alone (`prior`).

`casmi.aligned` lives on the aligned branch, so run with its sources first on the path:

    PYTHONPATH=.worktrees/aligned/src python scripts/studies/assembly_wa.py spell   # CPU: canonical spellings
    PYTHONPATH=.worktrees/aligned/src python scripts/studies/assembly_wa.py read    # GPU, through mlq

Writer A is `runs/aligned/ab/novel-z` (series-held-out on z; the pack's z truths never trained it). Bags are pack
rows (`truths.parquet` `pack_rows`, `swap_pack_rows`); a truth the pack holds no spectrum of is left unscored.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
OUT = ROOT / "data/tmp/assembly_20261119/attach"
WRITER = ROOT / "runs/aligned/ab/novel-z"


def _rows() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Distinct products per truth (tid, panel, t, key, smiles), grouped by target, and the targets in tid order."""
    t = (pl.read_parquet(OUT / "truths.parquet", columns=["panel", "t", "mol_id", "formula", "pack_rows", "swap_pack_rows"])
         .filter(pl.col("pack_rows").list.len() > 0).sort("panel", "t").with_row_index("tid"))
    p = (pl.read_parquet(OUT / "pairs.parquet", columns=["panel", "t", "key", "smiles"]).drop_nulls("key")
         .unique(["panel", "t", "key"], keep="first").join(t.select("panel", "t", "tid"), on=["panel", "t"])
         .sort("tid", "key"))
    return p, t


def spell(workers: int) -> None:
    from casmi.aligned.pack import vocab
    from casmi.aligned.score import write_candidates

    from casmi import usage

    rows, _ = _rows()
    with usage.Scope() as scope:
        report = write_candidates(OUT / "wa_cands", rows.select(ik14="key", smiles="smiles"), vocab().tokens, 0, workers)
    report |= {"scope": scope.report(), "main": usage.process()}
    (OUT / "wa_cands" / "spell.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def read() -> None:
    import torch
    from casmi.aligned.pack import WriterPack
    from casmi.aligned.score import Candidates, ListReader, load, plan

    from casmi import usage
    from casmi.inverse.annotate import formula_counts

    start = time.monotonic()
    rows, targets = _rows()
    tid = rows["tid"].to_numpy()
    bounds = np.searchsorted(tid, np.arange(targets.height + 1))
    # `score._cuda` without its expandable segments: that allocator path initialises NVML, which asserts while the
    # loaded kernel module (615.71) and the userspace driver (620.70) disagree; plain CUDA allocation is unaffected
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model, state = load(WRITER, device)
    pack, store = WriterPack(), Candidates(OUT / "wa_cands")
    assert pack.vocab.tokens == tuple(state["vocab"])
    spelled = pl.DataFrame({"ik14": store.ik14, "c": np.arange(len(store.ik14))})
    cand = rows.select(ik14="key").join(spelled, on="ik14", how="left", maintain_order="left")["c"]
    have = cand.is_not_null().to_numpy()
    cand = cand.fill_null(0).to_numpy()
    formula = formula_counts(targets["formula"].to_list())[tid]
    true_rows = [np.asarray(r, np.int64) for r in targets["pack_rows"].to_list()]
    swap_rows = [np.asarray(r, np.int64) for r in targets["swap_pack_rows"].to_list()]
    reader = ListReader(model, device, prior=True)
    out = {}
    with usage.Scope() as scope, torch.inference_mode():
        sc = reader.read(plan(pack, model.config, store, cand, bounds, true_rows, formula, random=False))
        out["canon_true"], out["prior"] = sc["writer_canon"], sc["writer_prior"]
        sc = reader.read(plan(pack, model.config, store, cand, bounds, swap_rows, formula, random=False))
        out["canon_swap"] = sc["writer_canon"]
    out = {k: np.where(have, v, np.nan) for k, v in out.items()}
    res = rows.select("panel", "t", "key").with_columns(**{k: pl.Series(v).fill_nan(None) for k, v in out.items()})
    res.write_parquet(OUT / "wa_scores.parquet")
    record = {"rows": rows.height, "targets": targets.height, "spelled": int(have.sum()),
              "scored": {k: int(np.isfinite(v).sum()) for k, v in out.items()},
              "targets_with_swap": int(sum(len(r) > 0 for r in swap_rows)), "writer_gpu_s": reader.gpu_s,
              "batches": reader.batches, "seconds": time.monotonic() - start,
              "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "scope": scope.report(), "main": usage.process()}
    (OUT / "wa_scores.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("spell", "read"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    spell(a.workers) if a.stage == "spell" else read()
