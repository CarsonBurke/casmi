"""The full `casmi.inverse.embed` job path on a tiny real input on CPU (project GPU hygiene: exercise the whole path,
final writes included, before queueing): prepare two panel bags (one enveda with library-only rows, one np), embed them
with the guarded checkpoint on the CPU (no CUDA device visible), read them. Checks shapes, unit norms, coverage, and
that the two bags' truths get finite ranks. Run with CUDA_VISIBLE_DEVICES= so no GPU context is created outside mlq.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.inverse import embed

ROSTER = Path("data/roster/v2")
CKPT = Path("runs/inverse/guarded-w1-whole-source-v2/best.pt")
SPLITS = Path("data/tmp/bench_20261120/refit/whole-source-v2/inverse-prepared/splits")


def main(root: Path) -> None:
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES= (no GPU outside mlq)"
    out = root / "selftest_embed"
    if out.exists():
        shutil.rmtree(out)
    lib_bag = (pl.scan_parquet(ROSTER / "provenance/enveda.parquet").filter(pl.col("cat_row") < 0)
               .select(pl.col("qid").first()).collect().item())
    np_bag = pl.scan_parquet(ROSTER / "provenance/np.parquet").select(pl.col("qid").first()).collect().item()
    for pop, qid in (("enveda", lib_bag), ("np", np_bag)):
        embed.prepare(ROSTER, [pop], out / pop, qids=np.array([qid]), workers=1)
        embed.embed(out / pop, CKPT, torch.device("cpu"), workers=1)
        cat = np.load(out / pop / "catalogue.npy", mmap_mode="r")
        other = np.load(out / pop / "other.npy")
        spec = np.load(out / pop / "spectra.npy")
        norms = np.linalg.norm(np.asarray(cat[:2000], np.float32), axis=1)
        assert np.abs(norms - 1).max() < 2e-3, norms
        assert np.isfinite(spec).all() and np.abs(np.linalg.norm(spec, axis=1) - 1).max() < 1e-3
        man = json.loads((out / pop / "manifest.json").read_text())
        assert man["timings"]["catalogue"]["rows"] == len(cat) and man["timings"]["other"]["rows"] == len(other)
        sys.argv = ["embed", "read", str(out / pop), "--regime", "guarded (CPU self-test)", "--splits", str(SPLITS),
                    "--workers", "1"]
        embed.main()
        per = pl.read_parquet(out / pop / "read_per_bag.parquet")
        print(pop, per.select("qid", "n", "n_library", "mean_rank", "max_rank", "train_nn").to_dicts(),
              man["timings"]["tower"])
        assert per.height == 1 and per["mean_rank"][0] >= 1
    shutil.rmtree(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
