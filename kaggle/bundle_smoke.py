"""The staged bundle's CPU smoke: a few real test queries through the served code of the tree the kernel assembles.

`build_assets.py --overlay ... --frozen-w1 ...` runs it on every frozen-W1 overlay it stages, before publication, so a
bundle that fails it is never published, and so never uploaded. It exists because imports and receipts both passed
the e-m1 overlay, which then failed its first inverse batch after 69 min on a T4 (casmi-w1-writer v6, 2026-11-22:
`KeyError: 'g_bond'`, the live tree's molgraph.py against the frozen inverse/data.py).

What it runs, in a scratch copy of the kernel's tree (the overlay's `src`; the assets' and overlay's `data` linked in,
as `kaggle/writer/casmi_w1_writer.py` lays them out), with no GPU:
  - `casmi.data.test_set` on `--molecules` molecules of the competition's test set;
  - the served candidate build (`build_candidates` at submit's 10 ppm), cut to `--per-query` candidates a query;
  - each inverse checkpoint the run loads (`submit.inverse_models`), through `score_candidates`: the fingerprint
    and graph caches, the batch collate, the model forward. Its scores must be finite;
  - stage 1's and stage 2's fold boosters (`data/models/ranker`, `ranker_s2`) on `rank.features` of those rows.
    The features need evidence this smoke doesn't compute (library, analog, forward, omni), so those are zero. This
    checks that the served LightGBM loads the boosters and scores them, and that the served features build, not the
    values.

Not covered: generation, the analog search, the forward model, omni and the writer stage. The local e2e
(`scripts/kaggle/local_e2e.sh`) runs those on a GPU.

usage: bundle_smoke.py OVERLAY ASSETS [--test PARQUET] [--molecules 2] [--per-query 24]
    Exits non-zero on any failure. CPU only; about a minute.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TEST = REPO / "data/raw/competition/test.parquet"

CHILD = r"""
import json, sys, time
from pathlib import Path

import numpy as np
import polars as pl
import torch

import casmi.submit as submit
from casmi import rank
from casmi.eval.candidates import build_candidates, library_structures, query_masses
from casmi.inverse.score import load_inverse, score_candidates
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

tree, per_query = Path(sys.argv[1]), int(sys.argv[2])
t0 = time.time()


def step(what):  # each step's wall and the peak resident memory so far, on stderr
    import resource
    print(f"smoke: {time.time() - t0:6.1f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB:"
          f" {what}", file=sys.stderr, flush=True)


report = {"submit": submit.__file__}
assert Path(submit.__file__).resolve().is_relative_to(tree.resolve()), submit.__file__
queries = read_queries(tree / "data/test/queries.parquet")
qstore = SpectrumStore(tree / "data/test/spectra_store")
masses = query_masses(queries, qstore.meta.select("adduct", "precursor_mz"))
cands = build_candidates(masses, library_structures(), 10.0, threads=2)
cands = cands.sort("qid", "ik14").group_by("qid", maintain_order=True).head(per_query)
report |= {"queries": queries.height, "candidates": cands.height}
step(f"{cands.height} candidates")
assert cands.height, "no candidates"
# The scorer's static shapes are the T4's (1,024 graph rows of 136 tokens, 4,096 molecule slots, 4,096-pair cross
# chunks), padded whatever the candidates: on CPU they took 10.5 GB. The same code at small shapes, read at call time.
import casmi.inverse.score as served_score
served_score.MOL_CHUNK, served_score.GRAPH_ROWS = 64, 16
served_score.MOL_ENTRIES = served_score.MOL_CHUNK * 320
served_score.MOL_CACHE_BYTES = 1 << 26
served_score.PAIR_CHUNK = 64  # the cross head's pair chunks are padded to it
device = torch.device("cpu")
store = submit.inverse_store(qstore) if hasattr(submit, "inverse_store") else qstore  # older trees: the store itself
evidence = cands.select("qid", "ik14")
for name, ckpt in submit.inverse_models(None).items():
    model, cfg = load_inverse(ckpt, device, submit.unseen_lib_default())
    step(f"loaded {ckpt.name}")
    scores = score_candidates(model, cfg, cands.select("qid", "ik14", "smiles", "formula"), queries,
                              store, device, workers=2, compiled=False)
    numeric = [c for c, t in scores.schema.items() if t.is_numeric() and c != "qid"]
    values = scores.select(numeric).to_numpy()
    assert scores.height == cands.height and numeric and np.isfinite(values).all(), \
        f"{ckpt.name}: {scores.height} rows of {cands.height}, non-finite: {int((~np.isfinite(values)).sum())}"
    report[f"inverse {name or 'primary'}"] = {"columns": numeric, "rows": scores.height}
    step(f"scored {ckpt.name}")
    evidence = evidence.join(submit.named_scores(scores, name), on=["qid", "ik14"], how="left", maintain_order="left")
    del model
table = cands.join(evidence, on=["qid", "ik14"], how="left", maintain_order="left").join(masses, on="qid", how="left")
import lightgbm as lgb
for stage in ("ranker", "ranker_s2"):
    folds = sorted((tree / "data/models" / stage).glob("fold*.txt"))
    assert folds, f"no {stage} boosters"
    boosters = [lgb.Booster(model_file=str(f)) for f in folds]
    expected = boosters[0].feature_name()
    x, names = rank.features(table)
    built = [n for n in expected if n in names]
    x = x.with_columns(pl.lit(0.0, pl.Float32).alias(n) for n in expected if n not in names)
    m = x.select(expected).to_numpy()
    pred = np.mean([b.predict(m, num_threads=2) for b in boosters], 0)
    assert pred.shape == (table.height,) and np.isfinite(pred).all(), f"{stage}: non-finite predictions"
    report[stage] = {"folds": len(folds), "features": len(expected), "built": len(built)}
    step(stage)
report["seconds"] = round(time.time() - t0, 1)
print(json.dumps(report))
"""


def assemble(overlay: Path, assets: Path, tree: Path) -> None:
    """The kernel's W1 tree (`casmi_w1_writer.main`): the overlay's source, the assets' data under the overlay's."""
    shutil.copytree(overlay / "src", tree / "src", ignore=shutil.ignore_patterns("__pycache__"))
    own_models = (overlay / "data/models").exists()
    for root in (assets, overlay):
        for f in (root / "data").rglob("*"):
            if not f.is_file() or (root == assets and own_models and "models" in f.relative_to(root / "data").parts[:1]):
                continue
            dst = tree / f.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            dst.symlink_to(f.resolve())


def smoke(overlay: Path, assets: Path, test: Path = TEST, molecules: int = 2, per_query: int = 24,
          timeout: float = 900) -> dict:
    """Runs the smoke on staged `overlay` over `assets`; returns its report, raising on any failure."""
    import polars as pl

    (REPO / "data/tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bundle-smoke-", dir=REPO / "data/tmp") as scratch:
        tree = Path(scratch) / "casmi"
        assemble(overlay, assets, tree)
        t = pl.read_parquet(test)
        keep = t["molecule_id"].unique(maintain_order=True).head(molecules)
        cut = Path(scratch) / "test.parquet"
        t.filter(pl.col("molecule_id").is_in(keep.implode())).write_parquet(cut)
        env = {"PYTHONPATH": str(tree / "src"), "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
               "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "HOME": os.environ.get("HOME", scratch),
               "NUMBA_CACHE_DIR": str(Path(scratch) / "numba"), "OMP_NUM_THREADS": "2"}
        for what, args in (("test set", [sys.executable, "-m", "casmi.data.test_set", "--src", str(cut)]),
                           ("served scoring", [sys.executable, "-c", CHILD, str(tree), str(per_query)])):
            run = subprocess.run(args, cwd=tree, env=env, capture_output=True, text=True, timeout=timeout)
            for line in run.stderr.splitlines():
                if line.startswith("smoke: "):
                    print(line, file=sys.stderr, flush=True)
            if run.returncode:
                raise RuntimeError(f"bundle smoke failed ({what}):\n{(run.stdout + run.stderr)[-3000:]}")
        return json.loads(run.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("overlay", type=Path)
    ap.add_argument("assets", type=Path)
    ap.add_argument("--test", type=Path, default=TEST)
    ap.add_argument("--molecules", type=int, default=2)
    ap.add_argument("--per-query", type=int, default=24)
    args = ap.parse_args()
    try:
        report = smoke(args.overlay.resolve(), args.assets.resolve(), args.test, args.molecules, args.per_query)
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
