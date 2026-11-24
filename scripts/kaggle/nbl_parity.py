"""Does the S2o-nbL overlay serve what S2o-nbL was fit on? (CPU only.)

  analogs   the overlay's analogs.py (`kaggle/overlay_s2o`), in one withholding pass over omni-full's readout rows
            and analog search, reproduces both the served ana_* (the frozen stage 1's) and omni-full's anb_*
            (`data/tmp/omnifull_20261120/anb.parquet`, `analog_features(withhold_own=True)` at 05eb05e). This read
            1b2afba's patch (withholding by ik14); the metric-key patch that replaced it is read by analogs_mk.

  ranker    the staged overlay's casmi.rank (the frozen tree with the patches) and a release's managed boosters
            reproduce omni-full's served score on whole sampled queries of its dev parity table (omni channels and
            anb_* beside omni-kin2's readout rows). Features are query-relative, so a sample of whole queries reads
            them exactly. `--release` picks the boosters, the parity table and the staged overlay (RELEASES):
            nbl, S2o-nbL (ik14 withholding); nbl_mk, S2o-nbL-mk (metric-key withholding); em1_mk, the e-m1:mk
            release (300-tree boosters on nbl_mk's serve inputs).

    python scripts/kaggle/nbl_parity.py analogs   # under PYTHONPATH=src:data/tmp/kaggle_20261121/nbl_parity/mod
    python scripts/kaggle/nbl_parity.py ranker --release nbl_mk   # under PYTHONPATH=<that release's overlay>/src

  analogs_mk  the staged S2o-nbL-mk overlay's source (RELEASES["nbl_mk"]: the frozen W1 tree, omni's source and
              `kaggle/overlay_s2o/src`, as `build_assets --overlay` composes it; copied to OUT/mk_tree so no cache
              lands in the dataset) withholds by metric key (omni-full 17e8d11 + d1242f5 + d343f66, ported) and
              reproduces omni-full's anb_* on the same rows (`anb_mk.parquet`) and the frozen ana_*. It runs in a
              child process on that tree alone, with a fresh fingerprint and key cache.

    python scripts/kaggle/nbl_parity.py analogs_mk

The patch is imported as `overlay_analogs` (a link to it under OUT/mod, on the path) so its pool's workers can import
it by name beside today's `casmi`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

M = Path("/home/marvin/Documents/repositories/casmi")
PATCH = Path(__file__).resolve().parents[2] / "kaggle/overlay_s2o/src/casmi/analogs.py"
S2 = M / "data/tmp/anatomy_20261120/s2/cands.parquet"  # served ana_* on the readout rows
ANB = M / "data/tmp/omnifull_20261120/anb.parquet"
ANALOGS = M / "data/eval_v2/analogs_k.parquet"
OUT = M / "data/tmp/kaggle_20261121/nbl_parity"
CANDS = M / "data/tmp/omnifull_20261120/readout/cands_omni-kin2.parquet"
# release: (managed boosters, omni-full's dev parity table, the staged overlay's src)
RELEASES = {
    "nbl": (M / "data/models/ranker_s2o_nbl_omnikin2", M / "data/tmp/omnifull_20261120/ship/parity_nbl_dev.parquet",
            M / "data/kaggle/casmi-overlay-s2o-nbl/src"),
    "nbl_mk": (M / "data/models/ranker_s2o_nbl_mk_omnikin2",
               M / "data/tmp/omnifull_20261120/ship/parity_nbl_mk_dev.parquet",
               M / "data/kaggle/casmi-overlay-s2o-nbl-mk/src"),
    "em1_mk": (M / "data/models/ranker_s2o_nbl_mk_em1_r300",
               M / "data/tmp/omnifull_20261120/ship/parity_nbl_mk_em1_dev.parquet",
               M / "data/kaggle/casmi-overlay-s2o-nbl-mk-em1/src"),
}
SEED = 20261121
ANB_MK = M / "data/tmp/omnifull_20261120/anb_mk.parquet"
W1_SHORT = M / "data/eval_v2g/shortlist_v3_frag_nosid_f.parquet"  # casmi.e2s.evaluate.W1_SHORT (guided)
LIBRARY_STRUCTURES = M / "data/library/structures.parquet"
MK_TREE = OUT / "mk_tree"
MK_CHILD = """
import json, sys
import numpy as np, polars as pl
import casmi.analogs as an
assert an.__file__.startswith(sys.argv[1]), an.__file__
cands = pl.read_parquet(sys.argv[2], columns=["qid", "ik14", "smiles"])
mols = pl.read_parquet(sys.argv[3], columns=["mol_id", "smiles", "key"]).with_row_index("i")
assert (mols["i"] == mols["mol_id"]).all()
got = an.analog_features(cands, pl.read_parquet(sys.argv[4]), mols.drop("i").cast({"mol_id": pl.Int64}), workers=int(sys.argv[6]),
                         withhold_own=True)
assert (got["qid"] == cands["qid"]).all() and (got["ik14"] == cands["ik14"]).all()
got.write_parquet(sys.argv[5])
"""


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = a.astype(np.float64), b.astype(np.float64)
    both = ~np.isnan(a) & ~np.isnan(b)
    return {"null_disagree": int((np.isnan(a) != np.isnan(b)).sum()),
            "max_abs_diff": float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0,
            "unequal": int((a[both] != b[both]).sum())}


def analogs() -> None:
    from casmi.data.library import reference_structures
    from casmi.e2s.evaluate import W1_SHORT

    import overlay_analogs as patched

    assert Path(patched.__file__).resolve() == PATCH, patched.__file__
    served = pl.read_parquet(S2, columns=["qid", "ik14", *patched.FEATURES])
    cands = pl.read_parquet(W1_SHORT, columns=["qid", "ik14", "smiles"])
    anb = pl.read_parquet(ANB, columns=["qid", "ik14", *patched.WITHHELD])
    for t in (served, anb):
        assert t.height == cands.height and (t["qid"] == cands["qid"]).all() and (t["ik14"] == cands["ik14"]).all()
    mols = reference_structures(["mol_id", "smiles", "key"]).cast({"mol_id": pl.Int64})
    got = patched.analog_features(cands, pl.read_parquet(ANALOGS), mols, workers=5, withhold_own=True)
    assert (got["qid"] == cands["qid"]).all() and (got["ik14"] == cands["ik14"]).all()
    report = {"rows": got.height,
              **{f: compare(got[f].to_numpy(), served[f].to_numpy()) for f in patched.FEATURES},
              **{f: compare(got[f].to_numpy(), anb[f].to_numpy()) for f in patched.WITHHELD}}
    # omni-full's count: 1,031 rows whose ana_max the withholding changes
    report["rows_ana_max_changed"] = int(((got["ana_max"] != got["anb_max"]).fill_null(True)
                                          & got["ana_max"].is_not_null()).sum())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analogs.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def analogs_mk(workers: int = 4) -> None:
    import shutil
    import subprocess
    import sys
    import time

    if MK_TREE.exists():
        shutil.rmtree(MK_TREE)
    staged = RELEASES["nbl_mk"][2]
    shutil.copytree(staged, MK_TREE / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for f in sorted(PATCH.parent.rglob("*.py")):  # the staged overlay carries this checkout's port
        assert f.read_bytes() == (staged / f.relative_to(PATCH.parents[1])).read_bytes(), f"{f}: restage the overlay"
    got_path = OUT / "analogs_mk.parquet"
    start = time.perf_counter()
    subprocess.run([sys.executable, "-c", MK_CHILD, str(MK_TREE / "src"), str(W1_SHORT), str(LIBRARY_STRUCTURES),
                    str(ANALOGS), str(got_path), str(workers)], check=True, cwd=MK_TREE,
                   env={"PYTHONPATH": str(MK_TREE / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin",
                        "HOME": str(Path.home())})
    seconds = time.perf_counter() - start
    got = pl.read_parquet(got_path)
    withheld = [c for c in got.columns if c.startswith("anb_")]
    frozen = [c for c in got.columns if c.startswith("ana_")]
    ref = pl.read_parquet(ANB_MK, columns=["qid", "ik14", *withheld])
    served = pl.read_parquet(S2, columns=["qid", "ik14", *frozen])
    for t in (ref, served):
        assert t.height == got.height and (t["qid"] == got["qid"]).all() and (t["ik14"] == got["ik14"]).all()
    differ = np.zeros(got.height, bool)
    for f in withheld:
        a, b = got[f].to_numpy().astype(np.float64), ref[f].to_numpy().astype(np.float64)
        differ |= (np.isnan(a) != np.isnan(b)) | (~np.isnan(a) & ~np.isnan(b) & (a != b))
    report = {"tree": str(MK_TREE / "src"), "staged_from": str(staged), "rows": got.height, "seconds_with_fresh_caches": round(seconds, 1),
              "workers": workers, "rows_differing_from_anb_mk": int(differ.sum()),
              **{f: compare(got[f].to_numpy(), ref[f].to_numpy()) for f in withheld},
              **{f: compare(got[f].to_numpy(), served[f].to_numpy()) for f in frozen},
              "rows_ana_max_changed": int(((got["ana_max"] != got["anb_max"]).fill_null(True)
                                           & got["ana_max"].is_not_null()).sum())}
    (OUT / "analogs_mk.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def ranker(release: str, n: int = 400) -> None:
    import casmi.rank as rank

    boosters, parity_path, overlay = RELEASES[release]
    if not Path(rank.__file__).resolve().is_relative_to(overlay):
        raise SystemExit(f"casmi.rank imported from {rank.__file__}, not the staged overlay {overlay}")
    keys = ["qid", "ik14"]
    keep = pl.scan_parquet(parity_path).select("qid").unique().sort("qid").collect().sample(n, seed=SEED)
    parity = pl.scan_parquet(parity_path).join(keep.lazy(), on="qid", how="semi").collect()
    withheld = [c for c in parity.columns if c.startswith("anb_")]
    cands = (pl.scan_parquet(CANDS).join(keep.lazy(), on="qid", how="semi").collect()
             .join(parity.select(*keys, *withheld), on=keys, how="left", validate="1:1", maintain_order="left"))
    assert cands.height == parity.height, (cands.height, parity.height)
    # the managed boosters, and the stage-2 directory the overlay serves them from (submit.py's --ranker-s2 default)
    models = {"managed": boosters, "staged": overlay.parent / "data/models/ranker_s2"}
    got = cands.select(*keys, **{k: pl.Series(rank.predict(d, cands)) for k, d in models.items()})
    j = got.join(parity.select(*keys, "score_served"), on=keys, validate="1:1")
    report = {"release": release, "parity": str(parity_path), "rank": rank.__file__, "models": {k: str(d) for k, d in models.items()}, "queries": n, "rows": j.height,
              "withheld_columns": withheld, "matched": int(j["score_served"].is_not_null().sum()),
              **{k: compare(j[k].to_numpy(), j["score_served"].to_numpy()) for k in models}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("ranker.json" if release == "nbl" else f"ranker_{release}.json")).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["analogs", "analogs_mk", "ranker"])
    ap.add_argument("--release", choices=sorted(RELEASES), default="nbl", help="the release `ranker` reads")
    ap.add_argument("--workers", type=int, default=4, help="analogs_mk's processes")
    args = ap.parse_args()
    if args.check == "ranker":
        ranker(args.release)
    elif args.check == "analogs_mk":
        analogs_mk(args.workers)
    else:
        analogs()


if __name__ == "__main__":
    main()
