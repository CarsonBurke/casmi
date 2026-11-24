"""Builds the yardstick's encoder-free cache, once: everything genrank's stage 0 computes that does not depend on the
inverse encoder (data/tmp/gen_20261122/far/adraw/stage0/: PREDICTION.md, rounds.py, probe.py, score.py).

Into CACHE (default data/tmp/inverse_yardstick_20261123/cache):
- rows.parquet: stage 0's round rows in rounds.parquet's order (qid, depth, kind, n_round, final, ik14, oracle, refs),
  with qi (the row's eval query, an index into eval_queries.parquet) and the noisy ladder's rungs (noisy0.1-0.4:
  Tanimoto to beam.corrupt of the truth's switch fingerprint, one draw per query, seed qid, as score.py).
- child.npz / diff.npz: each row's switch fingerprint (casmi.generate.switch.fingerprint, 2048 bits) as CSR on bits,
  and its edit from the parent (child minus parent, signed). A structure the switch grammar refuses has no bits, as
  score.py's bits_of. flips.npy: how often each bit flips over the sampled rows (score.py's AUC weights).
- probe_train.parquet + probe_train_bits.npy: probe.py's training structures (S1-P's clean split minus every z truth's
  ik14, one eligible spectrum each, seed 0, up to 120,000; spectrum-store row, mol_id) and their packed bits.
  bit_freq.npy: their bit frequencies (the prior).
- probe_val.parquet + probe_val_bits.npy: probe.py's second read, S1-P's selection structures it never trained on
  (row, mol_id, ik14).
  An encoder of another split reads the subset its own training also lacks.
- eval_queries.parquet (qid, spectra: store rows) and eval_truth_bits.npy (+ eval_truth_ok.npy): the 344 paired-half
  queries, sorted by qid, and their truths' bits.
- score_cands.parquet / score_queries.parquet: the inverse's candidate table over the round rows (qid, ik14, smiles,
  formula, featurised; inv_rounds/cands.parquet) and its queries' spectra.
- z_truths.parquet: all 688 z truths (qid, mol_id, ik14, pool), for the leakage check.
- manifest.json: inputs with their sha256, the switch/beam code's commit and sha256, counts, timings, usage.

The featurisation caches the inverse scores the round rows from (fp and molgraph, CASMI_CACHE_ROOT) are a clone of
gen's beam cache, which stage 0's prepare filled: `python -m casmi.disk clone SRC CACHE/featcache --keep-times`.

Runs under the gen tree, whose casmi has casmi.generate.switch (main's has not yet):

    CASMI_SRC=<gen>/src python build.py [--workers 4] [--cache DIR]      (cpujob; RDKit once per distinct structure)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats  # noqa: E402

R = Path(__file__).resolve().parents[3]
STAGE0 = R / "data/tmp/gen_20261122/far/adraw/stage0"
ADRAW = STAGE0.parent
SPLIT = R / "data/tmp/inverse2_20261121/refit/s1-novel-z"
CACHE = R / "data/tmp/inverse_yardstick_20261123/cache"
N_TRAIN = 120_000


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def _fp_chunk(smiles: list[str | None]) -> tuple[np.ndarray, np.ndarray]:
    """Packed switch fingerprints (rows, 256 uint8: the 32 words' bytes, bit b of the fingerprint at byte b // 8,
    bit b % 8: probe.py's unpackbits(..., bitorder="little")) and whether the grammar took each structure."""
    from rdkit import RDLogger

    from casmi.generate.switch import fingerprint, from_smiles
    RDLogger.DisableLog("rdApp.*")
    out = np.zeros((len(smiles), stats.BITS // 8), np.uint8)
    ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        g = from_smiles(s) if s else None
        if g is not None:
            out[i] = fingerprint(g.element, g.hs, g.bonds).view(np.uint8)
            ok[i] = True
    return out, ok


def fingerprints(smiles: list[str], workers: int) -> tuple[np.ndarray, np.ndarray]:
    chunks = [smiles[a : a + 4096] for a in range(0, len(smiles), 4096)]
    with mp.get_context("forkserver").Pool(workers) as pool:
        parts = pool.map(_fp_chunk, chunks, chunksize=1)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def unpack(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=1, bitorder="little")


def csr_rows(packed: np.ndarray, child: np.ndarray, parent: np.ndarray, chunk: int = 1 << 15):
    """The rows' child bits and their signed edits (child minus parent), as CSR, a chunk of rows at a time."""
    cs, ds = [], []
    for a in range(0, len(child), chunk):
        c = unpack(packed[child[a : a + chunk]]).astype(np.int8)
        p = unpack(packed[parent[a : a + chunk]]).astype(np.int8)
        cs.append(stats.csr_from_dense(c))
        ds.append(stats.csr_from_dense(c - p, signed=True))
    return stats.concat(cs), stats.concat(ds)


def flip_rates(packed: np.ndarray, child: np.ndarray, parent: np.ndarray, sample: np.ndarray) -> np.ndarray:
    """score.py's flips: per bit, the share of sampled rows whose edit changes it."""
    flips = np.zeros(stats.BITS)
    idx = np.flatnonzero(sample)
    for a in range(0, len(idx), 1 << 15):
        i = idx[a : a + (1 << 15)]
        flips += unpack(packed[child[i]] ^ packed[parent[i]]).sum(0)
    return flips / len(idx)


def probe_sets(eval_ik: set[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """probe.py's training rows and its S1-P-never-trained rows, selected as it selects them (before the bits)."""
    meta = pl.read_parquet(R / "data/corpus/spectra_store/meta.parquet", columns=["mol_id", "adduct_id", "n_peaks"]).with_row_index("row")
    bad = np.union1d(np.load(SPLIT / "inverse-prepared/splits/train_excluded_spectra.npy"),
                     np.load(SPLIT / "inverse-prepared/splits/val_spectra.npy"))
    structs = (pl.read_parquet(R / "data/corpus/structures.parquet", columns=["mol_id", "smiles", "key"])
               .select("mol_id", "smiles", ik14=pl.col("key").str.slice(0, 14)))
    tr = pl.read_parquet(SPLIT / "train-structures.parquet").filter(~pl.col("ik14").is_in(list(eval_ik)))
    elig = meta.filter((pl.col("adduct_id") >= 0) & (pl.col("n_peaks") > 0) & ~pl.col("row").is_in(bad.tolist()))
    one = elig.join(tr.select("mol_id"), on="mol_id", how="semi")
    one = one.sample(fraction=1.0, shuffle=True, seed=0).unique("mol_id", keep="first", maintain_order=True).head(N_TRAIN)
    one = one.join(structs, on="mol_id", how="left", maintain_order="left")  # the row order fixes the holdout
    val_ids = np.load(SPLIT / "inverse-prepared/splits/val_spectra.npy")
    vo = (meta.filter(pl.col("row").is_in(val_ids.tolist()) & (pl.col("adduct_id") >= 0))
          .join(pl.read_parquet(SPLIT / "train-structures.parquet").select("mol_id"), on="mol_id", how="anti")
          .unique("mol_id", keep="first", maintain_order=True).join(structs, on="mol_id", how="left", maintain_order="left"))
    return one.select("row", "mol_id", "smiles"), vo.select("row", "mol_id", "ik14", "smiles")


def eval_queries(truths: pl.DataFrame) -> pl.DataFrame:
    """probe.py's eval queries: the panel's query spectra (score_inverse.query_spectra, checked against the hold-out's
    own read there) of the paired half, by qid."""
    path = R / "data/tmp/gen_20261122/c3plan/inverse/score_inverse.py"
    spec = importlib.util.spec_from_file_location("score_inverse", path)
    si = importlib.util.module_from_spec(spec)
    sys.modules["score_inverse"] = si
    spec.loader.exec_module(si)
    return si.query_spectra().join(truths.select("qid"), on="qid", how="semi").select("qid", "spectra").sort("qid")


def code_identity(path: Path) -> dict:
    head = subprocess.run(["git", "-C", str(path.parent), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(path.parent), "status", "--porcelain", "--", str(path)],
                           capture_output=True, text=True).stdout.strip()
    return {"path": str(path), "commit": head, "dirty": bool(dirty), "sha256": sha(path)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from casmi import usage
    import casmi.generate.switch as switch

    out = a.cache
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    timing = {}
    beam_path = Path(switch.__file__).resolve().parents[3] / "scripts/editsearch/beam.py"
    with usage.Scope() as scope:
        rounds = pl.read_parquet(STAGE0 / "rounds.parquet")
        half = pl.read_parquet(ADRAW / "half/truths.parquet")
        z = pl.read_parquet(ADRAW / "truths.parquet")
        eval_ik = set(z["ik14"].to_list())
        one, vo = probe_sets(eval_ik)
        eq = eval_queries(half)
        assert eq.height == half.height, "a paired-half query without spectra"
        tq = half.filter(pl.col("qid").is_in(eq["qid"].implode())).sort("qid")
        timing["select_s"] = round(time.monotonic() - t0, 1)

        # every distinct structure once: round children and parents, probe structures, eval truths
        names = (pl.concat([rounds["smiles"], rounds["parent"], one["smiles"], vo["smiles"], tq["smiles"]])
                 .fill_null("").unique().sort())
        t = time.monotonic()
        packed, ok = fingerprints(names.to_list(), a.workers)
        timing["fingerprints_s"] = round(time.monotonic() - t, 1)
        lut = pl.DataFrame({"s": names, "i": np.arange(len(names), dtype=np.int64)})

        def index(col: pl.Series) -> np.ndarray:
            return (col.fill_null("").to_frame("s").join(lut, on="s", how="left", maintain_order="left")["i"].to_numpy())

        ci, pi = index(rounds["smiles"]), index(rounds["parent"])
        t = time.monotonic()
        child, diff = csr_rows(packed, ci, pi)
        sample = (rounds["kind"] == "sample").to_numpy()
        flips = flip_rates(packed, ci, pi, sample)
        timing["csr_s"] = round(time.monotonic() - t, 1)

        # the noisy ladder: beam.corrupt of the truth's fingerprint, one draw per query and rung (seed qid), as score.py
        spec = importlib.util.spec_from_file_location("beam", beam_path)
        beam = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(beam)
        truth = dict(half.select("qid", "smiles").iter_rows())
        rq = rounds["qid"].to_numpy()
        noisy = {t_: np.empty(len(rounds), np.float32) for t_ in stats.RUNGS}
        for q in np.unique(rq):
            tb = unpack(packed[index(pl.Series([truth[int(q)]]))])[0]
            fp = np.packbits(tb, bitorder="little").view(np.uint64)
            m = rq == q
            for t_ in stats.RUNGS:  # a fresh generator per rung, as score.py
                T = np.unpackbits(beam.corrupt(fp, t_, np.random.default_rng(int(q))).view(np.uint8), bitorder="little")
                noisy[t_][m] = stats.tanimoto_packed(packed[ci[m]], np.packbits(T, bitorder="little")[None])

        # the probe's structures: their bits; a structure the grammar refuses is dropped, as probe.py's switch_bits
        oi, vi = index(one["smiles"]), index(vo["smiles"])
        one, oi = one.filter(pl.Series(ok[oi])), oi[ok[oi]]
        vo, vi = vo.filter(pl.Series(ok[vi])), vi[ok[vi]]
        ti = index(tq["smiles"])
        y = unpack(packed[oi])
        freq = y.mean(0)
        del y

        qpos = {int(q): k for k, q in enumerate(eq["qid"].to_list())}
        qi = np.array([qpos[int(q)] for q in rq], np.int32)
        rows = rounds.select("qid", "depth", "kind", "n_round", "final", "ik14", "oracle", "refs").with_columns(
            qi=pl.Series(qi), **{f"noisy{t_:g}": noisy[t_] for t_ in stats.RUNGS})
        rows.write_parquet(out / "rows.parquet")
        np.savez(out / "child.npz", ptr=child.ptr, idx=child.idx)
        np.savez(out / "diff.npz", ptr=diff.ptr, idx=diff.idx, sgn=diff.sgn)
        np.save(out / "flips.npy", flips)
        one.write_parquet(out / "probe_train.parquet")
        np.save(out / "probe_train_bits.npy", packed[oi])
        np.save(out / "bit_freq.npy", freq)
        vo.write_parquet(out / "probe_val.parquet")
        np.save(out / "probe_val_bits.npy", packed[vi])
        eq.write_parquet(out / "eval_queries.parquet")
        np.save(out / "eval_truth_bits.npy", packed[ti])
        np.save(out / "eval_truth_ok.npy", ok[ti])
        # featurised: the inverse's graph cache gives the structure atoms (score_inverse.py nulls the scores of the rest)
        c = pl.read_parquet(STAGE0 / "inv_rounds/cands.parquet", columns=["qid", "ik14", "smiles", "formula", "featurised"])
        c.write_parquet(out / "score_cands.parquet")
        pl.read_parquet(STAGE0 / "inv_rounds/queries.parquet").write_parquet(out / "score_queries.parquet")
        z.select("qid", "mol_id", "ik14", "pool").write_parquet(out / "z_truths.parquet")
    inputs = [STAGE0 / "rounds.parquet", ADRAW / "half/truths.parquet", ADRAW / "truths.parquet",
              STAGE0 / "inv_rounds/cands.parquet", STAGE0 / "inv_rounds/queries.parquet",
              SPLIT / "train-structures.parquet", SPLIT / "inverse-prepared/splits/val_spectra.npy",
              SPLIT / "inverse-prepared/splits/train_excluded_spectra.npy"]
    manifest = {
        "inputs": {str(p): sha(p) for p in inputs},
        "code": {"switch": code_identity(Path(switch.__file__).resolve()), "beam": code_identity(beam_path),
                 "build": code_identity(Path(__file__).resolve())},
        "rows": rounds.height, "rounds": int(rounds.filter(pl.col("kind") == "path").height),
        "distinct_structures": len(names), "refused_by_grammar": int((~ok).sum()),
        "child_bits": int(child.ptr[-1]), "diff_bits": int(diff.ptr[-1]),
        "probe_train": one.height, "probe_val": vo.height, "eval_queries": eq.height,
        "eval_truths_read": int(ok[ti].sum()), "score_cands": c.height, "workers": a.workers,
        "timing": timing | {"seconds": round(time.monotonic() - t0, 1)}, "usage": scope.report()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "usage"}, indent=1, default=str))


if __name__ == "__main__":
    main()
