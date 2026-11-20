"""Does intensity allocation separate W1's failing C2 pairs? The trained intensity models, real vs destroyed intensities.

    PYTHONPATH=src python scripts/c2rank/allocation.py store OUT    # CPU: the 1c set's query spectra in 3 variants
    PYTHONPATH=src python scripts/c2rank/allocation.py score OUT    # GPU (mlq): c2's writer and fwd-v2 on every variant
    PYTHONPATH=src python scripts/c2rank/allocation.py read OUT     # CPU: paired truth-vs-rival reads

Set: explain.py's candidates (W1-failed C2 queries: truth, every rival above it, up to 20 below). Each query's spectra
are written to a small spectrum store three times: `real`; `shuf`, intensities permuted among a spectrum's peaks
(m/z kept, seeded); `flat`, every peak the same intensity. A scorer's paired win rate of the truth over an
above-rival under `real` minus under `shuf`/`flat` is what intensity allocation contributes beyond which ions are
present, conditional on peak selection. All variants start with the same top 64 real peaks per scan. The writer
also divides its checkpoint's peak budget among the retained scans. Freeze that final selection on the real scan
before permuting the weights of the retained ions. The forward reader can use all 64 peaks in each scan.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
HEAD = ROOT / "data/tmp/c2rank_20261119/headroom"
C2 = ROOT / "runs/aligned/c2"
FWD = ROOT / "runs/forward/v2/best.pt"
CANDS = ROOT / "data/aligned/cands_w1_all"
VARIANTS = ("real", "shuf", "flat")
CAP = 64


def fixed_writer_peaks(acquired, queries: pl.DataFrame, peak_budget: int):
    """Freeze each real scan's final writer quota. The acquisitions follow the flattened order in queries."""
    owners = list(queries.select("qid", "variant").iter_rows())
    scan_counts = queries["spectra"].list.len().to_numpy()
    starts = np.cumsum(np.r_[0, scan_counts[:-1]])
    real_groups = {qid: (start, count) for (qid, variant), start, count in zip(owners, starts, scan_counts, strict=True)
                   if variant == "real"}
    masses, weights, offsets = [], [], [0]
    for (qid, variant), start, count in zip(owners, starts, scan_counts, strict=True):
        real_start, real_count = real_groups[qid]
        if count != real_count or count == 0:
            raise ValueError(f"inconsistent or empty scan list for query {qid}, variant {variant}")
        quota = peak_budget // count
        for slot in range(count):
            r = real_start + slot
            i = start + slot
            real = slice(*acquired.peak_off[r:r + 2])
            current = slice(*acquired.peak_off[i:i + 2])
            mz = acquired.p_mz[real]
            if not np.array_equal(mz, acquired.p_mz[current]):
                raise ValueError(f"initial peak masses differ across variants for query {qid}, scan {slot}")
            w = acquired.p_w[current]
            if len(mz) > quota:
                real_w = acquired.p_w[real]
                keep = np.sort(np.argsort(-real_w, kind="stable")[:quota])
                mz = mz[keep]
                if variant == "shuf":
                    # Draw once per physical query/scan, independently of candidate identity or batch.
                    w = np.random.default_rng([qid, slot]).permutation(real_w[keep])
                else:
                    w = w[keep]
            masses.append(mz)
            weights.append(w)
            offsets.append(offsets[-1] + len(mz))
    return replace(acquired, peak_off=np.asarray(offsets, dtype=acquired.peak_off.dtype),
                   p_mz=np.concatenate(masses), p_w=np.concatenate(weights))


def store(out: Path) -> None:
    from casmi.spectra import SpectrumStore

    rng = np.random.default_rng(0)
    src = SpectrumStore()
    c = pl.read_parquet(HEAD / "explain.parquet", columns=["qid", "ik14", "role", "pool"])
    q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid").join(c.select("qid").unique(), on="qid").sort("qid")
    spec = [int(s) for sp in q["spectra"] for s in sp if src.adduct_id[s] >= 0]
    st = out / "store"
    st.mkdir(parents=True, exist_ok=True)
    mz, it, off = [], [], [0]
    n_peaks = np.diff(src.peak_off)[spec]
    for v in VARIANTS:
        for s in spec:
            m, i = (np.asarray(a) for a in src.peaks(s))
            if len(m) > CAP:
                keep = np.sort(np.lexsort((m, -i))[:CAP])  # most intense, ties lower m/z; back in m/z order
                m, i = m[keep], i[keep]
            i = i.copy()
            if v == "shuf":
                rng.shuffle(i)
            elif v == "flat":
                i[:] = i.max() if len(i) else 0
            mz.append(np.asarray(m))
            it.append(i)
            off.append(off[-1] + len(m))
    np.save(st / "mz.npy", np.concatenate(mz).astype(src.mz.dtype))
    np.save(st / "intensity.npy", np.concatenate(it).astype(src.intensity.dtype))
    np.save(st / "peak_off.npy", np.asarray(off, src.peak_off.dtype))
    np.save(st / "ce.npy", np.concatenate([src.ce[spec]] * len(VARIANTS)))
    meta = src.meta[spec]
    pl.concat([meta] * len(VARIANTS)).write_parquet(st / "meta.parquet")
    shutil.copy(src.path / "adducts.txt", st / "adducts.txt")
    # pseudo-queries: (qid, variant) -> rows of the small store
    pos = {s: i for i, s in enumerate(spec)}
    pq = []
    for k, v in enumerate(VARIANTS):
        for qid, sp in q.select("qid", "spectra").iter_rows():
            rows = [k * len(spec) + pos[int(s)] for s in sp if int(s) in pos]
            pq.append((len(pq), qid, v, rows))
    pl.DataFrame(pq, schema=["pid", "qid", "variant", "spectra"], orient="row").write_parquet(out / "pseudo.parquet")
    sv = pl.read_parquet(HEAD / "serving.parquet", columns=["qid", "ik14", "smiles", "tf"])
    c.join(sv, on=["qid", "ik14"], how="left").write_parquet(out / "rows.parquet")
    info = {"queries": q.height, "spectra": len(spec), "rows": c.height, "over_64": int((n_peaks > 64).sum()),
            "over_128": int((n_peaks > 128).sum()), "peaks_median": float(np.median(n_peaks))}
    (out / "store.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def score(out: Path) -> None:
    import torch

    from casmi import usage
    from casmi.aligned.pack import Acquired
    from casmi.aligned.score import Candidates, ListReader, _cuda, plan
    from casmi.denovo.tokens import Vocab
    from casmi.forward.score import forward_scores
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore

    start = time.monotonic()
    st = SpectrumStore(out / "store")
    pq = pl.read_parquet(out / "pseudo.parquet").filter(pl.col("spectra").list.len() > 0)
    t = pq.select("pid", "qid").join(pl.read_parquet(out / "rows.parquet"), on="qid").sort("pid", maintain_order=True)
    report: dict = {"reads": t.height}
    with usage.Scope() as scope:
        model, state, device = _cuda(C2)
        sp = pq["spectra"].to_list()
        writer_queries = pq.with_columns(pl.col("spectra").list.head(model.config.spectra))
        writer_scans = writer_queries["spectra"].to_list()
        flat = np.concatenate([np.asarray(x, np.int64) for x in writer_scans])
        edges = np.cumsum([0, *(len(x) for x in writer_scans)])
        acq = Acquired.of(st, flat, Vocab(tuple(state["vocab"])))
        acq = fixed_writer_peaks(acq, writer_queries, model.config.peaks)
        own = {int(p): np.arange(a, b) for p, a, b in zip(pq["pid"], edges[:-1], edges[1:], strict=True)}
        cs = Candidates(CANDS)
        c = cs.rows(t["ik14"])
        ok = cs.canonical[c]
        formula = formula_counts(t["tf"].to_list())
        pid = t["pid"].to_numpy()[ok]
        bounds = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True])
        reader = ListReader(model, device, prior=False)
        with torch.inference_mode():
            sc = reader.read(plan(acq, model.config, cs, c[ok], bounds, [own[int(p)] for p in pid[bounds[:-1]]], formula[ok], random=False))
        writer = np.full(t.height, np.nan)
        writer[ok] = sc["writer_canon"]
        report |= {"writer_gpu_s": reader.gpu_s, "writer_fixed_peak_support": True,
                   "writer_peak_budget": model.config.peaks, "writer_scan_cap": model.config.spectra}
        del reader, model
        torch.cuda.empty_cache()
        tic = time.monotonic()
        qs = {int(p): [int(x) for x in s_] for p, s_ in zip(pq["pid"], sp, strict=True)}
        f = forward_scores(FWD, t.select(qid="pid", ik14="ik14", smiles="smiles"), qs, st, 8)
        report |= {"forward_s": time.monotonic() - tic}
        t.select("pid", "qid", "ik14").with_columns(pl.Series("writer", writer).fill_nan(None), f["fwd_ll"]).write_parquet(out / "scores.parquet")
    report |= {"seconds": time.monotonic() - start, "scope": scope.report(), "main": usage.process()}
    (out / "scores.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def read(out: Path) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from rep import per_query, representative

    s = pl.read_parquet(out / "scores.parquet").join(pl.read_parquet(out / "pseudo.parquet", columns=["pid", "variant"]), on="pid")
    r = pl.read_parquet(out / "rows.parquet", columns=["qid", "ik14", "role", "pool"]).join(
        pl.read_parquet(HEAD / "explain.parquet", columns=["qid", "ik14", "rank_score"]), on=["qid", "ik14"])
    r = representative(r)
    s = s.join(r, on=["qid", "ik14"])
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_width_chars(250)
    for x in ("writer", "fwd_ll"):
        t = s.filter(pl.col("role") == "truth").select("qid", "variant", tv=pl.col(x))
        p = s.filter(pl.col("role") != "truth").join(t, on=["qid", "variant"]).filter(pl.col(x).is_not_null(), pl.col("tv").is_not_null())
        p = p.with_columns(win=(pl.col("tv") > pl.col(x)).cast(pl.Float64) + 0.5 * (pl.col("tv") == pl.col(x)).cast(pl.Float64))
        w = p.pivot(on="variant", index=["qid", "ik14", "role", "pool"], values="win")
        print(x, "paired truth win rate by variant, equal query weight (real - shuf / real - flat = what allocation adds):")
        print(per_query(w, ["pool", "role"], [pl.len().alias("pairs"), *[pl.col(v).mean() for v in VARIANTS],
                                              (pl.col("real") - pl.col("shuf")).mean().alias("d_shuf"),
                                              (pl.col("real") - pl.col("flat")).mean().alias("d_flat")]))


def main() -> None:
    stage, out = sys.argv[1], Path(sys.argv[2])
    {"store": store, "score": score, "read": read}[stage](out)


if __name__ == "__main__":
    main()
