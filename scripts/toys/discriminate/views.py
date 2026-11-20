"""Query views and their formula tokens (CPU, after prepare.py).

    python scripts/toys/discriminate/views.py

A view is a set of one truth's spectra read together, as one query. Only spectra whose precursor is within 20 ppm
of the truth's [M+H]+ enter (`PPM`; the rest are mis-assigned precursors, 6% of spectra). The read view of every
truth: its spectra of the first library in `READ_ORDER` (a fixed, label-free order by acquisition quality) it has,
the first 16 by spec_id. Training views and training views of D truths: per library, its spectra shuffled and dealt in chunks of at most 16,
plus one single-spectrum view per chunk; at most `MAX_VIEWS` training views a truth (chunks of the larger
libraries first).

A token is one annotated ion formula of a view (heavy-atom formula and H, against the truth's formula): every
matched peak of every spectrum enters (no peak cap). Peak weight is sqrt(intensity / spectrum max). Per token:
the max and the mean weight over the view's spectra, the share of spectra holding it, the max weight in each
collision-energy bin (unknown, < 15, 15-35, > 35 eV; NCE read as NCE * precursor m/z / 500 eV; a stepped
energy as its mean), its element counts and the loss counts (truth formula minus it). Per view: the matched and
unmatched weight (what the formula tokens leave out) and the number of spectra.

Outputs views.npz in the scratch dir: view arrays (qid, kind 0 read / 1 train, token range, n_spectra, weights)
and token arrays (gid: the heavy formula's id in the pack's group dictionaries, h, feats f32).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
OUT = ROOT / "data/tmp/toys_20261119/discriminate"
CHUNK = 16
MAX_VIEWS = 8
SEED = 7
CE_EDGES = (15.0, 35.0)
PPM = 20.0
READ_ORDER = ("enveda-np-examples", "enveda-180", "pluskal_ms2", "massbank", "gnps", "mona", "msdial", "riken")


def ce_ev(ce: np.ndarray, units: np.ndarray, prec: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        v = np.nanmean(np.where(np.isfinite(ce), ce, np.nan), axis=1)
    v = np.where(units == "NCE", v * prec / 500.0, v)
    return np.where(units == "unknown", np.nan, v)


def main() -> None:
    from casmi import usage
    from casmi.chem import ELEMENT_INDEX

    start = time.monotonic()
    with usage.Scope() as scope:
        q = pl.read_parquet(OUT / "queries.parquet")
        pk = np.load(OUT / "peaks.npz")
        groups = np.load(OUT / "pack/group_ids.npy")
        dict_off, dict_keys = np.load(OUT / "pack/dict_off.npy"), np.load(OUT / "pack/dict_keys.npy")
        spec_ids = pk["spec_id"]
        meta = (pl.scan_parquet(ROOT / "data/corpus/spectra.parquet").select("spec_id", "lib", "ce_units", "ppm")
                .join(pl.DataFrame({"spec_id": spec_ids.astype(np.uint32)}).lazy(), on="spec_id", how="semi").collect())
        meta = pl.DataFrame({"spec_id": spec_ids.astype(np.uint32), "s": np.arange(len(spec_ids))}).join(meta, on="spec_id", how="left", maintain_order="left")
        ev = ce_ev(pk["ce"], meta["ce_units"].to_numpy().astype(str), pk["precursor_mz"])
        cebin = np.where(np.isnan(ev), 0, 1 + np.searchsorted(np.array(CE_EDGES), np.nan_to_num(ev)))
        s_of = {int(s): i for i, s in enumerate(spec_ids.tolist())}
        lib = meta["lib"].to_list()

        rng = np.random.default_rng(SEED)
        views = []  # (qid, kind, [spectrum indices])
        good = np.abs(meta["ppm"].fill_null(1e9).to_numpy()) <= PPM
        rank = {name: i for i, name in enumerate(READ_ORDER)}
        dropped = 0
        for qid, tier, spectra in q.select("qid", "tier", "spectra").iter_rows():
            by_lib: dict[str, list[int]] = {}
            for s in sorted(spectra):
                if good[s_of[s]]:
                    by_lib.setdefault(lib[s_of[s]], []).append(s_of[s])
            if not by_lib:
                dropped += 1
                continue
            first = min(by_lib, key=lambda name: (rank.get(name, len(rank)), name))
            views.append((qid, 0, by_lib[first][:CHUNK]))
            if tier != "D":
                continue
            mine = []
            for _, ss in sorted(by_lib.items(), key=lambda kv: -len(kv[1])):
                ss = rng.permutation(ss).tolist()
                for i in range(0, len(ss), CHUNK):
                    c = ss[i:i + CHUNK]
                    mine.append(c)
                    if len(c) > 1:
                        mine.append([c[int(rng.integers(len(c)))]])
            views.extend((qid, 1, c) for c in mine[:MAX_VIEWS])

        # peaks of every view, as rows
        off = pk["peak_off"]
        v_idx, v_spec = [], []
        for i, (_, _, ss) in enumerate(views):
            v_idx.extend([i] * len(ss))
            v_spec.extend(ss)
        v_idx, v_spec = np.array(v_idx), np.array(v_spec)
        n_pk = off[v_spec + 1] - off[v_spec]
        rows_v = np.repeat(v_idx, n_pk)
        rows_s = np.repeat(v_spec, n_pk)
        rows_p = np.concatenate([np.arange(off[s], off[s + 1]) for s in v_spec.tolist()])
        inten = pk["intensity"]
        smax = np.maximum.reduceat(inten, off[:-1][np.diff(off) > 0]) if len(inten) else np.zeros(0)
        spec_max = np.zeros(len(off) - 1, np.float32)
        spec_max[np.diff(off) > 0] = smax
        w = np.sqrt(np.clip(inten[rows_p] / np.maximum(spec_max[rows_s], 1e-12), 0, 1))
        matched = pk["matched"][rows_p]
        nspec = np.bincount(v_idx, minlength=len(views)).astype(np.float32)
        wm = np.bincount(rows_v, weights=w * matched, minlength=len(views))
        wu = np.bincount(rows_v, weights=w * ~matched, minlength=len(views))
        sub = pk["sub"][rows_p[matched]]
        H = ELEMENT_INDEX["H"]
        df = pl.DataFrame({"v": rows_v[matched], "s": rows_s[matched], "heavy": pk["heavy"][rows_p[matched]],
                           "h": sub[:, H].astype(np.int16), "w": w[matched].astype(np.float32),
                           "bin": cebin[rows_s[matched]].astype(np.int8), "sub": sub})
        # one weight per (view, spectrum, formula): a formula two peaks of one spectrum match keeps the larger
        df = df.group_by("v", "s", "heavy", "h").agg(pl.col("w").max(), pl.col("bin").first(), pl.col("sub").first())
        tok = df.group_by("v", "heavy", "h").agg(
            wmax=pl.col("w").max(), wsum=pl.col("w").sum(), n=pl.len(), sub=pl.col("sub").first(),
            *[pl.col("w").filter(pl.col("bin") == b).max().fill_null(0).alias(f"b{b}") for b in range(4)])
        tok = tok.sort("v", "wmax", descending=[False, True])
        vq = np.array([v[0] for v in views])
        qgroup = q["group"].to_numpy()[vq]
        gpos = np.searchsorted(groups, qgroup)
        tv = tok["v"].to_numpy()
        tg = gpos[tv]
        heavy = tok["heavy"].to_numpy()
        lo, hi = dict_off[tg], dict_off[tg + 1]
        gid = np.array([lo_ + np.searchsorted(dict_keys[lo_:hi_], k) for lo_, hi_, k in zip(lo.tolist(), hi.tolist(), heavy.tolist())], np.int64)
        assert (dict_keys[gid] == heavy).all(), "a token formula outside its group's dictionary"
        from casmi.inverse.annotate import formula_counts

        fvec = formula_counts(q["formula"].to_list()).astype(np.float32)[vq][tv]
        subv = np.stack(tok["sub"].to_numpy()).astype(np.float32)
        feats = np.concatenate([subv / 20.0, (fvec - subv) / 20.0,
                                tok.select("wmax").to_numpy(), (tok["wsum"].to_numpy() / nspec[tv])[:, None],
                                (tok["n"].to_numpy() / nspec[tv])[:, None],
                                tok.select("b0", "b1", "b2", "b3").to_numpy(),
                                np.log1p(nspec[tv])[:, None]], axis=1).astype(np.float32)
        t_off = np.concatenate([[0], np.cumsum(np.bincount(tv, minlength=len(views)))])
        np.savez(OUT / "views.npz", qid=vq.astype(np.int64), kind=np.array([v[1] for v in views], np.int8),
                 t_off=t_off, nspec=nspec, w_matched=wm.astype(np.float32), w_unmatched=wu.astype(np.float32),
                 gid=gid.astype(np.int32), h=tok["h"].to_numpy().astype(np.int16), feats=feats)
        per = np.diff(t_off)
        report = {"views": len(views), "queries_without_good_spectra": dropped, "read_views": int(sum(v[1] == 0 for v in views)), "tokens": int(t_off[-1]),
                  "tokens_per_read_view": np.percentile(per[np.array([v[1] for v in views]) == 0], [10, 50, 90, 100]).tolist(),
                  "matched_weight_share_read": float(wm[[v[1] == 0 for v in views]].sum() / (wm + wu)[[v[1] == 0 for v in views]].sum()),
                  "feats": int(feats.shape[1]), "seconds": time.monotonic() - start, "main": usage.process()}
    report["scope"] = scope.report()
    (OUT / "views.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
