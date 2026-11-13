"""Phase-2 obs: how a query's several spectra combine (CPU; phase-1 per-candidate inverse scores).

Every spectrum of a structure has the same candidate list in the phase-1 populations (`inverse_eval.py`), so a
structure is a query. For k spectra drawn as in the test (`casmi.data.splits.TEST_SPECTRA_COUNTS`), the true
structure's within-formula reciprocal rank (owner + same-formula decoys + hard decoys) under: a random single
spectrum, the mean of the scores (serving `*_mean`), their max (`*_max`), the best single spectrum (oracle), and
a confidence-weighted mean of per-spectrum log-softmaxes (exploratory).

    uv run python -m scripts.weight_space.p2_obs_multispec [--paired-k]

`--paired-k` (added after the first run showed the fixed-k curve mixes different structure subsets): k = 1..4 on
the same structures (those with >= 4 spectra), written to multispec_paired_k.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / "data/tmp/weight_space_20261108/inverse"
OUT = ROOT / "data/tmp/weight_space_20261108/phase2/obs"
COUNTS = {1: 55, 2: 97, 3: 99, 4: 106, 5: 24, 6: 14, 7: 5}
DRAWS = 20


def rr(score: np.ndarray, owner: int) -> float:
    return 1.0 / (1 + int((score > score[owner]).sum()))


def logsoftmax(x):
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def analyse(path: Path, sources=(0, 1, 3), score="sum", libs=None, fixed_k=None, seed=0, min_n=None) -> dict:
    z = np.load(path)
    keep = np.isin(z["cand_src"], sources)
    s = {"sum": z["bi"] + z["xe"], "isomer": z["bi"], "cross": z["xe"]}[score]
    cs = z["cand_spec"]
    mol = z["spec_mol"]
    rng = np.random.default_rng(seed)
    sizes, probs = np.array(list(COUNTS)), np.array(list(COUNTS.values()), float)
    probs /= probs.sum()
    # per spectrum: candidate scores in a fixed order (owner first) - candidate order is the same per structure
    order = np.argsort(cs, kind="stable")
    cs_s, s_s, src_s, row_s = cs[order], s[order], z["cand_src"][order], z["cand_row"][order]
    keep_s = keep[order]
    bounds = np.searchsorted(cs_s, np.arange(len(mol) + 1))
    per_spec = {}
    for i in range(len(mol)):
        a, b = bounds[i], bounds[i + 1]
        k = keep_s[a:b]
        key = np.lexsort((row_s[a:b][k], src_s[a:b][k]))
        per_spec[i] = (s_s[a:b][k][key], int(np.flatnonzero(src_s[a:b][k][key] == 0)[0]))
    groups = pl.DataFrame({"i": np.arange(len(mol)), "mol": mol}).group_by("mol").agg("i")
    out = {m: [] for m in ("single", "mean", "max", "oracle", "confw")}
    n_q = []
    for m, idx in groups.iter_rows():
        idx = np.array(idx)
        if libs is not None and not libs[idx].all():
            continue
        if min_n is not None and len(idx) < min_n:
            continue
        res = {k: 0.0 for k in out}
        for _ in range(DRAWS):
            k = fixed_k or int(rng.choice(sizes, p=probs))
            if fixed_k and len(idx) < fixed_k:
                break
            sub = rng.choice(idx, min(k, len(idx)), replace=False)
            S = np.stack([per_spec[i][0] for i in sub])
            o = per_spec[sub[0]][1]
            res["single"] += np.mean([rr(S[j], o) for j in range(len(sub))])
            res["mean"] += rr(S.mean(0), o)
            res["max"] += rr(S.max(0), o)
            res["oracle"] += max(rr(S[j], o) for j in range(len(sub)))
            L = np.stack([logsoftmax(x) for x in S])
            p = np.exp(L)
            ent = -(p * L).sum(1) / np.log(S.shape[1]) if S.shape[1] > 1 else np.zeros(len(sub))
            w = np.clip(1 - ent, 1e-3, None)
            res["confw"] += rr((w[:, None] * L).sum(0), o)
        else:
            for k_ in out:
                out[k_].append(res[k_] / DRAWS)
            n_q.append(len(idx))
    arr = {k: np.array(v) for k, v in out.items()}
    boot = np.random.default_rng(1).integers(0, len(arr["mean"]), (4000, len(arr["mean"])))
    summ = {"n_queries": len(arr["mean"]), "spectra_per_structure_mean": float(np.mean(n_q))}
    for k, v in arr.items():
        summ[k] = float(v.mean())
        if k != "mean":
            d = v - arr["mean"]
            reps = d[boot].mean(1)
            summ[f"{k}-mean"] = [float(d.mean()), float(np.quantile(reps, .025)), float(np.quantile(reps, .975))]
    return summ


def main():
    import sys
    from casmi.spectra import LIB_INDEX, SpectrumStore
    lib = np.asarray(SpectrumStore().lib_id)
    res = {}
    paired = "--paired-k" in sys.argv
    for ck in ("frag", "mined8x"):
        for pop, f in (("npx", f"eval_{ck}_npx.npz"), ("val", f"eval_{ck}.npz")):
            z = np.load(P1 / f)
            l = lib[z["specs"]]
            subsets = {"all": None} if pop == "npx" else {"e180": l == LIB_INDEX["enveda-180"], "other": l != LIB_INDEX["enveda-180"]}
            for sname, mask in subsets.items():
                if paired:
                    # the same structures (>= 4 spectra) at every k, so the k curve is not a subset effect
                    for k in (1, 2, 3, 4):
                        key = f"{ck}|{pop}|{sname}|sum|paired_k{k}"
                        res[key] = analyse(P1 / f, libs=mask, fixed_k=k, min_n=4)
                        print(key, round(res[key]["mean"], 4), round(res[key]["oracle"], 4), res[key]["n_queries"], flush=True)
                    continue
                for score in ("sum", "isomer", "cross"):
                    key = f"{ck}|{pop}|{sname}|{score}"
                    res[key] = analyse(P1 / f, score=score, libs=mask)
                    print(key, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[key].items()}), flush=True)
                for k in (1, 2, 3, 4):
                    key = f"{ck}|{pop}|{sname}|sum|k{k}"
                    res[key] = analyse(P1 / f, libs=mask, fixed_k=k)
                    print(key, round(res[key]["mean"], 4), res[key]["n_queries"], flush=True)
    (OUT / ("multispec_paired_k.json" if paired else "multispec.json")).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
