"""Toy T-D, G1: the whole one-exchange closure of the pre-2017 NP world at a target's formula, and the truth's rank
in it under spectrum-free priors.

A product is a pair (marked world core c, vocabulary substituent b) with f(c) + f(b) = the target's formula and
heavy(c) >= heavy(b) (the core is at least half of the product). Pairs that are a world molecule already (c carries
b in the world) are listed structures and counted apart (`listed`), not as closure members. A truth is reached when
one of its own cuts is a closure pair. Counting is over pairs (c, b), an upper bound on distinct products: a
product with k qualifying cuts appears k times (`multiplicity.py` estimates k).

Priors (higher is better), scored for every pair; the truth takes its best representation:
- P1 = log m(c) + log v(b): m(c) world molecules carrying the marked core, v(b) world cores carrying b.
- P2 = log sum_a m(c, a) rate(a -> b) over the world substituents a on c (series transform rate, leave-one-core-
  out; rates.parquet), ties broken by P1 (+1e-6 P1). No observed transform from any a on c: log 1e-12.
- P3 = log m(c) + log p(b | env(c)): site prior, env = radius-1 environment of the attachment atom (env.py),
  p = (n(env, b) + q(b)) / (n(env) + 1), q(b) = v(b) / sum v.
- P4 = log m(c) + log(sum_a m(c, a) rate(a -> b) / m(c) + p(b | env(c))): series transforms and site prior mixed.
None of them is fitted on targets. Rank = expected rank over ties among closure pairs; RR@25 = expected reciprocal
rank (0 beyond 25). Truth columns s0..s3 are its best score under P1..P4.

    python closure.py G1_DIR OUT_DIR [limit|0] [POP_DIR|-]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl

from casmi.usage import Scope, process

ROOT = Path("/home/marvin/Documents/repositories/casmi")
MMP = ROOT / "data/tmp/mmp_20261109"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from index import ELEMENTS  # noqa: E402

NE = len(ELEMENTS)
HEAVY = np.array([e != "H" for e in ELEMENTS], np.bool_)
EPS = 1e-9


@nb.njit(cache=True)
def fkey(v):
    h = np.int64(1469598103934665603 & 0x7FFFFFFFFFFFFFFF)
    for i in range(v.shape[0]):
        h = (h ^ np.int64(v[i] + 1)) * np.int64(1099511628211)
    return h


@nb.njit(cache=True)
def keys_of(fvec):
    out = np.empty(fvec.shape[0], np.int64)
    for i in range(fvec.shape[0]):
        out[i] = fkey(fvec[i].astype(np.int64))
    return out


def csr(group: np.ndarray, n: int) -> np.ndarray:
    start = np.zeros(n + 1, np.int64)
    np.add.at(start, group.astype(np.int64) + 1, 1)
    return np.cumsum(start)


@nb.njit(cache=True)
def find(arr, lo, hi, x):
    i = np.searchsorted(arr[lo:hi], x) + lo
    if i < hi and arr[i] == x:
        return i
    return -1


@nb.njit(cache=True)
def p2_score(c, b, cs_start, cs_sid, cs_m, r_start, r_b, r_rate):
    s = 0.0
    for j in range(cs_start[c], cs_start[c + 1]):
        a = cs_sid[j]
        i = find(r_b, r_start[a], r_start[a + 1], b)
        if i >= 0:
            s += cs_m[j] * r_rate[i]
    return s


K = 4  # priors scored per pair: P1, P2, P3, P4


@nb.njit(cache=True)
def pair_scores(c, b, logm_c, logv_b, cs_start, cs_sid, cs_m, r_start, r_b, r_rate,
                env_of, es_start, es_sid, es_n, env_n, q_b, out):
    """The K prior scores of pair (c, b), written into out[0:K]. log m(c) and log v(b) are passed in."""
    out[0] = logm_c + logv_b
    s2 = p2_score(c, b, cs_start, cs_sid, cs_m, r_start, r_b, r_rate)
    out[1] = np.log(s2 + 1e-12) + 1e-6 * out[0]
    e = env_of[c]
    i = find(es_sid, es_start[e], es_start[e + 1], b)
    n_eb = es_n[i] if i >= 0 else 0.0
    p3 = (n_eb + q_b) / (env_n[e] + 1.0)
    out[2] = logm_c + np.log(p3)
    out[3] = logm_c + np.log(s2 / np.exp(logm_c) + p3)


@nb.njit(parallel=True, cache=True)
def count_all(tf, t_s, keys_sorted, keys_fid, fvec, heavy_mask,
              v_sid, v_fid, v_logv, v_q, core_start, core_cid, core_logm,
              cs_start, cs_sid, cs_m, r_start, r_b, r_rate, env_of, es_start, es_sid, es_n, env_n):
    """Per target: pairs, listed, then per prior k: greater, ties (ties include the truth's own best pair).
    t_s[t, k] is the truth's best score under prior k (NaN for an unreached truth: counts are then -1)."""
    n = tf.shape[0]
    ne = tf.shape[1]
    out = np.full((n, 2 + 2 * K), -1, np.int64)
    for t in nb.prange(n):
        f = tf[t]
        hf = 0
        for e in range(ne):
            if heavy_mask[e]:
                hf += f[e]
        reached = not np.isnan(t_s[t, 0])
        pairs = 0
        listed = 0
        gt = np.zeros(K, np.int64)
        eq = np.zeros(K, np.int64)
        sc = np.empty(K, np.float64)
        h = np.empty(ne, np.int64)
        for k in range(v_sid.shape[0]):
            g = fvec[v_fid[k]]
            ok = True
            hg = 0
            for e in range(ne):
                h[e] = f[e] - g[e]
                if h[e] < 0:
                    ok = False
                    break
                if heavy_mask[e]:
                    hg += g[e]
            if not ok or hf - hg < hg or hf - hg == 0:
                continue
            key = fkey(h)
            i = np.searchsorted(keys_sorted, key)
            if i >= keys_sorted.shape[0] or keys_sorted[i] != key:
                continue
            fid = keys_fid[i]
            same = True
            for e in range(ne):
                if fvec[fid, e] != h[e]:
                    same = False
            if not same:
                continue
            b = v_sid[k]
            for j in range(core_start[fid], core_start[fid + 1]):
                c = core_cid[j]
                if find(cs_sid, cs_start[c], cs_start[c + 1], b) >= 0:
                    listed += 1
                    continue
                pairs += 1
                if not reached:
                    continue
                pair_scores(c, b, core_logm[j], v_logv[k], cs_start, cs_sid, cs_m, r_start, r_b, r_rate,
                            env_of, es_start, es_sid, es_n, env_n, v_q[k], sc)
                for p in range(K):
                    if sc[p] > t_s[t, p] + EPS:
                        gt[p] += 1
                    elif sc[p] > t_s[t, p] - EPS:
                        eq[p] += 1
        out[t, 0] = pairs
        out[t, 1] = listed
        if reached:
            for p in range(K):
                out[t, 2 + 2 * p] = gt[p]
                out[t, 3 + 2 * p] = eq[p]
    return out


def expected_rr(greater: np.ndarray, ties: np.ndarray, top: int = 25) -> np.ndarray:
    """E[1/rank] with rank uniform over greater+1 .. greater+ties (ties counts the truth); 0 past `top`."""
    out = np.zeros(len(greater))
    for i, (g, e) in enumerate(zip(greater, ties)):
        if g < 0 or e <= 0 or g >= top:
            continue
        ranks = np.arange(g + 1, g + e + 1)
        out[i] = np.where(ranks <= top, 1.0 / ranks, 0.0).mean()
    return out


def load(g1: Path):
    form = pl.read_parquet(g1 / "formulas.parquet")
    fvec = form.select(ELEMENTS).to_numpy().astype(np.int16)
    keys = keys_of(fvec)
    order = np.argsort(keys)
    assert len(np.unique(keys)) == len(keys), "formula key collision"
    cores = pl.read_parquet(g1 / "cores.parquet", columns=["cid", "fid", "m"]).sort("fid", "cid")
    core_start = csr(cores["fid"].to_numpy(), form.height)
    subs = pl.read_parquet(g1 / "subs.parquet", columns=["sid", "sub", "fid", "cores", "vocab"])
    voc = subs.filter("vocab")
    cs = pl.read_parquet(g1 / "cs.parquet")
    rates = pl.read_parquet(g1 / "rates.parquet")
    return dict(
        form=form, fvec=fvec, keys_sorted=keys[order], keys_fid=order.astype(np.int64), subs=subs,
        v_sid=voc["sid"].to_numpy().astype(np.int64), v_fid=voc["fid"].to_numpy().astype(np.int64),
        v_logv=np.log(voc["cores"].to_numpy().astype(np.float64)),
        core_start=core_start, core_cid=cores["cid"].to_numpy().astype(np.int64),
        core_logm=np.log(cores["m"].to_numpy().astype(np.float64)),
        cs_start=csr(cs["cid"].to_numpy(), int(cores["cid"].max()) + 1), cs_sid=cs["sid"].to_numpy().astype(np.int64),
        cs_m=cs["m"].to_numpy().astype(np.float64),
        r_start=csr(rates["a"].to_numpy(), subs.height), r_b=rates["b"].to_numpy().astype(np.int64),
        r_rate=rates["rate"].to_numpy().astype(np.float64), **site_prior(g1, voc))


def site_prior(g1: Path, voc: pl.DataFrame) -> dict:
    """p(b | env(c)) tables from env.py: per environment index, its vocabulary substituents (CSR) and counts."""
    env = pl.read_parquet(g1 / "env.parquet").sort("cid")
    en = pl.read_parquet(g1 / "env_n.parquet").sort("env").with_row_index("e")
    es = pl.read_parquet(g1 / "env_sub.parquet").join(en.select("env", "e"), on="env").sort("e", "sid")
    q = voc["cores"].to_numpy().astype(np.float64)
    return dict(env_of=env.join(en.select("env", "e"), on="env", how="left").sort("cid")["e"].to_numpy().astype(np.int64),
                es_start=csr(es["e"].to_numpy(), en.height), es_sid=es["sid"].to_numpy().astype(np.int64),
                es_n=es["n"].to_numpy().astype(np.float64), env_n=en["n"].to_numpy().astype(np.float64),
                v_q=q / q.sum())


def truth_side(g1: Path, d: dict, pop: Path | None = None, reps: bool = False):
    """Targets and their best closure representation. Default population: the 3,000 post-2017 targets of
    mmp_20261109, without the 24 the world holds under another key. `pop`: a directory with `sample.parquet` (id,
    ik14, formula, heavy, ...) and `cuts.parquet` (mmp_reach CUTS rows), from `truths.py`."""
    if pop is None:
        s = pl.read_parquet(MMP / "sample.parquet", columns=["id", "group", "ik14", "formula", "heavy", "known",
                                                             "tautomer_known", "nn_tanimoto"])
        s = s.filter((pl.col("group") == "target") & ~pl.col("known") & ~pl.col("tautomer_known"))
        cuts = pl.read_parquet(MMP / "sample_cuts.parquet", columns=["id", "core", "sub", "n_core", "n_sub"])
    else:
        s = pl.read_parquet(pop / "sample.parquet")
        cuts = pl.read_parquet(pop / "cuts.parquet", columns=["id", "core", "sub", "n_core", "n_sub"])
    cuts = cuts.filter(
        pl.col("id").is_in(s["id"].implode()) & (pl.col("n_core") >= pl.col("n_sub")))
    cores = pl.read_parquet(g1 / "cores.parquet", columns=["cid", "core", "m"])
    voc = d["subs"].filter("vocab").select("sid", "sub", v="cores")
    rep = cuts.join(cores, on="core").join(voc, on="sub").unique(["id", "cid", "sid"])
    cs_start, cs_sid = d["cs_start"], d["cs_sid"]
    cid, sid = rep["cid"].to_numpy(), rep["sid"].to_numpy()
    listed = np.array([sid_ in cs_sid[cs_start[c]:cs_start[c + 1]] for c, sid_ in zip(cid, sid)], bool)
    vpos = {int(x): i for i, x in enumerate(d["v_sid"])}
    sc = np.full((len(cid), K), np.nan)
    tmp = np.empty(K)
    for r, (c, b, m, v) in enumerate(zip(cid, sid, rep["m"].to_numpy(), rep["v"].to_numpy())):
        pair_scores(int(c), int(b), np.log(m), np.log(v), d["cs_start"], d["cs_sid"], d["cs_m"], d["r_start"], d["r_b"],
                    d["r_rate"], d["env_of"], d["es_start"], d["es_sid"], d["es_n"], d["env_n"], d["v_q"][vpos[int(b)]], tmp)
        sc[r] = tmp
    rep = rep.with_columns(listed=pl.Series(listed), **{f"s{k}": pl.Series(sc[:, k]) for k in range(K)}).filter(~pl.col("listed"))
    best = rep.group_by("id").agg(*[pl.col(f"s{k}").max() for k in range(K)], reps=pl.len())
    s = s.join(best, on="id", how="left")
    s = s.with_columns(reached=pl.col("s0").is_not_null(), n_listed_reps=pl.lit(int(listed.sum())))
    return (s, rep.select("id", "cid", "sid", *[f"s{k}" for k in range(K)])) if reps else s


def target_formulas(s: pl.DataFrame) -> np.ndarray:
    from index import parse
    rows = []
    for f in s["formula"].to_list():
        p = parse(f)
        rows.append([p.get(e, 0) for e in ELEMENTS] if p else [-1] * NE)
    return np.array(rows, np.int64)


def main(g1: Path, out: Path, limit: int = 0, pop: Path | None = None) -> dict:
    t0 = time.time()
    d = load(g1)
    s = truth_side(g1, d, pop)
    if limit:
        s = s.sample(limit, seed=0)
    tf = target_formulas(s)
    t_s = s.select([pl.col(f"s{k}").fill_null(np.nan) for k in range(K)]).to_numpy().astype(np.float64)
    t1 = time.time()
    res = count_all(tf, t_s, d["keys_sorted"], d["keys_fid"], d["fvec"], HEAVY,
                    d["v_sid"], d["v_fid"], d["v_logv"], d["v_q"], d["core_start"], d["core_cid"], d["core_logm"],
                    d["cs_start"], d["cs_sid"], d["cs_m"], d["r_start"], d["r_b"], d["r_rate"],
                    d["env_of"], d["es_start"], d["es_sid"], d["es_n"], d["env_n"])
    t2 = time.time()
    reached = s["reached"].to_numpy()
    cols = {"pairs": res[:, 0], "listed": res[:, 1]}
    for k in range(K):
        g, e = res[:, 2 + 2 * k], res[:, 3 + 2 * k]
        cols |= {f"greater_p{k + 1}": g, f"ties_p{k + 1}": e,
                 f"rank_p{k + 1}": np.where(reached, g + (e + 1) / 2, np.nan),
                 f"rr_p{k + 1}": np.where(reached, expected_rr(g, e), 0.0)}
    cols["rank_p0"] = np.where(reached, (res[:, 0] + 1) / 2, np.nan)
    s = s.with_columns(**{k: pl.Series(v) for k, v in cols.items()})
    out.mkdir(parents=True, exist_ok=True)
    s.write_parquet(out / "targets.parquet")
    return {"targets": s.height, "reached": float(reached.mean()), "load_s": t1 - t0, "count_s": t2 - t1,
            "priors": K}


if __name__ == "__main__":
    g1, out = Path(sys.argv[1]), Path(sys.argv[2])
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    pop = Path(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None
    with Scope() as scope:
        meta = main(g1, out, limit, pop)
    meta |= {"scope": scope.report(), "main": process()}
    (out / "closure.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
