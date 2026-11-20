"""Fit a peak-free adduct likelihood and test its conditional ranking power in the T-P contests."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from casmi.chem import TEST_ADDUCTS
from casmi.e2s.isomers import _bits, _similarity
from casmi.usage import Scope, process

ALLOWED = ("enveda-180", "enveda-np-examples", "gnps", "massbank", "pluskal_ms2", "riken")
FRACTIONS = (0.125, 0.25, 0.5, 1.0)
PRIOR = Path("tmp/toys_20261119/prior")
OBS = Path("tmp/toys_20261119/observe")
NAD = len(TEST_ADDUCTS)


@njit(cache=True, parallel=True)
def near_series(ref, bits, bank, threshold):
    rejected = np.zeros(len(bank), np.bool_)
    for j in prange(len(bank)):
        n = _bits(bank[j])
        lo = np.searchsorted(bits, np.ceil(n * threshold))
        hi = np.searchsorted(bits, np.floor(n / threshold), side="right")
        for k in range(lo, hi):
            if _similarity(bank[j], n, ref, k) >= threshold:
                rejected[j] = True
                break
    return rejected


def sparse_fp(packed):
    return csr_matrix(np.unpackbits(np.ascontiguousarray(packed).view(np.uint8), axis=1).astype(np.float32))


def solve(x, y):
    shape = (x.shape[1] + 1, NAD)
    lam = 0.0005

    # Approximate diagonal curvature avoids repeated search along frequent and rare bits at one scale.
    # A single intercept-only pseudo-observation with uniform adduct labels keeps rare classes finite.
    prior = np.full(NAD, 1 / NAD)
    freq = (y.sum(0) + prior) / (len(y) + 1)
    prevalence = np.asarray(x.mean(0)).ravel()
    curvature = np.outer(np.r_[prevalence, 1.0], freq * (1 - freq))
    curvature[:-1] += lam
    scale = np.maximum(curvature, 1e-7) ** -0.5
    initial = np.zeros(shape)
    initial[-1] = np.log(freq) - np.log(freq).mean()

    last_grad = np.inf

    def objective(flat):
        nonlocal last_grad
        w = flat.reshape(shape) * scale
        z = x @ w[:-1] + w[-1]
        lp = z - logsumexp(z, axis=1, keepdims=True)
        grad = (np.exp(lp) - y) / len(y)
        loss = -(y * lp).sum() / len(y) + 0.5 * lam * (w[:-1] ** 2).sum()
        lp0 = w[-1] - logsumexp(w[-1])
        loss -= np.sum(prior * lp0) / len(y)
        grad0 = (np.exp(lp0) - prior) / len(y)
        deriv = np.vstack([x.T @ grad + lam * w[:-1], grad.sum(0) + grad0])
        last_grad = float(np.abs(deriv).max())
        return loss, (deriv * scale).ravel()

    def stop_at_physical_gradient(_):
        if last_grad < 2e-6:
            raise StopIteration

    opt = minimize(
        objective,
        (initial / scale).ravel(),
        jac=True,
        callback=stop_at_physical_gradient,
        method="L-BFGS-B",
        options={"maxiter": 900, "gtol": 1e-6, "ftol": 1e-11, "maxcor": 7},
    )
    grad = np.abs(opt.jac.reshape(shape) / scale).max()
    assert grad < 3e-6, (opt.message, grad)
    return opt.x.reshape(shape) * scale, dict(
        n=len(y), loss=float(opt.fun), gradient=float(grad), iterations=opt.nit, stop=str(opt.message)
    )


def logps(fp, w):
    z = sparse_fp(fp) @ w[:-1] + w[-1]
    return z - logsumexp(z, axis=1, keepdims=True)


def masks_to_freq(rows, ad):
    idx = np.unique(ad[rows])
    idx = idx[idx >= 0]
    out = np.zeros(NAD, float)
    if len(idx):
        out[idx] = 1 / len(idx)
    return out


def inputs(data):
    rng = np.random.default_rng(1901)
    prior = pl.read_parquet(data / PRIOR / "queries.parquet")
    q = pl.concat(
        [prior.filter(pl.col("panel").is_in(["X", "N"])), prior.filter(panel="M").sample(n=1200, seed=1919)]
    ).sort("q")
    meta = pl.read_parquet(
        data / "corpus/spectra_store/meta.parquet", columns=["mol_id", "lib", "adduct", "high_res"]
    ).with_row_index("spec")
    meta = meta.with_columns(
        ad=pl.col("adduct").replace_strict(
            dict(zip(TEST_ADDUCTS, range(NAD), strict=True)), default=-1, return_dtype=pl.Int16
        )
    )
    ad = meta["ad"].to_numpy()
    mids = meta["mol_id"].to_numpy()
    sources = meta["lib"].cast(pl.Categorical)
    codes, src = (
        sources.to_physical().to_numpy(),
        dict(pl.DataFrame({"id": sources.to_physical(), "name": meta["lib"]}).unique().iter_rows()),
    )
    corpus = pl.read_parquet(
        data / "corpus/structures.parquet", columns=["mol_id", "formula", "mass", "n_spectra"]
    )
    lib = pl.read_parquet(data / "library/structures.parquet", columns=["mol_id", "n_spectra"])
    assert np.array_equal(corpus["mol_id"], np.arange(len(corpus))) and np.array_equal(
        lib["mol_id"], np.arange(len(lib))
    )
    forms, mass, pop = corpus["formula"].to_list(), corpus["mass"].to_numpy(), lib["n_spectra"].to_numpy()
    m_ids = q.filter(panel="M")["t_mol"].to_list()
    g = meta.filter(
        (pl.col("ad") >= 0)
        & pl.col("high_res")
        & pl.col("lib").is_in(ALLOWED)
        & pl.col("mol_id").is_in(m_ids)
    )
    m_bags = {}
    for mid, source, rows in g.group_by("mol_id", "lib").agg(pl.col("spec").sort()).iter_rows():
        item = (source != "enveda-180", -len(rows), source)
        if mid not in m_bags or item < m_bags[mid][0]:
            m_bags[mid] = (item, rows)
    obs = pl.read_parquet(data / OBS / "npex_queries.parquet")
    xb = dict(obs.select("qid", "spec_id").iter_rows())
    xmid = dict(obs.select("qid", "eq").iter_rows())
    nb = dict(
        pl.read_parquet(data / "tmp/aligned_20261116/agents/forward/k1/queries.parquet")
        .select("qid", "spec_id")
        .iter_rows()
    )
    cases = []
    freq = []
    for code, panel, qid, t_row, t_mol, group, literature, pool in q.select(
        "q", "panel", "qid", "t_row", "t_mol", "group", "lit", "pool"
    ).iter_rows():
        if panel == "M":
            if t_mol not in m_bags:
                continue
            ids = m_bags[t_mol][1]
            ids = np.sort(rng.choice(ids, size=min(9, len(ids)), replace=False))
        else:
            ids = np.asarray((xb if panel == "X" else nb)[qid])
        a = masks_to_freq(ids, ad)
        if not a.any():
            continue
        assert np.all(mids[ids] == (xmid[qid] if panel == "X" else t_mol))
        mid = int(mids[ids[0]])
        ss = np.unique(codes[ids])
        source = src[ss[0]] if len(ss) == 1 else "mixed"
        cases.append(
            dict(
                q=code,
                qid=qid,
                panel=panel,
                pool=pool,
                mid=mid,
                row=t_row,
                group=group,
                lit=literature,
                source=source,
                mass=mass[mid],
                formula=forms[mid],
                ns=int(pop[mid]),
                nad=int((a > 0).sum()),
                nscan=len(ids),
                adducts=" ".join(TEST_ADDUCTS[k] for k in np.flatnonzero(a)),
                exotic=bool(np.any(a[[1, 2, 3, 4, 5, 7, 8, 9]])),
                specids=ids.tolist(),
            )
        )
        freq.append(a)
    cases = pl.DataFrame(cases, infer_schema_length=None).with_row_index("i")
    assert cases.select("panel", "qid").unique().height == len(cases)
    # Existing training roles and exact positional spectrum mapping.
    pack = data / "aligned/wpack2"
    s = pl.read_parquet(pack / "spectra.parquet", columns=["spec_id", "mol", "role"])
    mol = pl.read_parquet(pack / "molecules.parquet", columns=["mol_id", "train", "key"])
    # spec_id in these frozen bags and wpack is the SpectrumStore row, not its gapped raw ID column.
    assert np.array_equal(mids[s["spec_id"].to_numpy()], mol["mol_id"].to_numpy()[s["mol"].to_numpy()])
    s = s.filter(pl.Series(mol["train"].to_numpy()[s["mol"].to_numpy()]))
    candidates = (
        meta.filter((pl.col("lib") == "enveda-180") & (pl.col("ad") >= 0) & pl.col("high_res"))
        .join(
            s.filter((pl.col("role") & 1) > 0).select(pl.col("spec_id").cast(pl.UInt32).alias("spec")),
            on="spec",
        )
        .group_by("mol_id")
        .agg(pl.col("ad").unique().sort())
        .sort("mol_id")
    )
    exclude = (
        pl.read_parquet(data / "aligned/holdouts/novel_z.parquet")
        .filter(pl.col("kind").is_in(["structure", "twin"]))["mol_id"]
        .drop_nulls()
    )
    candidates = candidates.filter(
        ~pl.col("mol_id").is_in(exclude.implode()) & ~pl.col("mol_id").is_in(cases["mid"].implode())
    )
    return cases, np.array(freq), candidates


def contest_rows(data, cases, own):
    # A measured catalogue representative has at least one corpus spectrum/anchor, the exact T-P definition.
    measured = np.unique(own[own >= 0])
    case = cases.select("q", "i", "panel", tlit="lit")
    near = (
        pl.scan_parquet(data / PRIOR / "rivals.parquet")
        .filter((pl.col("tan") > 0.3) & pl.col("q").is_in(cases["q"].implode()))
        .select("q", "row", "np", "lit", "pm")
        .collect()
        .join(case, on="q", how="inner")
    )
    mask = near["np"].to_numpy() & np.isin(near["row"], measured)

    def lite(s):
        return np.digitize(s, [0.5, 10.5])

    mask &= (lite(near["lit"].fill_null(-1).to_numpy()) == lite(near["tlit"].fill_null(0).to_numpy())) & near[
        "lit"
    ].is_not_null().to_numpy()
    keep = np.where(near["panel"].to_numpy() == "N", ~near["np"].to_numpy(), mask)
    return near.filter(pl.Series(keep)).select("q", "i", "row", "pm")


def short_lists(data, runs, cases):
    result = []

    def read(panel, table_path, paths):
        ids = cases.filter(panel=panel).select("qid", "i")

        def rows(path, cols):
            return (
                pl.scan_parquet(path).filter(pl.col("qid").is_in(ids["qid"].implode())).select(cols).collect()
            )

        cols = ["qid", "ik14", "row", "is_true"]
        t = rows(table_path, cols + (["formula"] if panel == "X" else ["bucket"]))
        for name, sfile in paths:
            scores = rows(sfile, ["qid", "ik14", "score"])
            if scores.select("qid", "ik14").equals(t.select("qid", "ik14")):
                tab = t.with_columns(scores["score"])
            else:
                tab = t.join(scores, on=["qid", "ik14"], how="left", validate="m:1")
            if panel == "X":
                form = pl.read_parquet(data / OBS / "npex_truths.parquet", columns=["qid", "t_formula"])
                tab = tab.join(form, on="qid", validate="m:1").filter(
                    pl.col("formula") == pl.col("t_formula")
                )
            else:
                assert tab.select((pl.col("bucket") | pl.col("is_true")).all()).item()
            tab = (
                tab.filter((pl.col("is_true") | (pl.col("row") >= 0)) & pl.col("score").is_finite())
                .sort(["qid", "score", "ik14"], descending=[False, True, False])
                .unique(["qid", "ik14"], maintain_order=True)
                .group_by("qid", maintain_order=True)
                .head(25)
                .join(ids, on="qid")
                .with_columns(arm=pl.lit(name))
            )
            result.append(tab.select("i", "row", "is_true", "ik14", "score", "arm"))

    read(
        "X",
        data / OBS / "npex_windows.parquet",
        [
            ("F", data / "tmp/basin_20261119/f_ll_npex.parquet"),
            ("writer", runs / "aligned/c2/bucket/scores/writer_canon.parquet"),
        ],
    )
    read(
        "N",
        data / "aligned/cands_holdout/table.parquet",
        [
            ("F", runs / "one/forward/f0/holdout_bucket/scores/f_ll.parquet"),
            ("writer", runs / "aligned/ab/novel-z/holdout_bucket/scores/writer_pmi.parquet"),
        ],
    )
    return pl.concat(result, how="vertical_relaxed")


def choose_swaps(cases):
    swap = np.arange(len(cases))
    strict = np.zeros(len(cases), bool)
    for group in cases.partition_by(["panel", "source", "nad"]):
        i, formula, mass, mid = [group[k].to_numpy() for k in ("i", "formula", "mass", "mid")]
        for j, k in enumerate(i):
            alt = np.where((formula == formula[j]) & (mid != mid[j]))[0]
            strict[k] = bool(len(alt))
            if not len(alt):
                alt = np.where(mid != mid[j])[0]
            if len(alt):
                swap[k] = i[alt[np.argmin(np.abs(mass[alt] - mass[j]))]]
    return swap, strict


def fit_evidence(data, out, eligible, truth_fp, bank, forbidden):
    iso = data / "e2s/isomers/anchors"
    own = np.load(iso / "own.npy", mmap_mode="r")
    status = np.load(iso / "status.npy", mmap_mode="r")
    mids = eligible["mol_id"].to_numpy()
    eligible = eligible.filter(
        pl.Series((status[mids] == 0) & (~np.isin(own[mids], forbidden) | (own[mids] < 0)))
    )
    # A bounded, deterministic sample before computing the exact >=.70 check.
    rng = np.random.default_rng(48923)
    perm = rng.permutation(len(eligible))
    b = np.bitwise_count(truth_fp).sum(1, dtype=np.int64)
    order = np.argsort(b)
    ref = np.ascontiguousarray(truth_fp[order])
    b = b[order]
    good = []

    def size():
        return sum(map(len, good))

    for start in range(0, len(perm), 8192):
        sample = perm[start : start + 8192]
        ids = eligible["mol_id"].to_numpy()[sample]
        keep = ~near_series(ref, b, np.ascontiguousarray(bank[ids]), 0.7)
        good.append(sample[keep])
        if size() >= 16384:
            break
    use = np.concatenate(good)[:16384]
    train = eligible[use]
    y = np.zeros((len(train), NAD))
    for j, aa in enumerate(train["ad"].to_list()):
        y[j, aa] = 1 / len(aa)
    x = sparse_fp(bank[train["mol_id"].to_numpy()]).astype(np.float64)
    ws = []
    logs = []
    for f in FRACTIONS:
        n = max(1, int(f * len(train)))
        w, log = solve(x[:n], y[:n])
        ws.append(w)
        logs.append(log)
    np.savez(out / "rank_weights.npz", train_mid=train["mol_id"].to_numpy(), mean=y.mean(0), w=np.array(ws))
    return ws, logs, y.mean(0)


def scored_rows(cases, near, short, freq, truth_fp, dbfp, ws, mean):
    ids = np.unique(np.r_[near["row"].to_numpy(), short["row"].to_numpy()])
    ids = ids[ids >= 0]
    pi = near["i"].to_numpy()
    ri = np.searchsorted(ids, near["row"].to_numpy())
    si = short["i"].to_numpy()
    sr = short["row"].to_numpy()
    assert np.all(sr[~short["is_true"].to_numpy()] >= 0)
    swap, strict = choose_swaps(cases)
    packed = np.asarray(dbfp[ids])
    wins = []
    reads = []
    polarity = np.array([a.endswith("-") for a in TEST_ADDUCTS], int)

    def coarsen(logp):
        return np.stack([logsumexp(logp[:, polarity == k], axis=1) for k in (0, 1)], axis=1)[:, polarity]

    for f, w in zip(FRACTIONS, ws, strict=True):
        t = logps(truth_fp, w)
        c = np.empty((len(ids), NAD))
        for a in range(0, len(ids), 4000):
            c[a : a + 4000] = logps(packed[a : a + 4000], w)
        tc, cc = coarsen(t), coarsen(c)
        modalities = {"bag": freq}
        if f == 1:
            modalities.update(
                blank=np.broadcast_to(mean, freq.shape), swap=freq[swap], polarity=freq, within_pol=freq
            )
        for mode, obs in modalities.items():
            delta = ((t[pi] - c[ri]) * obs[pi]).sum(1)
            if mode in ("polarity", "within_pol"):
                coarse = ((tc[pi] - cc[ri]) * obs[pi]).sum(1)
                delta = coarse if mode == "polarity" else delta - coarse
            win = (delta > 1e-8) + 0.5 * (np.abs(delta) <= 1e-8)
            p = near.with_columns(win=pl.Series(win), weighted=pl.Series(win * near["pm"].to_numpy()))
            by = p.group_by("i").agg(
                n=pl.len(),
                auc=pl.col("win").mean(),
                win=pl.col("win").sum(),
                mass=pl.col("pm").sum(),
                won=pl.col("weighted").sum(),
            )
            wins.append(by.with_columns(fraction=pl.lit(f), arm=pl.lit(mode)))
        if f == 1:
            read = c[np.searchsorted(ids, np.maximum(sr, 0)).clip(max=len(ids) - 1)]
            read[sr < 0] = t[si[sr < 0]]
            own_score = (read * (freq[si] - mean)).sum(1)
            swapped = (read * (freq[swap[si]] - mean)).sum(1)
            coarse = (coarsen(read) * (freq[si] - mean)).sum(1)
            full = short.with_columns(
                ion=pl.Series(own_score), swap=pl.Series(swapped), pol=pl.Series(coarse)
            )
            for group in full.partition_by(["i", "arm"]):
                score = group["score"].to_numpy()
                z = (score - score.mean()) / (score.std() or 1.0)
                labels = group["is_true"].to_numpy()
                keys = group["ik14"].to_numpy()
                modes = [
                    ("none", np.zeros(len(z))),
                    ("own25", 0.25 * group["ion"].to_numpy()),
                    ("swap25", 0.25 * group["swap"].to_numpy()),
                    ("pol25", 0.25 * group["pol"].to_numpy()),
                    ("own100", group["ion"].to_numpy()),
                ]
                for arm, delta in modes:
                    order = np.lexsort((keys, -(z + delta)))
                    hits = np.flatnonzero(labels[order])
                    reads.append(
                        dict(
                            i=int(group["i"][0]),
                            incumbent=group["arm"][0],
                            arm=arm,
                            rr=1.0 / (hits[0] + 1) if len(hits) else 0.0,
                            top1=float(bool(len(hits)) and hits[0] == 0),
                        )
                    )
    return (
        pl.concat(wins).join(cases, on="i"),
        pl.DataFrame(reads).join(cases, on="i"),
        cases.with_columns(
            donor=pl.Series(swap),
            adduct_nll=pl.Series(-(t * freq).sum(1)),
            marginal_nll=pl.Series(-(np.log(mean.clip(min=1e-10)) * freq).sum(1)),
            swap_nll=pl.Series(-(t * freq[swap]).sum(1)),
            strict=pl.Series(strict),
            different=pl.Series(np.any(freq != freq[swap], axis=1)),
        ),
    )


def run(data, runs, out):
    cases, freq, eligible = inputs(data)
    iso = data / "e2s/isomers"
    bank = np.load(iso / "anchors/fp.npy", mmap_mode="r")
    dbfp = np.load(iso / "fp.npy", mmap_mode="r")
    truth_fp = np.load(data / PRIOR / "t_fp.npy", mmap_mode="r")[cases["q"].to_numpy()]
    own = np.load(iso / "anchors/own.npy", mmap_mode="r")
    near = contest_rows(data, cases, own)
    short = short_lists(data, runs, cases)
    forbidden = np.unique(np.r_[near["row"].to_numpy(), short["row"].to_numpy(), cases["row"].to_numpy()])
    identity_fp = np.vstack([truth_fp, bank[cases["mid"].to_numpy()]])
    ws, logs, mean = fit_evidence(data, out, eligible, np.unique(identity_fp, axis=0), bank, forbidden)
    wins, reads, donors = scored_rows(cases, near, short, freq, truth_fp, dbfp, ws, mean)
    static = pl.read_parquet(data / PRIOR / "score_knn_l_top.parquet")
    acc = near.join(static, on=["q", "row"], validate="m:1").join(
        static.filter(pl.col("row") < 0).select("q", truth="score"), on="q", validate="m:1"
    )
    assert len(acc) == len(near)
    by = (
        acc.with_columns(
            win=(pl.col("truth") > pl.col("score")).cast(pl.Float64)
            + 0.5 * (pl.col("truth") == pl.col("score"))
        )
        .group_by("i")
        .agg(
            n=pl.len(),
            auc=pl.col("win").mean(),
            win=pl.col("win").sum(),
            mass=pl.col("pm").sum(),
            won=(pl.col("win") * pl.col("pm")).sum(),
        )
        .with_columns(fraction=pl.lit(1.0), arm=pl.lit("static_D5"))
        .join(cases, on="i")
    )
    pl.concat([wins, by.select(wins.columns)], how="vertical_relaxed").write_parquet(
        out / "rank_pairs.parquet"
    )
    reads.write_parquet(out / "rank_frontier.parquet")
    donors.write_parquet(out / "rank_cases.parquet")
    return dict(
        fits=logs,
        eligible=len(eligible),
        pair_rows=len(near),
        lookup_count=near["row"].n_unique(),
        short_rows=len(short),
        n_panel=len(cases),
        adducts=TEST_ADDUCTS,
        training_mean=mean.tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "runs", "out"]:
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    with Scope(whole=True) as scope:
        result = run(a.data, a.runs, a.out)
    result.update(scope=scope.report(), process=process())
    (a.out / "rank_run.json").write_text(json.dumps(result, indent=2))
