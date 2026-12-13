from __future__ import annotations

import json

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from casmi.core.spectra import SpectrumStore
from casmi.pipeline.crossfit import ROOT, roster
from casmi.pipeline.crossfit.entropy import TOL, clean, score_pairs

OUT = ROOT / "runs/crossfit/heldout/instrument_physics"
SEED = 20261212
CAP = 400
CE_GAP = 5.0
PPM = 10.0
DRAWS = 2000


def quartiles(value: np.ndarray, cluster: np.ndarray, rng: np.random.Generator) -> dict:
    ids, inverse = np.unique(cluster, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    meds = [np.median(value[np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])]) for _ in range(DRAWS)]
    q = np.quantile(value, [0.25, 0.5, 0.75])
    return {"molecules": int(len(value)), "clusters": int(len(ids)), "q1": float(q[0]), "median": float(q[1]), "q3": float(q[2]),
            "median_lo": float(np.quantile(meds, 0.025)), "median_hi": float(np.quantile(meds, 0.975))}


def rate(value: np.ndarray, cluster: np.ndarray, rng: np.random.Generator) -> dict:
    ids, inverse = np.unique(cluster, return_inverse=True)
    num, den = np.bincount(inverse, value), np.bincount(inverse)
    pick = rng.integers(0, len(ids), (DRAWS, len(ids)))
    boot = num[pick].sum(1) / den[pick].sum(1)
    return {"queries": int(len(value)), "clusters": int(len(ids)), "rate": float(value.mean()), "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975))}


def main() -> None:
    rng = np.random.default_rng(SEED)
    store = SpectrumStore(ROOT / "data/corpus/spectra_store")
    energies = np.asarray(store.ce, np.float64)
    with np.errstate(all="ignore"):
        ce = np.nanmean(energies, axis=1)
    meta = store.meta.with_row_index("row").with_columns(ce=pl.Series(ce), n_ce=pl.Series((~np.isnan(energies)).sum(1)))
    units = pl.scan_parquet(ROOT / "data/raw/competition/train.parquet").select("collision_energy_orig_units", "collision_energy_orig").with_row_index("spec_id").collect()
    meta = meta.join(units.with_columns(pl.col("spec_id").cast(pl.UInt32)), on="spec_id", how="left")
    meta = meta.filter(pl.col("high_res") & pl.col("domain").is_in(["timstof", "qtof", "orbitrap"]) & (pl.col("n_peaks") > 0))
    table = roster.load()
    mols = table.with_columns(np=roster.natural(table)).group_by("mol_id").agg(pl.col("np").any(), pl.col("cluster").first())
    meta = meta.join(mols, on="mol_id")
    have = meta.group_by("mol_id").agg(pl.col("domain").unique().alias("domains"))
    both = {pair: have.filter(pl.col("domains").list.contains(pair[0]) & pl.col("domains").list.contains(pair[1]))["mol_id"] for pair in (("timstof", "qtof"), ("timstof", "orbitrap"), ("qtof", "orbitrap"))}
    paired = pl.concat([both[("timstof", "qtof")], both[("timstof", "orbitrap")]]).unique()
    sizes = {f"{a}+{b}": {"molecules": int(m.len()), "np": int(mols.filter(pl.col("mol_id").is_in(m.implode()))["np"].sum())} for (a, b), m in both.items()}
    sizes["qtof+orbitrap"]["with_timstof"] = int(both[("qtof", "orbitrap")].is_in(paired.implode()).sum())
    print(json.dumps(sizes), flush=True)

    mzs, its, off, slot = [], [], [0], {}

    def at(rows: np.ndarray) -> np.ndarray:
        out = np.empty(len(rows), np.int64)
        for i, r in enumerate(rows.tolist()):
            if r not in slot:
                a, b = store.peak_off[r], store.peak_off[r + 1]
                m, v = clean(store.mz[a:b], store.intensity[a:b], float(store.precursor_mz[r]))
                slot[r] = len(off) - 1
                mzs.append(m)
                its.append(v)
                off.append(off[-1] + len(m))
            out[i] = slot[r]
        return out

    def sims(q: np.ndarray, r: np.ndarray) -> np.ndarray:
        qs, rs = at(q), at(r)
        return score_pairs(qs, rs, np.concatenate(mzs), np.concatenate(its), np.asarray(off, np.int64), TOL)

    result: dict = {"sizes": sizes, "pairs": {}, "rank": {}, "classifier": {}}
    sub = meta.filter(pl.col("mol_id").is_in(paired.implode())).select("row", "mol_id", "domain", "adduct", "ce", "n_ce", "collision_energy_orig_units", "np", "cluster")
    for name, a, b, scope in (("a timstof vs timstof", "timstof", "timstof", paired), ("b timstof vs qtof", "timstof", "qtof", both[("timstof", "qtof")]),
                              ("c timstof vs orbitrap", "timstof", "orbitrap", both[("timstof", "orbitrap")]),
                              ("d qtof vs orbitrap", "qtof", "orbitrap", both[("qtof", "orbitrap")].filter(both[("qtof", "orbitrap")].is_in(paired.implode())))):
        left = sub.filter((pl.col("domain") == a) & pl.col("mol_id").is_in(scope.implode()))
        right = sub.filter((pl.col("domain") == b) & pl.col("mol_id").is_in(scope.implode()))
        pairs = left.join(right, on=["mol_id", "adduct"], suffix="_r")
        if a == b:
            pairs = pairs.filter(pl.col("row") != pl.col("row_r"))
        pairs = pairs.with_columns(u=pl.Series(rng.random(pairs.height))).filter(pl.col("u").rank("ordinal").over("mol_id") <= CAP)
        pairs = pairs.with_columns(sim=pl.Series(sims(pairs["row"].to_numpy(), pairs["row_r"].to_numpy())))
        ev = (pl.col("collision_energy_orig_units") == "eV") & (pl.col("collision_energy_orig_units_r") == "eV") & (pl.col("n_ce") == pl.col("n_ce_r")) & (pl.col("n_ce") > 0)
        pairs = pairs.with_columns(matched=ev & ((pl.col("ce") - pl.col("ce_r")).abs() <= CE_GAP))
        best = pairs.group_by("mol_id", "row").agg(pl.col("sim").max().alias("best"), pl.len().alias("references")).group_by("mol_id").agg(pl.col("best").mean(), pl.col("references").mean())
        per = pairs.group_by("mol_id").agg(pl.col("np").first(), pl.col("cluster").first(), pl.col("sim").mean().alias("all_pairs"),
                                           pl.col("sim").filter("matched").mean().alias("ce_matched"), pl.col("matched").sum().alias("matched_pairs")).join(best, on="mol_id")
        per.write_parquet(OUT / f"pairs_{a}_{b}.parquet")
        result["pairs"][name] = {}
        for group, g in (("all", per), ("np", per.filter("np")), ("not np", per.filter(~pl.col("np")))):
            entry = {"mean_references_per_scan": float(g["references"].mean()) if g.height else None}
            for stat in ("all_pairs", "best", "ce_matched"):
                v = g.filter(pl.col(stat).is_not_null())
                if v.height >= 5:
                    entry[stat] = quartiles(v[stat].to_numpy(), v["cluster"].to_numpy(), rng)
            result["pairs"][name][group] = entry
            print(name, group, {k: (v["molecules"], round(v["q1"], 3), round(v["median"], 3), round(v["q3"], 3), [round(v["median_lo"], 3), round(v["median_hi"], 3)]) for k, v in entry.items() if isinstance(v, dict)}, flush=True)

    queries = sub.filter(pl.col("domain") == "timstof").join(meta.select("row", "mode", "precursor_mz"), on="row")
    for domain in ("timstof", "qtof", "orbitrap"):
        refs = meta.filter(pl.col("domain") == domain).select("row", "mol_id", "mode", "precursor_mz").sort("mode", "precursor_mz")
        parts = []
        for (mode,), g in refs.group_by("mode", maintain_order=True):
            q = queries.filter(pl.col("mode") == mode)
            p = g["precursor_mz"].to_numpy()
            lo = np.searchsorted(p, q["precursor_mz"].to_numpy() * (1 - PPM * 1e-6), "left")
            hi = np.searchsorted(p, q["precursor_mz"].to_numpy() * (1 + PPM * 1e-6), "right")
            idx = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi, strict=True)]) if len(lo) else np.zeros(0, np.int64)
            rep = np.repeat(np.arange(q.height), hi - lo)
            parts.append(pl.DataFrame({"row": q["row"].to_numpy()[rep], "mol_id": q["mol_id"].to_numpy()[rep], "ref": g["row"].to_numpy()[idx], "ref_mol": g["mol_id"].to_numpy()[idx]}))
        cand = pl.concat(parts).filter(pl.col("row") != pl.col("ref"))
        cand = cand.filter(pl.col("mol_id").is_in(cand.filter(pl.col("mol_id") == pl.col("ref_mol"))["mol_id"].unique().implode()))
        cand = cand.with_columns(sim=pl.Series(sims(cand["row"].to_numpy(), cand["ref"].to_numpy())))
        by_mol = cand.group_by("row", "mol_id", "ref_mol").agg(pl.col("sim").max())
        own = by_mol.filter(pl.col("mol_id") == pl.col("ref_mol")).select("row", own="sim")
        other = by_mol.filter(pl.col("mol_id") != pl.col("ref_mol")).group_by("row").agg(pl.col("sim").max().alias("decoy"), pl.len().alias("decoys"))
        got = own.join(other, on="row", how="left").with_columns(pl.col("decoy").fill_null(-1.0), pl.col("decoys").fill_null(0)).with_columns(top1=(pl.col("own") > pl.col("decoy")).cast(pl.Float64))
        got = got.join(queries.select("row", "mol_id", "np", "cluster"), on="row")
        got.write_parquet(OUT / f"rank_{domain}.parquet")
        result["rank"][domain] = {}
        for group, g in (("all", got), ("np", got.filter("np")), ("not np", got.filter(~pl.col("np")))):
            entry = rate(g["top1"].to_numpy(), g["cluster"].to_numpy(), rng) | {"molecules": g["mol_id"].n_unique(), "mean_decoy_molecules": float(g["decoys"].mean()), "median_own_similarity": float(g["own"].median())}
            contested = g.filter(pl.col("decoys") > 0)
            entry["with_decoys"] = rate(contested["top1"].to_numpy(), contested["cluster"].to_numpy(), rng) if contested.height >= 20 else None
            result["rank"][domain][group] = entry
            print("rank", domain, group, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in entry.items() if k != "with_decoys"}, "contested", entry["with_decoys"] and (entry["with_decoys"]["queries"], round(entry["with_decoys"]["rate"], 3)), flush=True)
    common = None
    for domain in ("timstof", "qtof", "orbitrap"):
        rows = pl.read_parquet(OUT / f"rank_{domain}.parquet").select("row", pl.col("top1").alias(domain), pl.col("decoys").alias(f"{domain}_decoys"))
        common = rows if common is None else common.join(rows, on="row", how="full", coalesce=True)
    common = common.join(queries.select("row", "np", "cluster"), on="row")
    for other in ("qtof", "orbitrap"):
        g = common.filter(pl.col(other).is_not_null() & pl.col("timstof").is_not_null())
        for group, h in (("all", g), ("np", g.filter("np"))):
            result["rank"][f"same queries timstof vs {other} {group}"] = {"timstof": rate(h["timstof"].to_numpy(), h["cluster"].to_numpy(), rng), other: rate(h[other].to_numpy(), h["cluster"].to_numpy(), rng)}
            print("same queries", other, group, h.height, round(h["timstof"].mean(), 3), round(h[other].mean(), 3), flush=True)

    feats = meta.filter(pl.col("mol_id").is_in(paired.implode()))
    rows = feats["row"].to_numpy()
    spec = np.zeros((len(rows), 7))
    for i, r in enumerate(rows.tolist()):
        a, b = store.peak_off[r], store.peak_off[r + 1]
        m, v = np.asarray(store.mz[a:b], np.float64), np.asarray(store.intensity[a:b], np.float64)
        p = v / v.sum()
        pm = float(store.precursor_mz[r])
        spec[i] = [len(m), v.max() / v.sum(), m.min() / pm, m.max() / pm, (m * p).sum() / pm, -(p[p > 0] * np.log(p[p > 0])).sum(), ((v / v.max()) < 0.01).mean()]
    names = ["peaks", "base_peak_share", "min_mz_ratio", "max_mz_ratio", "mean_mz_ratio", "entropy", "share_below_1pct"]
    unit = feats["collision_energy_orig_units"].fill_null("none").cast(pl.Categorical).to_physical().to_numpy()
    text = feats["collision_energy_orig"].fill_null("")
    extra = np.column_stack([feats["ce"].fill_nan(-1).to_numpy(), feats["n_ce"].to_numpy(), unit, text.str.len_chars().to_numpy(), text.str.contains(r"[A-Za-z%]").to_numpy().astype(float)])
    sets = {"spectrum shape": spec, "spectrum shape + precursor m/z": np.column_stack([spec, feats["precursor_mz"].to_numpy()]), "collision energy string only": extra, "spectrum shape + collision energy string": np.column_stack([spec, extra])}
    domain = feats["domain"].to_numpy()
    mol = feats["mol_id"].to_numpy()
    for other in ("qtof", "orbitrap"):
        keep = np.isin(mol, both[("timstof", other)].to_numpy()) & np.isin(domain, ["timstof", other])
        y = (domain[keep] == "timstof").astype(int)
        for label, x in sets.items():
            pred = np.zeros(keep.sum())
            for train, test in GroupKFold(5).split(x[keep], y, mol[keep]):
                model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=SEED).fit(x[keep][train], y[train])
                pred[test] = model.predict_proba(x[keep][test])[:, 1]
            result["classifier"][f"timstof vs {other} | {label}"] = {"spectra": int(keep.sum()), "timstof": int(y.sum()), "molecules": int(len(np.unique(mol[keep]))), "auc": float(roc_auc_score(y, pred))}
            print("classifier", other, label, int(keep.sum()), int(y.sum()), round(roc_auc_score(y, pred), 4), flush=True)
    result["classifier"]["features"] = names
    (OUT / "instrument_physics.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
