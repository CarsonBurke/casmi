"""Test fragment carbon-satellite evidence on the blind first two archived W1 choices."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import ELEMENT_INDEX, MONOISOTOPIC, PROTON
from casmi.molstore import MolStore, mol_cache

SHIFTS = (("carbon", 1.0033548), ("sham_low", 0.9733548), ("sham_high", 1.0333548))
C, H = ELEMENT_INDEX["C"], ELEMENT_INDEX["H"]


def nearest(values, query):
    right = np.searchsorted(values, query).clip(0, len(values) - 1)
    left = (right - 1).clip(0)
    return np.where(abs(values[left] - query) <= abs(values[right] - query), left, right)


def predicted_ions(store, row, charge):
    formulas, masses = store.formula_table(row)
    shifts = np.arange(-3, 4)
    valid = formulas[:, H, None] + shifts[None, :] + charge >= 0
    ions = (masses[:, None] + shifts * MONOISOTOPIC["H"] + charge * PROTON)[valid]
    carbon = np.broadcast_to(formulas[:, C, None], valid.shape)[valid]
    order = np.lexsort((carbon, ions))
    return ions[order], carbon[order]


def carbon_at(predicted, anchor):
    masses, carbon = predicted
    if not len(masses):
        return np.full(len(anchor), -1, dtype=int)
    i = nearest(masses, anchor)
    return np.where(abs(masses[i] - anchor) <= np.maximum(0.003, anchor * 1e-5), carbon[i], -1)


def satellite(mz, intensity, anchor, base, shift):
    expected = anchor + shift
    j = nearest(mz, expected)
    valid = (abs(mz[j] - expected) <= 0.002) & (intensity[j] > 0) & (intensity[j] < base)
    return np.where(valid, intensity[j] / base, 0)


def scan_read(mz, intensity, precursor, predictions):
    idx = (mz >= 45) & (mz <= precursor - 3) & (intensity >= 0.01 * intensity.max())
    anchor, base = mz[idx], intensity[idx].astype(float)
    wt = np.sqrt(base / intensity.max())
    a, b = [carbon_at(x, anchor) for x in predictions]
    support = (b >= 0).astype(float) - (a >= 0)
    shared = (a > 0) & (b > 0)
    eq, diff = shared & (a == b), shared & (a != b)
    measures = dict(
        anchors=len(anchor),
        shared=int(shared.sum()),
        diff=int(diff.sum()),
        support=float(wt @ support) / max(wt.sum(), 1e-12),
    )
    sat = []
    for name, shift in SHIFTS:
        r = satellite(mz, intensity, anchor, base, shift)
        hit = r > 0
        alt = diff & hit
        controls = eq & hit
        ready = controls.sum() >= 2 and alt.any()
        delta = 0.0
        if ready:
            k = np.median(r[controls] / a[controls])
            measured = np.log(r[alt] / k)
            discrepancy = np.abs(measured - np.log(a[alt])) - np.abs(measured - np.log(b[alt]))
            delta = float(wt[alt] @ discrepancy) / wt.sum()
        for field, val in [
            ("hit", int(hit.sum())),
            ("common_hit", int((hit & shared).sum())),
            ("diff_hit", int(alt.sum())),
            ("control", int(controls.sum())),
            ("ready", int(ready)),
            ("d", delta),
            ("exclusive", float(wt @ (support * hit)) / max(wt.sum(), 1e-12)),
        ]:
            measures[name + "_" + field] = val
        sat.append(hit)
    return measures, (anchor, sat)


def matched_repeats(views):
    counts = Counter()
    for (sid, adduct, ce, (anchor, hits)), (sid2, adduct2, ce2, (other, hits2)) in combinations(views, 2):
        if sid == sid2 or not len(anchor) or not len(other) or adduct != adduct2:
            continue
        j = nearest(other, anchor)
        take = (abs(other[j] - anchor) <= 0.002) & (nearest(anchor, other)[j] == np.arange(len(anchor)))
        for group in ["repeat"] + (["different_ce"] if ce and ce2 and ce != ce2 else []):
            counts[group + "_matches"] += int(take.sum())
            for (name, _), h1, h2 in zip(SHIFTS, hits, hits2, strict=True):
                counts[group + "_" + name] += int((take & h1 & h2[j]).sum())
    return counts


def run(root, out):
    q = pl.read_parquet(root / "data/splits/queries.parquet").with_row_index("qid")
    base = root / "data/tmp/c2rank_20261119/headroom"
    cands = pl.scan_parquet(base / "serving.parquet")
    # Reuse the verified, issued metric-key ranks and report weights for this baseline.
    scored = pl.read_parquet(out.parent / "challenge_c2_witness/per_query.parquet").filter(
        pl.col("system") == "W1"
    )
    qs = q.filter(pl.col("cls") == "C2").join(scored.select("qid", "rr", "w"), on="qid", validate="1:1")
    cands = (
        cands.filter(pl.col("qid").is_in(qs["qid"].implode()))
        .select("qid", "ik14", "rank_score", "smiles", "formula")
        .sort(["qid", "rank_score", "ik14"], descending=[False, True, False])
        .group_by("qid", maintain_order=True)
        .head(8)
        .collect()
    )
    wanted = cands.select("smiles").unique().lazy()
    (keyroot,) = (root / "data/cache").glob("rdkit-*/metric_keys_nostereo")
    cached = (
        pl.scan_parquet(keyroot / "*.parquet")
        .join(wanted, on="smiles", how="semi")
        .collect(engine="streaming")
    )
    cands = cands.join(cached, on="smiles", how="left", validate="m:1", maintain_order="left")
    assert cands["key"].null_count() == 0
    cands = (
        cands.unique(["qid", "key"], keep="first", maintain_order=True)
        .group_by("qid", maintain_order=True)
        .head(2)
    )
    assert cands.group_by("qid").len()["len"].min() == 2
    cache = mol_cache()
    graph = cache.found(cands["smiles"].drop_nulls())
    cands = cands.join(graph, on="smiles", how="left")
    groups = {qid: part for (qid,), part in cands.group_by("qid", maintain_order=True)}
    m = MolStore(cache)
    # Disable default read-ahead for random formula-table lookups.
    from casmi.cache import random_access

    for column in ("formulas", "formula_mass"):
        random_access(m._mapped[column])

    @lru_cache(maxsize=5000)
    def ions(row, charge):
        return predicted_ions(m, row, charge)

    store = root / "data/corpus/spectra_store"
    scans = qs.select(pl.col("spectra").explode().alias("sid"))["sid"].unique()
    meta = (
        pl.scan_parquet(store / "meta.parquet")
        .with_row_index("sid")
        .filter(pl.col("sid").is_in(scans.implode()))
        .select("sid", "adduct", "precursor_mz")
        .collect()
    )
    smeta = {i: (adduct, prec) for i, adduct, prec in meta.iter_rows()}
    ce, off, mz, inten = [
        np.load(store / f"{x}.npy", mmap_mode="r") for x in ["ce", "peak_off", "mz", "intensity"]
    ]
    result = []
    for qr in qs.select("qid", "pool", "formula", "w", "rr", "key", "spectra").iter_rows(named=True):
        spectra = qr.pop("spectra")
        truth_key = qr.pop("key")
        part = groups.get(qr["qid"])
        row = dict(**qr, valid=0, tied=0, direction=0, scans=0, same_formula=0)
        counters = Counter()
        views = []
        if part is not None and len(part) == 2:
            a, b = part.to_dicts()
            row.update(
                direction=int(b["key"] == truth_key) - int(a["key"] == truth_key),
                tied=int(a["rank_score"] == b["rank_score"]),
                same_formula=int(a["formula"] is not None and a["formula"] == b["formula"]),
            )
            assert row["direction"] == int(qr["rr"] == 0.5) - int(qr["rr"] == 1.0)
            if row["same_formula"] and all(x["row"] is not None and m.status[x["row"]] == 0 for x in (a, b)):
                row["valid"] = 1
                for sid in spectra:
                    adduct, precursor = smeta[sid]
                    if adduct not in ("[M+H]+", "[M-H]-"):
                        continue
                    sl = slice(off[sid], off[sid + 1])
                    if sl.start == sl.stop:
                        continue
                    charge = 1 if adduct == "[M+H]+" else -1
                    vals, view = scan_read(
                        np.asarray(mz[sl]),
                        np.asarray(inten[sl]),
                        precursor,
                        [ions(x["row"], charge) for x in (a, b)],
                    )
                    counters.update(vals)
                    row["scans"] += 1
                    views.append((sid, adduct, tuple(ce[sid][np.isfinite(ce[sid])]), view))
        counters.update(matched_repeats(views))
        result.append(dict(**row, **counters))
    frame = pl.DataFrame(result, infer_schema_length=None)
    frame = frame.with_columns(pl.all().exclude("formula", "pool", "w").fill_null(0))
    frame.write_parquet(out / "per_query.parquet")
    return frame


def summarize(frame):
    summary = []
    for pool in ["np", "pub", "e180", "judge"]:
        g = (
            frame.filter(pl.col("pool") == pool)
            if pool != "judge"
            else frame.filter(pl.col("w").is_not_null())
        )
        weights = g["w"].to_numpy() if pool == "judge" else np.ones(len(g))
        direction = g["direction"].to_numpy()
        labels = g["formula"].unique().sort()
        grouped = (
            g["formula"]
            .to_frame()
            .join(labels.to_frame().with_row_index("i"), on="formula", maintain_order="left")["i"]
            .to_numpy()
        )
        ids = np.random.default_rng(42).integers(len(labels), size=(2000, len(labels)))
        ns = np.bincount(grouped, weights=weights)
        receipt = {
            c: g[c].sum()
            for c in g.columns
            if c in ("valid", "same_formula", "scans", "anchors", "shared", "diff", "tied")
            or c.endswith(("_ready", "_hit", "_matches"))
            or c.startswith(("repeat_", "different_ce_"))
        }
        receipt.update(pool=pool, n=len(g), baseline_rr=np.average(g["rr"].to_numpy(), weights=weights))
        for col in ["support"] + [n + "_" + k for n, _ in SHIFTS for k in ["d", "exclusive"]]:
            x = g[col].to_numpy()
            # W1 score ties use the frozen pre-label original-row order on this tested pair.
            delta = 0.5 * direction * (x > 1e-12)
            means = np.bincount(grouped, weights=weights * delta)
            ci = np.quantile(means[ids].sum(axis=1) / ns[ids].sum(axis=1), [0.025, 0.975])
            receipt[col] = dict(
                swaps=int((x > 1e-12).sum()),
                informative=int((np.abs(x) > 1e-12).sum()),
                up=int((delta > 0).sum()),
                down=int((delta < 0).sum()),
                net=np.average(delta, weights=weights),
                ci=ci.tolist(),
                oracle=np.average(0.5 * ((np.abs(x) > 1e-12) & (direction > 0)), weights=weights),
            )
        summary.append(receipt)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with usage.Scope(interval=0.1) as scope:
        table = run(args.root, args.out)
        report = summarize(table)
    (args.out / "isotopes.json").write_text(
        json.dumps(dict(summary=report, scope=scope.report(), process=usage.process()), indent=2) + "\n"
    )
