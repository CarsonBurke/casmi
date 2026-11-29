"""Prepare SpecReader B inputs: spectrum units, candidate pools, graph packs.

  units-v4    V4 owners' acquisitions -> annotated spectrum units (one adduct, <= SLOTS acquisitions each)
  units-held  held panels' bags -> units under the truth formula, plus their same-formula candidate rows
  shared      featurise ranker-union's sealed hard-negative roster (V7 catalogue, Writer V5, graph edits)
  pools       per-owner candidate lists over one training graph pack (legacy lists + the shared roster)
  remine      near-first per-owner pools from each formula's whole union, by WL similarity to the truth

Every product lands in `--out` (the experiment's scratch). Peaks, graphs and keys are read from the signed stores;
nothing here parses a SMILES except `shared`, once per roster graph.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import ELEMENTS, formula_vector, parse_adduct, parse_formula
from casmi.specworld import specreader_data as sd

OUT = Path("data/tmp/specreader_cross_20261128")
CE_FEATURES = 3  # first value, last value, number of values


def _ce_features(ce_rows: np.ndarray) -> np.ndarray:
    finite = np.isfinite(ce_rows)
    n = finite.sum(1)
    first = np.where(n > 0, ce_rows[:, 0], np.nan)
    last = np.take_along_axis(ce_rows, np.maximum(n - 1, 0)[:, None], 1)[:, 0]
    return np.stack([first, np.where(n > 0, last, np.nan), n.astype(np.float32)], 1).astype(np.float32)


def _ion_table(formulas: list[str], adducts: list[str]):
    cache, out = {}, np.zeros((len(formulas), len(ELEMENTS)), np.int16)
    ok = np.zeros(len(formulas), bool)
    for i, (f, a) in enumerate(zip(formulas, adducts, strict=True)):
        k = (f, a)
        if k not in cache:
            ion = sd.ion_formula(formula_vector(parse_formula(f)), parse_adduct(a))
            heavy = None if ion is None else np.prod(np.delete(ion.astype(np.int64), sd.H) + 1)
            cache[k] = None if ion is None or heavy > 2_000_000 else ion
        ion = cache[k]
        if ion is not None:
            out[i], ok[i] = ion, True
    return out, ok


def _build(raw, unit_scans: list[np.ndarray], ions: np.ndarray, charges: np.ndarray, high_res: np.ndarray,
           seed: int, threads: int):
    """Run the numba unit builder over units grouped by ion formula; returns arrays in input order."""
    import numba

    numba.set_num_threads(threads)
    n = len(unit_scans)
    key = np.unique(ions, axis=0, return_inverse=True)[1].ravel()
    order = np.argsort(key, kind="stable")
    group_first = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1, n].astype(np.int64)
    scans_sorted = [unit_scans[i] for i in order]
    off = np.r_[0, np.cumsum([len(s) for s in scans_sorted])].astype(np.int64)
    flat = np.concatenate(scans_sorted).astype(np.int64)
    pmz = np.asarray([float(ions[i].astype(np.float64) @ sd.MASSES - charges[i] * sd.ELECTRON) for i in order])
    t = time.time()
    res = sd.build_units(raw.peak_off, raw.mz, raw.intensity, off, flat, pmz, ions[order], charges[order],
                         high_res[order], key[order], group_first, (seed + order).astype(np.int64))
    inverse = np.empty(n, np.int64)
    inverse[order] = np.arange(n)
    names = ("mz", "intensity", "ann_index", "ann_err", "ann_count", "decoy_mz", "decoy_index", "n_peaks")
    arrays = {k: v[inverse] for k, v in zip(names, res, strict=True)}
    arrays["mz"] = arrays["mz"].astype(np.float32)
    arrays["decoy_mz"] = arrays["decoy_mz"].astype(np.float32)
    arrays["ann_err"] = arrays["ann_err"].astype(np.float16)
    arrays["intensity"] = arrays["intensity"].astype(np.float16)
    print(f"built {n} units over {len(group_first) - 1} ion formulas in {time.time() - t:.1f}s", flush=True)
    return arrays


def _units_for(raw, scan_lists: list[np.ndarray], formulas: list[str]):
    """Group each item's scans by adduct (and resolution), split by collision energy; returns unit tables."""
    names = raw.adducts.names
    items, scans, adducts = [], [], []
    for item, sl in enumerate(scan_lists):
        sl = np.asarray(sl, np.int64)
        sl = sl[raw.adduct_id[sl] >= 0]
        if not len(sl):
            continue
        groups = raw.adduct_id[sl].astype(np.int64) * 2 + raw.high_res[sl].astype(np.int64)
        for g in np.unique(groups):
            part = sl[groups == g]
            for unit in sd.split_acquisitions(part, raw.ce[part, 0]):
                items.append(item)
                scans.append(unit)
                adducts.append(names[int(raw.adduct_id[unit[0]])])
    items = np.asarray(items, np.int64)
    ions, ok = _ion_table([formulas[i] for i in items], adducts)
    charges = np.asarray([parse_adduct(a).charge if ok[j] else 1 for j, a in enumerate(adducts)], np.int64)
    keep = np.flatnonzero(ok)
    return items[keep], [scans[i] for i in keep], ions[keep], charges[keep], adducts, keep


def _write_units(dest: Path, raw, items, scans, ions, charges, threads: int, seed: int):
    dest.mkdir(parents=True, exist_ok=True)
    high_res = np.asarray([bool(raw.high_res[s].all()) for s in scans])
    arrays = _build(raw, scans, ions, charges, high_res, seed, threads)
    n = len(scans)
    slot_scan = np.full((n, sd.SLOTS), -1, np.int64)
    for i, s in enumerate(scans):
        slot_scan[i, :len(s)] = s
    ce = np.full((n, sd.SLOTS, CE_FEATURES), np.nan, np.float32)
    live = slot_scan >= 0
    ce[live] = _ce_features(np.asarray(raw.ce[slot_scan[live]], np.float32))
    arrays.update(item=items, ion=ions, charge=charges.astype(np.int8), high_res=high_res,
                  adduct=raw.adduct_id[slot_scan[:, 0]].astype(np.int16), slot_scan=slot_scan, slot_ce=ce,
                  precursor_mz=raw.precursor_mz[slot_scan[:, 0]].astype(np.float64))
    for k, v in arrays.items():
        np.save(dest / f"{k}.npy", v)
    peaks = arrays["n_peaks"]
    annotated = (arrays["ann_index"][..., 0] >= 0).sum() / max(1, peaks.sum())
    return {"units": n, "median_peaks": float(np.median(peaks)), "empty_units": int((peaks == 0).sum()),
            "annotated_peak_share": float(annotated)}


def units_v4(args):
    from scripts.specworld.physics_data import open_signed_fit

    fit = open_signed_fit(read_peak_features=False)
    m = fit.members
    scan_lists = [np.asarray(s, np.int64) for s in m["spectra"].to_list()]
    items, scans, ions, charges, _, _ = _units_for(fit.raw, scan_lists, m["formula"].to_list())
    report = _write_units(args.out / "units/v4", fit.raw, items, scans, ions, charges, args.threads, 2603)
    report.update(owners=len(m), owners_with_units=int(len(np.unique(items))), binding=fit.binding)
    (args.out / "units/v4/manifest.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "binding"}))


HELD = ("w1", "np500-table", "np500-table_perm", "np500-k128", "h1-k128")
V5_EVAL = Path("data/tmp/specworld_physics_v5_20261127/eval")


def units_held(args):
    from scripts.frag_physics.roster import Inputs
    from scripts.specworld.physics_data import open_panel

    for name in HELD:
        panel = open_panel(name, Inputs(), load_native_features=False)
        bags = pl.read_parquet(V5_EVAL / f"{name}-rr.parquet").select("bag_id", "qid", "spectra", "truth_formula",
                                                                         "truth_key")
        if name == "w1":
            flags = pl.read_parquet("data/tmp/specworld_physics_v8_20261128/held-eval/w1-rr.parquet")
            bags = bags.join(flags.select("bag_id", "disjoint_1713"), on="bag_id", validate="1:1")
        # the panel's own scan ordinals per bag (identical physical scans the baselines scored)
        cell_bag = panel.rows["bag_id"].to_numpy()[panel.cell]
        by_bag = pl.DataFrame({"bag_id": cell_bag, "scan": panel.scan}).unique().group_by("bag_id").agg("scan")
        bags = bags.join(by_bag, on="bag_id", validate="1:1").sort("bag_id")
        raw = panel.spectra.store
        items, scans, ions, charges, _, _ = _units_for(raw, [np.sort(s) for s in bags["scan"].to_list()],
                                                       bags["truth_formula"].to_list())
        dest = args.out / "units" / name
        report = _write_units(dest, raw, items, scans, ions, charges, args.threads, 7919)
        bags.drop("spectra", "scan").write_parquet(dest / "bags.parquet")
        rows = panel.rows.join(bags.select("bag_id", "truth_formula", "truth_key"), on="bag_id")
        rows = rows.filter(pl.col("formula") == pl.col("truth_formula")).select(
            "cell_index", "bag_id", "qid", "row", "key", "forward_v4", is_true=pl.col("key") == pl.col("truth_key"))
        rows.write_parquet(dest / "rows.parquet")
        report.update(panel=name, bags=len(bags), same_formula_rows=len(rows),
                      graph=str(panel.graph.store.path), raw=str(raw.path))
        (dest / "manifest.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report), flush=True)


# --------------------------------------------------------------------------------------------- pools

def pools(args):
    """One training graph pack and per-owner lists. Graph blocks: kmine2 rows (V4 truths, legacy catalogue and
    measured rivals), then the shared roster's graphs (V7 catalogue, Writer V5, graph edits)."""
    from casmi.e2s.kpack import PackedStore
    from scripts.specworld.physics_data import open_signed_fit

    fit = open_signed_fit(read_peak_features=False)
    m = fit.members.with_row_index("owner")
    blocked = pl.read_parquet("data/tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet").select(key="metric_key")
    if m.join(blocked, on="key", how="semi").height:
        raise ValueError("a V4 owner carries an embargoed key")
    cand = fit.candidates.select("formula", "row", "key", "measured").unique(["formula", "key"], keep="first")
    n_cand = cand.height
    cand = cand.join(blocked, on="key", how="anti")
    blocked_rivals = n_cand - cand.height
    lists = (m.select("owner", "formula", own=pl.col("key"))
             .join(cand, on="formula", how="inner").filter(pl.col("key") != pl.col("own"))
             .select("owner", "row", "key", "measured"))
    store = PackedStore(fit.packed)
    rows = np.unique(np.r_[m["row"].to_numpy(), lists["row"].to_numpy()])
    # graph pack: catalogue rows first (pack index = position), then the shared roster
    dest = args.out / "pack"
    dest.mkdir(parents=True, exist_ok=True)
    a_off, b_off = store.atom_off, store.bond_off
    an = (a_off[rows + 1] - a_off[rows]).astype(np.int64)
    bn = (b_off[rows + 1] - b_off[rows]).astype(np.int64)
    if (an <= 0).any() or (an > 127).any():
        raise ValueError("a catalogue graph is empty or exceeds 127 heavy atoms")
    from numba import njit

    @njit(cache=False)
    def gather(src, off, rows, total, width):
        out = np.empty((total, width), src.dtype)
        k = 0
        for r in rows:
            for i in range(off[r], off[r + 1]):
                out[k] = src[i]
                k += 1
        return out

    sh = args.out / "shared"
    s_af, s_aoff = np.load(sh / "atom_feat.npy"), np.load(sh / "atom_off.npy")
    s_b, s_bf, s_boff = (np.load(sh / f"{n}.npy") for n in ("bonds", "bond_feat", "bond_off"))
    atom_feat = np.concatenate([gather(store.atom_feat, a_off, rows, an.sum(), 9), s_af])
    bonds = np.concatenate([gather(store.bonds, b_off, rows, bn.sum(), 2), s_b])
    bond_feat = np.concatenate([gather(store.bond_feat, b_off, rows, bn.sum(), 3), s_bf])
    atom_off = np.r_[0, np.cumsum(np.r_[an, np.diff(s_aoff)])].astype(np.int64)
    bond_off = np.r_[0, np.cumsum(np.r_[bn, np.diff(s_boff)])].astype(np.int64)
    for name, arr in (("atom_feat", atom_feat), ("bonds", bonds), ("bond_feat", bond_feat),
                      ("atom_off", atom_off), ("bond_off", bond_off)):
        np.save(dest / f"{name}.npy", arr)
    slot = np.full(int(rows.max()) + 1, -1, np.int64)
    slot[rows] = np.arange(len(rows))
    truth = slot[m["row"].to_numpy()]
    cat_lists = lists.with_columns(pack=pl.Series(slot[lists["row"].to_numpy()]), source=pl.lit(0, pl.Int8))
    cat_lists = cat_lists.with_columns(source=pl.when(pl.col("measured")).then(1).otherwise(0).cast(pl.Int8))
    sh_lists = pl.read_parquet(sh / "shared.parquet").select(
        "owner", "key", pack=pl.col("shared") + len(rows), source="source")
    # one entry per (owner, key); the targeted shared sources take precedence over the legacy lists
    allc = pl.concat([sh_lists, cat_lists.select("owner", "key", "pack", "source")],
                     how="vertical_relaxed")
    allc = allc.unique(["owner", "key"], keep="first", maintain_order=True).sort("owner", "source", "pack")
    allc.write_parquet(dest / "candidates.parquet")
    np.save(dest / "truth_pack.npy", truth)
    routes = pl.read_parquet("data/tmp/ranker_union_20261128/family-routes/keys.parquet")
    fold = m.select("owner", "key", "formula").join(
        routes.select(key="metric_key", fold="fold", family="family"), on="key", how="left", validate="1:1",
    ).sort("owner")
    if fold["fold"].null_count():
        raise ValueError("a V4 owner lacks a family route")
    fold.write_parquet(dest / "owners.parquet")
    per = allc.group_by("owner", "source").len()
    report = {"graphs": int(len(atom_off) - 1), "catalogue_graphs": int(len(rows)),
              "shared_graphs": int(len(s_aoff) - 1),
              "candidates": len(allc), "blocked_catalogue_rivals_dropped": blocked_rivals,
              "per_owner_source_median": per.group_by("source").agg(
                  pl.col("len").median()).sort("source").to_dicts(),
              "owners_without_candidates": int(len(m) - allc["owner"].n_unique()), "binding": fit.binding}
    (dest / "manifest.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "binding"}, default=str))


# --------------------------------------------------------------------------------------------- shared roster

SHARED_FORMAT = "casmi-specreader-v4-hard-negatives-v1"
SHARED_SOURCES = {"catalogue": 3, "writer": 4, "edits": 5}  # pool source codes in candidates.parquet


def _featurise_chunk(smiles: list[str]):
    from rdkit import Chem, RDLogger

    from casmi.molstore import atom_features, bond_features
    from casmi.usage import process

    RDLogger.DisableLog("rdApp.*")
    ok = np.zeros(len(smiles), bool)
    atoms, bonds, bond_feat, an, bn = [], [], [], [], []
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        b, bf = bond_features(mol)
        af = atom_features(mol)
        ok[i] = True
        atoms.append(af)
        bonds.append(b)
        bond_feat.append(bf)
        an.append(len(af))
        bn.append(len(b))
    # one compact block per chunk: millions of per-molecule arrays would cost more in headers than in data
    def cat(arrays, width, dtype):
        return np.concatenate(arrays).astype(dtype) if arrays else np.zeros((0, width), dtype)

    return (ok, cat(atoms, 9, np.int8), cat(bonds, 2, np.int16), cat(bond_feat, 3, np.int8),
            np.asarray(an, np.int64), np.asarray(bn, np.int64)), process()


def shared(args):
    """Featurise the sealed ranker-union negative roster (V7 catalogue, Writer V5, graph edits), one graph per
    distinct metric key, with each (owner, key) tagged by its first source in the roster's precedence."""
    from concurrent.futures import ProcessPoolExecutor

    from casmi.compile_cache import grant
    from casmi.usage import Workers
    from scripts.specworld.physics_data import open_signed_fit

    root = args.shared
    folds = sorted(set(args.folds))
    # the sealed roster carries a top-level index; a development pack over a subset of folds is not sealed yet
    sealed = folds == [0, 1, 2, 3]
    index = json.loads((root / "manifest.json").read_text()) if sealed else {"folds": folds}
    digest = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest() if sealed else None
    members = open_signed_fit(read_peak_features=False).members.with_row_index("owner")
    owner_of = members.select("owner", qid="mol_id", own="key")
    frames, bits = [], None
    for fold in folds:
        man = json.loads((root / f"fold-{fold}/manifest.json").read_text())
        if man["format"] != SHARED_FORMAT or man["fold"] != fold or set(man["sources"]) != set(SHARED_SOURCES):
            raise ValueError(f"shared fold {fold} is not a complete three-source roster")
        if bits not in (None, man["source_flags"]):
            raise ValueError("shared folds disagree on source flag bits")
        bits = man["source_flags"]
        frames.append(pl.read_parquet(root / f"fold-{fold}/negatives.parquet",
                                      columns=["qid", "metric_key", "smiles", "source_flags"]))
    neg = pl.concat(frames).join(owner_of, on="qid", how="left", validate="m:1")
    if neg["owner"].null_count() or (neg["metric_key"] == neg["own"]).any():
        raise ValueError("a shared negative is unowned or is its owner's truth")
    blocked = pl.read_parquet("data/tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet").select(
        metric_key="metric_key")
    if neg.join(blocked, on="metric_key", how="semi").height:
        raise ValueError("a shared negative carries an embargoed key")
    flags = neg["source_flags"]
    first = pl.lit(None, pl.Int8)
    for name in reversed(man["drawing_precedence"]):  # a key several sources drew is tagged by the first
        first = pl.when(flags & bits[name] > 0).then(SHARED_SOURCES[name]).otherwise(first)
    neg = neg.with_columns(source=first.cast(pl.Int8))
    if neg["source"].null_count():
        raise ValueError("a shared negative carries no known source flag")
    graphs = neg.group_by("metric_key").agg(pl.col("smiles").first()).sort("metric_key").with_row_index("graph")
    smiles = graphs["smiles"].to_list()
    chunk = 4096
    usage, parts = Workers(), []
    t = time.time()
    with ProcessPoolExecutor(min(args.threads, grant())) as pool:
        for i, (res, use) in enumerate(pool.map(_featurise_chunk, [smiles[i:i + chunk]
                                                                   for i in range(0, len(smiles), chunk)])):
            parts.append(res)
            usage.add(use)
            if i % 100 == 0:
                print(f"{(i + 1) * chunk}/{len(smiles)} graphs {time.time() - t:.0f}s", flush=True)
    del smiles
    ok = np.concatenate([p[0] for p in parts])
    dest = args.out / "shared"
    dest.mkdir(parents=True, exist_ok=True)
    for j, name in ((1, "atom_feat"), (2, "bonds"), (3, "bond_feat")):
        np.save(dest / f"{name}.npy", np.concatenate([p[j] for p in parts]))
    for j, name in ((4, "atom_off"), (5, "bond_off")):
        np.save(dest / f"{name}.npy", np.r_[0, np.cumsum(np.concatenate([p[j] for p in parts]))].astype(np.int64))
    del parts
    kept = graphs.filter(pl.Series(ok)).with_row_index("shared")
    rows = neg.join(kept.select("metric_key", "shared"), on="metric_key", how="inner").select(
        "owner", key="metric_key", shared=pl.col("shared").cast(pl.Int64), source="source")
    rows.write_parquet(dest / "shared.parquet")
    report = {"roster": str(root), "roster_manifest_sha256": digest, "roster_parts": index.get("parts", index.get("folds")),
              "rows": len(neg),
              "graphs": len(graphs), "unparsed": int((~ok).sum()), "kept_rows": len(rows),
              "rows_by_source": rows.group_by("source").len().sort("source").to_dicts(),
              "wall_s": time.time() - t, "usage": usage.report()}
    (dest / "manifest.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "roster_parts"}, default=str), flush=True)



# --------------------------------------------------------------------------------------------- similarity

def wl_fingerprints(atom_feat, atom_off, bonds, bond_feat, bond_off, radius: int = 2):
    """Sorted unique 32-bit Weisfeiler-Lehman environment hashes per graph (radius `radius`) in CSR, from the
    shared featurisation: element, degree, H count, charge, aromaticity, ring membership; bond type on edges."""
    from numba import njit, prange

    @njit(cache=False)
    def mix(h, x):
        h ^= x + np.uint64(0x9E3779B97F4A7C15) + (h << np.uint64(6)) + (h >> np.uint64(2))
        h *= np.uint64(0xBF58476D1CE4E5B9)
        return h ^ (h >> np.uint64(31))

    @njit(cache=False, parallel=True)
    def run(af, ao, bd, bf, bo, radius):
        g = len(ao) - 1
        count = np.zeros(g, np.int64)
        per = (radius + 1) * np.diff(ao)
        start = np.zeros(g + 1, np.int64)
        start[1:] = np.cumsum(per)
        buf = np.empty(start[-1], np.uint32)
        for i in prange(g):
            n = ao[i + 1] - ao[i]
            lab = np.empty(n, np.uint64)
            for a in range(n):
                h = np.uint64(1469598103934665603)
                for c in range(6):
                    h = mix(h, np.uint64(af[ao[i] + a, c] + 7))
                lab[a] = h
            nb = bo[i + 1] - bo[i]
            # per-graph adjacency in CSR, so each refinement round is O(atoms + bonds)
            deg = np.zeros(n + 1, np.int64)
            for e in range(nb):
                deg[bd[bo[i] + e, 0] + 1] += 1
                deg[bd[bo[i] + e, 1] + 1] += 1
            for a in range(n):
                deg[a + 1] += deg[a]
            fill = deg[:n].copy()
            nbr = np.empty(2 * nb, np.int64)
            typ = np.empty(2 * nb, np.uint64)
            for e in range(nb):
                u, v, t = bd[bo[i] + e, 0], bd[bo[i] + e, 1], np.uint64(bf[bo[i] + e, 0] + 1)
                nbr[fill[u]], typ[fill[u]] = v, t
                fill[u] += 1
                nbr[fill[v]], typ[fill[v]] = u, t
                fill[v] += 1
            out = buf[start[i]:start[i + 1]]
            k = 0
            for a in range(n):
                out[k] = np.uint32(lab[a] & np.uint64(0xFFFFFFFF))
                k += 1
            acc = np.empty(max(1, 2 * nb), np.uint64)
            for _ in range(radius):
                new = np.empty(n, np.uint64)
                for a in range(n):
                    m = deg[a + 1] - deg[a]
                    for j in range(m):
                        acc[j] = mix(lab[nbr[deg[a] + j]], typ[deg[a] + j])
                    srt = np.sort(acc[:m])
                    h = mix(lab[a], np.uint64(m))
                    for j in range(m):
                        h = mix(h, srt[j])
                    new[a] = h
                lab = new
                for a in range(n):
                    out[k] = np.uint32(lab[a] & np.uint64(0xFFFFFFFF))
                    k += 1
            u = np.unique(out[:k])
            out[:len(u)] = u
            count[i] = len(u)
        return buf, start, count

    buf, start, count = run(atom_feat, atom_off.astype(np.int64), bonds, bond_feat, bond_off.astype(np.int64), radius)
    return buf, start, count


def jaccard_pairs(buf, start, count, a, b):
    from numba import njit, prange

    @njit(cache=False, parallel=True)
    def run(buf, start, count, a, b):
        out = np.empty(len(a), np.float32)
        for t in prange(len(a)):
            i, j = a[t], b[t]
            x, y = buf[start[i]:start[i] + count[i]], buf[start[j]:start[j] + count[j]]
            p = q = inter = 0
            while p < len(x) and q < len(y):
                if x[p] == y[q]:
                    inter += 1
                    p += 1
                    q += 1
                elif x[p] < y[q]:
                    p += 1
                else:
                    q += 1
            out[t] = inter / max(1, len(x) + len(y) - inter)
        return out

    return run(buf, start, count, a.astype(np.int64), b.astype(np.int64))


# pool composition: an owner's own targeted rivals whole, then its NEAR most truth-similar rivals from its formula's
# whole union, then FAR seeded-random others so the far tail stays represented (NP500 slates are far: median .12)
OWN_SOURCES = (4, 5)  # Writer V5 (<= 8) and graph edits (<= 3) generated for this owner's truth
MATE_GENERATED = 6  # a Writer or edit isomer generated for a formula-mate's truth
NEAR, FAR = 161, 31  # mined from the union; with the owner's own rivals the pool is trimmed to POOL, nearest kept
POOL = 192
DERIVED = (3, 4, 5)  # per-owner sources derived from that owner's truth


def _mine(fold_rule, o_group, o_truth, o_key, o_fold, o_val, g_off, u_pack, u_key, u_tfold, u_tval, u_generic, u_gfmin,
          u_gfmax, u_gval, u_tie, buf, start, count):
    from numba import njit, prange

    @njit(cache=False, parallel=True)
    def run(fold_rule, o_group, o_truth, o_key, o_fold, o_val, g_off, u_pack, u_key, u_tfold, u_tval, u_generic, u_gfmin,
            u_gfmax, u_gval, u_tie, buf, start, count):
        n = len(o_group)
        idx = np.full((n, NEAR + FAR), -1, np.int64)
        sim = np.zeros((n, NEAR + FAR), np.float32)
        dropped = np.zeros(n, np.int64)
        for o in prange(n):
            lo, hi = g_off[o_group[o]], g_off[o_group[o] + 1]
            t = o_truth[o]
            x = buf[start[t]:start[t] + count[t]]
            s = np.full(hi - lo, -1.0, np.float32)  # -1: not admissible
            for j in range(lo, hi):
                if u_key[j] == o_key[o]:
                    continue
                # exposure rule: a validation truth never enters a training owner's pool, and with the fold rule
                # (pools for cross-fitted priors) a V4 truth stays a rival only inside its own fold
                if u_tfold[j] >= 0 and ((u_tval[j] and not o_val[o]) or (fold_rule and u_tfold[j] != o_fold[o])):
                    dropped[o] += 1
                    continue
                # the same rule for rivals derived from a truth (V7 K40, Writer, edits), unless the molecule is also
                # in the formula's generic catalogue: none of the owners it was generated for may be a validation
                # owner when this owner trains, and with the fold rule all must share this owner's fold
                if not u_generic[j] and ((u_gval[j] and not o_val[o])
                                         or (fold_rule and (u_gfmin[j] != o_fold[o] or u_gfmax[j] != o_fold[o]))):
                    dropped[o] += 1
                    continue
                c = u_pack[j]
                y = buf[start[c]:start[c] + count[c]]
                p = q = inter = 0
                while p < len(x) and q < len(y):
                    if x[p] == y[q]:
                        inter += 1
                        p += 1
                        q += 1
                    elif x[p] < y[q]:
                        p += 1
                    else:
                        q += 1
                s[j - lo] = inter / max(1, len(x) + len(y) - inter)
            # union entries are in seeded-random order, so the stable sort breaks similarity ties randomly
            order = np.argsort(-s, kind="mergesort")
            near = np.zeros(hi - lo, np.bool_)
            k = 0
            for r in order:
                if k == NEAR or s[r] < 0:
                    break
                idx[o, k], sim[o, k] = lo + r, s[r]
                near[r] = True
                k += 1
            # FAR: admissible entries beyond the NEAR in an owner-specific random order
            h = np.empty(hi - lo, np.uint64)
            salt = np.uint64(o) * np.uint64(0x9E3779B97F4A7C15)
            for r in range(hi - lo):
                z = u_tie[lo + r] ^ salt
                z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
                h[r] = z ^ (z >> np.uint64(27))
            f = 0
            for r in np.argsort(h):
                if f == FAR:
                    break
                if s[r] >= 0 and not near[r]:
                    idx[o, k], sim[o, k] = lo + r, s[r]
                    k += 1
                    f += 1
        return idx, sim, dropped

    return run(fold_rule, o_group, o_truth, o_key, o_fold, o_val, g_off, u_pack, u_key, u_tfold, u_tval, u_generic, u_gfmin,
               u_gfmax, u_gval, u_tie, buf, start, count)


def remine(args):
    """Re-mine every owner's pool toward the deployment distribution of rivals.

    Held same-formula slates are truth-near (WL radius-2 Jaccard to the truth: W1 median .39, H1 .36) while an
    owner's own lists are mostly far (median .15): the legacy lists are already the formula's whole catalogue,
    and the near isomers are the few Writer and edit rivals generated for that truth. So the candidates come from
    the union, per formula, of every owner's lists (any source; another owner's generated isomers become source
    MATE_GENERATED), ranked by similarity to this owner's truth. Writes pack/pools.parquet and pools.json."""
    t0 = time.time()
    pack = args.out / "pack"
    # integer identities only (a 64-bit key hash, an owner-derived formula id): string joins over 57M candidate
    # rows exhaust memory
    own = pl.read_parquet(pack / "owners.parquet")
    val = sd.validation_owners(own["family"].to_list())
    own = own.select(owner=pl.col("owner").cast(pl.Int64), kid=pl.col("key").hash(seed=3),
                     fid=pl.col("formula").rank("dense").cast(pl.Int64) - 1, fold=pl.col("fold").cast(pl.Int64),
                     o_val=pl.Series(val)).sort("owner")
    if own["kid"].n_unique() != own.height:
        raise ValueError("owner key hash collision")
    truth = np.load(pack / "truth_pack.npy")
    cand = pl.read_parquet(pack / "candidates.parquet").select(
        owner=pl.col("owner").cast(pl.Int64), kid=pl.col("key").hash(seed=3), pack="pack", source="source")
    cand = cand.with_columns(fid=pl.Series(own["fid"].to_numpy()[cand["owner"].to_numpy()]))
    truths = own.select("kid", t_fold="fold", t_val="o_val").unique("kid", keep="first")
    gen = own.select("owner", g_fold="fold", g_val="o_val")
    derived = pl.col("source").is_in(DERIVED)
    union = (cand.join(gen, on="owner")
             .with_columns(source=pl.when(pl.col("source").is_in(OWN_SOURCES)).then(MATE_GENERATED)
                           .otherwise(pl.col("source")).cast(pl.Int8))
             .group_by("fid", "kid").agg(pl.col("source").min(), pl.col("pack").sort_by("source").first(),
                                          generic=(~derived).any(),
                                          gfmin=pl.col("g_fold").filter(derived).min().fill_null(-1),
                                          gfmax=pl.col("g_fold").filter(derived).max().fill_null(-1),
                                          gval=pl.col("g_val").filter(derived).any())
             .join(truths, on="kid", how="left")
             .with_columns(pl.col("t_fold").fill_null(-1), pl.col("t_val").fill_null(False),
                           tie=pl.col("kid").hash(seed=17))
             .sort("fid", "tie"))
    n_formula = int(own["fid"].max()) + 1
    g_off = np.r_[0, np.cumsum(np.bincount(union["fid"].to_numpy(), minlength=n_formula))].astype(np.int64)
    own_rows = cand.filter(pl.col("source").is_in(OWN_SOURCES)).drop("fid")
    del cand
    u_pack, u_kid, u_source = union["pack"].to_numpy(), union["kid"].to_numpy(), union["source"].to_numpy()
    u_tfold, u_tval = union["t_fold"].to_numpy(), union["t_val"].to_numpy()
    u_generic, u_gfmin, u_gfmax = union["generic"].to_numpy(), union["gfmin"].to_numpy(), union["gfmax"].to_numpy()
    u_gval, u_tie = union["gval"].fill_null(False).to_numpy(), union["tie"].to_numpy()
    n_union = union.height
    del union
    t_prep = time.time() - t0
    arrays = {n: np.load(pack / f"{n}.npy") for n in ("atom_feat", "atom_off", "bonds", "bond_feat", "bond_off")}
    buf, start, count = wl_fingerprints(arrays["atom_feat"], arrays["atom_off"], arrays["bonds"], arrays["bond_feat"],
                                        arrays["bond_off"])
    del arrays
    t_fp = time.time() - t0 - t_prep
    idx, sim, dropped = _mine(args.fold_rule, own["fid"].to_numpy(), truth, own["kid"].to_numpy(), own["fold"].to_numpy(),
                              own["o_val"].to_numpy(), g_off, u_pack, u_kid, u_tfold, u_tval, u_generic, u_gfmin,
                              u_gfmax, u_gval, u_tie, buf, start, count)
    t_mine = time.time() - t0 - t_prep - t_fp
    live = idx >= 0
    sel = idx[live]
    rank = np.broadcast_to(np.arange(NEAR + FAR), idx.shape)[live]
    mined = pl.DataFrame({"owner": np.repeat(np.arange(own.height), live.sum(1)), "kid": u_kid[sel],
                          "pack": u_pack[sel], "source": u_source[sel], "sim": sim[live],
                          "priority": np.where(rank < NEAR, 2, 1).astype(np.int8), "order": rank.astype(np.int16)})
    # the owner's own generated rivals, whole, under the same exposure rule (they are never V4 truths in practice)
    own_rows = own_rows.join(truths, on="kid", how="left").join(
        own.select("owner", o_fold="fold", o_val="o_val", own_kid="kid"), on="owner")
    bad = pl.col("t_fold").is_not_null() & ((pl.col("t_val") & ~pl.col("o_val"))
                                            | (pl.lit(args.fold_rule) & (pl.col("t_fold") != pl.col("o_fold"))))
    own_rows = own_rows.filter(~bad & (pl.col("kid") != pl.col("own_kid")))
    own_sim = jaccard_pairs(buf, start, count, truth[own_rows["owner"].to_numpy()], own_rows["pack"].to_numpy())
    own_rows = own_rows.select("owner", "kid", "pack", "source").with_columns(
        sim=pl.Series(own_sim), priority=pl.lit(0, pl.Int8), order=pl.lit(0, pl.Int16))
    # the owner's own rivals, then the FAR draw, then the NEAR by similarity, up to POOL
    pools_ = (pl.concat([own_rows, mined], how="vertical_relaxed")
              .unique(["owner", "kid"], keep="first", maintain_order=True)
              .sort("owner", "priority", "order")
              .filter(pl.int_range(pl.len()).over("owner") < POOL)
              .select(pl.col("owner").cast(pl.UInt32), "pack", "source", "sim").sort("owner", "source", "pack"))
    pools_.write_parquet(pack / "pools.parquet")
    c = np.bincount(pools_["owner"].to_numpy(), minlength=own.height)
    q = [.1, .25, .5, .75, .9]
    report = {"near": NEAR, "far": FAR, "fold_rule": args.fold_rule, "union_entries": n_union, "formulas": n_formula,
              "exposure": {"dropped_pairs": int(dropped.sum())},
              "pool_size_quantiles": np.quantile(c, [.1, .5, .9, 1]).tolist(), "mean_pool": float(c.mean()),
              "sim_quantiles": np.quantile(pools_["sim"].to_numpy(), q).round(3).tolist(),
              "near_sim_quantiles": np.quantile(sim[:, :NEAR][idx[:, :NEAR] >= 0], q).round(3).tolist(),
              "per_source": pools_.group_by("source").agg(n=pl.len(), sim=pl.col("sim").mean()).sort("source").to_dicts(),
              "wall_s": {"prep": t_prep, "fingerprints": t_fp, "mine": t_mine}}
    for name in ("w1", "np500-table", "h1-k128"):  # the deployment targets, measured alike
        root = args.out / "units" / name
        g = Path(json.loads((root / "manifest.json").read_text())["graph"])
        h = {n: np.load(g / f"{n}.npy", mmap_mode="r") for n in ("atom_feat", "atom_off", "bonds", "bond_feat", "bond_off")}
        rows = pl.read_parquet(root / "rows.parquet")
        tr = rows.filter("is_true").group_by("bag_id").agg(t_row=pl.col("row").first())
        rows = rows.join(tr, on="bag_id", how="inner").filter(~pl.col("is_true"))
        used = np.unique(np.r_[rows["row"].to_numpy(), rows["t_row"].to_numpy()])
        ao, bo = np.asarray(h["atom_off"]), np.asarray(h["bond_off"])
        ai = np.concatenate([np.arange(ao[r], ao[r + 1]) for r in used])
        bi = np.concatenate([np.arange(bo[r], bo[r + 1]) for r in used])
        hb, hs, hc = wl_fingerprints(np.asarray(h["atom_feat"])[ai], np.r_[0, np.cumsum(np.diff(ao)[used])],
                                     np.asarray(h["bonds"])[bi], np.asarray(h["bond_feat"])[bi],
                                     np.r_[0, np.cumsum(np.diff(bo)[used])])
        hsim = jaccard_pairs(hb, hs, hc, np.searchsorted(used, rows["t_row"].to_numpy()),
                             np.searchsorted(used, rows["row"].to_numpy()))
        report[f"{name}_sim_quantiles"] = np.quantile(hsim, q).round(3).tolist()
    report["wall_s"]["total"] = time.time() - t0
    (pack / "pools.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report, default=float), flush=True)

# --------------------------------------------------------------------------------------------- isomer decoys

def decoys(args):
    """Replace random decoys by ions an isomer shows and this unit lacks: the top annotation of another owner's
    peak under the same ion formula with no observed peak of this unit within tolerance. Random lattice decoys
    fill the rest. `decoy_kind` is 1 for isomer decoys, 0 for random."""
    dest = args.out / "units/v4"
    ion = np.load(dest / "ion.npy")
    item = np.load(dest / "item.npy")
    top = np.load(dest / "ann_index.npy", mmap_mode="r")[:, :, 0]
    mz = np.load(dest / "mz.npy")
    hr = np.load(dest / "high_res.npy")
    dmz, didx = np.load(dest / "decoy_mz.npy"), np.load(dest / "decoy_index.npy")
    charge = np.load(dest / "charge.npy").astype(np.int64)
    kind = np.zeros(didx.shape, np.int8)
    group = np.unique(ion, axis=0, return_inverse=True)[1].ravel()
    order = np.argsort(group, kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(group[order])) + 1, len(order)]
    rng = np.random.default_rng(97)
    for g0, g1 in zip(bounds[:-1], bounds[1:], strict=True):
        units = order[g0:g1]
        if len(np.unique(item[units])) < 2:
            continue
        idx = top[units]
        own = np.repeat(item[units], idx.shape[1])
        live = idx.ravel() >= 0
        pairs = np.unique(np.stack([idx.ravel()[live], own[live]], 1), axis=0)  # (ion index, owner)
        pool_idx = np.unique(pairs[:, 0])
        counts = sd.decode(pool_idx[None], ion[units[0]])[0]
        mass = counts.astype(np.float64) @ sd.MASSES - charge[units[0]] * sd.ELECTRON
        for u in units:
            # an ion any acquisition of this owner shows is its own fragment, never a decoy
            ok = ~np.isin(pool_idx, pairs[pairs[:, 1] == item[u], 0])
            observed = mz[u][mz[u] > 0].astype(np.float64)
            if len(observed) > 1:
                j = np.searchsorted(observed, mass).clip(1, len(observed) - 1)
                near = np.minimum(np.abs(observed[j] - mass), np.abs(observed[j - 1] - mass))
                tol = np.where(hr[u], np.maximum(mass * sd.HIGH_RES_PPM * 1e-6, sd.HIGH_RES_FLOOR), sd.LOW_RES_TOL)
                ok &= near > tol
            cand = np.flatnonzero(ok)
            if not len(cand):
                continue
            pick = rng.choice(cand, size=min(len(cand), sd.DECOYS // 2), replace=False)
            n = len(pick)
            didx[u, :n], dmz[u, :n], kind[u, :n] = pool_idx[pick], mass[pick], 1
    np.save(dest / "decoy_index.npy", didx)
    np.save(dest / "decoy_mz.npy", dmz.astype(np.float32))
    np.save(dest / "decoy_kind.npy", kind)
    report = {"isomer_decoy_share": float((kind == 1).sum() / max(1, (didx >= 0).sum())),
              "units_with_isomer_decoys": int((kind == 1).any(1).sum())}
    print(json.dumps(report))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("units-v4", "units-held", "decoys", "shared", "pools", "remine"))
    ap.add_argument("--shared", type=Path, help="sealed ranker-union SpecReader negative roster")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3], help="shared roster folds to read")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fold-rule", action="store_true", help="remine: keep V4-truth and truth-derived rivals inside "
                    "the owner's family fold, as cross-fitted priors need; without priors only the validation rule binds")
    args = ap.parse_args()
    {"units-v4": units_v4, "units-held": units_held, "decoys": decoys, "shared": shared, "remine": remine,
     "pools": pools}[args.stage](args)


if __name__ == "__main__":
    main()
