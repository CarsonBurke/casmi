"""Build a shared ragged peak–fragment bank for one frozen candidate roster."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.receipt import file_digest

RECORD_COLUMNS = (
    ("formulas", "formula_off"), ("formula_mass", "formula_off"), ("atom_feat", "atom_off"),
    ("bonds", "bond_off"), ("bond_feat", "bond_off"), ("frag_lo", "frag_off"), ("frag_hi", "frag_off"),
    ("frag_formula", "frag_off"), ("frag_cuts", "frag_off"), ("frag_cut_bonds", "frag_off"),
)


def bind_views(roster):
    """Exact physical graph/scan requests in sorted graph order, plus each pair's view references."""
    if roster.select("qid", "drawing_id").is_duplicated().any():
        raise ValueError("A fragment bank needs unique query/drawing identities")
    lengths = roster["spectrum_rows"].list.len().to_numpy()
    if roster["spectrum_rows"].null_count():
        raise ValueError("Missing spectrum list in a bound roster")
    views = (roster.select("row", "fragment_status", spectrum_row="spectrum_rows")
             .explode("spectrum_row", empty_as_null=False))
    requested = (views.filter(pl.col("fragment_status").is_in([0, 1])).select("row", "spectrum_row")
                 .drop_nulls().unique().sort("row", "spectrum_row").with_row_index("view"))
    if requested.is_empty():
        raise ValueError("No registered fragment views in this roster")
    links = views.join(
        requested, on=["row", "spectrum_row"], how="left", maintain_order="left", validate="m:1"
    ).select(
        pl.when(pl.col("fragment_status").is_in([0, 1])).then(pl.col("view")).cast(pl.Int64).fill_null(-1)
    )["view"]
    return requested, np.r_[0, np.cumsum(lengths)], links.to_numpy()


def reusable_views(root, requests, stamps, generations):
    from casmi.e2s.fragment_channel import FragmentBank

    path = root / "build.json"
    receipt = json.loads(path.read_text())
    if (receipt["spectra_source"].get("stamps") != {name: list(stamp) for name, stamp in stamps.items()}
            or tuple(receipt[name] for name in ("fragment_generation", "overflow_generation", "overflow_rows"))
            != generations
            or any(file_digest(root / name) != receipt["peak_basis"][name]
                   for name in ("views.parquet", "peak_mz.npy"))):
        raise ValueError("View reuse requires identical physical spectra and fragment generations")
    old = pl.read_parquet(root / "views.parquet", columns=["row", "spectrum_row", "view"])
    matches = requests.select("row", "spectrum_row").join(
        old, on=["row", "spectrum_row"], how="left", validate="1:1", maintain_order="left"
    )["view"].cast(pl.Int64).fill_null(-1).to_numpy()
    return FragmentBank.open(root), matches


def extend_peak_basis(before, after):
    """Locate cached masses in the expanded sorted basis, retaining multiplicity."""
    shared = np.searchsorted(after, before)
    last = -1
    for k, index in enumerate(shared):
        index = max(index, last + 1)
        if index >= len(after) or before[k] != after[index]:
            raise ValueError("An expanded view lost a cached physical peak")
        shared[k] = last = index
    added = np.ones(len(after), dtype=bool)
    added[shared] = False
    return shared.astype(np.uint16), np.flatnonzero(added).astype(np.uint16)


def measure(roster_path, out, synth2=None, profile_per_cell=0, reuse_views=None, all_stored_peaks=False):
    from casmi.cache import random_access, read_ahead
    from casmi.e2s.explain import scan_peaks
    from casmi.e2s.fragment_channel import STREAMS, FragmentGraph
    from casmi.e2s.fragment_overflow import ExactFragmentStore
    from casmi.e2s.kpack import PackedSpectra
    from casmi.e2s.simulated_peaks import from_synth2
    from casmi.forward.spectrum_subset import SpectrumSubset
    from casmi.molstore import mol_cache
    from casmi.spectra import AdductVocab, CORPUS

    roster = pl.read_parquet(roster_path, columns=["qid", "drawing_id", "row", "fragment_status", "spectrum_rows"])
    receipt = json.loads(roster_path.with_name("usage.json").read_text())
    if profile_per_cell:
        groups = (pl.read_parquet("data/eval_lists/v1/queries.parquet", columns=["qid", "pool", "cls"])
                  .join(roster.select("qid").unique(), on="qid")
                  .with_columns(order=pl.col("qid").hash(17)).sort("order", "qid")
                  .group_by("pool", "cls", maintain_order=True).head(profile_per_cell))
        roster = roster.join(groups.select("qid"), on="qid", how="semi", maintain_order="left")
    cache = mol_cache()
    if (receipt["fragment_cache"], receipt["cache_generation"]) != (cache.root.name, cache.generation()):
        raise ValueError("Rebind the roster to the current shared fragment generation")
    store = ExactFragmentStore(cache)
    if "overflow_rows" in receipt and (
        receipt["overflow_generation"], receipt["overflow_rows"]
    ) != (store.overflow.generation(), len(store.extra)):
        raise ValueError("Rebind the roster to the current depth-three extension")
    for key, _ in RECORD_COLUMNS:
        random_access(store._mapped[key])
    requests, pair_off, pair_view = bind_views(roster)
    scans, view_scan = np.unique(requests["spectrum_row"].to_numpy(), return_inverse=True)
    path = CORPUS / "spectra_store"
    vocab = (path / "adducts.txt").read_bytes()
    vocabulary = hashlib.sha256(vocab).hexdigest()
    if synth2 is None:
        if receipt.get("spectra_namespace", "corpus") != "corpus":
            raise ValueError("The roster does not name physical corpus scans")
        spectra = SpectrumSubset(path, scans, expected_vocabulary_sha256=vocabulary)
        known = np.flatnonzero(spectra.adduct_id >= 0)
        known = known[np.abs(spectra.adducts.charge[spectra.adduct_id[known]]) == 1]
        cap = int(np.diff(spectra.peak_off).max()) if all_stored_peaks else 128
        packed = PackedSpectra.build(spectra, known, max_peaks=cap)
        source = {"kind": "corpus", "stamps": spectra.source_stamps,
                  "peak_cap_before_precursor_exclusion": None if all_stored_peaks else 128,
                  "relative_intensity_floor": None}
    else:
        source = {"kind": "synth2", "build": file_digest(synth2 / "build.json")}
        if receipt.get("spectra_namespace") != source:
            raise ValueError("The synthetic roster is not bound to this synth2 generation")
        packed = from_synth2(synth2, scans, AdductVocab(vocab.decode().split("\n")))
    mz, query, weight = zip(*(scan_peaks(packed, i) for i in range(len(scans))), strict=True)
    real = packed.kept & np.array([len(x) > 0 and np.isfinite(x).all() for x in weight])
    bad = np.r_[~real[view_scan], False]
    pair_view = np.where(bad[pair_view], -1, pair_view)
    atom_row = requests["row"].to_numpy()
    state = store.status[atom_row]
    if not np.isin(state, [0, 1]).all():
        raise ValueError("The roster has a stale registered fragment status")
    capped = (state == 1) & ~np.isin(atom_row, list(store.extra))
    roots = [reuse_views] if isinstance(reuse_views, Path) else (reuse_views or [])
    old_banks = []
    origins = np.full(len(requests), -1, np.int32)
    reused = np.full(len(requests), -1, np.int64)
    if roots:
        if synth2 is not None:
            raise ValueError("Cached view reuse requires physical corpus spectra")
        for i, root in enumerate(roots):
            old, match = reusable_views(root, requests, source["stamps"],
                                        (cache.generation(), store.overflow.generation(), len(store.extra)))
            new = (origins < 0) & (match >= 0)
            origins[new], reused[new] = i, match[new]
            old_banks.append(old)
    edge_off = np.zeros(len(requests) + 1, np.int64)
    expanded = {}
    added_views = 0
    bounds = np.r_[0, np.flatnonzero(atom_row[1:] != atom_row[:-1]) + 1, len(atom_row)]
    with ExitStack() as stack:
        streams = {name: stack.enter_context(open(out / f"{name}.bin", "wb")) for name in STREAMS}
        f_base = 0
        for g, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            if g % 256 == 0:
                draws = atom_row[bounds[g:min(g + 256, len(bounds) - 1)]]
                for name, index in RECORD_COLUMNS:
                    offsets = getattr(store, index)
                    read_ahead(store._mapped[name], offsets[draws], offsets[draws + 1])
            if not real[view_scan[a:b]].any():
                continue
            graph = None
            hits, cached = [], {}
            for v in range(a, b):
                scan = view_scan[v]
                if not real[scan]:
                    continue
                added = None
                if reused[v] >= 0:
                    origin = origins[v]
                    old = old_banks[origin]
                    old_scan = old.view_scan[reused[v]]
                    lo, hi = old.scan_off[old_scan:old_scan + 2]
                    before = old.peak_mz[lo:hi]
                    if all_stored_peaks:
                        key = (origin, old_scan, scan)
                        if key not in expanded:
                            expanded[key] = extend_peak_basis(before, mz[scan])
                        shared, added = expanded[key]
                    elif not np.array_equal(mz[scan], before):
                        raise ValueError("Reused view has different physical peak coordinates")
                    lo, hi = old.edge_off[reused[v]:reused[v] + 2]
                    peak = old.edge_peak[lo:hi]
                    cached.setdefault(origin, []).append((v, shared[peak] if all_stored_peaks else peak,
                                                        old.edge_fragment[lo:hi], old.ion[lo:hi]))
                    if added is None or not len(added):
                        continue
                    added_views += 1
                if graph is None:
                    graph = FragmentGraph(store, atom_row[a])
                match_mz = mz[scan] if added is None else mz[scan][added]
                peak, frag, attrs = graph.match(match_mz, packed.precursor_mz[scan], packed.charge[scan],
                                                packed.carrier_mass[scan], packed.carrier_h[scan])
                hits.append((v, peak if added is None else added[peak], frag, attrs))
            edge_ids = {}
            groups = [(part, old_banks[i].fragment.__getitem__) for i, part in cached.items()]
            if hits:
                groups.insert(0, (hits, graph.features))
            for group, features in groups:
                if not group:
                    continue
                fragments = np.unique(np.concatenate([frag for _, _, frag, _ in group]))
                f_end = f_base + len(fragments)
                if f_end > np.iinfo(np.int32).max:
                    raise OverflowError("Use separate fragment banks before the int32 fragment basis fills")
                features(fragments).astype(np.float16, copy=False).tofile(streams["fragment"])
                for v, peak, frag, attrs in group:
                    ids = (np.searchsorted(fragments, frag) + f_base).astype(np.int32)
                    edge_ids.setdefault(v, []).append((peak, ids, attrs))
                f_base = f_end
            for v, parts in sorted(edge_ids.items()):
                for peak, ids, attrs in parts:
                    peak.tofile(streams["edge_peak"])
                    ids.tofile(streams["edge_fragment"])
                    attrs.astype(np.float16, copy=False).tofile(streams["ion"])
                    edge_off[v + 1] += len(peak)
    arrays = {
        "pair_off": pair_off, "pair_view": pair_view, "view_scan": view_scan,
        "view_quality": (1 - capped / 3).astype(np.float16),
        "scan_off": np.r_[0, np.cumsum([len(x) for x in mz])],
        "query": np.concatenate(query).astype(np.float16), "weight": np.concatenate(weight).astype(np.float16),
        "peak_mz": np.concatenate(mz).astype(np.float64),
        "edge_off": np.cumsum(edge_off),
    }
    for name, arr in arrays.items():
        np.save(out / f"{name}.npy", arr)
    roster.select("qid", "drawing_id").write_parquet(out / "pairs.parquet")
    requests.write_parquet(out / "views.parquet")
    source_receipts = [file_digest(root / "build.json") for root in roots]
    return {"roster": file_digest(roster_path), "keys": file_digest(out / "pairs.parquet"), "pairs": len(roster),
            "peak_basis": {name: file_digest(out / name) for name in ("views.parquet", "peak_mz.npy")},
            "supported_views": int(real[view_scan].sum()), "fragment_generation": cache.generation(),
            "overflow_generation": store.overflow.generation(), "overflow_rows": len(store.extra),
            "edges": int(arrays["edge_off"][-1]), "fragments": f_base,
            "vocabulary_sha256": vocabulary, "spectra_source": source,
            "queries": roster["qid"].n_unique(), "profile_per_cell": profile_per_cell,
            "reused_views": int(((reused >= 0) & real[view_scan]).sum()),
            "reused_views_with_added_peaks": added_views,
            "view_source": source_receipts[0] if len(source_receipts) == 1 else None,
            "view_sources": source_receipts,
            "views_per_source": [int(((origins == i) & real[view_scan]).sum()) for i in range(len(roots))],
            "edge_counts_per_view": np.quantile(np.diff(arrays["edge_off"]), [.5, .9, .99, 1]).tolist(),
            "stream_bytes": {name: (out / f"{name}.bin").stat().st_size for name in STREAMS}}


def rebind(roster_path, out, source):
    """Reuse physical evidence when a roster's spelling index is reissued."""
    source_receipt = source / "build.json"
    report = json.loads(source_receipt.read_text())
    original = source.parent / "roster.parquet"
    if report["profile_per_cell"] or file_digest(original) != report["roster"]:
        raise ValueError("The source evidence requires its complete original roster")
    columns = ["qid", "drawing_id", "row", "fragment_status", "spectrum_rows", "smiles", "graph_sid"]
    before, after = (pl.read_parquet(path, columns=columns) for path in (original, roster_path))
    if not before.equals(after):
        raise ValueError("Evidence cannot be reused across a changed physical drawing or acquisition roster")
    if file_digest(source / "pairs.parquet") != report["keys"] or any(
        file_digest(source / name) != value for name, value in report["peak_basis"].items()
    ):
        raise ValueError("The source evidence pair order or peak basis changed")
    for path in source.iterdir():
        if path.is_file() and path != source_receipt:
            (out / path.name).hardlink_to(path)
    return {**report, "roster": file_digest(roster_path), "reused_bank": file_digest(source_receipt)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--synth2", type=Path, help="Registered synthetic acquisition store for a synth2-bound roster")
    parser.add_argument("--reuse-bank", type=Path, help="Evidence bank with an identical ordered physical roster")
    parser.add_argument("--reuse-views", type=Path, action="append",
                        help="Reuse physical views from this corpus bank, preferring earlier banks")
    parser.add_argument("--all-stored-peaks", action="store_true", help="Remove the measured peak cap")
    parser.add_argument("--profile-per-cell", type=int, default=0, help="Entire measured v1 lists per source/class for a resource profile")
    args = parser.parse_args()
    if args.profile_per_cell < 0 or (args.profile_per_cell and args.synth2):
        parser.error("Profiles use a nonnegative measured-list count")
    if args.reuse_bank and (args.profile_per_cell or args.synth2 or args.reuse_views or args.all_stored_peaks):
        parser.error("Reuse takes an existing complete measured bank")
    if args.synth2 and args.all_stored_peaks:
        parser.error("The frozen synth2 bank already fixes the simulated peaks")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Use an empty output directory")
    with usage.Scope() as scope:
        report = (rebind(args.roster, args.out, args.reuse_bank) if args.reuse_bank
                  else measure(args.roster, args.out, args.synth2, args.profile_per_cell,
                               args.reuse_views, args.all_stored_peaks))
    report.update(scope=scope.report(), main=usage.process())
    (args.out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
