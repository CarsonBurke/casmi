"""Pack exact held-out rosters and candidate-formula spectral evidence on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.annotate import ALTS, annotate_spectra_iso
from casmi.aligned.pack import adduct_deltas, kept_peaks, peak_offsets
from casmi.chem import ELEMENTS, MORGAN_BITS, morgan_cache
from casmi.compile_cache import grant
from casmi.e2s.isomers import IsomerStore
from casmi.inverse.annotate import formula_counts
from casmi.inverse.fingerprint import FP_DIM, fp_cache
from casmi.queries import read_queries
from casmi.spec2fp.fingerprints import BITS, add_csr, extra_cache
from casmi.spectra import SpectrumStore
from scripts.analog_ctx.coverage import H1, NP500, SIMDATA, checked, panel_inputs, spectrum_inputs
from scripts.analog_ctx.eval_pack import W1, W1_KEYS, rekey_w1
from scripts.spec2fp.pack import PEAKS, stamp
from scripts.spec2fp.population import ANNOTATED, GUARD, KEY_ARCHIVE

PANELS = ("np500", "h1", "clean-z", "w1", "selection")
NATIVE_FP = Path("tmp/hwopt_npneg_20261124/packed")
CLEAN_ROWS = Path("aligned/cands_holdout/table.parquet")
KEY = ["qid", "ik14"]


def signed_roster(data: Path, name: str, workers: int, files: dict) -> tuple[pl.DataFrame, pl.DataFrame, Path]:
    if name == "w1":
        queries_file = data / "splits/queries.parquet"
        queries = read_queries(queries_file)
        path = data / W1
        rows = pl.read_parquet(path, columns=[*KEY, "smiles", "formula"])
        labels = pl.read_parquet(data / W1_KEYS, columns=[*KEY, "mkey"])
        if not rows.select(KEY).equals(labels.select(KEY)):
            raise ValueError("W1 scores and physical candidate roster differ")
        rows = rekey_w1(rows.with_columns(labels["mkey"].replace("", None)), workers).drop("context_valid")
        rows = rows.join(queries.select("qid", truth_key="key"), on="qid", validate="m:1", maintain_order="left")
        rows = rows.with_columns(is_true=pl.col("mkey").eq(pl.col("truth_key")).fill_null(False)).drop("truth_key")
        files.update(roster=receipt.file_digest(path), label_keys=receipt.file_digest(data / W1_KEYS),
                     queries=receipt.file_digest(queries_file))
        return queries.select("qid", "spectra"), rows, data / "corpus/spectra_store"
    queries, store = panel_inputs(data, name, files)
    root = data / SIMDATA / {"np500": "np500-native", "h1": "h1-compact", "clean-z": "clean-z-compact"}[name]
    if name == "np500":
        candidates = pl.read_parquet(root / "panel.parquet")
        candidates = candidates.join(queries.select("qid", "formula"), on="qid", validate="m:1", maintain_order="left")
    elif name == "h1":
        path = data / H1 / "run/stage2/3308800-0.parquet"
        formulas = pl.read_parquet(path, columns=[*KEY, "smiles", "formula"])
        compact = pl.read_parquet(root / "panel.parquet")
        candidates = compact.join(formulas, on=[*KEY, "smiles"], validate="1:1", maintain_order="left")
        if len(candidates) != len(compact):
            raise ValueError("H1 formula hypotheses did not cover the physical roster")
        files["h1_formulas"] = receipt.file_digest(path)
    else:
        isomers = IsomerStore(data / "e2s/isomers", unmasked=True)
        path = data / CLEAN_ROWS
        rows = pl.scan_parquet(path).filter(pl.col("qid").is_in(queries["qid"].implode())).collect()
        labelled = queries.select("qid", "formula", truth_key="mkey", truth_drawing="smiles").cast({"qid": pl.UInt32})
        rows = rows.join(labelled, on="qid", validate="m:1")
        db = rows.filter(pl.col("row") >= 0)
        physical = db["row"].to_numpy()
        if not np.array_equal(isomers.ik14[physical].astype(str), db["ik14"]):
            raise ValueError("clean-z DB ordinals belong to another isomer generation")
        unique, inverse = np.unique(physical, return_inverse=True)
        drawings = pl.Series(isomers.smiles(unique)).gather(inverse)
        at = np.searchsorted(isomers.key_rows, physical)
        valid = at < len(isomers.key_rows)
        valid[valid] = isomers.key_rows[at[valid]] == physical[valid]
        keys = np.full(len(db), "", dtype="U14")
        keys[valid] = isomers.key[at[valid]].astype(str)
        if db["is_true"].any() or (keys == db["truth_key"].to_numpy()).any():
            raise ValueError("the signed clean-z missing-truth bucket contains a known exact truth")
        db = db.with_columns(smiles=drawings, mkey=pl.Series(keys).replace("", None))
        injected = rows.filter(pl.col("row") < 0)
        if len(injected) != len(queries) or not injected["is_true"].all():
            raise ValueError("clean-z truth injection does not match the registered queries")
        injected = injected.with_columns(smiles=pl.col("truth_drawing"), mkey=pl.col("truth_key"))
        keep = [*KEY, "smiles", "formula", "mkey", "is_true", "row"]
        candidates = pl.concat([db.select(keep), injected.select(keep)])
        files["clean_z_buckets"] = receipt.file_digest(path)
        files["clean_z_isomer_store"] = receipt.file_digest(isomers.path / "meta.json")
    return queries.select("qid", "spectra").cast({"qid": pl.UInt32}), candidates, store


def eval_fingerprints(data: Path, name: str, rows: pl.DataFrame, out: Path, workers: int, inputs: dict) -> np.ndarray:
    mapping = rows.select("smiles").unique(maintain_order=True).with_row_index("bit_row")
    raw = rows.select("smiles").join(mapping, on="smiles", validate="m:1", maintain_order="left")["bit_row"].to_numpy()
    drawings = mapping["smiles"]
    packed = np.lib.format.open_memmap(out / "fingerprint.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(drawings), BITS // 8))
    native = data / NATIVE_FP / name
    if name in ("w1", "np500"):
        other = pl.read_parquet(native / "rows.parquet").with_row_index("native")
        match = rows.select(*KEY, "formula").join(other, on=[*KEY, "formula"], validate="1:1", maintain_order="left")
        if match["native"].null_count():
            raise ValueError("shared candidate fingerprints cannot address every held drawing")
        native_row = np.load(native / "fp_row.npy", mmap_mode="r")[match["native"].to_numpy()]
        draw_id, first = np.unique(raw, return_index=True)
        if not np.array_equal(draw_id, np.arange(len(drawings))) or not np.array_equal(native_row[first][raw], native_row):
            raise ValueError("a repeated drawing addresses conflicting shared native fingerprints")
        idx = np.load(native / "idx.npy", mmap_mode="r")
        off = np.load(native / "fp_off.npy", mmap_mode="r")
        if idx.max() >= FP_DIM:
            raise ValueError("native candidate basis does not match inverse fingerprint support")
        add_csr(packed, 0, native_row[first], idx, off)
        inputs["native_fingerprint_manifest"] = receipt.file_digest(native / "pack.json")
        inputs["native_fingerprint_arrays"] = {f: stamp(native / f) for f in ("idx.npy", "fp_off.npy", "fp_row.npy")}
    else:
        base_cache = fp_cache()
        base = base_cache.rows(drawings, workers=workers)
        idx, _, off = base_cache.arrays()
        add_csr(packed, 0, base, idx, off)
    # The shared DB binary Morgan store uses MSB-first packing. The reader uses LSB-first.
    if name == "clean-z":
        match = rows.select("smiles", "row").filter(pl.col("row") >= 0).unique("smiles")
        merge = mapping.join(match, on="smiles", how="left", validate="1:1", maintain_order="left")
        db_index = merge["row"].fill_null(-1).to_numpy()
        db = np.load(data / "e2s/isomers/fp.npy", mmap_mode="r")
        reversed_byte = np.packbits(np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1),
                                    axis=1, bitorder="little").ravel()
        lo = FP_DIM // 8
        for begin in range(0, len(db_index), 8192):
            ordinals = db_index[begin:begin + 8192]
            present = ordinals >= 0
            packed[begin:begin + len(ordinals), lo:lo + MORGAN_BITS // 8][present] = (
                reversed_byte[db[ordinals[present]].view(np.uint8)])
        missing = np.flatnonzero(db_index < 0)
        small = np.zeros((len(missing), MORGAN_BITS // 8), dtype=np.uint8)
        cache = morgan_cache()
        stored = cache.rows(drawings.gather(missing), workers=workers)
        idx, _, off = cache.arrays()
        add_csr(small, 0, stored, idx, off)
        packed[missing, lo:lo + MORGAN_BITS // 8] = small
    else:
        cache = morgan_cache()
        stored = cache.rows(drawings, workers=workers)
        idx, _, off = cache.arrays()
        add_csr(packed, FP_DIM, stored, idx, off)
    cache = extra_cache()
    stored = cache.rows(drawings, workers=workers)
    idx, _, off = cache.arrays()
    add_csr(packed, FP_DIM + MORGAN_BITS, stored, idx, off)
    packed.flush()
    return raw


@numba.njit(cache=True)
def gather_peaks(src_off, src_mz, src_w, rows, out_off, out_mz, out_w):
    for i in range(len(rows)):
        start, end = src_off[rows[i]], src_off[rows[i] + 1]
        for j in range(end - start):
            out_mz[out_off[i] + j] = src_mz[start + j]
            out_w[out_off[i] + j] = src_w[start + j]


@numba.njit(cache=True)
def bag_arrays(scan_counts, formulas, offsets, mz, weight, alt, annotated, adduct, ce, precursor,
               limit=96):
    bag_ids = np.empty(len(scan_counts), np.int64)
    total = 0
    for n in scan_counts:
        total += max(1, (n + 2) // 3)
    shape = (total, limit)
    peaks = np.zeros(shape, np.float32)
    abundance = np.zeros(shape, np.float32)
    valid = np.zeros(shape, np.uint8)
    fragment = np.zeros((*shape, formulas.shape[1]), np.uint8)
    precursors = np.zeros(shape, np.float32)
    energies = np.zeros(shape, np.float32)
    adducts = np.full(shape, -1, np.int16)
    bag_formula = np.zeros((total, formulas.shape[1]), np.int16)
    bag = 0
    start = 0
    for group, n in enumerate(scan_counts):
        bag_ids[group] = bag
        for lo in range(start, start + max(1, n), 3):
            scan_n = min(3, start + n - lo)
            for k in range(scan_n):
                s = lo + k
                quota = 64 if k == 0 and scan_n < 3 else 32
                pos = k * 32 if scan_n == 3 else k * 64
                begin, end = offsets[s], offsets[s + 1]
                stronger = np.argsort(-weight[begin:end], kind="mergesort")
                for j in range(min(quota, end - begin)):
                    p = begin + stronger[j]
                    t = pos + j
                    peaks[bag, t] = mz[p]
                    abundance[bag, t] = weight[p]
                    precursors[bag, t] = precursor[s]
                    energies[bag, t] = ce[s]
                    adducts[bag, t] = adduct[s]
                    fragment[bag, t] = alt[p]
                    valid[bag, t] = 1 + (annotated[p] > 0)
            bag_formula[bag] = formulas[group]
            bag += 1
        start += n
    return (bag_ids, bag_formula, peaks, precursors, abundance, energies, adducts, fragment, valid)


EVIDENCE_KEYS = ("block_start", "formula", "mz", "precursor", "weight", "ce", "adduct", "fragment", "flags")


def stored_peaks(rows: np.ndarray, sources: list[tuple[Path, pl.DataFrame]]) -> tuple[np.ndarray, ...]:
    """Gather previously annotated physical rows into acquisition-block order."""
    locator = pl.DataFrame({"spec_row": rows}).with_row_index("position")
    lengths = np.zeros(len(rows), dtype=np.int64)
    seen = np.zeros(len(rows), dtype=bool)
    pieces = []
    for path, index in sources:
        matched = locator.join(index.cast({"spec_row": pl.Int64}), on="spec_row", validate="m:1")
        position = matched["position"].to_numpy()
        if seen[position].any():
            raise ValueError("an internal scan is present in both annotation archives")
        seen[position] = True
        offsets = np.load(path / "peak_off.npy", mmap_mode="r")
        ordinal = matched["pack_row"].to_numpy()
        counts = offsets[ordinal + 1] - offsets[ordinal]
        lengths[position] = counts
        pieces.append((path, position, offsets[ordinal], counts))
    if not seen.all():
        raise ValueError("an internal acquisition lacks its signed annotation")
    off = np.r_[0, np.cumsum(lengths)]
    mz, weight = np.zeros(off[-1]), np.zeros(off[-1], np.float32)
    fragment = np.zeros((off[-1], len(ELEMENTS)), np.uint8)
    annotated = np.zeros(off[-1], np.uint8)
    for path, position, start, counts in pieces:
        relative = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        incoming = np.repeat(start, counts) + relative
        outgoing = np.repeat(off[position], counts) + relative
        mz[outgoing] = np.load(path / "p_mz.npy", mmap_mode="r")[incoming]
        weight[outgoing] = np.load(path / "p_w.npy", mmap_mode="r")[incoming]
        fragment[outgoing] = np.load(path / "p_alt.npy", mmap_mode="r")[incoming, 0]
        annotated[outgoing] = np.load(path / "p_n.npy", mmap_mode="r")[incoming]
    return off, mz, weight, fragment, annotated


def bags(store: SpectrumStore, model_adducts: list[str], groups: pl.DataFrame, out: Path, workers: int,
         stored: list[tuple[Path, pl.DataFrame]] | None = None, scramble_mass: bool = False) -> dict:
    group_formulas = formula_counts(groups["formula"].to_list())
    counts = groups["spectra"].list.len().to_numpy()
    rows = groups["spectra"].explode().drop_nulls().to_numpy().astype(np.int64)
    n_bags = sum(max(1, (int(n) + 2) // 3) for n in counts)
    if not len(rows) or rows.min() < 0 or rows.max() >= len(store):
        raise ValueError("held query acquisitions do not address the signed spectrum store")
    ads = store.adduct_id[rows]
    known = ads >= 0
    if stored is not None:
        off, mz, wt, first, annotated = stored_peaks(rows, stored)
    else:
        distinct, inverse = np.unique(rows, return_inverse=True)
        physical_off = peak_offsets(store, distinct, PEAKS)
        raw_mz, raw_w = kept_peaks(store, distinct, physical_off, PEAKS)
        off = np.concatenate(([0], np.cumsum(np.diff(physical_off)[inverse])))
        mz, wt = np.zeros(off[-1]), np.zeros(off[-1], np.float32)
        gather_peaks(physical_off, raw_mz, raw_w, inverse, off, mz, wt)
        if scramble_mass:
            precursor = np.repeat(store.precursor_mz[rows], np.diff(off))
            cell = np.floor(mz / 25) * 25
            low = np.where(mz > precursor, np.maximum(cell, precursor), cell)
            high = np.where(mz > precursor, cell + 25, np.minimum(cell + 25, precursor))
            mz = low + np.random.default_rng(20261124).random(len(mz)) * (high - low)
        precursor_formulas = group_formulas.repeat(counts.astype(np.int64), axis=0)
        charge = store.adducts.charge[np.maximum(ads, 0)]
        allowed = known & (np.abs(charge) == 1) & (precursor_formulas.max(1) <= 255)
        match_formula = np.where(allowed[:, None], precursor_formulas, 0)
        deltas = adduct_deltas(store.adducts)[np.maximum(ads, 0)]
        alt = np.zeros((len(mz), ALTS, group_formulas.shape[1]), np.uint8)
        err = np.zeros((len(mz), ALTS), np.int16)
        kind = np.zeros((len(mz), ALTS), np.uint8)
        annotated = np.zeros(len(mz), np.uint8)
        numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
        annotate_spectra_iso(match_formula, deltas, mz, off, alt, err, kind, annotated)
        usable = np.repeat(allowed, np.diff(off))
        annotated[~usable] = 0
        first = alt[:, 0]
        first[~usable] = 0
    vocabulary = {a: i for i, a in enumerate(model_adducts)}
    ids = np.array([vocabulary.get(a, -1) for a in store.adducts.names], np.int16)
    ce = store.ce[rows]
    finite = np.isfinite(ce)
    energy = (np.where(finite, ce, 0).sum(1) / finite.sum(1).clip(1)).astype(np.float32)
    arrays = bag_arrays(counts, group_formulas, off, mz, wt, first, annotated, np.where(known, ids[ads], -1),
                        energy, store.precursor_mz[rows])
    for field, array in zip(EVIDENCE_KEYS, arrays, strict=True):
        if field in ("ce", "weight"):
            array = array.astype(np.float16)
        np.save(out / f"{field}.npy", array, allow_pickle=False)
    return {"hypotheses": len(groups), "blocks": n_bags, "scan_hypotheses": len(rows),
            "distinct_scans": int(np.unique(rows).size), "annotation_on_intensity": float(wt[annotated > 0].sum() / wt.sum())}


def build(data: Path, name: str, population: Path, out: Path, workers: int) -> dict:
    protocol = json.loads((population / "population.json").read_text())
    manifest = checked(data / GUARD / "manifest.json", protocol["guard"])
    guard = json.loads(manifest.read_text())
    files = {"population": receipt.file_digest(population / "population.json"), "guard": protocol["guard"]}
    stored = None
    if name == "selection":
        keys = pl.read_parquet(checked(data / KEY_ARCHIVE, guard["inputs"][KEY_ARCHIVE]))
        selection = np.load(checked(data / GUARD / "selection-scans.npy", guard["outputs"]["selection-scans.npy"]))
        archived = pl.read_parquet(checked(population / "selection.parquet", protocol["outputs"]["selection.parquet"]))
        supplement = population.parent / "internal-selection"
        sel = json.loads((supplement / "selection.json").read_text())
        if sel["population"] != files["population"] or sel["guard"] != protocol["guard"]:
            raise ValueError("the calibration supplement binds another population")
        added = np.load(checked(supplement / "spec_row.npy", sel["outputs"]["spec_row.npy"]))
        for field in ("peak_off", "p_mz", "p_w", "p_alt", "p_n"):
            if stamp(data / ANNOTATED / f"{field}.npy") != protocol["writer_pack"]["arrays"][field]:
                raise ValueError(f"archived calibration annotation field changed: {field}")
            checked(supplement / f"{field}.npy", sel["outputs"][f"{field}.npy"])
        stored = [(data / ANNOTATED, archived.select("spec_row", "pack_row")),
                  (supplement, pl.DataFrame({"spec_row": added}).with_row_index("pack_row"))]
        eligible = np.union1d(archived["spec_row"].to_numpy(), added)
        if not np.isin(eligible, selection).all() or len(eligible) != len(archived) + len(added):
            raise ValueError("the calibration acquisitions are not the signed internal partition")
        store_path = data / "corpus/spectra_store"
        selected = SpectrumStore(store_path)
        q = (pl.DataFrame({"mol_id": selected.mol_id[eligible], "spec_row": eligible})
             .group_by("mol_id").agg(pl.col("spec_row").sort().alias("spectra"))
             .join(keys.select("mol_id", "smiles", "formula", "metric_key"), on="mol_id", validate="1:1")
             .sort("metric_key", "mol_id").group_by("metric_key", maintain_order=True).first().with_row_index("qid"))
        files["calibration_supplement"] = receipt.file_digest(supplement / "selection.json")
        queries = q.select("qid", "spectra")
        rows = q.select("qid", "formula", "smiles", mkey="metric_key").with_columns(is_true=pl.lit(True), ik14=pl.col("mkey"))
    else:
        queries, rows, store_path = signed_roster(data, name, workers, files)
    print(f"{name}: {len(queries):,} queries, {len(rows):,} physical candidate rows", flush=True)
    if rows["formula"].null_count() or rows["smiles"].null_count() or rows.select(KEY).is_duplicated().any():
        raise ValueError("the frozen roster has null hypotheses, null structures, or duplicate physical candidates")
    bits = eval_fingerprints(data, name, rows, out, workers, files)
    hypotheses = rows.select("qid", "formula").unique().sort("qid", "formula").with_row_index("hyp")
    rows = rows.with_columns(bit_row=pl.Series(bits))
    indexed = rows.join(hypotheses, on=["qid", "formula"], validate="m:1", maintain_order="left")
    indexed.select(*KEY, "formula", "mkey", "is_true", "bit_row", "hyp").write_parquet(out / "rows.parquet")
    store = SpectrumStore(store_path)
    model_adducts = (data / "corpus/spectra_store/adducts.txt").read_text().split("\n")
    files["physical_acquisitions"] = spectrum_inputs(store_path)
    files["acquisition_meta"] = receipt.file_digest(store_path / "meta.parquet")
    files["acquisition_ce"] = receipt.file_digest(store_path / "ce.npy")
    grids = {"right": queries}
    if name == "np500":
        perm = data / NP500 / "queries_perm.parquet"
        grids["perm"] = read_queries(perm).select("qid", "spectra").cast({"qid": pl.UInt32})
        files["permutation"] = receipt.file_digest(perm)
    results = {}
    for arm, grid in grids.items():
        branch = out / arm
        branch.mkdir()
        own = hypotheses.join(grid, on="qid", validate="m:1", how="left", maintain_order="left")
        if own["spectra"].null_count():
            raise ValueError("a scored formula has no corresponding physical query")
        results[arm] = bags(store, model_adducts, own, branch, workers, stored)
    print(f"{name}: {results}", flush=True)
    return {"format": 1, "name": name, "rows": len(indexed), "drawings": int(bits.max()) + 1,
            "controls": results, "inputs": files,
            "outputs": {str(p.relative_to(out)): receipt.file_digest(p) for p in out.rglob("*") if p.is_file()},
            "sources": receipt.source_digests()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--population", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panels", nargs="+", choices=PANELS, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for panel in args.panels:
        destination = args.out / panel
        if destination.exists():
            raise FileExistsError(destination)
        with TemporaryDirectory(dir=args.out, prefix=f".{panel}-") as scratch:
            stage = Path(scratch) / "pack"
            stage.mkdir()
            with usage.Scope() as scope:
                report = build(args.data.resolve(), panel, args.population, stage, grant())
            report["usage"] = scope.report()
            receipt.write(stage / "pack.json", report)
            stage.rename(destination)
        print(json.dumps({k: v for k, v in report.items() if k not in ("sources", "inputs", "outputs")}), flush=True)


if __name__ == "__main__":
    main()
