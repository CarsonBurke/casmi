"""Build a signed packed overlay with one labile route per lost three-cut formula."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt
from casmi.chem import ELEMENT_MASSES
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedStore, append_records, pack_store
from casmi.molstore import MAX_FRAGMENTS, MolRecord, _columns, record_digest, unique_formulas
from casmi.structure import graph
from scripts.iso_rag.c1_census import checked, read
from scripts.omni_np.heavy_support import I_C, I_H, PANELS, PackedProducts, complete_three_cut


def compact_record(record: MolRecord, atoms: np.ndarray, limit: int = MAX_FRAGMENTS) -> MolRecord:
    """Retain every old route and add a reproducible labile route for each missing formula."""
    if record.status != 1 or np.any(record.frag_cuts > 2):
        raise ValueError("compact restoration requires a native two-cut fallback record")
    if not np.array_equal(graph.clipped(atoms), record.atom_feat) or atoms[:, graph.CHARGE].any():
        raise ValueError("restoration requires the exact neutral graph of the packed record")
    precursor_id = record.frag_formula[record.frag_cuts == 0]
    counts = np.bincount(atoms[:, 0], minlength=len(ELEMENT_MASSES))
    counts[I_H] += atoms[:, graph.HS].sum()
    if len(precursor_id) != 1 or not np.array_equal(record.formulas[precursor_id[0]], counts):
        raise ValueError("the graph's exact hydrogen counts differ from its native precursor")

    lo, hi, cuts, formulas, _ = complete_three_cut(atoms, record.bonds)
    n_orig = len(record.formulas)
    distinct, inverse = unique_formulas(np.concatenate((record.formulas, formulas)))
    native_group = np.zeros(len(distinct), dtype=bool)
    native_group[inverse[:n_orig]] = True
    group = inverse[n_orig:]
    candidate = np.flatnonzero(~native_group[group])
    if len(record.frag_lo) + np.count_nonzero(~native_group) > limit:
        raise ValueError("all restored formulas do not fit under the declared route budget")

    endpoints = atoms[record.bonds, 0]
    single = (record.bond_feat[:, 0] == 1) & (record.bond_feat[:, 2] == 0)
    labile = single & np.any(endpoints != I_C, axis=1)
    candidate_group = group[candidate]
    priority = labile[cuts[candidate]].sum(axis=1)
    # Formula first, most labile boundaries next, then stable native cut enumeration order.
    ranked = candidate[np.lexsort((candidate, -priority, candidate_group))]
    _, first = np.unique(group[ranked], return_index=True)
    chosen = ranked[first]
    restored = formulas[chosen]
    return replace(record, status=0, frag_lo=np.r_[record.frag_lo, lo[chosen]], frag_hi=np.r_[record.frag_hi, hi[chosen]],
                   frag_cuts=np.r_[record.frag_cuts, np.full(len(chosen), 3, dtype=np.int8)],
                   frag_cut_bonds=np.concatenate((record.frag_cut_bonds, cuts[chosen])),
                   frag_formula=np.r_[record.frag_formula, np.arange(n_orig, n_orig + len(chosen), dtype=np.int32)],
                   formulas=np.concatenate((record.formulas, restored)),
                   formula_mass=np.r_[record.formula_mass, restored @ ELEMENT_MASSES])


def build_panel(data, panel, pairs, out):
    source = data / PANELS[panel][0] / "packed"
    stock = PackedStore(source)
    geometry = PackedProducts(source, pairs, require_generation=panel == "h1")
    roles = pl.concat([
        pairs.select(pl.col(row).alias("original"), pl.col(f"{side}status").alias("status"),
                     pl.col(f"{side}new_formulas").alias("new_formulas"))
        for row, side in (("row", "truth_"), ("row_rival", "rival_"))
    ]).unique().filter(status=1).sort("original")
    if roles["original"].is_duplicated().any():
        raise ValueError(f"{panel}: inconsistent audit counts for a repeated drawing")
    records, originals = [], []
    for original, _, expected in roles.iter_rows():
        record = stock.record(original)
        if original in geometry.exact:
            atoms = geometry.exact[original]
        elif original not in geometry.ambiguous:
            atoms = record.atom_feat.copy()
            atoms[:, graph.CHARGE] -= 2
        else:
            raise ValueError(f"{panel}: exact charged or hydrogen geometry unavailable for row {original}")
        restored = compact_record(record, atoms)
        if len(restored.formulas) - len(record.formulas) != expected:
            raise ValueError(f"{panel}: restored formula support differs from signed audit for row {original}")
        originals.append(record_digest(record))
        records.append(restored)

    out.mkdir()
    packed = out / "packed"
    pack_store([], packed, threads=1)
    packed_rows = append_records(packed, [_columns(records)], threads=min(2, grant()))
    restored_store = PackedStore(packed)
    packed_digests = []
    for rec, row in zip(records, packed_rows, strict=True):
        got = restored_store.record(row)
        if (len(rec.frag_lo) != len(got.frag_lo) or not np.array_equal(got.formulas[got.frag_formula],
                                                                     rec.formulas[rec.frag_formula])):
            raise ValueError(f"{panel}: packed route compositions differ from the restored record")
        packed_digests.append(record_digest(got))
    roles.with_columns(packed_row=pl.Series(packed_rows), paths=pl.Series([len(r.frag_lo) for r in records]),
                       original_digest=pl.Series(originals), packed_digest=pl.Series(packed_digests)).write_parquet(
        out / "rows.parquet")
    return {"rows": len(records), "max_paths": max(len(r.frag_lo) for r in records),
            "input_store_header": receipt.file_digest(source / "packed.json"),
            "outputs": {str(p.relative_to(out)): receipt.file_digest(p) for p in sorted(out.rglob("*")) if p.is_file()}}


def run(data, audit, out):
    witness = read(audit / "manifest.json")
    if not witness["complete_three_cut"]:
        raise ValueError("expected the signed complete geometry audit")
    pairs = pl.read_parquet(checked(audit / "pairs.parquet", witness["outputs"]["pairs.parquet"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as tmp:
        pending = Path(tmp) / "publish"
        pending.mkdir()
        panels = {panel: build_panel(data, panel, pairs.filter(panel=panel), pending / panel) for panel in PANELS}
        receipt.write(pending / "manifest.json", {"format": "omni-compact-three-cut-overlay-v1",
                                                 "audit": receipt.file_digest(audit / "manifest.json"), "panels": panels,
                                                 "source": receipt.source_digests()})
        pending.rename(out)
        print({name: {"rows": row["rows"], "max_paths": row["max_paths"]} for name, row in panels.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.audit, args.out)


if __name__ == "__main__":
    main()
