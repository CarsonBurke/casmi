"""Project the compact three-cut pilot into the signed H1 and NP500 reads."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import disk, receipt
from casmi.compile_cache import grant
from casmi.e2s import gpumatch
from casmi.e2s.kpack import PackedSpectra, PackedStore, append_store, rows_id
from casmi.e2s.ktrain import keys_of
from casmi.forward import kinetics
from casmi.forward.isotopes import ISOTOPES
from casmi.isoformer.fp_sidecar import FpSidecar
from casmi.molstore import record_digest
from casmi.omni.evaluate import COUNT_HITS, check_counted, count_basis, load_table, read_cells
from scripts.iso_rag import h1_edge_physics as geometry
from scripts.iso_rag.c1_census import checked, read
from scripts.omni_np.heavy_support import PANELS

WIDE = Path("tmp/iso_rag_20261125/wide-donors")
FP = Path("tmp/gemini_20261125/fp_sidecars")


def batches(keys, store, spectra, adducts):
    draws = geometry.Drawings(store)
    chemistry = kinetics.adduct_tables(tuple(adducts))
    carrier, has_carrier = (torch.from_numpy(chemistry[k]) for k in ("carrier", "has_carrier"))
    isotopes = torch.as_tensor(ISOTOPES, dtype=torch.float64)
    result = np.empty(len(keys), np.int64)
    widest = 0
    for start in range(0, len(keys), geometry.BATCH):
        part = keys[start:start + geometry.BATCH]
        rows, ids = part >> 32, part & 0xFFFFFFFF
        scans = [{"row": int(row), "spectrum": int(s), "mz": spectra.mz[spectra.off[s]:spectra.off[s + 1]]}
                 for row, s in zip(rows, ids, strict=True)]
        raw, _, peak_spec = geometry.whole_batch(scans, draws, spectra)
        geom = kinetics.isotope_rows(raw, carrier, has_carrier, isotopes)
        edges, width, trimmed = gpumatch.peak_edges(raw | geometry.with_sentinel(geom, len(part)))
        if int(trimmed) or int(width) > COUNT_HITS:
            raise ValueError(f"changed edge geometry exceeds the existing hit cap ({int(width)}, {int(trimmed)} trimmed)")
        result[start:start + len(part)] = np.bincount(peak_spec, weights=edges[:-1].numpy(), minlength=len(part))
        widest = max(widest, int(width))
    return result, widest


def remap(frame, replacements):
    old, new = replacements["original"], replacements["replacement"]
    return frame.with_columns(pl.col("row").replace_strict(old, new, default=pl.col("row"),
                                                            return_dtype=frame.schema["row"]))


def table_keys(frame, queries):
    cells = read_cells(frame, queries)
    sizes = np.diff(cells.spec_off)
    q = cells.query
    inst = np.repeat(np.arange(len(q)), sizes[q])
    start = np.repeat(np.cumsum(sizes[q]) - sizes[q], sizes[q])
    slot = cells.spec_off[q[inst]] + np.arange(len(inst)) - start
    return np.unique(keys_of(cells.row[inst], cells.spec[slot]))


def make_fp(source, out, replacements, scored, n_old, n_new):
    original = read(source / "manifest.json")
    for name, digest in original["outputs"].items():
        checked(source / name, digest)
    before = FpSidecar(source)
    if before.n_packed_mols != n_old:
        raise ValueError(f"{source}: fingerprint map addresses a different baseline store")
    local = np.full(n_new, -1, np.int32)
    local[:n_old] = before.row_to_local
    old, new = (replacements[c].to_numpy() for c in ("original", "replacement"))
    local[new] = local[old]
    if np.any(local[scored] < 0):
        raise ValueError("FP sidecar is missing a scorable signed candidate")
    out.mkdir()
    for name in ("fp_off.npy", "fp_idx.npy", "fp_val.npy"):
        (out / name).symlink_to((source / name).resolve())
    np.save(out / "row_to_local.npy", local)
    outputs = original["outputs"] | {"row_to_local.npy": receipt.file_digest(out / "row_to_local.npy")}
    receipt.write(out / "manifest.json", original | {"n_packed_mols": n_new, "outputs": outputs,
                  "aliases": int((local[new] >= 0).sum()), "baseline": receipt.file_digest(source / "manifest.json")})
    after = FpSidecar(out)
    if not all(np.array_equal(x, y) for x, y in zip(before.gather(old), after.gather(new), strict=True)):
        raise ValueError("geometry-only remap changed molecule fingerprints")


def build_panel(data, pilot, panel, witness, out):
    point = f"{panel}-k128"
    wide = data / WIDE / f"{point}-input"
    table = wide / "read-table"
    base = data / PANELS[panel][0]
    source = (base / "packed").resolve()
    if any(p.is_symlink() for p in source.glob("*.npy")):
        raise ValueError("packed source has linked arrays that cannot safely be appended")
    for filename in ("table.parquet", "queries.parquet", "edges.npz"):
        if (table / filename).resolve() != (base / filename).resolve():
            raise ValueError(f"{point}: the wide reader uses different {filename}")
    signed = read(wide / "input.json")
    bags_path, cands_path = (checked(wide / signed["tables"][k]["path"], signed["tables"][k]["digest"])
                             for k in ("bags", "candidates"))
    pdir = pilot / panel
    for name, digest in witness["outputs"].items():
        checked(pdir / name, digest)
    checked(source / "packed.json", witness["input_store_header"])
    projection = pl.read_parquet(pdir / "rows.parquet").sort("original")
    stock = PackedStore(source)
    variant = PackedStore(pdir / "packed")
    for old, new, source_hash, variant_hash in projection.select(
        "original", "packed_row", "original_digest", "packed_digest"
    ).iter_rows():
        if record_digest(stock.record(old)) != source_hash or record_digest(variant.record(new)) != variant_hash:
            raise ValueError("packed route record differs from the signed pilot")
    out.mkdir()
    tdir, bags = out / "read-table", out / "bags"
    tdir.mkdir()
    bags.mkdir()
    packed = tdir / "packed"
    disk.clone(source, packed)
    for p in packed.glob("*.npy"):
        if p.is_symlink() or p.samefile(source / p.name):
            raise ValueError(f"{p}: reflink must own its own destination inode")
    rows = append_store(packed, variant, projection["packed_row"].to_numpy(), threads=min(2, grant()))
    expected = np.arange(len(stock), len(stock) + len(projection))
    if not np.array_equal(rows, expected):
        raise ValueError("variant was not appended at fresh physical packed rows")
    replaced = projection.with_columns(replacement=pl.Series(rows))
    replaced.write_parquet(out / "row-map.parquet")
    mapping = receipt.file_digest(out / "row-map.parquet")
    packed_info = read(packed / "packed.json")
    receipt.write(packed / "packed.json", packed_info | {"rows_id": mapping["sha256"]})

    original = pl.read_parquet(base / "table.parquet")
    staged = remap(original, replaced)
    staged.write_parquet(tdir / "table.parquet")
    for name in ("queries.parquet", "spectra"):
        (tdir / name).symlink_to((base / name).resolve())
    (bags / "bags.parquet").symlink_to(bags_path.resolve())
    candidates = remap(pl.read_parquet(cands_path), replaced)
    candidates.write_parquet(bags / "lists_s3.parquet")
    build = read(table / "build.json")
    build.pop("iso_rag_native_binding", None)  # The original library signature names the unmodified packed rows.
    build |= {"rows_id": rows_id(packed), "compact_overlay": mapping,
              "baseline_build": receipt.file_digest(table / "build.json"),
              "table": receipt.file_digest(tdir / "table.parquet"), "scorer_bags": receipt.file_digest(bags_path),
              "scorer_candidates": receipt.file_digest(bags / "lists_s3.parquet")}
    receipt.write(tdir / "build.json", build)

    baseline_count = read(base / "count.json")
    adducts = tuple(baseline_count["basis"]["adducts"])
    if baseline_count["basis"] != count_basis(base, adducts):
        raise ValueError("baseline counts are from a different geometry")
    spectra = PackedSpectra.load(base / "spectra")
    with np.load(base / "edges.npz", allow_pickle=False) as archive:
        old_keys, old_edges = archive["keys"], archive["edges"]
        if int(archive["hits"]) != COUNT_HITS or len(old_keys) != baseline_count["instances"]:
            raise ValueError("baseline edge table differs from its signed count")
        old_rows = old_keys >> 32
        active = np.isin(old_rows, replaced["original"].to_numpy())
        chosen = old_keys[active]
        actual_before, _ = batches(chosen, source, spectra, adducts)
        if not np.array_equal(actual_before, old_edges[active]):
            raise ValueError("baseline CPU mirror disagrees with the signed physical edges")
        new_row = rows[np.searchsorted(replaced["original"].to_numpy(), old_rows[active])]
        new_keys = keys_of(new_row, chosen & 0xFFFFFFFF)
        counts, width = batches(new_keys, packed, spectra, adducts)
        all_keys = np.r_[old_keys[~active], new_keys]
        all_edges = np.r_[old_edges[~active], counts]
        max_width = max(int(archive["widest"]), width)
    if np.any(all_keys[1:] <= all_keys[:-1]):
        raise ValueError("the copied and appended edge keys are not ordered and unique")
    np.savez(tdir / "edges.npz", keys=all_keys, edges=all_edges, hits=np.int64(COUNT_HITS), widest=np.int64(max_width))
    receipt.write(tdir / "count.json", {"instances": len(all_keys), "widest": max_width,
                  "baseline": receipt.file_digest(base / "edges.npz"), "recounted": len(new_keys),
                  "basis": count_basis(tdir, adducts)})
    check_counted(tdir, table_keys(staged, pl.read_parquet(tdir / "queries.parquet")))
    loaded = load_table(tdir)
    if isinstance(loaded, pl.DataFrame) or len(loaded[3]) != len(stock) + len(rows):
        raise ValueError("the standard score loader cannot reopen this variant")
    del loaded
    bag_terms = candidates.select(pl.col("bag_id").alias("qid"), "row", "ok")
    bag_spectra = pl.read_parquet(bags_path, columns=["bag_id", "spectra"]).rename({"bag_id": "qid"})
    bag_keys = table_keys(bag_terms, bag_spectra)
    found = np.searchsorted(all_keys, bag_keys)
    if np.any(found >= len(all_keys)) or not np.array_equal(all_keys[found], bag_keys):
        raise ValueError("edge ledger does not cover every signed IsoFormer bag instance")
    scored = candidates.filter("ok")["row"].unique().to_numpy()
    make_fp(data / FP / (point if panel == "h1" else "np500"), out / "fp-sidecar", replaced,
            scored, len(stock), len(stock) + len(rows))
    return {"added_rows": len(rows), "scorer_rows_changed": int(candidates["row"].is_in(rows).sum()),
            "unchanged_edge_keys": len(all_keys) - len(new_keys), "recounted_edge_keys": len(new_keys),
            "max_width": max_width, "scorer_edge_keys": len(bag_keys), "build": receipt.file_digest(tdir / "build.json"),
            "count": receipt.file_digest(tdir / "count.json"), "edges": receipt.file_digest(tdir / "edges.npz"),
            "packed_header": receipt.file_digest(packed / "packed.json"),
            "fp_sidecar": receipt.file_digest(out / "fp-sidecar/manifest.json"),
            "rows": receipt.file_digest(out / "row-map.parquet")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(min(2, grant()))
    witness = read(args.pilot / "manifest.json")
    if witness["format"] != "omni-compact-three-cut-overlay-v1":
        raise ValueError("expected the signed compact fallback pilot")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "publish"
        stage.mkdir()
        panels = {name: build_panel(args.data, args.pilot, name, covered, stage / name)
                  for name, covered in witness["panels"].items()}
        receipt.write(stage / "manifest.json", {"format": "omni-compact-three-cut-held-v1", "panels": panels,
                                               "pilot": receipt.file_digest(args.pilot / "manifest.json"),
                                               "source": receipt.source_digests()})
        stage.rename(args.out)
    print({k: {label: v for label, v in p.items() if isinstance(v, int)} for k, p in panels.items()}, flush=True)


if __name__ == "__main__":
    main()
