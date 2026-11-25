"""Restore all independently eligible kinetic fit acquisitions under the current joint copy guard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.kpack import rows_id
from casmi.forward.refit import physical_rows, require_reference_prefix, signed
from casmi.omni.startup import file_identity
from scripts.iso_rag import c1_census as census
from scripts.omni_np import fitrows
from scripts.omni_np.reclose import RAG
from scripts.omni_np.reclose_v3 import registered_copy_components
from scripts.simdata.prepare import H1, key_union

FIT_DIR = Path("tmp/omni_np_v3_20261125/fit")
KMINE = Path("e2s/kmine2")
V4_SCOPE = "omni-np-v4-corpus"


def keys_scope(data: Path, guard: Path, reserve_path: Path) -> tuple[pl.Series, dict]:
    base = census.read(guard / "manifest.json")
    outer_path = census.output(guard, base, "outer-keys.parquet")
    outer = pl.read_parquet(outer_path)["metric_key"]
    raw_h1 = signed(data / H1, base["inputs"][str(H1)])
    h1 = pl.read_parquet(raw_h1, columns=["key", "strict_family"])
    source_keys = h1["key"].unique()
    family_keys = h1["strict_family"].drop_nulls().unique()
    reserve = pl.read_parquet(reserve_path)["metric_key"]
    if (len(source_keys) != base["panels"]["h1"]["metric_keys"]
            or source_keys.null_count() or (source_keys.str.len_bytes() != 14).any()
            or (family_keys.str.len_bytes() != 14).any()
            or reserve.null_count() or (reserve.str.len_bytes() != 14).any()
            or reserve.n_unique() != len(reserve)):
        raise ValueError("the complete H1 or reserve identity scope differs from its signed holdout")
    h1_keys = key_union(source_keys, family_keys)
    additional = h1_keys.filter(~h1_keys.is_in(outer.implode()))
    return key_union(h1_keys, reserve), {
        "h1_key_union": len(h1_keys), "h1_source_keys": len(source_keys), "h1_family_keys": len(family_keys),
        "h1_rows_without_family": h1["strict_family"].null_count(),
        "h1_added_keys": additional.to_list(), "reserve_keys": len(reserve),
    }


def copy_scope(data: Path, guard: Path, previous: Path) -> tuple:
    final = census.read(previous)
    proof_path = signed(previous.with_name("copy-closure.json"), final["new_acquisition_components"])
    proof = census.read(proof_path)
    old_veto = signed(previous.with_name("blocked-copy-scans.npy"), proof["blocked"])
    old_components = signed(previous.with_name("copy-components.npz"), proof["components"])
    library_roots, full, active, reserve, reserve_source, paths = registered_copy_components(data)
    prior_graph = {Path(path).resolve(): stamp for path, stamp in proof["inputs"].items()}
    if any(prior_graph.get(path.resolve()) != receipt.file_digest(path) for path in paths):
        raise ValueError("the latest copy witnesses differ from the signed V3 graph")
    root = data / RAG
    selection = root / "selection/manifest.json"
    reserve_keys = census.output(selection.parent, census.read(selection), "reserved-keys.parquet")
    fit_input = root / "fit-input/input.json"
    held_path = census.output(fit_input.parent, census.read(fit_input), "held-copy-witnesses.parquet")
    held_witness = pl.read_parquet(held_path, columns=["fit_row"])
    library_meta = data / census.LIBRARY / "meta.parquet"
    library = pl.read_parquet(library_meta, columns=["spec_id", "mol_id", "lib_id"])
    graph_meta = census.read(data / census.ANALOG)["guard"]["mirrors"]
    base = census.read(guard / "manifest.json")
    expected = base["outer_mirrors"]
    if (any(graph_meta[k] != expected[k] for k in ("n_min", "arrays", "serving_meta"))
            or Path(graph_meta["generation"]).resolve() != Path(expected["generation"]).resolve()
            or census.read(selection)["inputs"]["guard"] != receipt.file_digest(guard / "manifest.json")
            or len(library_roots) != len(library)):
        raise ValueError("V4 copy roots do not extend the signed base mirror generation")
    sources = {
        "w1_full_source": np.unique(full["spectrum"].to_numpy()),
        "reserve": np.union1d(reserve, reserve_source),
        "prior_registered_held": np.union1d(np.load(old_veto, allow_pickle=False), held_witness["fit_row"].to_numpy()),
    }
    for label, scans in sources.items():
        physical_rows(scans, len(library), label)
    active = np.unique(active["spectrum"].to_numpy())
    if not np.isin(active, sources["w1_full_source"]).all():
        raise ValueError("full W1 source acquisitions omit an active scan")
    paths.extend((previous, proof_path, old_veto, old_components, reserve_keys, held_path))
    return library_roots, library, sources, paths, reserve_keys, old_components


def layout(data: Path, members: pl.DataFrame, fit: np.ndarray, library_ids: np.ndarray) -> tuple[dict, list[Path]]:
    kgroups = data / fitrows.GROUPS
    kmine = data / KMINE
    packed, spectra = kgroups / "packed", kgroups / "spectra"
    packed_ledger = packed / "packed.json"
    layout_base = census.read(packed_ledger)
    layout_mine = census.read(kmine / "store.json")
    ordering = np.load(kmine / "order.npy", mmap_mode="r", allow_pickle=False)
    n_base = layout_base["molecules"]
    if (layout_mine["base_records"] != n_base or layout_mine["records"] != len(ordering)
            or not np.array_equal(ordering[:n_base], np.arange(n_base))
            or layout_mine["rows_id"] != rows_id(kmine / "packed")
            or not np.all(members.select("row", "list_row").to_numpy() < n_base)
            or not np.all(members.select("row", "list_row").to_numpy() >= 0)
            or (kmine / "spectra").resolve() != spectra.resolve()):
        raise ValueError("kgroups rows are not an identical prefix of the mined graph layout")
    kept = np.load(spectra / "kept.npy", mmap_mode="r", allow_pickle=False)
    lib = np.load(spectra / "lib_id.npy", mmap_mode="r", allow_pickle=False)
    if not kept[fit].all() or not np.array_equal(lib[fit], library_ids[fit]):
        raise ValueError("a retained scan's native packed acquisition or library ID differs")
    return {
        "base_records": n_base,
        "kgroups": str(kgroups.resolve()),
        "pack": str(packed.resolve()),
        "spectra": str(spectra.resolve()),
        "spectrum_files": {p.name: file_identity(p) for p in sorted(spectra.iterdir()) if p.is_file()},
        "packed_files": {p.name: file_identity(p) for p in sorted(packed.iterdir()) if p.is_file()},
        "kmine_packed": str((kmine / "packed").resolve()),
        "kmine_rows_id": layout_mine["rows_id"],
        "kmine_prefix_identity": True,
    }, [packed_ledger, kmine / "order.npy", kmine / "store.json", kmine / "packed/packed.json",
        spectra / "kept.npy", spectra / "lib_id.npy"]


def build(data: Path, guard: Path, previous: Path, stage: Path) -> dict:
    roots, library, sources, paths, reserved_keys, old_components = copy_scope(data, guard, previous)
    extra_keys, identities = keys_scope(data, guard, reserved_keys)

    def close_copies(_: Path, meta: pl.DataFrame, held: np.ndarray, _base: dict,
                     copy_library: pl.DataFrame = library) -> tuple[np.ndarray, dict]:
        require_reference_prefix(meta, copy_library)
        owners = held[meta["mol_id"].to_numpy()]
        origins = sources | {"held_owner": np.flatnonzero(owners)}
        corpus_roots = roots[:len(meta)]
        blocked = np.zeros(len(meta), dtype=bool)
        role_summary = {}
        for name, scans in origins.items():
            held_roots = np.unique(roots[scans])
            hit = np.isin(corpus_roots, held_roots)
            role_summary[name] = {"physical_origins": len(scans), "components": len(held_roots),
                                  "blocked_corpus_scans": int(hit.sum())}
            blocked |= hit
        if not blocked[owners].all():
            raise ValueError("one of the final held owners escaped the current connected copy graph")
        np.save(stage / "blocked-copy-scans.npy", np.flatnonzero(blocked), allow_pickle=False)
        return blocked, {"roles": role_summary, "blocked_corpus_scans": int(blocked.sum()),
                         "physical_library_rows": len(copy_library), "n_min": 1}

    result = fitrows.projection(data, guard, stage, None, extra_keys=extra_keys, close_copies=close_copies)
    members = pl.read_parquet(stage / "members.parquet")
    raw = pl.read_parquet(data / fitrows.SCAN_META, columns=["mol_id", "lib", "lib_id"])
    if not raw.select("mol_id", "lib_id").equals(library.head(len(raw)).select("mol_id", "lib_id")):
        raise ValueError("physical corpus library codes differ from the copy library")
    del close_copies, library
    retained, positions = fitrows.scan_rows(members, raw)
    structure_inputs, layout_inputs = layout(data, members, retained, raw["lib_id"].to_numpy())
    veto = np.load(stage / "blocked-copy-scans.npy", allow_pickle=False)
    if np.any(np.isin(retained, veto)):
        raise ValueError("the final publication contains a reserved copy component")
    np.savez(stage / "copy-components.npz", scan=retained, root=roots[retained])
    blocked = pl.read_parquet(stage / "blocked-keys.parquet")["metric_key"]
    if not extra_keys.is_in(blocked.implode()).all():
        raise ValueError("the H1 and reserve structural embargo was not applied")
    with np.load(old_components, allow_pickle=False) as prior:
        old = prior["scan"]
    lost = np.setdiff1d(old, retained)
    if not np.isin(lost, veto).all():
        raise ValueError("V4 removed V3 positives outside the expanded copy embargo")
    restored = np.setdiff1d(retained, old)
    is_e180 = (raw["lib"] == fitrows.E180_LIB).to_numpy()
    e180_code = raw["lib_id"].to_numpy()[is_e180]
    if np.unique(e180_code).size != 1:
        raise ValueError("the physical Enveda source has multiple library codes")
    pure_owner = members["e180"].to_numpy()[positions]
    mixed = is_e180[retained] != pure_owner
    donor_scans, donor_positions = retained[~mixed], positions[~mixed]
    donor_counts = np.bincount(donor_positions, minlength=len(members))
    donor = members.with_columns(fitrows.spectrum_lists(donor_scans, donor_counts))
    checked_scans, checked_positions = fitrows.scan_rows(donor, raw)
    if (not np.array_equal(checked_scans, donor_scans)
            or not np.array_equal(is_e180[checked_scans], donor["e180"].to_numpy()[checked_positions])):
        raise ValueError("the native donor projection changed any independent source-pure acquisitions")
    donor.write_parquet(stage / "donor-members.parquet")
    synthetic = int(is_e180[retained].sum())
    added_synthetic = int(is_e180[restored].sum())
    result["scope"] = V4_SCOPE
    result["layout"] = structure_inputs
    result["report"] |= {
        "identity_additions": identities,
        "physical_source": {"e180_scans": synthetic, "public_scans": len(retained) - synthetic,
                            "e180_lib_id": int(e180_code[0]),
                            "mixed_owner_e180_scans": int((is_e180[retained] & ~pure_owner).sum())},
        "donor_projection": {"retained_scans": len(donor_scans), "retained_owners": len(np.unique(donor_positions)),
                             "removed_mixed_source_scans": int(mixed.sum()),
                             "mixed_source_owners": len(np.unique(positions[mixed])),
                             "e180_scans": int(is_e180[donor_scans].sum())},
        "against_v3": {"previous_scans": len(old), "lost_only_to_expanded_copy_embargo": len(lost),
                       "new_scans": len(restored), "new_e180": added_synthetic, "new_public": len(restored) - added_synthetic},
    }
    result["inputs"].update({str(p): receipt.file_digest(p) for p in [*paths, *layout_inputs]})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--guard", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=Path("data") / FIT_DIR / "manifest.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent, prefix=".v4-corpus-") as temporary:
        stage = Path(temporary) / args.out.name
        stage.mkdir()
        with usage.Scope() as scope:
            result = build(args.data, args.guard, args.previous, stage)
            result["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(stage.iterdir())}
        receipt.write(stage / "manifest.json", result | {"usage": scope.report()})
        stage.rename(args.out)
    print(json.dumps({name: result["report"][name] for name in ("fit_scans", "fit_owners", "physical_source",
                                                               "donor_projection", "against_v3", "overlap")}), flush=True)


if __name__ == "__main__":
    main()
