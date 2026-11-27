"""Pack measured same-formula swaps from the admitted Forward-v3.1 positive epoch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.kpack import PackedSpectra, PackedStore, rows_id
from casmi.e2s.ktrain import CostTables
from casmi.forward.resident_data import sealed_stamp
from casmi.isoformer.eval import _pack_read_batches
from casmi.omni import data as odata
from scripts.forward_v3.c3 import checked, read
from scripts.forward_v3.peak_features import PeakFeatureSidecar
from scripts.forward_v3.score import checked_endpoint
from scripts.frontier_autopsy.sources import FORWARD_FIT, FORWARD_RUN, forward_fit
from scripts.omni_np.fitrows import CORPUS_KEYS, SCAN_META
from scripts.path_ion_fit.inputs import EvalInput, _stage_panel
from scripts.path_ion_full.pack import open_epoch

FORMAT = "shared-yield-train-stage-v1"
PANEL = "train-yield"
GROUPS = Path("e2s/kgroups")
DONORS = Path("tmp/omni_np_v4_20261125/joint-donors")
V4 = Path("tmp/omni_np_v4_20261125")
V3 = Path("tmp/omni_np_v3_20261125")
PEAKS = Path("tmp/forward_v3_20261126/fit-peak-features")
POSITIVE_EDGES = Path("runs/e2s/ktrain/kin_counts/kgroups.npz")
CE_MAX = 2.
TILING = {"cands": 2, "max_units": 64, "eval_pairs": 450_000, "max_inst": 256}


def pinned_data(data, relative, manifest, bindings):
    return checked(data / relative, manifest[f"data/{relative}"], bindings)


def fit_inputs(data, bindings):
    fit, proof = forward_fit(data)
    for path in proof:
        checked(path, None, bindings)
    audit_path = data / FORWARD_FIT
    audit = read(checked(audit_path, fit["binding"]["guard"], bindings))
    epoch_path = checked(data.parent / audit["epoch"]["path"] / "manifest.json", audit["epoch"]["manifest"], bindings)
    epoch = open_epoch(epoch_path.parent, expected_corpus=audit["fit_binding"])
    checked(epoch_path.with_name("roster.npy"), audit["epoch"]["roster"], bindings)
    saved, _ = checked_endpoint(data.parent / FORWARD_RUN, audit_path)
    packed = (data / GROUPS / "packed").resolve()
    spectra = (data / GROUPS / "spectra").resolve()
    for folder, name, file_group in ((packed, "pack", "packed_files"), (spectra, "spectra", "spectrum_files")):
        layout = audit["fit_binding"]["layout"]
        if Path(layout[name]).resolve() != folder or any(
            sealed_stamp(folder / file) != stamp for file, stamp in layout[file_group].items()
        ):
            raise ValueError(f"frozen forward physical inputs changed at {folder}")
    sidecar = PeakFeatureSidecar.open(data / PEAKS, spectra)
    if (saved["config"]["epoch_tape"] != epoch.receipt
            or saved["config"]["fit_peak_features"] != sidecar.digest):
        raise ValueError("training swap features or epoch differ from the frozen parent")
    checked(data / PEAKS / "manifest.json", sidecar.digest, bindings)
    return fit, audit, epoch, sidecar


def measured_pairs(data, audit, epoch, spectra, bindings):
    """Recover the public donor context and require exact fit-owner and copy lineage."""
    donor_root = data / DONORS
    policy = read(checked(donor_root / "pairs.json", None, bindings))
    for path, digest in policy["input"].items():
        path = data / Path(path).relative_to("data")
        checked(path, digest, bindings)
    joint_root = data / V4 / "joint"
    joint = read(checked(joint_root / "manifest.json", policy["fit_binding"], bindings))
    if not joint["zero_exposure"] or joint["inputs"]["positive"] != audit["fit_binding"]["corpus"]:
        raise ValueError("the donor context precedes or changes the parent fit source closure")
    lineage = read(checked(joint_root / "copy-closure.json", joint["new_acquisition_components"], bindings))
    if lineage["blocked"] != audit["fit_binding"]["copy_closure"]:
        raise ValueError("guarded donor copy scope differs from the measured fit")
    copies = checked(joint_root / "copy-components.npz", lineage["components"], bindings)
    raw = checked(donor_root / "pairs.npz", policy["policy"], bindings)
    with np.load(raw, allow_pickle=False) as tape:
        strata = tape["stratum"]
        donor = np.flatnonzero(strata < 2)
        owners, scan, strata = tape["owner"][donor], tape["scan"][donor], strata[donor]
    if tuple(np.bincount(strata)) != (898, 60_229) or not (owners[:, 0] < owners[:, 1]).all():
        raise ValueError("the signed public acquisition-pair inventory changed")
    if (scan < 0).any() or scan.max() >= len(spectra.kept) or not spectra.kept[scan].all():
        raise ValueError("a training swap has an unavailable physical scan")
    n_spec = len(spectra.kept)
    rows = np.full(n_spec, -1, dtype=np.int64)
    rows[epoch.roster[:, 1]] = epoch.roster[:, 0]
    drawn = rows[scan]
    if ((drawn < 0).any() or not (drawn < audit["fit_binding"]["layout"]["base_records"]).all()
            or (drawn[:, 0] == drawn[:, 1]).any()):
        raise ValueError("a public paired acquisition is outside the signed positive epoch")
    member_file = checked(joint_root / "groups" / "members.parquet", joint["training"]["members"], bindings)
    true_draw = pl.read_parquet(member_file, columns=["mol_id", "row"])
    by_owner = true_draw.join(pl.DataFrame({"mol_id": np.unique(owners)}).cast({"mol_id": true_draw.schema["mol_id"]}),
                              on="mol_id", how="semi").sort("mol_id")
    at = np.searchsorted(by_owner["mol_id"].to_numpy(), owners)
    if (len(by_owner) != np.unique(owners).size or (at >= len(by_owner)).any()
            or not np.array_equal(by_owner["mol_id"].to_numpy()[at], owners)
            or not np.array_equal(by_owner["row"].to_numpy()[at], drawn)):
        raise ValueError("a positive donor differs from its exact epoch draw")
    raw = pl.read_parquet(pinned_data(data, SCAN_META, audit["inputs"], bindings), columns=["mol_id", "lib"])
    if (len(raw) != n_spec or not np.array_equal(raw["mol_id"].to_numpy()[scan], owners)
            or (raw["lib"] == "enveda-180").to_numpy()[scan].any()):
        raise ValueError("a paired donor scans another owner or a synthetic acquisition")
    identity = pl.read_parquet(pinned_data(data, CORPUS_KEYS, audit["inputs"], bindings),
                               columns=["mol_id", "key", "metric_key", "formula"]).sort("mol_id")
    if not np.array_equal(identity["mol_id"].to_numpy(), np.arange(len(identity))):
        raise ValueError("owner ordinals disagree with the corrected canonical keys")
    target = identity["metric_key"].to_numpy()[owners]
    if (target[:, 0] == target[:, 1]).any() or np.any(np.char.str_len(target.astype(str)) != 14):
        raise ValueError("same-formula swap endpoints require distinct canonical keys")
    formula = identity["formula"].to_numpy()[owners]
    if not (formula[:, 0] == formula[:, 1]).all():
        raise ValueError("same-formula swap includes different corrected formulas")
    for values in (spectra.adduct_id, spectra.charge, spectra.lib_id, spectra.domain_id):
        observed = values[scan]
        if not (observed[:, 0] == observed[:, 1]).all():
            raise ValueError("measured swap endpoints differ in their recorded acquisition context")
    precursor = spectra.precursor_mz[scan]
    if not (np.abs(np.diff(precursor, axis=1)[:, 0]) <= np.maximum(.002, precursor.max(axis=1) * 1.e-5)).all():
        raise ValueError("measured swap endpoints lie outside their recorded precursor tolerance")
    with np.load(copies, allow_pickle=False) as source:
        unordered = source["scan"]
        order = np.argsort(unordered)
        scans = unordered[order]
        positions = np.searchsorted(scans, scan)
        if (positions >= len(scans)).any() or not np.array_equal(scans[positions], scan):
            raise ValueError("a donor has no exact reclosed acquisition copy root")
        roots = source["root"][order[positions]]
    if (roots[:, 0] == roots[:, 1]).any():
        raise ValueError("a paired swap compares two copies of one acquisition")
    return donor, owners, scan, drawn, strata, identity


def edge_archives(data, audit, epoch, bindings):
    positive = checked(data.parent / POSITIVE_EDGES, epoch.source["kinetic_counts"], bindings)
    if epoch.hits != 17 or not audit["fit_binding"]["layout"]["kmine_prefix_identity"]:
        raise ValueError("counted cross geometry is outside the original kgroups drawing prefix")
    layout = audit["fit_binding"]["layout"]
    cross = (
        (V3 / "fit", V3 / "geometry-mode", V3 / "matched-donors-mode"),
        (V4 / "joint-coverage", V4 / "joint-geometry", DONORS),
    )
    archives = [positive]
    for directory, geometry, donor in cross:
        stamp = read(checked(data / directory / "edges.json", None, bindings))
        plan = read(checked(data / geometry / "manifest.json", stamp["plan"], bindings))
        checked(data / donor / "pairs.npz", stamp["donors"], bindings)
        requested_store = Path(layout["kmine_packed"]).resolve()
        if (plan["donors"] != stamp["donors"] or plan["coverage"] != stamp["coverage"]
                or Path(stamp["store"]).resolve() != requested_store
                or stamp["rows_id"] != layout["kmine_rows_id"] or rows_id(requested_store) != stamp["rows_id"]):
            raise ValueError("a saved cross-edge archive no longer binds the measured drawing generation")
        archives.append(checked(data / directory / "edges.npz", stamp["output"], bindings))
    return archives


def measured_edge_counts(archives, requested, hits):
    values = np.full(requested.shape, -1, dtype=np.int64)
    overlaps = []
    for path in archives:
        with np.load(path, allow_pickle=False) as arr:
            keys, edges = arr["keys"], arr["edges"]
            if not len(keys) or (np.diff(keys) <= 0).any() or keys.shape != edges.shape or int(arr["widest"]) > hits:
                raise ValueError(f"invalid sorted count archive or per-column hit capacity: {path}")
            at = np.searchsorted(keys, requested).clip(max=len(keys) - 1)
            found = keys[at] == requested
            known = found & (values >= 0)
            observed = edges[at[found]]
            if (observed < 0).any() or not np.array_equal(edges[at[known]], values[known]):
                raise ValueError(f"counted edge archives disagree on a paired physical instance: {path}")
            values[found] = observed
            overlaps.append({"found": int(found.sum()), "verified_overlap": int(known.sum())})
    return values, overlaps


def admitted(data, audit, epoch, spectra, bindings):
    donor, owners, scan, rows, stratum, identity = measured_pairs(data, audit, epoch, spectra, bindings)
    row_key = rows << 32
    requested = np.column_stack((row_key | scan, row_key | scan[:, ::-1]))
    archive_paths = edge_archives(data, audit, epoch, bindings)
    edge, overlap = measured_edge_counts(archive_paths, requested, epoch.hits)
    complete = (edge >= 0).all(axis=1)
    energies = np.sort(spectra.ce[scan], axis=-1)
    measured = np.isfinite(energies)
    n_energy = measured.sum(axis=-1)
    both = measured[:, 0] & measured[:, 1]
    difference = np.max(np.abs(np.where(both, energies[:, 0], 0) - np.where(both, energies[:, 1], 0)), axis=-1)
    keep = complete & (n_energy[:, 0] == n_energy[:, 1]) & (difference <= CE_MAX)
    if (int(complete.sum()), *np.bincount(stratum[keep])) != (11_845, 685, 8_014):
        raise ValueError("the signed all-four CE-comparable acquisition inventory changed")
    evidence = {"public_pairs": len(donor), "all_four_counted": int(complete.sum()), "energy_max": CE_MAX,
                "energy_unknown": int(np.count_nonzero(n_energy[keep, 0] == 0)),
                "unique_candidate_scan": int(np.unique(requested[keep]).size),
                "cross_counts": dict(zip((str(p) for p in archive_paths), overlap, strict=True))}
    pairs = pl.DataFrame({"quartet_id": np.arange(keep.sum()), "donor_id": donor[keep],
                          "stratum": stratum[keep], "energy_fields": n_energy[keep, 0],
                          "energy_max_difference": difference[keep]})
    pairs = pairs.with_columns(
        *(pl.Series(f"{role}_{key}", values[keep, j])
          for j, role in enumerate(("a", "b"))
          for key, values in (("owner", owners), ("row", rows), ("scan", scan))),
        *(pl.Series(f"edges_{role}", edge[keep, j]) for j, role in enumerate(("aa", "bb", "ab", "ba"))),
    )
    return pairs, identity, evidence


def prepare(data, out):
    data, out = data.resolve(), out.resolve()
    if out.exists():
        raise FileExistsError(out)
    bindings = {}
    fit, audit, epoch, sidecar = fit_inputs(data, bindings)
    packed = (data / GROUPS / "packed").resolve()
    spectra = PackedSpectra.load(data / GROUPS / "spectra")
    pairs, identity, evidence = admitted(data, audit, epoch, spectra, bindings)
    qids = pairs["quartet_id"].to_numpy()
    scan_a, scan_b = (pairs[name].to_numpy() for name in ("a_scan", "b_scan"))
    selected = np.unique(np.r_[scan_a, scan_b])
    if not np.array_equal(np.diff(spectra.off)[selected], np.diff(sidecar.off)[selected]):
        raise ValueError("a packed training acquisition disagrees with the frozen peak features")
    true_owner = pairs.select("a_owner", "b_owner").to_numpy().reshape(-1)
    draw = pairs.select("a_row", "b_row").to_numpy().reshape(-1)
    # Each quartet is one unit's complete cartesian set, with a stable row role ID.
    cs = np.repeat(np.arange(2 * len(qids), dtype=np.int64), 2)
    qs = cs // 2
    ss = np.column_stack((scan_a, scan_b))[qs, np.arange(len(cs)) % 2]
    cells = odata.QueryCells.of_terms(cs, qs, draw[cs], ss)
    store = PackedStore(packed)
    reader = odata.QueryReadSet(PANEL, store, spectra, cells, cands=TILING["cands"])
    quartet = reader.i_cell // 2
    is_a = reader.i_cell % 2 == 0
    a_scan = reader.i_spec == scan_a[quartet]
    if not np.all(a_scan | (reader.i_spec == scan_b[quartet])):
        raise ValueError("the packed quartet cites a different donor scan")
    role = np.where(a_scan, np.where(is_a, 0, 1), np.where(is_a, 3, 2)).astype(np.int64)
    if not np.array_equal(quartet, qs) or not np.array_equal(reader.i_mol, draw[reader.i_cell]):
        raise ValueError("packing broke quartet identity or atomicity")
    if not np.all(np.sort(role.reshape(-1, 4), axis=-1) == np.arange(4)):
        raise ValueError("packing dropped, duplicated, or reassigned a quartet role")
    exact = pairs.select("edges_aa", "edges_ba", "edges_bb", "edges_ab").to_numpy()[quartet, role]
    costs = CostTables(store, spectra, None)
    shapes, bucket = _pack_read_batches(reader, costs, **TILING, edge_counts=exact)
    raw = odata.store_peak_counts(spectra, data / "corpus/spectra_store")
    colls = tuple(odata.QueryReadCollator(store, spectra, shape, raw_peaks=raw) for shape in shapes)
    bags = pl.DataFrame({"bag_id": qids, "qid": qids, "spectra": cells.spec.reshape(-1, 2).tolist()})
    flat_q = np.repeat(qids, 2)
    rows = pl.DataFrame({"bag_id": flat_q, "qid": flat_q, "ik14": identity["key"].gather(true_owner),
                         "row": draw, "key": identity["metric_key"].gather(true_owner),
                         "formula": identity["formula"].gather(true_owner), "rank": np.tile([1, 2], len(qids)),
                         "panel": PANEL}).with_row_index("cell_index")
    source = EvalInput(PANEL, rows, bags, reader, shapes, bucket, colls, exact, epoch.adducts, epoch.hits, bindings)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as scratch:
        temp = Path(scratch)
        _stage_panel(temp / "packed", source, TILING)
        map_path = temp / "instance_map.npy"
        np.save(map_path, np.column_stack((quartet, role)), allow_pickle=False)
        pairs.write_parquet(temp / "quartets.parquet")
        info = read(temp / "packed" / "manifest.json")
        result = {"format": FORMAT, "checkpoint": fit["binding"]["checkpoint"], "epoch": epoch.receipt,
                  "packed": receipt.file_digest(temp / "packed" / "manifest.json"), "peak_sidecar": sidecar.digest,
                  "instance_map": receipt.file_digest(map_path), "quartets": receipt.file_digest(temp / "quartets.parquet"),
                  "inputs": bindings, "code": receipt.file_digest(Path(__file__)), "tiling": TILING,
                  "counts": info["counts"], "measurements": evidence}
        receipt.write(temp / "receipt.json", result)
        temp.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = prepare(args.data, args.out)
    receipt.write(args.out / "receipt.json", result | {"usage": scope.report()})
    print(json.dumps({key: result[key] for key in ("counts", "measurements")}), flush=True)


if __name__ == "__main__":
    main()
