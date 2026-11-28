"""Project graph feasibility and signed same-formula candidate lists for lattice training."""

from __future__ import annotations

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import require_digest
from casmi.e2s.kpack import PackedSpectra, PackedStore, first_fit, first_unique
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.specworld.lattice_reachability import cut_distribution
from scripts.path_ion_fit.inputs import open_staged
from scripts.path_ion_full.audit import open_audit
from scripts.specworld.lattice_batches import (
    LatticeTape,
    MatchCache,
    ScanConditions,
    project_native,
    write_stage,
)
from scripts.specworld.lattice_probe import guarded_probe
from scripts.specworld.lattice_reach_tape import CutCache, write_cut_tape
from scripts.specworld.physics_data import PACKED_FILES, REBIND, FitData, match_identity, open_signed_fit
from scripts.specworld.prepare_physics_v6 import add_fit_paths, held_sources, projected_fit_sources
from scripts.specworld.score_union_physics_v5 import _open_h1_peak_sidecar
from scripts.specworld.train_physics_v6 import verify_fit_tiles

RIVALS = 3
SCAN_BATCH = 96


def fit_sources(args):
    epoch, _, _, binding = projected_fit_sources(args.audit, args.epoch, args.features, args.admission)
    audit = open_audit(args.audit)
    layout = audit["fit_binding"]["layout"]
    path = check_unsealed(Path(layout["pack"]))
    witness = Path(layout["spectra"]) / "off.npy", layout["spectrum_files"]["off.npy"]
    for name in PACKED_FILES:
        match_identity(path / name, layout["packed_files"][name], witness)
    return epoch, binding, layout


def prepare_positive(args):
    epoch, binding, layout = fit_sources(args)
    base = LatticeTape(args.positive, binding | {"role": "fit"})
    verify_fit_tiles(base, epoch, profile=False)
    cache = CutCache(check_unsealed(Path(layout["pack"])), base.adducts)
    return write_cut_tape(base, args.out, cache, epoch.roster[:, 0], {"epoch": epoch.receipt}, args.workers)


def packed_projection(store, spectra, mol, scan, sidecar, cache):
    """Collate only graphs and measured acquisitions, bypassing cut-grammar padding."""
    drawings, i_mol = first_unique(mol)
    scans, i_spec = np.unique(scan, return_inverse=True)
    atoms = [store.atoms(int(i)) for i in drawings]
    bonds, bond_feat = zip(*(store.bond_arrays(int(i)) for i in drawings), strict=True)
    code = [store.code[store.code_off[i]:store.code_off[i + 1]].reshape(-1) for i in drawings]
    counts = np.fromiter(map(len, atoms), np.int32)
    row_len = max(256, 1 << int(counts.max()).bit_length())
    row, shift = first_fit(counts.astype(np.int64) + 1, row_len, len(counts))
    p_lo, p_hi = spectra.off[scans], spectra.off[scans + 1]
    slices = [slice(a, b) for a, b in zip(p_lo, p_hi, strict=True)]
    values = {
        "n": np.array([len(drawings), len(mol)], np.int64),
        "m_tok0": (row * row_len + shift).astype(np.int32), "m_atoms": counts,
        "m_bonds": np.fromiter(map(len, bonds), np.int32), "m_formulas": np.ones(len(counts), np.int32),
        "formulas": np.stack([store.formula_table(int(i))[0][-1] for i in drawings]).astype(np.int16),
        "atom_feat": np.concatenate(atoms), "bonds": np.concatenate(bonds),
        "bond_feat": np.concatenate(bond_feat), "code": np.concatenate(code).astype(np.uint8, copy=False),
        "s_adduct": spectra.adduct_id[scans].astype(np.int32),
        "s_charge": spectra.charge[scans], "s_domain": spectra.domain_id[scans].astype(np.int32),
        "s_ce": spectra.ce[scans], "s_pmz": spectra.precursor_mz[scans],
        "s_peaks": (p_hi - p_lo).astype(np.int32), "p_mz": np.concatenate([spectra.mz[s] for s in slices]),
        "p_w": np.concatenate([spectra.w[s] for s in slices]),
        "i_spec": i_spec.astype(np.int32), "i_mol": i_mol.astype(np.int32),
    }
    return project_native(SimpleNamespace(row_len=row_len), values, scan, sidecar, cache)


def owner_lists(epoch, source):
    fit = FitData(source=source)
    lists = fit._all_slates(RIVALS)
    # One signed physical acquisition per eligible owner. Stable spread over
    # scan ordinals without preferring acquisition order or an outcome.
    owner = np.flatnonzero(lists.valid[:, 1])
    index = fit.scan_starts[owner] + (fit.owners[owner] % fit.scan_counts[owner])
    scans = fit.scans[index]
    by_scan = np.argsort(epoch.roster[:, 1])
    packed_scans = epoch.roster[by_scan, 1]
    offsets = np.searchsorted(packed_scans, scans)
    if ((offsets >= len(by_scan)).any() or not np.array_equal(packed_scans[offsets], scans)
            or not np.array_equal(epoch.roster[by_scan[offsets], 0], lists.rows[owner, 0])):
        raise ValueError("listwise fit contains an acquisition absent from the signed positive roster")
    order = np.argsort(scans)
    return scans[order], lists.rows[owner][order], lists.valid[owner][order]


def equal_formulas(store, rows, valid):
    """Check the archived Hill grouping against the exact packed count vectors."""
    table = store.formula_counts()
    ends = store.formula_off[rows + 1]
    begins = store.formula_off[rows]
    if (ends[valid] <= begins[valid]).any() or (table[ends[valid] - 1] !=
            np.repeat(table[ends[:, 0] - 1], valid.sum(1), axis=0)).any():
        raise ValueError("a listwise candidate has a different packed precursor formula")


def make_lists(out, store_path, spectra, sidecar, adducts, scans, rows, valid, binding, workers):
    store = PackedStore(store_path)
    equal_formulas(store, rows, valid)
    if len(scans) != len(np.unique(scans)) or not valid[:, 0].all():
        raise ValueError("listwise replay needs exactly one target per physical acquisition")
    cols = np.where(valid)[1]
    drawings, physical = rows[valid], np.repeat(scans, valid.sum(1))
    split = np.r_[0, np.cumsum(valid.sum(1))]
    out.mkdir(parents=True)
    booking = binding | {"drawings": len(drawings), "queries": len(scans)}

    cache = MatchCache(adducts)

    def project(idx, _):
        lo, hi = split[idx * SCAN_BATCH], split[min((idx + 1) * SCAN_BATCH, len(scans))]
        return packed_projection(store, spectra, drawings[lo:hi], physical[lo:hi], sidecar, cache)

    stage = out / "base"
    write_stage(stage, range((len(scans) + SCAN_BATCH - 1) // SCAN_BATCH), project,
                adducts, booking, workers, buckets=4)
    tape = LatticeTape(stage, booking)
    return write_cut_tape(tape, out / "cut", CutCache(store_path, adducts), drawings, booking, workers, truth=cols == 0)


def prepare_rank(args):
    epoch, binding, layout = fit_sources(args)
    source = open_signed_fit(read_peak_features=False)
    scans, rows, valid = owner_lists(epoch, source)
    spectra_path = check_unsealed(Path(layout["spectra"]))
    manifest = check_unsealed(args.features / "manifest.json")
    require_digest(manifest, binding["fit_peaks"])
    sidecar = _open_h1_peak_sidecar(manifest, spectra_path)
    return make_lists(args.out, source.packed, PackedSpectra.load(spectra_path), sidecar, epoch.adducts,
                      scans, rows, valid, binding | {"role": "rank", "rivals": source.binding}, args.workers)


def verify_probe_native(data, selection, adducts):
    folder = check_unsealed(data / "tmp/iso_rag_20261124/held-native")
    manifest = check_unsealed(folder / "manifest.json")
    seal = json.loads(manifest.read_text())
    if (seal["format"] != "iso-rag-held-native-v1" or seal["inputs"]["selection"] != selection
            or tuple(seal["adducts"]) != tuple(adducts)):
        raise ValueError("independent probe changed the registered source")
    files = ("bags.parquet", "lists_s3.parquet", *(f"packed/{name}" for name in PACKED_FILES),
             *(f"spectra/{name}.npy" for name in PackedSpectra.__dataclass_fields__ if name != "feat"))
    for name in files:
        path = check_unsealed(folder / name)
        if receipt.file_identity(path) != seal["file_identity"][name]:
            require_digest(path, seal["outputs"][name])
    return folder, receipt.file_digest(manifest)


def prepare_probe(args):
    epoch, binding, _ = fit_sources(args)
    roster, proof = guarded_probe(args.data, args.audit, epoch)
    folder, native = verify_probe_native(args.data, proof["selection"], epoch.adducts)
    bags = (
        pl.scan_parquet(folder / "bags.parquet").filter(lane="selection", variant="primary")
        .join(roster.lazy().select("qid", "spectra", truth_key=pl.col("metric_key"),
                                  truth_formula=pl.col("formula")), on=("qid", "spectra", "truth_key", "truth_formula"),
              validate="1:1").collect().sort("qid")
    )
    if len(bags) != len(roster) or bags["spectra"].list.len().sum() != proof["probe_scans"]:
        raise ValueError("native probe changed the registered query and acquisition roster")
    candidates = (
        pl.scan_parquet(folder / "lists_s3.parquet").filter("ok")
        .join(bags.lazy().select("bag_id", "truth_formula"), on="bag_id", validate="m:1")
        .filter(pl.col("formula") == pl.col("truth_formula"))
        .collect().sort(["bag_id", "is_true", "rank"], descending=[False, True, False])
    )
    by_bag = candidates.partition_by("bag_id", as_dict=True)
    acquisitions, drawings, valid = [], [], []
    for bag, scans, key in bags.select("bag_id", "spectra", "truth_key").iter_rows():
        rows = by_bag[(bag,)].head(RIVALS + 1)
        if rows["is_true"].sum() != 1 or rows["key"][0] != key:
            raise ValueError("independent probe lacks its unique exact truth")
        padded = np.zeros(RIVALS + 1, np.int64)
        padded[:len(rows)] = rows["row"].to_numpy()
        acquisitions.extend(scans)
        drawings.extend([padded] * len(scans))
        valid.extend([np.arange(RIVALS + 1) < len(rows)] * len(scans))
    acquisitions = np.asarray(acquisitions, np.int64)
    packed = PackedSpectra.load(folder / "spectra")
    raw = SpectrumStore(check_unsealed(args.data / "corpus/spectra_store"))
    selected = np.unique(acquisitions)
    peak_counts = np.zeros_like(packed.off)
    features = []
    for scan in selected:
        mz, w, feat = PackedSpectra._peaks(raw, scan, 128, .5, True, MATCH_PPM, MATCH_ABS)
        lo, hi = packed.off[scan:scan + 2]
        if not np.array_equal(packed.mz[lo:hi], mz) or not np.array_equal(packed.w[lo:hi], w):
            raise ValueError("probe peak features differ from the certified ingested peaks")
        peak_counts[scan + 1] = len(mz)
        features.append(feat)
    sidecar = SimpleNamespace(off=np.cumsum(peak_counts), features=np.concatenate(features))
    return make_lists(args.out, folder / "packed", packed, sidecar, epoch.adducts,
                      acquisitions, np.array(drawings), np.array(valid),
                      binding | proof | {"role": "probe-rank", "native": native},
                      args.workers)

class StagedCutCache:
    """Read cut witnesses directly from the verified native held tile."""

    def __init__(self, panel):
        self.panel = panel
        self.conditions = ScanConditions.from_adducts(panel.adducts)

    def project(self, vals, positions, n_nodes):
        step = int(positions[0, 1])
        panel = self.panel
        batch = panel.batch(step)
        raw = batch.shape.views(batch.buf.numpy())
        molecules, instances = map(int, vals["n"])
        if (not np.array_equal(vals["i_mol"][:instances], raw["i_mol"][:instances])
                or not np.array_equal(batch.i_mol, positions[:, 0])):
            raise ValueError("signed cut witness and lattice use different graph ordinals")
        f_off = np.r_[0, raw["m_formulas"][:molecules].cumsum()]
        cut_off = np.r_[0, raw["m_frags"][:molecules].cumsum()]

        @lru_cache
        def lookup(row, adduct):
            formulas = raw["formulas"][f_off[row]:f_off[row + 1]]
            ids = slice(cut_off[row], cut_off[row + 1])
            upper = formulas[-1] * self.conditions.multiplicity[adduct]
            lower = self.conditions.lower[adduct, self.conditions.valid[adduct]]
            return cut_distribution(formulas, raw["frag_formula"][ids], raw["frag_cuts"][ids], upper, lower)

        context = SimpleNamespace(lookup=lookup)
        return CutCache.project(context, vals, vals["i_mol"][:instances], n_nodes)


def prepare_held(args):
    outputs = {}
    for path, _, binding in held_sources(args.data):
        name = path.name
        base = LatticeTape(args.held_tape / name, binding)
        panel = open_staged(path)
        base.full_order(len(panel))
        for i, shape in enumerate(base.actual):
            lo, hi = panel.inst_off[i:i + 2]
            a, b = base.scan_off[i:i + 2]
            if shape.instances != hi - lo or not np.array_equal(np.unique(base.scan_ids[a:b]),
                                                                np.unique(panel.i_spec[lo:hi])):
                raise ValueError(f"{name}: cut companion changed physical tile acquisition rows")
        if not np.array_equal(panel.rows["row"].to_numpy()[panel.cell_index], panel.i_mol):
            raise ValueError(f"{name}: cut companion changed the physical drawing ordinals")
        positions = np.column_stack((panel.i_mol, np.repeat(np.arange(len(panel)), np.diff(panel.inst_off))))
        outputs[name] = write_cut_tape(base, args.out / name, StagedCutCache(panel), positions,
                                      binding, args.workers)
    return outputs

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("positive", "rank", "probe", "held"))
    p.add_argument("--positive", type=Path)
    p.add_argument("--held-tape", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    add_fit_paths(p)
    args = p.parse_args()
    for name in ("positive", "held_tape", "data", "out", "audit", "epoch", "features", "admission"):
        path = getattr(args, name, None)
        if path is not None:
            setattr(args, name, check_unsealed(path))
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(REBIND.resolve()))
    result = {"positive": prepare_positive, "rank": prepare_rank, "probe": prepare_probe, "held": prepare_held}[args.phase](args)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
