"""Frozen Forward-v4.0 log-likelihood for every banked (drawing, acquisition slot), the residual reader's anchor.

The residual arm scores a candidate as the sum over its acquisitions of Forward-v4.0's native log-likelihood plus a
trained residual. This job fixes the anchor term once, under Forward-v4.0's served input law:
- each slot keeps its 128 strongest peaks, with peak features computed on those peaks (`PackedSpectra.build`);
- a wrong slot keeps its donor's peaks under its recipient's precursor, adduct, collision energy, library and domain;
- a capped drawing, which the reader bank holds as its exact three-cut repair, is scored as its native capped record,
  as Forward-v4.0 saw it.

Output `anchor.npy` is one float32 per (owner, candidate, slot). Owner `q` owns `anchor[owner_offsets[q]:
owner_offsets[q + 1]]` in candidate-major order (truth first, then the bank's proposals in bank order), and each
candidate's slots run right slots then wrong slots in the bank's own order. Every wrong slot is scored for every
candidate; the trainer decides which it uses.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch
from numba import njit

from casmi import disk, receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra, PackedStore, pack_store
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.molstore import MAX_FRAGMENTS, MolStore, mol_cache
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import training_device
from scripts.specworld.forward_parity_fragment_reader import CHECKPOINT, ForwardTiles
from scripts.specworld.physics_data import FORWARD_CHECKPOINT
from scripts.specworld.prepare_fragment_reader_acquisitions import open_acquisitions, slot_layout
from scripts.specworld.prepare_fragment_reader_drawings import (
    PROPOSAL_REPAIRS,
    native_drawings,
    open_drawings,
)
from scripts.specworld.score_fragment_reader import TILE_CAPS

FORMAT = "casmi-specreader-frag-forward-anchor-v1"
SERVED_PEAKS = 128
# Owners per scoring call: bounds the host instance arrays and reports progress.
OWNER_BLOCK = 2048


class SlotRows:
    """Bank slots as a `PackedSpectra.write` source: peaks from `peak_scan`, every condition from `condition_scan`."""

    def __init__(self, raw, peak_scan, condition_scan):
        self.raw, self.peak_scan, self.adducts = raw, peak_scan, raw.adducts
        for label in ("adduct_id", "lib_id", "domain_id", "ce", "precursor_mz"):
            setattr(self, label, getattr(raw, label)[condition_scan])
        counts = raw.peak_off[peak_scan + 1] - raw.peak_off[peak_scan]
        self.peak_off = np.r_[0, np.cumsum(counts, dtype=np.int64)]

    def peaks(self, row: int):
        return self.raw.peaks(int(self.peak_scan[row]))


def check_layout(layout, acqs):
    """The recomputed slot sources must reproduce the sealed bank exactly."""
    for name, values in layout.owner_fields.items():
        if not np.array_equal(values, getattr(acqs, name)):
            raise ValueError(f"recomputed slot layout differs from the sealed bank: {name}")
    raw, bank = layout.source.raw, acqs.spectra
    counts = raw.peak_off[layout.peak_scan + 1] - raw.peak_off[layout.peak_scan]
    if len(counts) != len(bank.off) - 1 or not np.array_equal(counts, np.diff(bank.off)):
        raise ValueError("bank slots do not hold their source scans' full peaks")
    for name in ("adduct_id", "ce", "precursor_mz"):
        if not np.array_equal(getattr(bank, name), getattr(raw, name)[layout.condition_scan], equal_nan=True):
            raise ValueError(f"bank slots changed their signed {name} condition")


def native_rows(draws, directory, layout, workers):
    """Native capped records for the bank's exact repairs: {bank row: (store, row)}."""
    store = draws.store
    repaired = np.flatnonzero(np.diff(store.frag_off) > MAX_FRAGMENTS)
    native = PackedStore(layout.source.packed)
    truth_native = layout.members["row"].to_numpy()
    if not np.array_equal(layout.members["mol_id"].to_numpy(), draws.qids):
        raise ValueError("drawing and acquisition banks order different owners")
    refs = {}
    for owner in np.flatnonzero(np.isin(draws.truth_rows, repaired)):
        row = int(truth_native[owner])
        if native.status[row] != 1:
            raise ValueError("a repaired truth is not a capped native drawing")
        refs[int(draws.truth_rows[owner])] = (0, row)
    bridge = pl.read_parquet(check_unsealed(directory / PROPOSAL_REPAIRS))
    bridge = bridge.filter(~pl.col("row").is_in(list(refs))).sort("row")
    rest = np.setdiff1d(repaired, np.fromiter(refs, np.int64, len(refs)))
    if not np.array_equal(bridge["row"].to_numpy(), rest):
        raise ValueError("an exact proposal repair has no released drawing")
    names = bridge["smiles"]
    matched = np.array(native_drawings(native, names)[0])
    missing = np.flatnonzero(matched < 0)
    cache = mol_cache()
    cached = cache.rows(names.gather(missing), workers=workers) if len(missing) else np.empty(0, np.int64)
    sources = np.zeros(len(names), np.int64)
    sources[missing], matched[missing] = 1, cached
    stores = [native, MolStore(cache)]
    for bank_row, source, row in zip(rest.tolist(), sources.tolist(), matched.tolist(), strict=True):
        if row < 0 or stores[source].status[row] != 1:
            raise ValueError("an exact proposal repair does not resolve to a capped native drawing")
        refs[bank_row] = (source, row)
    return refs, stores


@njit(cache=True, nogil=True)
def expand(owners, truth_rows, offsets, proposal_rows, right_off, right_scans, wrong_off, wrong_scans, owner_off):
    """Every (drawing row, slot, output position) of `owners`, in the anchor's layout."""
    total = 0
    for q in owners:
        total += owner_off[q + 1] - owner_off[q]
    mol = np.empty(total, np.int64)
    scan = np.empty(total, np.int64)
    at_out = np.empty(total, np.int64)
    at = 0
    for q in owners:
        position = owner_off[q]
        for c in range(offsets[q + 1] - offsets[q] + 1):
            row = truth_rows[q] if c == 0 else proposal_rows[offsets[q] + c - 1]
            for s in range(right_off[q], right_off[q + 1]):
                mol[at], scan[at], at_out[at] = row, right_scans[s], position
                at += 1
                position += 1
            for s in range(wrong_off[q], wrong_off[q + 1]):
                mol[at], scan[at], at_out[at] = row, wrong_scans[s], position
                at += 1
                position += 1
    return mol, scan, at_out


def single_caps(stores_rows, spectra):
    """Capacities any single instance needs, so every scoring call shares one captured shape."""
    single = np.zeros(len(TILE_CAPS), np.int64)
    npk = int(np.diff(spectra.off).max())
    for store, rows in stores_rows:
        if not len(rows):
            continue
        d = lambda off, rows=rows: (off[rows + 1] - off[rows]).astype(np.int64)  # noqa: E731
        atoms, frags, formulas = d(store.atom_off), d(store.frag_off), d(store.formula_off)
        cost = np.r_[1, (atoms + 1).max(), frags.max(), d(store.bond_off).max(), formulas.max(),
                     (atoms * atoms).max(), 1, npk, 1, formulas.max(), frags.max(), npk, 0]
        single = np.maximum(single, cost)
    return single


def prepare(drawings: Path, acquisitions: Path, out: Path, scale: int, owner_limit: int | None) -> dict:
    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("Forward anchor scoring requires mlq and gpuscope")
    out = check_unsealed(out)
    if out.exists():
        raise FileExistsError(out)
    checkpoint = receipt.file_digest(CHECKPOINT)
    if checkpoint["sha256"] != FORWARD_CHECKPOINT:
        raise ValueError("not the served Forward-v4.0 checkpoint")
    workers = max(1, grant())
    draws, acqs = open_drawings(drawings), open_acquisitions(acquisitions)
    if acqs.fold != json.loads(check_unsealed(drawings / "manifest.json").read_text())["fold"] or not np.array_equal(
            draws.qids, acqs.qids):
        raise ValueError("drawing and acquisition banks address different owners")
    out.parent.mkdir(parents=True, exist_ok=True)
    timing = {}
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        stage = Path(temp) / "anchor"
        disk.mkdir_uncompressed(stage)
        started = time.monotonic()
        layout = slot_layout(acqs.fold)
        check_layout(layout, acqs)
        spectra = PackedSpectra.write(SlotRows(layout.source.raw, layout.peak_scan, layout.condition_scan),
                                      stage / "spectra", max_peaks=SERVED_PEAKS, features=True)
        timing["served_spectra_s"] = time.monotonic() - started
        print(json.dumps({"served_spectra_s": round(timing["served_spectra_s"], 1), "slots": len(spectra.off) - 1,
                          "peaks": int(spectra.off[-1])}), flush=True)

        started = time.monotonic()
        refs, sources = native_rows(draws, drawings, layout, workers)
        natives = stage / "natives"
        bank_rows = np.fromiter(sorted(refs), np.int64, len(refs))
        pack_store([(sources[refs[r][0]], refs[r][1]) for r in bank_rows.tolist()], natives, threads=workers)
        native_store = PackedStore(natives)
        timing["native_repairs_s"] = time.monotonic() - started
        print(json.dumps({"native_repairs_s": round(timing["native_repairs_s"], 1), "rows": len(refs)}), flush=True)

        n_slots = np.diff(acqs.right_offsets) + np.diff(acqs.wrong_offsets)
        n_cands = np.diff(draws.offsets) + 1
        owner_off = np.r_[0, np.cumsum(n_slots * n_cands, dtype=np.int64)]
        owners = np.arange(len(draws.qids)) if owner_limit is None else np.arange(owner_limit)
        anchor = np.full(int(owner_off[owners[-1] + 1]), np.nan, np.float32)

        saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        device = training_device()
        net = ForwardModel(ForwardConfig(**saved["config"]["model"])).to(device).eval()
        net.load_state_dict(saved["weights"], strict=True)
        used = np.union1d(draws.truth_rows, draws.proposal_rows)
        caps = np.maximum(np.asarray(TILE_CAPS, np.int64) * scale, single_caps(
            [(draws.store, np.setdiff1d(used, bank_rows)), (native_store, np.arange(len(native_store)))], spectra))
        runner = ForwardTiles(net, device, caps)
        counters = {"tiles": 0, "split_tiles": 0, "instances": 0, "native_instances": 0}
        started = time.monotonic()
        with torch.no_grad():
            for block in np.array_split(owners, max(1, -(-len(owners) // OWNER_BLOCK))):
                mol, scan, at = expand(block, draws.truth_rows, draws.offsets, draws.proposal_rows,
                                       acqs.right_offsets, acqs.right_scans, acqs.wrong_offsets, acqs.wrong_scans,
                                       owner_off)
                mapped = np.searchsorted(bank_rows, mol).clip(max=max(len(bank_rows) - 1, 0))
                is_native = bank_rows[mapped] == mol if len(bank_rows) else np.zeros(len(mol), bool)
                for store, chosen, rows in ((draws.store, ~is_native, mol), (native_store, is_native, mapped)):
                    if not chosen.any():
                        continue
                    values, metrics = runner.score(store, spectra, None, rows[chosen], scan[chosen])
                    anchor[at[chosen]] = values
                    counters["tiles"] += metrics["tiles"]
                    counters["split_tiles"] += metrics["split_tiles"]
                counters["instances"] += len(mol)
                counters["native_instances"] += int(is_native.sum())
                elapsed = time.monotonic() - started
                print(json.dumps({"owners": int(block[-1]) + 1, **counters, "wall_s": round(elapsed, 1),
                                  "instances_per_s": round(counters["instances"] / elapsed)}), flush=True)
        timing["anchor_s"] = time.monotonic() - started
        if not np.isfinite(anchor).all():
            raise ValueError("missing or nonfinite Forward anchor")
        np.save(stage / "anchor.npy", anchor, allow_pickle=False)
        np.save(stage / "owner_offsets.npy", owner_off[:len(owners) + 1], allow_pickle=False)
        np.save(stage / "native_bank_rows.npy", bank_rows, allow_pickle=False)
        files = {str(p.relative_to(stage)): receipt.file_identity(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = {
            "format": FORMAT, "fold": acqs.fold, "owners": len(owners), "complete": owner_limit is None,
            "served_peaks": SERVED_PEAKS, "checkpoint": checkpoint, "drawings": draws.binding,
            "acquisitions": acqs.binding, "fit": layout.source.binding, "swaps": layout.slots,
            "tile_caps": caps.tolist(), "counters": counters, "timing": timing, "files": files,
            "source": receipt.file_digest(Path(__file__)), "usage": scope.report(),
        }
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(out)
    return manifest


def open_anchor(path: Path, draws, acqs) -> np.ndarray:
    """The sealed complete anchor for exactly these banks, as a read-only map."""
    seal = json.loads(check_unsealed(path / "manifest.json").read_text())
    if (seal["format"] != FORMAT or not seal["complete"] or seal["drawings"] != draws.binding
            or seal["acquisitions"] != acqs.binding):
        raise ValueError("the Forward anchor was computed for different banks")
    for name, identity in seal["files"].items():
        if not receipt.matches_file_identity(check_unsealed(path / name), identity):
            raise ValueError(f"a sealed anchor file changed: {name}")
    offsets = np.load(path / "owner_offsets.npy", allow_pickle=False)
    n_slots = np.diff(acqs.right_offsets) + np.diff(acqs.wrong_offsets)
    if not np.array_equal(np.diff(offsets), n_slots * (np.diff(draws.offsets) + 1)):
        raise ValueError("the anchor layout disagrees with its banks")
    return np.load(path / "anchor.npy", mmap_mode="r", allow_pickle=False), offsets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drawings", type=Path, required=True)
    parser.add_argument("--acquisitions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=1, help="multiple of the reader's scoring tile capacities")
    parser.add_argument("--profile-owners", type=int, help="score only the first owners, to profile the tile")
    args = parser.parse_args()
    manifest = prepare(args.drawings, args.acquisitions, args.out, args.scale, args.profile_owners)
    print(json.dumps({k: manifest[k] for k in ("owners", "counters", "timing", "usage")}), flush=True)


if __name__ == "__main__":
    main()
