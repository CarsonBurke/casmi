"""Stage held differential evidence, and a matched measured query/swap fit pack."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numba
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.spectra import SpectrumStore
from scripts.diffspec_align.geometry import GraphStore
from scripts.diffspec_align.peaks import CHANNELS, FEATURE_NAMES, PEAKS, PeakStore, interaction, reference_peaks
from scripts.modifinder_align.donors import Donor, DonorBank
from scripts.modifinder_align.panels import panels
from scripts.modifinder_align.read import IDENTITY

HELD_REFERENCES = 2
FIT_CANDIDATES = 9
SITES_CHUNK = 128
PREVIOUS = Path("tmp/codex_modifinder_align_20261126/read")


def _memmap(path: Path, shape: tuple, dtype: np.dtype) -> np.memmap:
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def manifest(path: Path, audit: dict, *, files: list[Path], upstream: list[Path], measured_shift: bool) -> None:
    feature_names = [f"measured_{name}" if measured_shift and name.startswith("whole_shift") else name
                     for name in FEATURE_NAMES]
    signed = receipt.receipt({"upstream": sorted(set(upstream)), "scripts": sorted(Path(__file__).parent.glob("*.py"))},
                             audit | {"feature_names": feature_names})
    receipt.write(path / "pack.json", signed | {"outputs": {p.name: receipt.file_digest(p) for p in files}})


class Physical:
    def __init__(self, bank: DonorBank, graph: GraphStore, measured_shift: bool):
        self.measured_shift = measured_shift
        self.bank = bank
        self.graph = graph
        self.reference = PeakStore(bank.store)
        self.masks = lru_cache(maxsize=2048)(self._masks)

    def _masks(self, packed: int, key: str, smiles: str, scan: int, row: int):
        natoms = self.graph.atom_count(row)
        if not natoms or not self.graph.donor_order(row, self.bank.packed, packed):
            return None
        measured = self.reference.read(scan)
        if measured.polarity == 0:
            return None
        # Only the packed row is consumed by DonorBank.fragment.
        donor = Donor(-1, scan, -1, key, smiles, "", packed, 0.)
        peaks = reference_peaks(measured, self.bank.fragment(donor), natoms)
        return peaks if peaks.supported >= 2 else None

    def drawing_rows(self, groups: dict[int, list[Donor]]) -> dict[str, int]:
        drawings = sorted({donor.smiles for group in groups.values() for donor in group})
        return dict(zip(drawings, self.graph.rows(drawings), strict=True))

    def select(self, neighbors: list[Donor], source: PeakStore, limit: int, drawings: dict[str, int]) -> list:
        selected, used = [], set()
        for ref in neighbors:
            row = drawings[ref.smiles]
            if ref.key in used or row < 0:
                continue
            measured = self.reference.read(ref.scan)
            q = source.read(ref.query_row)
            if not q.polarity or measured.polarity != q.polarity or not len(q.mz):
                continue
            peaks = self.masks(ref.packed_row, ref.key, ref.smiles, ref.scan, int(row))
            if peaks is not None:
                used.add(ref.key)
                selected.append((ref, int(row), peaks, q, measured))
            if len(selected) == limit:
                return selected
        return selected


def interactions(physical: Physical, candidates: pl.DataFrame, plan: list,
                 x: np.ndarray, valid: np.ndarray, swap_x: np.ndarray | None = None) -> dict:
    """Fill the fixed tape, batching structural projections only for existing edges."""
    all_draws = candidates["smiles"].to_list()
    row_ids = physical.graph.rows(all_draws)
    keys = candidates["key"].to_list()
    formulas = candidates["formula"].to_list()
    output = Counter()
    for start in range(0, len(plan), SITES_CHUNK):
        part = plan[start:start + SITES_CHUNK]
        descriptor = []
        low, high, ctx = [], [], []
        crows, drows = [], []
        for i, (offset, stop, reference, donor_row, peaks_, q, rn, slot, swap) in enumerate(part):
            chosen = [j for j in range(offset, stop) if row_ids[j] >= 0 and keys[j] != reference.key]
            if not chosen:
                continue
            low.append(peaks_.low)
            high.append(peaks_.high)
            ctx.extend([len(low) - 1] * len(chosen))
            crows.extend(row_ids[chosen])
            drows.extend([donor_row] * len(chosen))
            descriptor.append((i, chosen))
        if not descriptor:
            continue
        geom, mapped = physical.graph.encode(np.asarray(crows, dtype=np.int64), np.asarray(drows, dtype=np.int64),
                                             np.asarray(low, dtype=np.uint64), np.asarray(high, dtype=np.uint64),
                                             np.asarray(ctx, dtype=np.int64))
        output["projected_pairs"] += len(crows)
        output["mapped_pairs"] += int((mapped[:, 0] > 0).sum())
        at = 0
        for i, chosen in descriptor:
            offset, _, donor, _, peaks_, q, rn, slot, swap = part[i]
            selection = geom[at:at + len(chosen)]
            at += len(chosen)
            formula = [formulas[j] for j in chosen]
            raw, ok = interaction(q, rn, peaks_, selection, formula, donor.formula,
                                  measured_shift=physical.measured_shift)
            output["geometry_pairs"] += int(ok.sum())
            observed = np.any(raw != 0., axis=(1, 2))
            output["observed_pairs"] += int((ok & observed).sum())
            if swap_x is None:
                x[chosen, slot] = raw
                valid[chosen, slot] = ok & observed
            else:
                other, other_ok = interaction(swap, rn, peaks_, selection, formula, donor.formula,
                                              measured_shift=physical.measured_shift)
                pos = np.asarray(chosen) - offset
                x[slot, pos] = raw
                swap_x[slot, pos] = other
                valid[slot, pos] = ok & other_ok
                output["observed_swap_pairs"] += int(np.any(other != 0., axis=(1, 2)).sum())
    return dict(output)


def held(panel, bank: DonorBank, physical: Physical, out: Path) -> dict:
    out.mkdir()
    neighbors = bank.neighbors(panel.name, panel.queries)
    source = PeakStore(SpectrumStore(panel.spectra))
    drawings = physical.drawing_rows(neighbors)
    rows = panel.rows.sort(IDENTITY)
    x = _memmap(out / "x.npy", (len(rows), HELD_REFERENCES, PEAKS, CHANNELS), np.float16)
    valid = _memmap(out / "valid.npy", (len(rows), HELD_REFERENCES), np.bool_)
    x[:] = 0
    valid[:] = False
    spans = {qid: (first, first + count) for qid, first, count in
             rows.with_row_index("physical").group_by("qid", maintain_order=True).agg(
                 start=pl.col("physical").first(), count=pl.len()).iter_rows()}
    plan = []
    meta = []
    for qid in panel.queries["qid"]:
        chosen = physical.select(neighbors.get(qid, []), source, HELD_REFERENCES, drawings)
        pair = spans.get(qid)
        rec = {"qid": qid, "admitted": len(neighbors.get(qid, [])), "fragment_references": len(chosen),
               "ref_rows": [d[0].scan for d in chosen], "query_rows": [d[0].query_row for d in chosen]}
        if pair is not None:
            for slot, site in enumerate(chosen):
                plan.append((*pair, *site, slot, None))
        meta.append(rec)
    audit = interactions(physical, rows, plan, x, valid)
    del x
    present = np.asarray(valid).any(axis=1)
    del valid
    aligned = rows.select(*IDENTITY, "key", "is_true").with_columns(scored=pl.Series(present))
    support = aligned.group_by("qid").agg(
        candidate_support=pl.col("scored").any(), truth_support=(pl.col("scored") & pl.col("is_true")).any(),
        reachable=pl.col("is_true").any(),
    )
    coverage = pl.DataFrame(meta, infer_schema_length=None).cast({"qid": pl.UInt32}).join(support, on="qid", how="left")
    coverage = coverage.with_columns(pl.col("candidate_support", "truth_support", "reachable").fill_null(False))
    audit |= {
        "queries": len(coverage), "candidate_rows": len(rows), "queries_with_admitted": int((coverage["admitted"] > 0).sum()),
        "queries_with_reference": int((coverage["fragment_references"] > 0).sum()),
        "candidate_supported_queries": int(coverage["candidate_support"].sum()),
        "truth_supported_queries": int(coverage["truth_support"].sum()), "reachable": int(coverage["reachable"].sum()),
    }
    aligned.write_parquet(out / "rows.parquet")
    coverage.write_parquet(out / "coverage.parquet")
    manifest(out, audit, files=[out / f for f in ("x.npy", "valid.npy", "rows.parquet", "coverage.parquet")],
             upstream=[*panel.inputs, *bank.inputs], measured_shift=physical.measured_shift)
    return audit


def train(data: Path, bank: DonorBank, physical: Physical, out: Path) -> dict:
    from scripts.diffspec_align.fit_roster import fit_roster

    out.mkdir()
    roster = fit_roster(data, bank)
    source = physical.reference
    references = {}
    for row in roster.references.iter_rows(named=True):
        references.setdefault(row["qid"], []).append(Donor(
            row["query_row"], row["scan"], row["mol_id"], row["key"], row["smiles"], row["formula"],
            row["packed_row"], row["similarity"],
        ))
    drawings = physical.drawing_rows(references)
    candidates = roster.candidates.sort("qid", "slot").group_by("qid", maintain_order=True).head(FIT_CANDIDATES)
    candidates = candidates.with_row_index("physical")
    ranges = {qid: (first, first + count) for qid, first, count in candidates.group_by("qid").agg(
        start=pl.col("physical").first(), count=pl.len()).iter_rows()}
    plan, retained = [], []
    for query in roster.queries.iter_rows(named=True):
        qid, swap = query["qid"], query["swap_scan"]
        target = ranges.get(qid)
        if swap is None or target is None or target[1] - target[0] < 2:
            continue
        chosen = physical.select(references.get(qid, []), source, 1, drawings)
        if not chosen:
            continue
        alternate = source.read(swap)
        ref, _, _, actual, _ = chosen[0]
        if alternate.adduct != actual.adduct or ref.query_row == swap or not len(alternate.mz):
            continue
        if candidates["is_true"][target[0]] is not True:
            raise ValueError("fitting contexts require the truth at slot zero")
        plan.append((*target, *chosen[0], len(plan), alternate))
        retained.append({"qid": qid, "query_scan": int(ref.query_row), "swap_scan": int(swap),
                         "ref_scan": int(ref.scan), "truth_key": query["truth_key"], "ref_key": ref.key})
    if not plan:
        raise ValueError("no physically supported, swapped fit contexts")
    shape = (len(plan), FIT_CANDIDATES, PEAKS, CHANNELS)
    x = _memmap(out / "x.npy", shape, np.float16)
    swap_x = _memmap(out / "swap.npy", shape, np.float16)
    valid = _memmap(out / "valid.npy", shape[:2], np.bool_)
    x[:] = 0
    swap_x[:] = 0
    valid[:] = False
    audit = interactions(physical, candidates, plan, x, valid, swap_x)
    observed_right = np.any(x != 0, axis=(2, 3))
    observed_swap = np.any(swap_x != 0, axis=(2, 3))
    keep = valid[:, 0] & observed_right[:, 0] & ((valid & observed_right).sum(axis=1) >= 2)
    keep &= observed_swap[:, 0]
    indices = np.flatnonzero(keep)
    if indices.size < 64:
        raise ValueError(f"only {indices.size} common measured fit contexts; audit {audit}; {roster.audit}")
    # Compact once before the GPU consumes the tape.
    files = []
    for name, a in (("x.npy", x), ("swap.npy", swap_x), ("valid.npy", valid)):
        a.flush()
        staged = out / f".{name}"
        np.save(staged, a[indices], allow_pickle=False)
        final = out / name
        staged.replace(final)
        files.append(final)
    ctx = pl.DataFrame(retained)[indices]
    ctx.write_parquet(out / "contexts.parquet")
    audit |= {"contexts_before_geometry": len(plan), "contexts": len(ctx), "candidate_width": FIT_CANDIDATES,
              "fit_roster": roster.audit}
    manifest(out, audit, files=[*files, out / "contexts.parquet"], upstream=[*roster.inputs, *bank.inputs], measured_shift=physical.measured_shift)
    return audit


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", choices=("fit", "held"))
    p.add_argument("--measured-shift", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    data = a.data.resolve()
    report = {}
    numba.set_num_threads(grant())
    with usage.Scope() as scope:
        frozen = list(panels(data))
        keys = {key for panel in frozen for key in panel.queries["truth_key"].drop_nulls()}
        bank = DonorBank(data, keys)
        physical = Physical(bank, GraphStore(), a.measured_shift)
        if a.only != "fit":
            for panel in frozen:
                report[panel.name] = held(panel, bank, physical, a.out / panel.name)
                print(json.dumps({panel.name: report[panel.name]}), flush=True)
        del frozen
        if a.only != "held":
            report["fit"] = train(data, bank, physical, a.out / "fit")
            print(json.dumps({"fit": report["fit"]}), flush=True)
        report["admission"] = bank.audit
        report["drawn_graphs"] = physical.graph.binding
    receipt.write(a.out / "prepare.json", report | {"usage": scope.report()})


if __name__ == "__main__":
    main()
