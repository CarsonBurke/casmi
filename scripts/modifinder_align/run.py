"""Run the signed differential peak-shift and positional-isomer experiment."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import morgan_cache, pack_morgan, parse_adduct, tanimoto
from casmi.spectra import SpectrumStore
from scripts.modifinder_align.donors import Donor, DonorBank
from scripts.modifinder_align.edits import EditBook
from scripts.modifinder_align.panels import Panel, panels
from scripts.modifinder_align.peaks import PeakVotes, clean_index, compare_spectra, exact_mass, mass_tolerance, peak_votes
from scripts.modifinder_align.read import permutation, read_panel
from scripts.subspec.graphs import GraphBook

MIN_TANI = .40
N_TAKE = 8192
ROW = ["qid", "ik14"]


@dataclass(frozen=True, slots=True)
class SiteMap:
    donor: Donor
    cosine: float
    delta: float
    query_mz: float
    carrier: str
    votes: PeakVotes


class Fingerprints:
    def __init__(self, names: set[str | None]):
        keys = pl.Series(sorted(s for s in names if s), dtype=pl.String)
        source = morgan_cache()
        found = source.found(keys)
        indices, _, offsets = source.arrays()
        order = found["row"].to_numpy()
        self.rows = dict(zip(found["smiles"], range(len(found)), strict=True))
        self.bits = np.empty((len(found) + 1, 32), dtype=np.uint64)
        self.bits[-1] = 0
        for start in range(0, len(found), N_TAKE):
            chunk = order[start:start + N_TAKE]
            self.bits[start:start + len(chunk)] = pack_morgan(indices, offsets, chunk)
        self.audit = {"requested": len(keys), "cached": len(found), "generation": source.generation()}

    def compare(self, candidates: list[str | None], donors: list[str]) -> np.ndarray:
        c = [self.rows.get(s, -1) for s in candidates]
        d = [self.rows.get(s, -1) for s in donors]
        return tanimoto(self.bits[c], self.bits[d])


def empty_coverage(qid: int, admitted: int) -> dict:
    return {"qid": qid, "admitted_donors": admitted, "mass_shift_donors": 0,
            "raw_2x2_donors": 0, "native_order_donors": 0, "fragment_2x2_donors": 0,
            "covered": False, "shifted_peaks": 0, "unshifted_peaks": 0,
            "mass_delta": None, "ref_ordinal": None, "ref_key": None, "query_scan": None, "modcos": None}


def stage_sites(panel: Panel, neighbors: dict[int, list[Donor]], bank: DonorBank,
                book: GraphBook) -> tuple[dict, dict, pl.DataFrame]:
    query = SpectrumStore(panel.spectra)
    query_mode = pl.read_parquet(query.path / "meta.parquet", columns=["mode"])["mode"].to_numpy()
    clean_query, clean_ref = clean_index(query), clean_index(bank.store)

    @lru_cache(maxsize=8192)
    def has_order(donor: Donor) -> bool:
        return bank.drawn_order(donor, book)

    site_maps, donor_scores, coverage = {}, {}, []
    for qid in panel.queries["qid"]:
        donors = neighbors.get(qid, [])
        flags = empty_coverage(qid, len(donors))
        best = None
        similarities = {}
        for donor in donors:
            qr, dr = donor.query_row, donor.scan
            cosine, delta, qm, rm, carrier, q, r = compare_spectra(query, bank.store, qr, dr, clean_query, clean_ref)
            old = similarities.get(donor.key)
            if old is None or cosine > old[1]:
                similarities[donor.key] = (donor, cosine)
            if not carrier or not abs(delta) > .5 or query_mode[qr] != parse_adduct(carrier).mode:
                continue
            ion = parse_adduct(carrier)
            if not abs(ion.neutral_mass(rm) - exact_mass(donor.formula)) <= mass_tolerance(rm):
                continue
            flags["mass_shift_donors"] += 1
            if not has_order(donor):
                continue
            flags["native_order_donors"] += 1
            mol = book._get(donor.smiles)
            if mol is None:
                continue
            votes = peak_votes(q, r, delta, carrier, bank.fragment(donor), mol.mol.GetNumAtoms())
            if min(votes.matched) >= 2:
                flags["raw_2x2_donors"] += 1
            if min(votes.counts) < 2:
                continue
            flags["fragment_2x2_donors"] += 1
            if best is None or (-cosine, dr, qr) < (-best.cosine, best.donor.scan, best.donor.query_row):
                best = SiteMap(donor, cosine, delta, qm, carrier, votes)
        if best is not None:
            site_maps[qid] = best
            shift, direct = best.votes.counts
            flags.update(covered=True, shifted_peaks=shift, unshifted_peaks=direct,
                         mass_delta=best.delta, ref_ordinal=best.donor.scan, ref_key=best.donor.key,
                         query_scan=best.donor.query_row, modcos=best.cosine)
        donor_scores[qid] = tuple(similarities.values())
        coverage.append(flags)
    return site_maps, donor_scores, pl.DataFrame(coverage, infer_schema_length=None).cast(
        {"qid": pl.UInt32, "ref_ordinal": pl.Int64, "query_scan": pl.Int64, "mass_delta": pl.Float64})


def typed_permutation(mol, key: str) -> tuple[int, ...]:
    groups = defaultdict(list)
    for atom in mol.GetAtoms():
        label = atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetIsAromatic(), atom.IsInRing()
        groups[label].append(atom.GetIdx())
    rng = np.random.default_rng(int.from_bytes(key.encode("ascii"), "big"))
    result = np.arange(mol.GetNumAtoms())
    for ids in groups.values():
        result[ids] = rng.permutation(ids)
    return tuple(1 << int(i) for i in result)


def permute_site(mask: int, atom_map: tuple[int, ...]) -> int:
    return sum(bit for i, bit in enumerate(atom_map) if mask & (1 << i))


def candidate_scores(panel: Panel, maps: dict, spectral: dict, fps: Fingerprints, edits: EditBook) -> tuple[pl.DataFrame, dict]:
    columns = ["qid", "ik14", "key", "smiles", "formula"]
    table = panel.rows.select(columns).sort(ROW)
    evidence = []
    work = []
    drawings = {site.donor.smiles for site in maps.values()}
    for array in table.partition_by("qid", maintain_order=True):
        qid = array["qid"][0]
        standard = spectral[qid]
        focal = maps.get(qid)
        refs = [d.smiles for d, _ in standard]
        if focal is not None:
            refs.append(focal.donor.smiles)
        if refs:
            sim = fps.compare(array["smiles"].to_list(), refs)
        else:
            sim = np.empty((len(array), 0))
        neighbor = [None] * len(array)
        if standard:
            k = np.asarray([d.key for d, _ in standard])
            cosine = np.asarray([score for _, score in standard])
            values = sim[:, :len(standard)] * cosine
            admissible = np.asarray(array["key"].to_list())[:, None] != k
            values = np.where(admissible, values, np.nan)
            maxima = np.max(np.nan_to_num(values, nan=-1.), axis=1)
            neighbor = [float(s) if s >= 0. else None for s in maxima]
        for i, (_, ik14, key, smiles, formula) in enumerate(array.iter_rows()):
            row = {"qid": qid, "ik14": ik14, "neighbor_analog": neighbor[i]}
            if focal is not None:
                tani = float(sim[i, -1])
                row.update(ref_tani=tani, ref_ordinal=focal.donor.scan)
                ion = parse_adduct(focal.carrier)
                compatible = abs(ion.ion_mz(exact_mass(formula)) - focal.query_mz) <= mass_tolerance(focal.query_mz)
                if smiles and key != focal.donor.key and tani >= MIN_TANI and compatible:
                    work.append((len(evidence), smiles, focal))
                    drawings.add(smiles)
            evidence.append(row)
    book = GraphBook(drawings)
    permutations = {}
    for i, smiles, site in work:
        d = site.donor
        candidate = book._get(smiles)
        donor = book._get(d.smiles)
        if candidate is None or donor is None:
            continue
        edit = edits.compare(smiles, candidate.mol, d.smiles, donor.mol)
        if edit is None:
            continue
        if d.smiles not in permutations:
            permutations[d.smiles] = typed_permutation(donor.mol, d.key)
        shuffled = tuple(permute_site(x, permutations[d.smiles]) for x in edit.masks)
        evidence[i].update(localization=site.votes.score(edit.masks), site_shuffle=site.votes.score(shuffled),
                           edit_descriptor=edit.descriptor, edit_signature=edit.signature, mapped=True)
    schema = {"qid": pl.UInt32, "ik14": pl.String, "neighbor_analog": pl.Float64, "ref_tani": pl.Float64,
              "ref_ordinal": pl.Int64, "localization": pl.Float64, "site_shuffle": pl.Float64,
              "edit_descriptor": pl.String, "edit_signature": pl.String, "mapped": pl.Boolean}
    frame = pl.DataFrame(evidence, schema=schema).with_columns(pl.col("mapped").fill_null(False))
    return frame, {"screened_rows": len(work), "scored_rows": int(frame["mapped"].sum()),
                   "graph_bindings": book.cache_bindings, "graph_flags": dict(book.flags)}


def campaign(data: Path, output: Path) -> dict:
    work = list(panels(data))
    held = {k for p in work for k in p.queries["truth_key"].drop_nulls()}
    bank = DonorBank(data, held)
    edits = EditBook()
    audits, readouts, staged = {}, {}, {}
    for panel in work:
        neighbors = bank.neighbors(panel.name, panel.queries)
        donor_drawings = {d.smiles for entries in neighbors.values() for d in entries}
        donor_book = GraphBook(donor_drawings)
        maps, spectral, coverage = stage_sites(panel, neighbors, bank, donor_book)
        coverage.write_parquet(output / f"{panel.name}-coverage.parquet")
        draws = donor_drawings | set(panel.rows["smiles"].drop_nulls().unique())
        fp = Fingerprints(draws)
        evidence, scoring = candidate_scores(panel, maps, spectral, fp, edits)
        evidence.write_parquet(output / f"{panel.name}-site-scores.parquet")
        report, per_query, scores = read_panel(panel, evidence, coverage)
        per_query.write_parquet(output / f"{panel.name}-rr.parquet")
        if panel.name.startswith("np500-"):
            staged[panel.name] = panel, scores
        audits[panel.name] = scoring | {"fingerprints": fp.audit, "donor_graphs": donor_book.cache_bindings}
        readouts[panel.name] = report
        print(json.dumps({"panel": panel.name, "queries": len(panel.queries),
                          "covered": len(maps), "scored": scoring["scored_rows"]}), flush=True)
    perm = permutation(*staged["np500-table"], *staged["np500-table_perm"],
                       right_fit=readouts["np500-table"]["fusion"]["localization"])
    bindings = receipt.receipt(
        {"inputs": sorted(set(bank.inputs) | {i for p in work for i in p.inputs}),
         "scripts": sorted(Path(__file__).parent.glob("*.py")), "readouts": sorted(output.glob("*.parquet"))},
        {"donors": bank.audit, "scoring": audits, "panels": readouts, "permutation": perm},
    )
    return bindings


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        report = campaign(a.data.resolve(), a.out)
    receipt.write(a.out / "report.json", report | {"usage": scope.report()})
    print(json.dumps({"report": str(a.out / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
