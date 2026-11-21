"""Continuous, fragment-aligned transfer from measured spectral analogs.

Every shortlist key receives finite features. Analog molecules have connected <=2-cut
fragments; candidates have connected <=1-cut fragments. Transfer requires a fragment
or neutral-loss mass match AND atom-environment overlap within that matched subgraph.
Zero-mass-difference analogs are retained. There is no rank-score selection.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from casmi.analogs import _clean
from casmi.chem import parse_adduct
from casmi.fragments import MAX_ATOMS, enumerate_fragments
from casmi.metric import expected_rr, place
from casmi.receipt import file_digest
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
COLUMNS = ("ana_fwd_ll", "ana_fwd_shift_diff", "ana_frag_cov")
H = 1.00782503207
TOL = 0.02
SIGMA = 0.01
EPS = 0.25
RDLogger.DisableLog("rdApp.*")
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, includeRedundantEnvironments=True)


@njit(cache=True)
def _membership(mask, atom):
    return bool((mask[atom // 64] >> np.uint64(atom % 64)) & np.uint64(1))


@njit(cache=True)
def _fragment_masses(atom_mass, masks):
    mass = np.zeros(len(masks))
    for f in range(len(masks)):
        for a in range(len(atom_mass)):
            if _membership(masks[f], a):
                mass[f] += atom_mass[a]
    return mass


@lru_cache(maxsize=2048)
def molecule(smiles: str, cuts: int) -> tuple | None:
    """Exact weighted environment multisets, masks and unsaturated fragment masses.

    Attached hydrogens stay with their original heavy atom; hydrogen rearrangements
    are handled when matching analog peaks rather than by saturating broken bonds.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not 0 < mol.GetNumAtoms() <= MAX_ATOMS:
        return None
    n = mol.GetNumAtoms()
    pt = Chem.GetPeriodicTable()
    atom_mass = np.array([(pt.GetMassForIsotope(a.GetAtomicNum(), a.GetIsotope()) if a.GetIsotope()
                           else pt.GetMostCommonIsotopeMass(a.GetAtomicNum())) + a.GetTotalNumHs() * H
                          for a in mol.GetAtoms()])
    info = rdFingerprintGenerator.AdditionalOutput()
    info.AllocateBitInfoMap()
    _MORGAN.GetSparseCountFingerprint(mol, additionalOutput=info)
    env = np.zeros((2, n), np.uint64)
    base = np.zeros(n, np.uint64)
    for token, occurrences in info.GetBitInfoMap().items():
        for atom, radius in occurrences:
            if radius == 0:
                base[atom] = token
            elif radius <= 2:
                env[radius - 1, atom] = token
    for radius in range(2):
        env[radius] = np.where(env[radius] != 0, env[radius], base)
    order = np.argsort(env, axis=1).astype(np.int64)
    edges = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], np.int64).reshape(-1, 2)
    lo, hi, _, _, over = enumerate_fragments(n, edges[:, 0].copy(), edges[:, 1].copy(), cuts, 8192)
    if over:
        raise ValueError(f"fragment enumeration overflow ({cuts} cuts): {smiles}")
    masks = np.column_stack((lo, hi))
    mass = _fragment_masses(atom_mass, masks)
    return float(atom_mass.sum()), atom_mass, env, order, mass, masks


@njit(cache=True)
def overlap(a, amask, b, bmask, complement=False):
    """Mass-weighted multiset Dice of radius-1/2 atoms in two matched subgraphs.

    Exact token counts avoid the global-environment ambiguity of P9. Complements
    compare the leaving neutral losses rather than the retained charged fragments.
    """
    total = 0.0
    for radius in range(2):
        i, j, intersection, ma, mb = 0, 0, 0.0, 0.0, 0.0
        for atom in range(len(a[1])):
            if _membership(amask, atom) != complement:
                ma += a[1][atom]
        for atom in range(len(b[1])):
            if _membership(bmask, atom) != complement:
                mb += b[1][atom]
        while i < len(a[1]) and j < len(b[1]):
            ia, ib = a[3][radius, i], b[3][radius, j]
            if _membership(amask, ia) == complement:
                i += 1
                continue
            if _membership(bmask, ib) == complement:
                j += 1
                continue
            ea, eb = a[2][radius, ia], b[2][radius, ib]
            if ea == eb:
                intersection += min(a[1][ia], b[1][ib])
                i += 1
                j += 1
            elif ea < eb:
                i += 1
            else:
                j += 1
        if ma + mb > 0:
            total += 2 * intersection / (ma + mb)
    return 0.5 * total


@njit(cache=True)
def transfer(candidate, analog, offsets, matches):
    """Maximum verified retained/lost-subgraph overlap for each analog peak.

    A peak can have several hydrogen-shift/fragment explanations. Taking their
    maximum avoids rewarding structures merely for the count of explanations.
    """
    out = np.zeros((len(offsets) - 1, 2))
    for p in range(len(out)):
        for k in range(offsets[p], offsets[p + 1]):
            af = matches[k]
            for cf in range(len(candidate[4])):
                if abs(candidate[4][cf] - analog[4][af]) < 0.01:
                    out[p, 0] = max(out[p, 0], overlap(candidate, candidate[5][cf], analog, analog[5][af]))
                if abs(candidate[0] - candidate[4][cf] - analog[0] + analog[4][af]) < 0.01:
                    out[p, 1] = max(out[p, 1], overlap(candidate, candidate[5][cf], analog, analog[5][af], True))
    return out


def peak_matches(analog: tuple, peaks: np.ndarray, precursor: float) -> tuple[np.ndarray, np.ndarray]:
    """Match through the precursor's empirical ion delta and +-2 neutral H.

    Only singly charged spectra are accepted by the caller. This preserves the
    adduct offset without confusing neutral fragment mass with measured m/z.
    """
    offset, indices = [0], []
    delta = precursor - analog[0]
    for mz in peaks[:, 0]:
        error = np.abs(analog[4][:, None] + delta + H * np.arange(-2, 3)[None] - mz)
        indices.extend(np.flatnonzero(error.min(1) <= TOL))
        offset.append(len(indices))
    return np.array(offset, np.int64), np.array(indices, np.int64)


def _peaks(store: SpectrumStore, row: int) -> np.ndarray:
    peaks = _clean(*store.peaks(row), float(store.precursor_mz[row])).astype(np.float64)
    if len(peaks):
        peaks[:, 1] = np.sqrt(peaks[:, 1])
        peaks[:, 1] /= peaks[:, 1].sum()
    return peaks


def _peak_map(query: np.ndarray, analog: np.ndarray, shift: float, mass_range: float) -> np.ndarray:
    error = query[:, 0, None] - analog[None, :, 0] - shift
    # A smooth Gaussian evaluated only within the declared matching tolerance.
    return np.where(np.abs(error) <= TOL,
                    mass_range / (SIGMA * np.sqrt(2 * np.pi) * math.erf(TOL / (SIGMA * np.sqrt(2))))
                    * np.exp(-0.5 * (error / SIGMA) ** 2), 0.0)


def score_query(job: tuple) -> tuple[int, np.ndarray, dict]:
    qid, candidates, query_spectra, analog_rows = job
    out = np.zeros((len(candidates), 3))
    analogs = []
    for smiles, sim, peaks, precursor, adduct in analog_rows:
        rep = molecule(smiles, 2)
        if rep is not None and len(peaks):
            offsets, matches = peak_matches(rep, peaks, precursor)
            analogs.append((rep, sim, peaks, adduct, offsets, matches))
    usable = [q for q in query_spectra if len(q[0]) and any(a[3] == q[2] for a in analogs)]
    if not usable:
        return qid, out, {"usable": False, "invalid_candidates": 0, "isomer_analogs": 0}
    # Matrices depend on candidate formula/mass, not its structure. Most shortlist
    # rows share a formula; cache them once per distinct exact neutral mass.
    maps = {}
    invalid = 0
    for i, (smiles, _mass) in enumerate(candidates):
        candidate = molecule(smiles, 1)
        if candidate is None:
            invalid += 1
            continue
        key = round(candidate[0], 7)
        if key not in maps:
            spec_maps = []
            for qp, precursor, adduct in usable:
                active = [(j, a) for j, a in enumerate(analogs) if a[3] == adduct]
                z = sum(a[1] ** 2 for _, a in active)
                parts, baseline = [], np.zeros(len(qp))
                for index, a in active:
                    u = _peak_map(qp, a[2], 0.0, precursor)
                    same_mass = abs(candidate[0] - a[0][0]) < 1e-8
                    s = u if same_mass else _peak_map(qp, a[2], candidate[0] - a[0][0], precursor)
                    weights = a[2][:, 1] * a[1] ** 2 / z
                    baseline += u @ weights
                    parts.append((index, u, s, weights, same_mass))
                spec_maps.append((qp[:, 1], baseline, parts))
            maps[key] = spec_maps
        tr = [transfer(candidate, a[0], a[4], a[5]) for a in analogs]
        ll = diff = cov = 0.0
        for qw, baseline, parts in maps[key]:
            density, verified = np.zeros(len(qw)), np.zeros(len(qw), bool)
            transferred_mass = 0.0
            for index, u, s, weights, same_mass in parts:
                t = tr[index]
                # d=0 channels coincide: max prevents counting the same empirical
                # peak twice. Distinct channels share at most unit peak mass.
                norm = 1 / np.maximum(1.0, t[:, 0] + t[:, 1])
                tu, ts = t[:, 0] * norm, t[:, 1] * norm
                if same_mass:
                    tu, ts = np.maximum(t[:, 0], t[:, 1]), np.zeros(len(t))
                density += u @ (weights * tu) + s @ (weights * ts)
                transferred_mass += float(weights @ (tu + ts))
                verified |= (u[:, t[:, 0] > 0.5].sum(1) + s[:, t[:, 1] > 0.5].sum(1)) > 0
            # Untransferred empirical intensity becomes uniform background. This
            # keeps a normalized spectrum instead of penalizing missing mass twice.
            value = float(qw @ np.log(EPS + (1 - EPS) * (density + 1 - transferred_mass)))
            ll += value
            diff += value - float(qw @ np.log(EPS + (1 - EPS) * baseline))
            cov += float(qw @ verified)
        out[i] = ll / len(usable), diff / len(usable), cov / len(usable)
    isomers = sum(abs(a[0][0] - candidates[0][1]) < 0.5 for a in analogs)
    return qid, out, {"usable": True, "invalid_candidates": invalid, "isomer_analogs": isomers}


def diagnostics(short: pl.DataFrame, extra: pl.DataFrame, query: pl.DataFrame, usable: set[int]) -> dict:
    t = short.select("qid", "ik14", "formula", "is_true", "rank_score").join(extra, on=["qid", "ik14"])
    rows = []
    for name in COLUMNS:
        for group in t.partition_by("qid", "formula", maintain_order=True):
            truth = group.filter("is_true")
            rival = group.filter(~pl.col("is_true")).sort("rank_score", descending=True).head(1)
            if not truth.height or not rival.height:
                continue
            best = truth[name].max()
            negatives = group.filter(~pl.col("is_true"))[name].to_numpy()
            better, tied = (int(m.sum()) for m in place(negatives, best))
            lost, level = place(rival[name].item(), best)  # the rival above the truth, or level with it
            rows.append((group["qid"][0], name, float(expected_rr(np.array([better]), np.array([tied]))[0]),
                         float(~lost & ~level) + 0.5 * float(level), float(level)))
    d = pl.DataFrame(rows, schema=["qid", "feature", "rr25", "pairwin", "tie"], orient="row").cast({"qid": pl.UInt32})
    d = d.join(query.select("qid", "pool", "cls"), on="qid").with_columns(pl.col("qid").is_in(usable).alias("usable"))
    return {"tie_definition": "scores within casmi.metric.TIE_RTOL x max(1, |truth|); rival selected by cached A3 OOF rank_score within truth formula",
            "rr_definition": "expected-tie RR@25; truth-present formula groups with at least one false rival",
            "all": d.group_by("feature").agg(pl.len().alias("n"), pl.col("rr25", "pairwin", "tie").mean()).to_dicts(),
            "usable_analogs": d.filter("usable").group_by("feature").agg(pl.len().alias("n"), pl.col("rr25", "pairwin", "tie").mean()).to_dicts(),
            "cells": d.group_by("pool", "cls", "feature").agg(pl.len().alias("n"), pl.col("rr25", "pairwin", "tie").mean()).to_dicts()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shortlist", type=Path, default=SHORT)
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/refactor_20261106/analog_forward_extra.parquet")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--min-sim", type=float, default=0.35)
    ap.add_argument("--max-analogs", type=int, default=8)
    args = ap.parse_args()
    started = time.monotonic()
    short = pl.read_parquet(args.shortlist, columns=["qid", "ik14", "smiles", "mono", "formula", "is_true", "rank_score"])
    assert short.select("qid", "ik14").unique().height == short.height
    queries = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid")
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"]).cast({"mol_id": pl.Int64})
    analogs = (pl.read_parquet(ROOT / "data/eval_v2/analogs_rows.parquet").filter(pl.col("sim") >= args.min_sim)
               .sort(["qid", "sim"], descending=[False, True]).group_by("qid", maintain_order=True).head(args.max_analogs)
               .join(structures, on="mol_id"))
    by_analog = {k[0]: v for k, v in analogs.partition_by("qid", as_dict=True).items()}
    by_query = {r["qid"]: r for r in queries.iter_rows(named=True)}
    store = SpectrumStore()
    # Existing analog index is polarity-safe. Here additionally require identical
    # adducts; multicharged ions need a different neutral-mass to m/z transform.
    singly = {i for i, text in enumerate(store.adducts.names)
              if (adduct := parse_adduct(text)) is not None and abs(adduct.charge) == 1 and adduct.n_mol == 1}
    work, pieces = [], []
    for (qid,), candidates in short.partition_by("qid", as_dict=True, maintain_order=True).items():
        q = by_query[qid]
        qs = [(_peaks(store, int(s)), float(store.precursor_mz[s]), int(store.adduct_id[s]))
              for s in q["spectra"] if int(store.adduct_id[s]) in singly]
        ar = []
        if qid in by_analog:
            for a in by_analog[qid].iter_rows(named=True):
                s = a["lib_row"]
                if int(store.adduct_id[s]) in singly:
                    ar.append((a["smiles"], a["sim"], _peaks(store, s), float(store.precursor_mz[s]), int(store.adduct_id[s])))
        work.append((qid, list(candidates.select("smiles", "mono").iter_rows()), qs, ar))
        pieces.append(candidates.select("qid", "ik14"))
    print(f"full shortlist: {short.height} rows, {len(work)} queries; analog preparation {time.monotonic()-started:.1f}s", flush=True)
    usable, counts = set(), []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("forkserver")) as pool:
        outputs = []
        for i, (qid, values, count) in enumerate(pool.map(score_query, work, chunksize=1)):
            outputs.append(pieces[i].with_columns([pl.Series(c, values[:, j]) for j, c in enumerate(COLUMNS)]))
            counts.append(count)
            if count["usable"]:
                usable.add(qid)
            if i % 100 == 0:
                print(f"{i}/{len(work)} queries {time.monotonic()-started:.1f}s", flush=True)
    extra = pl.concat(outputs)
    assert extra.height == short.height and extra.select(pl.col(COLUMNS).is_finite().all()).row(0) == (True,) * 3
    assert extra.select(pl.sum_horizontal(pl.col(COLUMNS).null_count())).item() == 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    extra.write_parquet(args.out)
    report = diagnostics(short, extra, queries, usable)
    report.update(rows=extra.height, queries=len(work), usable_queries=len(usable),
                  invalid_candidates=sum(c["invalid_candidates"] for c in counts),
                  isomer_analogs=sum(c["isomer_analogs"] for c in counts),
                  elapsed_seconds=time.monotonic() - started, null_fraction=0.0,
                  protocol={"min_sim": args.min_sim, "max_analogs": args.max_analogs,
                            "candidate_cuts": 1, "analog_cuts": 2, "sigma_da": SIGMA,
                            "peak_tolerance_da": TOL, "fragment_mass_tolerance_da": 0.01,
                            "overlap": "mass-weighted mean radius1/radius2 multiset Dice", "eps": EPS,
                            "acquisition_denominator": "mean over matching-adduct query acquisitions with usable analogs",
                            "untransferred_mass": "uniform background", "kernel": "normalized truncated Gaussian"},
                  sources={str(path.relative_to(ROOT)): file_digest(path)
                           for path in (args.shortlist, ROOT / "data/splits/queries.parquet",
                                        ROOT / "data/eval_v2/analogs_rows.parquet",
                                        ROOT / "data/corpus/structures.parquet")})
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
