"""Read added peak support on fixed heavy V4 likelihood truth–rival drawing pairs."""

from __future__ import annotations

import argparse
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
import numpy as np
import polars as pl
import torch

from casmi import fragments, receipt, usage
from casmi.cache import generation_of
from casmi.chem import (
    ELECTRON,
    ELEMENT_INDEX,
    ELEMENT_MASSES,
    ELEMENTS,
    formula_mass,
    formula_vector,
    parse_formula,
)
from casmi.compile_cache import grant
from casmi.e2s import gpumatch
from casmi.e2s.kpack import PackedSpectra, source_of
from casmi.e2s.ktrain import keys_of
from casmi.forward import kinetics
from casmi.forward.data import I_H, I_O, MATCH_ABS, MATCH_PPM
from casmi.forward.isotopes import ISOTOPES
from casmi.molstore import MAX_FRAGMENTS, unique_formulas
from casmi.omni.evaluate import count_basis
from casmi.spectra import SpectrumStore
from casmi.structure import graph
from scripts.iso_rag import h1_edge_physics as native_edge
from scripts.iso_rag.c1_census import checked, read
from scripts.omni_np.evaluate import (
    ID,
    NP500,
    SIMDATA,
    acquisitions_match,
    frozen_panel,
    join_score,
    score_path,
)
from scripts.omni_np.v5_diagnose import V4

PANELS = {"h1": (native_edge.PACK, "h1-compact"),
          "np500": (Path("tmp/omni_np_20261124/eval/np500-db/right"), "np500-native")}
MOTIFS = {"co": "CO", "co2": "CO2", "nh3": "H3N", "ch3oh": "CH4O"}
LOSS_COUNTS = {label: formula_vector(parse_formula(formula)) for label, formula in MOTIFS.items()}
ARMS = ("third", *MOTIFS, "loss", "union")
LABILE, MAX_THIRD = 16, 512
I_C, I_N = ELEMENT_INDEX["C"], ELEMENT_INDEX["N"]
MASS_GATE, HEAVIEST = 550, 650


def select_pairs(rows: pl.DataFrame) -> pl.DataFrame:
    finite = rows.filter(pl.col("ok") & pl.col("row").ge(0) & pl.col("ll").is_finite())
    rank = finite.sort(["qid", "ll", "ik14", "row"], descending=[False, True, False, False])
    truth = rank.filter("is_true").unique("qid", keep="first", maintain_order=True)
    rivals = rank.filter(~pl.col("is_true")).join(
        truth.select("qid", truth_key="mkey", truth_formula="formula"), on="qid", validate="m:1"
    ).filter(pl.col("mkey") != pl.col("truth_key")).with_columns(
        same_formula=pl.col("formula") == pl.col("truth_formula")
    ).sort(["qid", "same_formula", "ll", "ik14", "row"], descending=[False, True, True, False, False])
    rivals = rivals.unique("qid", keep="first", maintain_order=True)
    cols = [*ID, "row", "mkey", "smiles", "formula", "ll"]
    pairs = truth.select(*cols).join(rivals.select(*cols, "same_formula"), on="qid", suffix="_rival", validate="1:1")
    return pairs.sort("qid")


def panel_inputs(data: Path, name: str):
    relative, release = PANELS[name]
    pack = data / relative
    frozen, roster = frozen_panel(data / SIMDATA / release)
    build = pack / "build.json"
    info = read(build)
    table, query_path = pack / "table.parquet", pack / "queries.parquet"
    checked(frozen, info["inputs"]["panel"])
    checked(roster if name == "h1" else query_path, info["inputs"]["queries"])
    view = pl.read_parquet(table)
    base = pl.read_parquet(frozen, columns=[*ID, "mkey", "is_true", "smiles"])
    keys = [*ID, "mkey", "is_true"]
    if not view.select(keys).sort(ID).equals(base.select(keys).sort(ID)):
        raise ValueError(f"{name}: packed candidate IDs differ from the frozen release")
    base = base.join(view.select(*ID, "row", "ok"), on=ID, validate="1:1")
    q = pl.read_parquet(query_path).sort("qid")
    raw = Path(info["store"])
    if not raw.is_absolute() and raw.parts[0] == "data":
        raw = data.joinpath(*raw.parts[1:])
    if name == "h1":
        decor = data / native_edge.ARCHIVE
        values = pl.read_parquet(decor, columns=[*ID, "smiles", "query_mass", "formula"])
        base = base.join(values.drop("query_mass"), on=[*ID, "smiles"], how="left", validate="1:1")
        masses = values.select("qid", mass="query_mass").unique()
        acquisitions_match(pl.read_parquet(roster), q, raw)
        for key, path in (("spectrum_release", raw / "meta.parquet"), ("adducts", raw / "adducts.txt")):
            checked(path, info["inputs"][key])
    else:
        historical = data / NP500 / "table"
        checked(historical / "table.parquet", info["inputs"]["table"])
        archived = pl.read_parquet(historical / "table.parquet", columns=[*ID, "row", "formula", "ok"])
        projection = view.select(*ID, "row", "formula", "ok")
        if (not projection.equals(projection.select(ID).join(archived, on=ID, validate="1:1", maintain_order="left"))
                or any((pack / entry).resolve() != (historical / entry).resolve() for entry in ("packed", "spectra"))):
            raise ValueError("NP500 signed candidate row and array projection changed")
        decor = data / NP500 / "query_list.parquet"
        queries = pl.read_parquet(decor, columns=["qid", "formula"])
        masses_by_formula = {f: formula_mass(parse_formula(f)) for f in queries["formula"].unique()}
        masses = queries.select("qid", pl.col("formula").replace_strict(masses_by_formula).alias("mass"))
        base = base.join(view.select(*ID, "formula"), on=ID, validate="1:1")
        if (not q.equals(pl.read_parquet(data / NP500 / "table/queries.parquet").sort("qid"))
                or not q.select("qid").equals(pl.read_parquet(roster, columns=["qid"]).sort("qid"))):
            raise ValueError("NP500 signed right-spectrum acquisition bags changed")
    if base["formula"].null_count():
        raise ValueError(f"{name}: frozen formula decorations do not identify all drawings")
    score, metadata = score_path(pack, "omni-v4-clean", V4)
    heavy = masses.filter(pl.col("mass") >= MASS_GATE)
    paired = select_pairs(join_score(base, score, "ll", "ll").join(heavy.select("qid"), on="qid", how="semi"))
    pairs = (paired.join(heavy, on="qid", validate="1:1")
             .join(q.select("qid", "spectra"), on="qid", validate="1:1").sort("qid"))
    original = SpectrumStore(raw)
    count_json, edges = pack / "count.json", pack / "edges.npz"
    count = read(count_json)
    if count["basis"] != count_basis(pack, tuple(original.adducts.names)):
        raise ValueError(f"{name}: signed native edges do not address this exact pack")
    native = PackedSpectra.load(pack / "spectra")
    for field in ("adduct_id", "precursor_mz"):
        if not np.array_equal(getattr(native, field)[native.kept], getattr(original, field)[native.kept], equal_nan=True):
            raise ValueError(f"{name}: frozen {field} differs from raw")
    return pack, original, native, pairs, len(heavy), [
        frozen, roster, build, table, query_path, decor, score, metadata, V4, count_json, edges,
        raw / "meta.parquet", raw / "adducts.txt",
    ] + ([data / NP500 / "table" / filename for filename in ("queries.parquet", "table.parquet")]
         if name == "np500" else [])


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def mask_of(atoms):
    return sum(1 << int(i) for i in atoms)


@numba.njit(cache=True)
def bounded_third(n, b_u, b_v, labile, cap):
    """Enumerate exact three-edge boundaries with at least two selected labile bonds."""
    adj = fragments._adjacency(n, b_u, b_v)
    labels = fragments.cut_labels(n, b_u, b_v)
    lo, hi = np.empty(cap, np.uint64), np.empty(cap, np.uint64)
    cuts = np.empty(cap, np.int8)
    witnesses = np.empty((cap, 3), np.int16)
    cut = np.empty(3, np.int64)
    is_labile = np.zeros(len(b_u), np.bool_)
    is_labile[labile] = True
    count = tested = 0
    for p in range(len(labile)):
        a = labile[p]
        for q in range(p + 1, len(labile)):
            b = labile[q]
            for c in range(len(b_u)):
                if c in (a, b) or (is_labile[c] and c < b):
                    continue
                tested += 1
                if labels[a] ^ labels[b] ^ labels[c]:
                    continue
                cut[0], cut[1], cut[2] = min(a, c), max(min(b, c), a), max(b, c)
                count, full = fragments._cut_components(n, adj, b_u, b_v, cut, 3, lo, hi, cuts, witnesses, count)
                if full:
                    return lo[:count], hi[:count], tested, True
    return lo[:count], hi[:count], tested, False


def graph_products(atom, bonds, bond_feat, native_lo, native_hi, cuts, formulas, restore):
    """Return neutral product compositions for independent native-cut and restored-cut arms."""
    neighbors = [dict() for _ in atom]
    for (u, v), (order, _, _) in zip(bonds.tolist(), bond_feat.tolist(), strict=True):
        neighbors[u][v] = neighbors[v][u] = order
    adj = [mask_of(x) for x in neighbors]
    h = atom[:, graph.HS]
    element = atom[:, 0]
    candidates = []
    carbonyls = set()
    for a, row in enumerate(atom):
        if row[0] == I_C and not row[4]:
            oxygen = [b for b, order in neighbors[a].items() if element[b] == I_O and order == 2 and len(neighbors[b]) == 1]
            for b in oxygen:
                carbonyls.add(a)
                candidates.append(("co", (a, b)))
                for c, order in neighbors[a].items():
                    if c != b and element[c] == I_O and order == 1:
                        candidates.append(("co2", (a, b, c)))
        if row[0] == I_N and not row[4] and h[a] in (2, 3):
            candidates.append(("nh3", (a,)))
        if row[0] == I_O and not row[4]:
            for b, order in neighbors[a].items():
                if element[b] == I_C and order == 1 and not atom[b, 4] and h[a] + h[b] in (3, 4):
                    candidates.append(("ch3oh", (a, b)))

    # A pendant group has one retained anchor. NH3/CH3OH may take an H from a neighboring C with
    # an available single bond to the anchor. A formyl/carboxyl OH H can occupy the freed anchor valence.
    motifs = defaultdict(list)
    for label, removed in candidates:
        removed_mask = mask_of(removed)
        h_diff = int(LOSS_COUNTS[label][I_H]) - sum(int(h[a]) for a in removed)
        gains_h = h_diff == 1 and label in ("nh3", "ch3oh")
        gives_h = h_diff == -1 and ((label == "co" and h[removed[0]] == 1)
                                    or (label == "co2" and h[removed[2]] == 1))
        if h_diff and not (gains_h or gives_h):
            continue
        external = [(inside, a, order) for inside in removed for a, order in neighbors[inside].items()
                    if a not in removed]
        outside = mask_of({a for _, a, _ in external})
        for inside, anchor, order in external:
            if order != 1 or sum(a == anchor for _, a, _ in external) != 1:
                continue
            donors = mask_of(b for b, typ in neighbors[anchor].items()
                             if b not in removed and typ == 1 and element[b] == I_C and not atom[b, 4] and h[b] > 0)
            if h_diff and (element[anchor] != I_C or atom[anchor, 4] or (gains_h and not donors)):
                continue
            # A native cut endpoint may touch the departing atom, its anchor, or one bond from either.
            site_atoms = adj[inside] | adj[anchor] | (1 << inside) | (1 << anchor)
            for site in indices(site_atoms):
                motifs[site].append((label, removed_mask, outside, 1 << anchor, donors if gains_h else 0))
    result = {arm: set() for arm in ("third", *MOTIFS)}
    witness = defaultdict(set)
    for low, high, cut, formula in zip(native_lo, native_hi, cuts, formulas, strict=True):
        if cut[0] < 0 or not motifs:
            continue
        endpoints = mask_of({int(a) for b in cut if b >= 0 for a in bonds[b]})
        available = {m for a in indices(endpoints) for m in motifs.get(a, ())}
        if not available:
            continue
        parent = int(low) | (int(high) << 64)
        for label, removed, outside, anchor, donor in available:
            if parent & removed != removed or parent & outside != anchor or (donor and not (parent & donor)):
                continue
            counts = formula - LOSS_COUNTS[label]
            if np.any(counts < 0):
                raise ValueError("concrete witness subtracts atoms absent from its registered fragment formula")
            result[label].add(tuple(int(x) for x in counts))
            witness[label].add((parent, removed, anchor, bool(donor)))

    tried, cap_hit = 0, False
    if restore:
        # Two of the three cuts must come from the highest-priority non-ring single bonds.
        # Heteroatom bonds precede carbonyl-adjacent C–C and frozen bond order breaks ties.
        priority = []
        for b, ((u, v), (order, _, ring)) in enumerate(zip(bonds.tolist(), bond_feat.tolist(), strict=True)):
            if order != 1 or ring:
                continue
            tier = 0 if element[u] != I_C or element[v] != I_C else int(u not in carbonyls and v not in carbonyls) + 1
            if tier < 2:
                priority.append((tier, b))
        labile = np.asarray(sorted(b for _, b in sorted(priority)[:LABILE]), np.int16)
        if len(labile) >= 2:
            lo, hi, tried, cap_hit = bounded_third(len(atom), bonds[:, 0], bonds[:, 1], labile, MAX_THIRD)
            if len(lo):
                counts = fragments.fragment_formulas(lo, hi, element, h, len(ELEMENTS), I_H)
                result["third"].update(tuple(int(x) for x in vec) for vec in counts)
                witness["third"].update(zip(lo, hi, strict=True))
    return result, {f"{arm}_sites": len(witness[arm]) for arm in result} | {"third_tested": tried, "third_cap": cap_hit}


def complete_three_cut(atom, bonds):
    """Return the exact three-cut route arrays for a native fallback drawing."""
    ends = bonds.astype(np.int64, copy=False)
    # At most k+1 components per cut, and at most n at zero cuts. This is a proof of capacity,
    # not a new sampling threshold. The enumerator internally tightens it using cut-space labels.
    capacity = len(atom) + sum((k + 1) * math.comb(len(ends), k) for k in range(1, 4))
    lo, hi, depth, cuts, overflow = fragments.enumerate_fragments(len(atom), ends[:, 0], ends[:, 1], 3, capacity)
    if overflow or len(lo) <= MAX_FRAGMENTS:
        raise ValueError("packed two-cut fallback is inconsistent with complete three-cut geometry")
    third = depth == 3
    lo, hi, cuts = lo[third], hi[third], cuts[third]
    formulas = fragments.fragment_formulas(lo, hi, atom[:, 0].astype(np.int64), atom[:, graph.HS].astype(np.int64),
                                           len(ELEMENTS), I_H)
    return lo, hi, cuts, formulas, len(depth)


def restored_formula_rows(atom, bonds, original):
    """Return the distinct exact three-cut compositions dropped by the native fallback."""
    _, _, _, formulas, full_paths = complete_three_cut(atom, bonds)
    distinct, index = unique_formulas(np.concatenate([original, formulas]))
    missing = np.ones(len(distinct), dtype=bool)
    missing[index[:len(original)]] = False
    return distinct[missing], {"full_paths": full_paths, "third_paths": len(formulas),
                               "full_formulas": len(distinct), "new_formulas": int(missing.sum())}


class PackedProducts:
    """Read graph-local witnesses directly over the signed pack's selected rows."""

    def __init__(self, path, pairs, require_generation=True, complete=False):
        self.complete = complete
        names = ("atom_feat", "atom_off", "bond_feat", "bond_off", "bonds", "frag_cut_bonds", "frag_off",
                 "frag_lo", "frag_hi", "status", "frag_formula", "frag_cuts", "formula_off", "formulas", "formula_mass")
        self.arrays = {name: np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in names}
        self.base = native_edge.Drawings(path)
        source = source_of(path)
        if source is None and require_generation:
            raise ValueError(f"{path}: packed candidate rows have no shared store generation")
        if source is not None and (source[1] is None or source[1] != generation_of(source[0])):
            raise ValueError(f"{path}: packed candidate rows lost their shared store generation")
        self.source, self.generation, self.source_rows = source or (None, None, None)
        self.exact = {}
        self.product_cache = {}
        self.sha = hashlib.sha256()
        ids = pl.concat([pairs.select("row", "smiles"), pairs.select(row="row_rival", smiles="smiles_rival")]).unique()
        # Packed H<4 and charge in (-2,2) are exact. Resolve only ambiguous rows in the shared drawn-graph cache.
        ambiguous = []
        for row, smiles in ids.iter_rows():
            atom, _, _ = self.graph(row)
            if np.any((atom[:, graph.HS] == 4) | np.isin(atom[:, graph.CHARGE], [0, 4])):
                ambiguous.append((row, smiles))
        if ambiguous:
            want = pl.DataFrame(ambiguous, schema=["packed", "smiles"], orient="row")
            cache = graph.graph_cache()
            found = cache.found(want["smiles"])
            cols = cache.columns()
            for row, _, exact in want.join(found, on="smiles", validate="m:1").iter_rows():
                a, b = cols["atom_off"][exact:exact + 2]
                u, v = cols["bond_off"][exact:exact + 2]
                atoms, bonds, features = self.graph(row)
                resolved = cols["atom"][a:b]
                if (np.array_equal(graph.clipped(resolved), atoms) and np.array_equal(cols["bond"][u:v], bonds)
                        and np.array_equal(cols["bond_feat"][u:v], features)):
                    self.exact[row] = resolved
        self.ambiguous = {row for row, _ in ambiguous}

    def graph(self, row):
        a, b = self.arrays["atom_off"][row:row + 2]
        u, v = self.arrays["bond_off"][row:row + 2]
        return self.arrays["atom_feat"][a:b], self.arrays["bonds"][u:v], self.arrays["bond_feat"][u:v]

    def candidate(self, row):
        if row not in self.product_cache:
            atoms, bonds, features = self.graph(row)
            mass, formulas, _ = self.base.candidate(row)
            a, b = self.arrays["frag_off"][row:row + 2]
            cuts, lo, hi, formula_idx = (self.arrays[name][a:b] for name in (
                "frag_cut_bonds", "frag_lo", "frag_hi", "frag_formula"))
            status = int(self.arrays["status"][row])
            linked = self.source_rows[row] if self.source_rows is not None else -1
            self.sha.update(np.asarray([row, status, linked], np.int64).tobytes())
            for field in (atoms, bonds, features, formulas, mass, cuts, lo, hi, formula_idx,
                          self.arrays["frag_cuts"][a:b]):
                self.sha.update(field.tobytes())
            if status not in (0, 1) or (status == 1 and (cuts[:, 2] >= 0).any()):
                raise ValueError(f"packed row {row} has inconsistent status and native cut depth")
            if row in self.exact:
                atoms = self.exact[row]
            else:
                atoms = atoms.copy()
                atoms[:, graph.CHARGE] -= 2
            available = row not in self.ambiguous or row in self.exact
            available = available and not atoms[:, graph.CHARGE].any()
            if available:
                precursor = np.bincount(atoms[:, 0], minlength=len(ELEMENTS))
                precursor[I_H] += atoms[:, graph.HS].sum()
                if not np.array_equal(precursor, formulas[-1]):
                    raise ValueError(f"packed atom/H composition disagrees with native precursor in row {row}")
            if self.complete:
                if available and status == 1:
                    restored, meta = restored_formula_rows(atoms, bonds, formulas)
                else:
                    restored = formulas[:0]
                    meta = {"full_paths": len(lo), "third_paths": 0, "full_formulas": len(formulas), "new_formulas": 0}
                ions = {"complete": restored}
            elif available:
                ions, meta = graph_products(atoms, bonds, features, lo, hi, cuts, formulas[formula_idx], status == 1)
            else:
                ions = {arm: set() for arm in ("third", *MOTIFS)}
                meta = {f"{arm}_sites": 0 for arm in ions} | {"third_tested": 0, "third_cap": False}
            self.sha.update(atoms.tobytes())
            self.product_cache[row] = (ions, formulas, meta | {"status": status, "geometry_available": available})
        return self.product_cache[row]


class RestoredDrawings:
    """Only the formula rows that disappeared when the cap forced a lower cut depth."""

    def __init__(self, products):
        self.products = products
        self.cache = {}

    def candidate(self, row):
        if row not in self.cache:
            formulas = self.products.candidate(row)[0]["complete"]
            self.cache[row] = (formulas @ ELEMENT_MASSES, formulas, np.full(len(formulas), 3, dtype=np.int16))
        return self.cache[row]


def novel_ions(products, formulas, charge, carrier):
    """Deduplicate exact charged monoisotopic compositions, including every native item's charge and loss."""
    proton = np.zeros(len(ELEMENTS), np.int16)
    proton[I_H] = charge
    deltas = [proton] if carrier is None else [proton, np.asarray(carrier, np.int16)]
    shifts, waters, kinds = (x.numpy() for x in gpumatch.columns("cpu", torch.int16))
    inverse = []
    for shift, water, kind in zip(shifts, waters, kinds, strict=True):
        if kind < len(deltas):
            transform = deltas[kind].copy()
            transform[I_H] += shift - 2 * water
            transform[I_O] -= water
            inverse.append((transform, int(water)))
    base = {row.tobytes() for row in np.asarray(formulas, np.int16)}
    main = {}
    occupied = {}
    for arm, new in products.items():
        keep = set()
        for neutral in new:
            for delta in deltas:
                charged = np.asarray(neutral, np.int16) + delta
                if (charged < 0).any():
                    continue
                key = charged.tobytes()
                if key not in occupied:
                    occupied[key] = False
                    for transform, water in inverse:
                        parent = charged - transform
                        if parent[I_O] >= water and parent.tobytes() in base:
                            occupied[key] = True
                            break
                if not occupied[key]:
                    keep.add(key)
        main[arm] = keep
    main["loss"] = set().union(*(main[arm] for arm in MOTIFS))
    main["union"] = main["loss"] | main["third"]
    return {arm: np.asarray(sorted(float(np.frombuffer(key, np.int16) @ ELEMENT_MASSES) - charge * ELECTRON
                                   for key in main[arm]), np.float64) for arm in main}


def observed(products, mz, precursor, ppm, absolute):
    tol = np.maximum(mz * (ppm * 1e-6), absolute)
    cap = precursor + max(precursor * MATCH_PPM * 1e-6, MATCH_ABS)
    left = np.searchsorted(products, np.maximum(np.nextafter(1.0, np.inf), mz - tol))
    right = np.searchsorted(products, np.minimum(cap, mz + tol), side="right")
    return right > left


def native_masks(scans, draws, native, chemistry, ledger=None):
    if ledger is None and all(not len(draws.candidate(s["row"])[0]) for s in scans):
        return ((np.zeros(len(s["mz"]), bool), np.zeros(len(s["mz"]), bool)) for s in scans)
    bx, _, peak_spec = native_edge.whole_batch(scans, draws, native)
    carrier = torch.from_numpy(chemistry["carrier"])
    has = torch.from_numpy(chemistry["has_carrier"])
    isotopes = torch.as_tensor(ISOTOPES, dtype=torch.float64)
    fields = bx | native_edge.with_sentinel(kinetics.isotope_rows(bx, carrier, has, isotopes), len(scans))
    peaks, _, dmz = native_edge.matches(fields)
    kept = np.concatenate([s["kept"] for s in scans])
    if ledger is not None:
        keys = keys_of([s["row"] for s in scans], [s["spectrum"] for s in scans])
        counts = np.bincount(peak_spec[peaks[kept[peaks]]], minlength=len(scans))
        signed = np.asarray([ledger[int(k)] for k in keys])
        if not np.array_equal(counts, signed):
            raise ValueError(f"signed baseline ledger disagrees on instances {keys[counts != signed]}")
    masses = bx["peak_mz"].numpy()[:-1]
    narrow = np.abs(dmz) <= np.maximum(masses[peaks] * native_edge.TIGHT_MATCH_PPM * 1e-6, native_edge.TIGHT_MATCH_ABS)
    broad_mask, narrow_mask = np.zeros(len(kept), bool), np.zeros(len(kept), bool)
    broad_mask[peaks], narrow_mask[peaks[narrow]] = True, True
    offsets = np.cumsum([len(s["mz"]) for s in scans])[:-1]
    return zip(np.split(broad_mask, offsets), np.split(narrow_mask, offsets), strict=True)


def added_metrics(old_t, old_r, add_t, add_r, weights):
    """Report standalone new occupancy and the net change in exclusive pair coverage."""
    before_t, before_r = old_t & ~old_r, old_r & ~old_t
    final_t, final_r = old_t | add_t, old_r | add_r
    return (
        float(weights @ (add_t & ~old_t)), float(weights @ (add_r & ~old_r)),
        float(weights @ (add_t & ~old_t & ~final_r)), float(weights @ (add_r & ~old_r & ~final_t)),
        float(weights @ (final_t & ~final_r)) - float(weights @ before_t),
        float(weights @ (final_r & ~final_t)) - float(weights @ before_r),
    )


def measurements(scans, baseline, products, native, chemistry, ion_cache, restored=None):
    results = []
    for i in range(0, len(scans), 2):
        truth, rival = scans[i:i + 2]
        spec = truth["spectrum"]
        adduct_id = native.adduct_id[spec]
        charge = native.charge[spec]
        if abs(charge) != 1 or rival["spectrum"] != spec:
            raise ValueError("new products require one matched native signed acquisition")
        carrier = chemistry["carrier"][adduct_id] if chemistry["has_carrier"][adduct_id] else None
        for side in (truth, rival):
            row = side["row"]
            if restored is None and (row, adduct_id) not in ion_cache:
                products_, formulas, _ = products.candidate(row)
                ion_cache[row, adduct_id] = novel_ions(products_, formulas, charge, carrier)
        m = truth["mz"]
        pmz = native.precursor_mz[spec]
        raw = truth["intensity"].astype(np.float64)
        kept = truth["kept"]
        if (raw < 0).any() or not np.isfinite(raw).all() or not raw[kept].sum() > 0:
            raise ValueError("native raw observations have invalid intensity")
        power = np.sqrt(np.where(kept, raw, 0.0))
        weights = {"raw_tic": raw / raw.sum(), "native_tic": np.where(kept, raw / raw[kept].sum(), 0.0),
                   "native_sqrt": power / power.sum()}
        for w, (ppm, absolute) in enumerate(((MATCH_PPM, MATCH_ABS), (native_edge.TIGHT_MATCH_PPM,
                                                                      native_edge.TIGHT_MATCH_ABS))):
            old_t, old_r = baseline[i][w], baseline[i + 1][w]
            for arm in ARMS if restored is None else ("complete",):
                if restored is None:
                    add_t, add_r = (observed(ion_cache[side["row"], adduct_id][arm], m, pmz, ppm, absolute)
                                    for side in (truth, rival))
                else:
                    add_t, add_r = restored[i][w].copy(), restored[i + 1][w].copy()
                if restored is not None:
                    aliases_t, aliases_r = add_t & baseline[i][0], add_r & baseline[i + 1][0]
                    joint_new = add_t & add_r & ~baseline[i][0] & ~baseline[i + 1][0]
                if w == 1:
                    # Promotion from a loose native edge to a tight edge is not an added observed peak.
                    add_t &= ~baseline[i][0]
                    add_r &= ~baseline[i + 1][0]
                for measure, weight in weights.items():
                    new_t, new_r, exclusive_t, exclusive_r, delta_t, delta_r = added_metrics(
                        old_t, old_r, add_t, add_r, weight)
                    result = {"qid": truth["qid"], "scan": spec, "adduct": truth["adduct"], "arm": arm,
                                    "window": "native" if w == 0 else "tight", "weight": measure,
                                    "native_truth": float(weight @ old_t), "native_rival": float(weight @ old_r),
                                    "truth_new": new_t, "rival_new": new_r, "truth_new_exclusive": exclusive_t,
                                    "rival_new_exclusive": exclusive_r, "truth_exclusive_change": delta_t,
                                    "rival_exclusive_change": delta_r, "net_exclusive_change": delta_t - delta_r}
                    if restored is not None:
                        result.update(truth_overlap=float(weight @ aliases_t), rival_overlap=float(weight @ aliases_r),
                                      jointly_new=float(weight @ joint_new))
                    results.append(result)
    return results


def run_panel(data, name, complete=False):
    pack, original, native, pairs, heavy, files = panel_inputs(data, name)
    if complete:
        status = np.load(pack / "packed/status.npy", mmap_mode="r", allow_pickle=False)
        fallback = (status[pairs["row"].to_numpy()] == 1) | (status[pairs["row_rival"].to_numpy()] == 1)
        pairs = pairs.filter(pl.Series(fallback) & pl.col("same_formula"))
    products = PackedProducts(pack / "packed", pairs, require_generation=name == "h1", complete=complete)
    restored = RestoredDrawings(products) if complete else None
    scans_by_id = {}
    candidate_rows, instances = [], []
    for pair in pairs.iter_rows(named=True):
        sides = (pair["row"], pair["row_rival"])
        candidate_rows.append(pair | {f"{side}_{key}": value
                                     for side, row in zip(("truth", "rival"), sides, strict=True)
                                     for key, value in products.candidate(row)[2].items()})
        for spec in pair["spectra"]:
            if spec not in scans_by_id:
                if not native.kept[spec]:
                    raise ValueError(f"{name}: acquisition {spec} missed the frozen native read")
                mz, intensity = original.peaks(spec)
                if int(native.off[spec + 1] - native.off[spec]) != min(kinetics.MAX_PEAKS, len(mz)):
                    raise ValueError(f"{name}: unexpected packed peak cap at scan {spec}")
                kept = native_edge.native_peak_mask(mz, intensity, native, spec)
                ion = original.adducts.names[original.adduct_id[spec]]
                if ion != original.meta["adduct"][spec]:
                    raise ValueError(f"{name}: raw adduct metadata mismatch at scan {spec}")
                scans_by_id[spec] = {"mz": mz, "intensity": intensity, "kept": kept, "adduct": ion}
            instances.extend({"qid": pair["qid"], "row": row, "spectrum": spec} | scans_by_id[spec] for row in sides)
    if not instances:
        raise ValueError(f"{name}: no matched physical heavy scans")
    wanted = np.unique(keys_of([x["row"] for x in instances], [x["spectrum"] for x in instances]))
    with np.load(pack / "edges.npz", allow_pickle=False) as archive:
        existing = archive["keys"]
        at = np.searchsorted(existing, wanted)
        if len(existing) != read(pack / "count.json")["instances"]:
            raise ValueError(f"{name}: signed edge total differs from the pack")
        if np.any(at >= len(existing)) or not np.array_equal(existing[at], wanted):
            raise ValueError(f"{name}: missing signed edges for selected physical scoring instances")
        ledger = {int(k): int(n) for k, n in zip(wanted, archive["edges"][at], strict=True)}
    chemistry = kinetics.adduct_tables(tuple(original.adducts.names))
    results = []
    ion_cache = {}
    for start in range(0, len(instances), native_edge.BATCH):
        scans = instances[start:start + native_edge.BATCH]
        base = list(native_masks(scans, products.base, native, chemistry, ledger))
        added = list(native_masks(scans, restored, native, chemistry)) if restored is not None else None
        results.extend(measurements(scans, base, products, native, chemistry, ion_cache, restored=added))
    candidates = pl.DataFrame(candidate_rows).with_columns(panel=pl.lit(name))
    measures = pl.DataFrame(results).with_columns(panel=pl.lit(name))
    # Check named source arrays by their generation and just the bytes of the ordered drawing slices consumed.
    panel_summary = {
        "heavy_roster_queries": heavy, "paired_queries": len(pairs), "physical_instances": len(instances),
        "distinct_spectra": len(scans_by_id), "candidate_drawings": len(products.product_cache),
        "source_molecule_store": str(products.source) if products.source is not None else None,
        "source_generation": products.generation,
        "drawings_slice_sha256": products.sha.hexdigest(),
        "unavailable_drawing_rows": [row for row, (_, _, meta) in products.product_cache.items()
                                     if not meta["geometry_available"]],
    }
    files += [pack / "packed/packed.json"]
    if products.source_rows is not None:
        files += [pack / "packed/source_rows.npy"]
    raw_path = Path(read(pack / "build.json")["store"])
    if not raw_path.is_absolute() and raw_path.parts[0] == "data":
        raw_path = data.joinpath(*raw_path.parts[1:])
    files += [raw_path / f"{key}.npy" for key in ("mz", "intensity", "peak_off")]
    return panel_summary, files, candidates, measures


def summarize(candidates, measures):
    augmented = measures.join(candidates.select(
        "panel", "qid", "same_formula", "mass", "truth_status", "rival_status", "truth_geometry_available",
        "rival_geometry_available", adverse=pl.col("ll") < pl.col("ll_rival")), on=["panel", "qid"], validate="m:1"
    ).filter(pl.col("truth_geometry_available") & pl.col("rival_geometry_available"))
    groups = {
        "same_formula": pl.col("same_formula"),
        "same_formula_adverse": pl.col("same_formula") & pl.col("adverse"),
        "same_formula_adverse_ge650": pl.col("same_formula") & pl.col("adverse") & (pl.col("mass") >= HEAVIEST),
        "same_formula_fallback": pl.col("same_formula") & ((pl.col("truth_status") == 1) | (pl.col("rival_status") == 1)),
        "same_formula_adverse_fallback": pl.col("same_formula") & pl.col("adverse")
        & ((pl.col("truth_status") == 1) | (pl.col("rival_status") == 1)),
        "mixed_formula": ~pl.col("same_formula"),
    }
    keys = ["panel", "arm", "window", "weight"]
    values = ("native_truth", "native_rival", "truth_new", "rival_new", "truth_new_exclusive", "rival_new_exclusive",
              "truth_exclusive_change", "rival_exclusive_change", "net_exclusive_change")
    if "jointly_new" in measures.columns:
        values += ("truth_overlap", "rival_overlap", "jointly_new")
    rows = []
    for label, mask in groups.items():
        cells = augmented.filter(mask)
        by_query = cells.group_by(*keys, "qid").agg(*[pl.col(key).mean() for key in values], scans=pl.len())
        aggregated = by_query.group_by(keys).agg(
            *[pl.col(key).mean() for key in values], queries=pl.len(), scans=pl.col("scans").sum(),
            positive=(pl.col("net_exclusive_change") > 0).sum(), negative=(pl.col("net_exclusive_change") < 0).sum(),
        )
        rows.append(aggregated.with_columns(group=pl.lit(label)))
    return pl.concat(rows).sort(*keys, "group")


def run(data: Path, out: Path, complete: bool = False) -> None:
    if out.exists():
        raise FileExistsError(out)
    panels, all_files, all_pairs, all_scans = {}, set(), [], []
    for name in PANELS:
        summary, inputs, pairs, scans = run_panel(data, name, complete=complete)
        panels[name] = summary
        all_files.update(inputs)
        all_pairs.append(pairs)
        all_scans.append(scans)
    pairs = pl.concat(all_pairs, how="vertical_relaxed")
    scans = pl.concat(all_scans)
    summary = summarize(pairs, scans)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temporary:
        stage = Path(temporary) / "read"
        stage.mkdir()
        outputs = {"pairs.parquet": pairs, "scans.parquet": scans, "summary.parquet": summary}
        for path, frame in outputs.items():
            frame.write_parquet(stage / path)
        source = receipt.source_digests() | {
            "scripts.iso_rag.h1_edge_physics": receipt.file_digest(Path(native_edge.__file__))["sha256"],
        }
        receipt.write(stage / "manifest.json", {
            "format": "omni-heavy-peak-support-v1", "panels": panels,
            "complete_three_cut": complete,
            "source": source, "versions": receipt.versions(),
            "inputs": {str(path): receipt.file_digest(path) for path in sorted(all_files)},
            "outputs": {name: receipt.file_digest(stage / name) for name in outputs},
            "config": {"neutral_mass_gate": MASS_GATE, "high_mass_gate": HEAVIEST, "labile_bond_cap": LABILE,
                       "third_site_cap": MAX_THIRD, "losses": MOTIFS, "native_match": [MATCH_PPM, MATCH_ABS],
                       "tight_match": [native_edge.TIGHT_MATCH_PPM, native_edge.TIGHT_MATCH_ABS],
                       "masks": (
                           "Complete missing formula rows use the same native item and isotope palette as baseline. "
                           if complete else
                           "Native isotopes/item geometry plus independent neutral-loss and third-cut mono products. "
                           "Pendant losses require a graph-local witness and any necessary H transfer. "
                           "Added products admit only exact elemental plain or recorded carrier ions. "
                       ) + "Intrinsic formal charge rows are excluded. "
                       "Each newly covered peak lacks native support at the native tolerance. Tight sensitivity uses the same cap. "
                       "Candidate coverage and pair-exclusive differences are averaged first over scans then over queries. "
                       "The comparison uses unchanged observed scans and measures coverage only."},
        })
        stage.rename(out)
    print(panels, flush=True)
    print(summary.filter((pl.col("window") == "tight") & (pl.col("weight") == "native_tic")
                         & pl.col("arm").is_in(["third", "loss", "union", "complete"])).select(
                             "panel", "group", "arm", "queries", "truth_new_exclusive", "rival_new_exclusive",
                             "net_exclusive_change"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--complete-three-cut", action="store_true",
                        help="audit full missing 3-cut formula support on native fallback pairs")
    args = parser.parse_args()
    torch.set_num_threads(min(grant(), 2))
    with usage.Scope() as scope:
        run(args.data, args.out, complete=args.complete_three_cut)
    print(scope.report(), flush=True)


if __name__ == "__main__":
    main()
