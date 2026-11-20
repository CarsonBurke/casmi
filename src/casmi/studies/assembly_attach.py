"""The attachment test of piece assembly: given the two true pieces of a cut, does the query spectrum rank the true
connection above the spectrum-free site prior (`assembly_ceiling.SitePrior`)?

The head adds to the prior's site scores g(f_a) + g(f_b): g a small MLP over fragment-match features of one site,
read from the bag. A cut inside piece X keeps the partner P whole on the side holding the site, so the depth-1
fragments of a product are those of its two sites separately: per site, over every acyclic bond of X and every
pair of bonds of one ring of X that splits X in two, the side holding the site plus P and the free side, matched as
(de)protonated ions with -2..+2 H shifts. Arms: the prior (P), the head's spectrum-free ablation (H0, same fit
without g), the head (H1), H1 on a same-formula bag of another molecule (swap), and writer A's teacher-forced
likelihood of each product (`scripts/studies/assembly_wa.py`, run under the aligned branch).

    python -m casmi.studies.assembly_attach panels    # eval cuts, bags and swap donors (CPU)
    python -m casmi.studies.assembly_attach eval      # products and site features of the eval cuts (8 workers)
    python -m casmi.studies.assembly_attach train     # training cuts with their bags' site features (8 workers)
    python -m casmi.studies.assembly_attach fit       # H0 and H1 (torch, CPU)
    python -m casmi.studies.assembly_attach score     # every arm's RR per cut, true vs swap likelihood, yield
    python -m casmi.studies.assembly_attach hidden    # held x RR per query and set, hidden translation

Outputs: `OUT` (data/tmp/assembly_20261119/attach/). Pre-registration: data/tmp/aligned_20261116/predictions.md.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import polars as pl
from numba import njit

from casmi.studies import assembly_ceiling as ac

ROOT = ac.ROOT
OUT = ROOT / "data/tmp/assembly_20261119/attach"
PACK = ROOT / "data/aligned/wpack2"
M4S = ROOT / "data/tmp/reach_20261111/temporal_spectra_targets.parquet"  # the 188 dated M4 spectrum targets
M4S_EXPOSURE = ROOT / "data/tmp/toys_20261119/astra/challenge_mix/m4_exposure.parquet"
H_MASS = 1.00782503207
PROTON = 1.007276466812
PEAKS = 64  # a spectrum's most intense peaks
BAG = 8  # spectra a bag reads
DONORS = 200  # swap donors examined per truth (in a seeded random order)
FEATURES = ("with_partner", "with_partner_shifted", "free", "free_shifted", "with_partner_cuts", "free_cuts")
H1_ROUTES = ("removed", "added", "exchanged", "moved", "removed_form", "added_form", "exchanged_form", "moved_form")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --- fragments of a piece and their match to a bag (numba) -------------------------------------------------------

@njit(cache=True)
def piece_sides(n: int, eu: np.ndarray, ev: np.ndarray, cut0: np.ndarray, cut1: np.ndarray, mass: np.ndarray):
    """For each cut (edge cut0[c], and cut1[c] unless -1) of a connected graph of `n` atoms: whether removing it
    splits the graph into exactly two parts, the part (0: atom 0's) of every atom, and the two parts' masses."""
    deg = np.zeros(n + 1, np.int64)
    for e in range(len(eu)):
        deg[eu[e] + 1] += 1
        deg[ev[e] + 1] += 1
    off = np.cumsum(deg)
    to, edge, fill = np.empty(off[-1], np.int64), np.empty(off[-1], np.int64), off[:-1].copy()
    for e in range(len(eu)):
        to[fill[eu[e]]], edge[fill[eu[e]]] = ev[e], e
        fill[eu[e]] += 1
        to[fill[ev[e]]], edge[fill[ev[e]]] = eu[e], e
        fill[ev[e]] += 1
    C = len(cut0)
    part = np.full((C, n), -1, np.int8)
    ok = np.zeros(C, np.bool_)
    side_mass = np.zeros((C, 2))
    stack = np.empty(n, np.int64)
    for c in range(C):
        for label in range(2):
            start = -1
            for i in range(n):
                if part[c, i] < 0:
                    start = i
                    break
            if start < 0:
                break
            part[c, start] = label
            stack[0], top = start, 1
            while top:
                top -= 1
                x = stack[top]
                for j in range(off[x], off[x + 1]):
                    if edge[j] == cut0[c] or edge[j] == cut1[c]:
                        continue
                    y = to[j]
                    if part[c, y] < 0:
                        part[c, y] = label
                        stack[top] = y
                        top += 1
        two = True
        for i in range(n):
            if part[c, i] < 0:
                two = False
                break
        if two and start >= 0:  # the second fill ran and reached every atom left
            ok[c] = True
            for i in range(n):
                side_mass[c, part[c, i]] += mass[i]
    return part, ok, side_mass


@njit(cache=True)
def site_features(part, ok, side_mass, sites, partner_mass, spec_off, mz, w, sign, ppm, floor):
    """Per site (a local atom of the piece) the bag's mean over spectra of: the weight of distinct peaks matched by
    the fragment holding the site plus the partner, at no H shift and at a shift of 1-2 H; the same for the free
    fragment; and the number of cuts whose fragment with the partner, and free, match at no shift. A spectrum's
    peaks are sorted by m/z, `w` its normalised weights, `sign` +1 or -1 (protonated or deprotonated ions)."""
    S, n_spec = len(sites), len(spec_off) - 1
    out = np.zeros((S, 6))
    if n_spec == 0:
        return out
    stamp = np.full((4, len(mz)), -1, np.int64)
    for s in range(n_spec):
        lo, hi = spec_off[s], spec_off[s + 1]
        for i in range(S):
            key = s * S + i
            a = sites[i]
            for c in range(len(ok)):
                if not ok[c]:
                    continue
                side = part[c, a]
                for kind in range(2):
                    frag = side_mass[c, side] + partner_mass - 2 * H_MASS if kind == 0 else side_mass[c, 1 - side]
                    hit0 = False
                    for k in range(-2, 3):
                        ion = frag + k * H_MASS + sign[s] * PROTON
                        tol = max(ion * ppm * 1e-6, floor)
                        j = lo + np.searchsorted(mz[lo:hi], ion - tol)
                        cat = 2 * kind + (0 if k == 0 else 1)
                        while j < hi and mz[j] <= ion + tol:
                            if k == 0:
                                hit0 = True
                            if stamp[cat, j] != key:
                                stamp[cat, j] = key
                                out[i, cat] += w[j]
                            j += 1
                    if hit0:
                        out[i, 4 + kind] += 1.0
    return out / n_spec


def piece_arrays(m, atoms) -> tuple:
    """Local graph of the piece `atoms` of the split molecule `m` (every H explicit on its atom): monoisotopic atom
    masses with their H, edges, and the candidate cuts (every acyclic bond; every pair of bonds of one ring)."""
    from rdkit import Chem

    pt = Chem.GetPeriodicTable()
    local = {a: i for i, a in enumerate(atoms)}
    mass = np.empty(len(atoms))
    for a, i in local.items():
        at = m.GetAtomWithIdx(a)
        iso = at.GetIsotope()
        z = at.GetAtomicNum()
        mass[i] = (pt.GetMassForIsotope(z, iso) if iso else pt.GetMostCommonIsotopeMass(z)) + at.GetTotalNumHs() * H_MASS
    eu, ev, index = [], [], {}
    for b in m.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in local and v in local:
            index[b.GetIdx()] = len(eu)
            eu.append(local[u])
            ev.append(local[v])
    cuts = {(index[b.GetIdx()], -1) for b in m.GetBonds() if b.GetIdx() in index and not b.IsInRing()}
    for ring in m.GetRingInfo().BondRings():
        if all(r in index for r in ring):
            e = sorted(index[r] for r in ring)
            cuts.update((e[i], e[j]) for i in range(len(e)) for j in range(i + 1, len(e)))
    cuts = sorted(cuts)
    return (local, mass, np.array(eu, np.int64), np.array(ev, np.int64),
            np.array([c[0] for c in cuts], np.int64), np.array([c[1] for c in cuts], np.int64))


def bag_arrays(peaks: list[tuple[np.ndarray, np.ndarray, int]]) -> tuple:
    """A bag's spectra (m/z, intensity, sign) as the matcher reads them: each spectrum's `PEAKS` most intense peaks
    sorted by m/z, weights sqrt(intensity) normalised to sum 1."""
    off, mzs, ws, signs = [0], [], [], []
    for mz, inten, sign in peaks:
        top = np.argsort(-inten, kind="stable")[:PEAKS]
        top = top[np.argsort(mz[top], kind="stable")]
        w = np.sqrt(np.maximum(inten[top], 0)).astype(np.float64)
        if w.sum() <= 0:
            continue
        mzs.append(mz[top].astype(np.float64))
        ws.append(w / w.sum())
        signs.append(sign)
        off.append(off[-1] + len(top))
    return (np.array(off, np.int64), np.concatenate(mzs) if mzs else np.zeros(0),
            np.concatenate(ws) if ws else np.zeros(0), np.array(signs, np.float64))


EMPTY_BAG = bag_arrays([])


def _cut_sites(m, u: int, v: int, fa, fb, bags: list[tuple]) -> list[tuple]:
    """Site rows of one cut of the split molecule `m`: (side, class, n, h0, h1, type, true, *features per bag)."""
    from rdkit import Chem

    ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    rows = []
    for side, (atoms, other, root) in enumerate(((fa, fb, u), (fb, fa, v))):
        local, mass, eu, ev, c0, c1 = piece_arrays(m, atoms)
        _, pmass, *_ = piece_arrays(m, other)
        part, ok, side_mass = piece_sides(len(atoms), eu, ev, c0, c1, mass)
        cls = ac._classes(m, atoms)
        reps = [x[0] for x in cls.values()]
        sites = np.array([local[a] for a in reps], np.int64)
        feats = [site_features(part, ok, side_mass, sites, float(pmass.sum()), *bag, 10.0, 0.003) for bag in bags]
        for k, ((r, x), f) in enumerate(zip(cls.items(), ac._site_features(m, reps), strict=True)):
            rows.append((side, r, len(x), *f, r == ranks[root], *(float(v_) for fe in feats for v_ in fe[k])))
    return rows


def _product_smiles(p) -> str:
    from rdkit import Chem

    return Chem.MolToSmiles(Chem.Mol(p))


def _eval_task(task: tuple) -> tuple[list, list, dict]:
    """Every class-pair join of each listed cut of one truth (t, b1, ra, rb, na, nb, key, true, smiles) and the
    cut's site rows under the true and the swap bag (t, b1, side, ...)."""
    from rdkit import Chem, RDLogger

    from casmi import usage

    RDLogger.DisableLog("rdApp.*")
    t, smiles, bonds, true_bag, swap_bag = task
    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    truth = ac._key14(mol)
    pairs, sites = [], []
    for bond in bonds:
        m, u, v, fa, fb = ac._split(mol, bond)
        ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
        sites += [(t, bond, *r) for r in _cut_sites(m, u, v, fa, fb, [true_bag, swap_bag])]
        for ra, xa in ac._classes(m, fa).items():
            for rb, xb in ac._classes(m, fb).items():
                p = ac._join(m, xa[0], xb[0])
                key = ac._key14(p) if p is not None else None
                pairs.append((t, bond, ra, rb, len(xa), len(xb), key, ra == ranks[u] and rb == ranks[v],
                              _product_smiles(p) if p is not None else None))
    return pairs, sites, {"t": t, "truth": truth, **usage.process()}


TRAIN_SCHEMA = {"ex": pl.Int64, "side": pl.Int8, "r": pl.Int32, "n": pl.Int32, "h0": pl.Int64, "h1": pl.Int64,
                "ty": pl.Int8, "true": pl.Boolean, **{f"f{i}": pl.Float64 for i in range(len(FEATURES))}}


def _train_task(task: tuple) -> tuple[pl.DataFrame, dict]:
    """Training cuts of a chunk of molecules (the prior's: the most balanced eligible cut and two uniform others)
    with site rows (ex, side, ..., features under the molecule's bag), as a frame (columnar: a chunk's rows cost
    their bytes in the parent, not a Python tuple each)."""
    from rdkit import Chem, RDLogger

    from casmi import usage

    RDLogger.DisableLog("rdApp.*")
    seed, mols = task
    rng = np.random.default_rng(seed)
    rows = []
    for mol_id, smiles, bag in mols:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
            continue
        Chem.RemoveStereochemistry(mol)
        bonds = ac._eligible_bonds(mol)
        if not bonds:
            continue
        splits = {b: ac._split(mol, b) for b in bonds}
        best = max(bonds, key=lambda b: min(len(splits[b][3]), len(splits[b][4])))
        others = [b for b in bonds if b != best]
        pick = [best] + [int(x) for x in rng.choice(others, min(2, len(others)), replace=False)] if others else [best]
        for b in pick:
            m, u, v, fa, fb = splits[b]
            rows += [(mol_id * 1000 + b, *r) for r in _cut_sites(m, u, v, fa, fb, [bag])]
    return pl.DataFrame(rows, schema=TRAIN_SCHEMA, orient="row"), usage.process()


# --- panels, bags and swap donors ---------------------------------------------------------------------------------

class Bags:
    """Spectra by molecule: the pack's rows of a pack molecule (what writer A reads), else the corpus store's; the
    matcher reads the high-resolution ones (`peaks`)."""

    def __init__(self):
        from casmi.spectra import SpectrumStore

        self.store = SpectrumStore()
        self.mode = self.store.meta["mode"].to_numpy()
        self.ce = np.nan_to_num(self.store.ce[:, 0] if self.store.ce.ndim == 2 else self.store.ce, nan=-1.0)
        self.pack_spec = pl.read_parquet(PACK / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
        s_mol = np.load(PACK / "s_mol.npy")
        mols = pl.read_parquet(PACK / "molecules.parquet", columns=["mol_id"])["mol_id"].to_numpy()
        self.pack_mol = mols[s_mol]  # corpus mol_id of every pack row
        o = np.argsort(self.pack_mol, kind="stable")
        self._pack_order, self._pack_sorted = o, self.pack_mol[o]
        o = np.argsort(self.store.mol_id, kind="stable")
        self._store_order, self._store_sorted = o, self.store.mol_id[o]

    def rows(self, mol_id: int) -> np.ndarray:
        """Store rows of a molecule's spectra: its pack rows' if the pack holds it, else the store's."""
        lo, hi = np.searchsorted(self._pack_sorted, [mol_id, mol_id + 1])
        if hi > lo:
            return np.sort(self.pack_spec[self._pack_order[lo:hi]])
        lo, hi = np.searchsorted(self._store_sorted, [mol_id, mol_id + 1])
        return np.sort(self._store_order[lo:hi])

    def pack_rows(self, rows: np.ndarray) -> np.ndarray:
        """Pack row indices of store rows (those the pack holds)."""
        i = np.searchsorted(self.pack_spec, rows)
        i = np.minimum(i, len(self.pack_spec) - 1)
        return i[self.pack_spec[i] == rows]

    def peaks(self, rows: np.ndarray) -> tuple:
        hr = [int(r) for r in rows if self.store.high_res[r]][:BAG]
        return bag_arrays([(*self.store.peaks(r), 1 if self.mode[r] == "positive" else -1) for r in hr])

    def cell(self, r: int) -> tuple:
        return int(self.store.adduct_id[r]), int(self.store.domain_id[r]), bool(self.store.high_res[r])

    def swap(self, rows: np.ndarray, donors: list[int]) -> tuple[int, np.ndarray, bool]:
        """A same-formula bag of another molecule: the first donor (in the given order) holding a spectrum of every
        (adduct, domain, resolution) cell of `rows`, each matched at the nearest collision energy, else the donor
        matching most cells, its other spectra filling the rest by nearest energy. (donor, rows, exact)."""
        best = (-1, np.zeros(0, np.int64), False, -1)
        for d in donors[:DONORS]:
            cand = self.rows(d)
            if not len(cand):
                continue
            used, got, exact = set(), [], 0
            for r in rows:
                same = [c for c in cand if c not in used and self.cell(c) == self.cell(r)]
                if same:
                    exact += 1
                else:
                    same = [c for c in cand if c not in used and self.mode[c] == self.mode[r]]
                if not same:
                    continue
                c = min(same, key=lambda c: abs(self.ce[c] - self.ce[r]))
                used.add(c)
                got.append(c)
            if exact == len(rows):
                return d, np.array(got, np.int64), True
            if exact > best[3]:
                best = (d, np.array(got, np.int64), False, exact)
        return best[0], best[1], best[2]


def _canonical_bond(mol, bonds: list[int]) -> int:
    """`assembly_ceiling.cover`'s canonical cut: the most balanced bond (heavy atoms of the smaller side), ties to
    the smallest sorted pair of canonical atom ranks."""
    from rdkit import Chem

    ranks = list(Chem.CanonicalRankAtoms(mol))

    def key(b):
        _, _, _, fa, fb = ac._split(mol, b)
        heavy = [sum(1 for a in f if mol.GetAtomWithIdx(a).GetAtomicNum() > 1) for f in (fa, fb)]
        bd = mol.GetBondWithIdx(b)
        tie = tuple(sorted((ranks[bd.GetBeginAtomIdx()], ranks[bd.GetEndAtomIdx()])))
        return -min(heavy), tie

    return min(bonds, key=key)


def panels() -> dict:
    """The eval truths (`truths.parquet`: panel, t, mol_id, key, smiles, formula, pool, bags) and their cuts
    (`cuts.parquet`: panel, t, b1, canonical, held flags on z). z: the clean queries' cuts of the ceiling's joins
    (canonical and held); m4s: every eligible cut of the 188 dated M4 spectrum targets."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    OUT.mkdir(parents=True, exist_ok=True)
    zt = pl.read_parquet(ac.ROOT / "data/tmp/assembly_20261119/truths.parquet")
    pop = ac.clean_reads()
    zt = zt.join(pop.select("mol_id", "pool", "reach_at25"), on="mol_id")
    zj = pl.read_parquet(ac.ROOT / "data/tmp/assembly_20261119/joins.parquet").select("t", "b1").unique()
    zc = pl.read_parquet(ac.ROOT / "data/tmp/assembly_20261119/cuts.parquet")
    zc = zc.join(zj, on=["t", "b1"]).filter(pl.col("t").is_in(zt["t"].implode()))
    formula = pl.scan_parquet(ac.CORPUS).select("mol_id", "formula")
    zt = zt.join(formula.filter(pl.col("mol_id").cast(pl.Int64).is_in(zt["mol_id"].cast(pl.Int64).implode())).collect()
                 .with_columns(pl.col("mol_id").cast(zt["mol_id"].dtype)), on="mol_id")
    m = pl.read_parquet(M4S).select(pl.col("mol_id").cast(pl.Int64), "key", "smiles")
    ex = pl.read_parquet(M4S_EXPOSURE).select(pl.col("mol_id").cast(pl.Int64), exposed=pl.col("train").fill_null(False))
    m = m.join(ex, on="mol_id").sort("mol_id").with_row_index("t")
    m = m.join(formula.filter(pl.col("mol_id").cast(pl.Int64).is_in(m["mol_id"].implode())).collect()
               .with_columns(pl.col("mol_id").cast(pl.Int64)), on="mol_id")
    mcuts = []
    for t, smiles in m.select("t", "smiles").iter_rows():
        mol = Chem.MolFromSmiles(smiles)
        Chem.RemoveStereochemistry(mol)
        bonds = ac._eligible_bonds(mol)
        if bonds:
            canon = _canonical_bond(mol, bonds)
            mcuts += [(t, b, b == canon) for b in bonds]
    mc = pl.DataFrame(mcuts, schema={"t": pl.UInt32, "b1": pl.Int16, "canonical": pl.Boolean}, orient="row")
    truths_ = pl.concat([
        zt.select(pl.lit("z").alias("panel"), "t", pl.col("mol_id").cast(pl.Int64), "key", "smiles", "formula",
                  "pool", "reach_at25", exposed=pl.lit(False)),
        m.select(pl.lit("m4s").alias("panel"), pl.col("t").cast(pl.UInt32), "mol_id", "key", "smiles", "formula",
                 pool=pl.lit("m4s"), reach_at25=pl.lit(False), exposed="exposed")])
    held = [c for c in zc.columns if c.startswith("k2_t") or c.startswith("k1_t")]
    cuts_ = pl.concat([zc.select(pl.lit("z").alias("panel"), "t", "b1", "canonical", *held),
                       mc.select(pl.lit("m4s").alias("panel"), "t", "b1", "canonical",
                                 *[pl.lit(None, pl.Boolean).alias(h) for h in held])])
    # bags and swap donors: a donor is a pack training molecule of the truth's formula whose key no hold-out, panel
    # or near-truth exclusion names
    bags = Bags()
    mol = pl.read_parquet(PACK / "molecules.parquet", columns=["mol_id", "key", "formula", "train"])
    banned = ac.held_keys() | set(truths_["key"].to_list()) | set(ac._truths_m4()["key"].to_list())
    pool_ = mol.filter(pl.col("train") & ~pl.col("key").is_in(list(banned)))
    by_formula = pool_.group_by("formula").agg(pl.col("mol_id").sort())
    donors = dict(by_formula.iter_rows())
    rng = np.random.default_rng(0)
    rec = []
    for r in truths_.iter_rows(named=True):
        rows = bags.rows(r["mol_id"])
        cand = list(donors.get(r["formula"], []))
        rng.shuffle(cand)
        d, srows, exact = bags.swap(rows, [int(x) for x in cand]) if len(rows) and cand else (-1, np.zeros(0, np.int64), False)
        rec.append((r["panel"], r["t"], rows.tolist(), int(d), srows.tolist(), exact, len(cand),
                    int(sum(bags.store.high_res[rows])), int(sum(bags.store.high_res[srows])),
                    bags.pack_rows(rows).tolist(), bags.pack_rows(srows).tolist()))
    b = pl.DataFrame(rec, schema={"panel": pl.String, "t": pl.UInt32, "rows": pl.List(pl.Int64), "donor": pl.Int64,
                                  "swap_rows": pl.List(pl.Int64), "swap_exact": pl.Boolean, "donors": pl.Int64,
                                  "high_res": pl.Int64, "swap_high_res": pl.Int64, "pack_rows": pl.List(pl.Int64),
                                  "swap_pack_rows": pl.List(pl.Int64)}, orient="row")
    truths_ = truths_.join(b, on=["panel", "t"])
    truths_.write_parquet(OUT / "truths.parquet")
    cuts_.write_parquet(OUT / "cuts.parquet")
    g = truths_.group_by("panel").agg(
        truths=pl.len(), with_high_res=(pl.col("high_res") > 0).sum(), with_swap=(pl.col("swap_high_res") > 0).sum(),
        swap_exact=pl.col("swap_exact").sum(), in_pack=(pl.col("pack_rows").list.len() > 0).sum(),
        exposed=pl.col("exposed").sum())
    report = {"panels": g.sort("panel").to_dicts(), "cuts": cuts_.group_by("panel").len().sort("panel").to_dicts(),
              "canonical_cuts": cuts_.filter("canonical").group_by("panel").len().sort("panel").to_dicts()}
    (OUT / "panels.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    return report


def evaluate(workers: int = 8) -> dict:
    """Products (`pairs.parquet`) and site rows under the true and swap bags (`sites.parquet`) of every eval cut."""
    import multiprocessing as mp

    from casmi import usage

    t = pl.read_parquet(OUT / "truths.parquet")
    cuts = pl.read_parquet(OUT / "cuts.parquet")
    bags = Bags()
    by = cuts.group_by("panel", "t").agg(pl.col("b1")).join(t, on=["panel", "t"])
    tasks, ids = [], []
    for r in by.iter_rows(named=True):
        ids.append(r["panel"])
        tasks.append((len(ids) - 1, r["smiles"], [int(x) for x in r["b1"]], bags.peaks(np.array(r["rows"], np.int64)),
                      bags.peaks(np.array(r["swap_rows"], np.int64))))
    tvals = by["t"].to_list()
    del bags
    order = sorted(range(len(tasks)), key=lambda i: -len(tasks[i][2]))
    pairs, sites, readings = [], [], usage.Workers()
    start = time.time()
    with usage.Scope() as scope, mp.get_context("forkserver").Pool(workers) as pool:
        for i, (pr, st, info) in enumerate(pool.imap_unordered(_eval_task, [tasks[i] for i in order])):
            j = info["t"]
            pairs += [(ids[j], tvals[j], *p[1:], info["truth"]) for p in pr]
            sites += [(ids[j], tvals[j], *s[1:]) for s in st]
            readings.add(info)
            if i % 100 == 0:
                log(f"eval {i}/{len(tasks)}  {len(pairs):,} joins  {time.time() - start:.0f} s")
    nf = len(FEATURES)
    p = pl.DataFrame(pairs, schema={"panel": pl.String, "t": pl.UInt32, "b1": pl.Int16, "ra": pl.Int32, "rb": pl.Int32,
                                    "na": pl.Int32, "nb": pl.Int32, "key": pl.String, "true": pl.Boolean,
                                    "smiles": pl.String, "truth_key": pl.String}, orient="row")
    s = pl.DataFrame(sites, schema={"panel": pl.String, "t": pl.UInt32, "b1": pl.Int16, "side": pl.Int8, "r": pl.Int32,
                                    "n": pl.Int32, "h0": pl.Int64, "h1": pl.Int64, "ty": pl.Int8, "true": pl.Boolean,
                                    **{f"f{i}": pl.Float64 for i in range(nf)},
                                    **{f"s{i}": pl.Float64 for i in range(nf)}}, orient="row")
    p.write_parquet(OUT / "pairs.parquet")
    s.write_parquet(OUT / "sites.parquet")
    # the z products must be the ceiling's (same splits, classes and keys)
    old = pl.read_parquet(ac.ROOT / "data/tmp/assembly_20261119/joins.parquet").select("t", "b1", "ra", "rb", "key")
    zp = p.filter(pl.col("panel") == "z").select("t", "b1", "ra", "rb", "key")
    both = zp.join(old, on=["t", "b1", "ra", "rb"], how="inner", suffix="_old")
    true = p.filter("true")
    report = {"truths": len(tasks), "pairs": p.height, "sites": s.height, "invalid": int(p["key"].null_count()),
              "z_pairs_matched_to_ceiling": both.height, "z_pairs": zp.height,
              "z_key_disagreements": int((both["key"].fill_null("") != both["key_old"].fill_null("")).sum()),
              "true_join_is_truth": float((true["key"] == true["truth_key"]).mean()),
              "wall_s": time.time() - start, "scope": scope.report(), "workers": readings.report()}
    (OUT / "eval.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def train_data(n_mol: int = 60_000, tau: float = 0.6, workers: int = 8) -> dict:
    """Training cuts with site features (`train_sites.parquet`): wpack2 training molecules with a high-resolution
    spectrum, no hold-out or panel key, below Tanimoto `tau` to every z truth, M4 truth and M4 spectrum target."""
    import multiprocessing as mp

    from casmi import usage

    banned = ac.held_keys() | set(pl.read_parquet(OUT / "truths.parquet")["key"].to_list()) | set(
        ac._truths_m4()["key"].to_list())
    m = pl.read_parquet(PACK / "molecules.parquet", columns=["mol_id", "key", "train"]).filter(
        pl.col("train") & ~pl.col("key").is_in(list(banned)))
    owners = [np.load(ac.ROOT / "data/tmp/assembly_20261119/targets.npz")["owner_fp"],
              np.load(ac.ROOT / "data/tmp/assembly_20261119/m4/targets.npz")["owner_fp"],
              ac._morgan(pl.read_parquet(OUT / "truths.parquet").filter(pl.col("panel") == "m4s")["smiles"])]
    owner_fp = np.concatenate(owners)
    owner_bits = np.bitwise_count(owner_fp).sum(1).astype(np.int64)
    anchors = np.load(ac.ANCHOR_FP, mmap_mode="r")
    ids = m["mol_id"].to_numpy().astype(np.int64)
    near = np.zeros(len(ids), bool)
    for lo in range(0, len(ids), 64):  # 64 x 4,821 owners x 32 words: 79 MB a chunk
        f = np.asarray(anchors[ids[lo:lo + 64]])
        inter = np.bitwise_count(f[:, None, :] & owner_fp[None, :, :]).sum(2).astype(np.int64)
        bits = np.bitwise_count(f).sum(1).astype(np.int64)
        near[lo:lo + 64] = (inter / np.maximum(bits[:, None] + owner_bits[None, :] - inter, 1)).max(1) >= tau
    m = m.filter(pl.Series(~near)).sample(fraction=1.0, shuffle=True, seed=0)
    bags = Bags()
    chosen = []
    for mol_id in m["mol_id"].to_list():  # in the shuffled order, the first n_mol with a high-resolution spectrum
        rows = bags.rows(int(mol_id))
        if bags.store.high_res[rows].any():
            chosen.append((int(mol_id), rows))
            if len(chosen) == n_mol:
                break
    smiles = dict(ac._corpus_smiles(pl.Series([c[0] for c in chosen], dtype=pl.Int64)).iter_rows())
    mols = [(i, smiles[i], bags.peaks(rows)) for i, rows in chosen]
    del bags
    tasks = [(k, mols[lo:lo + 200]) for k, lo in enumerate(range(0, len(mols), 200))]
    parts, readings = [], usage.Workers()
    start = time.time()
    with usage.Scope() as scope, mp.get_context("forkserver").Pool(workers) as pool:
        for r, reading in pool.imap_unordered(_train_task, tasks):
            parts.append(r)
            readings.add(reading)
    d = pl.concat(parts)
    d.write_parquet(OUT / "train_sites.parquet")
    report = {"candidates": len(ids), "near_any_truth": int(near.sum()), "molecules": len(mols),
              "examples": d["ex"].n_unique(), "site_rows": d.height, "wall_s": time.time() - start,
              "scope": scope.report(), "workers": readings.report()}
    (OUT / "train.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


# --- the head -----------------------------------------------------------------------------------------------------

def transform(f: np.ndarray) -> np.ndarray:
    """Site features as the head reads them: log1p of 100 x the matched weights, log1p of the cut counts."""
    out = np.empty_like(f, dtype=np.float32)
    out[:, :4] = np.log1p(100 * f[:, :4])
    out[:, 4:] = np.log1p(f[:, 4:])
    return out


class Head:
    """The site prior's terms (`SitePrior`) plus g(features) per site, g = Linear(6, width) - ReLU - Linear(width, 1),
    or without g (H0). Features standardised by the training rows' mean and deviation."""

    def __init__(self, params: dict):
        self.p = params

    @staticmethod
    def build(spectral: bool, width: int = 32, seed: int = 0):
        import torch

        torch.manual_seed(seed)
        p = {"U": torch.zeros(ac.N_HASH, requires_grad=True), "V": torch.zeros(ac.N_HASH, requires_grad=True),
             "W": torch.zeros(ac.SITE_TYPES, ac.SITE_TYPES, requires_grad=True)}
        if spectral:
            g = torch.nn.Sequential(torch.nn.Linear(len(FEATURES), width), torch.nn.ReLU(), torch.nn.Linear(width, 1))
            torch.nn.init.zeros_(g[2].weight)
            torch.nn.init.zeros_(g[2].bias)
            p["g"] = g
        return p

    @staticmethod
    def site_scores(p: dict, x: dict, f=None):
        s = p["U"][x["h0"]] + p["V"][x["h1"]] + x["logn"]
        if "g" in p:
            s = s + p["g"](f).squeeze(1)
        return s


def _tensors(d: pl.DataFrame, cols: list[str], mu=None, sd=None) -> tuple[dict, object, np.ndarray, np.ndarray]:
    import torch

    d = d.sort(["ex", "side", "r"])  # (ex, side, r) is unique: the features and the site tensors share this order
    x = ac.SitePrior._tensors(d)
    f = transform(d.select(cols).to_numpy())
    if mu is None:
        mu, sd = f.mean(0), f.std(0) + 1e-6
    return x, torch.from_numpy((f - mu) / sd), mu, sd


def fit(l2: float = 1e-6, steps: int = 600) -> dict:
    """H0 and H1 on `train_sites.parquet`: 10% of molecules held out; the step of least held-out NLL is kept
    (`head.pt`)."""
    import torch

    torch.set_num_threads(8)
    torch.manual_seed(0)
    d = pl.read_parquet(OUT / "train_sites.parquet")
    per = d.group_by("ex", "side").agg(pl.col("true").sum())
    bad = per.filter(pl.col("true") != 1)["ex"].unique()
    d = d.filter(~pl.col("ex").is_in(bad.implode()))
    val = ((d["ex"] // 1000).hash(seed=0) % 10 == 0).to_numpy()
    cols = [f"f{i}" for i in range(len(FEATURES))]
    xt, ft, mu, sd = _tensors(d.filter(pl.Series(~val)), cols)
    xv, fv, _, _ = _tensors(d.filter(pl.Series(val)), cols, mu, sd)
    report, state = {"examples": int(d["ex"].n_unique()), "dropped_examples": len(bad), "l2": l2}, {}
    for name, spectral in (("H0", False), ("H1", True)):
        p = Head.build(spectral)
        groups = [{"params": [p["U"], p["V"], p["W"]], "lr": 0.05}]
        if spectral:
            groups.append({"params": list(p["g"].parameters()), "lr": 0.01})
        opt = torch.optim.Adam(groups)
        best, curve = (np.inf, None, -1), []
        tic = time.time()
        for step in range(steps):
            opt.zero_grad()
            loss = ac.pair_nll(Head.site_scores(p, xt, ft), p["W"], xt) + l2 * (p["U"].square().sum() + p["V"].square().sum())
            loss.backward()
            opt.step()
            if step % 20 == 19 or step == steps - 1:
                with torch.no_grad():
                    v = float(ac.pair_nll(Head.site_scores(p, xv, fv), p["W"], xv))
                curve.append((step + 1, float(loss), v))
                if v < best[0]:
                    best = (v, {k: (val_.state_dict() if k == "g" else val_.detach().clone()) for k, val_ in p.items()},
                            step + 1)
        state[name] = best[1]
        report[name] = {"validation_nll": best[0], "step": best[2], "curve": curve, "wall_s": time.time() - tic}
        log(f"{name}: validation nll {best[0]:.4f} at step {best[2]}")
    state["mu"], state["sd"] = torch.from_numpy(mu), torch.from_numpy(sd)
    torch.save(state, OUT / "head.pt")
    (OUT / "fit.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def _load_heads() -> dict:
    """Per arm the site-score function of a site table and its feature columns, and the W term."""
    import torch

    state = torch.load(OUT / "head.pt", weights_only=False)
    mu, sd = state["mu"].numpy(), state["sd"].numpy()
    heads = {}
    for name in ("H0", "H1"):
        st = state[name]
        p = {k: v for k, v in st.items() if k != "g"}
        if "g" in st:
            g = Head.build(True)["g"]
            g.load_state_dict(st["g"])
            p["g"] = g
        heads[name] = p
    return {"heads": heads, "mu": mu, "sd": sd}


def _site_score(p: dict, s: pl.DataFrame, cols: list[str], mu, sd) -> np.ndarray:
    import torch

    with torch.no_grad():
        x = {"h0": torch.from_numpy(s["h0"].to_numpy()), "h1": torch.from_numpy(s["h1"].to_numpy()),
             "logn": torch.from_numpy(np.log(s["n"].to_numpy().astype(np.float32)))}
        f = torch.from_numpy((transform(s.select(cols).to_numpy()) - mu) / sd)
        return Head.site_scores(p, x, f).double().numpy()


# --- scoring --------------------------------------------------------------------------------------------------------

def rank_cuts(j: pl.DataFrame) -> pl.DataFrame:
    """Per cut (panel, t, b1) from its valid class pairs' `score`: distinct keys, whether the truth is one, the
    truth's RR at 25 (ties at the expected rank) and its log-probability (a key's weight: the sum over the class
    pairs that make it)."""
    j = j.filter(pl.col("key").is_not_null())
    k = (j.with_columns(mx=pl.col("score").max().over("panel", "t", "b1"))
         .group_by("panel", "t", "b1", "key").agg(w=((pl.col("score") - pl.col("mx")).exp()).sum(),
                                                  truth=(pl.col("key") == pl.col("truth_key")).any()))
    wt = pl.col("w").filter(pl.col("truth")).first()
    per = k.group_by("panel", "t", "b1").agg(
        n_keys=pl.len(), has_truth=pl.col("truth").any(), w_true=wt, w_sum=pl.col("w").sum(),
        above=(pl.col("w") > wt * (1 + 1e-9)).sum(), tied=((pl.col("w") - wt).abs() <= wt * 1e-9).sum())
    has = per["has_truth"].to_numpy()
    rank = 1 + per["above"].to_numpy() + (per["tied"].to_numpy() - 1) / 2
    rr = np.where(has & (rank <= 25), 1 / np.where(has, rank, 1.0), 0.0)
    logp = np.where(has, np.log(per["w_true"].fill_null(1.0).to_numpy() / per["w_sum"].to_numpy()), np.nan)
    return per.select("panel", "t", "b1", "n_keys", "has_truth").with_columns(rr=pl.Series(rr), logp=pl.Series(logp))


def _pair_scores(pairs: pl.DataFrame, sites: pl.DataFrame, site_score: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Class-pair scores: the two sites' scores plus W[type a, type b]."""
    s = sites.select("panel", "t", "b1", "side", "r", "ty").with_columns(sc=pl.Series(site_score))
    a = s.filter(pl.col("side") == 0).select("panel", "t", "b1", ra="r", ta="ty", sa="sc")
    b = s.filter(pl.col("side") == 1).select("panel", "t", "b1", rb="r", tb="ty", sb="sc")
    j = pairs.select("panel", "t", "b1", "ra", "rb").join(a, on=["panel", "t", "b1", "ra"], how="left",
                                                          maintain_order="left").join(
        b, on=["panel", "t", "b1", "rb"], how="left", maintain_order="left")
    assert j["sa"].null_count() == 0 and j["sb"].null_count() == 0
    return j["sa"].to_numpy() + j["sb"].to_numpy() + W[j["ta"].to_numpy(), j["tb"].to_numpy()]


def arm_scores() -> pl.DataFrame:
    """Class-pair scores of every arm on every eval pair (`arm_scores.parquet`)."""
    pairs = pl.read_parquet(OUT / "pairs.parquet")
    sites = pl.read_parquet(OUT / "sites.parquet")
    cols_f = [f"f{i}" for i in range(len(FEATURES))]
    cols_s = [f"s{i}" for i in range(len(FEATURES))]
    loaded = _load_heads()
    out = {"uniform": np.zeros(pairs.height)}
    # P: the ceiling's site prior, z's on z and M4's on m4s
    for panel, path in (("z", ""), ("m4s", "m4")):
        z = np.load(ac.ROOT / "data/tmp/assembly_20261119" / path / "prior.npz")
        logn = np.log(sites["n"].to_numpy())
        sc = z["U"][sites["h0"].to_numpy()] + z["V"][sites["h1"].to_numpy()] + logn
        v = _pair_scores(pairs, sites, sc, z["W"])
        out["P"] = np.where(pairs["panel"].to_numpy() == panel, v, out.get("P", np.zeros(pairs.height)))
    for name, p in loaded["heads"].items():
        W = ((p["W"] + p["W"].T) / 2).detach().numpy()
        out[name] = _pair_scores(pairs, sites, _site_score(p, sites, cols_f, loaded["mu"], loaded["sd"]), W)
        if name == "H1":
            out["H1_swap"] = _pair_scores(pairs, sites, _site_score(p, sites, cols_s, loaded["mu"], loaded["sd"]), W)
    a = pairs.select("panel", "t", "b1", "ra", "rb", "key", "truth_key", "smiles").with_columns(
        **{k: pl.Series(v) for k, v in out.items()})
    a.write_parquet(OUT / "arm_scores.parquet")
    return a


class Boot:
    """Truth-level bootstrap of statistics of cut-weighted arm means: truths are resampled, and each resample's
    means weight a truth by its cut count, as the point estimate does."""

    def __init__(self, x: pl.DataFrame, arms: list[str], rng: np.random.Generator, n: int = 2000):
        g = x.group_by("t").agg(n=pl.len(), **{a: pl.col(f"rr_{a}").sum() for a in arms})
        self.arms, self.n = arms, g["n"].to_numpy().astype(float)
        self.s = {a: g[a].to_numpy() for a in arms}
        self.idx = rng.integers(0, g.height, (n, g.height))

    def ci(self, stat) -> dict:
        """`stat` maps arm means to a number, elementwise (np.maximum, not max), so it runs on every resample at once."""
        point = stat({a: self.s[a].sum() / self.n.sum() for a in self.arms})
        n = self.n[self.idx].sum(1)
        boot = stat({a: self.s[a][self.idx].sum(1) / n for a in self.arms})
        return {"d": float(point), "ci90": [float(np.quantile(boot, .05)), float(np.quantile(boot, .95))]}


def score() -> dict:
    """RR per cut and arm (`rr.parquet`), the summary by panel, pool and cut policy, the true-minus-swap
    log-probability of the true key, and the emitted-graph yield."""
    a = arm_scores()
    t = pl.read_parquet(OUT / "truths.parquet").select("panel", "t", "pool", "exposed", "swap_exact", "high_res",
                                                       has_swap=pl.col("swap_high_res") > 0)
    cuts = pl.read_parquet(OUT / "cuts.parquet")
    arms = ["uniform", "P", "H0", "H1", "H1_swap"]
    wa = OUT / "wa_scores.parquet"
    if wa.exists():
        a = a.join(_writer_arms(pl.read_parquet(wa), a), on=["panel", "t", "b1", "ra", "rb"], how="left")
        arms += [c for c in a.columns if c.startswith("WA")]
        for c in ("WA_true", "WA_swap", "WApmi_true", "WApmi_swap"):  # cuts the writer never read: no score
            a = a.with_columns(pl.col(c).fill_null(0.0))
    rr = None
    for arm in arms:
        r = rank_cuts(a.select("panel", "t", "b1", "key", "truth_key", score=pl.col(arm).fill_null(-1e9)))
        if arm.startswith("WA"):  # only cuts whose truth the writer read (under the arm's bag)
            flag = "wa_read_swap" if arm.endswith("_swap") else "wa_read"
            read = a.group_by("panel", "t", "b1").agg(
                ok=(pl.col(flag).fill_null(False) & (pl.col("key") == pl.col("truth_key"))).any())
            r = r.join(read, on=["panel", "t", "b1"]).with_columns(
                rr=pl.when("ok").then("rr"), logp=pl.when("ok").then("logp")).drop("ok")
        r = r.rename({"rr": f"rr_{arm}", "logp": f"logp_{arm}"})
        rr = r if rr is None else rr.join(r.select("panel", "t", "b1", f"rr_{arm}", f"logp_{arm}"),
                                          on=["panel", "t", "b1"])
    rr = rr.join(cuts, on=["panel", "t", "b1"]).join(t, on=["panel", "t"])
    # writer A trained on the exposed m4s targets: its reads of them are not evidence, so they are not scored
    leaky = (pl.col("panel") == "m4s") & pl.col("exposed")
    rr = rr.with_columns(pl.when(~leaky).then(pl.col(f"{k}_{arm}")).alias(f"{k}_{arm}")
                         for arm in arms if arm.startswith("WA") for k in ("rr", "logp"))
    rr.write_parquet(OUT / "rr.parquet")
    summary = []
    groups = {"z_canonical": (pl.col("panel") == "z") & pl.col("canonical"),
              "z_np_canonical": (pl.col("panel") == "z") & pl.col("canonical") & (pl.col("pool") == "z_np"),
              "z_held_t0.6_canonical": (pl.col("panel") == "z") & pl.col("canonical") & pl.col("k2_t0.6"),
              "z_all": pl.col("panel") == "z",
              "z_np_all": (pl.col("panel") == "z") & (pl.col("pool") == "z_np"),
              "m4s_canonical": (pl.col("panel") == "m4s") & pl.col("canonical"),
              "m4s_all": pl.col("panel") == "m4s",
              "m4s_unexposed_canonical": (pl.col("panel") == "m4s") & pl.col("canonical") & ~pl.col("exposed"),
              "m4s_unexposed_all": (pl.col("panel") == "m4s") & ~pl.col("exposed")}
    rng = np.random.default_rng(0)
    for g, f in groups.items():
        x = rr.filter(f & (pl.col("high_res") > 0))
        if not x.height:
            continue
        rec = {"group": g, "cuts": x.height, "truths": x["t"].n_unique()}
        head = [a_ for a_ in arms if not a_.startswith("WA") and a_ != "H1_swap"]
        for arm in head:
            rec[arm] = float(x[f"rr_{arm}"].mean())
        # the pre-registered lift: H1's mean against the better of the two spectrum-free means
        lift = Boot(x, ["H1", "P", "H0"], rng)
        rec["H1_lift"] = lift.ci(lambda m: m["H1"] - np.maximum(m["P"], m["H0"]))
        rec["H1_minus_P"], rec["H1_minus_H0"] = lift.ci(lambda m: m["H1"] - m["P"]), lift.ci(lambda m: m["H1"] - m["H0"])
        # the swap control, on the cuts that have a swap bag (the others carry no swap features)
        sw = x.filter(pl.col("has_swap"))
        rec["swap_cuts"], rec["swap_truths"] = sw.height, sw["t"].n_unique()
        if sw.height:
            b = Boot(sw, ["P", "H0", "H1", "H1_swap"], rng)
            rec["on_swap_cuts"] = {arm: float(sw[f"rr_{arm}"].mean()) for arm in ("P", "H0", "H1", "H1_swap")}
            rec["H1_swap_minus_max_P_H0"] = b.ci(lambda m: m["H1_swap"] - np.maximum(m["P"], m["H0"]))
            rec["H1_swap_minus_H0"] = b.ci(lambda m: m["H1_swap"] - m["H0"])
            rec["H1_minus_H1_swap"] = b.ci(lambda m: m["H1"] - m["H1_swap"])
            rec["logp_true_minus_swap_H1"] = float((sw["logp_H1"] - sw["logp_H1_swap"]).mean())
        rec["logp_H1_minus_H0"] = float((x["logp_H1"] - x["logp_H0"]).mean())
        for arm in [a_ for a_ in arms if a_.startswith("WA")]:  # the writer's cuts only: P and H1 on the same cuts
            on = x.filter(pl.col(f"rr_{arm}").is_not_null())
            if not on.height:
                continue
            b = Boot(on, [arm, "P", "H1"], rng)
            rec[arm] = {"cuts": on.height, "truths": on["t"].n_unique(), "rr": float(on[f"rr_{arm}"].mean()),
                        "P": float(on["rr_P"].mean()), "H1": float(on["rr_H1"].mean()),
                        "minus_P": b.ci(lambda m, a_=arm: m[a_] - m["P"])}
            other = arm.replace("_true", "_swap")
            if arm.endswith("_true") and other in arms:
                both = on.filter(pl.col(f"rr_{other}").is_not_null())
                if both.height:
                    rec[arm]["logp_true_minus_swap"] = float((both[f"logp_{arm}"] - both[f"logp_{other}"]).mean())
                    rec[arm]["rr_on_swap_cuts"] = [float(both[f"rr_{arm}"].mean()), float(both[f"rr_{other}"].mean())]
        summary.append(rec)
    out = {"summary": summary, "yield": emitted_yield(a, rr), "no_high_res_truths":
           t.filter(pl.col("high_res") == 0).group_by("panel").len().to_dicts()}
    (OUT / "score.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def _writer_arms(wa: pl.DataFrame, a: pl.DataFrame) -> pl.DataFrame:
    """Writer A's class-pair scores from its per-product reads (panel, t, key: canon_true, canon_swap, prior):
    standalone (`WA_true`, `WA_swap`), PMI (`WApmi_true`, `WApmi_swap`) and fused with P at the weight chosen by
    2-fold cross-validation over z truths (`WAfuse_true`, `WAfuse_swap`; m4s at z's weight)."""
    j = a.select("panel", "t", "b1", "ra", "rb", "key", "truth_key", "P").join(wa, on=["panel", "t", "key"], how="left")
    # a product the writer cannot spell (longer than its vocabulary's spellings: large NPs) is one it never emits:
    # it ranks below every spelled product of its cut. A cut counts only where the truth itself was read.
    j = j.with_columns(wa_read=pl.col("canon_true").is_not_null(), wa_read_swap=pl.col("canon_swap").is_not_null())
    cut = ["panel", "t", "b1"]
    j = j.with_columns(*[pl.col(c).fill_null(pl.col(c).min().over(cut) - 1) for c in ("canon_true", "canon_swap")],
                       pl.col("prior").fill_null(pl.col("prior").max().over(cut) + 1))
    # a standalone key score is spread over the key's class pairs (rank_cuts sums a key's pair weights)
    split = pl.col("key").len().over("panel", "t", "b1", "key").cast(pl.Float64).log()
    cols = {"WA_true": pl.col("canon_true") - split, "WA_swap": pl.col("canon_swap") - split,
            "WApmi_true": pl.col("canon_true") - pl.col("prior") - split,
            "WApmi_swap": pl.col("canon_swap") - pl.col("prior") - split}
    j = j.with_columns(**cols)
    # fusion: P's key weight plus lambda x the writer's key score. The pair score that gives a key the weight
    # exp(P_key + lambda W) when summed over its pairs is P_pair + lambda W (W is per key)
    zt = j.filter(pl.col("panel") == "z")["t"].unique().sort().to_numpy()
    fold = dict(zip(zt.tolist(), (np.arange(len(zt)) % 2).tolist(), strict=True))
    grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]

    def rr_at(lam: float, which: str, f_: pl.Expr) -> float:
        x = j.filter(f_).select("panel", "t", "b1", "key", "truth_key",
                                score=(pl.col("P") + lam * pl.col(which)).fill_null(-1e9))
        return float(rank_cuts(x)["rr"].mean())

    fused_true, fused_swap = np.zeros(j.height), np.zeros(j.height)
    lam_by_fold = {}
    for k in (0, 1):
        train = (pl.col("panel") == "z") & pl.col("t").replace_strict(fold, default=-1).eq(1 - k)
        lam = max(grid, key=lambda g: rr_at(g, "canon_true", train))
        lam_by_fold[k] = lam
        apply = ((j["panel"] == "z") & (j["t"].replace_strict(fold, default=-1) == k)).to_numpy()
        fused_true = np.where(apply, j["P"].to_numpy() + lam * j["canon_true"].fill_null(-1e9).to_numpy(), fused_true)
        fused_swap = np.where(apply, j["P"].to_numpy() + lam * j["canon_swap"].fill_null(-1e9).to_numpy(), fused_swap)
    lam_all = max(grid, key=lambda g: rr_at(g, "canon_true", pl.col("panel") == "z"))
    m = (j["panel"] == "m4s").to_numpy()
    fused_true = np.where(m, j["P"].to_numpy() + lam_all * j["canon_true"].fill_null(-1e9).to_numpy(), fused_true)
    fused_swap = np.where(m, j["P"].to_numpy() + lam_all * j["canon_swap"].fill_null(-1e9).to_numpy(), fused_swap)
    (OUT / "wa_fusion.json").write_text(json.dumps({"lambda_by_fold": lam_by_fold, "lambda_z_all_for_m4s": lam_all}) + "\n")
    j = j.with_columns(WAfuse_true=pl.Series(fused_true), WAfuse_swap=pl.Series(fused_swap))
    return j.select("panel", "t", "b1", "ra", "rb", *cols, "WAfuse_true", "WAfuse_swap", "wa_read", "wa_read_swap")


def _metric_task(smiles: list[str]) -> tuple[list, dict]:
    from rdkit import RDLogger

    from casmi import usage
    from casmi.chem import metric_key

    RDLogger.DisableLog("rdApp.*")
    return [metric_key(s) if s is not None else None for s in smiles], usage.process()


def emitted_yield(a: pl.DataFrame, rr: pl.DataFrame, top: int = 25, workers: int = 8) -> dict:
    """What H1 emits per canonical cut: its `top` best class pairs. The share that are valid graphs, distinct by
    metric key, and whether the truth's metric key is among them; RR by metric key (first match counts, as the
    competition scores) against RR by InChIKey14 over the distinct keys."""
    import multiprocessing as mp

    from casmi import usage

    t = pl.read_parquet(OUT / "truths.parquet").select("panel", "t", "smiles")
    canon = rr.filter(pl.col("canonical") & (pl.col("high_res") > 0)).select("panel", "t", "b1")  # the summary's cuts
    e = (a.join(canon, on=["panel", "t", "b1"]).sort(["panel", "t", "b1", "H1"], descending=[False, False, False, True])
         .group_by("panel", "t", "b1", maintain_order=True).head(top))
    cache = OUT / "metric_keys.parquet"  # metric keys made once a SMILES, kept for later reads
    keys = dict(pl.read_parquet(cache).iter_rows()) if cache.exists() else {}
    want = sorted((set(e["smiles"].drop_nulls().to_list()) | set(t["smiles"].to_list())) - set(keys))
    chunks = [want[i:i + 512] for i in range(0, len(want), 512)]
    readings = usage.Workers()
    with usage.Scope() as scope, mp.get_context("forkserver").Pool(min(workers, max(len(chunks), 1))) as pool:
        for chunk, (ks, used) in zip(chunks, pool.imap(_metric_task, chunks), strict=True):
            keys.update(zip(chunk, ks, strict=True))
            readings.add(used)
    pl.DataFrame({"smiles": list(keys), "mkey": list(keys.values())}, schema={"smiles": pl.String, "mkey": pl.String}
                 ).write_parquet(cache)
    e = e.with_columns(mkey=pl.col("smiles").replace_strict(keys, default=None, return_dtype=pl.String))
    e = e.join(t.with_columns(truth_mkey=pl.col("smiles").replace_strict(keys, return_dtype=pl.String)).drop("smiles"),
               on=["panel", "t"])
    rec = {}
    for panel in ("z", "m4s"):
        x = e.filter(pl.col("panel") == panel)
        emitted = valid = d_metric = d_ik = 0
        at_metric, at_ik, rr_metric = [], [], []
        for _, g in x.group_by("t", "b1", maintain_order=True):
            mk, ik, tm, tk = g["mkey"].to_list(), g["key"].to_list(), g["truth_mkey"][0], g["truth_key"][0]
            emitted += len(mk)
            valid += sum(k is not None for k in mk)
            seen = list(dict.fromkeys(k for k in mk if k is not None))  # first occurrences, in emitted order
            d_metric += len(seen)
            d_ik += len({k for k in ik if k is not None})
            at_metric.append(tm in seen)
            at_ik.append(tk in ik)
            rr_metric.append(1 / (seen.index(tm) + 1) if tm in seen else 0.0)
        rr_ik = rr.filter((pl.col("panel") == panel) & pl.col("canonical") & (pl.col("high_res") > 0))["rr_H1"]
        rec[panel] = {"cuts": len(at_ik), "emitted": emitted, "valid_share": valid / max(emitted, 1),
                      "distinct_metric_share": d_metric / max(valid, 1), "distinct_ik14_share": d_ik / max(valid, 1),
                      "truth_at_metric_key": float(np.mean(at_metric)), "truth_at_ik14": float(np.mean(at_ik)),
                      "rr_metric_key": float(np.mean(rr_metric)), "rr_ik14_keys": float(rr_ik.mean())}
    rec["metric_keys_made"] = len(want)
    rec["scope"], rec["workers"] = scope.report(), readings.report()
    return rec


# --- the hidden translation -----------------------------------------------------------------------------------------

def _per_truth(x: pl.DataFrame, arm: str) -> pl.DataFrame:
    """Per truth, over the cuts the arm scored: RR at the canonical cut, the best cut and the mean cut, for the arm
    and for P on the same cuts (the writer leaves cuts unread; the head arms score every cut)."""
    y = x.filter(pl.col(f"rr_{arm}").is_not_null())
    return y.group_by("t").agg(*[e for c, k in ((f"rr_{arm}", "arm"), ("rr_P", "P")) for e in (
        pl.col(c).filter("canonical").max().alias(f"can_{k}"), pl.col(c).max().alias(f"best_{k}"),
        pl.col(c).mean().alias(f"mean_{k}"))])


def hidden() -> dict:
    """Implied hidden share, held x RR per query (canonical cut; any held cut, best or mean), x .32 and x .20.

    z: over A's misses at tau .6 and depth 2, counting a miss with no held cut as 0. A writer arm counts only the
    misses whose truth it read, with P on the same misses beside it.
    M4 world sets: the prior's per-truth c under each set, times the arm's ratio to P measured on the spectral
    panel's truths (m4s; z_np as a second reading), one ratio per statistic (canonical, best, mean)."""
    rr = pl.read_parquet(OUT / "rr.parquet").filter(pl.col("high_res") > 0)
    arms = [c[3:] for c in rr.columns if c.startswith("rr_") and c != "rr_P"]
    out = {"z": {}, "m4": {}}
    z = rr.filter((pl.col("panel") == "z") & pl.col("k2_t0.6"))
    miss = pl.read_parquet(OUT / "truths.parquet").filter(
        (pl.col("panel") == "z") & (pl.col("high_res") > 0) & ~pl.col("reach_at25")).select("t", "pool")
    stats = ("can", "best", "mean")
    for arm in arms:
        per = _per_truth(z, arm)
        if arm.startswith("WA"):  # a held miss the writer never read is unscored, not 0; an unheld miss is 0
            unread = z.select("t").unique().join(per.select("t"), on="t", how="anti")
            per = miss.join(unread, on="t", how="anti").join(per, on="t", how="left").fill_null(0.0)
        else:
            per = miss.join(per, on="t", how="left").fill_null(0.0)
        rec = {"misses": per.height}
        for pool, y in (("", per), ("_np", per.filter(pl.col("pool") == "z_np"))):
            for k in stats:
                rec[f"{k}{pool}"], rec[f"{k}{pool}_P"] = float(y[f"{k}_arm"].mean()), float(y[f"{k}_P"].mean())
        rec["hidden"] = {f"{k}_w{w}": w / 100 * rec[k] for k in stats for w in (32, 20)}
        out["z"][arm] = rec
    # M4 world: the prior's per-truth c under each set
    o = ac.ROOT / "data/tmp/assembly_20261119/m4"
    t = pl.read_parquet(o / "truths.parquet").select("t", "mol_id")
    s = pl.read_parquet(ac.MMP / "sample.parquet").filter(pl.col("group") == "target").select(
        pl.col("id").cast(pl.Int64).alias("mol_id"), h1=pl.any_horizontal(H1_ROUTES), grammar="grammar",
        literal="exchanged")
    t = t.join(s, on="mol_id", how="left")
    assert t["h1"].null_count() == 0
    c = pl.read_parquet(o / "cuts.parquet").join(pl.read_parquet(o / "rr_by_cut.parquet"), on=["t", "b1"], how="left")
    c = c.filter("k2_tnone")
    per = c.group_by("t").agg(can=pl.col("rr_prior").filter("canonical").max(), best=pl.col("rr_prior").max(),
                              mean=pl.col("rr_prior").mean(), held_can=pl.col("canonical").any())
    t = t.join(per, on="t", how="left").with_columns(pl.col(*stats).fill_null(0.0), pl.col("held_can").fill_null(False))
    sets = {"all": pl.lit(True), "residual": ~pl.col("h1") & ~pl.col("grammar"), "beyond_union": ~pl.col("h1"),
            "beyond_literal": ~pl.col("literal")}
    held_any = pl.read_parquet(o / "cuts.parquet").group_by("t").agg(pl.col("k2_tnone").any().alias("any_held"))
    t = t.join(held_any, on="t", how="left").with_columns(pl.col("any_held").fill_null(False))
    # each statistic's ratio of arm to P over the same truths and cuts of the spectral panel
    ratios = {}
    for src, x in (("m4s", rr.filter(pl.col("panel") == "m4s")),
                   ("z_np", rr.filter((pl.col("panel") == "z") & (pl.col("pool") == "z_np")))):
        for arm in arms:
            per_ = _per_truth(x, arm)
            if per_.height:
                ratios[(src, arm)] = {"truths": per_.height} | {
                    k: float(per_[f"{k}_arm"].mean() / max(per_[f"{k}_P"].mean(), 1e-9)) for k in stats}
    for name, f in sets.items():
        x = t.filter(f)
        rec = {"truths": x.height, "held_canonical": float(x["held_can"].mean()), "held_any": float(x["any_held"].mean()),
               "prior_c": {k: float(x[k].mean()) for k in stats}}
        for (src, arm), r in ratios.items():
            rec.setdefault(src, {})[arm] = {k: r[k] * rec["prior_c"][k] for k in stats} | {
                f"{k}_hidden_w{w}": w / 100 * r[k] * rec["prior_c"][k] for k in stats for w in (32, 20)}
        out["m4"][name] = rec
    out["ratios"] = {"|".join(k): v for k, v in ratios.items()}
    (OUT / "hidden.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["panels", "eval", "train", "fit", "score", "hidden"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--molecules", type=int, default=60_000)
    args = ap.parse_args()
    if args.stage == "panels":
        report = panels()
    elif args.stage == "eval":
        report = evaluate(args.workers)
    elif args.stage == "train":
        report = train_data(args.molecules, workers=args.workers)
    elif args.stage == "fit":
        report = fit()
    elif args.stage == "score":
        report = score()
    else:
        report = hidden()
    print(json.dumps(report, indent=1, default=str)[:20000], flush=True)


if __name__ == "__main__":
    main()
