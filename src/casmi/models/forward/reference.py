"""Reference retrieval for the retrieval-augmented forward model (`casmi.forward.rag`).

A target structure is conditioned on the measured spectra of its nearest library structure (Morgan r2
Tanimoto). Everything on the library side is fixed and query-independent, so it is computed once:

  pool           the reference spectra: training-eligible store rows (the trainer's own exclusions, so no
                 held-out structure, query spectrum or C1 mirror is ever a reference), grouped by molecule
  annotations    every pool spectrum annotated onto its molecule's item table (`casmi.forward.data`): per
                 (formula, item) the strongest matching peak's weight, sqrt intensity normalised over the
                 spectrum exactly as the likelihood weighs peaks, plus the annotated weight share
  neighbours     per target molecule of a store, its nearest pool molecules by Tanimoto, the target's own
                 metric key excluded (leave-self-out; tautomers and stereoisomers included)

Alignment needs no reference encoding at all. Fragment formulas are hashed linearly
(`formula_keys`: key(u - delta) = key(u) - key(delta) exactly), so a target formula u finds the reference
formula u ("same": the modification lies outside the fragment) and u - delta ("shifted": inside it,
delta = target formula - reference formula) by a sorted lookup. Atoms are mapped by matching
Weisfeiler-Lehman environments of radius 0..3 (`wl_hashes`, Morgan-like, linear time), which tells each
target atom, and so each fragment, whether it lies in the part shared with the reference.

    uv run python -m casmi.forward.reference pool --out DIR          # CPU: pool, keys, annotations
    uv run python -m casmi.forward.reference neighbours --out DIR    # CUDA: corpus targets
    uv run python -m casmi.forward.reference neighbours --out DIR --store S --candidates C.parquet --name NAME

A candidate table covers the candidates' store rows (`store_row` column, else looked up in the store's
smiles.parquet); a collator finds a molecule's row by the same store index it collates (`Neighbours.of`).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit

from casmi import chem
from casmi.chem import ELEMENTS, MORGAN_BITS, morgan_fingerprints
from casmi.forward.data import I_H, I_O, ITEMS, BatchShape, Collator
from casmi.molstore import MolStore
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[4]
# Odd 64-bit multipliers per element (fixed): a formula's key is its count vector's dot product with them,
# modulo 2^64. Linear, so shifts by a formula difference are exact; collisions are ~2^-64 per pair.
FORMULA_MULT = (np.random.default_rng(0x5EEDF0E7).integers(0, 1 << 63, len(ELEMENTS), dtype=np.uint64) << np.uint64(1)) | np.uint64(1)
WL_RADIUS = 3
MAPPED_RADIUS = 2  # an atom is "mapped" when its radius-2 environment occurs in the reference


def formula_keys(formulas: np.ndarray) -> np.ndarray:
    """(U,) uint64 linear keys of (U, n_elements) formula count vectors."""
    with np.errstate(over="ignore"):
        return (formulas.astype(np.int64).astype(np.uint64) * FORMULA_MULT).sum(1, dtype=np.uint64)


@njit(cache=True)
def _mix(x):
    # splitmix64 finaliser
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def wl_hashes(atom_feat, bonds, bond_type, radius):
    """(n, radius + 1) uint64 Weisfeiler-Lehman environment hashes: radius 0 is the atom's element, degree,
    hydrogens, charge, aromaticity and ring membership; radius r mixes each atom's radius r-1 hash with the
    order-free sum of its neighbours' (bond type, radius r-1 hash), as Morgan's iteration does."""
    n = atom_feat.shape[0]
    h = np.empty((n, radius + 1), np.uint64)
    for i in range(n):
        x = np.uint64(0x9E3779B97F4A7C15)
        for c in range(6):
            x = _mix(x ^ np.uint64(atom_feat[i, c] + 7 * c + 1))
        h[i, 0] = x
    for r in range(1, radius + 1):
        acc = np.zeros(n, np.uint64)
        for e in range(bonds.shape[0]):
            u, v = bonds[e, 0], bonds[e, 1]
            t = np.uint64(bond_type[e]) * np.uint64(0xD6E8FEB86659FD93)
            acc[u] += _mix(h[v, r - 1] ^ t)
            acc[v] += _mix(h[u, r - 1] ^ t)
        for i in range(n):
            h[i, r] = _mix(h[i, r - 1] * np.uint64(31) + acc[i])
    return h


@njit(cache=True)
def correspondence(target, reference):
    """(n_target,) uint8: how many radii, from 0 upward, of each target atom's environment occur in the
    reference molecule (0: not even its atom type; radius + 1: its whole radius-`radius` environment)."""
    n, R = target.shape
    out = np.zeros(n, np.uint8)
    for r in range(R):
        ref = np.sort(reference[:, r])
        for i in range(n):
            if out[i] == r:
                j = np.searchsorted(ref, target[i, r])
                if j < len(ref) and ref[j] == target[i, r]:
                    out[i] = r + 1
    return out


def molecule_hashes(store: MolStore, i: int) -> np.ndarray:
    bonds, bfeat = store.bond_arrays(i)
    return wl_hashes(np.asarray(store.atoms(i)), np.asarray(bonds, np.int64), np.asarray(bfeat[:, 0], np.int64),
                     WL_RADIUS)


def molecule_formula(store: MolStore, i: int) -> np.ndarray:
    """The whole molecule's formula: its heaviest fragment formula (the uncut molecule is a fragment)."""
    fv, fm = store.formula_table(i)
    return np.asarray(fv[int(np.argmax(fm))])


# ---------------------------------------------------------------------------------------------- pool


@dataclass
class Pool:
    """Reference spectra grouped by corpus molecule (CSR over molecule ids) with what assignment reads,
    and their annotations (CSR over pool positions)."""

    spec: np.ndarray       # (P,) store rows, grouped by molecule
    mol_off: np.ndarray    # (n_corpus + 1,) pool positions of molecule m: mol_off[m]:mol_off[m + 1]
    adduct: np.ndarray     # (P,) int16
    mode: np.ndarray       # (P,) int8, 1 positive
    domain: np.ndarray     # (P,) int8
    lib: np.ndarray        # (P,) int8
    ce: np.ndarray         # (P,) float32 mean collision energy, NaN unknown
    ann_off: np.ndarray    # (P + 1,)
    ann_formula: np.ndarray  # (A,) int16 formula index local to the molecule's formula table (< MAX_FRAGMENTS)
    ann_item: np.ndarray   # (A,) uint8
    ann_w: np.ndarray      # (A,) float16 weight of the strongest peak matching the item
    explained: np.ndarray  # (P,) float32 weight share of peaks matching any item

    @classmethod
    def load(cls, root: Path) -> Pool:
        # Plain views of the maps: `np.memmap` slicing costs microseconds a call (`casmi.molstore.MolStore`).
        return cls(**{k: np.asarray(np.load(root / f"pool_{k}.npy", mmap_mode="r")) for k in cls.__dataclass_fields__})

    def save(self, root: Path) -> None:
        for k in self.__dataclass_fields__:
            np.save(root / f"pool_{k}.npy", getattr(self, k))

    def has(self, m: int) -> bool:
        return self.mol_off[m + 1] > self.mol_off[m]


def mean_ce(ce: np.ndarray) -> np.ndarray:
    known = np.isfinite(ce)
    n = known.sum(1)
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, np.where(known, ce, 0).sum(1) / np.maximum(n, 1), np.nan).astype(np.float32)


class _Annotator:
    """Per-process annotation state: the trainer's collator matching, without a batch shape."""

    def __init__(self, spectra: SpectrumStore, store: MolStore, max_peaks: int, power: float):
        self.spectra = spectra
        self.store = store
        shape = BatchShape(*([1] * len(BatchShape.__dataclass_fields__)))
        self.collator = Collator(self.spectra, shape, max_peaks=max_peaks, intensity_power=power, pair_codes=False)
        self.power = power

    def __call__(self, specs: np.ndarray):
        sp, st = self.spectra, self.store
        lens, formula, item, weight, explained = [], [], [], [], []
        for s in specs:
            m = int(sp.mol_id[s])
            fv, fm = st.formula_table(m)
            fm = np.asarray(fm, np.float64)
            _, _, it, pk, flat, _ = self.collator.match(int(s), fm, fv[:, I_H].astype(np.int64),
                                                        fv[:, I_O].astype(np.int64), np.argsort(fm, kind="stable"))
            w = it.astype(np.float64) ** self.power
            w = w / w.sum()
            pw = w[pk]
            # Strongest peak per (formula, item); flat = formula * ITEMS + item.
            order = np.lexsort((-pw, flat))
            flat, pw = flat[order], pw[order]
            first = np.r_[True, flat[1:] != flat[:-1]] if len(flat) else np.zeros(0, bool)
            flat, pw = flat[first], pw[first]
            lens.append(len(flat))
            assert len(fm) <= np.iinfo(np.int16).max + 1, "formula tables are bounded by the fragment limit"
            formula.append((flat // ITEMS).astype(np.int16))
            item.append((flat % ITEMS).astype(np.uint8))
            weight.append(pw.astype(np.float16))
            explained.append(float(w[np.unique(pk)].sum()) if len(pk) else 0.0)
        cat = lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dt)  # noqa: E731
        return (np.array(lens, np.int64), cat(formula, np.int16), cat(item, np.uint8), cat(weight, np.float16),
                np.array(explained, np.float32))


_ANNOTATOR: _Annotator | None = None


def _annotate_chunk(args):
    global _ANNOTATOR
    spectra_path, molstore, max_peaks, power, specs = args
    if _ANNOTATOR is None:
        _ANNOTATOR = _Annotator(SpectrumStore(spectra_path), MolStore(molstore), max_peaks, power)
    return _ANNOTATOR(specs)


def reference_spectra(spectra: SpectrumStore, store: MolStore, splits: Path, cfg) -> np.ndarray:
    """Store rows usable as references: exactly the forward trainer's training spectra (eligible, not of a
    held-out structure, not a C1 query spectrum or its mirror)."""
    from casmi.training import eligible_spectra

    mask = eligible_spectra(spectra, store, cfg)
    mask[np.isin(spectra.mol_id, np.load(splits / "train_excluded_mols.npy"))] = False
    mask[np.load(splits / "train_excluded_spectra.npy")] = False
    return np.flatnonzero(mask)


def build_pool(spectra: SpectrumStore, molstore: Path, specs: np.ndarray, max_peaks: int, power: float,
               workers: int) -> Pool:
    """The pool of reference spectra `specs` (store rows of molecules in the corpus store at `molstore`)."""
    specs = specs[np.argsort(spectra.mol_id[specs], kind="stable")]
    chunks = np.array_split(specs, max(1, len(specs) // 4096))
    jobs = [(spectra.path, molstore, max_peaks, power, c) for c in chunks]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver")) as ex:
        parts = list(ex.map(_annotate_chunk, jobs))
    return assemble_pool(spectra, len(MolStore(molstore)), specs, parts)


def annotate_pool(spectra: SpectrumStore, store: MolStore, specs: np.ndarray, max_peaks: int, power: float) -> Pool:
    """`build_pool` in this process, for small pools."""
    specs = specs[np.argsort(spectra.mol_id[specs], kind="stable")]
    return assemble_pool(spectra, len(store), specs, [_Annotator(spectra, store, max_peaks, power)(specs)])


def assemble_pool(spectra: SpectrumStore, n_mols: int, specs: np.ndarray, parts: list[tuple]) -> Pool:
    """A pool from molecule-sorted spectra `specs` and their annotations (`_Annotator` outputs, in order)."""
    counts = np.bincount(spectra.mol_id[specs], minlength=n_mols)
    lens = np.concatenate([p[0] for p in parts])
    mode = (spectra.adducts.charge[spectra.adduct_id[specs]] > 0).astype(np.int8)
    return Pool(spec=specs, mol_off=np.r_[0, np.cumsum(counts)].astype(np.int64),
                adduct=spectra.adduct_id[specs].astype(np.int16), mode=mode,
                domain=spectra.domain_id[specs].astype(np.int8), lib=spectra.lib_id[specs].astype(np.int8),
                ce=mean_ce(spectra.ce[specs]), ann_off=np.r_[0, np.cumsum(lens)].astype(np.int64),
                ann_formula=np.concatenate([p[1] for p in parts]), ann_item=np.concatenate([p[2] for p in parts]),
                ann_w=np.concatenate([p[3] for p in parts]), explained=np.concatenate([p[4] for p in parts]))


# ------------------------------------------------------------------------------------------ neighbours


def _key_codes(*key_lists: list[str | None]) -> list[np.ndarray]:
    """Shared integer codes of metric keys (-1 for none), so equality is an integer compare on the GPU."""
    vocab: dict[str, int] = {}
    return [np.array([-1 if k is None else vocab.setdefault(k, len(vocab)) for k in keys], np.int64)
            for keys in key_lists]


def _unpack(packed: torch.Tensor) -> torch.Tensor:
    """(n, MORGAN_BITS / 64) packed fingerprints (numpy packbits order) -> (n, MORGAN_BITS) float16 bits."""
    as_bytes = packed.view(torch.uint8)
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    return ((as_bytes[..., None] >> shifts) & 1).view(packed.shape[0], -1).half()


@torch.no_grad()
def nearest(target_fp: np.ndarray, target_key: np.ndarray, pool_fp: np.ndarray, pool_key: np.ndarray, k: int,
            device: torch.device, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Top-`k` pool rows by Tanimoto for every target, never one of the target's own metric key:
    ((n, k) int32 pool rows, -1 where fewer exist; (n, k) float32 similarities). Bit intersections are an
    exact float16 GEMM on 0/1 vectors (counts <= 2048 are exact in float16)."""
    pool_bits = _unpack(torch.from_numpy(pool_fp).to(device))
    pool_n = pool_bits.float().sum(1)
    pool_k = torch.from_numpy(pool_key).to(device)
    out_i = np.full((len(target_fp), k), -1, np.int32)
    out_s = np.zeros((len(target_fp), k), np.float32)
    for a in range(0, len(target_fp), chunk):
        bits = _unpack(torch.from_numpy(target_fp[a:a + chunk]).to(device))
        inter = (bits @ pool_bits.T).float()
        union = bits.float().sum(1, keepdim=True) + pool_n[None] - inter
        sim = torch.where(union > 0, inter / union.clamp(min=1), 0)
        tk = torch.from_numpy(target_key[a:a + chunk]).to(device)
        sim = sim.masked_fill((tk[:, None] == pool_k[None]) & (tk[:, None] >= 0), -1.0)
        s, i = sim.topk(min(k, sim.shape[1]), dim=1)
        i = torch.where(s >= 0, i, -1)
        out_i[a:a + chunk, : i.shape[1]] = i.cpu().numpy()
        out_s[a:a + chunk, : s.shape[1]] = s.clamp(min=0).cpu().numpy()
    return out_i, out_s


@dataclass
class Neighbours:
    """Per target molecule, the nearest pool molecules (corpus mol ids, -1 padding) and their Tanimoto
    similarities, best first. Targets are rows of their molecule store: `rows` (sorted) when the table covers
    some of them, every row when None."""

    mol: np.ndarray  # (n, K) int32
    sim: np.ndarray  # (n, K) float32
    rows: np.ndarray | None = None  # (n,) int64 sorted store rows, or None: row i is store row i

    def of(self, i: int) -> int | None:
        """The table row of store row `i`, None if the table does not cover it."""
        if self.rows is None:
            return i
        j = int(np.searchsorted(self.rows, i))
        return j if j < len(self.rows) and self.rows[j] == i else None

    @classmethod
    def load(cls, path: Path) -> Neighbours:
        z = np.load(path)
        return cls(z["mol"], z["sim"], z["rows"] if "rows" in z.files else None)

    def save(self, path: Path) -> None:
        extra = {} if self.rows is None else {"rows": self.rows}
        np.savez(path, mol=self.mol, sim=self.sim, **extra)

    def share(self, root: Path) -> None:
        """Write the arrays as `.npy` files under `root` for `mapped` (an `.npz` cannot be memory-mapped)."""
        root.mkdir(parents=True, exist_ok=True)
        for k in self.__dataclass_fields__:
            if getattr(self, k) is not None:
                np.save(root / f"{k}.npy", getattr(self, k))

    @classmethod
    def mapped(cls, root: Path) -> Neighbours:
        """A `share`d table as read-only plain views of its maps: processes mapping it share one page-cache copy."""
        def view(k):
            return np.asarray(np.load(root / f"{k}.npy", mmap_mode="r")) if (root / f"{k}.npy").exists() else None
        return cls(view("mol"), view("sim"), view("rows"))


def metric_keys(smiles: list[str], workers: int) -> list[str | None]:
    """`casmi.chem.metric_key` of each SMILES, through the project-wide key store (`casmi.chem.metric_keys`)."""
    return [k.decode() or None for k in chem.metric_keys(smiles, workers).tolist()]


def main() -> None:
    from casmi.forward.train import TrainConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["pool", "neighbours"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--molstore", type=Path, default=ROOT / "data/molstore/corpus")
    ap.add_argument("--candidates", type=Path, help="neighbours: parquet of target smiles (metric_key, store_row)")
    ap.add_argument("--store", type=Path, help="neighbours: the candidates' molecule store (with smiles.parquet)")
    ap.add_argument("--name", default="corpus")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig()
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
    assert (structures["mol_id"].to_numpy() == np.arange(structures.height)).all()
    keys_path = args.out / "structure_keys.parquet"

    if args.step == "pool":
        spectra = SpectrumStore()
        specs = reference_spectra(spectra, MolStore(args.molstore), args.splits, cfg)
        pool = build_pool(spectra, args.molstore, specs, cfg.max_peaks, cfg.intensity_power, args.workers)
        pool.save(args.out)
        smiles = structures["smiles"].to_list()
        if not keys_path.exists():
            pl.DataFrame({"mol_id": structures["mol_id"], "metric_key": metric_keys(smiles, args.workers)}).write_parquet(keys_path)
        if not (args.out / "structure_morgan.npy").exists():
            np.save(args.out / "structure_morgan.npy", morgan_fingerprints(smiles, workers=args.workers))
        summary = json.dumps({
            "spectra": int(len(pool.spec)), "molecules": int((np.diff(pool.mol_off) > 0).sum()),
            "annotations": int(len(pool.ann_item)), "splits": str(args.splits), "max_peaks": cfg.max_peaks,
            "intensity_power": cfg.intensity_power, "morgan_bits": MORGAN_BITS}, indent=2)
        (args.out / "pool.json").write_text(summary)
        print(summary, flush=True)
        return

    pool = Pool.load(args.out)
    keys = pl.read_parquet(keys_path)["metric_key"].to_list()
    fps = np.load(args.out / "structure_morgan.npy")
    pool_mols = np.flatnonzero(np.diff(pool.mol_off) > 0)
    if args.candidates is None:
        target_fp, target_keys, rows = fps, keys, None
    else:
        cands = pl.read_parquet(args.candidates)
        if "store_row" not in cands.columns:
            stored = pl.read_parquet(args.store / "smiles.parquet")["smiles"].to_list()
            index = {s: i for i, s in enumerate(stored)}
            cands = cands.with_columns(store_row=pl.Series([index[s] for s in cands["smiles"].to_list()], dtype=pl.Int64))
        cands = cands.unique("store_row").sort("store_row")
        smiles, rows = cands["smiles"].to_list(), cands["store_row"].to_numpy().astype(np.int64)
        target_fp = morgan_fingerprints(smiles, workers=args.workers)
        target_keys = cands["metric_key"].to_list() if "metric_key" in cands.columns else metric_keys(smiles, args.workers)
    tcode, pcode = _key_codes(target_keys, [keys[m] for m in pool_mols])
    idx, sim = nearest(target_fp, tcode, fps[pool_mols], pcode, args.k, torch.device("cuda"))
    mol = np.where(idx >= 0, pool_mols[np.maximum(idx, 0)], -1).astype(np.int32)
    Neighbours(mol, sim.astype(np.float32), rows).save(args.out / f"neighbours_{args.name}.npz")
    sim = sim[idx[:, 0] >= 0] if len(sim) else sim
    print(f"{args.name}: {len(mol)} targets; nearest similarity quantiles (10/50/90%): "
          f"{np.quantile(sim[:, 0], [.1, .5, .9]).round(3).tolist()}; >= .6: {(sim[:, 0] >= .6).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
