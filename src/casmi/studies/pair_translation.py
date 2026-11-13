"""Does translation from a reference hold? (docs/ideas.md 31, 32, 35; ABLATIONS "Pair translation")

The formulation: (reference structure, its spectrum, query spectrum, exact formula difference) -> query
structure. Three things it rests on are measured here, with `casmi.studies.mmp_reach`'s substituent exchange
as the relation between the two structures (one substituent, a hydrogen included, swapped on a shared core;
structures as stereo-free canonical tautomers, cores compared as strings):

`cuts`, `pairs`   how many pairs of library molecules with measured spectra are one exchange apart, or within
                  two (a shared core under two marks that is at least half of both), held-out molecules left
                  out; their Morgan Tanimoto, and the Tanimoto bands of all pairs from a sample of anchors.
`localise`        whether the peaks that move by the formula difference and the peaks that stay name the edited
                  site. A reference peak is unshifted if the target has a peak at its m/z and shifted if it has
                  one at m/z + (target mass - reference mass); the reference's peaks are explained by
                  `casmi.fragments` atom sets; a candidate site is a cut of the reference from which the
                  generator (`casmi.generate.exchange`) makes a product of the target's formula, and it scores by
                  the shifted peaks whose fragments hold its substituent and the unshifted ones whose fragments
                  avoid it. Read: the target's place among the generator's products ranked by their site,
                  against chance, against the same score with the peak labels permuted, and against the
                  generator's own order. `--eval` does the same for evaluation queries and the analog seeds that
                  reach their truth.
`positions`       for every evaluation truth a seed reaches by one exchange (`exchange_bench reach`), how many
                  distinct products that one seed gives for the truth's formula: whether 25 slots cover the
                  positions once the seed is right.

    python -m casmi.studies.pair_translation cuts --out OUT --workers 3
    python -m casmi.studies.pair_translation pairs --out OUT --workers 3
    python -m casmi.studies.pair_translation localise --out OUT --workers 3 [--eval]
    python -m casmi.studies.pair_translation positions --out OUT --workers 3
    python -m casmi.studies.pair_translation report --out OUT

Every stage writes its tables under OUT and is skipped (or resumed by shard) when they exist.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from scipy.special import gammaln

from casmi.analogs import _clean, _store
from casmi.chem import ELECTRON, MONOISOTOPIC, formula_mass, metric_key, morgan_fingerprints, parse_formula
from casmi.data.library import reference_store, reference_structures
from casmi.e2s.data import held_out_keys
from casmi.forward.data import H_SHIFTS, MATCH_ABS, MATCH_PPM
from casmi.fragments import atom_mask, fragment, mol_graph
from casmi.generate import exchange
from casmi.generate.edits import _terminal_group_atoms
from casmi.generate.exchange import SeedCut, Vocabulary, load_vocabulary
from casmi.spectra import SpectrumStore
from casmi.studies.mmp_reach import (
    HYDROGEN,
    _doubles,
    _formula,
    _hashes,
    _markdown,
    _missing,
    _staged,
    _write,
    couple,
    cut,
    emitted,
    graph,
    marked_core,
    single_cuts,
    sites,
    standardise,
)

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[3]
SPLITS = ROOT / "data/splits"
WORLD = ROOT / "data/tmp/mmp_20261109"  # `mmp_reach`'s vocabulary
BENCH = ROOT / "data/tmp/serve_20261110/exchange"  # `exchange_bench`'s benchmark, seeds and reach shards
ANALOGS = ROOT / "data/eval/analogs.parquet"  # the served analog search's rows: (qid, mol_id, sim)
BANDS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # lower edges of the Tanimoto bands; pairs under the first are not counted
PROTONATED = ("[M+H]+", "[M-H]-")  # the adducts whose fragments the explanation below writes
PAIR_DA = 0.01  # two measured peaks are one m/z (or one shifted m/z) within this
MERGE_DA = 0.005  # peaks of one molecule's spectra closer than this are one peak
JOIN_ROWS = 20_000_000  # rows a part of a core self-join is sized for
MAX_SPECTRA = 32  # spectra pooled per molecule and adduct (the first by store row)
M_H = MONOISOTOPIC["H"]
NONE, UNSHIFTED, SHIFTED, BOTH = range(4)
TOPS = (1, 5, 25)
CLOSE = 0.75  # a reference is close to a target when their shared core is at least this part of the target
SMALL = (3, 8)  # heavy atoms of the larger substituent of an exchange counted as a small edit

SINGLE = {"id": pl.UInt32, "core": pl.UInt64, "sub": pl.String, "n_core": pl.UInt16, "n_sub": pl.UInt16}
DOUBLE = {"id": pl.UInt32, "core": pl.UInt64}
MOLS = {"id": pl.UInt32, "canonical": pl.String, "key": pl.String, "heavy": pl.UInt16, "formula": pl.String}


# ------------------------------------------------------------------------------------------------ cuts
def _cuts(task: tuple[int, str]) -> tuple[tuple | None, list[tuple], list[int]]:
    """A structure's MOLS row, its single cuts (the core as a hash) and the hashes of its cores under two marks
    that are at least half of it. None and nothing for a structure `standardise` rejects or RDKit does not read
    back."""
    i, smiles = task
    std = standardise(smiles)
    mol = Chem.MolFromSmiles(std[0]) if std is not None else None
    if mol is None:
        return None, [], []
    found = single_cuts(mol)
    hashes = _hashes([c.core for c in found]).tolist()
    singles = [(i, h, c.subs[0], c.n_core, c.n_subs[0]) for h, c in zip(hashes, found, strict=True)]
    doubles = _hashes(sorted({row[1] for row in _doubles((i, std[0]))})).tolist()
    return (i, *std, mol.GetNumHeavyAtoms(), _formula(mol, range(mol.GetNumAtoms()))), singles, doubles


def library() -> pl.DataFrame:
    """The library's molecules no training role is denied: (id, smiles, e180)."""
    held = held_out_keys(SPLITS).tolist()
    return (reference_structures(["mol_id", "key", "smiles", "libs"]).filter(~pl.col("key").is_in(held))
            .select(id="mol_id", smiles="smiles", e180=pl.col("libs").list.contains("enveda-180")))


def cuts(args: argparse.Namespace) -> None:
    started = time.monotonic()
    structures = library()
    print(f"{structures.height} library molecules outside the hold-out", flush=True)
    for shard, path in _missing(args.out / "cuts", "mols", args.shards, started, args.minutes):
        part = structures.filter(pl.col("id") % args.shards == shard)
        mols, singles, doubles = [], [], []
        with mp.get_context("forkserver").Pool(args.workers) as pool:
            for mol, single, double in pool.imap_unordered(_cuts, part.select("id", "smiles").iter_rows(), chunksize=16):
                if mol is not None:
                    mols.append(mol)
                    singles.extend(single)
                    doubles.extend((mol[0], h) for h in double)
        _write(pl.DataFrame(singles, schema=SINGLE, orient="row"), path.with_name(f"single-{shard:03d}.parquet"))
        _write(pl.DataFrame(doubles, schema=DOUBLE, orient="row"), path.with_name(f"double-{shard:03d}.parquet"))
        _write(pl.DataFrame(mols, schema=MOLS, orient="row").sort("id"), path)  # last: the shard is done
        print(f"shard {shard}: {len(mols)} of {part.height} molecules cut, {len(singles)} single and {len(doubles)} "
              f"double cores, {time.monotonic() - started:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ pairs
def _parts(frame: pl.DataFrame, parts: int) -> Iterable[pl.DataFrame]:
    """`frame` split by its core, so that a join on the core is made a part at a time."""
    yield from frame.with_columns(part=pl.col("core") % parts).partition_by("part", include_key=False)


def one_pairs(singles: pl.DataFrame, keys: pl.DataFrame, parts: int = 64) -> pl.DataFrame:
    """Ordered pairs (a, b) of the molecules of `keys` (id, key) one exchange apart, reference first: they share
    a marked core that is at least half of b, and are not one structure. `generator` says some such core carries a
    vocabulary substituent on b (`singles.vocab`): the generator makes b from a. `edit` is the heavy atoms of the
    larger of the two substituents, the least over the cores they share, and `share` the largest part of b such a
    core is."""
    singles = singles.join(keys.select("id"), on="id", how="semi")
    share = (pl.col("n_core") / (pl.col("n_core") + pl.col("n_sub"))).cast(pl.Float32)
    targets = (singles.filter(pl.col("n_core") >= pl.col("n_sub"))
               .select("core", b="id", generator="vocab", n_b="n_sub", share=share))
    found = [part.join(singles.select("core", a="id", n_a="n_sub"), on="core").filter(pl.col("a") != pl.col("b"))
             .group_by("a", "b").agg(pl.col("generator").any(), edit=pl.max_horizontal("n_a", "n_b").min(), share=pl.col("share").max())
             for part in _parts(targets, parts)]
    return (pl.concat(found).group_by("a", "b").agg(pl.col("generator").any(), pl.col("edit").min(), pl.col("share").max())
            .join(keys.rename({"id": "a", "key": "key_a"}), on="a").join(keys.rename({"id": "b", "key": "key_b"}), on="b")
            .filter(pl.col("key_a") != pl.col("key_b")).drop("key_a", "key_b").sort("a", "b"))


def two_pairs(doubles: pl.DataFrame, keys: pl.DataFrame, parts: int = 64) -> pl.DataFrame:
    """Unordered pairs (a < b) of the molecules of `keys` that share a core under two marks (at least half of
    each, as `mmp_reach._doubles` keeps them) and are not one structure: at most two exchanges apart."""
    doubles = doubles.join(keys.select("id"), on="id", how="semi")
    found = [part.select("core", a="id").join(part.select("core", b="id"), on="core").filter(pl.col("a") < pl.col("b"))
             .select("a", "b").unique() for part in _parts(doubles, parts)]
    return (pl.concat(found).unique()
            .join(keys.rename({"id": "a", "key": "key_a"}), on="a").join(keys.rename({"id": "b", "key": "key_b"}), on="b")
            .filter(pl.col("key_a") != pl.col("key_b")).drop("key_a", "key_b").sort("a", "b"))


def join_size(frame: pl.DataFrame, targets: pl.Expr | None = None) -> int:
    """Rows a self-join of `frame` on its core makes (of the `targets` rows with all rows)."""
    sizes = frame.group_by("core").agg(n=pl.len(), t=pl.len() if targets is None else targets.sum())
    return int(sizes.select((pl.col("n").cast(pl.Int64) * pl.col("t").cast(pl.Int64)).sum()).item())


def pair_tanimoto(fp: np.ndarray, a: np.ndarray, b: np.ndarray, chunk: int = 1 << 18) -> np.ndarray:
    """Tanimoto of the packed fingerprints at rows `a` and `b`, pair by pair."""
    out = np.zeros(len(a), np.float32)
    for i in range(0, len(a), chunk):
        x, y = fp[a[i:i + chunk]], fp[b[i:i + chunk]]
        inter = np.bitwise_count(x & y).sum(1, dtype=np.int32)
        union = np.bitwise_count(x | y).sum(1, dtype=np.int32)
        out[i:i + chunk] = inter / np.maximum(union, 1)
    return out


def band(tanimoto: np.ndarray) -> np.ndarray:
    """The index of each similarity's band in `BANDS`, -1 under the first."""
    return np.searchsorted(np.array(BANDS, np.float32), tanimoto, side="right") - 1


def band_counts(fp: np.ndarray, anchors: np.ndarray, threads: int) -> np.ndarray:
    """(len(anchors), len(BANDS)) counts of the other fingerprints in each band around each anchor row."""
    bits = np.bitwise_count(fp).sum(1, dtype=np.int32)

    def one(i: int) -> np.ndarray:
        inter = np.bitwise_count(fp & fp[i]).sum(1, dtype=np.int32)
        sim = (inter / np.maximum(bits + bits[i] - inter, 1)).astype(np.float32)
        sim[i] = -1.0
        return np.bincount(band(sim) + 1, minlength=len(BANDS) + 1)[1:]

    with ThreadPoolExecutor(threads) as pool:
        return np.stack(list(pool.map(one, anchors.tolist())))


def trainable_spectra(store: SpectrumStore, mols: Iterable[int]) -> pl.DataFrame:
    """(row, id, mode, adduct) of the high-resolution library spectra of `mols` that training may read."""
    held = np.zeros(len(store), bool)
    held[np.load(SPLITS / "train_excluded_spectra.npy")] = True
    return (store.meta.select(id="mol_id", mode="mode", adduct="adduct", high_res="high_res").with_row_index("row")
            .filter(pl.col("high_res") & ~pl.Series(held) & pl.col("id").is_in(list(mols))).drop("high_res"))


def masks(spectra: pl.DataFrame, by: str, values: Sequence[str], size: int) -> np.ndarray:
    """Per molecule id (below `size`), a bit for each of `values` of `by` that some spectrum of it has."""
    assert len(values) <= 64
    out = np.zeros(size, np.uint64)
    have = spectra.select("id", by).unique().filter(pl.col(by).is_in(list(values)))
    bit = np.uint64(1) << np.array([values.index(v) for v in have[by].to_list()], np.uint64)
    np.bitwise_or.at(out, have["id"].to_numpy(), bit)
    return out


def described(found: pl.DataFrame, mols: pl.DataFrame, fp: np.ndarray, spectra: pl.DataFrame) -> pl.DataFrame:
    """`found` (a, b, ...) with the pair's `tanimoto`, whether both are enveda-180 molecules or one is, and
    whether they share an ion mode, an adduct (of the 64 commonest) and a `PROTONATED` adduct among their trainable
    spectra."""
    size = int(mols["id"].max()) + 1
    row = np.full(size, -1, np.int64)
    row[mols["id"].to_numpy()] = np.arange(mols.height)
    a, b = found["a"].to_numpy(), found["b"].to_numpy()
    e180 = mols["e180"].to_numpy()
    flags = {"mode": masks(spectra, "mode", spectra["mode"].unique().sort().to_list(), size),
             "adduct": masks(spectra, "adduct", spectra["adduct"].value_counts(sort=True)["adduct"].head(64).to_list(), size),
             "protonated": masks(spectra, "adduct", PROTONATED, size)}
    return found.with_columns(tanimoto=pl.Series(pair_tanimoto(fp, row[a], row[b])),
                              e180=pl.Series(e180[row[a]].astype(np.int8) + e180[row[b]]),
                              **{name: pl.Series((mask[a] & mask[b]) != 0) for name, mask in flags.items()})


def pairs(args: argparse.Namespace) -> None:
    out = args.out
    assert len(list((out / "cuts").glob("mols-*.parquet"))) == args.shards, "run `cuts` to the end first"
    cut_mols = pl.read_parquet(out / "cuts/mols-*.parquet").join(library().select("id", "e180"), on="id").sort("id")
    store = reference_store()
    spectra = _staged(out / "spectra.parquet", lambda: trainable_spectra(store, cut_mols["id"].to_list()))
    mols = cut_mols.filter(pl.col("id").is_in(spectra["id"].unique().to_list()))  # pairs are of measured molecules
    keys = mols.select("id", "key")
    print(f"{cut_mols.height} molecules cut, {mols.height} with trainable high-resolution spectra", flush=True)
    vocab = pl.read_parquet(WORLD / "vocabulary.parquet").filter(pl.col("cores") >= args.min_cores)["sub"]

    def one() -> pl.DataFrame:
        singles = pl.read_parquet(out / "cuts/single-*.parquet").with_columns(vocab=pl.col("sub").is_in(vocab.to_list()))
        rows = join_size(singles, pl.col("n_core") >= pl.col("n_sub"))
        print(f"single cuts: {singles.height}, join rows {rows}", flush=True)
        return one_pairs(singles, keys, parts=max(64, rows // JOIN_ROWS + 1))

    def two() -> pl.DataFrame:
        doubles = pl.read_parquet(out / "cuts/double-*.parquet")
        rows = join_size(doubles)
        print(f"double cores: {doubles.height}, join rows {rows}", flush=True)
        return two_pairs(doubles, keys, parts=max(64, rows // JOIN_ROWS + 1))

    found = {"one": _staged(out / "one_raw.parquet", one), "two": _staged(out / "two_raw.parquet", two)}
    fp = morgan_fingerprints(mols["canonical"].to_list(), args.workers)
    for name, frame in found.items():
        print(f"{name}: {frame.height} pairs", flush=True)
        _staged(out / f"{name}.parquet", lambda frame=frame: described(frame, mols, fp, spectra))

    def anchors() -> pl.DataFrame:
        rows = np.sort(np.random.default_rng(0).choice(mols.height, min(args.anchors, mols.height), replace=False))
        counts = band_counts(fp, rows, args.workers)
        return pl.DataFrame({"id": mols["id"].to_numpy()[rows], **{f"band_{i}": counts[:, i] for i in range(len(BANDS))}})

    _staged(out / "anchors.parquet", anchors)


# ------------------------------------------------------------------------------------------------ peaks
def pooled(spectra: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """One peak list (m/z ascending, weight) of several (n, 2) m/z-intensity spectra of one molecule: every
    spectrum scaled to a base peak of 1, peaks within `MERGE_DA` of their neighbour merged (m/z the
    intensity-weighted mean, intensity the largest), weight the square root of the intensity."""
    parts = [np.stack([s[:, 0], s[:, 1] / s[:, 1].max()], 1).astype(np.float64) for s in spectra if len(s)]
    if not parts:
        return np.zeros(0), np.zeros(0)
    peaks = np.concatenate(parts)
    peaks = peaks[np.argsort(peaks[:, 0], kind="stable")]
    group = np.concatenate([[0], np.cumsum(np.diff(peaks[:, 0]) > MERGE_DA)])
    total = np.bincount(group, peaks[:, 1])
    mz = np.bincount(group, peaks[:, 0] * peaks[:, 1]) / total
    top = np.zeros(len(total))
    np.maximum.at(top, group, peaks[:, 1])
    return mz, np.sqrt(top)


def _near(mz: np.ndarray, sorted_mz: np.ndarray, tol: float) -> np.ndarray:
    """Whether each of `mz` has one of `sorted_mz` within `tol`."""
    return np.searchsorted(sorted_mz, mz + tol, side="right") > np.searchsorted(sorted_mz, mz - tol, side="left")


def shifts(mz_a: np.ndarray, mz_b: np.ndarray, delta: float, tol: float = PAIR_DA) -> np.ndarray:
    """Per reference peak: NONE, UNSHIFTED (the target has a peak at its m/z), SHIFTED (at its m/z + `delta`) or
    BOTH. With no difference there is no shift to read and every matched peak is UNSHIFTED."""
    same = _near(mz_a, mz_b, tol)
    moved = _near(mz_a + delta, mz_b, tol) if abs(delta) > 2 * tol else np.zeros(len(mz_a), bool)
    return same * UNSHIFTED + moved * SHIFTED


def explanations(masses: np.ndarray, mz: np.ndarray, positive: bool) -> list[np.ndarray]:
    """Per peak, the fragments (indices into `masses`, neutral atom-set masses) whose ion it can be: the atom
    set with -3..3 hydrogens and a proton added (positive) or removed, within the forward model's tolerance."""
    sign = 1 if positive else -1
    ions = masses[:, None] + (H_SHIFTS[None, :] + sign) * M_H - sign * ELECTRON
    order = np.argsort(ions, axis=None, kind="stable")
    flat = ions.ravel()[order]
    tol = np.maximum(MATCH_PPM * 1e-6 * mz, MATCH_ABS)
    lo, hi = np.searchsorted(flat, mz - tol, side="left"), np.searchsorted(flat, mz + tol, side="right")
    return [np.unique(order[i:j] // len(H_SHIFTS)) for i, j in zip(lo.tolist(), hi.tolist(), strict=True)]


# ------------------------------------------------------------------------------------------------ sites
@dataclass(frozen=True)
class Site:
    """A single cut of a molecule with its atoms: `marker` is what a fragment must hold to carry the
    substituent, the substituent's atoms or, for a hydrogen, the atom it sits on; `anchor` is the core's atom the
    substituent is on."""

    core: str
    sub: str
    n_core: int
    core_formula: str
    marker: frozenset[int]
    anchor: int


def site_cuts(mol: Chem.Mol) -> list[Site]:
    """`mmp_reach.single_cuts` of `mol`, a `Site` per place it is cut (two places may give one core)."""
    bonds, hydrogens = sites(mol)
    out = []
    for b in bonds:
        ends = mol.GetBondWithIdx(b).GetBeginAtomIdx(), mol.GetBondWithIdx(b).GetEndAtomIdx()
        found = {c.core: c for c in cut(mol, bonds=(b,))}
        for core_end, sub_end in (ends, ends[::-1]):
            c = found.get(marked_core(mol, (b,), (), core_end))
            if c is not None:
                out.append(Site(c.core, c.subs[0], c.n_core, c.core_formula, frozenset(_terminal_group_atoms(mol, sub_end, core_end)), core_end))
    for a in hydrogens:
        out.extend(Site(c.core, c.subs[0], c.n_core, c.core_formula, frozenset([a]), a) for c in cut(mol, hydrogens=(a,)))
    return out


def seed_cuts(found: Sequence[Site]) -> tuple[SeedCut, ...]:
    """The generator's cuts of a molecule, each (core, substituent) once."""
    return tuple(dict.fromkeys((s.core, s.sub, s.n_core, s.core_formula) for s in found))


@dataclass
class Product:
    """A structure the generator makes of one seed: its SMILES and its routes, (the seed's core, the substituent
    put on it)."""

    smiles: str
    routes: set[tuple[str, str]]

    @property
    def cores(self) -> set[str]:
        return {core for core, _ in self.routes}


def products(cuts: Sequence[SeedCut], vocab: Vocabulary, formula: str) -> dict[str, Product]:
    """What the generator makes of one seed for one formula, per InChIKey block, in the generator's order
    within a seed (commonest substituent first)."""
    routes: dict[str, tuple[set[tuple[str, str]], list[int]]] = {}
    for (core, sub), count in emitted(cuts, vocab, formula).items():
        smiles = couple(core, (sub,))
        if smiles is not None:
            ways, best = routes.setdefault(smiles, (set(), [0]))
            ways.add((core, sub))
            best[0] = max(best[0], count)
    out: dict[str, Product] = {}
    for smiles in sorted(routes, key=lambda s: (-routes[s][1][0], s)):
        block = exchange.ik14(smiles)
        if block is not None:
            out.setdefault(block, Product(smiles, set())).routes.update(routes[smiles][0])
    return out


def truths(made: dict[str, Product], truth_graph: str, key: str) -> list[str]:
    """The blocks of `made` that are the structure with `key` (`metric_key`; tautomers drawn apart are several)."""
    return [block for block, p in made.items() if graph(p.smiles) == truth_graph and metric_key(p.smiles) == key]


@lru_cache(maxsize=1 << 16)
def heavy(sub: str) -> int:
    """Heavy atoms of a substituent, 0 for the hydrogen."""
    return sum(a.GetAtomicNum() > 1 for a in Chem.MolFromSmiles(sub).GetAtoms())


def edit(made: dict[str, Product], true: Sequence[str], cuts: Sequence[SeedCut]) -> dict:
    """What tells the truth from the other products: the seed's cores the truth is made on (`true_sites`), the
    products made on those cores (`at_site`), the truth's place in the generator's order (`order`), and of the
    truth's smallest exchange the heavy atoms taken off (`old_heavy`) and put on (`new_heavy`)."""
    routes = {route for block in true for route in made[block].routes}
    cores = {core for core, _ in routes}
    old = {core: heavy(sub) for core, sub, *_ in cuts}
    new_heavy, old_heavy = min((heavy(sub), old[core]) for core, sub in routes)
    return {"true_sites": len(cores), "at_site": sum(bool(p.cores & cores) for p in made.values()),
            "order": min(list(made).index(block) for block in true), "old_heavy": old_heavy, "new_heavy": new_heavy}


def placed(scores: np.ndarray, true: np.ndarray) -> tuple[int, int, int]:
    """Where the best of the `true` entries stands in `scores`: (entries above it, entries tied with it, itself
    included, the true ones among those)."""
    best = scores[true].max()
    tied = np.isclose(scores, best, rtol=0, atol=1e-9)
    return int(((scores > best) & ~tied).sum()), int(tied.sum()), int((tied & true).sum())


def site_scores(found: Sequence[Site], member: np.ndarray, explained: Sequence[np.ndarray], weights: np.ndarray,
                shifted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per site, the evidence for it of the shifted peaks and of the unshifted ones: over the peaks (`explained`:
    each one's fragments, rows of `member`, fragments by atoms), the weight times the share of the peak's
    fragments that hold the site's marker whole (a shifted peak) or hold none of it (an unshifted one)."""
    marker = np.zeros((len(found), member.shape[1]), np.float32)
    for s, site in enumerate(found):
        marker[s, list(site.marker)] = 1
    hits = member.astype(np.float32) @ marker.T  # (fragments, sites): marker atoms inside the fragment
    whole, clear = hits == marker.sum(1), hits == 0
    held, avoided = np.zeros(len(found)), np.zeros(len(found))
    for fragments, w, moved in zip(explained, weights.tolist(), shifted.tolist(), strict=True):
        if moved:
            held += w * whole[fragments].mean(0)
        else:
            avoided += w * clear[fragments].mean(0)
    return held, avoided


def covered(peaks_b: tuple[np.ndarray, np.ndarray], mz_a: np.ndarray, delta: float) -> tuple[float, float, float]:
    """The share of a target's peak weight a reference's peaks account for: at the same m/z, at the reference's
    m/z + `delta`, at either."""
    mz_b, w_b = peaks_b
    if not len(mz_b) or not len(mz_a):
        return 0.0, 0.0, 0.0
    same = _near(mz_b, mz_a, PAIR_DA)
    moved = _near(mz_b - delta, mz_a, PAIR_DA) if abs(delta) > 2 * PAIR_DA else np.zeros(len(mz_b), bool)
    total = w_b.sum()
    return float(w_b[same].sum() / total), float(w_b[moved].sum() / total), float(w_b[same | moved].sum() / total)


def agreement(peaks_b: tuple[np.ndarray, np.ndarray], peaks_a: tuple[np.ndarray, np.ndarray], delta: float) -> float:
    """The cosine of a target's peak weights with what a reference's peaks say of them: per target peak, the
    largest weight of a reference peak at its m/z or at its m/z - `delta` (0 with none). It reads the target's
    peaks only: what of the reference the target lacks is `covered` the other way round."""
    (mz_b, w_b), (mz_a, w_a) = peaks_b, peaks_a
    if not len(mz_b) or not len(mz_a):
        return 0.0
    gap = np.abs(mz_b[:, None] - mz_a[None, :])
    at = gap <= PAIR_DA
    if abs(delta) > 2 * PAIR_DA:
        at |= np.abs(mz_b[:, None] - delta - mz_a[None, :]) <= PAIR_DA
    said = np.where(at, w_a[None, :], 0.0).max(1)
    norm = np.linalg.norm(said)
    return float(w_b @ said / (np.linalg.norm(w_b) * norm)) if norm else 0.0


VARIANTS = ("", "moved_", "aware_", "perm_", "ref_", "free_", "aware_free_")  # the score, two readings of it, their nulls
MAX_JUDGED = 300  # products of a pair whose own fragments are read against the target's peaks

LOCALISED = {
    "a": pl.UInt32, "b": pl.UInt32, "draw": pl.String, "share": pl.Float32, "status": pl.String, "positive": pl.Boolean, "heavy": pl.UInt16,
    "delta": pl.Float64, "peaks": pl.UInt16, "unshifted": pl.UInt16, "shifted": pl.UInt16, "both": pl.UInt16,
    "against": pl.UInt16, "used_unshifted": pl.UInt16, "used_shifted": pl.UInt16,
    "products": pl.UInt32, "true_products": pl.UInt32, "sites": pl.UInt32, "true_sites": pl.UInt32, "at_site": pl.UInt32,
    "order": pl.UInt32, "old_heavy": pl.UInt16, "new_heavy": pl.UInt16, "chance_distance": pl.Float32,
    **{f"{name}{field}": pl.UInt32 for name in VARIANTS
       for field in ("above", "tied", "true", "site_above", "site_tied", "site_true")},
    **{f"{name}distance": pl.Float32 for name in VARIANTS},
    **{f"judge_{name}{field}": pl.UInt32 for name in ("only_", *VARIANTS) for field in ("above", "tied", "true")},
    "judge_truth": pl.Float32, "judge_best": pl.Float32,
    "peaks_b": pl.UInt16,
    **{f"{name}_{field}": pl.Float32 for name in ("covered", "decoy", "kept") for field in ("same", "moved", "either")},
    "covered_cosine": pl.Float32, "decoy_cosine": pl.Float32,
}


def explained_share(smiles: str, peaks: tuple[np.ndarray, np.ndarray], positive: bool) -> float:
    """The share of a spectrum's peak weight at an ion of some fragment of a structure (`explanations`); nan for a
    structure the fragmenter does not take."""
    graph_ = mol_graph(Chem.MolFromSmiles(smiles))
    if graph_ is None or not len(peaks[0]):
        return float("nan")
    found = explanations(fragment(graph_).masses, peaks[0], positive)
    return float(peaks[1][[len(f) > 0 for f in found]].sum() / peaks[1].sum())


def localise_pair(mol: Chem.Mol, peaks_a: tuple[np.ndarray, np.ndarray], peaks_b: tuple[np.ndarray, np.ndarray], delta: float,
                  positive: bool, formula: str, truth_graph: str, key: str, vocab: Vocabulary, rng: np.random.Generator) -> dict:
    """One reference (`mol`, its pooled peaks) against one target (its pooled peaks, `formula`, `key`): the LOCALISED
    fields but the pair's names and what `_localise` adds. `status` says how far it got: "not made" (the
    generator does not make the target from this reference), "no fragments" (the reference is not a graph the
    fragmenter takes), "no evidence" (no explained peak is shifted or unshifted), else "scored".

    Seven site scores (`VARIANTS`): the score; its shifted peaks alone (`moved_`); the score with an unshifted
    peak never held against a hydrogen's site (`aware_`: a fragment may hold the atom and lose what was put on
    it); and four nulls. `perm_` permutes the labels among the used peaks. `ref_` calls every used peak
    unshifted: the labels are gone, but the peaks used are still those the target has, unmoved or moved.
    `free_` calls every explained peak of the reference unshifted and reads nothing of the target's spectrum;
    `aware_free_` is `aware_` under the same labels (what its preference for hydrogens' sites alone does). For each: the truth's place among the products
    (`above`, `tied`, `true`), the true cores' place among the candidate cores (`site_`), and `distance`, the
    bonds from the core atoms that carry the first class of cores to the nearest one that carries a true core
    (mean over the class; `chance_distance` over all candidate cores). `judge_only_` places the truth by how much
    of the target's peak weight each product's own fragments explain (`explained_share`; the reference unused),
    `judge_` + variant by that plus the variant's site score as a share of its peaks' weight (two shares added
    with equal weight, an arbitrary choice). `against`
    counts the reference peaks the target has at m/z - `delta`, the shift the edit does not make."""
    found = site_cuts(mol)
    cuts_ = seed_cuts(found)
    made = products(cuts_, vocab, formula)
    true = truths(made, truth_graph, key)
    mz_a, w_a = peaks_a
    mz_b = peaks_b[0]
    label = shifts(mz_a, mz_b, delta)
    row = {"status": "not made", "positive": positive, "heavy": mol.GetNumAtoms(), "delta": delta, "peaks": len(mz_a),
           "unshifted": int((label == UNSHIFTED).sum()), "shifted": int((label == SHIFTED).sum()),
           "both": int((label == BOTH).sum()), "against": int((shifts(mz_a, mz_b, -delta) >= SHIFTED).sum()),
           "products": len(made), "true_products": len(true)}
    if not true:
        return row
    blocks = list(made)
    cores = sorted({core for p in made.values() for core in p.cores})
    true_cores = {core for block in true for core in made[block].cores}
    is_true = np.array([block in true for block in blocks])
    row |= {"sites": len(cores)} | edit(made, true, cuts_)
    mol_frags = mol_graph(mol)
    if mol_frags is None:
        return row | {"status": "no fragments"}
    frags = fragment(mol_frags)
    every = explanations(frags.masses, mz_a, positive)
    known = np.array([i for i, fragments in enumerate(every) if len(fragments)], np.int64)  # the explained peaks
    use = known[(label[known] == UNSHIFTED) | (label[known] == SHIFTED)]
    explained = [every[i] for i in use]
    moved = label[use] == SHIFTED
    row |= {"used_unshifted": int((~moved).sum()), "used_shifted": int(moved.sum())}
    if not len(use):
        return row | {"status": "no evidence"}
    member = atom_mask(frags, mol.GetNumAtoms())
    of_core = np.array([cores.index(s.core) if s.core in cores else -1 for s in found])
    on = np.zeros((len(blocks), len(cores)), bool)
    for i, block in enumerate(blocks):
        on[i, [cores.index(core) for core in made[block].cores]] = True
    true_site = np.array([core in true_cores for core in cores])
    bonds = Chem.GetDistanceMatrix(mol)
    anchors = np.array([s.anchor for s in found])
    to_true = bonds[:, anchors[np.isin(of_core, np.flatnonzero(true_site))]].min(1)  # per atom, to a true anchor
    away = np.full(len(cores), np.inf)
    np.minimum.at(away, of_core[of_core >= 0], to_true[anchors[of_core >= 0]])
    row["chance_distance"] = float(away.mean())
    judged = (np.array([explained_share(made[block].smiles, peaks_b, positive) for block in blocks])
              if len(blocks) <= MAX_JUDGED else np.full(len(blocks), np.nan))
    judged_all = bool(np.isfinite(judged).all())
    if judged_all:
        row |= dict(zip(("judge_only_above", "judge_only_tied", "judge_only_true"), placed(judged, is_true), strict=True))
        row |= {"judge_truth": float(judged[is_true].max()), "judge_best": float(judged.max())}
    hydrogen = np.array([s.sub == HYDROGEN for s in found])
    labels = {"": moved, "moved_": moved, "aware_": moved, "perm_": rng.permutation(moved), "ref_": np.zeros(len(moved), bool),
              "free_": None, "aware_free_": None}
    for name, shifted in labels.items():
        peaks, readings = (known, [every[i] for i in known]) if shifted is None else (use, explained)
        shifted = np.zeros(len(peaks), bool) if shifted is None else shifted
        weight = w_a[peaks].sum()
        held, avoided = site_scores(found, member, readings, w_a[peaks], shifted)
        if name.startswith("aware_"):
            avoided = np.where(hydrogen, w_a[peaks][~shifted].sum(), avoided)
        by_site = held if name == "moved_" else held + avoided
        by_core = np.full(len(cores), -np.inf)
        np.maximum.at(by_core, of_core[of_core >= 0], by_site[of_core >= 0])
        by_product = np.where(on, by_core[None, :], -np.inf).max(1)
        first = np.isclose(by_core, by_core.max(), rtol=0, atol=1e-9)
        fields = {"above": None, "tied": None, "true": None}
        row |= {f"{name}{field}": x for field, x in zip(fields, placed(by_product, is_true), strict=True)}
        row |= {f"{name}site_{field}": x for field, x in zip(fields, placed(by_core, true_site), strict=True)}
        row[f"{name}distance"] = float(away[first].mean())
        if judged_all:
            row |= {f"judge_{name}{field}": x for field, x in zip(fields, placed(judged + by_product / weight, is_true), strict=True)}
    return row | {"status": "scored"}


def _peaks(path: Path, rows: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    store = _store(path)
    return pooled([_clean(*store.peaks(i), float(store.precursor_mz[i])) for i in rows[:MAX_SPECTRA]])


def _localise(task: tuple) -> dict:
    a, b, draw, share, smiles_a, formula_a, smiles_b, formula_b, key, positive, rows_a, rows_b, rows_decoy, formula_decoy, path = task
    mol = Chem.MolFromSmiles(smiles_a)
    delta = formula_mass(parse_formula(formula_b)) - formula_mass(parse_formula(formula_a))
    rng = np.random.default_rng([a, b])
    peaks_a, peaks_b = _peaks(path, rows_a), _peaks(path, rows_b)
    row = localise_pair(mol, peaks_a, peaks_b, delta, positive, exchange.normal(formula_b), graph(smiles_b), key,
                        exchange._VOCAB, rng)
    shares = {"covered": covered(peaks_b, peaks_a[0], delta), "kept": covered(peaks_a, peaks_b[0], -delta), "decoy": (None,) * 3}
    cosine = {"covered_cosine": agreement(peaks_b, peaks_a, delta), "decoy_cosine": None}
    if rows_decoy is not None:  # the decoy read as a reference: its own formula difference to the target
        peaks_decoy = _peaks(path, rows_decoy)
        delta_decoy = formula_mass(parse_formula(formula_b)) - formula_mass(parse_formula(formula_decoy))
        shares["decoy"] = covered(peaks_b, peaks_decoy[0], delta_decoy)
        cosine["decoy_cosine"] = agreement(peaks_b, peaks_decoy, delta_decoy)
    return ({"a": a, "b": b, "draw": draw, "share": share, "peaks_b": len(peaks_b[0])} | row | cosine
            | {f"{name}_{field}": x for name, found in shares.items() for field, x in zip(("same", "moved", "either"), found, strict=True)})


def with_decoys(tasks: pl.DataFrame, related: pl.DataFrame, within: float = 0.1, draws: int = 8, seed: int = 0) -> pl.DataFrame:
    """`tasks` with `rows_decoy` and `formula_decoy`: the reference of another task of its ion mode, drawn at
    random among those of another target whose reference is another molecule with a mass within the part
    `within` of its own reference's, and is not `related` to its target ((a, b) rows; the first of `draws`
    that is not); null if there is none. A library molecule of the reference's size that was not chosen for
    this target, and is no reference of it."""
    rng = np.random.default_rng(seed)
    mass = np.array([formula_mass(parse_formula(f)) for f in tasks["formula_a"].to_list()])
    a, b, positive = tasks["a"].to_numpy(), tasks["b"].to_numpy(), tasks["positive"].to_numpy()
    drawn = []
    for mode in (True, False):
        rows = np.flatnonzero(positive == mode)
        rows = rows[np.argsort(mass[rows], kind="stable")]
        lo = np.searchsorted(mass[rows], mass[rows] * (1 - within), side="left")
        hi = np.searchsorted(mass[rows], mass[rows] * (1 + within), side="right")
        for i, (j, k) in enumerate(zip(lo.tolist(), hi.tolist(), strict=True)):
            near = rows[j:k]
            others = near[(a[near] != a[rows[i]]) & (b[near] != b[rows[i]])]
            drawn.extend((int(rows[i]), turn, int(other)) for turn, other in enumerate(rng.permutation(others)[:draws].tolist()))
    drawn = pl.DataFrame(drawn, schema={"task": pl.UInt32, "turn": pl.UInt32, "other": pl.UInt32}, orient="row")
    ids = tasks.select("a", "b").with_row_index("task")
    decoy = (drawn.join(ids.select("task", "b"), on="task").join(ids.select(other="task", decoy="a"), on="other")
             .join(related.select(decoy="a", b="b"), on=["decoy", "b"], how="anti")
             .sort("task", "turn").unique("task", keep="first").select("task", "other"))
    source = tasks.select(rows_decoy="rows_a", formula_decoy="formula_a").with_row_index("other")
    return (tasks.with_row_index("task").join(decoy.join(source, on="other").drop("other"), on="task", how="left")
            .sort("task").drop("task"))


def library_related(out: Path, tasks: pl.DataFrame) -> pl.DataFrame:
    """(a, b) of what is no decoy for a library target: itself and its one-exchange references."""
    targets = tasks.select("b").unique()
    one = pl.scan_parquet(out / "one.parquet").select("a", "b").join(targets.lazy(), on="b", how="semi").collect()
    return pl.concat([one, targets.select(a="b", b="b")])


TASK = ("a", "b", "draw", "share", "smiles_a", "formula_a", "smiles_b", "formula_b", "key", "positive", "rows_a", "rows_b")


def library_tasks(out: Path, n: int) -> pl.DataFrame:
    """For `n` random targets among those with a generator's one-exchange reference and a shared `PROTONATED`
    adduct: one such reference at random (`draw` "any") and, where there is one, one at random among those whose
    shared core is at least `CLOSE` of the target ("close"). The adduct is [M+H]+ where both have it."""
    one = pl.read_parquet(out / "one.parquet").filter("generator", "protonated").select("a", "b", "share")
    targets = one.select("b").unique().sort("b")
    targets = targets.sample(min(n, targets.height), seed=0)
    one = one.sample(fraction=1.0, shuffle=True, seed=0)
    drawn = pl.concat([one.unique("b", keep="first", maintain_order=True).with_columns(draw=pl.lit("any")),
                       one.filter(pl.col("share") >= CLOSE).unique("b", keep="first", maintain_order=True).with_columns(draw=pl.lit("close"))])
    spectra = pl.read_parquet(out / "spectra.parquet").filter(pl.col("adduct").is_in(PROTONATED)).sort("row")
    rows = spectra.group_by("id", "adduct").agg("row")
    mols = pl.read_parquet(out / "cuts/mols-*.parquet").select("id", "canonical", "formula", "key")
    return (drawn.join(targets, on="b").join(rows.rename({"id": "a", "row": "rows_a"}), on="a")
            .join(rows.rename({"id": "b", "row": "rows_b"}), on=["b", "adduct"])
            .sort("b", "draw", "a", "adduct").unique(["a", "b", "draw"], keep="first", maintain_order=True)  # "[M+H]+" sorts first
            .join(mols.select(a="id", smiles_a="canonical", formula_a="formula"), on="a")
            .join(mols.select(b="id", smiles_b="canonical", formula_b="formula", key="key"), on="b")
            .with_columns(positive=pl.col("adduct") == PROTONATED[0]).select(TASK))


def held_library() -> pl.DataFrame:
    """The library's held-out molecules, (smiles): the analog search's seeds are the library's SMILES."""
    held = held_out_keys(SPLITS).tolist()
    return reference_structures(["key", "smiles"]).filter(pl.col("key").is_in(held)).select("smiles").unique()


def reaching(sources: Sequence[str], min_cores: int) -> pl.DataFrame:
    """(qid, source, rank, seed_smiles, held) of `exchange_bench`'s seeds that give the truth by one exchange
    with a substituent of at least `min_cores` cores (what the generator makes); `held` marks a seed that is a
    held-out molecule of the library (an analog seed with spectra no training role may see)."""
    from casmi.studies.exchange_bench import read_seeds

    reached = pl.read_parquet(BENCH / f"reach-{min_cores}/reach-*.parquet").filter(pl.col("cores") >= min_cores, pl.col("source").is_in(sources))
    seeds = reached.select("qid", "source", "rank").join(read_seeds(BENCH), on=["qid", "source", "rank"]).sort("qid", "source", "rank")
    return seeds.with_columns(held=pl.col("seed_smiles").is_in(held_library()["smiles"].implode()))


def eval_tasks(store: SpectrumStore, min_cores: int) -> pl.DataFrame:
    """The evaluation pairs: a C3 query (b, its qid) and each analog seed (a, its library mol id) that reaches its
    truth and is not itself held out, with the seed's high-resolution library spectra of an adduct the query was
    measured in (`PROTONATED` only; [M+H]+ where both have it). `draw` is "nearest" for a query's first such
    seed in the analog search's order (one per query) and "further" for the others."""
    bench = pl.read_parquet(BENCH / "benchmark.parquet")
    meta = store.meta.select("mol_id", "adduct", "high_res").with_row_index("row")
    query = (bench.select("qid", "spectra").explode("spectra").join(meta.select("row", "adduct"), left_on="spectra", right_on="row")
             .filter(pl.col("adduct").is_in(PROTONATED)).group_by("qid", "adduct").agg(rows_b=pl.col("spectra").sort()))
    usable = np.ones(len(store), bool)
    usable[np.load(SPLITS / "train_excluded_spectra.npy")] = False
    usable[bench["spectra"].explode().to_numpy()] = False
    library_rows = (meta.filter(pl.col("high_res") & pl.Series(usable)).group_by("mol_id", "adduct").agg(rows_a=pl.col("row").sort())
                    .cast({"mol_id": pl.Int64}))
    refs = reference_structures(["mol_id", "smiles"]).rename({"smiles": "seed_smiles"}).cast({"mol_id": pl.Int64})
    analogs = pl.read_parquet(ANALOGS).join(refs, on="mol_id").sort("qid", "sim", "mol_id", descending=[False, True, False])
    seeds = reaching(["analog"], min_cores)
    print(f"{seeds.height} reaching analog seeds, {seeds['held'].sum()} of them held-out molecules (dropped)", flush=True)
    seeds = (seeds.filter(~pl.col("held")).join(analogs, on=["qid", "seed_smiles"])
             .unique(["qid", "seed_smiles"], keep="first", maintain_order=True))
    tasks = (seeds.join(query, on="qid").join(library_rows, on=["mol_id", "adduct"])
             .sort("qid", "mol_id", "adduct").unique(["qid", "mol_id"], keep="first", maintain_order=True)  # "[M+H]+" sorts first
             .join(bench.select("qid", smiles_b="canonical", formula_b="formula", key="key"), on="qid"))
    cut_a = [standardise(s) for s in tasks["seed_smiles"].to_list()]
    tasks = tasks.with_columns(smiles_a=pl.Series([c[0] if c else None for c in cut_a], dtype=pl.String)).drop_nulls("smiles_a")
    formula_a = [_formula(m, range(m.GetNumAtoms())) for m in map(Chem.MolFromSmiles, tasks["smiles_a"].to_list())]
    return tasks.with_columns(pl.Series("formula_a", formula_a), a=pl.col("mol_id").cast(pl.UInt32), b=pl.col("qid"),
                              draw=pl.when(pl.col("rank") == pl.col("rank").min().over("qid")).then(pl.lit("nearest")).otherwise(pl.lit("further")),
                              share=pl.lit(None, pl.Float32), positive=pl.col("adduct") == PROTONATED[0]).select(TASK)


def localise(args: argparse.Namespace) -> None:
    started = time.monotonic()
    store = reference_store()
    name = "eval" if args.eval else "library"
    def build() -> pl.DataFrame:
        if args.eval:  # a query and a library molecule have no id in common: nothing is related but by the target
            return with_decoys(eval_tasks(store, args.min_cores), pl.DataFrame(schema={"a": pl.UInt32, "b": pl.UInt32}))
        tasks = library_tasks(args.out, args.n)
        return with_decoys(tasks, library_related(args.out, tasks))

    tasks = _staged(args.out / f"localise_{name}_tasks.parquet", build)
    vocab = load_vocabulary(WORLD / "vocabulary.parquet", args.min_cores)
    print(f"{tasks.height} {name} pairs", flush=True)
    shards = 1 if args.eval else args.shards
    for shard, path in _missing(args.out / f"localise_{name}", "pairs", shards, started, args.minutes):
        part = tasks.filter(pl.int_range(pl.len()) % shards == shard)
        with mp.get_context("forkserver").Pool(args.workers, initializer=exchange._use, initargs=(vocab,)) as pool:
            rows = pool.map(_localise, [(*row, store.path) for row in part.iter_rows()], chunksize=8)
        _write(pl.DataFrame(rows, schema=LOCALISED), path)
        print(f"shard {shard}: {len(rows)} pairs, {time.monotonic() - started:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ positions
POSITIONS = {"qid": pl.UInt32, "source": pl.String, "rank": pl.UInt32, "held": pl.Boolean, "why": pl.String, "same_formula": pl.Boolean,
             "products": pl.UInt32, "sites": pl.UInt32, "made": pl.Boolean, "true_sites": pl.UInt32, "at_site": pl.UInt32,
             "order": pl.UInt32, "old_heavy": pl.UInt16, "new_heavy": pl.UInt16}


def _position(task: tuple[int, str, int, bool, str, str, str, str]) -> dict:
    """One reaching seed's products for the truth's formula: how many, on how many of the seed's cores, whether
    the truth is one, and then its cores, the products on them and its place in the generator's order."""
    qid, source, rank, held, smiles, formula, truth, key = task
    row = {"qid": qid, "source": source, "rank": rank, "held": held, "why": exchange.uncut(smiles)}
    if row["why"] is not None:
        return row
    cuts_ = exchange.seed_cuts(smiles)
    std = Chem.MolFromSmiles(standardise(smiles)[0])
    made = products(cuts_, exchange._VOCAB, formula)
    true = truths(made, graph(truth), key)
    row |= {"same_formula": _formula(std, range(std.GetNumAtoms())) == formula, "products": len(made),
            "sites": len({core for p in made.values() for core in p.cores}), "made": bool(true)}
    return row | edit(made, true, cuts_) if true else row


def positions(args: argparse.Namespace) -> None:
    def build() -> pl.DataFrame:
        bench = pl.read_parquet(BENCH / "benchmark.parquet").select("qid", "formula", "canonical", "key")
        tasks = reaching(["pool", "analog", "oracle"], args.min_cores).join(bench, on="qid")
        tasks = tasks.with_columns(pl.col("formula").map_elements(exchange.normal, return_dtype=pl.String))
        print(f"{tasks.height} reaching (truth, seed) pairs over {tasks['qid'].n_unique()} queries", flush=True)
        vocab = load_vocabulary(WORLD / "vocabulary.parquet", args.min_cores)
        with mp.get_context("forkserver").Pool(args.workers, initializer=exchange._use, initargs=(vocab,)) as pool:
            rows = pool.map(_position, tasks.select("qid", "source", "rank", "held", "seed_smiles", "formula", "canonical", "key").iter_rows(),
                            chunksize=8)
        return pl.DataFrame(rows, schema=POSITIONS)

    _staged(args.out / "positions.parquet", build)


# ------------------------------------------------------------------------------------------------ report
def hit(above: np.ndarray, tied: np.ndarray, true: np.ndarray, k: int) -> np.ndarray:
    """The chance that one of `true` entries tied in a class of `tied`, with `above` entries over the class and
    ties broken at random, is among the first `k`: 1 - C(tied - true, m) / C(tied, m) for the m = k - above
    places the class gets."""
    above, tied, true = (np.asarray(x, np.float64) for x in (above, tied, true))
    m = np.clip(k - above, 0, tied)

    def log_choose(n: np.ndarray, r: np.ndarray) -> np.ndarray:
        return gammaln(n + 1) - gammaln(r + 1) - gammaln(n - r + 1)

    with np.errstate(invalid="ignore"):
        miss = np.where(m > tied - true, 0.0, np.exp(log_choose(tied - true, np.minimum(m, tied - true)) - log_choose(tied, m)))
    return np.where(np.isnan(above + tied + true), np.nan, 1 - miss)


JUDGES = tuple(f"judge_{name}" for name in ("only_", *VARIANTS))


def with_hits(rows: pl.DataFrame) -> pl.DataFrame:
    """`rows` (LOCALISED) with the target's chance of a place in the first k products per way of ordering them:
    `{name}top{k}` for the site scores and the judges, `chance_top{k}` at random, `order_top{k}` in the
    generator's order (also `judged_chance_`/`judged_order_`, null where the pair was not judged), and
    `{name}site_top1`, `chance_site_top1` for the true cores among the candidate cores."""
    def of(above: str, tied: str, true: str, k: int) -> pl.Series:
        return pl.Series(hit(*(rows[c].cast(pl.Float64).fill_null(np.nan).to_numpy() for c in (above, tied, true)), k)).fill_nan(None)

    zero = pl.lit(0, pl.UInt32)
    rows = rows.with_columns(zero=zero)
    judged = rows["judge_only_above"].is_not_null()
    new = {}
    for k in TOPS:
        new |= {f"{name}top{k}": of(f"{name}above", f"{name}tied", f"{name}true", k) for name in (*VARIANTS, *JUDGES)}
        new[f"chance_top{k}"] = of("zero", "products", "true_products", k)
        new[f"order_top{k}"] = (rows["order"] < k).cast(pl.Float64)
        new |= {f"judged_{name}_top{k}": pl.select(pl.when(judged).then(new[f"{name}_top{k}"])).to_series() for name in ("chance", "order")}
    new |= {f"{name}site_top1": of(f"{name}site_above", f"{name}site_tied", f"{name}site_true", 1) for name in VARIANTS}
    new["chance_site_top1"] = of("zero", "sites", "true_sites", 1)
    return rows.with_columns(**new).drop("zero")


def _scored(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.filter(pl.col("status") == "scored")


def rank_table(rows: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Per group of scored pairs (`with_hits`): the target's chance of a place in the first k products by each
    site score (`VARIANTS`), at random and in the generator's order."""
    return (_scored(rows).group_by(by).agg(
        pairs=pl.len(), median_products=pl.col("products").median(), median_at_site=pl.col("at_site").median(),
        **{f"{name}top{k}": pl.col(f"{name}top{k}").mean() for k in TOPS for name in (*VARIANTS, "chance_", "order_")},
    ).sort(by))


def site_table(rows: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Per group of scored pairs: a true core's chance of the first place among the candidate cores; the bonds
    from the first class of cores to the nearest true one (`distance`; `chance_` over all candidate cores), a
    reading in which a cut next to the true one is nearly right; and the classes of tied cores."""
    return (_scored(rows).group_by(by).agg(
        pairs=pl.len(), median_sites=pl.col("sites").median(), median_true_sites=pl.col("true_sites").median(),
        **{f"{name}site_top1": pl.col(f"{name}site_top1").mean() for name in (*VARIANTS, "chance_")},
        **{f"{name}distance": pl.col(f"{name}distance").mean() for name in (*VARIANTS, "chance_")},
        true_site_in_first_class=(pl.col("site_above") == 0).mean(),
        median_true_site_class=pl.col("site_tied").median(),
        true_site_class_3_or_more=(pl.col("site_tied") >= 3).mean(),
        true_site_class_is_all_sites=(pl.col("site_tied") == pl.col("sites")).mean(),
    ).sort(by))


def judge_table(rows: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Per group of judged pairs (scored, at most `MAX_JUDGED` products, each a graph the fragmenter takes): the
    target's chance of a place in the first k products by how much of the target's peak weight a product's own
    fragments explain (`judge_only_`, the reference unused), by that plus each site score, at random and in the
    generator's order; and the share explained by the truth and by the best product."""
    return (_scored(rows).filter(pl.col("judge_only_above").is_not_null()).group_by(by).agg(
        pairs=pl.len(), median_products=pl.col("products").median(),
        explained_by_truth=pl.col("judge_truth").mean(), explained_by_best=pl.col("judge_best").mean(),
        **{f"{name}top{k}": pl.col(f"{name}top{k}").mean() for k in TOPS for name in (*JUDGES, "judged_chance_", "judged_order_")},
    ).sort(by))


CONTRASTS = (("top", "chance_top"), ("top", "free_top"), ("top", "ref_top"), ("top", "perm_top"), ("free_top", "chance_top"),
             ("aware_top", "aware_free_top"), ("moved_top", "chance_top"), ("top", "order_top"),
             ("judge_only_top", "judged_chance_top"), ("judge_only_top", "judged_order_top"), ("judge_top", "judge_only_top"),
             ("judge_top", "judge_free_top"), ("judge_top", "judge_ref_top"), ("judge_top", "judge_perm_top"),
             ("judge_aware_top", "judge_aware_free_top"), ("judge_free_top", "judge_only_top"))


def contrast_table(rows: pl.DataFrame, k: int) -> pl.DataFrame:
    """Paired differences over scored pairs in the target's chance of a place in the first `k`, per target (the
    mean over a target's pairs): the mean of (first - second), its standard error over targets, and the targets
    where one is better."""
    out = []
    for first, second in CONTRASTS:
        d = (_scored(rows).select("b", d=pl.col(f"{first}{k}") - pl.col(f"{second}{k}")).drop_nulls()
             .group_by("b").agg(pl.col("d").mean())["d"])
        out.append({"first": f"{first}{k}", "second": f"{second}{k}", "targets": d.len(), "mean_difference": d.mean(),
                    "standard_error": d.std() / np.sqrt(d.len()) if d.len() > 1 else None,
                    "first_better": (d > 1e-9).mean(), "second_better": (d < -1e-9).mean()})
    return pl.DataFrame(out)


def pair_table(one: pl.DataFrame, two: pl.DataFrame, n_mols: int) -> pl.DataFrame:
    """Counts of unordered pairs and of the molecules in them, per relation and spectra condition."""
    unordered = one.with_columns(lo=pl.min_horizontal("a", "b"), hi=pl.max_horizontal("a", "b"))
    kinds = {
        "one exchange": unordered,
        "one exchange, generator either way": unordered.filter("generator"),
        f"one exchange, core at least {CLOSE:.2f} of the target": unordered.filter(pl.col("share") >= CLOSE),
        **{f"one exchange, substituents of at most {n} atoms": unordered.filter(pl.col("edit") <= n) for n in SMALL},
        "within two exchanges": pl.concat([two.select("a", "b", "mode", "adduct", "protonated", "e180", lo="a", hi="b"),
                                           unordered.select("a", "b", "mode", "adduct", "protonated", "e180", "lo", "hi")]),
    }
    rows = []
    for name, frame in kinds.items():
        for condition, keep in (("both measured", pl.lit(True)), ("shared ion mode", pl.col("mode")), ("shared adduct", pl.col("adduct")),
                                ("shared [M+H]+ or [M-H]-", pl.col("protonated")),
                                ("shared [M+H]+ or [M-H]-, both enveda-180", pl.col("protonated") & (pl.col("e180") == 2)),
                                ("shared [M+H]+ or [M-H]-, one enveda-180", pl.col("protonated") & (pl.col("e180") == 1))):
            kept = frame.filter(keep).select("lo", "hi").unique()
            n = pl.concat([kept["lo"], kept["hi"]]).n_unique()
            rows.append({"relation": name, "spectra": condition, "pairs": kept.height, "molecules": n, "share_of_molecules": n / n_mols})
    return pl.DataFrame(rows)


def target_table(one: pl.DataFrame, n_mols: int) -> pl.DataFrame:
    """Per relation, read from the target's side (ordered pairs, reference -> target): the targets with a
    reference, the references each has, how much of the pairs the 1 % of targets with the most references hold,
    and the Tanimoto of each target's nearest reference and of one drawn at random."""
    relations = {
        "one exchange": pl.lit(True), "generator": pl.col("generator"),
        f"core at least {CLOSE:.2f} of the target": pl.col("share") >= CLOSE,
        f"generator, core at least {CLOSE:.2f} of the target": pl.col("generator") & (pl.col("share") >= CLOSE),
        **{f"substituents of at most {n} atoms": pl.col("edit") <= n for n in SMALL},
    }
    rows = []
    for name, keep in relations.items():
        for spectra, also in (("both measured", pl.lit(True)), ("shared [M+H]+ or [M-H]-", pl.col("protonated"))):
            kept = one.filter(keep, also)
            per = kept.group_by("b").agg(n=pl.len(), best=pl.col("tanimoto").max(),
                                         random=pl.col("tanimoto").sample(1, seed=0).first())
            top = per.sort("n", descending=True).head(max(per.height // 100, 1))
            rows.append({"relation": name, "spectra": spectra, "pairs": kept.height, "targets": per.height,
                         "share_of_molecules": per.height / n_mols, "median_references": per["n"].median(),
                         "p90_references": per["n"].quantile(0.9), "pairs_of_top_1pct_targets": top["n"].sum() / max(kept.height, 1),
                         "median_nearest_tanimoto": per["best"].median(), "median_random_tanimoto": per["random"].median(),
                         **{f"molecules_with_reference_at_{low:.1f}": (per["best"] >= low).sum() / n_mols for low in (0.5, 0.7)}})
    return pl.DataFrame(rows)


def band_table(one: pl.DataFrame, two: pl.DataFrame, anchors: pl.DataFrame, n_mols: int) -> pl.DataFrame:
    """Per Tanimoto band: all pairs (estimated from the anchors), the anchors with a neighbour in the band or
    above, and the exchange pairs in the band (exact)."""
    unordered = one.with_columns(lo=pl.min_horizontal("a", "b"), hi=pl.max_horizontal("a", "b")).unique(["lo", "hi"])
    within = pl.concat([two.select("a", "b", "tanimoto"), unordered.select(a="lo", b="hi", tanimoto="tanimoto")]).unique(["a", "b"])
    counts = anchors.select(pl.selectors.starts_with("band_")).to_numpy()
    bands = band(unordered["tanimoto"].to_numpy()), band(within["tanimoto"].to_numpy())
    rows = []
    for i, low in enumerate(BANDS):
        high = BANDS[i + 1] if i + 1 < len(BANDS) else 1.0
        estimate = counts[:, i].mean() * n_mols / 2
        n_one, n_two = int((bands[0] == i).sum()), int((bands[1] == i).sum())
        rows.append({"tanimoto": f"{low:.1f}-{high:.1f}", "all_pairs_estimated": round(estimate),
                     "anchors_with_neighbour_here_or_above": float((counts[:, i:].sum(1) > 0).mean()),
                     "one_exchange_pairs": n_one, "within_two_pairs": n_two,
                     "one_share_of_all": n_one / max(estimate, 1), "two_share_of_all": n_two / max(estimate, 1)})
    rows.append({"tanimoto": f"under {BANDS[0]:.1f}", "one_exchange_pairs": int((bands[0] < 0).sum()),
                 "within_two_pairs": int((bands[1] < 0).sum())})
    return pl.DataFrame(rows)


def coverage_table(rows: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Per group of pairs with a decoy: the mean share of the target's peak weight at a peak of its reference
    (same m/z, the reference's m/z + the formula difference, either), the same against a decoy (`with_decoys`),
    the share of the reference's peak weight the target keeps (`kept`), and the pairs whose reference covers
    more of the target than the decoy does; `cosine` is `agreement`, which also asks for the weights to agree.
    The decoy is read as a reference would be, with its own formula difference to the target."""
    fields = [f"{name}_{field}" for field in ("same", "moved", "either") for name in ("covered", "decoy")]
    return (rows.filter(pl.col("peaks_b") > 0, pl.col("peaks") > 0, pl.col("decoy_either").is_not_null()).group_by(by)
            .agg(pairs=pl.len(), **{f: pl.col(f).mean() for f in fields}, kept_either=pl.col("kept_either").mean(),
                 covered_cosine=pl.col("covered_cosine").mean(), decoy_cosine=pl.col("decoy_cosine").mean(),
                 cosine_over_decoy=(pl.col("covered_cosine") > pl.col("decoy_cosine")).mean(),
                 cosine_under_decoy=(pl.col("covered_cosine") < pl.col("decoy_cosine")).mean(),
                 median_covered_either=pl.col("covered_either").median(), median_decoy_either=pl.col("decoy_either").median(),
                 reference_over_decoy=(pl.col("covered_either") > pl.col("decoy_either")).mean(),
                 reference_under_decoy=(pl.col("covered_either") < pl.col("decoy_either")).mean()).sort(by))


SIZES = pl.col("delta").abs().cut([0.005, 20, 50, 100], labels=["same formula", "under 20 Da", "20-50 Da", "50-100 Da", "over 100 Da"]).cast(pl.String).alias("difference")
KIND = (pl.when(pl.col("old_heavy") == 0).then(pl.lit("added to a hydrogen")).when(pl.col("new_heavy") == 0).then(pl.lit("removed"))
        .otherwise(pl.lit("exchanged"))).alias("kind")
NEW_SIZE = pl.col("new_heavy").cut([0, 3, 8], labels=["0", "1-3", "4-8", "9+"]).cast(pl.String).alias("atoms_put_on")
EDIT_SIZE = (pl.max_horizontal("old_heavy", "new_heavy").cut([3, 8], labels=["1-3", "4-8", "9+"]).cast(pl.String)
             .alias("larger_substituent_atoms"))
N_SITES = pl.col("sites").cut([1, 3, 9], labels=["1", "2-3", "4-9", "10+"]).cast(pl.String).alias("candidate_sites")
SHARE = pl.col("share").cut([CLOSE, 0.9], labels=["under 0.75", "0.75-0.90", "0.90+"], left_closed=True).cast(pl.String).alias("core_share")
EVIDENCE = (pl.when(pl.col("used_shifted") == 0).then(pl.lit("no shifted peak"))
            .when(pl.col("used_unshifted") == 0).then(pl.lit("no unshifted peak")).otherwise(pl.lit("both kinds"))).alias("evidence")


def position_table(rows: pl.DataFrame, bench: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Per group (of `pool`, `in_pool`, `source`, `seeds`, `atoms_put_on`): the products of a reaching seed for
    the truth's formula."""
    rows = rows.filter("made").join(bench.select("qid", "pool", "in_pool"), on="qid").with_columns(NEW_SIZE)
    first = rows.sort("rank").unique(["qid", "source"], keep="first").with_columns(seeds=pl.lit("first reaching"))
    stats = dict(
        pairs=pl.len(), queries=pl.col("qid").n_unique(), median_products=pl.col("products").median(),
        p90_products=pl.col("products").quantile(0.9), within_25=(pl.col("products") <= 25).mean(),
        within_5=(pl.col("products") <= 5).mean(), median_sites=pl.col("sites").median(),
        median_at_site=pl.col("at_site").median(), at_site_within_5=(pl.col("at_site") <= 5).mean(),
        **{f"order_top{k}": (pl.col("order") < k).mean() for k in TOPS})
    return (pl.concat([rows.with_columns(seeds=pl.lit("every reaching")), first]).group_by(by)
            .agg(**stats).sort(by))


def report(args: argparse.Namespace) -> None:
    out = args.out
    lines = ["# Pair translation: library pairs, localisation, positions", ""]
    if (out / "one.parquet").exists():
        n_cut = pl.read_parquet(out / "cuts/mols-*.parquet", columns=["id"]).height
        n_mols = pl.read_parquet(out / "spectra.parquet", columns=["id"])["id"].n_unique()
        one, two = pl.read_parquet(out / "one.parquet"), pl.read_parquet(out / "two.parquet")
        unordered = one.with_columns(lo=pl.min_horizontal("a", "b"), hi=pl.max_horizontal("a", "b"))
        lines += [f"## Library pairs ({n_mols} molecules with trainable high-resolution spectra, of {n_cut} cut, of "
                  f"{library().height} outside the hold-out)", "",
                  "Unordered pairs; `molecules` are those in at least one pair, their share is of the measured molecules. One exchange: a shared marked core at least "
                  "half of one of the two. Generator: the generator makes one from the other (vocabulary substituent).", "",
                  _markdown(pair_table(one, two, n_mols)), "",
                  f"Ordered one-exchange pairs (reference -> target): {one.height}; the generator's: {one.filter('generator').height}; "
                  f"targets with a generator reference and a shared [M+H]+ or [M-H]-: "
                  f"{one.filter('generator', 'protonated')['b'].n_unique()}.", "",
                  "Read from the target's side (ordered pairs; share of the measured molecules):", "",
                  _markdown(target_table(one, n_mols)), "",
                  *("Tanimoto of unordered one-exchange pairs" + name + ": " + ", ".join(
                      f"p{int(q * 100)} {frame.unique(['lo', 'hi'])['tanimoto'].quantile(q):.2f}" for q in (0.1, 0.25, 0.5, 0.75, 0.9))
                    for name, frame in (("", unordered), (f", core at least {CLOSE:.2f} of the target", unordered.filter(pl.col("share") >= CLOSE)),
                                        *((f", substituents of at most {n} atoms", unordered.filter(pl.col("edit") <= n)) for n in SMALL))), "",
                  "## Tanimoto bands", "", _markdown(band_table(one, two, pl.read_parquet(out / "anchors.parquet"), n_mols)), ""]
    for name in ("library", "eval"):
        shards = sorted((out / f"localise_{name}").glob("pairs-*.parquet"))
        if not shards:
            continue
        every = with_hits(pl.concat([pl.read_parquet(p) for p in shards])).with_columns(SIZES, EVIDENCE, KIND, NEW_SIZE, EDIT_SIZE, N_SITES, SHARE)
        lines += [f"## Localisation, {name} pairs ({every.height} pairs of {every['b'].n_unique()} targets, {len(shards)} shards read)", ""]
        for draw, rows in every.partition_by("draw", as_dict=True, maintain_order=True).items():
            moved = rows.filter(pl.col("difference") != "same formula").with_columns(all=pl.lit("all"))
            both = moved.filter(pl.col("evidence") == "both kinds")
            added = _scored(moved).filter(pl.col("kind") == "added to a hydrogen")
            breakdowns = ("evidence", "kind", "larger_substituent_atoms", "candidate_sites") + (("core_share",) if name == "library" else ())
            lines += [f"### Reference draw: {draw[0]} ({rows.height} pairs)", "",
                      _markdown(rows.group_by("status").agg(pairs=pl.len()).sort("pairs", descending=True)), "",
                      "Products ranked by a site score; scored pairs by formula difference:", "", _markdown(rank_table(rows, ["difference"])), "",
                      "Scored pairs with a formula difference:", "", _markdown(rank_table(moved, ["all"])), "",
                      *(line for by in breakdowns for line in (f"by {by}:", "", _markdown(rank_table(moved, [by])), "")),
                      "by kind and evidence:", "", _markdown(rank_table(moved, ["kind", "evidence"])), "",
                      f"Pairs that add to a hydrogen with no shifted peak used: {added.filter(pl.col('used_shifted') == 0).height} of {added.height}.", "",
                      "Cores (sites), scored pairs with a formula difference:", "", _markdown(site_table(moved, ["all"])), "",
                      "with both kinds of peak:", "", _markdown(site_table(both, ["all"])), "",
                      "by kind:", "", _markdown(site_table(moved, ["kind"])), "",
                      "Products ranked by their own fragments' account of the target's peaks, with and without the "
                      "reference's site score; judged pairs with a formula difference:", "", _markdown(judge_table(moved, ["all"])), "",
                      "by larger_substituent_atoms:", "", _markdown(judge_table(moved, ["larger_substituent_atoms"])), "",
                      *(line for k in TOPS[:2] for line in (
                          f"Paired differences at {k}, scored pairs with a formula difference:", "", _markdown(contrast_table(moved, k)), "",
                          "the same, pairs with both kinds of peak:", "", _markdown(contrast_table(both, k)), "")),
                      "Peaks per pair with a formula difference (medians): " + ", ".join(
                          f"{c} {moved[c].median():.0f}"
                          for c in ("peaks", "unshifted", "shifted", "both", "against", "used_unshifted", "used_shifted")), "",
                      "Share of the target's peak weight at a peak of the reference, and of a library molecule of the "
                      "reference's mass not chosen for it (decoy), all pairs:", "", _markdown(coverage_table(rows, ["difference"])), "",
                      *(line for by in breakdowns[1:] for line in (f"pairs the generator makes, by {by}:", "",
                                                                 _markdown(coverage_table(rows.filter(pl.col("true_products") > 0), [by])), ""))]
    if (out / "positions.parquet").exists():
        rows = pl.read_parquet(out / "positions.parquet")
        bench = pl.read_parquet(BENCH / "benchmark.parquet")
        served = rows.filter(~pl.col("held"))
        lines += ["## Positions: products of one reaching seed for the truth's formula", "",
                  f"{rows.height} reaching (truth, seed) pairs; seed not cut {rows.filter(pl.col('why').is_not_null()).height}; "
                  f"truth among the products {rows.filter('made').height}.", "",
                  _markdown(position_table(rows, bench, ["pool", "in_pool", "source", "seeds"])), "",
                  "By the heavy atoms of the substituent put on (every reaching seed):", "",
                  _markdown(position_table(rows, bench, ["source", "atoms_put_on", "seeds"]).filter(pl.col("seeds") == "every reaching")), "",
                  f"Without the {rows.height - served.height} seeds that are held-out molecules:", "",
                  _markdown(position_table(served, bench, ["pool", "in_pool", "source", "seeds"])), ""]
    (out / "pair_translation.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["cuts", "pairs", "localise", "positions", "report"])
    parser.add_argument("--out", type=Path, default=ROOT / "data/tmp/serve_20261110/pairs")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--shards", type=int, default=16)
    parser.add_argument("--minutes", type=float, default=1e9, help="stop starting shards after this long")
    parser.add_argument("--min-cores", type=int, default=exchange.MIN_CORES)
    parser.add_argument("--anchors", type=int, default=10_000)
    parser.add_argument("--n", type=int, default=30_000, help="targets of the library localisation sample")
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()
    {"cuts": cuts, "pairs": pairs, "localise": localise, "positions": positions, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
