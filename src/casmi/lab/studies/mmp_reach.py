"""Can substituents read from the data reach natural products first reported after a cutoff?

`casmi.studies.temporal_reach` rolls the structure database back to a year and finds that the one-edit grammar
(`casmi.generate.edits`, 14 hand-written groups) reaches .275 of the natural products reported later. Here the
groups are read from the world instead (ABLATIONS.md, "Pre-registration B"). Every world natural product is cut
at each acyclic single bond between heavy atoms and at each hydrogen on a heavy atom; a cut is a core carrying
an attachment mark and the substituent that was on it (`cut`). The vocabulary is the substituents found on at
least `--min-cores` distinct world cores. A target is reached by one exchange when one of its cuts has a core
with at least half of its heavy atoms that some other world molecule carries with another substituent on the
same mark, and a substituent in the vocabulary. The exchange is read as `removed` (the world molecule has a
group where the target has H), `added` (H where the target has a group), `exchanged` (group for group) or
`moved` (the same core unmarked: the world molecule carries its group on another atom).

The world is the natural products the grammar seeds from: in COCONUT or LOTUS, and either dated before the
year or with a CID at or below the cut (`world_structures`; the predicate of `temporal_reach.world_lookup`).
`temporal_reach` splits world from targets by the standard InChIKey block, so a target's stereoisomers are never
in the world but a tautomer under another key can be; a seed with the molecule's own `metric_key` never counts
here, and `known` and `tautomer_known` say which sample molecules the world already holds. The vocabulary
counts a molecule sees leave out the cores that only world molecules of its own key carry (`own_counts`).

Molecules are cut as the stereo-free canonical tautomer that `casmi.chem.metric_key` hashes, and cores and
substituents are compared as canonical SMILES of that form. Two drawings of one molecule therefore cut alike,
but a core whose preferred tautomer changes with its substituent does not match as a string. Matches are kept
by how they were found: `form` when the two cores are one string, `key` when coupling the seed's core with the
molecule's substituent gives the molecule's `metric_key` (`exchange_by_key`; cores of one element graph and
formula). A generator that cuts the seed's canonical form may be unable to make an `added` found by key,
because that form need not carry the hydrogen the substituent replaces: `rebuild` hands such a generator the
seed's database SMILES and the substituent and keys what it makes. Every other match was found on a cut of
the seed's form, so `rebuild` is no second check of those. Reach with the key path is the upper figure for
such a generator, reach without the `added` it does not make the lower.
Two exchanges are matched as strings only. Not unified, so missed rather than falsely reached: charge-separated
or protonation variants of one group (a sulfate and its anion are two substituents), and isotope labels.

    python -m casmi.studies.mmp_reach index --years Y --out OUT    # world molecules and cuts, in shards
    python -m casmi.studies.mmp_reach reach --sample S --out OUT   # one exchange; neighbours
    python -m casmi.studies.mmp_reach pairs --out OUT              # world cores under two marks, in shards
    python -m casmi.studies.mmp_reach cost --out OUT               # products a generator emits per target
    python -m casmi.studies.mmp_reach report --out OUT

`index` and `pairs` stop after `--minutes` and resume from the shards already written; `reach` resumes from
the tables under OUT/stages.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import resource
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolHash

from casmi.chem import _TAUTOMER, hill, metric_key, morgan_fingerprints
from casmi.generate.cuts import (  # noqa: F401  (the cuts moved; their old names stay importable from here)
    HYDROGEN,
    Cut,
    _formula,
    _marked,
    couple,
    cut,
    emitted,
    marked_core,
    single_cuts,
    sites,
    standardise,
)
from casmi.generate.cuts import complement as _complement  # noqa: F401
from casmi.generate.edits import _terminal_group_atoms
from casmi.studies.temporal_reach import DB, world_lookup

RDLogger.DisableLog("rdApp.*")
KINDS = ("removed", "added", "exchanged", "moved")
THRESHOLDS = (5, 20, 100)  # vocabulary sizes read on the cost side: distinct world cores per substituent
SIZES = (6, 10)  # heavy atoms of the molecule's substituent that the smaller vocabularies of `reach_tables` stop at
ONE = pl.any_horizontal("removed", "added", "exchanged")  # `reach`'s flags: one exchange on a marked core
ONE_FORM = pl.any_horizontal("removed_form", "added_form", "exchanged_form")  # ... seed and molecule in one form


# ------------------------------------------------------------------------------------------------ chemistry
def graph(smiles: str) -> str:
    """The structure's atoms and connections alone: bond orders, hydrogens and charges erased, attachment marks
    kept. Tautomers share it, so it is a cheap screen before two structures' keys are compared."""
    return rdMolHash.MolHash(Chem.MolFromSmiles(smiles), rdMolHash.HashFunction.ElementGraph)


def double_sites(mol: Chem.Mol) -> Iterator[tuple[tuple[int, ...], tuple[int, ...], frozenset[int]]]:
    """(bonds, hydrogens, the core's atoms) of every cut of two substituents off one core."""
    bonds, hydrogens = sites(mol)
    everything = frozenset(range(mol.GetNumAtoms()))
    side = {}  # bond -> per end atom, the atoms on that end's side
    for b in bonds:
        i, j = mol.GetBondWithIdx(b).GetBeginAtomIdx(), mol.GetBondWithIdx(b).GetEndAtomIdx()
        side[b] = {i: frozenset(_terminal_group_atoms(mol, i, j)), j: frozenset(_terminal_group_atoms(mol, j, i))}

    def facing(b: int, atom: int) -> frozenset[int]:
        return next(atoms for atoms in side[b].values() if atom in atoms)

    for a, b in itertools.combinations(bonds, 2):
        yield (a, b), (), facing(a, next(iter(side[b]))) & facing(b, next(iter(side[a])))
    for b in bonds:
        for h in hydrogens:
            yield (b,), (h,), facing(b, h)
    for h, k in itertools.combinations_with_replacement(hydrogens, 2):
        if h != k or mol.GetAtomWithIdx(h).GetTotalNumHs() > 1:
            yield (), (h, k), everything


# ------------------------------------------------------------------------------------------------ tables
MOLS = {"id": pl.UInt32, "canonical": pl.String, "key": pl.String, "heavy": pl.UInt16, "formula": pl.String,
        "graph": pl.String}
CUTS = {"id": pl.UInt32, "core": pl.String, "sub": pl.String, "n_core": pl.UInt16, "n_sub": pl.UInt16,
        "core_formula": pl.String, "sub_formula": pl.String, "free": pl.String, "core_graph": pl.String}


def _single(task: tuple[int, str]) -> tuple[tuple | None, list[tuple]]:
    """A structure's MOLS row and its single cuts' CUTS rows. `free` is the core without its mark (the mark
    read as H) and `core_graph` the `graph` of the marked core; both are written for cuts at bonds only (at a
    hydrogen the free core is the molecule itself)."""
    i, smiles = task
    std = standardise(smiles)
    if std is None:
        return None, []
    mol = Chem.MolFromSmiles(std[0])
    rows = [(i, c.core, c.subs[0], c.n_core, c.n_subs[0], c.core_formula, c.sub_formulas[0],
             *((None, None) if c.subs[0] == HYDROGEN else (couple(c.core, (HYDROGEN,)), graph(c.core))))
            for c in single_cuts(mol)]
    return (i, *std, mol.GetNumHeavyAtoms(), _formula(mol, range(mol.GetNumAtoms())), graph(std[0])), rows


def _pool(workers: int) -> mp.pool.Pool:
    return mp.get_context("forkserver").Pool(workers)


def cut_tables(structures: pl.DataFrame, workers: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(MOLS, CUTS) of `structures` (id, smiles); a structure `standardise` rejects is in neither."""
    mols, cuts = [], []
    with _pool(workers) as pool:
        for mol, rows in pool.imap_unordered(_single, structures.select("id", "smiles").iter_rows(), chunksize=16):
            if mol is not None:
                mols.append(mol)
                cuts.extend(rows)
    return (pl.DataFrame(mols, schema=MOLS, orient="row").sort("id"),
            pl.DataFrame(cuts, schema=CUTS, orient="row").sort("id", "core", "sub"))


def _write(frame: pl.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.rename(path)


def _staged(path: Path, build: Callable[[], pl.DataFrame]) -> pl.DataFrame:
    """The table at `path`, built and written if it is not there, so that a command stopped at a time limit
    resumes. The caller names the directory after the inputs."""
    if not path.exists():
        started = time.monotonic()
        path.parent.mkdir(parents=True, exist_ok=True)
        _write(build(), path)
        print(f"{path.name}: {time.monotonic() - started:.0f} s", flush=True)
    return pl.read_parquet(path)


def _missing(directory: Path, name: str, shards: int, started: float, minutes: float) -> Iterator[tuple[int, Path]]:
    """The shards of `name` not yet written, until the time is spent."""
    directory.mkdir(parents=True, exist_ok=True)
    todo = [(i, directory / f"{name}-{i:03d}.parquet") for i in range(shards)]
    todo = [(i, p) for i, p in todo if not p.exists()]
    for n, (i, path) in enumerate(todo):
        if time.monotonic() - started > minutes * 60:
            print(f"out of time: {len(todo) - n} of {shards} {name} shards left; run again", flush=True)
            return
        yield i, path


def world_structures(years: pl.DataFrame, year: int, cid_cut: int) -> pl.DataFrame:
    """(id, ik14, smiles) of the natural products in `temporal_reach`'s strict world, the one its seeds are looked
    up in (`world_lookup`): COCONUT or LOTUS structures with a PubChem CID up to `cid_cut` or a reference dated
    before `year`. Most have no dated reference, so this is wider than the dated structures its targets and
    controls are drawn from. The database has one row per ik14."""
    con = duckdb.connect()
    con.register("y", years.to_arrow())
    return con.execute(f"""
        SELECT d.ik14, d.smiles FROM read_parquet('{DB}') d LEFT JOIN y USING (ik14)
        WHERE (d.in_coconut OR d.in_lotus)
          AND ((d.cid IS NOT NULL AND d.cid <= {cid_cut}) OR coalesce(y.min_year < {year}, false))
        ORDER BY d.ik14""").pl().with_row_index("id")


def world_digest(out: Path) -> str:
    """A digest of the names and sizes of the index's shards."""
    shards = sorted((out / "world").glob("*.parquet"))
    return hashlib.sha1("".join(f"{p.name}:{p.stat().st_size};" for p in shards).encode()).hexdigest()[:12]


def seal(out: Path, molecules: int) -> None:
    """Marks the index whole, with the number of world molecules it was to cut."""
    (out / "world/index.json").write_text(json.dumps({"molecules": molecules, "digest": world_digest(out)}))


def world_tables(out: Path) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """The index: world molecules (MOLS with ik14 and the database SMILES) and their single cuts. A world with
    shards missing reaches less, so an index that is not sealed, or changed since, is refused."""
    sealed = out / "world/index.json"
    if not sealed.exists() or json.loads(sealed.read_text())["digest"] != world_digest(out):
        raise RuntimeError(f"the index under {out} is incomplete or has changed since it was sealed: run `index`")
    return pl.scan_parquet(out / "world/mols-*.parquet"), pl.scan_parquet(out / "world/cuts-*.parquet")


def _of_this_world(out: Path) -> None:
    """Refuses `reach`'s tables under `out` if they were made from another index than the one there now."""
    made = out / "reach.json"
    if not made.exists() or json.loads(made.read_text())["world"] != world_digest(out):
        raise RuntimeError(f"the reach tables under {out} are not of its index: run `reach`")


def vocabulary(cuts: pl.LazyFrame) -> pl.DataFrame:
    """Per substituent, the number of distinct cores it is found on that are at least half of their molecule."""
    return (cuts.filter(pl.col("n_core") >= pl.col("n_sub")).group_by("sub")
            .agg(cores=pl.col("core").n_unique(), n_sub=pl.col("n_sub").first(), formula=pl.col("sub_formula").first())
            .sort("cores", "sub", descending=[True, False]).collect())


# ------------------------------------------------------------------------------------------------ one exchange
MATCH = ("id", "kind", "core", "sub", "cores", "seed", "seed_sub", "how")


def own_counts(sample: pl.DataFrame, cuts: pl.DataFrame, vocab: pl.DataFrame, out: Path) -> pl.DataFrame:
    """`cuts`, the sample's, with `cores`: the vocabulary count of the cut's substituent in a world without the
    molecules that have the sample molecule's own key (a control is in the world): the distinct world cores that
    carry the substituent, less those only such molecules carry it on. 0 for a substituent the world lacks."""
    mols, world = world_tables(out)
    world = world.filter(pl.col("n_core") >= pl.col("n_sub")).join(mols.select("id", "key"), on="id")
    mine = (world.join(sample.lazy().select("key", sample="id"), on="key").select("sample", "core", "sub").unique()
            .collect())
    keys = (world.join(mine.lazy().select("core", "sub").unique(), on=["core", "sub"])
            .group_by("core", "sub").agg(keys=pl.col("key").n_unique()).collect())
    only = mine.join(keys.filter(pl.col("keys") == 1), on=["core", "sub"]).group_by(id="sample", sub="sub").agg(only=pl.len())
    return (cuts.join(vocab.select("sub", "cores"), on="sub", how="left").join(only, on=["id", "sub"], how="left")
            .with_columns(cores=pl.col("cores").fill_null(0).cast(pl.Int64) - pl.col("only").fill_null(0).cast(pl.Int64))
            .drop("only"))


def one_exchange(sample: pl.DataFrame, cuts: pl.DataFrame, out: Path) -> pl.DataFrame:
    """MATCH rows: sample molecule `id` is world molecule `seed` with `sub` in place of `seed_sub` on `core`,
    which is at least half of `id`. For `moved`, `core` is unmarked and `seed_sub`, the same group or another,
    sat on another of its atoms.
    `cuts` carries `own_counts`' `cores`; rows of every count are kept, the caller sets the vocabulary. No row
    has a seed with the molecule's own key. `how` is "form": the cores are the same string, so the two
    molecules are drawn in the same tautomer and the exchange holds by construction (`exchange_by_key` finds the
    others)."""
    mols, world = world_tables(out)
    world = world.rename({"id": "seed", "sub": "seed_sub"}).join(mols.select(seed="id", seed_key="key"), on="seed")
    own = cuts.lazy().filter(pl.col("n_core") >= pl.col("n_sub")).join(sample.lazy().select("id", "key"), on="id")
    other = pl.col("seed_key") != pl.col("key")
    kind = (pl.when(pl.col("sub") == HYDROGEN).then(pl.lit("removed"))
            .when(pl.col("seed_sub") == HYDROGEN).then(pl.lit("added")).otherwise(pl.lit("exchanged")))
    marked = (own.join(world.select("seed", "seed_key", "core", "seed_sub"), on="core")
              .filter(other & (pl.col("sub") != pl.col("seed_sub"))).with_columns(kind=kind))
    moved = (own.filter(pl.col("sub") != HYDROGEN)
             .join(world.filter(pl.col("free").is_not_null())
                   .select("seed", "seed_key", "free", "seed_sub", seed_core="core"), on="free")
             .filter(other & (pl.col("core") != pl.col("seed_core")))
             .with_columns(kind=pl.lit("moved"), core=pl.col("free")))
    return (pl.concat([marked.select(MATCH[:-1]), moved.select(MATCH[:-1])]).unique()
            .with_columns(how=pl.lit("form")).collect())


def _product_smiles(task: tuple[str, str]) -> str | None:
    """The canonical SMILES of a core with a substituent on its mark."""
    return couple(task[0], (task[1],))


def _product_key(task: tuple[str, str]) -> str | None:
    """The key of a core with a substituent on its mark."""
    product = couple(task[0], (task[1],))
    return metric_key(product) if product is not None else None


def _keyed(pool: mp.pool.Pool, frame: pl.DataFrame, core: str, sub: str | None = None) -> pl.DataFrame:
    """`frame` with `product_key`: the key of its `core` column's core with the `sub` column's substituent on
    its mark or, without `sub`, of the `core` column's structure as it is. Each distinct product is keyed once."""
    by = [core] if sub is None else [core, sub]
    distinct = frame.select(by).unique()
    keys = pool.map(metric_key, distinct[core], chunksize=32) if sub is None else pool.map(_product_key, distinct.iter_rows(), chunksize=32)
    return frame.join(distinct.with_columns(product_key=pl.Series(keys, dtype=pl.String)), on=by)


def exchange_by_key(sample: pl.DataFrame, cuts: pl.DataFrame, out: Path, min_cores: int, workers: int) -> pl.DataFrame:
    """MATCH rows with `how` "key" for the one exchanges that hold between tautomers: the seed is drawn in
    another form than the molecule, so their cores differ as strings. Each is judged by `metric_key`, after a
    screen by formula and `graph`, which tautomers share:

    - `added`: the molecule's core with H on its mark has a world molecule's key;
    - `removed`: a world molecule's core with H on its mark has the molecule's key;
    - `exchanged`: a world core of the same graph and formula, with the molecule's substituent on its mark,
      has the molecule's key. (The mark is on the same atom; a group that sits on another atom of the seed's
      form than of the molecule's is found for the H kinds only.)

    The atoms off the mark are the same in number on both sides, so a seed that differs in protonation, which
    the key does not see, is not one. Only substituents on `min_cores` world cores are tried. The H kinds
    find `one_exchange`'s rows of such substituents again; `exchanged` never does, its cores differ."""
    mols, world = world_tables(out)
    seeds = mols.select(seed="id", seed_key="key", seed_graph="graph", seed_formula="formula")
    world = world.filter(pl.col("free").is_not_null()).rename({"id": "seed", "sub": "seed_sub"}).join(seeds, on="seed")
    keys = sample.select("id", "key", "formula", "heavy", "graph")
    own = (cuts.filter((pl.col("n_core") >= pl.col("n_sub")) & (pl.col("cores") >= min_cores) & pl.col("free").is_not_null())
           .join(keys.select("id", "key"), on="id"))
    other = pl.col("seed_key") != pl.col("key")
    with _pool(workers) as pool:
        frees = own.select("free").unique()
        frees = frees.with_columns(seed_graph=pl.Series(pool.map(graph, frees["free"], chunksize=256), dtype=pl.String))
        added = own.join(frees, on="free").lazy().join(seeds, on="seed_graph").collect()
        less_h = {f: _complement(f, "H") for f in added["seed_formula"].unique()}
        added = added.filter(pl.col("seed_formula").replace_strict(less_h, return_dtype=pl.String) == pl.col("core_formula"))
        added = (_keyed(pool, added, "free").filter((pl.col("product_key") == pl.col("seed_key")) & other)
                 .with_columns(kind=pl.lit("added"), seed_sub=pl.lit(HYDROGEN)))

        less_h = {f: _complement(f, "H") for f in keys["formula"].unique()}
        whole = keys.with_columns(core_formula=pl.col("formula").replace_strict(less_h, return_dtype=pl.String))
        removed = (world.filter(pl.col("core_formula").is_in(whole["core_formula"].unique().implode()))
                   .select("seed", "seed_key", "seed_sub", "core", "free", "core_formula").collect())
        frees = removed.select("free").unique()
        frees = frees.with_columns(graph=pl.Series(pool.map(graph, frees["free"], chunksize=256), dtype=pl.String))
        removed = removed.join(frees, on="free").join(whole, on=["graph", "core_formula"])
        hydrogen = cuts.filter(pl.col("sub") == HYDROGEN).group_by("id").agg(cores=pl.col("cores").first())
        removed = (_keyed(pool, removed, "free").filter((pl.col("product_key") == pl.col("key")) & other)
                   .join(hydrogen, on="id").with_columns(kind=pl.lit("removed"), sub=pl.lit(HYDROGEN)))

        exchanged = (own.lazy().join(world.select("seed", "seed_key", "seed_sub", "core_graph", "core_formula", seed_core="core"),
                                     on=["core_graph", "core_formula"])
                     .filter(other & (pl.col("sub") != pl.col("seed_sub")) & (pl.col("core") != pl.col("seed_core")))
                     .select("id", "key", "sub", "cores", "seed", "seed_sub", "seed_core").collect())
        print(f"by key: added {added.height} rows, removed {removed.height}, exchanged to judge {exchanged.height} "
              f"({exchanged.select('seed_core', 'sub').n_unique()} products)", flush=True)
        exchanged = (_keyed(pool, exchanged, "seed_core", "sub").filter(pl.col("product_key") == pl.col("key"))
                     .with_columns(kind=pl.lit("exchanged"), core=pl.col("seed_core")))
    return (pl.concat([f.select(MATCH[:-1]) for f in (added, removed, exchanged)]).unique()
            .with_columns(how=pl.lit("key")))


def _rebuilt(task: tuple[str, str, str, str]) -> bool:
    """Whether a generator that is given the seed's database SMILES and the substituent makes the molecule with
    `key`: it cuts the seed as the index does and puts `sub` in place of another substituent on the cores whose
    formula `need` fits the molecule's. The molecule's own cut is not used, so a seed drawn in a tautomer that
    has no H where the substituent goes fails."""
    smiles, sub, need, key = task
    std = standardise(smiles)
    if std is None:
        return False
    cores = {c.core for c in single_cuts(Chem.MolFromSmiles(std[0])) if c.core_formula == need and c.subs[0] != sub}
    return any(_product_key((core, sub)) == key for core in cores)


def rebuild(matches: pl.DataFrame, sample: pl.DataFrame, cuts: pl.DataFrame, out: Path, tries: int, workers: int) -> pl.DataFrame:
    """(id, seed, built): `_rebuilt` for up to `tries` seeds per molecule of `matches`, which are the `added`
    exchanges found by key. Those are the only ones a generator working on the seed's canonical form can miss:
    every other match was found on a cut of that form."""
    tried = matches.select("id", "seed", "sub").unique().sort("id", "seed", "sub").group_by("id", maintain_order=True).head(tries)
    formulas = cuts.select("sub", "sub_formula").unique()
    seeds = world_tables(out)[0].select(seed="id", seed_smiles="smiles").collect()
    tasks = (tried.join(seeds, on="seed").join(sample.select("id", "key", "formula"), on="id").join(formulas, on="sub")
             .with_columns(need=pl.struct("formula", "sub_formula").map_elements(
                 lambda r: _complement(r["formula"], r["sub_formula"]), return_dtype=pl.String)).sort("seed_smiles"))
    with _pool(workers) as pool:
        ok = pool.map(_rebuilt, tasks.select("seed_smiles", "sub", "need", "key").iter_rows(), chunksize=16)
    return (tasks.select("id", "seed", built=pl.Series(ok, dtype=pl.Boolean)).group_by("id", "seed")
            .agg(pl.col("built").any()))


def neighbours(sample: pl.DataFrame, out: Path, k: int, workers: int) -> pl.DataFrame:
    """(id, seed, rank, tanimoto): the `k` world natural products nearest each sample molecule by Morgan
    fingerprint (`casmi.chem`), molecules with its own key left out."""
    world = world_tables(out)[0].select("id", "smiles", "key").collect()
    fp = morgan_fingerprints(world["smiles"].to_list(), workers)
    bits = np.bitwise_count(fp).sum(1, dtype=np.int32)
    keys = world["key"].to_numpy()
    rows = []
    for i, key, q in zip(sample["id"], sample["key"], morgan_fingerprints(sample["smiles"].to_list(), workers), strict=True):
        inter = np.bitwise_count(fp & q).sum(1, dtype=np.int32)
        sim = inter / np.maximum(bits + int(np.bitwise_count(q).sum()) - inter, 1)
        sim[keys == key] = -1.0
        top = np.argpartition(-sim, k)[:k]
        top = top[np.argsort(-sim[top], kind="stable")]
        rows.extend((i, int(world["id"][int(j)]), r, float(sim[j])) for r, j in enumerate(top))
    return pl.DataFrame(rows, schema={"id": pl.UInt32, "seed": pl.UInt32, "rank": pl.UInt8, "tanimoto": pl.Float32},
                        orient="row")


def _tautomers(task: tuple[int, str]) -> list[tuple[int, str]]:
    """(id, ik14) of every tautomer the metric's enumerator gives for a structure."""
    i, smiles = task
    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    try:
        return [(i, k) for k in {Chem.MolToInchiKey(t)[:14] for t in _TAUTOMER.Enumerate(mol)} if k]
    except (ValueError, RuntimeError):
        return []


def tautomer_known(sample: pl.DataFrame, years: pl.DataFrame, year: int, cid_cut: int, workers: int) -> pl.DataFrame:
    """(id, tautomer_known): a tautomer of the molecule, under another ik14, is in the strict world. This is
    the leak `temporal_reach` leaves open: it dates and looks up structures by ik14, which stereoisomers share
    and tautomers need not."""
    with _pool(workers) as pool:
        rows = [r for part in pool.imap_unordered(_tautomers, sample.select("id", "smiles").iter_rows(), chunksize=8)
                for r in part]
    forms = pl.DataFrame(rows, schema={"id": pl.UInt32, "ik14": pl.String}, orient="row")
    forms = forms.join(sample.select("id", own="ik14"), on="id").filter(pl.col("ik14") != pl.col("own"))
    strict = world_lookup(forms["ik14"], years, year, cid_cut).filter("strict").select("ik14")
    return sample.select("id").join(forms.join(strict, on="ik14").select("id").unique()
                                    .with_columns(tautomer_known=pl.lit(True)), on="id", how="left").fill_null(False)


def reach(args: argparse.Namespace) -> None:
    saved = pl.read_parquet(args.sample)
    grammar = pl.col("strict_right").str.starts_with("1 step")
    saved = saved.select(pl.col("qid").cast(pl.UInt32).alias("id"), "group", "ik14", "smiles", grammar=grammar,
                         grammar_np=pl.col("strict_right") == "1 step, NP seed")
    mols, cuts = cut_tables(saved, args.workers)
    world_keys = world_tables(args.out)[0].select("key").unique().collect()
    sample = saved.join(mols, on="id").with_columns(known=pl.col("key").is_in(world_keys["key"].implode()))
    print(f"sample {saved.height}, standardised {sample.height}, cuts {cuts.height}; key in the world: "
          + ", ".join(f"{g} {n}" for g, n in sample.group_by("group").agg(pl.col("known").sum()).sort("group").iter_rows()),
          flush=True)
    stage = args.out / "stages" / f"{world_digest(args.out)}-{hashlib.sha1(args.sample.read_bytes()).hexdigest()[:12]}"
    vocab = _staged(stage / "vocabulary.parquet", lambda: vocabulary(world_tables(args.out)[1]))
    cuts = _staged(stage / "cuts.parquet", lambda: own_counts(sample, cuts, vocab, args.out))
    near = _staged(stage / "neighbours.parquet", lambda: neighbours(sample, args.out, args.neighbours, args.workers))
    matches = pl.concat([
        _staged(stage / "form.parquet", lambda: one_exchange(sample, cuts, args.out)),
        _staged(stage / "key.parquet", lambda: exchange_by_key(sample, cuts, args.out, args.min_cores, args.workers))])
    print(f"matches {matches.height} over {matches['id'].n_unique()} molecules", flush=True)
    marked, form, in_vocab = pl.col("kind") != "moved", pl.col("how") == "form", pl.col("cores") >= args.min_cores
    by_key = matches.filter(in_vocab & ~form & (pl.col("kind") == "added"))
    built = _staged(stage / "built.parquet", lambda: rebuild(by_key, sample, cuts, args.out, args.tries, args.workers))
    matches = (matches.join(near.select("id", "seed", near=pl.lit(True)), on=["id", "seed"], how="left")
               .join(built, on=["id", "seed"], how="left").join(cuts.select("id", "sub", "n_sub").unique(), on=["id", "sub"])
               .with_columns(pl.col("near").fill_null(False),
                             built=form | (pl.col("kind") != "added") | pl.col("built").fill_null(False)))
    flags = matches.group_by("id").agg(
        *[((pl.col("kind") == k) & in_vocab).any().alias(k) for k in KINDS],
        *[((pl.col("kind") == k) & in_vocab & form).any().alias(f"{k}_form") for k in KINDS],
        any_count=marked.any(), built=(pl.col("built") & marked & in_vocab).any(),
        moved_same=(~marked & in_vocab & (pl.col("sub") == pl.col("seed_sub"))).any(),
        **{f"sub_{n}": (marked & in_vocab & (pl.col("n_sub") <= n)).any() for n in SIZES},
        cores=pl.col("cores").filter(marked).max(), form_cores=pl.col("cores").filter(marked & form).max(),
        near_cores=pl.col("cores").filter(marked & pl.col("near")).max())
    leak = _staged(stage / "leak.parquet", lambda: tautomer_known(
        sample.filter(pl.col("group") == "target"), pl.read_parquet(args.years), args.year, args.cid_cut, args.workers))
    booleans = pl.col(*KINDS, *[f"{k}_form" for k in KINDS], "any_count", "built", "moved_same", *[f"sub_{n}" for n in SIZES])
    per = (sample.join(near.group_by("id").agg(nn_tanimoto=pl.col("tanimoto").max()), on="id", how="left")
           .join(flags, on="id", how="left").join(leak, on="id", how="left")
           .with_columns(booleans.fill_null(False), pl.col("cores", "form_cores", "near_cores").fill_null(0)))
    for name in ("searched", "doubles", "two", "cost"):  # `pairs`' and `cost`'s tables of an earlier sample
        (args.out / f"{name}.parquet").unlink(missing_ok=True)
    shutil.rmtree(args.out / "pairs", ignore_errors=True)
    for name, frame in (("sample", per), ("sample_cuts", cuts), ("vocabulary", vocab), ("neighbours", near),
                        ("matches", matches)):
        _write(frame, args.out / f"{name}.parquet")
    (args.out / "reach.json").write_text(json.dumps({"world": world_digest(args.out)}))


# ------------------------------------------------------------------------------------------------ two exchanges
def _hashes(strings: Sequence[str]) -> np.ndarray:
    return np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") for s in strings],
                    np.uint64)


def _doubles(task: tuple[int, str]) -> list[tuple]:
    """(id, core, the two substituents sorted, the core's formula) of a molecule's cuts of two substituents off
    a core with at least half of its heavy atoms."""
    i, smiles = task
    mol = Chem.MolFromSmiles(smiles)
    rows = set()
    for bonds, hydrogens, atoms in double_sites(mol):
        if 2 * len(atoms) >= mol.GetNumAtoms():
            rows.update((i, c.core, *sorted(c.subs), c.core_formula) for c in cut(mol, bonds, hydrogens))
    return sorted(rows)


_WANTED: tuple[np.ndarray, frozenset[str]] | None = None


def _want(hashes: np.ndarray, elements: frozenset[str]) -> None:
    global _WANTED
    _WANTED = (hashes, elements)


def _double_cores(task: tuple[int, str]) -> list[tuple[int, str]]:
    """(seed, core) of a world molecule's cuts of two substituents whose core is one a sample molecule wants.
    Cores of other formulas are not written out."""
    seed, smiles = task
    hashes, elements = _WANTED
    mol = Chem.MolFromSmiles(smiles)
    symbols = [(a.GetSymbol(), a.GetTotalNumHs()) for a in mol.GetAtoms()]
    wanted = {}  # per core atoms and marks on hydrogens, whether a sample core has the formula
    cores = set()
    for bonds, hydrogens, atoms in double_sites(mol):
        key = atoms, len(hydrogens)
        if key not in wanted:
            counts = Counter(symbols[i][0] for i in atoms)
            counts["H"] = sum(symbols[i][1] for i in atoms) - len(hydrogens)
            wanted[key] = hill(counts) in elements
        if wanted[key]:
            cores.add(marked_core(mol, bonds, hydrogens, next(iter(atoms))))
    cores = sorted(cores)
    if not cores or not len(hashes):
        return []
    h = _hashes(cores)
    hit = hashes[np.minimum(np.searchsorted(hashes, h), len(hashes) - 1)] == h
    return [(seed, c) for c, ok in zip(cores, hit, strict=True) if ok]


def pairs(args: argparse.Namespace) -> None:
    _of_this_world(args.out)
    started = time.monotonic()
    sample = pl.read_parquet(args.out / "sample.parquet")
    wanted = args.out / "doubles.parquet"
    if not wanted.exists():
        todo = sample.filter(~ONE).sort("id")
        todo = todo.filter(pl.int_range(pl.len()).shuffle(seed=0).over("group") < args.n_two)
        _write(todo.select("id"), args.out / "searched.parquet")
        with _pool(args.workers) as pool:
            rows = [r for part in pool.imap_unordered(_doubles, todo.select("id", "canonical").iter_rows(), chunksize=4)
                    for r in part]
        doubles = pl.DataFrame(rows, schema={"id": pl.UInt32, "core": pl.String, "sub_a": pl.String, "sub_b": pl.String,
                                             "elements": pl.String}, orient="row")
        count = pl.read_parquet(args.out / "sample_cuts.parquet").select("id", "sub", "cores").unique()  # `own_counts`
        doubles = (doubles.join(count.rename({"sub": "sub_a", "cores": "cores_a"}), on=["id", "sub_a"])
                   .join(count.rename({"sub": "sub_b", "cores": "cores_b"}), on=["id", "sub_b"])
                   .filter(pl.min_horizontal("cores_a", "cores_b") >= args.min_cores).drop("cores_a", "cores_b"))
        _write(doubles, wanted)
    doubles = pl.read_parquet(wanted)
    print(f"sample cores under two marks: {doubles.height} over {doubles['id'].n_unique()} molecules, "
          f"{doubles['core'].n_unique()} distinct, {doubles['elements'].n_unique()} formulas", flush=True)
    hashes = np.unique(_hashes(doubles["core"].unique().to_list()))
    elements = frozenset(doubles["elements"].unique().to_list())
    mols = world_tables(args.out)[0].select("id", "canonical").collect()
    for shard, path in _missing(args.out / "pairs", "cores", args.shards, started, args.minutes):
        part = mols.filter(pl.col("id") % args.shards == shard)
        with mp.get_context("forkserver").Pool(args.workers, _want, (hashes, elements)) as pool:
            rows = [r for hit in pool.imap_unordered(_double_cores, part.iter_rows(), chunksize=8) for r in hit]
        _write(pl.DataFrame(rows, schema={"seed": pl.UInt32, "core": pl.String}, orient="row"), path)
        print(f"shard {shard}: {part.height} molecules, {len(rows)} cores, {time.monotonic() - started:.0f} s", flush=True)
    if len(list((args.out / "pairs").glob("cores-*.parquet"))) < args.shards:
        return

    world = world_tables(args.out)[0].select(seed="id", seed_key="key").collect()
    hits = (doubles.join(pl.read_parquet(args.out / "pairs/cores-*.parquet"), on="core").join(world, on="seed")
            .join(sample.select("id", "key"), on="id").filter(pl.col("seed_key") != pl.col("key")))
    two = hits.group_by("id").agg(two_seeds=pl.col("seed").n_unique())
    _write(pl.read_parquet(args.out / "searched.parquet").join(two, on="id", how="left")
           .with_columns(two_form=pl.col("two_seeds").is_not_null()), args.out / "two.parquet")


# ------------------------------------------------------------------------------------------------ cost
def cost(args: argparse.Namespace) -> None:
    """Per target one exchange reaches, what a generator makes with the target's formula from two sets of seeds:
    `near`, the nearest world molecules, exchanging at any of their cuts; and `shared`, every world molecule
    that carries a marked core of at least half the target, exchanging on that core. Counted as (core,
    substituent) pairs and as distinct product SMILES for every target and, for the `near` products of
    `--n-keyed` of them, as distinct keys. Tautomers are one key and can be several SMILES, so the SMILES
    count bounds the keys from above; keying is the slow part."""
    _of_this_world(args.out)
    sample = pl.read_parquet(args.out / "sample.parquet")
    reached = sample.filter((pl.col("group") == "target") & ONE).select("id", "formula", "key")
    near = pl.read_parquet(args.out / "neighbours.parquet").join(reached.select("id"), on="id").select("id", "seed")
    shared = (pl.read_parquet(args.out / "matches.parquet").filter(pl.col("kind") != "moved")
              .join(reached.select("id"), on="id").select("id", "seed", "core").unique())
    seeds = pl.concat([near["seed"], shared["seed"]]).unique()

    subs = pl.read_parquet(args.out / "vocabulary.parquet").filter(pl.col("cores") >= min(THRESHOLDS)).with_row_index("sub_id")
    world = (world_tables(args.out)[1].filter(pl.col("id").is_in(seeds.implode()))
             .select(seed="id", core="core", sub="sub", n_core="n_core", core_formula="core_formula").collect())
    cores = world.select("core").unique().with_row_index("core_id")
    world = (world.join(cores, on="core").join(subs.select("sub", "sub_id"), on="sub", how="left")
             .with_columns(pl.col("sub_id").fill_null(-1).cast(pl.Int64)))
    sets = {"near": near.join(world, on="seed"), "shared": shared.join(world, on=["seed", "core"])}
    seeds_of = {name: dict(frame.group_by("id").agg(pl.col("seed").n_unique()).iter_rows()) for name, frame in sets.items()}
    cuts_of = {name: {k[0]: v.select("core_id", "sub_id", "n_core", "core_formula").unique().rows() for k, v in frame.partition_by("id", as_dict=True).items()}
               for name, frame in sets.items()}
    vocab = {}
    for sub_id, n, count, formula in subs.select("sub_id", "n_sub", "cores", "formula").iter_rows():
        vocab.setdefault(formula, []).append((sub_id, n, count))
    print(f"reached targets {reached.height}; seeds {len(seeds)}, their cuts {world.height}; vocabulary {subs.height}", flush=True)

    keyed = reached["id"].sample(min(args.n_keyed, reached.height), seed=0).sort()
    counts, products = [], []
    for i, formula in reached.select("id", "formula").iter_rows():
        row = {"id": i}
        for name in sets:
            made = emitted(cuts_of[name].get(i, ()), vocab, formula)
            row[f"{name}_seeds"] = seeds_of[name].get(i, 0)
            row |= {f"{name}_pairs_{t}": sum(count >= t for count in made.values()) for t in THRESHOLDS}
            products.extend((i, name, core, sub, count) for (core, sub), count in made.items())
        counts.append(row)
    counts = pl.DataFrame(counts, schema_overrides={"id": pl.UInt32}).with_columns(keyed=pl.col("id").is_in(keyed.implode()))

    products = pl.DataFrame(products, schema={"id": pl.UInt32, "set": pl.String, "core_id": pl.UInt32, "sub_id": pl.UInt32,
                                              "cores": pl.UInt32}, orient="row")
    products = products.join(cores, on="core_id").join(subs.select("sub_id", "sub"), on="sub_id")
    stage = args.out / "stages" / f"cost-{world_digest(args.out)}-{keyed.len()}"
    with _pool(args.workers) as pool:  # in parts, so that a run stopped at a time limit resumes
        def staged(name: str, frame: pl.DataFrame, size: int, column: str, work: Callable[[pl.DataFrame], list]) -> pl.DataFrame:
            return pl.concat([_staged(stage / f"{name}-{n:03d}.parquet", lambda part=part: part.with_columns(
                pl.Series(column, work(part), dtype=pl.String))) for n, part in enumerate(frame.iter_slices(size))])

        distinct = products.select("core", "sub").unique().sort("core", "sub")
        print(f"products to write: {distinct.height}", flush=True)
        distinct = staged("smiles", distinct, 500_000, "smiles",
                          lambda part: pool.map(_product_smiles, part.iter_rows(), chunksize=256))
        products = (products.join(distinct, on=["core", "sub"]).drop_nulls("smiles")  # no SMILES: not a molecule
                    .join(reached.select("id", truth="key"), on="id")
                    .join(sample.select("id", "canonical"), on="id"))
        to_key = (products.filter((pl.col("set") == "near") & pl.col("id").is_in(keyed.implode()))
                  .select("smiles").unique().sort("smiles"))
        print(f"near products of {keyed.len()} targets to key: {to_key.height}", flush=True)
        to_key = staged("keys", to_key, 25_000, "key", lambda part: pool.map(metric_key, part["smiles"], chunksize=64))
    at = {t: pl.col("cores") >= t for t in THRESHOLDS}
    by_smiles = products.group_by("id", "set").agg(
        *[pl.col("smiles").filter(at[t]).n_unique().alias(f"smiles_{t}") for t in THRESHOLDS],
        *[(pl.col("smiles") == pl.col("canonical")).filter(at[t]).any().alias(f"same_{t}") for t in THRESHOLDS])
    by_smiles = by_smiles.pivot("set", index="id", values=[c for c in by_smiles.columns if c not in ("id", "set")])
    by_smiles = by_smiles.rename({c: "_".join(c.rsplit("_", 1)[::-1]) for c in by_smiles.columns if c != "id"})
    by_key = (products.filter(pl.col("set") == "near").join(to_key.drop_nulls("key"), on="smiles").group_by("id").agg(
        *[pl.col("key").filter(at[t]).n_unique().alias(f"near_keys_{t}") for t in THRESHOLDS],
        *[(pl.col("key") == pl.col("truth")).filter(at[t]).any().alias(f"near_truth_{t}") for t in THRESHOLDS]))
    made = pl.col("^near_(keys|truth)_.*$")  # a target with no product has no row
    _write(counts.join(by_smiles, on="id", how="left").with_columns(pl.col("^.*_(smiles|same)_.*$").fill_null(0))
           .join(by_key, on="id", how="left").with_columns(pl.when("keyed").then(made.fill_null(0))),
           args.out / "cost.parquet")


# ------------------------------------------------------------------------------------------------ report
BINS = {"heavy": ((0, 16, 21, 26, 31, 41), "heavy atoms"), "nn_tanimoto": ((0, .3, .4, .5, .6, .7, .8, .9), "nearest world NP")}


def _markdown(frame: pl.DataFrame) -> str:
    def cell(v: object) -> str:
        return "" if v is None else f"{v:.3f}" if isinstance(v, float) and v != int(v) else str(int(v) if isinstance(v, float) else v).replace("|", "\\|")

    rows = [frame.columns, ["---"] * frame.width, *([cell(v) for v in r] for r in frame.iter_rows())]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def _binned(column: str) -> pl.Expr:
    edges, _ = BINS[column]
    labels = [f"{a}-" if b is None else f"{a}-{b}" for a, b in zip(edges, (*edges[1:], None), strict=True)]
    return pl.col(column).cut(edges[1:], labels=labels, left_closed=True).cast(pl.String)


def reach_tables(sample: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """The reach tables of the per-molecule frame `reach` writes, joined with `pairs`' when it has run. In a
    row's name, "same form" counts only seeds whose core is the molecule's as a string; `removed` is a world
    molecule that carries a group where the molecule has H, `added` one that has H where it has a group. "Made
    on the seeds' canonical form" leaves out the `added` found by key that `rebuild` does not make; it is no
    second check of the others."""
    groups = pl.col("group")
    rates = {"n": pl.len(),
             **{f"{k}, same form": pl.col(f"{k}_form").mean() for k in KINDS},
             **{k: pl.col(k).mean() for k in KINDS[:3]},
             "one exchange, same form": ONE_FORM.mean(),
             "one exchange": ONE.mean(),
             **{f"one exchange, same form, count >= {t}": (pl.col("form_cores") >= t).mean() for t in THRESHOLDS},
             **{f"one exchange, count >= {t}": (pl.col("cores") >= t).mean() for t in THRESHOLDS},
             "one exchange, any count (no vocabulary)": pl.col("any_count").mean(),
             "one exchange, without removed": pl.any_horizontal("added", "exchanged").mean(),
             **{f"one exchange, the molecule's substituent <= {n} heavy atoms": pl.col(f"sub_{n}").mean() for n in SIZES},
             "one exchange, made on the seeds' canonical form": pl.col("built").mean(),
             "one exchange or moved": (ONE | pl.col("moved")).mean(),
             "one exchange or the same group moved": (ONE | pl.col("moved_same")).mean(),
             **{f"from the nearest seeds, count >= {t}": (pl.col("near_cores") >= t).mean() for t in THRESHOLDS},
             "grammar": pl.col("grammar").mean(), "grammar, NP seed": pl.col("grammar_np").mean()}
    if "two_form" in sample.columns:
        two = pl.col("two_form").filter(~ONE)  # null for a molecule `pairs` did not search
        rates |= {"two: searched, of those one exchange does not reach": two.count(),
                  "two: found, of those searched": two.mean(),
                  "two exchanges or fewer": ONE.mean() + (~ONE).mean() * two.mean()}
    by_group = sample.group_by(groups).agg(**rates).sort("group")
    out = {"reach": by_group.drop("group").transpose(include_header=True, header_name="", column_names=by_group["group"])}
    for name, grammar in (("grammar (any seed)", "grammar"), ("grammar (NP seed)", "grammar_np")):
        cell = (pl.when(ONE & pl.col(grammar)).then(pl.lit("both")).when(pl.col(grammar)).then(pl.lit("grammar only"))
                .when(ONE).then(pl.lit("exchange only")).otherwise(pl.lit("neither")))
        out[f"exchange against the {name}"] = (
            sample.group_by(groups, cell=cell).len().with_columns(share=pl.col("len") / pl.col("len").sum().over("group"))
            .pivot("group", index="cell", values=["len", "share"]).sort("cell"))
    for column, (_, title) in BINS.items():
        out[f"reach by {title}"] = (sample.group_by(groups, bin=_binned(column)).agg(
            n=pl.len(), same_form=ONE_FORM.mean(), exchange=ONE.mean(), exchange_or_moved=(ONE | pl.col("moved")).mean(),
            grammar=pl.col("grammar").mean(), grammar_np=pl.col("grammar_np").mean()).sort("group", "bin"))
    return out


def cost_tables(cost: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Per seed set and vocabulary count, the products a generator makes with the target's formula, in three
    counts that are not to be compared across tables: distinct keys (keyed targets, `near` only), distinct
    SMILES (tautomers apart: at least the keys) and (core, substituent) pairs (a product once per way of making
    it), with whether the truth is one."""
    keyed = cost.filter("keyed")

    def rows(frame: pl.DataFrame, sets: tuple[str, ...], count: str, truth: str | None) -> pl.DataFrame:
        out = []
        for name, t in itertools.product(sets, THRESHOLDS):
            made = frame[f"{name}_{count}_{t}"]
            out.append({"seeds": name, "count >=": t, "targets": frame.height, "seeds, median": frame[f"{name}_seeds"].median(),
                        "median": made.median(), "p90": made.quantile(.9), "max": made.max(),
                        **({"truth among them": frame[f"{name}_{truth}_{t}"].cast(pl.Boolean).mean()} if truth else {})})
        return pl.DataFrame(out)

    return {"distinct products (keys) per reached target, keyed targets": rows(keyed, ("near",), "keys", "truth"),
            "distinct product SMILES per reached target (tautomers apart; truth in the seed's form)":
                rows(cost, ("near", "shared"), "smiles", "same"),
            "(core, substituent) pairs per reached target: a product counts once per way of making it":
                rows(cost, ("near", "shared"), "pairs", None)}


def report(args: argparse.Namespace) -> None:
    _of_this_world(args.out)
    mols, cuts = world_tables(args.out)
    vocab = pl.read_parquet(args.out / "vocabulary.parquet")
    sample = pl.read_parquet(args.out / "sample.parquet")
    if (args.out / "two.parquet").exists():
        sample = sample.join(pl.read_parquet(args.out / "two.parquet"), on="id", how="left")
    n_mols, n_cuts, n_cores = (mols.select(pl.len()).collect().item(), cuts.select(pl.len()).collect().item(),
                               cuts.select(pl.col("core").n_unique()).collect().item())
    edges = (1, 2, 5, 20, 100, 1000)
    spread = (vocab.group_by(cores=pl.col("cores").cut(edges[1:], labels=[f"{e}-" for e in edges], left_closed=True)
                             .cast(pl.String)).agg(substituents=pl.len(), heavy_median=pl.col("n_sub").median())
              .sort(pl.col("cores").str.extract(r"(\d+)").cast(pl.Int32)))
    targets = sample.filter(pl.col("group") == "target")
    leaked = pl.col("known") | pl.col("tautomer_known").fill_null(False)
    n_world = json.loads((args.out / "world/index.json").read_text())["molecules"]
    parts = [f"world molecules cut: {n_mols} of {n_world}; cuts {n_cuts}; distinct marked cores {n_cores}; substituents {vocab.height}, "
             + ", ".join(f"{(vocab['cores'] >= t).sum()} on >= {t} cores" for t in THRESHOLDS),
             "## Substituents by distinct world cores", _markdown(spread),
             "## Top 50 substituents", _markdown(vocab.head(50).select("sub", "cores", "n_sub", "formula")),
             f"## Targets the world already holds\n\nOf {targets.height} targets, {targets['known'].sum()} have their key in "
             f"the world (under another ik14) and {targets['tautomer_known'].fill_null(False).sum()} have an enumerated "
             f"tautomer there; {targets.select(leaked.sum()).item()} either. No seed with the molecule's own key counts. "
             f"Controls are world molecules: {sample.filter((pl.col('group') == 'control') & pl.col('known')).height} "
             f"of {sample.height - targets.height} have their key in it, and are counted with it left out."]
    for name, frame in reach_tables(sample).items():
        parts += [f"## {name}", _markdown(frame)]
    parts += ["## reach, targets with no key or tautomer in the world",
              _markdown(reach_tables(targets.filter(~leaked))["reach"])]
    if (args.out / "cost.parquet").exists():
        for name, frame in cost_tables(pl.read_parquet(args.out / "cost.parquet")).items():
            parts += [f"## {name}", _markdown(frame)]
    text = "\n\n".join(parts) + "\n"
    (args.out / "tables.md").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------------------ commands
def index(args: argparse.Namespace) -> None:
    started = time.monotonic()
    world = world_structures(pl.read_parquet(args.years), args.year, args.cid_cut)
    print(f"world natural products: {world.height}", flush=True)
    for shard, path in _missing(args.out / "world", "cuts", args.shards, started, args.minutes):
        part = world.filter(pl.col("id") % args.shards == shard)
        mols, cuts = cut_tables(part, args.workers)
        _write(part.join(mols, on="id"), path.with_name(path.name.replace("cuts", "mols")))
        _write(cuts, path)
        print(f"shard {shard}: {mols.height} of {part.height} molecules, {cuts.height} cuts, "
              f"{time.monotonic() - started:.0f} s", flush=True)
    if all((args.out / f"world/cuts-{shard:03d}.parquet").exists() for shard in range(args.shards)):
        seal(args.out, world.height)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    commands = {f.__name__: sub.add_parser(f.__name__) for f in (index, reach, pairs, cost, report)}
    for p in commands.values():
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--workers", type=int, default=12)
        p.add_argument("--min-cores", type=int, default=min(THRESHOLDS), help="distinct world cores a substituent needs")
    for name in ("index", "reach"):
        commands[name].add_argument("--years", type=Path, required=True)
        commands[name].add_argument("--year", type=int, default=2017)
        commands[name].add_argument("--cid-cut", type=int, default=125_000_000)
    for name in ("index", "pairs"):
        commands[name].add_argument("--shards", type=int, default=16)
        commands[name].add_argument("--minutes", type=float, default=11, help="no shard is started after this long")
    commands["reach"].add_argument("--sample", type=Path, required=True, help="temporal_reach's reach.parquet")
    commands["reach"].add_argument("--neighbours", type=int, default=20)
    commands["reach"].add_argument("--tries", type=int, default=5, help="seeds rebuilt per molecule added to by key")
    commands["pairs"].add_argument("--n-two", type=int, default=1000, help="molecules per group searched, of those not reached by one")
    commands["cost"].add_argument("--n-keyed", type=int, default=200, help="targets whose products from the nearest seeds are keyed")
    args = ap.parse_args()
    globals()[args.cmd](args)
    # The pools are forkserver's children, not ours, so their memory is not in this figure.
    print(f"peak RSS of the main process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
