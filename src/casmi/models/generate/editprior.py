"""How often natural products differ by a generated candidate's edit at its site: a prior on the edit itself.

Generation (`casmi.generate.pipeline`, `casmi.generate.guided`) applies edits at every valid seed site.
Stage 2 reads seed popularity, similarity to the query's best candidates and route counts, but not which
transformation made a product. Here a transformation's database-frequency surrogate is estimated from
recorded natural-product variation:

    precision(edit, site) = P(product is recorded in COCONUT/LOTUS | a recorded seed, the edit, the site)

Membership reflects database coverage as well as chemistry. Absence from these databases does not
establish biological implausibility, and the estimate is not a probability of biosynthesis. Counts run
over a random sample of COCONUT/LOTUS seeds (`build`): every product of every edit (`EDITS`) at every site
of each seed is enumerated, and it is counted as recorded when it is itself a COCONUT/LOTUS structure (compared as
canonical SMILES without stereochemistry). A site is described by the environments (`atom_environments`:
Weisfeiler-Lehman hashes of radius 1 and 2) of the seed atoms the edit changes:
  - attach: the host atom; detach: the atom the group leaves;
  - redox: both atoms of the bond;
  - move: the atom the group leaves (in the seed) and its new host (in the seed without the group).
Sites are found without re-implementing the edits: the seed's atoms carry atom-map numbers through
`casmi.generate.edits` and the product is compared with the seed (`site_products`). Precisions are shrunk
from the radius-2 site to the radius-1 site to the edit (`PRIOR_WEIGHT` pseudo-products each).

Leave-out. Built for the eval (`--exclude`), every eval truth is left out of the corpus as seed and as
product, so an eval C3 truth is scored as a novel test compound is. A candidate's own route is left out of
its cells when it was counted (its seed sampled, the candidate a corpus member), so a known structure is not
helped by its own record.

Scores per candidate (`EDIT_SCORES`), for each provenance the pool keeps: the NP-seeded route
(`casmi.eval.pool.generated_structures`, suffix `_np`) and the guided route (`_g`); null without one:
  - `edit_prec`: log precision of the edit;
  - `site_prec`: log precision of the edit at the site (shrunk).

    python -m casmi.generate.editprior build --exclude data/splits/queries.parquet --out data/models/editprior
    python -m casmi.generate.editprior score --prior data/models/editprior --candidates routes.parquet --out scores.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import time
from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

from casmi.generate.edits import _GROUP, EDITS, Edit, attach, detach, redox

ROOT = Path(__file__).resolve().parents[4]
RADII = (1, 2)
PRIOR_WEIGHT = 10.0  # pseudo-products a site's precision is shrunk with toward the coarser level's
EDIT_INDEX = {e.name: i for i, e in enumerate(EDITS)}
ROUTES = ("np", "g")  # the NP-seeded and the guided provenance of a pool row
EDIT_SCORES = tuple(f"{s}_{r}" for r in ROUTES for s in ("edit_prec", "site_prec"))  # larger: more plausible


def _hash(values: list[int] | tuple[int, ...]) -> int:
    return int.from_bytes(hashlib.blake2b(np.asarray(values, dtype="<i8").tobytes(), digest_size=8).digest(), "little",
                          signed=True)


def atom_environments(mol: Chem.Mol, radius: int = max(RADII)) -> np.ndarray:
    """(radius + 1, atoms) int64: each heavy atom's Weisfeiler-Lehman hash at radius 0..`radius`, from its
    element, aromaticity, hydrogens, degree, ring membership and charge, and its bonds' orders. Atom-map
    numbers and stereochemistry are not read."""
    n = mol.GetNumAtoms()
    env = np.zeros((radius + 1, n), np.int64)
    for a in mol.GetAtoms():
        env[0, a.GetIdx()] = _hash((a.GetAtomicNum(), a.GetIsAromatic(), a.GetTotalNumHs(), a.GetDegree(),
                                    a.IsInRing(), a.GetFormalCharge()))
    bonds = [[(int(b.GetBondTypeAsDouble() * 2), b.GetOtherAtomIdx(a.GetIdx())) for b in a.GetBonds()]
             for a in mol.GetAtoms()]
    for r in range(1, radius + 1):
        for i in range(n):
            neighbors = sorted((o, int(env[r - 1, j])) for o, j in bonds[i])
            env[r, i] = _hash([env[r - 1, i], *(x for pair in neighbors for x in pair)])
    return env


def _mapped(mol: Chem.Mol) -> Chem.Mol:
    """A copy of `mol` whose atom i carries atom-map number i + 1."""
    out = Chem.Mol(mol)
    for a in out.GetAtoms():
        a.SetAtomMapNum(a.GetIdx() + 1)
    return out


def _unmapped(smiles: str) -> tuple[str, Chem.Mol] | None:
    """(canonical SMILES without atom maps, the parsed mapped molecule) of a product of a mapped seed."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    plain = Chem.Mol(mol)
    for a in plain.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(plain, isomericSmiles=False), mol


def _changed_atoms(seed: Chem.Mol, product: Chem.Mol) -> tuple[list[int], list[int], list[int]]:
    """Seed atom indices (from the atom maps of `product`, made from `_mapped(seed)`) that lost a neighbour,
    that gained a new (unmapped) atom, and that are on a bond whose order changed."""
    present = {a.GetAtomMapNum() - 1: a for a in product.GetAtoms() if a.GetAtomMapNum()}
    lost = sorted(i for i in present if any(nb.GetIdx() not in present for nb in seed.GetAtomWithIdx(i).GetNeighbors()))
    gained = sorted(i for i, a in present.items() if any(not nb.GetAtomMapNum() for nb in a.GetNeighbors()))
    changed = []
    for b in seed.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in present and j in present:
            pb = product.GetBondBetweenAtoms(present[i].GetIdx(), present[j].GetIdx())
            if pb is not None and pb.GetBondType() != b.GetBondType() and not b.GetIsAromatic():
                changed += [i, j]
    # Sanitization can aromatize a ring after one redox bond edit, changing several bond labels.
    # Its two reaction atoms still carry the actual hydrogen change; recover the edited bond there.
    hydrogen_changed = sorted(i for i, atom in present.items()
                              if seed.GetAtomWithIdx(i).GetTotalNumHs() != atom.GetTotalNumHs())
    return lost, gained, hydrogen_changed if len(hydrogen_changed) == 2 else sorted(set(changed))


def _site_envs(edit: Edit, seed_env: np.ndarray, lost: list[int], gained: list[int], changed: list[int],
               stripped_env: np.ndarray | None, to_host: int | None) -> list[tuple[int, ...]] | None:
    """Per radius, the environments of the edit's site (see the module docstring); None if not identified."""
    if edit.kind == "attach" and len(gained) == 1:
        return [(seed_env[r, gained[0]],) for r in RADII]
    if edit.kind == "detach" and len(lost) == 1:
        return [(seed_env[r, lost[0]],) for r in RADII]
    if edit.kind == "redox" and len(changed) == 2:
        return [tuple(sorted(seed_env[r, changed])) for r in RADII]
    if edit.kind == "move" and len(lost) == 1 and stripped_env is not None and to_host is not None:
        return [(seed_env[r, lost[0]], stripped_env[r, to_host]) for r in RADII]
    return None


def site_products(seed_smiles: str, edit: Edit) -> dict[str, tuple[int, ...]]:
    """The products of `edit` on the seed (canonical SMILES, as `casmi.generate.edits.apply_edit` gives them),
    each with its site keys, one per radius in `RADII` (`site_key`). A product made at several sites keeps the
    smallest keys; one whose site is not identified is left out."""
    seed = Chem.MolFromSmiles(flat_smiles(seed_smiles) or "")
    if seed is None or not seed.GetNumAtoms():
        return {}
    own = Chem.MolToSmiles(seed, isomericSmiles=False)
    env = atom_environments(seed)
    mapped = _mapped(seed)
    # (product SMILES, the stripped intermediate of a move and the new host's index in it)
    made: Iterator[tuple[str, Chem.Mol | None]]
    if edit.kind == "attach":
        made = ((s, None) for s in attach(mapped, _GROUP[edit.target]))
    elif edit.kind == "detach":
        made = ((s, None) for s, _ in detach(mapped, _GROUP[edit.target]))
    elif edit.kind == "move":
        def moved() -> Iterator[tuple[str, Chem.Mol]]:
            group = _GROUP[edit.target]
            for s, _ in detach(mapped, group):
                stripped = Chem.MolFromSmiles(s)
                if stripped is not None:
                    yield from ((p, stripped) for p in attach(stripped, group))
        made = moved()
    else:
        made = ((s, None) for s in redox(mapped, edit.target))
    out: dict[str, tuple[int, ...]] = {}
    for smiles, stripped in made:
        parsed = _unmapped(smiles)
        if parsed is None or parsed[0] == own:
            continue
        product_smiles, product = parsed
        lost, gained, changed = _changed_atoms(seed, product)
        stripped_env = to_host = None
        if stripped is not None:
            # The new host: the stripped molecule's atom bonded to the new (unmapped) group atoms.
            at = {a.GetAtomMapNum(): a.GetIdx() for a in stripped.GetAtoms()}
            hosts = [at[a.GetAtomMapNum()] for a in product.GetAtoms()
                     if a.GetAtomMapNum() and any(not nb.GetAtomMapNum() for nb in a.GetNeighbors())]
            if len(hosts) == 1:
                stripped_env, to_host = atom_environments(stripped), hosts[0]
        envs = _site_envs(edit, env, lost, gained, changed, stripped_env, to_host)
        if envs is None:
            continue
        keys = tuple(site_key(edit, r, e) for r, e in zip(RADII, envs, strict=True))
        out[product_smiles] = min(out.get(product_smiles, keys), keys)
    return out


def site_key(edit: Edit, radius: int, envs: tuple[int, ...]) -> int:
    """The cell of an edit at a site described by `envs` at `radius`."""
    return _hash([EDIT_INDEX[edit.name], radius, *envs])


def flat_smiles(smiles: str | None) -> str | None:
    """Canonical SMILES without stereochemistry: the identity products and corpus structures are compared by."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def _flat_chunk(smiles: list[str | None]) -> list[str | None]:
    RDLogger.DisableLog("rdApp.*")
    return [flat_smiles(s) for s in smiles]


def _route_chunk(tasks: list[tuple[str, str]]) -> list[tuple[str, int, str, int, int]]:
    """(seed SMILES, edit index, product flat SMILES, key at radius 1, at radius 2) of every product of each
    (seed SMILES, edit name) task."""
    RDLogger.DisableLog("rdApp.*")
    rows = []
    for seed, name in tasks:
        try:
            products = site_products(seed, EDITS[EDIT_INDEX[name]])
        except (RuntimeError, ValueError):  # RDKit rejects a few seeds' edits, as `casmi.generate.pipeline` counts
            continue
        for p, keys in products.items():
            rows.append((seed, EDIT_INDEX[name], flat_smiles(p), *keys))
    return rows


def _iter_chunks(fn, items: list, workers: int, chunk: int, initializer=None, initargs=()):
    """Bounded work and result buffering, including when one chemical task is unusually expensive."""
    parts = (items[i:i + chunk] for i in range(0, len(items), chunk))
    if workers <= 1:
        if initializer is not None:
            initializer(*initargs)
        yield from (fn(p) for p in parts)
        return
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"),
                             initializer=initializer, initargs=initargs) as ex:
        pending = deque()
        for _ in range(2 * workers):
            if (part := next(parts, None)) is not None:
                pending.append(ex.submit(fn, part))
        while pending:
            yield pending.popleft().result()
            if (part := next(parts, None)) is not None:
                pending.append(ex.submit(fn, part))


def _map_chunks(fn, items: list, workers: int, chunk: int) -> list:
    return [r for out in _iter_chunks(fn, items, workers, chunk) for r in out]


def route_sites(tasks: pl.DataFrame, workers: int = 1, chunk: int = 64) -> pl.DataFrame:
    """(seed_smiles, edit, product, key1, key2) of every product of the tasks (seed_smiles, edit_name)."""
    rows = _map_chunks(_route_chunk, list(tasks.select("seed_smiles", "edit_name").unique().iter_rows()), workers, chunk)
    return pl.DataFrame(rows, schema={"seed_smiles": pl.String, "edit": pl.Int32, "product": pl.String,
                                      "key1": pl.Int64, "key2": pl.Int64}, orient="row")


@dataclass
class EditPrior:
    """Products and real products per cell (`level` 0: the edit, keyed by its index; 1, 2: the radius-1 and
    radius-2 site), and the counted real routes and sampled seeds (flat SMILES), for leaving a route out."""

    cells: pl.DataFrame  # level, key, real, gen
    real_routes: pl.DataFrame  # seed, edit, product
    seeds: pl.DataFrame  # seed

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for name in ("cells", "real_routes", "seeds"):
            getattr(self, name).write_parquet(path / f"{name}.parquet")

    @classmethod
    def load(cls, path: Path) -> EditPrior:
        return cls(*(pl.read_parquet(path / f"{name}.parquet") for name in ("cells", "real_routes", "seeds")))


_MEMBERS: set[str] = set()


def _init_members(members: list[str]) -> None:
    global _MEMBERS
    RDLogger.DisableLog("rdApp.*")
    _MEMBERS = set(members)


def _count_chunk(seeds: list[str]):
    cells = Counter()
    real_routes = []
    for seed in seeds:
        for edit, definition in enumerate(EDITS):
            try:
                products = site_products(seed, definition)
            except (RuntimeError, ValueError):
                continue
            for product, keys in products.items():
                real = int(product in _MEMBERS)
                for level, key in enumerate((edit, *keys)):
                    cells[(level, key, "gen")] += 1
                    cells[(level, key, "real")] += real
                if real:
                    real_routes.append((seed, edit, product))
    return cells, real_routes


def count_edits(seeds: list[str], members: list[str], workers: int = 1) -> EditPrior:
    """Stream sufficient statistics over all edits; never retain the enormous generated route table.

    Count once per stereo-free (seed, edit, product). The same canonical seed representation is used
    for route scoring, so self-contribution subtraction removes precisely the counted route.
    """
    seed_flat = sorted(set(_map_chunks(_flat_chunk, seeds, workers, 4096)) - {None})
    members = sorted(set(members) - {None})
    cells, real = Counter(), []
    started = time.perf_counter()
    done = 0
    for counts, routes in _iter_chunks(_count_chunk, seed_flat, workers, 16, _init_members, (members,)):
        cells.update(counts)
        real.extend(routes)
        done = min(done + 16, len(seed_flat))
        if done % 512 == 0 or done == len(seed_flat):
            print(f"edit prior: {done}/{len(seed_flat)} seeds, {len(cells) // 2} cells; "
                  f"{time.perf_counter() - started:.0f} s", flush=True)
    keys = sorted({(level, key) for level, key, _ in cells})
    frame = pl.DataFrame([(level, key, cells[level, key, "real"], cells[level, key, "gen"])
                          for level, key in keys],
                         schema={"level": pl.Int8, "key": pl.Int64, "real": pl.Int64, "gen": pl.Int64}, orient="row")
    real_frame = pl.DataFrame(real, schema={"seed": pl.String, "edit": pl.Int32, "product": pl.String}, orient="row").unique()
    return EditPrior(frame, real_frame.sort("seed", "edit", "product"),
                     pl.DataFrame({"seed": seed_flat}, schema={"seed": pl.String}))


def _requested_chunk(tasks: list[tuple[str, str, list[str]]]):
    """Regenerate a task once, returning only requested products rather than all of its rivals."""
    RDLogger.DisableLog("rdApp.*")
    rows = []
    for seed, name, requested in tasks:
        try:
            products = site_products(seed, EDITS[EDIT_INDEX[name]])
        except (RuntimeError, ValueError, KeyError):
            continue
        for product in requested:
            if product in products:
                rows.append((seed, EDIT_INDEX[name], product, *products[product]))
    return rows


def edit_scores(routes: pl.DataFrame, prior: EditPrior, workers: int = 1) -> pl.DataFrame:
    """`edit_prec` and `site_prec` of each route (seed_smiles, edit_name, smiles: the product), in its order;
    null where the route does not regenerate the product."""
    routes = routes.with_row_index("_row")
    flat = pl.DataFrame({"smiles": (s := routes["smiles"].drop_nulls().unique()).to_list()}, schema={"smiles": pl.String}).with_columns(
        product=pl.Series(_map_chunks(_flat_chunk, s.to_list(), workers, 4096), dtype=pl.String))
    seed_flat = pl.DataFrame({"seed_smiles": (s := routes["seed_smiles"].drop_nulls().unique()).to_list()}, schema={"seed_smiles": pl.String}).with_columns(
        seed=pl.Series(_map_chunks(_flat_chunk, s.to_list(), workers, 4096), dtype=pl.String))
    tasks = (routes.join(flat, on="smiles", how="left").join(seed_flat, on="seed_smiles", how="left")
             .drop_nulls(["seed", "edit_name", "product"])
             .group_by("seed", "edit_name").agg(pl.col("product").unique()))
    sites = pl.DataFrame(_map_chunks(_requested_chunk, list(tasks.iter_rows()), workers, 64),
                         schema={"seed": pl.String, "edit": pl.Int32, "product": pl.String,
                                 "key1": pl.Int64, "key2": pl.Int64}, orient="row")
    r = (routes.join(flat, on="smiles", how="left").join(seed_flat, on="seed_smiles", how="left")
         .with_columns(edit=pl.col("edit_name").replace_strict(EDIT_INDEX, default=None, return_dtype=pl.Int32))
         .join(sites, on=["seed", "edit", "product"], how="left")
         .with_columns(key0=pl.col("edit").cast(pl.Int64)))
    # The route's own contribution, when it was counted: one product, and one real one if it is a corpus member.
    sampled = pl.col("seed").is_in(prior.seeds["seed"].implode()) & pl.col("key1").is_not_null()
    r = r.join(prior.real_routes.with_columns(own_real=pl.lit(1, pl.Int32)), on=["seed", "edit", "product"], how="left")
    r = r.with_columns(own_gen=sampled.cast(pl.Int32), own_real=pl.col("own_real").fill_null(0))
    p = None
    for level in (0, 1, 2):
        c = prior.cells.filter(pl.col("level") == level).select(pl.col("key").alias(f"key{level}"),
                                                                 pl.col("real").alias("_r"), pl.col("gen").alias("_g"))
        r = r.join(c, on=f"key{level}", how="left")
        real = (pl.col("_r").fill_null(0) - pl.col("own_real")).cast(pl.Float64)
        gen = (pl.col("_g").fill_null(0) - pl.col("own_gen")).clip(lower_bound=0).cast(pl.Float64)
        p = (real + 0.5) / (gen + 1.0) if p is None else (real + PRIOR_WEIGHT * p) / (gen + PRIOR_WEIGHT)
        if level == 0:
            r = r.with_columns(_p0=p)
            p = pl.col("_p0")
        else:
            r = r.with_columns(p.alias(f"_p{level}"))
            p = pl.col(f"_p{level}")
        r = r.drop("_r", "_g")
    known_site = pl.col("key1").is_not_null()
    r = r.with_columns(edit_prec=pl.when(known_site).then(pl.col("_p0").log()),
                       site_prec=pl.when(known_site).then(pl.col("_p2").log()))
    return r.sort("_row").select("edit_prec", "site_prec")


def pool_routes(pool: pl.DataFrame, generated: pl.DataFrame | None, guided: pl.DataFrame | None,
                seed_smiles: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Per route (`ROUTES`), (qid, ik14, seed_smiles, edit_name, smiles) of the candidates `pool` (qid, ik14)
    by the provenance the pool keeps: the NP-seeded route from the best-studied seed (as
    `casmi.eval.pool.generated_structures` picks it, from `casmi.generate.pipeline.generate`'s table) and the
    guided route (`casmi.generate.guided`'s table, one row per product). `seed_smiles` is (seed_ik14,
    seed_smiles)."""
    keys = pool.select("qid", "ik14")
    out = {}
    if generated is not None:
        retained = generated.join(keys, on=["qid", "ik14"], how="semi")
        if "edit_name" in pool.columns:
            # The merged pool keeps the selected edit but not the seed identity. Recomputing its
            # unstable equal-popularity sort can choose another edit; honor the recorded edit.
            provenance = [c for c in ("edit_name", "seed_organisms", "seed_literature", "seed_np_likeness")
                          if c in pool.columns and c in generated.columns]
            retained = retained.join(pool.select("qid", "ik14", *(pl.col(c).alias(f"_retained_{c}") for c in provenance)),
                                     on=["qid", "ik14"]).filter(
                                         pl.all_horizontal(pl.col(c).eq_missing(pl.col(f"_retained_{c}")) for c in provenance))
        out["np"] = (retained
                     .sort(["seed_organisms", "seed_literature", "seed_ik14", "edit_name", "smiles"],
                           descending=[True, True, False, False, False])
                     .group_by("qid", "ik14", maintain_order=True)
                     .agg(pl.col("seed_ik14").first(), pl.col("edit_name").first(), pl.col("smiles").first()))
    if guided is not None:
        out["g"] = guided.join(keys, on=["qid", "ik14"], how="semi").select("qid", "ik14", "seed_ik14", "edit_name", "smiles")
    return {k: v.join(seed_smiles, on="seed_ik14", how="left") for k, v in out.items()}


def pool_scores(pool: pl.DataFrame, routes: dict[str, pl.DataFrame], prior: EditPrior, workers: int = 1) -> pl.DataFrame:
    """(qid, ik14, `EDIT_SCORES`) of the candidates `pool` (qid, ik14), in its order (`pool_routes`)."""
    out = pool.select("qid", "ik14")
    for name in ROUTES:
        cols = [f"edit_prec_{name}", f"site_prec_{name}"]
        if name not in routes:
            out = out.with_columns(pl.lit(None, pl.Float64).alias(c) for c in cols)
            continue
        r = routes[name]
        s = edit_scores(r, prior, workers).rename(dict(zip(("edit_prec", "site_prec"), cols, strict=True)))
        assert s.height == r.height, "one score row is required for each retained route"
        out = out.join(r.select("qid", "ik14").hstack(s), on=["qid", "ik14"], how="left",
                       maintain_order="left")
    return out


def _identity_composition_chunk(smiles: list[str]) -> list[str | None]:
    """Heavy-element composition: invariant to tautomerism, protonation, isotopes and metal disconnection.

    An exact heavy graph is too restrictive: InChI disconnects metal bonds, so a covalent salt and
    the disconnected ions can share a metric key despite different heavy-atom connectivity.
    """
    RDLogger.DisableLog("rdApp.*")
    out = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append(None)
            continue
        counts = Counter(atom.GetAtomicNum() for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1)
        out.append(",".join(f"{number}:{count}" for number, count in sorted(counts.items())))
    return out


def corpus(structures: Path, exclude: set[str], queries: Path | None = None, workers: int = 1) -> pl.DataFrame:
    """(ik14, smiles) of the COCONUT/LOTUS structures, without the InChIKey first blocks `exclude`."""
    member = pl.col("in_coconut").fill_null(False) | pl.col("in_lotus").fill_null(False)
    nat = (pl.scan_parquet(structures).filter(member).select("ik14", "smiles", "formula")
            .filter(~pl.col("ik14").is_in(pl.Series(sorted(exclude), dtype=pl.String).implode()))
            .unique("ik14", keep="first").sort("ik14").collect())
    if queries is not None:
        from casmi.eval.candidates import metric_keys
        q = pl.read_parquet(queries, columns=["key", "smiles"])
        # Hydrogen counts, isotopes, and even heavy connectivity (metal disconnection) can differ
        # between records with the same metric key. Prune only by heavy-element composition.
        all_smiles = pl.concat([nat["smiles"], q["smiles"]]).drop_nulls().unique()
        hashes = pl.DataFrame({"smiles": all_smiles,
                               "_composition": _map_chunks(_identity_composition_chunk, all_smiles.to_list(), workers, 4096)})
        truth_compositions = q.join(hashes, on="smiles")["_composition"].drop_nulls().unique()
        possible = nat.join(hashes, on="smiles").filter(pl.col("_composition").is_in(truth_compositions.implode()))
        keys = metric_keys(possible["smiles"].unique().to_list(), workers)
        joined = possible.join(keys, on="smiles")
        failed = joined.filter(pl.col("key").is_null()).height
        # An unverifiable identity is not safe to retain as a prior member in a held-out experiment.
        remove = joined.filter(pl.col("key").is_null() | pl.col("key").is_in(q["key"].drop_nulls().unique().implode()))
        print(f"metric leave-out: {possible.height} heavy-composition-matched NP records, {keys.height} SMILES checked; "
              f"{failed} records with nullable metric key conservatively excluded; "
              f"{remove.height - failed} further truth records excluded", flush=True)
        nat = nat.join(remove.select("ik14"), on="ik14", how="anti")
    return nat.select("ik14", "smiles")


def eval_truth_keys(queries: Path, structures: Path) -> set[str]:
    """Every standard InChIKey first block of the eval truths: their records' and their SMILES'."""
    q = pl.read_parquet(queries, columns=["key", "smiles"])
    records = pl.read_parquet(structures, columns=["key", "train_ik14s"]).join(q.select("key"), on="key", how="semi")
    keys = set(records.explode("train_ik14s")["train_ik14s"].drop_nulls().to_list())
    for s in q["smiles"].to_list():
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is not None and (key := Chem.MolToInchiKey(mol)):
            keys.add(key[:14])
    return keys


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="count edit products over a sample of natural-product seeds")
    b.add_argument("--structures", type=Path, default=ROOT / "data/db/structures.parquet")
    b.add_argument("--exclude", type=Path, default=None, help="a queries table whose truths are left out (the eval)")
    b.add_argument("--corpus-structures", type=Path, default=ROOT / "data/corpus/structures.parquet")
    b.add_argument("--seeds", type=int, default=30000, help="natural-product seeds sampled")
    b.add_argument("--out", type=Path, default=ROOT / "data/models/editprior")
    s = sub.add_parser("score", help="a stage-2 score table for a pool's (or shortlist's) generated candidates")
    s.add_argument("--prior", type=Path, default=ROOT / "data/models/editprior")
    s.add_argument("--candidates", type=Path, required=True, help="(qid, ik14) of the candidates to score")
    s.add_argument("--pool", type=Path, default=None, help="merged pool for its retained NP edit provenance")
    s.add_argument("--generated", type=Path, default=None, help="`casmi.generate.pipeline` products")
    s.add_argument("--guided", type=Path, default=None, help="`casmi.generate.guided` products")
    s.add_argument("--structures", type=Path, default=ROOT / "data/db/structures.parquet")
    s.add_argument("--out", type=Path, required=True)
    for p in (b, s):
        p.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.perf_counter()
    if args.cmd == "build":
        exclude = eval_truth_keys(args.exclude, args.corpus_structures) if args.exclude else set()
        nat = corpus(args.structures, exclude, args.exclude, args.workers)
        members = sorted(set(_map_chunks(_flat_chunk, nat["smiles"].to_list(), args.workers, 4096)) - {None})
        sample = np.random.default_rng(0).choice(members, size=min(args.seeds, len(members)), replace=False).tolist()
        args.out.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"seed": sample}).write_parquet(args.out / "sampled_seeds.parquet")
        prior = count_edits(sample, members, args.workers)
        prior.save(args.out)
        e = prior.cells.filter(pl.col("level") == 0)
        print(f"{nat.height} natural products ({len(exclude)} keys left out), {prior.seeds.height} seeds; "
              f"{e['gen'].sum()} products, {e['real'].sum()} real; "
              f"{prior.cells.filter(pl.col('level') == 1).height} radius-1 and "
              f"{prior.cells.filter(pl.col('level') == 2).height} radius-2 cells; {time.perf_counter() - t0:.0f} s", flush=True)
    else:
        if args.generated is None and args.guided is None:
            ap.error("score requires --generated or --guided provenance")
        cands = pl.read_parquet(args.candidates, columns=["qid", "ik14"])
        if args.pool:
            retained = (pl.scan_parquet(args.pool).select("qid", "ik14", "edit_name", "seed_organisms", "seed_literature", "seed_np_likeness")
                        .join(cands.lazy().select("qid", "ik14"), on=["qid", "ik14"], how="semi").collect())
            cands = cands.join(retained, on=["qid", "ik14"], how="left", maintain_order="left")
        gen = (pl.scan_parquet(args.generated).join(cands.lazy().select("qid", "ik14"), on=["qid", "ik14"], how="semi").collect()
               if args.generated else None)
        gd = (pl.scan_parquet(args.guided).join(cands.lazy().select("qid", "ik14"), on=["qid", "ik14"], how="semi").collect()
              if args.guided else None)
        seed_keys = pl.concat([t.select("seed_ik14") for t in (gen, gd) if t is not None]).unique()
        seeds = (pl.scan_parquet(args.structures).select("ik14", "smiles").join(
            seed_keys.lazy().rename({"seed_ik14": "ik14"}), on="ik14", how="semi").unique("ik14", keep="first")
                 .collect().rename({"ik14": "seed_ik14", "smiles": "seed_smiles"}))
        routes = pool_routes(cands, gen, gd, seeds)
        out = pool_scores(cands, routes, EditPrior.load(args.prior), args.workers)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(args.out)
        print(f"{out.height} candidates; non-null: " + ", ".join(f"{c} {out[c].is_not_null().sum()}" for c in EDIT_SCORES)
              + f"; {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
