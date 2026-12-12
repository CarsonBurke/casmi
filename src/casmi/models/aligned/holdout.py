"""The writer's standing hold-outs: structures no path the writer trains on may see, and its read on them.

    python -m casmi.aligned.holdout build [--column hold_z] [--out data/aligned/holdouts/novel_z.parquet]  # CPU, once
    python -m casmi.aligned.holdout read RUN [CONTROL ...] [--holdout FILE]  # CPU: reach and bucket tables, paired

A hold-out is one parquet file (`HOLDOUTS`, registered in docs/data.md). Each row is a 14-letter key of one kind:
  structure      a held-out structure by its metric key, with its corpus `mol_id`, `cell` ("z": no database or
                 training structure carries one of its half-cores; "z_mate": another structure of the population
                 does, held so that no series member of a "z" structure trains), `np_like` (RDKit NP-likeness > 0),
                 `lib`, `absent` (the isomer store holds no identity of it: what the read population needs),
                 `db_skel` (store rows of its formula and heavy-atom skeleton under another key: a drawing or
                 hydrogen-shift isomer of it, or for a chain, a double-bond position isomer), `acyclic`, and
                 what training keeps near it under the hold-out: `nn_train` (the largest Morgan Tanimoto to a
                 training molecule), `train_skel` (a training molecule has its heavy-atom skeleton under another
                 hydrogen count: a reduced or unsaturated relative) and `series_train` (either, at `SERIES_NN`: a
                 series member trains though the half-core rule saw none); `nn_prior` is novel-eval's
  twin           the metric key of another pack molecule that is a held-out structure (`of`) in all but its key,
                 held out like one (spectra, molecule, prior rows) but never read: `why` "skeleton" (its formula
                 and heavy-atom skeleton: the same compound drawn as another tautomer, which no InChI option
                 merges, e.g. a quinone methide of a methylphenol; or a chain's double-bond isomer) or "spectrum"
                 (a training spectrum that is one of the structure's measured spectra again: `SPECTRAL_TWIN`)
  prior_variant  the key of a prior row (as the pack's `prior_key.npy`: the InChIKey14 of a usable corpus row of
                 `data/denovo/corpus`, the metric key of a catalogued truth appended to it) of a held-out
                 structure's or twin's formula and skeleton (`of`): never drawn
  synth_near     the key of a prior row near a held-out structure or twin (`sim`): above min(`SYNTH_NEAR`, the
                 structure's `nn_train`) for a structure, so no synthesised spectrum is nearer to it than training
                 is, and above `SYNTH_NEAR` for a twin. fwd-v2, which synthesised `data/aligned/synth2`, trained
                 on the held-out structures' measured spectra and transfers most to near structures, so those
                 rows' synthesised spectra are withheld; the structure itself stays a formula-only row (it is a
                 database row; what it carries of the held-out spectra is only in its simulated spectra)

What honours it: `casmi.aligned.pack.WriterPack(path, holdout)`. A held-out structure's or twin's spectra lose the
training role (so neither `Batches` nor `Lists` draws them as queries, and `Templates` never lends their peaks to a
synthesised spectrum), its molecule is not `train` and its S1 query is not read for selection, a prior row of a
structure, twin or prior_variant key is never drawn (formula-only, synthesised, a list's truth or rival), and a
synth_near row has no synthesised spectra. The prior rows are matched by the pack's `prior_key.npy`, so a pack needs
its formula index. The trainer takes it as the recipe's `holdout` and records the file's digest in every state.

A relaxed hold-out (`relax`) is another's with some synth_near rows removed, beside a record of the parent's digest:
the test of whether synthesised spectra of a structure's neighbours carry its series. A state trained under the
parent saw less than the relaxed file allows, so a run under the relaxed file may branch from it (`relaxes`).

The read (`queries`, `read`): a structure (not a twin) with `absent`, a spelling and a pack spectrum is a query of
`cls` "R": its pack spectra of its most frequent domain, in pack order, the first `MAX_SPECTRA`. Its `pool`: z_np and
z_other (cell z by `np_like`; the headline), z_series (cell z with `series_train`) and z_mate (series-present
controls both). `casmi.aligned.reach --set holdout` writes structures for it under its formula; `casmi.aligned.score
cands|run --lists holdout` scores the truth against every identity the isomer store holds of its formula (its whole
bucket; the truth is inserted, since the store lacks it; every row spelled from one drawing,
`casmi.chem.canonical_drawing`). `read` joins both per query for each run and differences runs query by query: a
control trained on these structures' spectra (one without the hold-out) shows what having trained on the very
spectra read is worth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange, set_num_threads

from casmi import usage
from casmi.aligned.pack import PRIOR, ROLE_TRAIN, STRUCTURES, key_ids

ROOT = Path(__file__).resolve().parents[4]
HOLDOUTS = ROOT / "data/aligned/holdouts"
NOVEL_Z = HOLDOUTS / "novel_z.parquet"
CELLS = ROOT / "data/tmp/aligned_20261116/agents/novel-eval/cells"  # novel-eval's cell R (`cells.py`, `lookups.py`)
ANCHOR_FP = ROOT / "data/e2s/isomers/anchors/fp.npy"  # Morgan r2/2048 of every corpus molecule, by mol_id
SYNTH_NEAR = 0.6
SERIES_NN = 0.9  # nn_train at or above it: a training molecule is a series member (homologue, isomer) of the structure
SPECTRAL_TWIN = {"cosine": 0.99, "precursor_da": 0.01, "peak_da": 0.01}  # and the same peak count
KINDS = ("structure", "twin", "prior_variant", "synth_near")
POOLS = ("z_np", "z_other", "z_series", "z_mate")
MAX_SPECTRA = 9  # `WriterConfig.spectra`: a read takes a query's first that many
SCHEMA = {"key": pl.String, "kind": pl.String, "mol_id": pl.Int64, "cell": pl.String, "np_like": pl.Boolean,
          "lib": pl.String, "absent": pl.Boolean, "db_skel": pl.Int64, "acyclic": pl.Boolean, "nn_train": pl.Float64,
          "train_skel": pl.Boolean, "series_train": pl.Boolean, "nn_prior": pl.Float64, "of": pl.String,
          "why": pl.String, "sim": pl.Float64}


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Holdout:
    """A hold-out file's keys as `casmi.aligned.pack.key_ids`: `structures` (the metric keys of the pack molecules
    held out of training: the structures and their twins), `prior` (prior rows never drawn: those keys and the
    prior variants), `synth` (prior rows without synthesised spectra: those and the near rows), and the table."""

    table: pl.DataFrame
    structures: np.ndarray
    prior: np.ndarray
    synth: np.ndarray
    digest: str

    @classmethod
    def read(cls, path: Path) -> Holdout:
        t = pl.read_parquet(path)
        assert set(t["kind"].unique()) <= set(KINDS), "a hold-out row of an unknown kind"
        ids = {k: key_ids(t.filter(kind=k)["key"]) for k in KINDS}
        structures = np.union1d(ids["structure"], ids["twin"])
        prior = np.union1d(structures, ids["prior_variant"])
        return cls(t, structures, prior, np.union1d(prior, ids["synth_near"]), digest(path))


def sidecar(path: Path) -> Path:
    """A relaxed hold-out's record of what it relaxes (`relax`)."""
    return Path(path).with_suffix(".relaxes.json")


def relax(parent: Path, out: Path, restore: list[str], why: str, synth: Path) -> dict:
    """The hold-out `parent` with the synth_near rows of keys `restore` removed, written to `out` with its record
    (`sidecar`: the parent's digest and path, what was restored and why, and the synthesised store `synth` whose
    spectra of those rows the relaxation is for). Under it those prior rows have synthesised spectra again and
    everything else is held as under `parent`: no structure, twin or prior variant moves, so a state trained under
    `parent` saw nothing `out` holds (`relaxes`). Each restored key must be a synth_near key of `parent` and no key it
    holds otherwise (a structure's, twin's or variant's row stays held whatever its nearness).

    A store's spectra of a near row are only as clean as the model that wrote them: one trained with the held
    structures in view (fwd-v2 for the stores before v3) carries them into the row. So the record binds the one
    store whose rows were rewritten by a model trained under `parent`, and `bound_store` refuses any other."""
    h = Holdout.read(parent)
    restore = sorted(set(restore))
    near = set(h.table.filter(kind="synth_near")["key"].to_list())
    held = set(h.table.filter(pl.col("kind") != "synth_near")["key"].to_list())
    assert set(restore) <= near, "a restored key that is not one of the parent's synth_near rows"
    assert not set(restore) & held, "a restored key the parent holds as a structure, twin or prior variant"
    t = h.table.filter(~((pl.col("kind") == "synth_near") & pl.col("key").is_in(pl.Series(restore, dtype=pl.String).implode())))
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write_parquet(out)
    record = {"relaxes": h.digest, "parent": str(Path(parent).resolve()), "restored": len(restore), "why": why,
              "synth": str(Path(synth).resolve()), "sha256": digest(out)}
    sidecar(out).write_text(json.dumps(record, indent=1) + "\n")
    return record


def bound_store(holdout: Path | None, synth: Path | None) -> None:
    """Raise if `holdout` is a relaxation (`relax`) and `synth` is not the store its record binds: under any other
    store the restored rows would be drawn with spectra a model wrote with the held structures in view."""
    if holdout is None or not sidecar(holdout).exists():
        return
    bound = json.loads(sidecar(holdout).read_text())["synth"]
    if synth is None or str(Path(synth).resolve()) != bound:
        raise ValueError(f"hold-out {holdout} relaxes its parent for the synthesised store {bound} only, not {synth}")


def relaxes(child: Path, parent_sha: str) -> bool:
    """Whether hold-out `child` is `relax` of the hold-out of digest `parent_sha`: its record names that digest, the
    record's parent file still has it, and the two tables differ only by synth_near rows the child lacks. A state
    trained under the parent may then start a run under the child (`casmi.aligned.wtrain.starting_states`); never
    the reverse, nor a resume (a run's own states are of one file)."""
    path = sidecar(child)
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    if record["relaxes"] != parent_sha or record["sha256"] != digest(child) or digest(record["parent"]) != parent_sha:
        return False
    parent, kid = pl.read_parquet(record["parent"]), pl.read_parquet(child)
    if parent.schema != kid.schema:
        return False
    rows = set(parent.hash_rows().to_list())
    kept = kid.hash_rows().to_list()
    gone = parent.filter(~parent.hash_rows().is_in(pl.Series(kept, dtype=pl.UInt64).implode()))
    return set(kept) <= rows and len(kept) == len(set(kept)) and (gone["kind"] == "synth_near").all() \
        and parent.height - gone.height == kid.height


@njit(cache=True)
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True, parallel=True)
def _nearest(rows: np.ndarray, held: np.ndarray, floors: np.ndarray) -> np.ndarray:
    W = rows.shape[1]
    hb = np.zeros(len(held), np.int64)
    for k in range(len(held)):
        for w in range(W):
            hb[k] += _popcount(held[k, w])
    out = np.zeros(len(rows))
    for i in prange(len(rows)):
        nr = 0
        for w in range(W):
            nr += _popcount(rows[i, w])
        best = 0.0
        for k in range(len(held)):
            bound = max(best, floors[k])  # a pair matters only above its floor and the best so far
            lo, hi = min(nr, hb[k]), max(nr, hb[k])
            if hi == 0 or lo <= bound * hi:  # the bit counts alone bound its Tanimoto at or below that
                continue
            inter = 0
            for w in range(W):
                inter += _popcount(rows[i, w] & held[k, w])
            union = nr + hb[k] - inter
            if inter > bound * union:
                best = inter / union
        out[i] = best
    return out


def nearest_of(rows: np.ndarray, held: np.ndarray, floor: float | np.ndarray) -> np.ndarray:
    """Per fingerprint of `rows` (N, W u64), its largest Tanimoto to any of `held` (H, W) above that one's floor
    (`floor`: one for all, or one each), or 0 where none is above its floor."""
    floors = np.broadcast_to(np.asarray(floor, np.float64), (len(held),)).copy()
    return _nearest(np.ascontiguousarray(rows, np.uint64), np.ascontiguousarray(held, np.uint64), floors)


@njit(cache=True)
def _cosine(off: np.ndarray, mz: np.ndarray, w: np.ndarray, a: int, b: int, tol: float) -> float:
    """The cosine of spectra a and b over peaks matched within `tol` Da (greedy, along m/z ascending)."""
    i, j, ie, je = off[a], off[b], off[a + 1], off[b + 1]
    na, nb = 0.0, 0.0
    for k in range(i, ie):
        na += w[k] * w[k]
    for k in range(j, je):
        nb += w[k] * w[k]
    dot = 0.0
    while i < ie and j < je:
        d = mz[i] - mz[j]
        if abs(d) <= tol:
            dot += w[i] * w[j]
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return dot / np.sqrt(na * nb) if na > 0 and nb > 0 else 0.0


@njit(cache=True, parallel=True)
def spectral_matches(held: np.ndarray, train: np.ndarray, off: np.ndarray, mz: np.ndarray, w: np.ndarray,
                     pmz: np.ndarray, window: float, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Per spectrum of `held`, its most similar spectrum of `train` (ascending precursor) with a precursor within
    `window` and as many peaks: the cosine (`_cosine`, peaks within `tol`) and the row (-1: none)."""
    tp = pmz[train]
    best, row = np.zeros(len(held)), np.full(len(held), -1, np.int64)
    for x in prange(len(held)):
        a = held[x]
        n = off[a + 1] - off[a]
        for y in range(np.searchsorted(tp, pmz[a] - window), np.searchsorted(tp, pmz[a] + window, side="right")):
            b = train[y]
            if off[b + 1] - off[b] == n:
                c = _cosine(off, mz, w, a, b, tol)
                if c > best[x]:
                    best[x], row[x] = c, b
    return best, row


def skeleton_matches(rows: pl.DataFrame, targets: pl.DataFrame, workers: int, heavy: bool = False) -> pl.DataFrame:
    """Every (row, target) pair of `rows` (smiles, formula) and `targets` (key, formula, skel) of one formula
    (`heavy`: of one count of each heavy element, hydrogens apart) and heavy-atom skeleton: `i` (the row's
    position) and `of` (the target's key), by row. Skeletons are read from the digest store
    (`casmi.structure.digests.skeletons`), computed for the formula-matched rows it lacks."""
    from casmi.chem import ELEMENT_INDEX
    from casmi.inverse.annotate import formula_counts
    from casmi.structure.digests import skeletons

    def counts(formulas: list[str]) -> np.ndarray:
        c = np.ascontiguousarray(formula_counts(formulas))
        return np.ascontiguousarray(np.delete(c, ELEMENT_INDEX["H"], axis=1)) if heavy else c

    both = np.concatenate([counts(rows["formula"].to_list()), counts(targets["formula"].to_list())])
    fid = np.unique(both.view(f"V{both.shape[1] * both.itemsize}").ravel(), return_inverse=True)[1].ravel()
    row_f, target_f = fid[:rows.height], fid[rows.height:]
    hit = np.flatnonzero(np.isin(row_f, target_f))
    skel = skeletons(rows["smiles"].gather(hit).to_list(), workers, extend=False) if len(hit) else np.zeros(0, np.uint64)
    t = pl.DataFrame({"f": target_f, "skel": targets["skel"], "of": targets["key"]})
    return (pl.DataFrame({"i": hit, "f": row_f[hit], "skel": pl.Series(skel, dtype=pl.UInt64)})
            .join(t, on=["f", "skel"], how="inner").select("i", "of").sort("i", "of"))


def structures_of(column: str) -> pl.DataFrame:
    """The hold-out's structures from novel-eval's cell R: `real_holdout.parquet`'s `column` set with the cell
    flags of `real.parquet` and the corpus's SMILES and formula."""
    hold = pl.read_parquet(CELLS / "real_holdout.parquet").filter(column).select("mol_id", "key")
    real = pl.read_parquet(CELLS / "real.parquet", columns=["mol_id", "key", "cell_z", "z_mate", "np_like", "lib", "nn_prior"])
    corpus = pl.read_parquet(STRUCTURES, columns=["mol_id", "key", "smiles", "formula"]).with_columns(pl.col("mol_id").cast(pl.UInt32))
    t = hold.join(real, on=["mol_id", "key"], how="left").join(corpus, on=["mol_id", "key"], how="left")
    assert t["smiles"].null_count() == 0 and t["cell_z"].null_count() == 0, "a hold-out structure outside cell R or the corpus"
    return t.with_columns(pl.col("mol_id").cast(pl.Int64),
                          cell=pl.when("cell_z").then(pl.lit("z")).when("z_mate").then(pl.lit("z_mate")).otherwise(pl.lit("other")))


def hold_out(s: pl.DataFrame, pack, corpus: pl.DataFrame, prior: pl.DataFrame, prior_fp: Callable[[int, int], np.ndarray],
             anchor_fp: np.ndarray, workers: int, log: Callable[[str], None] = print) -> tuple[pl.DataFrame, dict]:
    """The hold-out table of structures `s` (key, mol_id, cell, np_like, lib, smiles, formula, skel, absent,
    db_skel, acyclic, nn_prior) against the pack the writer trains on: their twins among its molecules (SMILES and
    formula from `corpus` by mol_id), what training keeps near them, the prior rows (`prior`: key, smiles, formula,
    in the pack's prior order; `prior_fp(lo, hi)` their fingerprints) of their formula and skeleton, and the rows
    near them (`anchor_fp`: fingerprints by mol_id). Returns the table and the build's counts."""
    mols = (pack.molecules.with_row_index("mol").select(pl.col("mol").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64), "key", "train")
            .join(corpus.select(pl.col("mol_id").cast(pl.Int64), "smiles", "formula"), on="mol_id", how="left", maintain_order="left"))
    assert mols["smiles"].null_count() == 0, "a pack molecule outside the corpus"
    is_held = mols["key"].is_in(s["key"].implode()).to_numpy()
    others = mols.filter(~pl.Series(is_held))
    by_skel = skeleton_matches(others, s.select("key", "formula", "skel"), workers)
    twins = [others[by_skel["i"].to_numpy()].select("mol_id", "key", of=by_skel["of"], why=pl.lit("skeleton"))]

    s_mol = np.asarray(pack.s_mol)
    off, mz, w, pmz = (np.asarray(x) for x in (pack.peak_off, pack.p_mz, pack.p_w, pack.s_pmz))
    inner = np.ones(len(mz) - 1, bool)
    inner[off[1:-1][off[1:-1] < len(mz)] - 1] = False  # consecutive peaks of one spectrum
    assert (np.diff(mz)[inner] >= 0).all(), "a spectrum's peaks are not in m/z order"
    held_spec = np.flatnonzero(is_held[s_mol])
    train = np.flatnonzero(((np.asarray(pack.s_role) & ROLE_TRAIN) > 0) & ~is_held[s_mol])
    train = train[np.argsort(pmz[train], kind="stable")]
    cos, match = spectral_matches(held_spec, train, off, mz, w, pmz, SPECTRAL_TWIN["precursor_da"], SPECTRAL_TWIN["peak_da"])
    hit = cos >= SPECTRAL_TWIN["cosine"]
    twins.append(mols[s_mol[match[hit]]].select("mol_id", "key", of=mols["key"].gather(s_mol[held_spec[hit]]), why=pl.lit("spectrum")))
    twins = pl.concat(twins).unique("key", keep="first", maintain_order=True).sort("key")
    twins = twins.join(mols.select("mol_id", "smiles", "formula"), on="mol_id", how="left", maintain_order="left")
    from casmi.structure.digests import skeletons

    twins = twins.with_columns(skel=pl.Series(skeletons(twins["smiles"].to_list(), workers, extend=False), dtype=pl.UInt64))
    log(f"twins: {by_skel['i'].n_unique()} pack molecules of a structure's formula and skeleton; {int(hit.sum())} held-out "
        f"spectra a training spectrum repeats (cosine >= {SPECTRAL_TWIN['cosine']}); {twins.height} twin molecules "
        f"({twins.group_by('why').len().sort('why').rows()})")

    trains = mols.filter(pl.col("train") & ~pl.col("key").is_in(pl.concat([s["key"], twins["key"]]).implode()))
    held_fp = np.ascontiguousarray(anchor_fp[s["mol_id"].to_numpy()], np.uint64)
    train_ids = np.sort(trains["mol_id"].to_numpy())
    nn = np.zeros(s.height)
    for lo in range(0, len(train_ids), 1 << 18):  # the training molecules a chunk at a time against every structure
        nn = np.maximum(nn, nearest_of(held_fp, anchor_fp[train_ids[lo:lo + (1 << 18)]], 0.0))
    near_skel = skeleton_matches(trains, s.select("key", "formula", "skel"), workers, heavy=True)["of"].unique()
    s = s.with_columns(nn_train=pl.Series(nn), train_skel=pl.col("key").is_in(near_skel.implode()))
    s = s.with_columns(series_train=(pl.col("nn_train") >= SERIES_NN) | pl.col("train_skel"))
    log(f"training under the hold-out: {trains.height} molecules; structures with nn_train >= {SERIES_NN}: "
        f"{int((s['nn_train'] >= SERIES_NN).sum())}, with a training skeleton of another hydrogen count: "
        f"{int(s['train_skel'].sum())}; series_train {int(s['series_train'].sum())} "
        f"({s.filter('series_train').group_by('cell').len().sort('cell').rows()})")

    held = pl.concat([s.select("key", "formula", "skel"), twins.select("key", "formula", "skel")])
    variants = skeleton_matches(prior, held, workers)
    variants = prior[variants["i"].to_numpy()].select("key", of=variants["of"]).unique("key", keep="first", maintain_order=True)
    log(f"prior rows of a structure's or twin's formula and skeleton: {variants.height} keys")

    near_fp = np.concatenate([held_fp, np.ascontiguousarray(anchor_fp[twins["mol_id"].to_numpy()], np.uint64)])
    floors = np.concatenate([np.minimum(SYNTH_NEAR, nn), np.full(twins.height, SYNTH_NEAR)])
    sim, fixed = np.zeros(prior.height), np.zeros(prior.height)
    for lo in range(0, prior.height, 1 << 20):
        part = prior_fp(lo, min(lo + (1 << 20), prior.height))
        sim[lo:lo + len(part)] = nearest_of(part, near_fp, floors)
        fixed[lo:lo + len(part)] = nearest_of(part, near_fp, SYNTH_NEAR)
    near = prior.select("key", sim=pl.Series(sim)).filter(pl.col("sim") > 0).group_by("key").agg(pl.col("sim").max())
    log(f"prior rows without synthesised spectra: {int((sim > 0).sum())} ({(sim > 0).mean():.2%}; at a fixed "
        f"{SYNTH_NEAR}: {int((fixed > 0).sum())})")

    table = pl.concat([
        s.select("key", "mol_id", "cell", "np_like", "lib", "absent", "db_skel", "acyclic", "nn_train", "train_skel",
                 "series_train", "nn_prior", kind=pl.lit("structure")),
        twins.select("key", "mol_id", "of", "why", kind=pl.lit("twin")),
        variants.select("key", "of", kind=pl.lit("prior_variant")),
        near.select("key", "sim", kind=pl.lit("synth_near")),
    ], how="diagonal_relaxed").select([pl.col(k).cast(t) for k, t in SCHEMA.items()])
    assert table["key"].str.len_bytes().eq(14).all()
    assert table.filter(pl.col("kind").is_in(["structure", "twin"]))["key"].is_unique().all()
    counts = {"twins": dict(twins.group_by("why").len().sort("why").rows()), "spectral_twin_spectra": int(hit.sum()),
              "series_train": int(s["series_train"].sum()), "train_skel": int(s["train_skel"].sum()),
              "nn_train_ge_series": int((s["nn_train"] >= SERIES_NN).sum()), "prior_variants": variants.height,
              "synth_near_rows": int((sim > 0).sum()), "synth_near_rows_fixed": int((fixed > 0).sum()), "synth_near": near.height}
    return table, counts


def build(column: str, out: Path, pack_path: Path, workers: int) -> None:
    """The hold-out of `column`'s structures against the pack the writer trains on (`pack_path`): `hold_out` on the
    corpus, the pack's prior and the isomer store."""
    from rdkit import Chem

    from casmi.aligned.pack import WriterPack
    from casmi.e2s.isomers import IsomerStore
    from casmi.inverse.annotate import formula_counts
    from casmi.structure.digests import skeletons

    start = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - start:6.0f} s] {m}", flush=True)  # noqa: E731
    set_num_threads(workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        s = structures_of(column)
        store = IsomerStore.open(unmasked=True)
        absent = store.rows_of(s["smiles"].to_list(), workers) < 0
        skel = skeletons(s["smiles"].to_list(), workers, extend=False)
        assert (skel != 0).all(), "a held-out structure without a skeleton"
        groups = store.groups_of(np.asarray(formula_counts(s["formula"].to_list())))
        db_skel = [0 if g < 0 else int((np.asarray(store.skel[store.group_off[g]:store.group_off[g + 1]]) == k).sum())
                   for g, k in zip(groups.tolist(), skel.tolist(), strict=True)]
        s = s.with_columns(absent=pl.Series(absent), skel=pl.Series(skel, dtype=pl.UInt64), db_skel=pl.Series(db_skel),
                           acyclic=pl.Series([Chem.MolFromSmiles(x).GetRingInfo().NumRings() == 0 for x in s["smiles"]]))
        log(f"{s.height} structures ({s.group_by('cell').len().sort('cell').rows()}); the store holds {int((~absent).sum())}; "
            f"{int((s['db_skel'] > 0).sum())} have a store row of their formula and skeleton; {int(s['acyclic'].sum())} acyclic")

        pack = WriterPack(pack_path)
        corpus = pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles", "formula"]).with_columns(pl.col("mol_id").cast(pl.Int64))
        rows = (pl.scan_parquet(PRIOR / "corpus.parquet").with_row_index("row").filter(~pl.col("excluded"))
                .select("row", key="ik14", smiles="smiles", formula="formula").collect())
        mol_ids = pack.molecules.with_row_index("mol").select(pl.col("mol").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64))
        added = (pl.read_parquet(pack.path / "prior_added.parquet", columns=["mol", "key"])
                 .with_columns(pl.col("mol").cast(pl.Int64)).join(mol_ids, on="mol", how="left", maintain_order="left")
                 .join(corpus, on="mol_id", how="left", maintain_order="left"))
        assert added["smiles"].null_count() == 0
        prior = pl.concat([rows.select("key", "smiles", "formula"), added.select("key", "smiles", "formula")])
        assert np.array_equal(key_ids(prior["key"]), np.load(pack.path / "prior_key.npy")), "the pack's prior is of other rows"
        fps, anchor = np.load(PRIOR / "fps.npy", mmap_mode="r"), np.load(ANCHOR_FP, mmap_mode="r")
        corpus_rows, added_ids = rows["row"].to_numpy().astype(np.int64), added["mol_id"].to_numpy()

        def prior_fp(lo: int, hi: int) -> np.ndarray:  # the usable corpus rows' own, then the catalogued truths' by mol_id
            parts = [fps[corpus_rows[lo:hi]]] if lo < len(corpus_rows) else []
            if hi > len(corpus_rows):
                parts.append(anchor[added_ids[max(lo - len(corpus_rows), 0):hi - len(corpus_rows)]])
            return np.ascontiguousarray(np.concatenate(parts), np.uint64)

        table, counts = hold_out(s, pack, corpus, prior, prior_fp, anchor, workers, log)
        table.write_parquet(out)
    st = table.filter(kind="structure")
    report = {"column": column, "pack": str(pack.path), "structures": s.height, "cells": dict(s.group_by("cell").len().rows()),
              "np_like": int(s["np_like"].sum()), "absent": int(absent.sum()), "db_skel": int((st["db_skel"] > 0).sum()),
              "acyclic": int(st["acyclic"].sum()), **counts, "synth_near_threshold": f"min({SYNTH_NEAR}, nn_train)",
              "spectral_twin": SPECTRAL_TWIN, "series_nn": SERIES_NN, "sha256": digest(out),
              "seconds": time.monotonic() - start, "main": usage.process(), "scope": scope.report()}
    out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def queries(pack, holdout: Path) -> pl.DataFrame:
    """The read's queries in `pack.queries`' layout (set, qid = mol_id, mol_id, pool, cls, spectra as pack rows,
    mol), one per absent structure the pack holds with a spelling and a spectrum: its spectra of its most frequent
    domain (ties: the lowest), in pack order, the first `MAX_SPECTRA`; plus the structure's flags. Twins are never
    read. `pool` (`POOLS`): cell z by `np_like` unless `series_train` (z_series), and z_mate."""
    t = Holdout.read(holdout).table.filter(kind="structure").filter("absent")
    mols = pack.molecules.with_row_index("mol").select(pl.col("mol").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64), "spellings")
    t = t.join(mols, on="mol_id", how="inner").filter(pl.col("spellings") > 0)
    s_mol, s_domain = np.asarray(pack.s_mol), np.asarray(pack.s_domain)
    order = np.argsort(s_mol, kind="stable")
    starts = np.searchsorted(s_mol[order], t["mol"].to_numpy())
    ends = np.searchsorted(s_mol[order], t["mol"].to_numpy(), side="right")
    spectra = []
    for a, b in zip(starts.tolist(), ends.tolist(), strict=True):
        rows = np.sort(order[a:b])
        if len(rows):
            domains, counts = np.unique(s_domain[rows], return_counts=True)
            rows = rows[s_domain[rows] == domains[np.argmax(counts)]]
        spectra.append(rows[:MAX_SPECTRA].tolist())
    z = pl.when("series_train").then(pl.lit("z_series")).when("np_like").then(pl.lit("z_np")).otherwise(pl.lit("z_other"))
    pool = pl.when(pl.col("cell") == "z").then(z).otherwise("cell")
    return (t.with_columns(spectra=pl.Series(spectra, dtype=pl.List(pl.Int64)))
            .filter(pl.col("spectra").list.len() > 0)
            .select(set=pl.lit("holdout"), qid="mol_id", mol_id="mol_id", pool=pool, cls=pl.lit("R"), spectra="spectra",
                    mol="mol", np_like="np_like", lib="lib", db_skel="db_skel", acyclic="acyclic", nn_train="nn_train",
                    train_skel="train_skel", series_train="series_train", nn_prior="nn_prior")
            .sort("qid"))


def bucket_ranks(table: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """Per query of a bucket read (`casmi.aligned.score.bucket_table`'s rows and their `writer_canon` scores, row
    for row): the rivals, how many score strictly above and level with the truth, the canonical reciprocal rank
    (`casmi.metric.expected_rr`, ties in expectation) and the same among the natural-product catalogue's rows
    (`member`) and the truth. A rival the writer cannot spell (score null: no spelling in its vocabulary,
    `casmi.aligned.score`) is level with the truth, its expected rank under a random place, as
    `casmi.aligned.score.slice_ranks` reads S1: a scorer that reads such rows is not handicapped against one that
    cannot. `unscored` counts them, the coverage term every read reports beside the rank. A truth the writer cannot
    spell scores 0 (`truth` null)."""
    from casmi.metric import expected_rr, place_expr

    t = table.select("qid", "is_true", "member").with_columns(score=scores["score"])
    truth = t.filter("is_true").group_by("qid").agg(truth=pl.col("score").first())
    t = t.join(truth, on="qid").filter(~pl.col("is_true"))
    above, level = place_expr(pl.col("score"), pl.col("truth"))
    above, level = above.fill_null(False), level.fill_null(False) | pl.col("score").is_null()
    per = t.group_by("qid").agg(rivals=pl.len(), better=above.sum(), tied=level.sum(), better_np=(above & pl.col("member")).sum(),
                                tied_np=(level & pl.col("member")).sum(), unscored=pl.col("score").is_null().sum())
    per = truth.join(per, on="qid", how="left").with_columns(pl.col("rivals", "better", "tied", "better_np", "tied_np", "unscored").fill_null(0))
    ok = per["truth"].is_not_null().to_numpy()
    rr = np.where(ok, expected_rr(per["better"].to_numpy(), per["tied"].to_numpy()), 0.0)
    rr_np = np.where(ok, expected_rr(per["better_np"].to_numpy(), per["tied_np"].to_numpy()), 0.0)
    return per.with_columns(bucket_rr=pl.Series(rr), bucket_np_rr=pl.Series(rr_np), bucket_rank=pl.col("better") + 1)


def read_run(run: Path, sha: str, cands_sha: str | None = None) -> tuple[dict, dict | None]:
    """A run's hold-out reads' reports: the reach read's, and the bucket read's where the run has one (None: a
    reach-only run), checked to be of the hold-out `sha` and, both, of one checkpoint (its step and the hold-out it
    trained under); the bucket read also of the candidates' spellings `cands_sha` where given (a read before a
    `casmi.aligned.score respell` is stale until `run --fill` brings it to the store)."""
    reach = json.loads((run / "holdout_reach/report.json").read_text())
    assert reach["holdout_sha256"] == sha, f"{run}: a read of another hold-out"
    path = run / "holdout_bucket/scores/writer.json"
    if not path.exists():
        return reach, None
    bucket = json.loads(path.read_text())
    assert bucket["holdout_sha256"] == sha, f"{run}: a read of another hold-out"
    assert (reach["step"], reach["trained_holdout"]) == (bucket["step"], bucket["trained_holdout"]), f"{run}: reads of two checkpoints"
    assert cands_sha is None or bucket.get("cands_sha256") == cands_sha, \
        f"{run}: a bucket read of other spellings of the candidates: `score run --fill` it"
    return reach, bucket


def rivals_of(table: pl.DataFrame) -> pl.DataFrame:
    """Per query of a bucket table (qid, is_true): its rivals, the rows that are not the truth."""
    return table.group_by(pl.col("qid").cast(pl.Int64)).agg(rivals=(~pl.col("is_true")).sum())


def read_rows(runs: list[Path], holdout: Path, pack, table: pl.DataFrame | None = None,
              cands_sha: str | None = None) -> pl.DataFrame:
    """Per run and query: the reach read (reach_rr: RR@25 over the written order; reach_at<K>: the truth among the
    first K written; written at all) and, for a run with one, the bucket read (bucket_rr, bucket_top1,
    bucket_np_rr; null for a reach-only run), with the query's pool and flags. `clean`: the bucket (`table`, by
    default the hold-out candidates' `casmi.aligned.score.CANDS["holdout"]`, of the same hold-out) holds a rival and
    no row of the truth's formula and skeleton (`db_skel` 0): one population for every run, the headline with pools
    z_np and z_other. The first run must have trained under `holdout`; runs pair by qid. A bucket read must be of the
    store's spellings now (`cands_sha`: by default `CANDS["holdout"]`'s with its table, none with a given table).
    `unscored`: the query's rivals the writer cannot spell, the coverage term beside its ranks."""
    sha = digest(holdout)
    q = queries(pack, holdout)
    if table is None:
        from casmi.aligned.score import CANDS

        built = json.loads((CANDS["holdout"] / "build.json").read_text())["lists_sha256"]
        assert built == sha, "the hold-out candidates were built from another hold-out"
        table = pl.read_parquet(CANDS["holdout"] / "table.parquet", columns=["qid", "is_true"])
        cands_sha = digest(CANDS["holdout"] / "cands.parquet")
    q = q.join(rivals_of(table), on="qid", how="left").with_columns(pl.col("rivals").fill_null(0))
    per = []
    for i, run in enumerate(runs):
        report, bucket_report = read_run(run, sha, cands_sha)
        assert i or report["trained_holdout"] == sha, f"{run}: the first run did not train under {holdout.name}"
        print(f"{run}: step {report['step']}, trained under {report['trained_holdout'] or 'no hold-out'}"
              f"{'' if bucket_report else ', reach only'}")
        reach = pl.read_parquet(run / "holdout_reach/rows.parquet", columns=["qid", "rank"])
        if bucket_report:
            b = run / "holdout_bucket"
            bucket = bucket_ranks(pl.read_parquet(b / "table.parquet"), pl.read_parquet(b / "scores/writer_canon.parquet"))
            assert bucket.height == q.height, f"{run}: a bucket read of other queries"
        else:
            bucket = pl.DataFrame(schema={"qid": pl.Int64, "unscored": pl.UInt32, "bucket_rr": pl.Float64,
                                          "bucket_np_rr": pl.Float64, "bucket_rank": pl.UInt32})
        r = (q.select("qid", "pool", "np_like", "lib", "acyclic", "db_skel", "nn_train", "series_train", "nn_prior", "rivals",
                      n_spectra=pl.col("spectra").list.len())
             .join(reach.select(pl.col("qid").cast(pl.Int64), "rank"), on="qid", how="left")
             .join(bucket.select(pl.col("qid").cast(pl.Int64), "unscored", "bucket_rr", "bucket_np_rr", "bucket_rank"),
                   on="qid", how="left")
             .with_columns(run=pl.lit(run.name), step=pl.lit(report["step"]),
                           reach_rr=pl.when(pl.col("rank") <= 25).then(1.0 / pl.col("rank")).otherwise(0.0),
                           **{f"reach_at{k}": (pl.col("rank") <= k).fill_null(False) for k in REACH_AT},
                           written=pl.col("rank").is_not_null(), bucket_top1=pl.col("bucket_rank") == 1,
                           has_rival=pl.col("rivals") > 0)
             .with_columns(clean=pl.col("has_rival") & (pl.col("db_skel") == 0)))
        assert not bucket_report or r["bucket_rr"].null_count() == 0, f"{run}: a query without a bucket read"
        per.append(r)
    return pl.concat(per)


REACH_AT = (1, 5, 10, 25)  # reach@K: the truth among the first K structures written
MEASURES = ("reach_rr", *(f"reach_at{k}" for k in REACH_AT), "written", "bucket_rr", "bucket_top1", "bucket_np_rr")


def paired(rows: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Every later run's per-query difference from the first (A - B) on `MEASURES`, its mean and SE by `keys`."""
    names = rows["run"].unique(maintain_order=True).to_list()
    base = rows.filter(run=names[0])
    out = []
    for other in names[1:]:
        d = base.select("qid", *keys, *MEASURES).join(rows.filter(run=other).select("qid", *MEASURES), on="qid", suffix="_b")
        d = d.select(*keys, *[(pl.col(m).cast(pl.Float64) - pl.col(f"{m}_b").cast(pl.Float64)).alias(m) for m in MEASURES])
        se = lambda m: (pl.col(m).std() / pl.len().sqrt()).alias(f"{m}_se")  # noqa: E731
        out.append(d.group_by(*keys).agg(pl.len().alias("n"), *[x for m in MEASURES for x in (pl.col(m).mean(), se(m))])
                   .with_columns(a=pl.lit(names[0]), b=pl.lit(other)).sort(*keys))
    return pl.concat(out)


def read(runs: list[Path], holdout: Path, out: Path | None, pack_path: Path) -> None:
    """`read_rows` of the runs, by stratum, and paired: pool x clean (the headline: z_np and z_other, clean),
    rivals, a store row of the truth's skeleton (and acyclic: chains, mostly lipid double-bond isomers), acyclic,
    and the largest Tanimoto to a training molecule under the hold-out (`nn_train` bands)."""
    from casmi.aligned.pack import WriterPack

    rows = read_rows(runs, holdout, WriterPack(pack_path))
    if out:
        rows.write_parquet(out)
    # coverage beside the ranks: the rivals the writer cannot spell, level with the truth in bucket_rr (`bucket_ranks`)
    agg = [pl.len().alias("n")] + [pl.col(m).cast(pl.Float64).mean().round(3).alias(m) for m in MEASURES] + [
        pl.col("unscored").sum().alias("unscored_rivals"), (pl.col("unscored") > 0).sum().alias("unscored_queries"),
        (pl.col("unscored").sum() / pl.col("rivals").sum()).alias("unspellable_rate")]
    band = pl.col("nn_train").cut([0.5, 0.6, 0.7, 0.8, SERIES_NN], left_closed=True).alias("nn_train_band")
    store_skel = (pl.col("db_skel") > 0).alias("skel_in_store")
    strata = {"pool x clean (headline: z_np, z_other clean)": ["pool", "clean"], "pool x rival": ["pool", "has_rival"],
              "pool x skeleton in the store x acyclic": ["pool", store_skel, "acyclic"], "pool x acyclic": ["pool", "acyclic"],
              "pool x nn_train": ["pool", band]}
    headline = rows.with_columns(headline=pl.col("pool").is_in(["z_np", "z_other"]) & pl.col("clean"))
    with pl.Config(tbl_rows=120, tbl_cols=24, tbl_width_chars=240, float_precision=3):
        print("== headline (z_np and z_other, clean)")
        print(headline.filter("headline").group_by("run", maintain_order=True).agg(*agg))
        if rows["run"].n_unique() > 1:
            print(paired(headline.filter("headline"), ["headline"]))
        for name, keys in strata.items():
            print(f"== {name}")
            print(rows.group_by("run", *keys).agg(*agg).sort("run", *[k if isinstance(k, str) else k.meta.output_name() for k in keys]))
        if rows["run"].n_unique() > 1:
            for keys in (["pool"], ["pool", "clean"]):
                print(f"== paired, by {keys} (per-query mean difference A - B, SE)")
                print(paired(rows, keys))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("build", "read"))
    ap.add_argument("runs", nargs="*", type=Path, help="read: runs whose holdout_reach/ and holdout_bucket/ are read; the first is A")
    ap.add_argument("--column", default="hold_z", help="build: the set of novel-eval's real_holdout.parquet")
    ap.add_argument("--holdout", "--out", dest="holdout", type=Path, default=NOVEL_Z)
    ap.add_argument("--pack", type=Path, default=None, help="the pack the writer trains on (default casmi.aligned.pack.OUT)")
    ap.add_argument("--rows", type=Path, help="read: also write the per-query rows here")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    from casmi.aligned.pack import OUT

    if args.stage == "build":
        build(args.column, args.holdout, args.pack or OUT, min(args.workers, 4))
    else:
        read(args.runs, args.holdout, args.rows, args.pack or OUT)


if __name__ == "__main__":
    main()
