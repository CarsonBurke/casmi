"""The writer's standing hold-outs: structures no path the writer trains on may see, and its read on them.

    python -m casmi.aligned.holdout build [--column hold_z] [--out data/aligned/holdouts/novel_z.parquet]  # CPU, once
    python -m casmi.aligned.holdout read RUN [CONTROL ...] [--holdout FILE]  # CPU: reach and bucket tables, paired

A hold-out is one parquet file (`HOLDOUTS`, registered in docs/data.md). Each row is a 14-letter key of one kind:
  structure      a held-out structure by its metric key, with its corpus `mol_id`, `cell` ("z": no database or
                 training structure carries one of its half-cores; "z_mate": another structure of the population
                 does, held so that no series member of a "z" structure trains), `np_like` (RDKit NP-likeness > 0),
                 `lib`, `absent` (the isomer store holds no identity of it: what the read population needs),
                 `db_skel` (store rows of its formula and heavy-atom skeleton under another key: a drawing or
                 hydrogen-shift isomer of it, or for a chain, a double-bond position isomer) and `acyclic`
  twin           the metric key of another pack molecule that is a held-out structure (`of`) in all but its key,
                 held out like one (spectra, molecule, prior rows) but never read: `why` "skeleton" (its formula
                 and heavy-atom skeleton: the same compound drawn as another tautomer, which no InChI option
                 merges, e.g. a quinone methide of a methylphenol; or a chain's double-bond isomer) or "spectrum"
                 (a measured spectrum identical, peak for peak and precursor, to one of the held-out structure's:
                 `identical`)
  prior_variant  the key of a prior row (as the pack's `prior_key.npy`: the InChIKey14 of a usable corpus row of
                 `data/denovo/corpus`, the metric key of a catalogued truth appended to it) of a held-out
                 structure's or twin's formula and skeleton (`of`): never drawn
  synth_near     the key of a prior row within Morgan r2/2048 Tanimoto `SYNTH_NEAR` of a held-out structure or
                 twin (`sim`). fwd-v2, which synthesised `data/aligned/synth2`, trained on the held-out
                 structures' measured spectra and transfers most to near structures, so those rows' synthesised
                 spectra are withheld; the structure itself stays a formula-only row (it is a database row; what it
                 carries of the held-out spectra is only in its simulated spectra)

What honours it: `casmi.aligned.pack.WriterPack(path, holdout)`. A held-out structure's spectra lose the training role
(so neither `Batches` nor `Lists` draws them as queries, and `Templates` never lends their peaks to a synthesised
spectrum), its molecule is not `train`, a prior row of a structure or prior_variant key is never drawn (formula-only,
synthesised, a list's truth or rival), and a synth_near row has no synthesised spectra. The prior rows are matched by
the pack's `prior_key.npy` (its InChIKey14 ids; a catalogued truth appended to the prior is keyed by its metric key),
so a pack needs its formula index. The trainer takes it as the recipe's `holdout` and records the file's digest.

The read (`queries`, `read`): a structure (not a twin) with `absent`, a spelling and a pack spectrum is a query of `cls` "R" and
`pool` its cell ("z" split by `np_like` into z_np and z_other, and z_mate): its pack spectra of its most frequent
domain, in pack order, the first `MAX_SPECTRA`. `casmi.aligned.reach --set holdout` writes structures for it under
its formula; `casmi.aligned.score cands|run --lists holdout` scores the truth against every identity the isomer store
holds of its formula (its whole bucket; the truth is inserted, since the store lacks it). `read` joins both per
query for each run and differences runs query by query: a control trained on these structures' spectra (one without
the hold-out) shows what having trained on the very spectra read is worth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange, set_num_threads

from casmi import usage
from casmi.aligned.pack import PRIOR, STRUCTURES, key_ids

ROOT = Path(__file__).resolve().parents[3]
HOLDOUTS = ROOT / "data/aligned/holdouts"
NOVEL_Z = HOLDOUTS / "novel_z.parquet"
CELLS = ROOT / "data/tmp/aligned_20261116/agents/novel-eval/cells"  # novel-eval's cell R (`cells.py`, `lookups.py`)
ANCHOR_FP = ROOT / "data/e2s/isomers/anchors/fp.npy"  # Morgan r2/2048 of every corpus molecule, by mol_id
SYNTH_NEAR = 0.6
KINDS = ("structure", "twin", "prior_variant", "synth_near")
MAX_SPECTRA = 9  # `WriterConfig.spectra`: a read takes a query's first that many
SCHEMA = {"key": pl.String, "kind": pl.String, "mol_id": pl.Int64, "cell": pl.String, "np_like": pl.Boolean,
          "lib": pl.String, "absent": pl.Boolean, "db_skel": pl.Int64, "acyclic": pl.Boolean, "of": pl.String,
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


@njit(cache=True)
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True, parallel=True)
def nearest_of(rows: np.ndarray, held: np.ndarray, floor: float) -> np.ndarray:
    """Per fingerprint of `rows` (N, W u64), its largest Tanimoto to any of `held` (H, W), or 0 where every one is
    at most `floor` (pairs whose bit counts alone bound it at or below `floor` are not compared)."""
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
        best = floor
        for k in range(len(held)):
            lo, hi = min(nr, hb[k]), max(nr, hb[k])
            if hi == 0 or lo <= best * hi:
                continue
            inter = 0
            for w in range(W):
                inter += _popcount(rows[i, w] & held[k, w])
            union = nr + hb[k] - inter
            if inter > best * union:
                best = inter / union
        out[i] = best if best > floor else 0.0
    return out


def structures_of(column: str) -> pl.DataFrame:
    """The hold-out's structures from novel-eval's cell R: `real_holdout.parquet`'s `column` set with the cell
    flags of `real.parquet` and the corpus's SMILES and formula."""
    hold = pl.read_parquet(CELLS / "real_holdout.parquet").filter(column).select("mol_id", "key")
    real = pl.read_parquet(CELLS / "real.parquet", columns=["mol_id", "key", "cell_z", "z_mate", "np_like", "lib"])
    corpus = pl.read_parquet(STRUCTURES, columns=["mol_id", "key", "smiles", "formula"]).with_columns(pl.col("mol_id").cast(pl.UInt32))
    t = hold.join(real, on=["mol_id", "key"], how="left").join(corpus, on=["mol_id", "key"], how="left")
    assert t["smiles"].null_count() == 0 and t["cell_z"].null_count() == 0, "a hold-out structure outside cell R or the corpus"
    return t.with_columns(cell=pl.when("cell_z").then(pl.lit("z")).when("z_mate").then(pl.lit("z_mate")).otherwise(pl.lit("other")))


@njit(cache=True, parallel=True)
def spectrum_hashes(peak_off: np.ndarray, mz: np.ndarray, pmz: np.ndarray) -> np.ndarray:
    """A 64-bit FNV-1a hash of each spectrum's peak positions (`mz` as u32 bit patterns) and precursor (`pmz`, u64):
    equal for identical spectra; a match is a candidate for `identical`."""
    prime = np.uint64(1099511628211)
    out = np.empty(len(peak_off) - 1, np.uint64)
    for i in prange(len(peak_off) - 1):
        h = (np.uint64(14695981039346656037) ^ pmz[i]) * prime
        for j in range(peak_off[i], peak_off[i + 1]):
            h = (h ^ np.uint64(mz[j])) * prime
        out[i] = h
    return out


def identical(pack, a: int, b: int) -> bool:
    """Whether pack spectra `a` and `b` are one measurement: the same precursor and peak positions, bit for bit.
    Weights are not compared: a measurement copied into two libraries comes back normalised or transformed anew,
    while independent measurements never agree on every peak position to the float bit."""
    pa, pb = slice(pack.peak_off[a], pack.peak_off[a + 1]), slice(pack.peak_off[b], pack.peak_off[b + 1])
    return bool(pack.s_pmz[a] == pack.s_pmz[b] and np.array_equal(pack.p_mz[pa], pack.p_mz[pb]))


def skeleton_matches(rows: pl.DataFrame, targets: pl.DataFrame, workers: int) -> pl.DataFrame:
    """The rows (smiles, formula) of a target's formula and heavy-atom skeleton (targets: key, formula, skel):
    `i` (the row's position) and `of` (the target's key; the first where several share one). Skeletons are read
    from the digest store (`casmi.structure.digests.skeletons`), computed for the formula-matched rows it lacks."""
    from casmi.inverse.annotate import formula_counts
    from casmi.structure.digests import skeletons

    counts = lambda f: np.ascontiguousarray(formula_counts(f))  # noqa: E731
    both = np.concatenate([counts(rows["formula"].to_list()), counts(targets["formula"].to_list())])
    fid = np.unique(both.view(f"V{both.shape[1] * both.itemsize}").ravel(), return_inverse=True)[1].ravel()
    row_f, target_f = fid[:rows.height], fid[rows.height:]
    hit = np.flatnonzero(np.isin(row_f, target_f))
    skel = skeletons(rows["smiles"].gather(hit).to_list(), workers, extend=False) if len(hit) else np.zeros(0, np.uint64)
    t = pl.DataFrame({"f": target_f, "skel": targets["skel"], "of": targets["key"]}).unique(["f", "skel"], keep="first", maintain_order=True)
    return (pl.DataFrame({"i": hit, "f": row_f[hit], "skel": pl.Series(skel, dtype=pl.UInt64)})
            .join(t, on=["f", "skel"], how="inner").select("i", "of").sort("i"))


def build(column: str, out: Path, pack_path: Path, workers: int) -> None:
    """The hold-out of `column`'s structures, against the pack the writer trains on (`pack_path`): their twins,
    the prior rows of their formula and skeleton, the prior rows near them, and the read's flags."""
    from rdkit import Chem

    from casmi.aligned.pack import ROLE_TRAIN, WriterPack
    from casmi.e2s.isomers import IsomerStore
    from casmi.inverse.annotate import formula_counts
    from casmi.structure.digests import skeletons

    start = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - start:6.0f} s] {m}", flush=True)  # noqa: E731
    set_num_threads(workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    pool_usage = usage.Workers()
    with usage.Scope() as scope:
        s = structures_of(column)
        store = IsomerStore.open(unmasked=True)
        absent = store.rows_of(s["smiles"].to_list(), workers) < 0
        skel = skeletons(s["smiles"].to_list(), workers, extend=False)
        assert (skel != 0).all(), "a held-out structure without a skeleton"
        groups = store.groups_of(np.asarray(formula_counts(s["formula"].to_list())))
        db_skel = [0 if g < 0 else int((np.asarray(store.skel[store.group_off[g]:store.group_off[g + 1]]) == k).sum())
                   for g, k in zip(groups.tolist(), skel.tolist(), strict=True)]
        acyclic = [Chem.MolFromSmiles(x).GetRingInfo().NumRings() == 0 for x in s["smiles"]]
        s = s.with_columns(absent=pl.Series(absent), skel=pl.Series(skel, dtype=pl.UInt64), db_skel=pl.Series(db_skel),
                           acyclic=pl.Series(acyclic))
        log(f"{s.height} structures ({s.group_by('cell').len().sort('cell').rows()}); the store holds {int((~absent).sum())}; "
            f"{int((s['db_skel'] > 0).sum())} have a store row of their formula and skeleton; {int(s['acyclic'].sum())} acyclic")

        # Twins: pack molecules held-out structures are in all but their key.
        pack = WriterPack(pack_path)
        corpus_mols = pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles", "formula"]).with_columns(pl.col("mol_id").cast(pl.Int64))
        mols = (pack.molecules.with_row_index("mol").select(pl.col("mol").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64), "key")
                .join(corpus_mols, on="mol_id", how="left", maintain_order="left"))
        assert mols["smiles"].null_count() == 0, "a pack molecule outside the corpus"
        is_held = mols["key"].is_in(s["key"].implode()).to_numpy()
        others = mols.filter(~pl.Series(is_held))
        by_skel = skeleton_matches(others, s.select("key", "formula", "skel"), workers)
        twins = [others[by_skel["i"].to_numpy()].select("mol_id", "key", of=by_skel["of"], why=pl.lit("skeleton"))]
        s_mol = np.asarray(pack.s_mol)
        h = spectrum_hashes(np.asarray(pack.peak_off), np.asarray(pack.p_mz).view(np.uint32), np.asarray(pack.s_pmz).view(np.uint64))
        held_spec = np.flatnonzero(is_held[s_mol])
        by_hash: dict[int, list[int]] = {}
        for x, spec in zip(h[held_spec].tolist(), held_spec.tolist(), strict=True):
            by_hash.setdefault(x, []).append(spec)
        train = (np.asarray(pack.s_role) & ROLE_TRAIN) > 0
        cand = np.flatnonzero(train & ~is_held[s_mol] & np.isin(h, h[held_spec]))
        same = []  # (training spectrum, the held-out spectrum it is)
        for c in cand.tolist():
            match = next((x for x in by_hash[int(h[c])] if identical(pack, c, x)), None)
            if match is not None:
                same.append((c, match))
        log(f"{len(by_skel)} pack molecules of a held-out formula and skeleton; {len(cand)} training spectra hashed alike to a "
            f"held-out one, {len(same)} identical")
        if same:
            twin_mol, of_mol = (np.array([s_mol[x[k]] for x in same], np.int64) for k in (0, 1))
            twins.append(mols[twin_mol].select("mol_id", "key", of=mols["key"].gather(of_mol), why=pl.lit("spectrum")))
        twins = pl.concat(twins).unique("key", keep="first", maintain_order=True)
        twins = twins.join(corpus_mols, on="mol_id", how="left")
        twins = twins.with_columns(skel=pl.Series(skeletons(twins["smiles"].to_list(), workers, extend=False), dtype=pl.UInt64))
        log(f"twins {twins.height} ({twins.group_by('why').len().sort('why').rows()})")

        # The pack's prior rows, keyed as its `prior_key.npy`: the usable corpus rows, then the catalogued truths.
        corpus = (pl.scan_parquet(PRIOR / "corpus.parquet").with_row_index("row").filter(~pl.col("excluded"))
                  .select("row", key="ik14", smiles="smiles", formula="formula").collect())
        added = (pl.read_parquet(pack.path / "prior_added.parquet", columns=["mol", "key"])
                 .join(mols.select("mol", "mol_id"), on="mol", how="left", maintain_order="left")
                 .join(corpus_mols, on="mol_id", how="left", maintain_order="left"))
        assert added["smiles"].null_count() == 0
        prior = pl.concat([corpus.select("key", "smiles", "formula"), added.select("key", "smiles", "formula")])
        assert np.array_equal(key_ids(prior["key"]), np.load(pack.path / "prior_key.npy")), "the pack's prior is of other rows"
        held = pl.concat([s.select("key", "formula", "skel"), twins.select("key", "formula", "skel")])
        variants = skeleton_matches(prior, held, workers)
        variants = prior[variants["i"].to_numpy()].select("key", of=variants["of"]).unique("key", keep="first", maintain_order=True)
        log(f"prior rows of a held-out formula and skeleton: {variants.height} keys "
            f"({int(variants['key'].is_in(added['key'].implode()).sum())} catalogued)")

        held_ids = np.concatenate([s["mol_id"].to_numpy(), twins["mol_id"].to_numpy()]).astype(np.int64)
        anchor = np.load(ANCHOR_FP, mmap_mode="r")
        held_fp = np.ascontiguousarray(anchor[held_ids], np.uint64)
        fps = np.load(PRIOR / "fps.npy", mmap_mode="r")
        rows = corpus["row"].to_numpy().astype(np.int64)
        sim = np.zeros(prior.height)
        for lo in range(0, len(rows), 1 << 20):
            part = rows[lo:lo + (1 << 20)]
            sim[lo:lo + len(part)] = nearest_of(np.ascontiguousarray(fps[part], np.uint64), held_fp, 0.4)
        sim[len(rows):] = nearest_of(np.ascontiguousarray(anchor[added["mol_id"].to_numpy().astype(np.int64)], np.uint64), held_fp, 0.4)
        bands = {t: int((sim > t).sum()) for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}
        log(f"prior rows above Tanimoto t to a held-out structure or twin: {bands}; catalogued above {SYNTH_NEAR}: "
            f"{int((sim[len(rows):] > SYNTH_NEAR).sum())}")
        near = prior.select("key", sim=pl.Series(sim)).filter(pl.col("sim") > SYNTH_NEAR).group_by("key").agg(pl.col("sim").max())

        table = pl.concat([
            s.select("key", kind=pl.lit("structure"), mol_id=pl.col("mol_id").cast(pl.Int64), cell="cell", np_like="np_like",
                     lib="lib", absent="absent", db_skel="db_skel", acyclic="acyclic"),
            twins.select("key", "mol_id", "of", "why", kind=pl.lit("twin")),
            variants.select("key", "of", kind=pl.lit("prior_variant")),
            near.select("key", "sim", kind=pl.lit("synth_near")),
        ], how="diagonal_relaxed").select([pl.col(k).cast(t) for k, t in SCHEMA.items()])
        assert table["key"].str.len_bytes().eq(14).all()
        assert table.filter(pl.col("kind").is_in(["structure", "twin"]))["key"].is_unique().all()
        table.write_parquet(out)
    st = table.filter(kind="structure")
    report = {"column": column, "pack": str(pack.path), "structures": s.height, "cells": dict(s.group_by("cell").len().rows()),
              "np_like": int(s["np_like"].sum()), "absent": int(absent.sum()), "db_skel": int((st["db_skel"] > 0).sum()),
              "acyclic": int(st["acyclic"].sum()), "twins": dict(twins.group_by("why").len().rows()),
              "identical_spectra": len(same), "prior_variants": variants.height, "synth_near": near.height,
              "synth_near_threshold": SYNTH_NEAR, "prior_rows_above": bands, "sha256": digest(out),
              "seconds": time.monotonic() - start, "main": usage.process(), "pool": pool_usage.report(), "scope": scope.report()}
    out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def queries(pack, holdout: Path) -> pl.DataFrame:
    """The read's queries in `pack.queries`' layout (set, qid = mol_id, mol_id, pool, cls, spectra as pack rows,
    mol), one per absent structure the pack holds with a spelling and a spectrum: its spectra of its most frequent
    domain (ties: the lowest), in pack order, the first `MAX_SPECTRA`; plus `np_like`, `lib`, `db_skel` and
    `acyclic`. Twins are never read."""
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
    pool = pl.when(pl.col("cell") == "z").then(pl.when("np_like").then(pl.lit("z_np")).otherwise(pl.lit("z_other"))).otherwise("cell")
    return (t.with_columns(spectra=pl.Series(spectra, dtype=pl.List(pl.Int64)))
            .filter(pl.col("spectra").list.len() > 0)
            .select(set=pl.lit("holdout"), qid="mol_id", mol_id="mol_id", pool=pool, cls=pl.lit("R"), spectra="spectra",
                    mol="mol", np_like="np_like", lib="lib", db_skel="db_skel", acyclic="acyclic")
            .sort("qid"))


def bucket_ranks(table: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """Per query of a bucket read (`casmi.aligned.score.bucket_table`'s rows and their `writer_canon` scores, row
    for row): the rows (`n`, the truth included), how many score strictly above and level with the truth, the
    canonical reciprocal rank (`casmi.metric.expected_rr`, ties in expectation) and the same among the
    natural-product catalogue's rows (`member`) and the truth."""
    from casmi.metric import expected_rr

    t = table.select("qid", "is_true", "member").with_columns(score=scores["score"])
    truth = t.filter("is_true").group_by("qid").agg(truth=pl.col("score").first())
    t = t.join(truth, on="qid").filter(~pl.col("is_true"))
    above, level = pl.col("score") > pl.col("truth"), pl.col("score") == pl.col("truth")
    per = t.group_by("qid").agg(rivals=pl.len(), better=above.sum(), tied=level.sum(), better_np=(above & pl.col("member")).sum(),
                                tied_np=(level & pl.col("member")).sum(), unscored=pl.col("score").is_null().sum())
    per = truth.join(per, on="qid", how="left").with_columns(pl.col("rivals", "better", "tied", "better_np", "tied_np", "unscored").fill_null(0))
    ok = per["truth"].is_not_null().to_numpy()
    rr = np.where(ok, expected_rr(per["better"].to_numpy(), per["tied"].to_numpy()), 0.0)
    rr_np = np.where(ok, expected_rr(per["better_np"].to_numpy(), per["tied_np"].to_numpy()), 0.0)
    return per.with_columns(bucket_rr=pl.Series(rr), bucket_np_rr=pl.Series(rr_np), bucket_rank=pl.col("better") + 1)


def max_train_tanimoto(pack, holdout: Path, mol_ids: np.ndarray, workers: int = 4) -> np.ndarray:
    """Per corpus molecule of `mol_ids`, its largest Tanimoto to a molecule the writer trains on under the
    hold-out (the pack's `train` molecules that the hold-out leaves)."""
    from casmi.aligned.pack import WriterPack

    set_num_threads(workers)
    held = WriterPack(pack.path, holdout)
    train = held.molecules.filter("train")["mol_id"].to_numpy().astype(np.int64)
    fp = np.load(ANCHOR_FP, mmap_mode="r")
    q = np.ascontiguousarray(fp[np.asarray(mol_ids, np.int64)], np.uint64)
    best = np.zeros(len(q))
    for lo in range(0, len(train), 1 << 18):  # the training molecules a chunk at a time against every query
        sims = nearest_of(q, np.ascontiguousarray(fp[np.sort(train[lo:lo + (1 << 18)])], np.uint64), 0.0)
        best = np.maximum(best, sims)
    return best


def read(runs: list[Path], holdout: Path, out: Path | None, pack_path: Path) -> None:
    """Each run's reach (`<run>/holdout_reach/rows.parquet`) and bucket read (`<run>/holdout_bucket/`) per query,
    their cells, and every later run's paired difference from the first: reach RR (the written structures' order,
    RR@25), written at all, bucket RR, bucket@1, and RR among the catalogue and the truth. `clean`: the bucket holds
    a rival and no row of the truth's formula and skeleton (`db_skel`: a drawing or hydrogen-shift isomer of the
    truth, or a chain's double-bond isomer), the headline population. Strata: pool (z_np, z_other, z_mate; z_mate
    shares a half-core with a z structure and is series-present: a control), clean, acyclic (chains: half-cores do
    not see their series), and the largest Tanimoto to a training molecule under the hold-out (`nn_train`; the
    prior's, `nn_prior`, from novel-eval's cell R). The first run must have trained under `holdout`; every read
    must be of it."""
    from casmi.aligned.pack import WriterPack

    pack = WriterPack(pack_path)
    sha = digest(holdout)
    for i, run in enumerate(runs):
        reach_report = json.loads((run / "holdout_reach/report.json").read_text())
        bucket_report = json.loads((run / "holdout_bucket/scores/writer.json").read_text())
        assert reach_report["holdout_sha256"] == sha and bucket_report["holdout_sha256"] == sha, f"{run}: read of another hold-out"
        assert reach_report["trained_holdout"] == bucket_report["trained_holdout"], f"{run}: reads of two checkpoints"
        assert i or reach_report["trained_holdout"] == sha, f"{run}: the first run did not train under {holdout.name}"
        print(f"{run}: step {reach_report['step']}, trained under {reach_report['trained_holdout'] or 'no hold-out'}")
    q = queries(pack, holdout)
    near = pl.read_parquet(CELLS / "real.parquet", columns=["mol_id", "nn_prior"]).select(pl.col("mol_id").cast(pl.Int64), "nn_prior")
    q = q.with_columns(nn_train=pl.Series(max_train_tanimoto(pack, holdout, q["mol_id"].to_numpy()))).join(near, on="mol_id", how="left")
    per = []
    for run in runs:
        reach = pl.read_parquet(run / "holdout_reach/rows.parquet", columns=["qid", "rank", "distinct"])
        b = run / "holdout_bucket"
        bucket = bucket_ranks(pl.read_parquet(b / "table.parquet"), pl.read_parquet(b / "scores/writer_canon.parquet"))
        r = (q.select("qid", "pool", "np_like", "lib", "acyclic", "db_skel", "nn_train", "nn_prior", n_spectra=pl.col("spectra").list.len())
             .join(reach.select(pl.col("qid").cast(pl.Int64), "rank", "distinct"), on="qid", how="left")
             .join(bucket.select(pl.col("qid").cast(pl.Int64), "rivals", "bucket_rr", "bucket_np_rr", "bucket_rank"), on="qid", how="left")
             .with_columns(run=pl.lit(run.name), reach_rr=pl.when(pl.col("rank") <= 25).then(1.0 / pl.col("rank")).otherwise(0.0),
                           written=pl.col("rank").is_not_null(), bucket_top1=pl.col("bucket_rank") == 1,
                           has_rival=pl.col("rivals") > 0)
             .with_columns(clean=pl.col("has_rival") & (pl.col("db_skel") == 0)))
        assert r["bucket_rr"].null_count() == 0, f"{run}: a query without a bucket read"
        per.append(r)
    rows = pl.concat(per)
    if out:
        rows.write_parquet(out)
    measures = ("reach_rr", "written", "bucket_rr", "bucket_top1", "bucket_np_rr")
    agg = [pl.len().alias("n")] + [pl.col(m).cast(pl.Float64).mean().round(3).alias(m) for m in measures]
    strata = {"pool x clean (headline: clean)": ["pool", "clean"], "pool x rival": ["pool", "has_rival"],
              "pool x skeleton in the store": ["pool", (pl.col("db_skel") > 0).alias("skel_in_store")], "pool x acyclic": ["pool", "acyclic"],
              "pool x nn_train": ["pool", pl.col("nn_train").cut([0.5, 0.6, 0.7], left_closed=True).alias("nn_train_band")]}
    with pl.Config(tbl_rows=80, tbl_cols=20, tbl_width_chars=220, float_precision=3):
        for name, keys in strata.items():
            print(f"== {name}")
            print(rows.group_by("run", *keys).agg(*agg).sort("run", *[k if isinstance(k, str) else k.meta.output_name() for k in keys]))
        base = per[0]
        for other in per[1:]:
            d = base.select("qid", "pool", "clean", *measures).join(other.select("qid", *measures), on="qid", suffix="_b")
            diffs = [(pl.col(m).cast(pl.Float64) - pl.col(f"{m}_b").cast(pl.Float64)).alias(m) for m in measures]
            d = d.select("pool", "clean", *diffs)
            se = lambda m: (pl.col(m).std() / pl.len().sqrt()).round(4).alias(f"{m}_se")  # noqa: E731
            print(f"== paired {base['run'][0]} - {other['run'][0]} (per-query mean difference, SE)")
            for keys in (["pool"], ["pool", "clean"]):
                print(d.group_by(*keys).agg(pl.len().alias("n"), *[x for m in measures for x in (pl.col(m).mean().round(4), se(m))]).sort(*keys))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("build", "read"))
    ap.add_argument("runs", nargs="*", type=Path, help="read: runs whose holdout_reach/ and holdout_bucket/ are read; the first is A")
    ap.add_argument("--column", default="hold_z", help="build: the set of novel-eval's real_holdout.parquet")
    ap.add_argument("--holdout", "--out", dest="holdout", type=Path, default=NOVEL_Z)
    ap.add_argument("--pack", type=Path, default=None, help="build: the pack the writer trains on (default casmi.aligned.pack.OUT)")
    ap.add_argument("--rows", type=Path, help="read: also write the per-query rows here")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.stage == "build":
        from casmi.aligned.pack import OUT

        build(args.column, args.holdout, args.pack or OUT, min(args.workers, 4))
    else:
        from casmi.aligned.pack import OUT

        read(args.runs, args.holdout, args.rows, args.pack or OUT)


if __name__ == "__main__":
    main()
