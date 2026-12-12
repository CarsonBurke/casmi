"""The writer's store: what the de novo head trains and is read from, computed once (`docs/data.md`, "aligned").

    python -m casmi.aligned.pack build [--out data/aligned/wpack2] [--workers 8] [--sample N]
    python -m casmi.aligned.pack index [--out data/aligned/wpack2]      # the prior rows by formula (`FormulaIndex`)

Rows:
  spectra    corpus spectra with a known adduct that are a training spectrum (below), an S1 query's own
             (`data/e2s/ksel`) or an evaluation query's (`data/splits/queries.parquet`). Per spectrum its `PEAKS`
             most intense peaks in m/z order, each with weight sqrt(intensity / base peak) and its `ALTS` nearest ion
             subformulas under the molecule's own formula (`casmi.aligned.annotate`); its adduct, domain, charge,
             collision energies and precursor m/z.
  molecules  the corpus molecules those spectra belong to: formula counts, metric key, whether it trains, and
             its stereo-free SMILES as token ids (`casmi.denovo.tokens`, the de novo corpus's vocabulary, BOS and
             EOS included): the canonical one first (the spelling of every prior row, so a structure reads the same
             with and without spectra), then `SPELLINGS` random ones. A query's molecule is spelled too (teacher-forced reads); only
             `train` molecules reach a training batch. RDKit runs here, once per molecule, never in a loader.
  prior      `data/denovo/corpus`'s usable structures as token ids with BOS and EOS, formula counts and the
             natural-product flag. Left out: its `excluded` rows (query and recent equivalents) and every row
             whose metric key is held out. The corpus keys rows by plain InChIKey14, which differs from the metric
             key on ~4% of rows, so rows of a held-out formula and skeleton get their metric key computed here.
             After them, the catalogued query truths (`catalogued`, `prior_added.parquet`): the corpus was built
             without any query's structure, but the competition's truths are mostly rows of the database we train
             on, so a query whose structure that database holds (a C1 or C2 evaluation query; an S1 query the
             database has) is a prior row like any other: its canonical spelling, never a spectrum. A C3 query
             plays a structure the database lacks and stays out.

Training spectra: high resolution, at least `MIN_PEAKS` peaks, precursor within `MAX_PPM`, outside
`train_excluded_mols`, `train_excluded_spectra` and `val_spectra`, of a molecule whose metric key is not held out
(`casmi.holdout.held_out_keys`: every query key and every excluded molecule's) and whose formula parses. No
measured spectrum of a query's structure trains, catalogued or not. A molecule
is usable (as a training row or a teacher-forced target) with at least one spelling inside the vocabulary and
`MAX_LEN`.

Files (OUT): spectra.parquet (row order: spec_id, mol, role bits, n_peaks), peak_off.npy, p_mz.npy (f32), p_w.npy
(f32), p_n.npy (u8: subformulas that fit, capped), p_alt.npy (u8 (peaks, ALTS, 16)), p_err.npy (i16, 0.1 ppm),
p_kind.npy (u8), s_*.npy per spectrum, adduct_deltas.npy ((adducts, 2) ion deltas by adduct id), molecules.parquet (row order: mol_id, key, formula, train, spellings, canonical: its first spelling is the canonical one, e180),
m_formula.npy (i16 (mols, 16)), sp_tok.npy (u8), sp_off.npy, m_sp.npy ((mols + 1,) spelling ranges), prior_tok.npy,
prior_off.npy, prior_formula.npy, prior_np.npy, prior_added.parquet (the catalogued truths: the last prior rows, in order), vocab.json (the token vocabulary), queries.parquet (set, qid, mol, pool, cls, spectra: pack rows),
build.json (counts, annotation statistics, CPU and memory). `index` adds f_formula.npy (i16 (formulas, 16): the prior
rows' distinct formulas by ascending mass), f_mass.npy (f64), f_start.npy and f_rows.npy (formula f's prior rows are
f_rows[f_start[f]:f_start[f + 1]]), prior_f.npy (i32: each prior row's formula), m_f.npy (i32: each molecule's
formula in that order, -1 where no prior row has it), prior_key.npy and m_key.npy (u64 `key_ids` of the corpus's InChIKey14 and of the molecules' metric keys) and
index.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import mmap
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, set_num_threads

import casmi.holdout
from casmi import usage
from casmi.aligned.annotate import ALTS, annotate_spectra
from casmi.chem import KEY, keys_sharing
from casmi.inverse.annotate import N_ELEMENTS, formula_counts, ion_deltas
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/aligned/wpack2"
SPLITS = ROOT / "data/splits"
STRUCTURES = ROOT / "data/corpus/structures.parquet"
S1 = ROOT / "data/e2s/ksel/queries.parquet"
PRIOR = ROOT / "data/denovo/corpus"
DATABASE = ROOT / "data/db/structures.parquet"
CATALOGUED = ("C1", "C2")  # evaluation classes whose structure the competition's database holds (docs/DESIGN.md)
PEAKS = 64
PEAKS_LOSSLESS = 128
SPELLINGS = 16
MAX_LEN = 162  # tokens of a spelling, BOS and EOS included (the de novo corpus's longest is 160 without them)
MIN_PEAKS = 3
MAX_PPM = 20.0
ROLE_TRAIN, ROLE_S1, ROLE_EVAL = 1, 2, 4
CHUNK = 100_000  # spectra annotated at a time


@njit(cache=True)
def top_peaks(mz: np.ndarray, inten: np.ndarray, off: np.ndarray, rows: np.ndarray, peaks: int,
              out_mz: np.ndarray, out_w: np.ndarray, out_off: np.ndarray) -> None:
    """Spectrum rows[i]'s `peaks` most intense peaks (ties: lower m/z) in m/z order into out_*[out_off[i]:], with
    weight sqrt(intensity / the spectrum's largest). `out_off` must hold the cumulative kept counts."""
    for i in range(len(rows)):
        a, b = off[rows[i]], off[rows[i] + 1]
        x = inten[a:b]
        keep = np.argsort(-x, kind="mergesort")[:peaks]
        keep.sort()
        top = x.max() if b > a else 1.0
        o = out_off[i]
        for j in range(len(keep)):
            out_mz[o + j] = mz[a + keep[j]]
            out_w[o + j] = np.sqrt(max(x[keep[j]], 0.0) / top) if top > 0 else 0.0


def _spell(task: tuple) -> tuple[int, list[np.ndarray], bool, dict]:
    """A structure's (id, SMILES, random spellings to draw[, its drawing]) distinct spellings as token ids (BOS..EOS),
    those inside the vocabulary and MAX_LEN: the canonical one (`casmi.denovo.corpus`'s) first, then the random ones;
    and whether the canonical one is among them. Under `_init_spell`'s `drawing`, of the structure's
    `casmi.chem.drawing_smiles` (the task's drawing where it carries one, from `casmi.chem.CanonicalDrawings`;
    drawn here otherwise), or, where that drawing has no spelling in the vocabulary, the first that has of: the
    drawing as given (the canonical one moved a charge onto an atom the vocabulary has no charged token of, e.g.
    [n-], [s+]), then its `casmi.chem.neutral_drawings` (a charge-separated drawing, [CH-][N+], in a neutral form of
    the same metric key): the same compound, a drawing the writer can spell."""
    from rdkit import Chem

    from casmi.chem import drawing_smiles, neutral_drawings
    from casmi.denovo.tokens import random_smiles, stereo_free

    mol_id, smiles, draws, *drawn = task
    given = Chem.MolFromSmiles(smiles) if smiles else None  # RDKit reads an empty SMILES as a molecule of no atoms
    if given is not None and _DRAWING:
        drawing = drawn[0] if drawn else drawing_smiles(smiles, _MAX_TAUTOMERS)
        drawings = itertools.chain([Chem.MolFromSmiles(drawing) if drawing else None, given], neutral_drawings(given))
    else:
        drawings = [given]
    out: dict[bytes, np.ndarray] = {}
    canonical = False
    for mol in drawings:  # lazily: a later drawing is made only where every earlier one has no spelling
        if out:
            break
        if mol is None:
            continue
        rng = np.random.default_rng([mol_id, 0xA119])
        for i in range(draws + 1):
            ids = _VOCAB.encode(Chem.MolToSmiles(stereo_free(mol)) if i == 0 else random_smiles(mol, rng))
            if ids is not None and len(ids) <= MAX_LEN:
                out.setdefault(ids.tobytes(), ids.astype(np.uint8))
                canonical |= i == 0
    return mol_id, list(out.values()), canonical, usage.process()


def _encode(task: tuple[int, str, int]) -> tuple[int, list[np.ndarray], bool, dict]:
    """`_spell` of a structure given as its canonical spelling itself (a writer's own structure,
    `casmi.aligned.reach.structures`): no RDKit, the spelling alone."""
    mol_id, smiles, _ = task
    ids = _VOCAB.encode(smiles) if smiles else None
    ok = ids is not None and len(ids) <= MAX_LEN
    return mol_id, [ids.astype(np.uint8)] if ok else [], ok, usage.process()


_DRAWING = False
_MAX_TAUTOMERS = None


def _init_spell(tokens: tuple[str, ...], drawing: bool = False, max_tautomers: int | None = None) -> None:
    """`_spell`'s vocabulary, whether it spells `casmi.chem.drawing_smiles`, and the tautomer cap of the drawings it
    makes itself (`casmi.chem.tautomer_enumerator(max_tautomers)`)."""
    global _VOCAB, _DRAWING, _MAX_TAUTOMERS
    from casmi.denovo.tokens import Vocab

    _VOCAB, _DRAWING, _MAX_TAUTOMERS = Vocab(tokens), drawing, max_tautomers


def vocab():
    from casmi.denovo.tokens import Vocab

    return Vocab(tuple(json.loads((PRIOR / "vocab.json").read_text())["tokens"]))


def held_out_keys() -> np.ndarray:
    return casmi.holdout.held_out_keys(SPLITS)  # (the module: `holdout` names a pack's held-out set below)


def select(spectra: SpectrumStore, structures: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
    """The pack's corpus spectra (ascending) with their role bits, and the query table (set, qid, mol_id, pool, cls,
    spectra as corpus ids)."""
    m = spectra.meta
    known = (m["adduct_id"] >= 0).to_numpy()
    usable = known & m.select((pl.col("high_res") & (pl.col("n_peaks") >= MIN_PEAKS)
                               & (pl.col("ppm").abs() <= MAX_PPM)).fill_null(False)).to_series().to_numpy()
    formulas = formula_counts(structures["formula"].to_list())
    by_mol = np.zeros(int(structures["mol_id"].max()) + 1, bool)
    held = np.isin(structures["key"].to_numpy(), held_out_keys())
    by_mol[structures["mol_id"].to_numpy()] = ~held & (formulas.sum(1) > 0)
    train = usable & by_mol[spectra.mol_id]
    train[np.isin(spectra.mol_id, np.load(SPLITS / "train_excluded_mols.npy"))] = False
    train[np.load(SPLITS / "train_excluded_spectra.npy")] = False
    train[np.load(SPLITS / "val_spectra.npy")] = False
    s1 = pl.read_parquet(S1, columns=["qid", "mol_id", "e180", "own"])
    ev = pl.read_parquet(SPLITS / "queries.parquet", columns=["mol_id", "pool", "cls", "spectra"])
    queries = pl.concat([
        s1.select(set=pl.lit("s1"), qid=pl.col("qid").cast(pl.Int64), mol_id="mol_id",
                  pool=pl.when("e180").then(pl.lit("e180")).otherwise(pl.lit("other")), cls=pl.lit(""), spectra="own"),
        ev.select(set=pl.lit("eval"), qid=pl.col("mol_id"), mol_id="mol_id", pool="pool", cls="cls", spectra="spectra"),
    ])
    role = train.astype(np.uint8) * ROLE_TRAIN
    for name, bit in (("s1", ROLE_S1), ("eval", ROLE_EVAL)):
        ids = queries.filter(pl.col("set") == name)["spectra"].explode(empty_as_null=False).to_numpy()
        assert not train[ids].any(), f"a {name} query spectrum is a training spectrum"
        role[ids[known[ids]]] |= bit
    rows = np.flatnonzero(role)
    return rows, role[rows], queries


def adduct_deltas(adducts) -> np.ndarray:
    """(adducts, 2): each adduct id's `ion_deltas`, what the annotator needs to read a peak under that adduct."""
    return np.stack([ion_deltas(int(c), float(m)) for c, m in zip(adducts.charge, adducts.carrier_mass, strict=True)])


def peak_offsets(spectra: SpectrumStore, rows: np.ndarray, peaks: int = PEAKS) -> np.ndarray:
    """(rows + 1,) offsets of the peaks kept of each of the store's spectra `rows`: at most `peaks` each."""
    return np.concatenate([[0], np.cumsum(np.minimum(np.diff(spectra.peak_off)[rows], peaks))]).astype(np.int64)


def kept_peaks(spectra: SpectrumStore, rows: np.ndarray, off: np.ndarray, peaks: int = PEAKS) -> tuple[np.ndarray, np.ndarray]:
    """The kept peaks (`top_peaks`) of spectra `rows`, spectrum i's at off[i]:off[i + 1] (offsets from 0): their m/z
    (f64, as the annotator reads them; stored and read by the model as f32) and weights (f32)."""
    mz, w = np.zeros(int(off[-1])), np.zeros(int(off[-1]), np.float32)
    top_peaks(spectra.mz, spectra.intensity, spectra.peak_off, rows, peaks, mz, w, off)
    return mz, w


def acquisitions(spectra: SpectrumStore, rows: np.ndarray) -> dict[str, np.ndarray]:
    """Per spectrum of `rows`, what the writer reads of its acquisition: adduct id (the store's vocabulary, which
    is the training corpus's), collision energies and precursor m/z."""
    return {"s_adduct": spectra.adduct_id[rows].astype(np.int16), "s_ce": spectra.ce[rows].astype(np.float32),
            "s_pmz": spectra.precursor_mz[rows].astype(np.float64)}


@dataclass(frozen=True)
class Acquired:
    """Spectra as the writer reads them before any annotation (a hypothesis's formula annotates them online,
    `casmi.aligned.wdata.annotate`): the arrays of this name a `WriterPack` holds, here of any spectrum store's rows
    by the pack's own selection (`of`), and the vocabulary structures are read in. What `casmi.aligned.score.plan`
    needs of a pack, so queries outside the pack (the competition's test set) are read exactly as its own are."""

    peak_off: np.ndarray
    p_mz: np.ndarray
    p_w: np.ndarray
    s_adduct: np.ndarray
    s_ce: np.ndarray
    s_pmz: np.ndarray
    adduct_deltas: np.ndarray
    vocab: object  # casmi.denovo.tokens.Vocab

    @classmethod
    def of(cls, spectra: SpectrumStore, rows: np.ndarray, vocab, peaks: int = PEAKS) -> Acquired:
        """Spectra `rows` of a store, in that order (each must have a known adduct)."""
        rows = np.asarray(rows, np.int64)
        assert (spectra.adduct_id[rows] >= 0).all(), "a spectrum without a known adduct cannot be annotated"
        off = peak_offsets(spectra, rows, peaks=peaks)
        mz, w = kept_peaks(spectra, rows, off, peaks=peaks)
        return cls(off, mz.astype(np.float32), w, **acquisitions(spectra, rows), adduct_deltas=adduct_deltas(spectra.adducts),
                   vocab=vocab)


def build(out: Path, workers: int, sample: int) -> None:
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    set_num_threads(workers)
    with usage.Scope() as scope:
        spectra = SpectrumStore()
        structures = pl.read_parquet(STRUCTURES, columns=["mol_id", "key", "smiles", "formula", "libs"])
        rows, role, queries = select(spectra, structures)
        if sample:  # a profile of the real path on an evenly spaced sample of the rows
            pick = np.linspace(0, len(rows) - 1, sample).astype(np.int64)
            rows, role = rows[pick], role[pick]
        mol_ids, mol = np.unique(spectra.mol_id[rows], return_inverse=True)
        st = structures.join(pl.DataFrame({"mol_id": mol_ids.astype(np.uint32)}), on="mol_id", how="right",
                             maintain_order="right")
        assert st["formula"].null_count() == 0, "a pack molecule outside the corpus structures"
        m_formula = formula_counts(st["formula"].to_list())
        np.save(out / "m_formula.npy", m_formula)

        # Peaks: the top PEAKS of each spectrum, then their subformulas, in chunks straight into the files.
        n_raw = np.diff(spectra.peak_off)[rows]
        off = peak_offsets(spectra, rows)
        kept = np.diff(off)
        P = int(off[-1])
        np.save(out / "peak_off.npy", off)
        files = {k: np.lib.format.open_memmap(out / f"{k}.npy", "w+", dt, shape)
                 for k, dt, shape in (("p_mz", np.float32, (P,)), ("p_w", np.float32, (P,)), ("p_n", np.uint8, (P,)),
                                      ("p_alt", np.uint8, (P, ALTS, N_ELEMENTS)), ("p_err", np.int16, (P, ALTS)),
                                      ("p_kind", np.uint8, (P, ALTS)))}
        ad = spectra.adduct_id[rows]
        table = adduct_deltas(spectra.adducts)
        np.save(out / "adduct_deltas.npy", table)
        deltas = table[ad]
        hist = np.zeros(ALTS + 2, np.int64)  # peaks by subformulas that fit: 0..ALTS, more
        weight = np.zeros(2)  # peak weight in all, annotated
        for a in range(0, len(rows), CHUNK):
            b = min(a + CHUNK, len(rows))
            o = off[a:b + 1] - off[a]
            n = int(o[-1])
            mz, w = kept_peaks(spectra, rows[a:b], o)
            alt, err = np.zeros((n, ALTS, N_ELEMENTS), np.uint8), np.zeros((n, ALTS), np.int16)
            kind, fit = np.zeros((n, ALTS), np.uint8), np.zeros(n, np.uint8)
            annotate_spectra(m_formula[mol[a:b]], deltas[a:b], mz, o, alt, err, kind, fit)
            s = slice(int(off[a]), int(off[b]))
            for k, x in (("p_mz", mz), ("p_w", w), ("p_n", fit), ("p_alt", alt), ("p_err", err), ("p_kind", kind)):
                files[k][s] = x
            hist += np.bincount(np.minimum(fit, ALTS + 1), minlength=ALTS + 2)
            weight += [w.sum(), w[fit > 0].sum()]
            print(f"annotated {b}/{len(rows)} spectra, {time.monotonic() - start:.0f}s", flush=True)
        for f in files.values():
            f.flush()
        for k, x in acquisitions(spectra, rows).items():
            np.save(out / f"{k}.npy", x)
        np.save(out / "s_domain.npy", spectra.domain_id[rows].astype(np.int8))
        np.save(out / "s_charge.npy", spectra.adducts.charge[ad].astype(np.int8))
        np.save(out / "s_mol.npy", mol.astype(np.int32))
        np.save(out / "s_role.npy", role)
        pl.DataFrame({"spec_id": rows, "mol": mol.astype(np.int32), "role": role, "n_peaks": kept.astype(np.int32),
                      "n_raw_peaks": n_raw.astype(np.int32)}).write_parquet(out / "spectra.parquet")

        # Spellings of every molecule (a query's is a teacher-forced target, never a training row).
        train_mol = np.zeros(len(mol_ids), bool)
        train_mol[mol[(role & ROLE_TRAIN) > 0]] = True
        tasks = [(m, smiles, SPELLINGS) for m, smiles in zip(st["mol_id"].to_list(), st["smiles"].to_list(), strict=True)]
        tokens = vocab().tokens
        (out / "vocab.json").write_text(json.dumps({"tokens": tokens}) + "\n")
        spelled: dict[int, list[np.ndarray]] = {}
        has_canonical: set[int] = set()
        pool_usage = usage.Workers()
        with mp.get_context("forkserver").Pool(workers, _init_spell, (tokens,)) as pool:
            for mol_id, ids, canonical, used in pool.imap_unordered(_spell, tasks, chunksize=256):
                spelled[mol_id] = ids
                if canonical:
                    has_canonical.add(mol_id)
                pool_usage.add(used)
        counts = np.array([len(spelled.get(int(i), ())) for i in mol_ids])
        m_sp = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        flat = [ids for i in mol_ids for ids in spelled.get(int(i), ())]
        sp_off = np.concatenate([[0], np.cumsum([len(x) for x in flat])]).astype(np.int64)
        np.save(out / "sp_tok.npy", np.concatenate(flat) if flat else np.zeros(0, np.uint8))
        np.save(out / "sp_off.npy", sp_off)
        np.save(out / "m_sp.npy", m_sp)
        st.select("mol_id", "key", "formula", train=pl.Series(train_mol), spellings=pl.Series(counts.astype(np.int32)),
                  canonical=pl.col("mol_id").is_in(list(has_canonical)),
                  e180=pl.col("libs").list.contains("enveda-180")).write_parquet(out / "molecules.parquet")
        row_of = np.full(len(spectra), -1, np.int64)
        row_of[rows] = np.arange(len(rows))
        mol_of = {int(m): i for i, m in enumerate(mol_ids)}
        q = queries.with_columns(
            spectra=pl.col("spectra").map_elements(lambda s: [int(r) for r in row_of[np.asarray(s)] if r >= 0],
                                                   return_dtype=pl.List(pl.Int64)),
            mol=pl.col("mol_id").map_elements(lambda m: mol_of.get(int(m), -1), return_dtype=pl.Int64))
        q.write_parquet(out / "queries.parquet")

        held = structures.filter(pl.col("key").is_in(held_out_keys().tolist()))
        added = catalogued(q, st, has_canonical)
        first = [spelled[int(m)][0] for m in st["mol_id"].gather(added["mol"]).to_list()]  # the canonical spelling
        prior = build_prior(out, sample, held, workers, pool_usage, added, first, m_formula[added["mol"].to_numpy()])
        report = {"spectra": len(rows), "peaks": P, "molecules": len(mol_ids),
                  "roles": {k: int(((role & b) > 0).sum()) for k, b in (("train", ROLE_TRAIN), ("s1", ROLE_S1), ("eval", ROLE_EVAL))},
                  "train_molecules": int(train_mol.sum()), "train_molecules_spelled": int((counts[train_mol] > 0).sum()),
                  "query_molecules_spelled": int((counts[~train_mol] > 0).sum()), "molecules_with_canonical": len(has_canonical),
                  "spellings": int(counts.sum()), "queries_without_spectra": int((q["spectra"].list.len() == 0).sum()),
                  "peaks_by_fits": hist.tolist(), "annotated_weight_share": float(weight[1] / max(weight[0], 1e-9)),
                  "prior": prior, "sample": sample, "workers": workers, "peaks_kept": PEAKS, "alts": ALTS,
                  "seconds": time.monotonic() - start, "main": usage.process(), "pool": pool_usage.report()}
    report["scope"] = scope.report()
    (out / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def held_out_rows(structures: pl.DataFrame, held: pl.DataFrame, workers: int) -> np.ndarray:
    """Which of `structures` (smiles, formula) have a held-out metric key (`held`: key, smiles, formula of the
    held-out molecules). Tautomers share formula and skeleton, so only rows sharing the formula of a held-out
    molecule are looked at, and of those only the ones whose skeleton is one's get a key (`casmi.chem.keys_sharing`,
    through the project's skeleton and key stores)."""
    row_bytes = lambda f: np.ascontiguousarray(formula_counts(f)).view(f"V{2 * N_ELEMENTS}").ravel()  # noqa: E731
    rows = np.flatnonzero(np.isin(row_bytes(structures["formula"].to_list()), row_bytes(held["formula"].to_list())))
    keys = keys_sharing(structures["smiles"].gather(rows), held["smiles"], workers)
    out = np.zeros(len(structures), bool)
    out[rows] = np.isin(keys, held["key"].drop_nulls().cast(pl.Binary).to_numpy().astype(KEY)) & (keys != b"")
    return out


def catalogued(queries: pl.DataFrame, molecules: pl.DataFrame, has_canonical: set[int]) -> pl.DataFrame:
    """The query truths that are prior rows (mol: pack molecule row; key, set, pool, cls, np), one per structure: of
    the pack's queries (`mol` -1: no spectrum, so no molecule), those of a `CATALOGUED` class and the S1 queries
    whose key is a database row, with a canonical spelling. `np`: the database lists it as a natural product."""
    q = queries.select("set", "pool", "cls", pl.col("mol").cast(pl.Int64)).join(
        molecules.select("mol_id", "key").with_row_index("mol").with_columns(pl.col("mol").cast(pl.Int64)), on="mol",
        maintain_order="left")
    db = (pl.scan_parquet(DATABASE).filter(pl.col("ik14").is_in(q["key"].unique().implode()))
          .select(key="ik14", np=pl.col("in_coconut") | pl.col("in_lotus")).collect().unique("key"))
    q = q.join(db, on="key", how="left", maintain_order="left")
    q = q.filter(pl.col("cls").is_in(CATALOGUED) | ((pl.col("set") == "s1") & pl.col("np").is_not_null()),
                 pl.col("mol_id").is_in(list(has_canonical)))
    return q.unique("key", maintain_order=True).select(pl.col("mol").cast(pl.Int64), "key", "set", "pool", "cls",
                                                       pl.col("np").fill_null(False))


def build_prior(out: Path, sample: int, held: pl.DataFrame, workers: int, pool_usage: usage.Workers, added: pl.DataFrame,
                added_tokens: list[np.ndarray], added_formula: np.ndarray) -> dict:
    """The de novo corpus's usable rows as flat token ids (BOS..EOS), formula counts and the natural-product flag,
    then the catalogued truths (`added`, with their spellings BOS..EOS and formula counts)."""
    v = vocab()
    lf = pl.scan_parquet(PRIOR / "corpus.parquet").filter(~pl.col("excluded")).select("ik14", "formula", "np", "tokens", "smiles")
    if sample:
        lf = lf.head(sample * 4)
    t = lf.collect()
    leak = held_out_rows(t, held, workers)
    t = t.filter(~pl.Series(leak)).drop("smiles")
    assert t["tokens"].list.max().max() < len(v.tokens) <= 255
    lens = t["tokens"].list.len().to_numpy().astype(np.int64) + 2
    off = np.concatenate([[0], np.cumsum(lens)])
    tok = np.empty(int(off[-1]), np.uint8)
    tok[off[:-1]] = v.bos
    tok[off[1:] - 1] = v.eos
    body = np.ones(len(tok), bool)
    body[off[:-1]] = body[off[1:] - 1] = False
    tok[body] = t["tokens"].explode(empty_as_null=False).to_numpy().astype(np.uint8)
    assert not added["key"].is_in(t["ik14"].to_list()).any(), "a catalogued truth is already a corpus row"
    assert all(x[0] == v.bos and x[-1] == v.eos for x in added_tokens)
    tok = np.concatenate([tok, *added_tokens])
    off = np.concatenate([off, off[-1] + np.cumsum([len(x) for x in added_tokens], dtype=np.int64)])
    is_np = np.concatenate([t["np"].to_numpy(), added["np"].to_numpy()])
    np.save(out / "prior_tok.npy", tok)
    np.save(out / "prior_off.npy", off)
    np.save(out / "prior_formula.npy", np.concatenate([formula_counts(t["formula"].to_list()), added_formula]))
    np.save(out / "prior_np.npy", is_np)
    added.write_parquet(out / "prior_added.parquet")
    by = added.group_by("set", "pool", "cls").agg(n=pl.len(), np=pl.col("np").sum()).sort("set", "pool", "cls")
    return {"rows": len(is_np), "corpus_rows": len(t), "natural_products": int(is_np.sum()), "tokens": len(tok),
            "held_out_by_metric_key": int(leak.sum()), "catalogued_truths": by.to_dicts()}


def prior_keys(out: Path) -> pl.Series:
    """The prior rows' keys in row order: the corpus's usable rows' InChIKey14, then the catalogued truths' metric
    keys."""
    corpus = pl.scan_parquet(PRIOR / "corpus.parquet").filter(~pl.col("excluded")).select("ik14").collect()["ik14"]
    return pl.concat([corpus, pl.read_parquet(out / "prior_added.parquet", columns=["key"])["key"]]).alias("ik14")


def key_ids(keys: pl.Series) -> np.ndarray:
    """A 14-letter key as a uint64: its letters as base-26 digits, modulo 2^64 (26^14 is 3.5 x 2^64; equal keys
    give equal ids and unequal ones collide about once in 5e18 pairs)."""
    assert keys.null_count() == 0 and (keys.str.len_bytes() == 14).all(), "keys must be 14 letters"
    digits = np.frombuffer("".join(keys.to_list()).encode(), np.uint8).reshape(-1, 14).astype(np.uint64) - np.uint64(65)
    out = np.zeros(len(digits), np.uint64)
    for column in digits.T:
        out = out * np.uint64(26) + column
    return out


def write_index(out: Path, prior_keys: pl.Series) -> dict:
    """The prior rows grouped by formula, formulas by ascending mass, and the keys that tell a prior row from a
    molecule: what drawing a structure's rivals (its formula's other rows, the rows of formulas of about its mass)
    takes without a scan. `prior_keys`: the prior rows' InChIKey14. Reads the built pack; no chemistry."""
    from casmi.chem import ELEMENT_MASSES

    formula = np.load(out / "prior_formula.npy")
    assert len(prior_keys) == len(formula), "a key per prior row"
    distinct, inverse = np.unique(formula, axis=0, return_inverse=True)
    mass = distinct.astype(np.float64) @ np.asarray(ELEMENT_MASSES)
    by_mass = np.argsort(mass, kind="stable")
    rank = np.empty(len(by_mass), np.int64)
    rank[by_mass] = np.arange(len(by_mass))
    f = rank[inverse.ravel()]
    m_formula = np.load(out / "m_formula.npy")
    both = np.unique(np.concatenate([distinct[by_mass], m_formula]), axis=0, return_inverse=True)[1].ravel()
    where = np.full(both.max() + 1, -1, np.int64)
    where[both[: len(distinct)]] = np.arange(len(distinct))
    m_f = where[both[len(distinct):]]
    np.save(out / "f_formula.npy", distinct[by_mass])
    np.save(out / "f_mass.npy", mass[by_mass])
    np.save(out / "f_start.npy", np.concatenate([[0], np.cumsum(np.bincount(f, minlength=len(distinct)))]).astype(np.int64))
    np.save(out / "f_rows.npy", np.argsort(f, kind="stable").astype(np.int32))
    np.save(out / "prior_f.npy", f.astype(np.int32))
    np.save(out / "m_f.npy", m_f.astype(np.int32))
    np.save(out / "prior_key.npy", key_ids(prior_keys))
    np.save(out / "m_key.npy", key_ids(pl.read_parquet(out / "molecules.parquet", columns=["key"])["key"]))
    return {"formulas": len(distinct), "prior_rows": len(formula), "molecules": len(m_f),
            "molecules_with_prior_formula": int((m_f >= 0).sum())}


def build_index(out: Path) -> None:
    start = time.monotonic()
    build = json.loads((out / "build.json").read_text())
    assert not build["sample"] and build["prior"]["held_out_by_metric_key"] == 0, \
        "the pack's prior rows are not the corpus's usable rows in order, then the catalogued truths"
    report = write_index(out, prior_keys(out)) | {"seconds": time.monotonic() - start, "main": usage.process()}
    (out / "index.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


class FormulaIndex:
    """The pack's prior rows by formula (`build_index`), memory-mapped."""

    def __init__(self, path: Path):
        for k in ("f_formula", "f_mass", "f_start", "f_rows", "prior_f", "m_f", "prior_key", "m_key"):
            setattr(self, k.removeprefix("f_") if k.startswith("f_") else k, np.load(Path(path) / f"{k}.npy", mmap_mode="r"))


class WriterPack:
    """The store, memory-mapped: per spectrum arrays (`s_*`, `peak_off`), per peak arrays (`p_*`), per molecule
    (`m_formula`, the spelling ranges `m_sp`, `sp_off`, `sp_tok`), the prior rows and the query table.

    Under a `holdout` (`casmi.aligned.holdout`) the pack is the one the writer may train on: a held-out structure's
    spectra lose `ROLE_TRAIN` and its molecule `train`, `prior_held` marks the prior rows never to draw and
    `synth_held` those without synthesised spectra (a superset), and `queries` loses the held-out molecules' S1
    queries (the development read, which selects `best.pt`, never reads one). Without one both are all False."""

    def __init__(self, path: Path = OUT, holdout: Path | None = None):
        self.path = Path(path)
        load = lambda k: np.load(self.path / f"{k}.npy", mmap_mode="r")  # noqa: E731
        random_arrays = {"p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind", "prior_tok", "prior_formula"}
        for k in ("peak_off", "p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind", "s_adduct", "s_domain", "s_charge",
                  "s_ce", "s_pmz", "s_mol", "s_role", "adduct_deltas", "m_formula", "sp_tok", "sp_off", "m_sp", "prior_tok",
                  "prior_off", "prior_formula", "prior_np"):
            arr = load(k)
            if k in random_arrays and getattr(arr, "_mmap", None) is not None:
                arr._mmap.madvise(mmap.MADV_RANDOM)
            setattr(self, k, arr)
        self.molecules = pl.read_parquet(self.path / "molecules.parquet")
        self.queries = pl.read_parquet(self.path / "queries.parquet")
        self.build = json.loads((self.path / "build.json").read_text())
        from casmi.denovo.tokens import Vocab

        self.vocab = Vocab(tuple(json.loads((self.path / "vocab.json").read_text())["tokens"]))
        rows = len(self.prior_off) - 1
        self.guard = None
        guard_path = self.path / "fit_guard.json"
        self.holdout = None
        if guard_path.exists():
            from casmi.receipt import file_digest

            if holdout is not None:
                raise ValueError("a prepared writer fit already has a guard")
            self.guard = json.loads(guard_path.read_text())
            guarded = ("s_role.npy", "prior_held.npy", "molecules.parquet", "queries.parquet")
            if self.guard["format"] != 1 or any(
                    self.guard["overlays"][name] != file_digest(self.path / name) for name in guarded):
                raise ValueError("writer fit view does not bind its measured, query and prior exclusions")
            veto = load("prior_held")
            if veto.shape != (rows,) or veto.dtype != np.dtype(bool):
                raise ValueError("writer fit view has another prior row order")
            self.prior_held = self.synth_held = veto
            self.holdout = {"sha256": self.guard["cohort_sha256"], "path": str(guard_path)}
        else:
            self.prior_held, self.synth_held = np.zeros(rows, bool), np.zeros(rows, bool)
        if holdout is not None:
            self._hold_out(Path(holdout))

    def _hold_out(self, path: Path) -> None:
        from casmi.aligned.holdout import Holdout

        h = Holdout.read(path)
        held = np.isin(key_ids(self.molecules["key"]), h.structures)
        role = np.array(self.s_role)
        role[held[np.asarray(self.s_mol)]] &= np.uint8(~ROLE_TRAIN & 0xFF)
        self.s_role = role
        self.molecules = self.molecules.with_columns(train=pl.col("train") & ~pl.Series(held))
        prior_key = np.load(self.path / "prior_key.npy", mmap_mode="r")  # the formula index's (`write_index`)
        assert len(prior_key) == len(self.prior_off) - 1, "the pack's formula index is of other prior rows"
        self.prior_held = np.isin(prior_key, h.prior)
        self.synth_held = np.isin(prior_key, h.synth)
        # a held-out molecule's S1 query is never a development read (which selects best.pt); the evaluation queries
        # stay: training reads none, and their spectra counts shape the synthesised rows (`wdata.spectra_counts`)
        queries = self.queries.height
        self.queries = self.queries.filter((pl.col("set") != "s1") | ~pl.col("mol").is_in(np.flatnonzero(held).tolist()))
        self.holdout = {"path": str(path), "sha256": h.digest, "molecules": int(held.sum()),
                        "prior_rows": int(self.prior_held.sum()), "synth_rows": int(self.synth_held.sum()),
                        "queries": queries - self.queries.height}

    def train_spectra(self) -> tuple[np.ndarray, np.ndarray]:
        """Training molecules that have a spelling, as (mols, CSR offsets into `spectra`), and their training
        spectra (pack rows) grouped by molecule."""
        rows = np.flatnonzero((np.asarray(self.s_role) & ROLE_TRAIN) > 0)
        mol = np.asarray(self.s_mol)[rows]
        spelled = np.diff(np.asarray(self.m_sp)) > 0
        rows, mol = rows[spelled[mol]], mol[spelled[mol]]
        order = np.argsort(mol, kind="stable")
        mols, starts = np.unique(mol[order], return_index=True)
        self.train_rows = rows[order]
        return mols, np.concatenate([starts, [len(order)]]).astype(np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("build", "index"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--sample", type=int, default=0, help="profile: this many evenly spaced spectra, 4x as many prior rows")
    args = ap.parse_args()
    if args.stage == "index":
        build_index(args.out)
    else:
        build(args.out, min(args.workers, 8), args.sample)


if __name__ == "__main__":
    main()
