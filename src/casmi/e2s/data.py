"""E2S batches: per query its spectra (one trunk pass) and many copies of molecules under masks.

A batch of shape `E2SShape` has `queries` query slots, each with up to `spectra` spectra of one molecule (a
condition token and up to `peaks` peaks each, at fixed token offsets of the slot's row) and `copies` copies:
molecules of at most `atoms` heavy atoms, each corrupted under one mask (`casmi.e2s.flow`). Copy c belongs to
query slot c // copies. The candidate module reads, per query slot, `keys` of its tokens: every spectrum's
condition token and the `cross` most intense peaks over its spectra, each annotated against the slot's formula
(`casmi.inverse.annotate`: the subformulas a peak's mass allows). All copies of a slot share the formula, so the
annotation says nothing about which of them is the truth.

A copy's role (`c_role`) says how it is conditioned and what it is for:
  COND       sees its slot's spectra;
  TWINNED    as COND, and a later copy of the slot is its UNCOND twin (the same molecule, mask and input);
  JUDGE      a whole graph (nothing hidden) seen with the slot's spectra: the slot's molecule, or a wrong
             structure of its formula on its own atoms. No entry is predicted; the judge's heads say which of
             a slot's judge copies is the truth (in training the first of them: the model reads each copy by
             itself, so the place tells it nothing) and where a wrong one differs from it (`flow.WRONG`);
  EDIT       a wrong structure in the truth's atom order with the atoms where it differs hidden
             (`flow.edit_mask`), seen with the spectra: the truth's values are the targets;
  UNCOND     the spectrum dropped (classifier-free dropout): the denominator of the likelihood ratio. A twin
             pair's log-likelihood difference is the spectrum's information gain on that mask;
  STRUCTURE  a molecule that has no spectrum at all (a structure database sample, `casmi.e2s.wrongs`) under a
             training mask: its own condition token, never the denominator (red-team change D).
The roles that see the spectrum come first (`role < UNCOND`: `casmi.e2s.model`). A checkpoint records the roles
it was trained with (`ROLES_BEFORE_JUDGE` if it predates the record): `casmi.e2s.score.load_weights` maps its
role vectors by name.

Training (`TrainBatches`): a slot is a training molecule with some of its spectra, its copies that molecule
under `casmi.e2s.flow.training_mask`s, and with `judges`, `edits` and `structures` the copies of those roles.
Held-out structures (`Molecules.held_out`: every query's key, C1 included, and every key of
`train_excluded_mols.npy`) are in no training role; rival regions and wrong structures come from rivals that
are not held out either (`casmi.e2s.regions`, `casmi.e2s.wrongs`), and so do structure-only molecules.

Scoring (`ScoreBatches`): a slot is a (query, formula) group's spectra with some of its candidates, each under
the steps of its partition (`casmi.e2s.flow.partition`), in one role per pass; or each whole, once, as a JUDGE
copy (`JudgeBatches`). Tournament (`ContrastBatches`): a
slot is a query's spectra with pairs of its candidates, a pair as one copy of its first under their contrast
(`casmi.e2s.flow.contrast`) in both roles.

Every mask is made on the molecule in its canonical atom order (`casmi.e2s.graphs.canonical`), and a scored
candidate's masks from a random stream seeded by the molecule in that order: however a structure's SMILES is
written, it gets the same masks and so (the model following a relabelling of the atoms) the same score.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import IterableDataset, get_worker_info

from casmi.batchbuf import Fields, Layout, layout, views
from casmi.e2s.coupling import BUDGET, couple_tensors, permuted
from casmi.e2s.flow import (
    BLOCK,
    RIVAL,
    Corruption,
    FlowConfig,
    Mask,
    Regions,
    contrast,
    edit_mask,
    partition,
    training_mask,
    wrong_entries,
)
from casmi.e2s.graphs import OK, STATUS, Graphs, MolTensors, canonical
from casmi.inverse.annotate import N_ANN, annotate_spectrum, formula_counts, ion_deltas
from casmi.inverse.data import spectrum_peaks
from casmi.spectra import SpectrumStore
from casmi.training import eligible_spectra

ROOT = Path(__file__).resolve().parents[3]
STRUCTURES = ROOT / "data/corpus/structures.parquet"
ROLES = ("cond", "twinned", "judge", "edit", "uncond", "structure")
COND, TWINNED, JUDGE, EDIT, UNCOND, STRUCTURE = range(len(ROLES))
ROLES_BEFORE_JUDGE = ("cond", "twinned", "uncond", "structure")
LIT = range(UNCOND)  # the roles that read the spectrum (`casmi.e2s.model`: role < UNCOND)
MAX_QUERY_SPECTRA = 8  # spectra a training slot's molecule is taken to have, at most, before `select_spectra`


@dataclass(frozen=True)
class E2SShape:
    queries: int
    copies: int
    atoms: int
    spectra: int = 4
    peaks: int = 128
    cross: int = 64
    alt: bool = False  # copies carry alternative targets (`ContrastBatches`)

    @property
    def row_len(self) -> int:
        """Tokens of a query slot: spectrum j's condition token at j (1 + peaks), its peaks after it."""
        return self.spectra * (1 + self.peaks)

    @property
    def keys(self) -> int:
        """Tokens of a slot the candidate module reads: the condition tokens, then the cross peaks."""
        return self.spectra + self.cross

    @property
    def total(self) -> int:
        return self.queries * self.copies

    def record(self) -> dict:
        return asdict(self)

    def fields(self) -> Fields:
        Q, L, S, P, C, N = self.queries, self.row_len, self.queries * self.spectra, self.keys, self.total, self.atoms
        alt = {"atom_alt": (np.uint8, (C, N)), "pair_alt": (np.uint8, (C, N, N))} if self.alt else {}
        return alt | {
            # The spectrum trunk's inputs, as `casmi.inverse.data.pack_spectra` names them.
            "tok_mz": (np.float64, (Q, L)), "tok_int": (np.float32, (Q, L)), "tok_spec": (np.int16, (Q, L)),
            "tok_cond": (np.bool_, (Q, L)), "spec_tok": (np.int32, (S,)), "precursor_mz": (np.float64, (S,)),
            "ce": (np.float32, (S, 6)), "adduct_id": (np.int32, (S,)), "lib_id": (np.int32, (S,)),
            "domain_id": (np.int32, (S,)),
            # The tokens read by the candidate module (index into the slot's row) and their annotations.
            "x_tok": (np.int32, (Q, P)), "x_valid": (np.bool_, (Q, P)), "x_ann": (np.int16, (Q, P, N_ANN)),
            # Copies. `c_row`: what a copy scores (a candidate table row; -1 none), unused in training.
            "c_role": (np.uint8, (C,)), "c_kind": (np.uint8, (C,)), "c_atoms": (np.uint8, (C,)),
            "c_frac": (np.float32, (C,)), "c_weight": (np.float32, (C,)), "c_row": (np.int32, (C,)),
            "atom_in": (np.uint8, (C, N, 3)), "atom_out": (np.uint8, (C, N)),
            "pair_in": (np.uint8, (C, N, N)), "pair_out": (np.uint8, (C, N, N)),
        }

    def layout(self) -> tuple[Layout, int]:
        return layout(self.fields())

    def views(self, buf):
        return views(buf, self.layout()[0])

    def empty(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """A zeroed batch: its buffer and views, with no token in any spectrum and no copy scoring a row."""
        buf = np.zeros(self.layout()[1], np.uint8)
        v = self.views(buf)
        v["tok_spec"][:] = -1
        v["ce"][:] = np.nan
        v["c_row"][:] = -1
        return buf, v


COPY_FIELDS = ("c_kind", "c_atoms", "c_frac", "c_weight", "c_row", "atom_in", "atom_out", "pair_in", "pair_out")


def write_query(v: dict[str, np.ndarray], q: int, shape: E2SShape, spectra: SpectrumStore, spec_ids: list[int],
                formula: np.ndarray) -> None:
    """Query slot `q` of an empty batch: spectra `spec_ids` (at most `shape.spectra`) and their read tokens
    annotated against `formula` (element counts). A spectrum of an unknown adduct is left unannotated."""
    S, K, L = shape.spectra, shape.peaks, shape.row_len
    assert 0 < len(spec_ids) <= S
    formula = np.asarray(formula, np.int64)
    tokens, strength, owner = [], [], []
    for j, s in enumerate(spec_ids):
        mz, inten = spectrum_peaks(spectra, s, K)
        o, k, n = j * (1 + K), q * S + j, len(mz)
        v["tok_spec"][q, o : o + 1 + n] = k
        v["tok_cond"][q, o] = True
        v["tok_mz"][q, o + 1 : o + 1 + n] = mz
        v["tok_int"][q, o + 1 : o + 1 + n] = inten
        v["spec_tok"][k] = q * L + o
        v["precursor_mz"][k] = spectra.precursor_mz[s]
        v["ce"][k] = spectra.ce[s]
        v["adduct_id"][k], v["lib_id"][k], v["domain_id"][k] = spectra.adduct_id[s], spectra.lib_id[s], spectra.domain_id[s]
        v["x_tok"][q, j], v["x_valid"][q, j] = o, True
        tokens.append(o + 1 + np.arange(n))
        strength.append(inten)
        owner.append(np.full(n, j))
    tokens, strength, owner = np.concatenate(tokens), np.concatenate(strength), np.concatenate(owner)
    # The strongest peaks over the slot's spectra (each spectrum's intensities are relative to its base peak), in
    # token order; ties by token, so the choice is a function of the spectra alone.
    top = np.sort(np.argsort(-strength, kind="stable")[: shape.cross])
    v["x_tok"][q, S : S + len(top)] = tokens[top]
    v["x_valid"][q, S : S + len(top)] = True
    for j, s in enumerate(spec_ids):
        a = int(spectra.adduct_id[s])
        if a < 0:
            continue
        mine = np.flatnonzero(owner[top] == j)
        ann = np.zeros((1 + len(mine), N_ANN), np.int16)
        deltas = ion_deltas(int(spectra.adducts.charge[a]), float(spectra.adducts.carrier_mass[a]))
        annotate_spectrum(formula, float(spectra.precursor_mz[s]), v["tok_mz"][q, tokens[top[mine]]], deltas, ann)
        v["x_ann"][q, j] = ann[0]
        v["x_ann"][q, S + mine] = ann[1:]


def select_spectra(spectra: SpectrumStore, ids: np.ndarray, k: int) -> list[int]:
    """At most `k` of spectra `ids`, chosen to span what they were acquired under: the adducts take turns (in
    adduct order), and an adduct's share is spread evenly over its spectra in collision-energy order (the mean of
    a spectrum's energies; unknown last). A function of the set alone: the same in training and scoring."""
    ids = np.sort(np.asarray(ids, np.int64))
    if len(ids) <= k:
        return ids.tolist()
    ce = spectra.ce[ids]
    known = np.isfinite(ce)
    energy = np.where(known.any(1), np.where(known, ce, 0).sum(1) / np.maximum(known.sum(1), 1), np.inf)
    adduct = spectra.adduct_id[ids]
    groups = [ids[adduct == a][np.argsort(energy[adduct == a], kind="stable")] for a in np.unique(adduct)]
    share = [0] * len(groups)
    for i in range(k):  # terminates: the groups hold more than k spectra
        g = next(j for j in ((i + d) % len(groups) for d in range(len(groups))) if share[j] < len(groups[j]))
        share[g] += 1
    chosen = [g[np.round(np.linspace(0, len(g) - 1, n)).astype(int)] for g, n in zip(groups, share, strict=True)]
    return np.sort(np.concatenate(chosen)).tolist()


def training_spectra(spectra: SpectrumStore, cfg) -> np.ndarray:
    """Spectra a slot may hold (`cfg`: `min_peaks`, `max_abs_ppm`, `high_res_only`): eligible ones of singly
    charged known adducts (their peaks can be annotated)."""
    ok = eligible_spectra(spectra, None, cfg)
    adduct = np.maximum(spectra.adduct_id, 0)
    return ok & (spectra.adduct_id >= 0) & (np.abs(spectra.adducts.charge[adduct]) == 1)


class Molecules:
    """The corpus structures (`structures`) as E2S uses them, by mol id: their graphs, formulas and what they may
    be used for."""

    def __init__(self, splits: Path, structures: Path = STRUCTURES, graphs: Graphs | None = None, workers: int = 16):
        s = pl.read_parquet(structures, columns=["mol_id", "key", "smiles", "formula", "libs"])
        assert (s["mol_id"].to_numpy() == np.arange(s.height)).all(), f"{structures} is not indexed by mol id"
        self.graphs = graphs if graphs is not None else Graphs()
        self.rows = self.graphs.rows(s["smiles"], workers)
        # Heavy atoms of the structure's graph; 0 without one.
        self.atoms = np.where(self.graphs.status(self.rows) == STATUS.index(OK), self.graphs.atoms(self.rows), 0)
        self.formula = formula_counts(s["formula"].to_list())
        self.keys = s["key"].to_numpy()
        self.e180_only = s.select((pl.col("libs") == pl.lit(["enveda-180"])).fill_null(False)).to_series().to_numpy()
        self.held_out = np.isin(self.keys, held_out_keys(splits, structures))
        # Evaluation queries' structures: held out, and not validated on either (they are what is scored).
        self.queried = np.isin(self.keys, pl.read_parquet(splits / "queries.parquet", columns=["key"])["key"].to_numpy())


def held_out_keys(splits: Path, structures: Path = STRUCTURES) -> np.ndarray:
    """Keys no training role may hold: every query's (C1 included: their molecules are not in
    `train_excluded_mols.npy`) and every excluded molecule's (C2/C3 queries and the validation molecules)."""
    keys = pl.read_parquet(structures, columns=["key"])["key"]
    queries = pl.read_parquet(splits / "queries.parquet", columns=["key"])["key"]
    return np.unique(np.r_[queries.to_numpy(), keys.gather(np.load(splits / "train_excluded_mols.npy")).to_numpy()])


class TrainBatches(IterableDataset):
    """Each epoch's molecules (those of `groups`, mol id -> its usable spectra; those in `downsampled` a fresh
    `e180_share` of them each epoch) shuffled into batches by atom bucket: a molecule goes to the smallest shape of
    `shapes` (by `atoms`) that holds it. A slot is a molecule with up to `spectra` of its spectra
    (`select_spectra` of a random subset). Its copies, in this order: the molecule under training masks (the
    first `twins` TWINNED); with `judges`, the molecule whole and `judges` of its wrong structures (`wrongs`) as
    JUDGE copies; `edits` EDIT copies, each of one of its wrong structures; `structures` STRUCTURE copies of
    molecules of `pool` that fit the bucket and no smaller one; and the unconditional twins of the first
    `twins`. A judge or edit copy the molecule has no wrong structure for is one more copy under a training
    mask. With `judge_period` n, every n-th batch of an epoch (the first on) is instead of judge copies alone:
    each slot the molecule whole and as many of its wrong structures as the slot holds and it has (the rest of
    the slot empty). A bucket's molecules that do not fill a batch are dropped from the epoch, or with `whole`
    (validation: every molecule every time) make a batch with empty slots.

    The copies that read the spectrum are thus the first `lit(b)` of every slot of batch `b`, which is what the
    model is told (`casmi.e2s.model.E2SModel.forward`).

    Every batch draws from its own random stream, so a loader worker builds only its own batches and batches do
    not depend on the worker count. The training loop sets `epoch`, `skip` (batches already consumed in that
    epoch, for exact resumption) and `stop`."""

    def __init__(self, groups: dict[int, np.ndarray], mols: Molecules, spectra: SpectrumStore, regions: Regions | None,
                 shapes: list[E2SShape], flow: FlowConfig, twins: int, e180_share: float, seed: int, whole: bool = False,
                 judges: int = 0, edits: int = 0, structures: int = 0, wrongs=None, pool=None, judge_period: int = 0):
        self.judges, self.edits, self.structures, self.wrongs, self.pool = judges, edits, structures, wrongs, pool
        self.judge_period = judge_period
        others = (1 + judges if judges else 0) + edits + structures
        assert all(0 < twins <= s.copies - twins - others for s in shapes), "twins are copies of the first copies"
        assert len({s.copies for s in shapes}) == 1, "a slot's layout is that of every shape"
        assert wrongs is not None or not (judges or edits or judge_period), "judge and edit copies are of stored wrong structures"
        assert wrongs is None or wrongs.coupled or not edits, "an edit copy is a wrong structure coupled to the truth"
        assert pool is not None or not structures, "structure copies are drawn from a pool"
        self.groups, self.mols, self.spectra, self.regions = groups, mols, spectra, regions
        self.shapes = sorted(shapes, key=lambda s: s.atoms)
        self.flow, self.twins, self.seed, self.whole = flow, twins, seed, whole
        self.corruption = Corruption(flow)
        ids = np.array(sorted(groups))
        bucket = np.searchsorted([s.atoms for s in self.shapes], mols.atoms[ids])
        down = mols.e180_only[ids]
        # Per bucket: the molecules of every epoch, those sampled, and how many of the latter an epoch takes.
        self.kept = [ids[(bucket == b) & ~down] for b in range(len(self.shapes))]
        self.down = [ids[(bucket == b) & down] for b in range(len(self.shapes))]
        self.n_down = [round(e180_share * len(d)) for d in self.down]
        self.epoch, self.skip, self.stop = 0, 0, None
        self._order: tuple[int, list[tuple[int, np.ndarray]]] | None = None

    def __len__(self) -> int:
        return sum((len(k) + n + self.whole * (s.queries - 1)) // s.queries
                   for k, n, s in zip(self.kept, self.n_down, self.shapes, strict=True))

    def judging(self, b: int) -> bool:
        """Whether batch `b` of an epoch is of judge copies alone."""
        return bool(self.judge_period) and b % self.judge_period == 0

    def lit(self, b: int) -> int:
        """Of every slot of batch `b`, how many copies read the spectrum: its first."""
        copies = self.shapes[0].copies
        return copies if self.judging(b) else copies - self.structures - self.twins

    def order(self) -> list[tuple[int, np.ndarray]]:
        """The epoch's batches as (bucket, molecules), shuffled across buckets."""
        if self._order is None or self._order[0] != self.epoch:
            rng = np.random.default_rng((self.seed, self.epoch))
            batches = []
            for b, (kept, down, n, shape) in enumerate(zip(self.kept, self.down, self.n_down, self.shapes, strict=True)):
                mols = rng.permutation(np.r_[kept, rng.choice(down, n, replace=False)])
                full = len(mols) if self.whole else len(mols) - len(mols) % shape.queries
                batches += [(b, mols[i : i + shape.queries]) for i in range(0, full, shape.queries)]
            self._order = (self.epoch, [batches[i] for i in rng.permutation(len(batches))])
        return self._order[1]

    def build(self, b: int) -> tuple[int, np.ndarray]:
        """Batch `b` of the current epoch: its bucket and buffer."""
        bucket, chunk = self.order()[b]
        shape = self.shapes[bucket]
        rng = np.random.default_rng((self.seed, self.epoch, 1 + b))  # (seed, epoch) is the order's stream
        buf, v = shape.empty()
        M = shape.copies
        # The slot: U twins, the molecule whole with J wrong structures, E edit and S structure copies, the rest
        # the molecule under training masks.
        judging = self.judging(b)
        U, J, E, S = (0, M - 1, 0, 0) if judging else (self.twins, self.judges, self.edits, self.structures)
        others = (1 + J if J else 0) + E + S
        graphs = self.mols.graphs
        dense = graphs.dense(self.mols.rows[chunk], shape.atoms)

        def masked(c: int, t: MolTensors, mol: int | None = None) -> None:
            """Copy `c`: molecule `t` under a training mask (with a rival region of corpus structure `mol`)."""
            rank, _ = canonical(t)
            order = np.argsort(rank)
            rival = self.regions.draw(mol, len(t), rng) if mol is not None and self.regions is not None else None
            mask, kind = training_mask(t.bonds[order][:, order], self.flow, rng, None if rival is None else rival[order])
            self.corruption.write(v, c, t.element, t.hs, t.charge, t.bonds, mask.of_atoms(rank), rng)
            v["c_kind"][c] = kind

        for q, m in enumerate(chunk.tolist()):
            g = self.groups[m]
            # As a query: some of the molecule's spectra exist (queries have 1 to 7), `select_spectra` takes its pick.
            have = rng.choice(g, rng.integers(1, min(MAX_QUERY_SPECTRA, len(g)) + 1), replace=False)
            write_query(v, q, shape, self.spectra, select_spectra(self.spectra, have, shape.spectra), self.mols.formula[m])
            n = int(dense["atoms"][q])
            truth = MolTensors(*(dense[name][q, :n] for name in ("element", "charge", "hs")), dense["bonds"][q, :n, :n])
            c = q * M + M - U - others  # the first copy that is not the molecule under a training mask
            for i in range(q * M, c):
                masked(i, truth, m)
            spare = []  # judge and edit copies the molecule has no wrong structure for
            has = self.wrongs is not None and self.wrongs.count(m) > 0
            if J:
                drawn = self.wrongs.draw(m, J, rng) if has else []
                spare += range(c + bool(drawn) * (1 + len(drawn)), c + 1 + J)
                if drawn:
                    self.corruption.write(v, c, truth.element, truth.hs, truth.charge, truth.bonds, Mask.none(n), rng)
                    v["c_role"][c] = JUDGE
                for i, (row, perm) in enumerate(drawn, c + 1):
                    wrong = graphs.tensors(row)
                    self.corruption.write(v, i, wrong.element, wrong.hs, wrong.charge, wrong.bonds, Mask.none(len(wrong)), rng)
                    if perm is not None:
                        self.corruption.write_wrong(v, i, wrong_entries(truth, wrong, perm))
                    v["c_role"][i] = JUDGE
                c += 1 + J
            for i in range(c, c + E):
                if not has:
                    spare.append(i)
                    continue
                (row, perm), = self.wrongs.draw(m, 1, rng)
                seed = permuted(graphs.tensors(row), perm)
                self.corruption.write(v, i, truth.element, truth.hs, truth.charge, truth.bonds,
                                      edit_mask(truth, seed, self.flow, rng), rng, context=seed)
                v["c_role"][i], v["c_kind"][i] = EDIT, RIVAL
            if not judging:
                for i in spare:
                    masked(i, truth, m)
                spare = []
            c += E
            if S:
                rows = self.pool.draw(S, self.shapes[bucket - 1].atoms if bucket else 0, shape.atoms, rng)
                for i, row in enumerate(rows.tolist(), c):
                    masked(i, graphs.tensors(row))
                    v["c_role"][i] = STRUCTURE
            first, twin = slice(q * M, q * M + U), slice((q + 1) * M - U, (q + 1) * M)
            for name in COPY_FIELDS:
                v[name][twin] = v[name][first]
            v["c_role"][first], v["c_role"][twin] = TWINNED, UNCOND
            v["c_weight"][q * M : (q + 1) * M] = 1.0
            v["c_weight"][spare] = 0.0  # written by nothing
        return bucket, buf

    def __iter__(self):
        info = get_worker_info()
        for b in range(self.skip, len(self) if self.stop is None else self.stop):
            if info is None or (b - self.skip) % info.num_workers == info.id:
                bucket, buf = self.build(b)
                yield {"index": b, "bucket": bucket, "lit": self.lit(b), "buf": torch.from_numpy(buf)}


def score_table(table: pl.DataFrame, graphs: Graphs, atoms: int, workers: int = 16) -> pl.DataFrame:
    """A candidate table (`qid`, `formula`, `smiles`, ...) with `row` (its index), `graph` (the structure's graph
    cache row) and `n_atoms` (0: no graph, or more than `atoms` heavy atoms: not scored)."""
    rows = graphs.rows(table["smiles"], workers)
    n = np.where(graphs.status(rows) == STATUS.index(OK), graphs.atoms(rows), 0)
    return table.with_row_index("row").with_columns(pl.Series("graph", rows), pl.Series("n_atoms", np.where(n <= atoms, n, 0)))


def by_bucket(table: pl.DataFrame, shapes: list[E2SShape]) -> list[tuple[E2SShape, pl.DataFrame]]:
    """A `score_table` per shape (ascending `atoms`): each row scored in the smallest shape that holds it."""
    lows = [0] + [s.atoms for s in shapes[:-1]]
    return [(s, table.with_columns(n_atoms=pl.when(pl.col("n_atoms").is_between(lo + 1, s.atoms)).then("n_atoms").otherwise(0)))
            for lo, s in zip(lows, shapes, strict=True)]


def swap_donors(queries: pl.DataFrame, seed: int = 0) -> dict[int, int]:
    """For the spectrum-swap control (docs/validation.md): each query's donor, another query of another
    structure whose spectra stand in for its own. Formula-matched where a query of its formula exists (a random
    one), else mass-matched (the nearest neutral mass)."""
    rng = np.random.default_rng(seed)
    qid, key, formula, mass = (queries[c].to_numpy() for c in ("qid", "key", "formula", "mass"))
    donors = {}
    for i in range(len(qid)):
        other = key != key[i]
        same = np.flatnonzero(other & (formula == formula[i]))
        j = rng.choice(same) if len(same) else np.flatnonzero(other)[np.abs(mass[other] - mass[i]).argmin()]
        donors[int(qid[i])] = int(qid[j])
    return donors


def read_spectra(spectra: SpectrumStore, ids: list[int], slot: int, usable: np.ndarray | None) -> tuple[list[int], bool]:
    """The spectra a query with spectra `ids` is read through in a slot of `slot` spectra: its `usable` ones (bool
    per spectrum) if it has any, else all of them (then the flag is False), `select_spectra`'s pick of those."""
    ids = np.asarray(ids, np.int64)
    ok = usable is None or bool(usable[ids].any())
    return select_spectra(spectra, ids[usable[ids]] if ok and usable is not None else ids, slot), ok


class ScoreBatches(IterableDataset):
    """A candidate table's scored rows (`score_table`) as batches: each (query, formula) group's candidates in
    slots of the query's spectra, a candidate under each step of its partition (`casmi.e2s.flow.partition`: every
    entry scored in exactly one) as copies of `role`. A copy's `c_row` is its candidate's table row, so summing a
    row's copies gives its log-likelihood under that role.

    A candidate's masks are a function of its structure (and `seed`), so one structure has the same masks in
    every group, pass, role and donor assignment: an UNCOND pass over each structure once serves all of its rows.
    `donors` (`swap_donors`): the query whose spectra each query is given. `usable` (bool per spectrum, e.g.
    `training_spectra`): a query is read through its usable spectra if it has any, else through all of them
    (`unusable`: the queries that are). `lit`: of every slot, how many copies read the spectrum (all or none)."""

    def __init__(self, table: pl.DataFrame, queries: pl.DataFrame, graphs: Graphs, spectra: SpectrumStore,
                 shape: E2SShape, flow: FlowConfig, role: int = COND, donors: dict[int, int] | None = None,
                 seed: int = 0, usable: np.ndarray | None = None):
        self.graphs, self.spectra, self.shape, self.flow, self.role, self.seed = graphs, spectra, shape, flow, role, seed
        self.corruption = Corruption(flow)
        self.lit = shape.copies if role in LIT else 0
        per_slot = shape.copies // self.copies_each()
        assert per_slot > 0, f"a slot of {shape.copies} copies does not hold a candidate's {self.copies_each()}"
        spec = dict(zip(queries["qid"].to_list(), queries["spectra"].to_list(), strict=True))
        scored = table.filter(pl.col("n_atoms") > 0)
        self.row, self.graph = scored["row"].to_numpy(), scored["graph"].to_numpy()
        groups = scored.with_row_index("i").group_by("qid", "formula", maintain_order=True).agg("i")
        self.formula = formula_counts(groups["formula"].to_list())
        # Slots: (group, the query's spectra, candidates as indices into the scored rows).
        self.slots, self.unusable = [], set()
        for g, (qid, members) in enumerate(zip(groups["qid"].to_list(), groups["i"].to_list(), strict=True)):
            ids, ok = read_spectra(spectra, spec[donors[qid] if donors is not None else qid], shape.spectra, usable)
            if not ok:
                self.unusable.add(qid)
            self.slots += [(g, ids, members[i : i + per_slot]) for i in range(0, len(members), per_slot)]

    def __len__(self) -> int:
        return -(-len(self.slots) // self.shape.queries)

    def copies_each(self) -> int:
        """Copies a candidate takes."""
        return self.flow.parts

    def write(self, v: dict[str, np.ndarray], c: int, i: int, t: MolTensors) -> None:
        """Scored row `i` (the structure `t`) as the copies from `c` on."""
        rank, digest = canonical(t)
        order = np.argsort(rank)
        rng = np.random.default_rng((self.seed, digest))
        for p, (hidden, scored) in enumerate(partition(t.bonds[order][:, order], self.flow, rng), c):
            self.corruption.write(v, p, t.element, t.hs, t.charge, t.bonds, hidden.of_atoms(rank), rng, scored.of_atoms(rank))
            v["c_role"][p], v["c_kind"][p], v["c_weight"][p], v["c_row"][p] = self.role, BLOCK, 1.0, self.row[i]

    def build(self, b: int) -> np.ndarray:
        shape = self.shape
        buf, v = shape.empty()
        for q, (g, spec, members) in enumerate(self.slots[b * shape.queries : (b + 1) * shape.queries]):
            write_query(v, q, shape, self.spectra, spec, self.formula[g])
            dense = self.graphs.dense(self.graph[members], shape.atoms)
            for k, i in enumerate(members):
                n = int(dense["atoms"][k])
                self.write(v, q * shape.copies + k * self.copies_each(), i, MolTensors(
                    *(dense[name][k, :n] for name in ("element", "charge", "hs")), dense["bonds"][k, :n, :n]))
        return buf

    def __iter__(self):
        info = get_worker_info()
        for b in range(len(self)):
            if info is None or b % info.num_workers == info.id:
                yield {"index": b, "buf": torch.from_numpy(self.build(b))}


class JudgeBatches(ScoreBatches):
    """A candidate table's scored rows as JUDGE copies: each candidate whole, once, with its query's spectra
    (`donors`: another's), `shape.copies` candidates to a slot. `truth` (per value of the table's `row`, the
    graph cache row of the structure it is to be told from; -1: none): the copy carries where it differs from that structure
    (`casmi.e2s.flow.WRONG`) under a coupling found in the loader workers in `rounds` rounds
    (`casmi.e2s.wrongs`): what validation reads the error heads against. A row the coupling cannot compare with its truth carries nothing."""

    def __init__(self, table: pl.DataFrame, queries: pl.DataFrame, graphs: Graphs, spectra: SpectrumStore,
                 shape: E2SShape, flow: FlowConfig, donors: dict[int, int] | None = None, seed: int = 0,
                 usable: np.ndarray | None = None, truth: np.ndarray | None = None, rounds: int = 2):
        super().__init__(table, queries, graphs, spectra, shape, flow, JUDGE, donors, seed, usable)
        self.rounds = rounds
        self.truth = None if truth is None else truth[self.row]

    def copies_each(self) -> int:
        return 1

    def write(self, v: dict[str, np.ndarray], c: int, i: int, t: MolTensors) -> None:
        rng = np.random.default_rng((self.seed, int(self.row[i])))
        self.corruption.write(v, c, t.element, t.hs, t.charge, t.bonds, Mask.none(len(t)), rng)
        v["c_role"][c], v["c_weight"][c], v["c_row"][c] = JUDGE, 1.0, self.row[i]
        if self.truth is not None and self.truth[i] >= 0:
            truth = self.graphs.tensors(int(self.truth[i]))
            try:
                perm = couple_tensors(truth, t, rng=rng, rounds=self.rounds).perm
            except ValueError:  # not the same atoms
                return
            self.corruption.write_wrong(v, c, wrong_entries(truth, t, perm))


def write_contrast(v: dict[str, np.ndarray], c: int, twin: int, corruption: Corruption, target: MolTensors,
                   rival: MolTensors, rng: np.random.Generator) -> bool:
    """Copies `c` (COND) and `twin` (UNCOND) of a batch with alternative targets: `target` under its contrast
    with `rival` (in its atom order), `rival`'s values the alternative. False (nothing written) if the two do not
    differ."""
    hidden, scored = contrast(target, rival)
    if not len(scored):
        return False
    corruption.write(v, c, target.element, target.hs, target.charge, target.bonds, hidden, rng, scored)
    corruption.write_alt(v, c, rival, scored)
    v["c_kind"][c], v["c_weight"][c] = RIVAL, 1.0
    for name in (*COPY_FIELDS, "pair_alt", "atom_alt"):
        v[name][twin] = v[name][c]
    v["c_role"][c], v["c_role"][twin] = COND, UNCOND
    return True


class ContrastBatches(IterableDataset):
    """Pairs of a candidate table's rows (`score_table`; `pairs` (P, 2) table rows, both of one query and
    formula; those whose first row is scored in the table, `n_atoms` > 0) as batches: a slot is the query's
    spectra with `shape.copies` / 2 of its pairs, each pair (a, b) as two copies of a, with the spectrum (the
    slot's first half: its `lit` copies) and without (the other half, in the same order), under the contrast of a with b (`casmi.e2s.flow.contrast`) coupled to a's atoms
    (`casmi.e2s.coupling.couple_tensors`, `budget` seconds). `c_row` is the pair's index in `pairs`; a pair of
    two drawings of one structure, or of two that are not the same atoms, has no copy.

    Under one coupling, what a pair's copies give (`casmi.e2s.score.contrast_sums`) is the negative of what the
    reversed pair's would, so a pair is run in one direction; any coupling gives a valid comparison, a worse one
    only hides more. The coupling is found in the loader workers."""

    def __init__(self, table: pl.DataFrame, pairs: np.ndarray, queries: pl.DataFrame, graphs: Graphs,
                 spectra: SpectrumStore, shape: E2SShape, flow: FlowConfig, seed: int = 0,
                 usable: np.ndarray | None = None, budget: float = BUDGET):
        assert shape.alt and shape.copies % 2 == 0, "a pair is two copies with alternative targets"
        self.graphs, self.spectra, self.shape, self.seed, self.budget = graphs, spectra, shape, seed, budget
        self.corruption = Corruption(flow)
        self.lit = shape.copies // 2
        self.pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
        self.graph = table["graph"].to_numpy()[self.pairs]
        mine = np.flatnonzero(table["n_atoms"].to_numpy()[self.pairs[:, 0]] > 0)
        first = table[self.pairs[mine, 0]].select("qid", "formula").with_columns(p=pl.Series(mine, dtype=pl.Int64))
        groups = first.group_by("qid", "formula", maintain_order=True).agg("p")
        formula = formula_counts(groups["formula"].to_list())
        spec = dict(zip(queries["qid"].to_list(), queries["spectra"].to_list(), strict=True))
        # Slots: (formula, the query's spectra, pairs as indices into `pairs`).
        self.slots, per_slot = [], shape.copies // 2
        for g, (qid, members) in enumerate(zip(groups["qid"].to_list(), groups["p"].to_list(), strict=True)):
            ids, _ = read_spectra(spectra, spec[qid], shape.spectra, usable)
            self.slots += [(formula[g], ids, members[i : i + per_slot]) for i in range(0, len(members), per_slot)]

    def __len__(self) -> int:
        return -(-len(self.slots) // self.shape.queries)

    def build(self, b: int) -> np.ndarray:
        shape = self.shape
        buf, v = shape.empty()
        for q, (formula, spec, members) in enumerate(self.slots[b * shape.queries : (b + 1) * shape.queries]):
            write_query(v, q, shape, self.spectra, spec, formula)
            for k, p in enumerate(members):
                a, r = (self.graphs.tensors(int(g)) for g in self.graph[p])
                rng = np.random.default_rng((self.seed, *self.pairs[p].tolist()))
                try:
                    perm = couple_tensors(a, r, self.budget, rng).perm
                except ValueError:  # not the same atoms: no bijection to contrast under
                    continue
                c = q * shape.copies + k
                if write_contrast(v, c, c + self.lit, self.corruption, a, permuted(r, perm), rng):
                    v["c_row"][[c, c + self.lit]] = p
        return buf

    def __iter__(self):
        info = get_worker_info()
        for b in range(len(self)):
            if info is None or b % info.num_workers == info.id:
                yield {"index": b, "buf": torch.from_numpy(self.build(b))}
