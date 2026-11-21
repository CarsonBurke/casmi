"""The served roster: one candidate object, built the same way for training bags, held panels, the internal eval
and the Kaggle test, that every scorer trains and reads on (design: data/tmp/roster_20261120/DESIGN.md on the
roster branch; registry: docs/data.md "Served roster").

Serving retrieves every database structure within `PPM` of a bag's median neutral mass (`eval.candidates`), adds
library-only structures and one-edit products of natural-product seeds in that window, writes with c2, and (before
any cut) scores them all. The catalogue part is a pure function of the mass, and `data/e2s/isomers` orders formula
groups by mass, so a bag's catalogue roster is two row ranges of that store: its +-`PPM` window and its truth
formula. Nothing per (bag, row) is materialised: 404k training bags x a median 2,103 formula identities would be
1.7G rows. Rows are isomer-store rows, which are also graph_drawn sids and DigestStore ids; a row's metric identity
is `ident[row]`.

    roster = Roster.open()
    q = roster.queries("train")                       # trainable bags: guard, embargo and eval-held scans removed
    c = roster.catalogue(qid, scope="formula")        # isomer rows (representatives), truth flag, roles
    s = roster.sampler("formula")                     # exact-probability negative draws
    rows, logq = s.draw(qids, k, rng)

Roles (`roles.npy`, per isomer row, set on every row of an identity) are labels and exclusions, never model input,
except through `Catalogue.in_library`, which is serving's in_library feature rebuilt per bag: a training bag's truth
is in the library only when its owner has another acquisition there (`truth_in_library`), as a served C1 truth is.
Reading MEASURED or PANEL_TRUTH directly teaches "measured means truth".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi.e2s.isomers import IsomerStore

ROOT = Path(__file__).resolve().parents[3]
ROSTER = ROOT / "data/roster/v1"
POPULATIONS = ("train", "enveda", "np", "eval", "test")

PPM = 10.0  # served `casmi.submit --ppm`
# Libraries measured on the test's instrument. Every other library's precursors are partly or wholly computed from
# the structure (pluskal 72% of bags under 0.1 ppm, msdial 68%, spectraverse 63%; riken, mona and massbank are
# mixtures), so their bags' masses are replaced (`window_masses`), as served eval does for all of `pub`
# (`eval.candidates.eval_masses`).
MEASURED_LIBS = ("enveda-180", "enveda-np-examples")

# Role bits (`roles.npy`, uint16).
GUARD = 1  # a series-guard-v2 held structure (`casmi.data.held_panels`): never a training positive or negative
EMBARGO = 2  # the Enveda external panel's keys and every row of its formulas
MEASURED = 4  # a corpus owner with a trainable scan: the positive of some training bag
PANEL_TRUTH = 8  # the truth of an enveda, np, eval or test query
LEGACY = 16  # the old split's held-out structures (`data/e2s/isomers/masks/splits/held_out`): v3 dev and val
C3_ABSENT = 32  # an eval C3 truth: eval removes it from every eval list
LIBRARY = 64  # a structure of the served reference library (`data/library`): what serving's in_library reads
LIBRARY_TRAIN = 128  # ... with a library scan a training bag may read (none series-guard or eval held)
C2_PRIOR = 256  # in the served c2's structure prior (`data/aligned/wpack2/prior_key.npy`): the writer saw it
LIBRARY_EVAL = 512  # ... in the library served eval read (`eval.library.eval_library`: no C2/C3 truth's scans)
ROLE_NAMES = {"guard": GUARD, "embargo": EMBARGO, "measured": MEASURED, "panel_truth": PANEL_TRUTH,
              "legacy": LEGACY, "c3_absent": C3_ABSENT, "library": LIBRARY, "library_train": LIBRARY_TRAIN,
              "c2_prior": C2_PRIOR, "library_eval": LIBRARY_EVAL}
LIBRARY_BIT = {"train": LIBRARY_TRAIN, "eval": LIBRARY_EVAL}  # the in_library bit a population reads (else LIBRARY)
NEVER_TRAIN = GUARD | EMBARGO
# What a training negative excludes by default: the contract's rows, plus the old split's held-out structures,
# because the internal eval (v3 dev) is still read, plus eval's C3 truths, which serving's catalogue lacks.
TRAIN_EXCLUDE = NEVER_TRAIN | LEGACY | C3_ABSENT


def windows(group_mass: np.ndarray, mass: np.ndarray, ppm: float = PPM) -> tuple[np.ndarray, np.ndarray]:
    """Formula groups lo:hi whose mass lies in [mass(1 - ppm), mass(1 + ppm)], both ends included as in served
    retrieval's `BETWEEN`. NaN masses give empty windows."""
    mass = np.asarray(mass, np.float64)
    lo = np.searchsorted(group_mass, mass * (1 - ppm * 1e-6), side="left")
    hi = np.searchsorted(group_mass, mass * (1 + ppm * 1e-6), side="right")
    bad = ~np.isfinite(mass)
    lo[bad] = hi[bad] = 0
    return lo, hi


def _splitmix(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def window_masses(query_mass: np.ndarray, truth_mass: np.ndarray, replace: np.ndarray, ids: np.ndarray,
                  errors: np.ndarray, epoch: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The mass each bag's window is centred on, and whether it was replaced.

    A bag whose precursors may be computed from its structure (`replace`: its library is not one of
    `MEASURED_LIBS`) would put its truth nearer the window's centre than the test instrument does. Its mass becomes
    truth_mass x (1 + e), e one of `errors` (signed ppm of measured bags on the test instrument), picked by a hash
    of the bag's integer id and `epoch`: a rebuild gives the same window, another epoch redraws it. Bags without a
    truth mass keep `query_mass`. A consumer that reads precursor m/z moves each scan's by the same neutral shift
    (mass - query_mass) / |charge|, so spectra and window agree."""
    errors = np.sort(np.asarray(errors, np.float64))
    # A precursor more than PPM from its truth is wrong, not computed: serving would miss the truth, and so does the
    # roster.
    near = np.abs(query_mass - truth_mass) <= truth_mass * PPM * 1e-6
    swap = np.isfinite(truth_mass) & np.asarray(replace, bool) & near
    salt = _splitmix(np.full(len(ids), epoch, np.uint64))
    pick = errors[(_splitmix(np.asarray(ids, np.uint64) ^ salt) % np.uint64(len(errors))).astype(np.int64)]
    return np.where(swap, truth_mass * (1 + pick * 1e-6), query_mass), swap


@njit(cache=True)
def _excluded_reps(roles, group_off, group_rep, groups, mask):
    out = np.zeros(len(groups), np.int64)
    for i in range(len(groups)):
        g = groups[i]
        lo = group_off[g]
        n = 0
        for r in range(lo, lo + group_rep[g]):
            if roles[r] & mask:
                n += 1
        out[i] = n
    return out


@njit(cache=True)
def _draw_formula(starts, reps, truth, roles, mask, k, seed, out):
    """k uniform representatives (with replacement) of each bag's formula, none masked and none the truth's
    identity; -1 where 64 k tries found fewer (a formula with no allowed row)."""
    state = np.uint64(seed)
    for i in range(len(starts)):
        n = reps[i]
        got = 0
        tries = 0
        while got < k and tries < 64 * k and n > 0:
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            r = starts[i] + np.int64((state >> np.uint64(33)) % np.uint64(n))
            tries += 1
            if r == truth[i] or roles[r] & mask:
                continue
            out[i, got] = r
            got += 1
        for j in range(got, k):
            out[i, j] = -1


@njit(cache=True)
def _draw_window(cum_lo, cum_hi, rep_cum, group_off, truth, roles, mask, k, seed, out):
    """k uniform identities of each bag's window: u uniform over the window's representatives, its group by
    binary search on the cumulative representative counts."""
    state = np.uint64(seed)
    for i in range(len(cum_lo)):
        n = cum_hi[i] - cum_lo[i]
        got = 0
        tries = 0
        while got < k and tries < 64 * k and n > 0:
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u = cum_lo[i] + np.int64((state >> np.uint64(33)) % np.uint64(n))
            g = np.searchsorted(rep_cum, u, side="right") - 1
            r = group_off[g] + (u - rep_cum[g])
            tries += 1
            if r == truth[i] or roles[r] & mask:
                continue
            out[i, got] = r
            got += 1
        for j in range(got, k):
            out[i, j] = -1


@dataclass(frozen=True)
class Catalogue:
    """One bag's catalogue roster: isomer rows (identity representatives), the truth flag, the rows' roles, and
    in_library as serving computes it for this bag (training bags read LIBRARY_TRAIN, the truth its bag's
    `truth_in_library`)."""

    rows: np.ndarray
    is_truth: np.ndarray
    roles: np.ndarray
    in_library: np.ndarray


class Sampler:
    """Uniform negative identities from a bag's catalogue roster, drawn with replacement, with the exact probability
    of each draw
    (sampled softmax needs log q). `scope` "formula": the truth formula's representatives; "window": every
    representative of the +-PPM window, across formulas. Rows with a role in `exclude` and the truth's identity are
    never drawn; q = 1 / (allowed rows) per draw, the allowed count exact (a pass over the bag groups' roles)."""

    def __init__(self, roster: Roster, scope: str, exclude: int = TRAIN_EXCLUDE):
        if scope not in ("formula", "window"):
            raise ValueError(f"scope is formula or window, not {scope!r}")
        self.roster, self.scope, self.exclude = roster, scope, exclude
        q, s = roster.table, roster.store
        self.truth = q["truth_row"].to_numpy()
        truth_rep = (self.truth >= 0) & ~self._masked(self.truth)
        if scope == "formula":
            g = q["tgroup"].to_numpy()
            ok = g >= 0
            self.starts = np.where(ok, s.group_off[np.maximum(g, 0)], 0).astype(np.int64)
            self.reps = np.where(ok, s.group_rep[np.maximum(g, 0)], 0).astype(np.int64)
            excl = np.zeros(len(g), np.int64)
            ug, inv = np.unique(g[ok], return_inverse=True)
            excl[ok] = _excluded_reps(roster.roles, s.group_off, s.group_rep, ug, exclude)[inv]
            inside = truth_rep & (self.truth >= self.starts) & (self.truth < self.starts + self.reps)
        else:
            lo, hi = q["win_lo"].to_numpy(), q["win_hi"].to_numpy()
            cum = roster.rep_cum
            self.cum_lo, self.cum_hi = cum[lo], cum[hi]
            self.reps = self.cum_hi - self.cum_lo
            per_group = np.zeros(len(s.group_rep), np.int64)
            used = np.zeros(len(s.group_rep) + 1, np.int64)
            np.add.at(used, lo, 1)
            np.add.at(used, hi, -1)
            groups = np.flatnonzero(np.cumsum(used)[:-1] > 0)
            per_group[groups] = _excluded_reps(roster.roles, s.group_off, s.group_rep, groups, exclude)
            excl_cum = np.concatenate([[0], np.cumsum(per_group)])
            excl = excl_cum[hi] - excl_cum[lo]
            tg = s.group_of(np.maximum(self.truth, 0))
            inside = truth_rep & (tg >= lo) & (tg < hi)
        self.allowed = self.reps - excl - inside

    def _masked(self, rows: np.ndarray) -> np.ndarray:
        return (self.roster.roles[np.maximum(rows, 0)] & self.exclude) != 0

    def logq(self, qids: np.ndarray) -> np.ndarray:
        """log inclusion probability of one uniform draw for each bag (-inf where nothing is allowed)."""
        n = self.allowed[qids].astype(np.float64)
        with np.errstate(divide="ignore"):
            return np.where(n > 0, -np.log(np.maximum(n, 1)), -np.inf)

    def draw(self, qids: np.ndarray, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """(len(qids), k) rows and each bag's log q. A slot is -1 where 64 k tries found no allowed row (a bag
        whose rows are mostly masked); q stays exact for the slots filled."""
        qids = np.asarray(qids, np.int64)
        out = np.empty((len(qids), k), np.int64)
        seed = int(rng.integers(1, 2**63))
        if self.scope == "formula":
            _draw_formula(self.starts[qids], self.reps[qids], self.truth[qids], self.roster.roles, self.exclude, k,
                          seed, out)
        else:
            s = self.roster.store
            _draw_window(self.cum_lo[qids], self.cum_hi[qids], self.roster.rep_cum, s.group_off, self.truth[qids],
                         self.roster.roles, self.exclude, k, seed, out)
        return out, self.logq(qids)


class Roster:
    """A built roster directory, memory-mapped, against the isomer store build it was made from."""

    def __init__(self, path: Path | str = ROSTER, store: IsomerStore | None = None):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.store = store if store is not None else IsomerStore.open(unmasked=True)
        if self.store.meta["build"] != self.manifest["isomer_build"]:
            raise ValueError(f"{self.path} indexes another build of the isomer store; rebuild the roster")
        self.roles = np.load(self.path / "roles.npy", mmap_mode="r")
        if self.roles.shape != (len(self.store),):
            raise ValueError("roles.npy is not a mask over this store's rows")
        self.table = pl.read_parquet(self.path / "queries.parquet")
        if not (self.table["qid"].to_numpy() == np.arange(self.table.height)).all():
            raise ValueError("queries.parquet must hold qids 0..n-1 in order")

    @classmethod
    def open(cls, path: Path | str = ROSTER, store: IsomerStore | None = None) -> Roster:
        return cls(path, store)

    @cached_property
    def rep_cum(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.store.group_rep, dtype=np.int64)])

    def queries(self, pop: str | None = None, *, legacy: bool = False, rehearsal: bool = False) -> pl.DataFrame:
        """A population's bags. Training bags of the old split's held-out molecules (`legacy_heldout`: the
        internal eval's C2/C3 truths and validation structures) are left out unless `legacy`, and those whose owner
        is a truth of the local test rehearsal (whose scans copy theirs) unless `rehearsal`."""
        q = self.table if pop is None else self.table.filter(pl.col("pop") == pop)
        if pop == "train":
            if not legacy:
                q = q.filter(~pl.col("legacy_heldout"))
            if not rehearsal:
                q = q.filter(~pl.col("rehearsal_copy"))
        return q

    def catalogue(self, qid: int, scope: str = "formula", exclude: int | None = None) -> Catalogue:
        """One bag's catalogue roster as identity representatives. `exclude` defaults to `TRAIN_EXCLUDE` for a
        training bag and to C3_ABSENT for an eval bag (eval removes its C3 truths from every list); panels and
        the test keep every row."""
        q = self.table.row(qid, named=True)
        if exclude is None:
            exclude = {"train": TRAIN_EXCLUDE, "eval": C3_ABSENT}.get(q["pop"], 0)
        s = self.store
        if scope == "formula":
            groups = [q["tgroup"]] if q["tgroup"] >= 0 else []
        elif scope == "window":
            groups = range(q["win_lo"], q["win_hi"])
        else:
            raise ValueError(f"scope is formula or window, not {scope!r}")
        rows = np.concatenate([np.arange(s.group_off[g], s.group_off[g] + s.group_rep[g]) for g in groups]
                              or [np.zeros(0, np.int64)])
        roles = np.asarray(self.roles[rows])
        truth = rows == q["truth_row"]
        keep = ((roles & exclude) == 0) | (truth & (q["pop"] != "eval"))
        rows, truth, roles = rows[keep], truth[keep], roles[keep]
        lib = (roles & LIBRARY_BIT.get(q["pop"], LIBRARY)) != 0
        lib[truth] = bool(q["truth_in_library"])
        return Catalogue(rows, truth, roles, lib)

    def sampler(self, scope: str = "formula", exclude: int = TRAIN_EXCLUDE) -> Sampler:
        return Sampler(self, scope, exclude)

    def writes(self, writer: str) -> pl.DataFrame:
        """A writer's rows (qid, source, smiles, sid, metric_key, write_logp, rank, cond_scans, listed, group,
        ident_row, in_window, in_truth_formula, is_truth, in_prior), with its per-query exposure joined."""
        d = self.path / "writes" / writer
        return pl.read_parquet(d / "rows.parquet").join(pl.read_parquet(d / "exposure.parquet"), on="qid",
                                                        how="left")

    def writers(self) -> dict[str, dict]:
        return {p.parent.name: json.loads(p.read_text()) for p in sorted(self.path.glob("writes/*/writer.json"))}

    def library(self) -> pl.DataFrame:
        """Library-only structures (no database row shares their InChIKey14), sorted by mass. `guard`/`legacy`
        mark the keys a training bag must not see."""
        return pl.read_parquet(self.path / "library.parquet")

    def library_rows(self, qid: int, library: pl.DataFrame | None = None) -> pl.DataFrame:
        """The library-only structures in a bag's window, as serving adds them: a training bag drops guard and
        legacy keys, and its own owner's entry unless the owner has another acquisition in the library; an eval bag
        drops legacy keys (served `library_structures(train_excluded_mols)`)."""
        lib = self.library() if library is None else library
        q = self.table.row(qid, named=True)
        mono = lib["mono"].to_numpy()
        lo = np.searchsorted(mono, q["mass"] * (1 - PPM * 1e-6), side="left")
        hi = np.searchsorted(mono, q["mass"] * (1 + PPM * 1e-6), side="right")
        part = lib.slice(int(lo), int(max(hi - lo, 0)))
        if q["pop"] == "eval":
            part = part.filter(~pl.col("legacy"))
        if q["pop"] == "train":
            part = part.filter(~pl.col("guard") & ~pl.col("legacy"))
            if not q["truth_in_library"]:
                part = part.filter(pl.col("lib_mol_id") != q["mol_id"])
        return part
