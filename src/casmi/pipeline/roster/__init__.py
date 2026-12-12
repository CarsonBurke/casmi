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
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import njit

from casmi.e2s.isomers import IsomerStore

ROOT = Path(__file__).resolve().parents[4]
# v1: series-guard v2 only, the Zenodo embargo only, panels on truth-centred masses and the whole library.
ROSTER = ROOT / "data/roster/v2"
POPULATIONS = ("train", "enveda", "np", "eval", "test")

PPM = 10.0  # served `casmi.submit --ppm`
# Libraries measured on the test's instrument. Every other library's precursors are partly or wholly computed from
# the structure (pluskal 72% of bags under 0.1 ppm, msdial 68%, spectraverse 63%; riken, mona and massbank are
# mixtures), so their bags' masses are replaced (`window_masses`), as served eval does for all of `pub`
# (`eval.candidates.eval_masses`).
MEASURED_LIBS = ("enveda-180", "enveda-np-examples")

# Role bits (`roles.npy`, uint16).
GUARD = 1  # a held structure of `held_panels.CLEAN_SERIES` (series guard v2 + WFSR/Tübingen): never a bag
EMBARGO = 2  # bench's confirmation embargo (Enveda-180 Zenodo panel, H1): their keys and every row of their formulas
MEASURED = 4  # a corpus owner with a trainable scan: the positive of some training bag
PANEL_TRUTH = 8  # the truth of an enveda, np, eval or test query
LEGACY = 16  # the old split's held-out structures (`data/e2s/isomers/masks/splits/held_out`): v3 dev and val
C3_ABSENT = 32  # an eval C3 truth: eval removes it from every eval list
LIBRARY = 64  # a structure of the served reference library (`data/library`): what serving's in_library reads
LIBRARY_TRAIN = 128  # ... with a library scan a training bag may read (none series-guard or eval held)
C2_PRIOR = 256  # in the served c2's structure prior (`data/aligned/wpack2/prior_key.npy`): the writer saw it
LIBRARY_EVAL = 512  # ... in the library served eval read (`eval.library.eval_library`: no C2/C3 truth's scans)
LIBRARY_PANEL = 1024  # ... with a scan bench's panel serving reference serves (W1 corpus less the clean guard)
ROLE_NAMES = {"guard": GUARD, "embargo": EMBARGO, "measured": MEASURED, "panel_truth": PANEL_TRUTH,
              "legacy": LEGACY, "c3_absent": C3_ABSENT, "library": LIBRARY, "library_train": LIBRARY_TRAIN,
              "c2_prior": C2_PRIOR, "library_eval": LIBRARY_EVAL, "library_panel": LIBRARY_PANEL}
# The in_library bit a population reads (the rehearsal: LIBRARY).
LIBRARY_BIT = {"train": LIBRARY_TRAIN, "eval": LIBRARY_EVAL, "enveda": LIBRARY_PANEL, "np": LIBRARY_PANEL}
# What a training negative excludes by default (lead, 2026-11-20). Held structures (GUARD, LEGACY) stay drawable
# as negatives: a hidden test truth is a catalogue row no one can exclude from training negatives, so a panel truth
# is treated the same way, and excluding it would flatter self-mined models on the panels. What stays withheld is
# their spectra and analogue scans, which never enter a bag (`build.train_bags`). Excluded: bench's confirmation
# embargo (its keys and whole formulas, positives and negatives alike) and eval's C3 truths, which
# serving's catalogue lacks.
TRAIN_EXCLUDE = EMBARGO | C3_ABSENT
# The pre-2026-11-20 rule, for a run that must reproduce it: held structures never drawn as negatives either.
HELD_EXCLUDE = GUARD | EMBARGO | LEGACY | C3_ABSENT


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


def seed_ranges(seed_mass: np.ndarray, mass: np.ndarray, edit_mass: float, ppm: float = PPM
                ) -> tuple[np.ndarray, np.ndarray]:
    """Per bag, the seeds [lo, hi) one edit of `edit_mass` from its window centre: |seed + edit - mass| <= ppm x mass
    (served `find_seeds`' tolerance, on the query's mass). `seed_mass` sorted; a NaN mass gives an empty range."""
    tol = mass * ppm * 1e-6
    lo = np.searchsorted(seed_mass, mass - edit_mass - tol, side="left")
    hi = np.searchsorted(seed_mass, mass - edit_mass + tol, side="right")
    return lo, np.maximum(hi, lo)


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

    @cached_property
    def _edits(self) -> SimpleNamespace:
        from casmi.generate.edits import EDITS

        d = self.path / "edits"
        arrays = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in (
            "route_off", "route_product", "product_ik14", "product_mono", "product_group", "product_cat_row",
            "product_in_db", "product_smiles_end")}
        truths = d / "truth_products.parquet"  # the truths stage's metric labels; absent before it runs
        return SimpleNamespace(seeds=pl.read_parquet(d / "seeds.parquet"), **arrays,
                               truths=pl.read_parquet(truths) if truths.is_file() else None,
                               smiles=np.memmap(d / "product_smiles.u8", np.uint8, "r"),
                               edit_mass=np.array([e.mass for e in EDITS]),
                               edit_name=pl.Series("edit_name", [e.name for e in EDITS]),
                               c3=pl.read_parquet(d / "c3_excluded.parquet"))

    def edit_routes(self, qid: int, exclude: int | None = None, smiles: bool = True) -> pl.DataFrame:
        """A bag's served one-edit generation as its full route table (`edit_routes_many` of the one bag)."""
        return self.edit_routes_many([qid], exclude, smiles).drop("qid")

    def edit_routes_many(self, qids, exclude: int | None = None, smiles: bool = True,
                         group=None) -> pl.DataFrame:
        """Bags' served one-edit generation as one route table: a row per (bag, edit, seed, product) over every seed
        `seed_ranges` puts one edit from the bag's window centre (an eval C3 bag less the seeds its truth implies, as
        served), products RDKit gives no InChIKey dropped, as served. A bag's seeds under an edit are contiguous, so
        are its routes. Per product: `ik14`, `mono`, `group` (its formula's isomer group), `cat_row` (the catalogue
        identity of its database key; -1 none), `in_db`; `in_catalogue`, whether served would find it among the bag's
        database candidates (a catalogue row in the window that `exclude`, defaulting per bag as in `catalogue`, does
        not remove: an eval C3 truth an edit regenerates is a new generated row, as served); `is_truth` (the truth's
        catalogue identity, its InChIKey14 where it is not catalogued, or a pair of `edits/truth_products.parquet`:
        the product's metric key the truth's, as served `label_truth` reads a generated row). Product arrays are read once per distinct product, in product order (one
        sweep of the memory maps however many bags). `product` ids are in SMILES order. `group` (one isomer group per
        bag, or None): only the routes whose product is in its bag's group, dropped before any other column is read
        (a bag's edits reach ~1,650 products, most of them of other formulas)."""
        out = self._routes(qids, exclude, group)
        if smiles:
            out = self._with_smiles(out)
        return out.join(self._edits.seeds.drop("mono").with_columns(pl.col("seed").cast(pl.Int64)), on="seed",
                        how="left", maintain_order="left")

    def _routes(self, qids, exclude: int | None, group=None) -> pl.DataFrame:
        """`edit_routes_many` without the seeds' provenance and the products' SMILES."""
        x = self._edits
        qids = np.asarray(qids, np.int64)
        q = self.table[qids]
        n = x.seeds.height
        seed_mass = x.seeds["mono"].to_numpy()
        mass = q["mass"].to_numpy()
        if group is not None:
            group = np.asarray(group, np.int64)
            if group.shape != qids.shape:
                raise ValueError("one group a bag")
        # Edit by edit (an edit's routes are one contiguous stretch of the route arrays, after the earlier edits'), so
        # only one edit's unfiltered routes are ever held: in route order, read front to back, the group filter
        # applied before the next edit's are built (a chunk of bags reaches hundreds of millions of routes, most of
        # them of other formulas).
        b_parts, e_parts, i_parts, r_parts = [], [], [], []
        for e in range(len(x.edit_mass)):
            lo, hi = seed_ranges(seed_mass, mass, x.edit_mass[e])
            start, stop = np.asarray(x.route_off[e * n + lo]), np.asarray(x.route_off[e * n + hi])
            k = stop - start
            bag = np.repeat(np.arange(len(q)), k)
            idx = (np.repeat(start, k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k))).astype(np.int64)
            order = np.argsort(idx, kind="stable")
            bag, idx = bag[order], idx[order]
            routed = np.asarray(x.route_product[idx]).astype(np.int64)
            if group is not None:
                on = np.asarray(x.product_group[routed]).astype(np.int64) == group[bag]
                bag, idx, routed = bag[on], idx[on], routed[on]
            b_parts.append(bag)
            e_parts.append(np.full(len(bag), e, np.uint8))
            i_parts.append(idx)
            r_parts.append(routed)
        bag, edit, idx, routed = (np.concatenate(p) for p in (b_parts, e_parts, i_parts, r_parts))
        del b_parts, e_parts, i_parts, r_parts
        seed = np.searchsorted(x.route_off, idx, side="right") - 1 - edit.astype(np.int64) * n
        product, inv = np.unique(routed, return_inverse=True)
        ik14_u = np.asarray(x.product_ik14[product])
        keep = ik14_u[inv] != b""
        pop, cls = q["pop"].cast(pl.String).to_numpy(), q["cls"].cast(pl.String).to_numpy()
        c3 = np.flatnonzero((pop == "eval") & (cls == "C3"))
        if len(c3):
            gone = x.c3.with_columns(pl.col("qid").cast(pl.Int64)).join(
                pl.DataFrame({"qid": qids[c3], "bag": c3}), on="qid")
            hit = pl.DataFrame({"bag": bag, "seed": seed}).with_row_index("i").join(
                gone.select(pl.col("bag").cast(pl.Int64), pl.col("seed").cast(pl.Int64)), on=["bag", "seed"])["i"]
            keep[hit.to_numpy()] = False
        bag, edit, seed, inv = bag[keep], edit[keep], seed[keep], inv[keep]
        cat_u = np.asarray(x.product_cat_row[product])
        cat = cat_u[inv]
        if exclude is None:
            excl = np.select([pop == "train", pop == "eval"], [TRAIN_EXCLUDE, C3_ABSENT], 0)[bag]
        else:
            excl = np.full(len(bag), exclude)
        safe = np.maximum(cat, 0)
        rows_u, rows_inv = np.unique(safe, return_inverse=True)
        roles = np.asarray(self.roles[rows_u])[rows_inv]
        w_start, w_stop = q["w_start"].to_numpy()[bag], q["w_stop"].to_numpy()[bag]
        in_cat = (cat >= w_start) & (cat < w_stop) & ((roles & excl) == 0)
        truth = q["truth_row"].to_numpy()[bag]
        key = np.asarray(q["key"].fill_null("").to_list(), "S14")[bag]
        ik14 = ik14_u[inv]
        is_truth = np.where(truth >= 0, cat == truth, ik14 == key)
        if x.truths is not None:  # the truth under the metric: a tautomer, or its key where the database lacks it
            hit = pl.DataFrame({"qid": pl.Series(qids[bag], dtype=pl.UInt32),
                                "product": pl.Series(product[inv], dtype=pl.UInt32)}).with_row_index("i").join(
                x.truths, on=["qid", "product"])["i"].to_numpy()
            is_truth[hit] = True
        return pl.DataFrame({"qid": pl.Series(qids[bag], dtype=pl.UInt32), "edit": edit,
                             "seed": seed, "product": product[inv]}).with_columns(
            edit_name=x.edit_name.gather(edit), ik14=pl.Series(ik14).cast(pl.String),
            mono=pl.Series(np.asarray(x.product_mono[product])[inv]),
            group=pl.Series(np.asarray(x.product_group[product])[inv]), cat_row=pl.Series(cat),
            in_db=pl.Series(np.asarray(x.product_in_db[product])[inv]), in_catalogue=pl.Series(in_cat),
            is_truth=pl.Series(is_truth))

    def product_smiles(self, products: np.ndarray) -> pl.DataFrame:
        """(product, smiles) of sorted distinct product ids, read in one pass over the SMILES heap."""
        x = self._edits
        products = np.asarray(products, np.int64)
        end = np.asarray(x.product_smiles_end[products])
        begin = np.where(products > 0, np.asarray(x.product_smiles_end[np.maximum(products - 1, 0)]), 0)
        heap = x.smiles
        return pl.DataFrame({"product": products, "smiles": pl.Series(
            [bytes(heap[b:e]).decode() for b, e in zip(begin.tolist(), end.tolist(), strict=True)], dtype=pl.String)})

    def edit_products(self, qid: int, exclude: int | None = None, smiles: bool = True) -> pl.DataFrame:
        """A bag's generated rows as served `generate` gives them (`edit_products_many` of the one bag)."""
        return self.edit_products_many([qid], exclude, smiles).drop("qid")

    def edit_products_many(self, qids, exclude: int | None = None, smiles: bool = True) -> pl.DataFrame:
        """Bags' generated rows as served `generate` gives them: one per (bag, product), the provenance of its most
        natural-product-like route (seed organisms, then literature, then seed key and edit name) and `n_routes`."""
        seeds = self._edits.seeds.drop("mono").with_columns(pl.col("seed").cast(pl.Int64))
        rank = ["seed_organisms", "seed_literature", "seed_ik14"]
        # Only the ranking columns ride along through the sort; the rest of the seed's provenance joins after.
        r = self._routes(qids, exclude).join(seeds.select("seed", *rank), on="seed", how="left", maintain_order="left")
        keep = [c for c in r.columns if c not in ("qid", "edit", "product", *rank)]
        out = r.sort([*rank, "edit_name"], descending=[True, True, False, False], maintain_order=True).group_by(
            ["qid", "product"], maintain_order=True).agg([pl.col(c).first() for c in keep] + [pl.len().alias("n_routes")])
        out = out.join(seeds, on="seed", how="left", maintain_order="left")
        return self._with_smiles(out) if smiles else out

    def _with_smiles(self, frame: pl.DataFrame) -> pl.DataFrame:
        return frame.join(self.product_smiles(np.unique(frame["product"].to_numpy())), on="product", how="left",
                          maintain_order="left")

    def generated(self, qid: int, exclude: int | None = None) -> pl.DataFrame:
        """A bag's generated structures as the served pool makes them (`generated_many` of the one bag)."""
        return self.generated_many([qid], exclude).drop("qid")

    def generated_many(self, qids, exclude: int | None = None) -> pl.DataFrame:
        """Bags' generated structures as served `eval.pool.generated_structures` makes them for the pool: one per
        (bag, InChIKey14), the product of its best-studied seed (organisms, then literature; served leaves ties to
        the sort, here broken by seed key, edit name and SMILES: product ids are in SMILES order), `n_routes` summed
        over its products."""
        p = self.edit_products_many(qids, exclude, smiles=False)
        keep = [c for c in p.columns if c not in ("qid", "ik14", "n_routes")]
        out = p.sort(["seed_organisms", "seed_literature", "seed_ik14", "edit_name", "product"],
                     descending=[True, True, False, False, False], maintain_order=True).group_by(
            ["qid", "ik14"], maintain_order=True).agg([pl.col(c).first() for c in keep] + [pl.col("n_routes").sum()])
        return self._with_smiles(out)

    def library(self) -> pl.DataFrame:
        """Library-only structures (no database row shares their InChIKey14), sorted by mass. `guard`/`legacy`
        mark the keys a training bag must not see."""
        return pl.read_parquet(self.path / "library.parquet")

    def library_rows(self, qid: int, library: pl.DataFrame | None = None) -> pl.DataFrame:
        """The library-only structures in a bag's window, as serving adds them: a training bag drops guard and
        legacy keys, and its own owner's entry unless the owner has another acquisition in the library; an eval bag
        drops legacy keys (served `library_structures(train_excluded_mols)`); a panel drops what bench's serving
        reference withholds (`panel_withheld`)."""
        lib = self.library() if library is None else library
        q = self.table.row(qid, named=True)
        mono = lib["mono"].to_numpy()
        lo = np.searchsorted(mono, q["mass"] * (1 - PPM * 1e-6), side="left")
        hi = np.searchsorted(mono, q["mass"] * (1 + PPM * 1e-6), side="right")
        part = lib.slice(int(lo), int(max(hi - lo, 0)))
        if q["pop"] == "eval":
            part = part.filter(~pl.col("legacy"))
        if q["pop"] in ("enveda", "np"):
            part = part.filter(~pl.col("panel_withheld"))
        if q["pop"] == "train":
            part = part.filter(~pl.col("guard") & ~pl.col("legacy"))
            if not q["truth_in_library"]:
                part = part.filter(pl.col("lib_mol_id") != q["mol_id"])
        return part
