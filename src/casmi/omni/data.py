"""The omni trainer's data: its streams over the run, packed into steps, and their collation into `OmniShape`
buffers (`docs/history/omni-model-2026-11-15.md`, "Training"). Owner: the trainer builder.

Built on rung 1's data layer (`casmi.e2s.ktrain`: `Groups`, `CostTables`, the whole-item packer, `bucket_caps`,
`KCollator`, `StepBatches`), imported, not restated. The store is `kpack.PackedStore` at `KConfig.groups`: kgroups'
pack or its access-ordered copy (`casmi.e2s.kcompact`, the same ids), so nothing here depends on the layout.

Streams. Rung 1's two with its rank units (`units="rank"`, the control: A beside B); one with group units.
  A, NLL      rung 1's, unchanged (`ktrain.build_plan`'s NLL stream, its digest the control's): every training
              member once an epoch with up to `spectra_per_mol` spectra; phase A on L's members, phase B on L and R.
  B, units    either rung 1's rank stream (`units="rank"`: one R member against its group's list, K = 1; the
              control's) or formula-group units (`units="group"`): the k >= 2 eligible members of one list group,
              each a query of up to `spectra_per_mol` of its spectra, against the group's list (which holds every
              member's truth), scored k x C in the contracts' unit layout (`OmniShape`, cells (u, i, c)). Groups with
              fewer than two eligible members are not units; their members are solo items. A unit is atomic (one
              batch); its list is shipped once for its k members.
              Members ("unit_members"): "all" (L and R; k 2-6, mean 4.9) by default, "r" (R only, rung 1's
              population; k mostly 2) as the arm. Rung 1 drew queries from R only so that the ranking loss trains
              on truths the likelihood has not memorised; at rung-1 size that was measured void (members minus
              held-out margin .011 +- .023 nats per spectrum), and donor centring with k = 2 has one donor, a noisy
              centre. The memo read stays in every full read: if a larger trunk's memo gap exceeds .1 nats per
              spectrum, "r" becomes the default.
              Spectra: a unit's (pairs = its list's fragments x its spectra) must fit `rank_pairs`, so each member
              takes min(spectra_per_mol, its spectra, floor(rank_pairs / list fragments / k)); a list too large for
              one spectrum per member keeps its first members that fit (counted).
  C, edit     G's teacher-forced pairs: not built (H1 failed; `casmi.omni.edit`). A config with G on is refused.
  One stream  (group units) no stream A and no phase B: an epoch is its units plus every other non-held member with
              spectra as a solo item (`solo_epoch`: database form, no list, K = 1, the units' spectra-count rule),
              interleaved at random into one sequence and packed under the units' budget (`mixed_parts`; a solo is
              an NLL item of the step), so an epoch is one pass over every training member. The NLL is the solos'
              plus each unit member's in its truth cell (`OmniLoss`'s "unit_nll"), normalised by their mean spectra
              a step. Without the likelihood (`OConfig.likelihood` off) the units alone. One unit epoch of it against
              stream A beside the units (4.2 NLL passes): +.011 +- .006 sel, NLL excess .026 against .042 (S1's
              full read, 882 queries); the matching alone: -.020 sel against kin, NLL excess +2.4.
Length. `steps` (the plan packs that many) or, with group units, `unit_epochs` (the plan packs that many passes
over the units, the last cut to its share; the steps follow: `OConfig.sized`). The schedule's epoch (warmup, the
averages' horizon) is rung 1's NLL epoch at `nll_pairs` (`nll_epoch_steps`): one stream's is the two-stream run's.

Lists (`Lists`). kgroups' lists by default, or a mined table (`Lists.mined`, the hook of the offline negative-mining
rounds, C4): per group the kgroups truths (in list order) then the table's rows for the group, with per row a
log-weight (the sampled softmax's correction, `q_logw`) and optionally the member it is a near neighbour of. Mined
rows are rows of the training store and must be in the edge counts (`omni_universe`). A row that is a truth under
the metric is never a negative: every non-truth row with a member truth's key, or which is a member's database
store row, is dropped from every unit (kgroups' lists have none by construction; a list mined from the window has).

Truth deletion (C3; a share of the units' members). Only a member whose truth is listed in drawn form may be
deleted: its truth then re-enters only through the common drawing path (the drawn row is the column), so a deletion
never leaves a member without its truth. A deleted member's list loses its near neighbours: the first `delete_near`
of its own NEAREST-kind rows in list order (kgroups), or every row the mined table marks `near` it. List rows only:
the member's spectra, its NLL items and every other member are untouched. Drawn members are deleted at
`delete_share` each epoch, independently; 0.55 by default, the LB's C3 share (.19) over the drawn truths' share
of list truths (.347). `delete_near` 1 is a choice, not a measurement.

Collation (`OmniCollator`). The control's batches are `KCollator`'s byte for byte (K = 1, no query fields). Group
units are collated here; host-side checks per unit: every truth column < n, the truths distinct, k <= K, n <= C.
With Q on (`OmniShape.queries`), the spectrum block is rewritten per (query, spectrum) slot, a query's slots
contiguous (an NLL item is a query; so is each unit member), and per member its query (`q_query`). With the scalar
prior, per molecule its source class and literature count from a per-row table. Per spectrum slot, where the shape
has them: its peak count before any cut (`s_raw_peaks`, from a per-spectrum table: `store_peak_counts`) and its
acquisition dropout bits (`s_drop`: rung 2's draw, each of `DROP_BITS` (domain 2, adduct 4; no library: no arm
reads one) set with probability `dropout` from the step's own generator (seed, 2, step), so a resumed run redraws them; zeros with dropout off).
Every field the omni contract adds is written in full every batch (padding zeroed); `KShape`'s fields keep
`RaggedCollator`'s rule (the small ones in full, the rest up to their counts, which is all the device reads).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s import ktrain
from casmi.e2s.kpack import (
    SIZE_BITS,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    _copy_rows,
    canonical,
    first_fit,
    first_unique,
    ranges,
    size_class,
    within,
)
from casmi.e2s.ktrain import (
    CostTables,
    Groups,
    KCollator,
    Plan,
    StepBatches,
    Stream,
    bucket_caps,
    caps_dict,
    nll_instances,
    pack_items,
    pick,
    stream_caps,
)
from casmi.forward.data import BatchOverflow
from casmi.omni.contracts import DROP_BITS, OmniShape
from casmi.omni.lattice import Lattice, pair_seeds

TRUTH, NEAREST = 0, 1  # `casmi.e2s.kgroups.KINDS`' "truth" and "nearest" (pinned by the tests)
MINED = 255  # a mined row's kind where the table gives none
UNIT_MEMBERS = ("all", "r")
UNITS = ("rank", "group")


# ------------------------------------------------------------------------------------------------------- lists


@dataclass
class Lists:
    """Candidate lists, CSR by group (`g_off`), each entry: its store row, kind (kgroups' KINDS, or MINED), owner
    (the mol_id whose quota drew it; a truth's own mol_id), key id (-1: no key), log-weight, near (the mol_id it is a
    near neighbour of in a mined table, -1). `marked`: a mined table's (its `near` decides what a deletion takes);
    `weighted`: some log-weight is not 0 (`OmniShape.weighted`: a table of zeros reads as kgroups' lists do)."""

    g_off: np.ndarray
    row: np.ndarray
    kind: np.ndarray
    owner: np.ndarray
    key: np.ndarray
    logw: np.ndarray
    near: np.ndarray
    marked: bool = False
    weighted: bool = False

    @classmethod
    def of_groups(cls, g: Groups, key: np.ndarray) -> Lists:
        """kgroups' lists as `Groups` holds them (S2's structures dropped); `key` per entry (`list_keys`)."""
        n = len(g.l_row)
        return cls(g_off=g.g_off, row=g.l_row, kind=g.l_kind, owner=g.l_owner, key=np.asarray(key, np.int64),
                   logw=np.zeros(n, np.float32), near=np.full(n, -1, np.int64))

    @classmethod
    def mined(cls, g: Groups, key: np.ndarray, path: Path, vocab: np.ndarray) -> Lists:
        """kgroups' truths, then the mined table's rows (`path`: group, row, logw, and optionally key, near, kind)
        per group in the table's order. `key`: kgroups' entry keys (`list_keys`); `vocab` the key strings they
        index, which the table's keys join."""
        t = pl.read_parquet(path)
        missing = {"group", "row", "logw"} - set(t.columns)
        if missing:
            raise ValueError(f"a mined table needs columns group, row, logw (missing {sorted(missing)})")
        n = len(t)
        t_key = t["key"].fill_null("").to_numpy().astype(str) if "key" in t.columns else np.full(n, "")
        tk = np.full(n, -1, np.int64)
        if len(vocab):
            at = np.minimum(np.searchsorted(vocab, t_key), len(vocab) - 1)
            tk = np.where((t_key != "") & (vocab[at] == t_key), at, -1)
        if np.isin(t["group"].to_numpy(), np.unique(g.group[g.held])).any():
            raise ValueError("a mined table lists rows for a held-out (S2) group")
        truth = g.l_kind == TRUTH
        grp_of = np.repeat(np.arange(len(g.g_off) - 1), np.diff(g.g_off))
        parts = pl.concat([
            pl.DataFrame({"group": grp_of[truth], "src": 0, "row": g.l_row[truth], "kind": g.l_kind[truth],
                          "owner": g.l_owner[truth], "key": np.asarray(key)[truth], "logw": np.float32(0),
                          "near": np.int64(-1)}),
            pl.DataFrame({"group": t["group"].to_numpy(), "src": 1, "row": t["row"].to_numpy(),
                          "kind": t["kind"].to_numpy() if "kind" in t.columns else np.full(n, MINED),
                          "owner": np.full(n, -1, np.int64), "key": tk,
                          "logw": t["logw"].to_numpy().astype(np.float32),
                          "near": t["near"].fill_null(-1).to_numpy() if "near" in t.columns else np.full(n, -1)}),
        ], how="vertical_relaxed").with_row_index("i").sort("group", "src", "i")
        if (parts.filter(pl.col("src") == 1)["kind"] == TRUTH).any():
            raise ValueError("a mined row cannot be a truth: truths come from kgroups")
        gg = parts["group"].to_numpy()
        g_off = np.searchsorted(gg, np.arange(len(g.g_off))).astype(np.int64)
        return cls(g_off=g_off, row=parts["row"].to_numpy().astype(np.int64),
                   kind=parts["kind"].to_numpy().astype(np.int64), owner=parts["owner"].to_numpy().astype(np.int64),
                   key=parts["key"].to_numpy().astype(np.int64), logw=parts["logw"].to_numpy().astype(np.float32),
                   near=parts["near"].to_numpy().astype(np.int64), marked=True,
                   weighted=bool(parts["logw"].ne(0).any()))


def list_keys(groups: Path, g: Groups) -> tuple[np.ndarray, np.ndarray]:
    """Per entry of `g`'s lists its metric key id (-1: none) and the key strings (sorted) the ids index: kgroups'
    cands.parquet joined on (group, row), which is unique within a list."""
    c = pl.read_parquet(Path(groups) / "cands.parquet", columns=["group", "row", "key"])
    vocab = np.unique(c.filter(pl.col("key") != "")["key"].to_numpy().astype(str))
    grp = np.repeat(np.arange(len(g.g_off) - 1), np.diff(g.g_off))
    j = pl.DataFrame({"group": grp, "row": g.l_row, "i": np.arange(len(grp))}).join(
        c.unique(["group", "row"]), on=["group", "row"], how="left").sort("i")
    assert j.height == len(grp), "a list row repeats within its group"
    k = j["key"].fill_null("").to_numpy().astype(str)
    ids = np.where(k != "", np.searchsorted(vocab, k), -1)
    return ids.astype(np.int64), vocab


# ------------------------------------------------------------------------------------------------- unit stream


@dataclass
class UnitStream:
    """Formula-group units over the run, in order (module docstring, stream B). Unit u: its group, members
    m_off[u]:m_off[u + 1] (each a `Groups` member index, its truth's column within the unit, whether it was
    deleted, and its spectra spec[spec_off[i]:spec_off[i + 1]]) and columns c_off[u]:c_off[u + 1] (`Lists`
    entries, in list order). Batch b holds units ends[b - 1]:ends[b]."""

    group: np.ndarray
    m_off: np.ndarray
    member: np.ndarray
    truth: np.ndarray
    deleted: np.ndarray
    spec_off: np.ndarray
    spec: np.ndarray
    c_off: np.ndarray
    col: np.ndarray
    ends: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    matched: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.group)

    def slice(self, a: int, e: int) -> UnitStream:
        """Units a:e, offsets rebased (no batches)."""
        ma, me = int(self.m_off[a]), int(self.m_off[e])
        ca, ce = int(self.c_off[a]), int(self.c_off[e])
        sa, se = int(self.spec_off[ma]), int(self.spec_off[me])
        return UnitStream(self.group[a:e], self.m_off[a : e + 1] - ma, self.member[ma:me], self.truth[ma:me],
                          self.deleted[ma:me], self.spec_off[ma : me + 1] - sa, self.spec[sa:se],
                          self.c_off[a : e + 1] - ca, self.col[ca:ce],
                          matched=self.matched[a:e] if self.matched is not None else None)

    def batch(self, b: int) -> UnitStream:
        return self.slice(int(self.ends[b - 1]) if b else 0, int(self.ends[b]))

    def take(self, order: np.ndarray) -> UnitStream:
        """Gather whole units in a chosen order before they are packed into steps."""
        members, widths = ranges(self.m_off, order)
        scans, lengths = ranges(self.spec_off, members)
        cols, sizes = ranges(self.c_off, order)
        csr = lambda counts: np.r_[0, np.cumsum(counts)].astype(np.int64)  # noqa: E731
        return UnitStream(self.group[order], csr(widths), self.member[members], self.truth[members],
                          self.deleted[members], csr(lengths), self.spec[scans], csr(sizes), self.col[cols],
                          matched=self.matched[order] if self.matched is not None else None)

    @property
    def k(self) -> np.ndarray:
        return np.diff(self.m_off)

    @property
    def n(self) -> np.ndarray:
        return np.diff(self.c_off)

    def digest(self) -> str:
        h = hashlib.sha256()
        for x in (self.group, self.m_off, self.member, self.truth, self.deleted, self.spec_off, self.spec,
                  self.c_off, self.col, self.ends):
            h.update(np.ascontiguousarray(x).tobytes())
        if self.matched is not None:
            h.update(np.ascontiguousarray(self.matched).tobytes())
        return h.hexdigest()[:16]

    @classmethod
    def concat(cls, parts: list[UnitStream]) -> UnitStream:
        def cat_off(offs):
            out, base = [np.zeros(1, np.int64)], 0
            for o in offs:
                out.append(o[1:] + base)
                base += int(o[-1])
            return np.concatenate(out).astype(np.int64)

        cat = lambda name: np.concatenate([getattr(p, name) for p in parts])  # noqa: E731
        matched = None
        if any(p.matched is not None for p in parts):
            matched = np.concatenate([np.zeros(len(p), bool) if p.matched is None else p.matched for p in parts])
        return cls(cat("group"), cat_off([p.m_off for p in parts]), cat("member"), cat("truth"), cat("deleted"),
                   cat_off([p.spec_off for p in parts]), cat("spec"), cat_off([p.c_off for p in parts]), cat("col"),
                   matched=matched)


def unit_instances(us: UnitStream, lists: Lists):
    """(i_mol, i_spec, item_off, member, column) of every unit's instances: per unit its members in order, each
    member's columns in list order (c-major), each column against each of the member's spectra; `member` and
    `column` are within the unit (cell (u, member, column))."""
    k_spec = np.diff(us.spec_off)
    unit_of = np.repeat(np.arange(len(us)), us.k)
    n = us.n[unit_of]
    cnt = n * k_spec
    t = within(cnt)
    mem = np.repeat(np.arange(len(us.member)), cnt)
    ks = k_spec[mem]
    c = t // ks
    i_mol = lists.row[us.col[us.c_off[unit_of[mem]] + c]]
    i_spec = us.spec[us.spec_off[mem] + t % ks]
    per_unit = np.bincount(unit_of, weights=cnt, minlength=len(us)).astype(np.int64)
    local = np.arange(len(us.member)) - us.m_off[unit_of]
    return i_mol, i_spec, np.r_[0, np.cumsum(per_unit)].astype(np.int64), local[mem], c


def unit_keys(us: UnitStream, lists: Lists) -> np.ndarray:
    """The (row, spectrum) keys (unique, sorted) of every instance of `us`."""
    i_mol, i_spec, *_ = unit_instances(us, lists)
    return np.unique(ktrain.keys_of(i_mol, i_spec))


# The hidden test's spectra per query, 1 to 9 (data/test/spectra.parquet: 400 queries; acquisition counts, no
# labels): training's are 4 or fewer, 70% exactly 4 (the leakage audit, data/tmp/leakage_audit_20261115).
TEST_SPECTRA_COUNTS = (55, 97, 99, 106, 24, 14, 2, 2, 1)


@dataclass
class UnitConfig:
    """Stream B's settings (module docstring): from `train.OConfig`. `single_dataset`: a unit's members all of
    one dataset class (e180 or not; the leakage audit's finding 1: Q reads the class from acquisition alone, so a
    mixed unit rewards a class x structure term donor centring does not cancel). `spectra_counts`: per member its
    spectra drawn from these weights over 1, 2, ... (then capped by its spectra and the budget), else
    `spectra_per_mol`."""

    unit_members: str = "all"
    members: int = 6  # K: the most members a unit holds (kgroups' max_members)
    cands: int = 64  # C
    rank_pairs: int = 600_000
    spectra_per_mol: int = 4
    delete_share: float = 0.55
    delete_near: int = 1
    seed: int = 0
    single_dataset: bool = False
    spectra_counts: tuple[float, ...] = ()
    coverage: str = ""  # optional lookup of physical public acquisition strata
    donors: str = ""  # signed pairs of positive members with matched acquisitions
    # Q's layout: a step lays its spectra out per (query, spectrum) slot (`write_slots`), and the packer counts them so.
    queries: bool = False

    def __post_init__(self):
        if self.unit_members not in UNIT_MEMBERS:
            raise ValueError(f"unit_members in {UNIT_MEMBERS}")
        if not 0 <= self.delete_share <= 1 or self.delete_near < 0 or self.members < 2:
            raise ValueError("delete_share in [0, 1], delete_near >= 0, members >= 2")
        if self.spectra_counts and (min(self.spectra_counts) < 0 or sum(self.spectra_counts) <= 0):
            raise ValueError("spectra_counts: non-negative weights over 1, 2, ..., not all 0")


def eligible(g: Groups, members: str) -> np.ndarray:
    """Per member whether it may be a unit member: in a training list (truth listed, group not held out) and, for
    "r", in R."""
    ok = g.trains & (g.truth_pos >= 0)
    return ok & g.is_r if members == "r" else ok


@cache
def coverage_arrays(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        tier, adduct, preferred, cumulative = (f[name] for name in ("tier", "adduct", "minor", "cumulative"))
    if cumulative.shape != (3, 3) or np.any(np.diff(cumulative, axis=1) < 0) or not ((0 <= cumulative) & (cumulative <= 1)).all():
        raise ValueError("coverage requires three cumulative probabilities over one to four scans")
    if len(tier) == 0 or int(tier.min()) < 0 or int(tier.max()) >= len(cumulative):
        raise ValueError("coverage owner tiers must index the public scan policies")
    if len(adduct) == 0 or adduct.min() < 0 or adduct.max() >= len(preferred):
        raise ValueError("coverage scans do not use the bound adduct vocabulary")
    return tier, adduct, preferred, cumulative


def coverage_sizes(g: Groups, members: np.ndarray, want: np.ndarray, path: str,
                   rng: np.random.Generator) -> np.ndarray:
    """Use explicit public bag sizes while keeping the original synthetic draw."""
    tier, _, _, cumulative = coverage_arrays(path)
    public = ~g.e180[members]
    chosen = members[public]
    thresholds = cumulative[tier[g.mol_id[chosen]]]
    sizes = 1 + (rng.random(len(chosen))[:, None] >= thresholds).sum(axis=1)
    want = want.copy()
    want[public] = sizes
    return want


def coverage_solo(g: Groups, members: np.ndarray, spec_off: np.ndarray,
                  spec: np.ndarray, path: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """On a fixed share of heavy solo items, prefer measured scans of one minor adduct."""
    tier, adduct, minor, _ = coverage_arrays(path)
    target = np.flatnonzero((tier[g.mol_id[members]] > 0) & ~g.e180[members] & (rng.random(len(members)) < .6))
    next_spec = spec.copy()
    for i in target:
        m = members[i]
        ids = g.spec[g.spec_off[m]:g.spec_off[m + 1]]
        ions = adduct[ids]
        counts = np.bincount(ions, minlength=len(minor))
        begin, end = spec_off[i:i + 2]
        eligible = np.flatnonzero(minor & (counts >= end - begin))
        if len(eligible):
            candidates = ids[ions == rng.choice(eligible)]
            next_spec[begin:end] = np.sort(rng.choice(candidates, end - begin, replace=False))
    return spec_off, next_spec


@cache
def donor_tape(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as rows:
        owner, scan, stratum, quota = (rows[name] for name in ("owner", "scan", "stratum", "quota"))
    if (owner.ndim != 2 or owner.shape[-1] != 2 or scan.shape != owner.shape
            or stratum.shape != (len(owner),) or quota.shape != (3,)
            or (owner[:, 0] >= owner[:, 1]).any() or (scan < 0).any() or (quota <= 0).any()
            or (stratum < 0).any() or (stratum >= len(quota)).any()):
        raise ValueError("malformed matched donor roster")
    return owner, scan, stratum, quota


def matched_donors(g: Groups, lists: Lists, cfg: UnitConfig, epoch: int) -> UnitStream:
    owner, scan, stratum, quota = donor_tape(cfg.donors)
    rng = np.random.default_rng((cfg.seed, 8, epoch))
    selected = []
    for lane, limit in enumerate(quota):
        candidates = np.flatnonzero(stratum == lane)
        selected.append(rng.permutation(candidates)[:limit])
    i = rng.permutation(np.concatenate(selected))
    mol = owner[i]
    members = np.searchsorted(g.mol_id, mol)
    if np.any(members >= len(g.mol_id)) or not np.array_equal(g.mol_id[members], mol):
        raise ValueError("matched donors address another owner roster")
    if not eligible(g, cfg.unit_members)[members].all() or np.any(g.e180[members[:, 0]] != g.e180[members[:, 1]]):
        raise ValueError("matched donors must be eligible positives of the same source class")
    truth = np.flatnonzero(lists.kind == TRUTH)
    positive = np.full(len(g.mol_id), -1, np.int64)
    index = np.searchsorted(g.mol_id, lists.owner[truth])
    present = (index < len(g.mol_id)) & (g.mol_id[np.minimum(index, len(g.mol_id) - 1)] == lists.owner[truth])
    positive[index[present]] = truth[present]
    col = positive[members]
    keys = lists.key[col]
    if (col < 0).any() or (keys < 0).any() or np.any(keys[:, 0] == keys[:, 1]):
        raise ValueError("a matched donor is missing a distinct guarded truth column")
    offsets = np.arange(0, 2 * len(i) + 1, 2, dtype=np.int64)
    return UnitStream(g.group[members[:, 0]], offsets, members.ravel(), np.tile([0, 1], len(i)),
                      np.zeros(2 * len(i), bool), np.arange(2 * len(i) + 1, dtype=np.int64),
                      scan[i].ravel(), offsets, col.ravel(), matched=np.ones(len(i), bool))


def unit_epoch(g: Groups, lists: Lists, ct: CostTables, ucfg: UnitConfig, epoch: int) -> tuple[UnitStream, dict]:
    """One epoch of units: every list group with at least two eligible members once, in a random order, with its
    deletions and spectra drawn from (seed, 3, epoch) (rung 1's streams are 0 and 1, rung 2's dropout bits 2).
    Returns the units and the epoch's counts."""
    rng = np.random.default_rng((ucfg.seed, 3, epoch))
    ok = eligible(g, ucfg.unit_members)
    # A unit's source: its group, and with `single_dataset` its members' dataset class (two per group).
    split = 2 if ucfg.single_dataset else 1
    src = g.group * split + (g.e180.astype(np.int64) if split == 2 else 0)
    per_src = np.bincount(src[ok], minlength=(len(g.g_off) - 1) * split)
    srcs = rng.permutation(np.flatnonzero(per_src >= 2))
    by_src = np.split(np.flatnonzero(ok)[np.argsort(src[ok], kind="stable")], np.cumsum(per_src)[:-1])
    nspec = np.diff(g.spec_off)
    frags = ct.frags
    out = {k: [] for k in ("group", "k", "member", "truth", "deleted", "n", "col", "kspec", "spec_cap")}
    counts = {"units": 0, "members": 0, "deleted": 0, "near_rows_deleted": 0, "metric_dups_dropped": 0,
              "members_dropped_budget": 0, "groups_dropped_budget": 0, "cols_cut": 0, "members_dropped_dataset": 0}
    if split == 2:  # members whose group has two or more but whose class in it has one
        per_group = np.bincount(g.group[ok], minlength=len(g.g_off) - 1)
        alone = ok & (per_src[src] == 1) & (per_group[g.group] >= 2)
        counts["members_dropped_dataset"] = int(alone.sum())
    p_spec = np.asarray(ucfg.spectra_counts, np.float64)
    p_spec = p_spec / p_spec.sum() if len(p_spec) else p_spec
    for s_ in srcs:
        grp = s_ // split
        mem = by_src[s_]
        a, e = int(lists.g_off[grp]), int(lists.g_off[grp + 1])
        entries = np.arange(a, e)
        kind, owner, key, row = lists.kind[a:e], lists.owner[a:e], lists.key[a:e], lists.row[a:e]
        is_truth = kind == TRUTH
        drawn = g.l_drawn[g.g_off[grp] + g.truth_pos[mem]]
        deleted = drawn & (rng.random(len(mem)) < ucfg.delete_share)
        # Never a negative: a non-truth row that is a member truth under the metric (its key), a member's database
        # form (its store row) or a member truth's own (drawn) row (a keyless mined row may be one).
        t_keys = key[is_truth & (key >= 0)]
        db_rows = g.row[g.mol_id.searchsorted(owner[is_truth])] if is_truth.any() else np.zeros(0, np.int64)
        dup = ~is_truth & ((np.isin(key, t_keys) & (key >= 0)) | np.isin(row, db_rows) | np.isin(row, row[is_truth]))
        keep = ~dup
        counts["metric_dups_dropped"] += int(dup.sum())
        for m in g.mol_id[mem[deleted]]:
            if lists.marked:
                near = (lists.near[a:e] == m) & ~is_truth
            else:
                near = (kind == NEAREST) & (owner == m) & keep
                near &= np.cumsum(near) <= ucfg.delete_near
            counts["near_rows_deleted"] += int((near & keep).sum())
            keep &= ~near
        cols = entries[keep]
        if len(cols) > ucfg.cands:  # a mined list longer than C: its last non-truth rows go
            t = lists.kind[cols] == TRUTH
            extra = len(cols) - ucfg.cands
            drop = np.flatnonzero(~t)[-extra:]
            counts["cols_cut"] += extra
            cols = np.delete(cols, drop)
        ck, co = lists.kind[cols], lists.owner[cols]
        truth = np.array([int(np.flatnonzero((ck == TRUTH) & (co == m))[0]) for m in g.mol_id[mem]], np.int64)
        lf = int(frags[lists.row[cols]].sum())
        budget = ucfg.rank_pairs // max(lf, 1)  # spectra the unit may take in all
        k = min(len(mem), ucfg.members, budget)
        if k < 2:
            counts["groups_dropped_budget"] += 1
            continue
        counts["members_dropped_budget"] += len(mem) - k
        mem, truth, deleted = mem[:k], truth[:k], deleted[:k]
        want = rng.choice(len(p_spec), size=k, p=p_spec) + 1 if len(p_spec) else ucfg.spectra_per_mol
        kspec = np.minimum(np.minimum(want, nspec[mem]), budget // k)
        for name, x in (("group", [grp]), ("k", [k]), ("member", mem), ("truth", truth), ("deleted", deleted),
                        ("n", [len(cols)]), ("col", cols), ("kspec", kspec)):
            out[name].append(np.asarray(x))
        if ucfg.coverage:
            out["spec_cap"].append(np.full(k, budget // k))
        counts["units"] += 1
        counts["members"] += k
        counts["deleted"] += int(deleted.sum())
    cat = lambda name, dt=np.int64: np.concatenate(out[name]).astype(dt) if out[name] else np.zeros(0, dt)  # noqa: E731
    member, kspec = cat("member"), cat("kspec")
    if ucfg.coverage:
        want = coverage_sizes(g, member, kspec, ucfg.coverage, np.random.default_rng((ucfg.seed, 6, epoch)))
        kspec = np.minimum(np.minimum(want, nspec[member]), cat("spec_cap"))
    spec_off, spec = pick(g.spec_off, g.spec, member, kspec, rng)
    us = UnitStream(group=cat("group"), m_off=np.r_[0, np.cumsum(cat("k"))].astype(np.int64), member=member,
                    truth=cat("truth"), deleted=cat("deleted", bool), spec_off=spec_off, spec=spec,
                    c_off=np.r_[0, np.cumsum(cat("n"))].astype(np.int64), col=cat("col"))
    return us, counts


def unit_rows(us: UnitStream, lists: Lists, ct: CostTables, row_len: int) -> int:
    """The most token rows any one of these units takes alone under the packer's first-fit placement (its molecules,
    its columns' rows, in arrival order). A unit is a whole list, and most batches hold one or two, so a shape whose
    rows come from summed tokens plus one row of slack can fail to place one; the unit shape takes at least this."""
    return unit_rows_of(lists.row[us.col], us.c_off, ct, row_len)


def unit_rows_of(rows: np.ndarray, c_off: np.ndarray, ct: CostTables, row_len: int) -> int:
    """`unit_rows` of units whose columns' store rows are rows[c_off[u]:c_off[u + 1]]."""
    worst = 0
    for u in range(len(c_off) - 1):
        mols, _ = first_unique(rows[c_off[u] : c_off[u + 1]])
        row, _ = first_fit(ct.atoms[mols] + 1, row_len, len(mols))
        assert (row >= 0).all(), "a molecule longer than a token row"
        worst = max(worst, int(row.max()) + 1)
    return worst


def unit_parts(us: UnitStream, lists: Lists, queries: bool = False):
    """The packer's input for these units: instances, items (units), the item cost (one unit each) and, with Q's
    layout (`queries`), per instance its query (its member: `ktrain.pack_items`' `query`), else None."""
    i_mol, i_spec, item_off, mem, _ = unit_instances(us, lists)
    query = us.m_off[np.repeat(np.arange(len(us)), np.diff(item_off))] + mem if queries else None
    return i_mol, i_spec, item_off, np.ones((len(us), 1), np.int64), query


class UnitOverflow(Exception):
    """A unit of epoch `epoch` alone exceeds the shape (`build_plan` refits the shape with that epoch)."""

    def __init__(self, epoch: int):
        super().__init__(f"a unit of epoch {epoch} alone exceeds the shape")
        self.epoch = epoch


def solo_epoch(g: Groups, ucfg: UnitConfig, us: UnitStream, epoch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One epoch's solo members (group units' one stream): every training member (not held out, L and R) that
    is in none of the epoch's units `us`, plus any registered extra views of eligible members. Each
    likelihood item uses the member's database form (`row`) and spectra drawn by the units' rule (`UnitConfig.spectra_counts`, else `spectra_per_mol`; capped by
    its spectra), from (seed, 4, epoch). (rows, spec_off, spec), stream A's item form."""
    rng = np.random.default_rng((ucfg.seed, 4, epoch))
    alone = g.trains.copy()
    alone[us.member] = False
    items = np.flatnonzero(alone)
    if g.likelihood_repeats is not None:
        train = np.flatnonzero(g.trains)
        items = np.r_[items, np.repeat(train, g.likelihood_repeats[train] - 1)]
    order = rng.permutation(items)
    p_spec = np.asarray(ucfg.spectra_counts, np.float64)
    want = (rng.choice(len(p_spec), size=len(order), p=p_spec / p_spec.sum()) + 1 if len(p_spec)
            else np.full(len(order), ucfg.spectra_per_mol))
    if ucfg.coverage:
        selected = np.random.default_rng((ucfg.seed, 7, epoch))
        want = coverage_sizes(g, order, want, ucfg.coverage, selected)
    off, spec = pick(g.spec_off, g.spec, order, want, rng)
    if ucfg.coverage:
        off, spec = coverage_solo(g, order, off, spec, ucfg.coverage, selected)
    return g.row[order], off, spec


def mixed_parts(us: UnitStream, solo: tuple, lists: Lists, is_solo: np.ndarray, queries: bool = False):
    """The packer's input for an epoch's units and solo items interleaved (`is_solo` per item in order: units and
    solos each keep their own order): instances, items, the item cost (units: one each, solos none) and, with Q's
    layout, per instance its query (a unit member or a solo), else None (`unit_parts`)."""
    u_mol, u_spec, u_off, _, u_query = unit_parts(us, lists, queries)
    s_mol, s_spec, s_off = nll_instances(*solo)
    off = np.r_[u_off, s_off[1:] + u_off[-1]]
    idx = np.empty(len(is_solo), np.int64)
    idx[~is_solo] = np.arange(len(us))
    idx[is_solo] = len(us) + np.arange(int(is_solo.sum()))
    inst, lens = ranges(off, idx)
    query = None
    if queries:  # a solo is its own query, after the members
        s_query = len(us.member) + np.repeat(np.arange(len(solo[0])), np.diff(s_off))
        query = np.r_[u_query, s_query][inst]
    return (np.r_[u_mol, s_mol][inst], np.r_[u_spec, s_spec][inst], np.r_[0, np.cumsum(lens)].astype(np.int64),
            (~is_solo).astype(np.int64)[:, None], query)


def epoch_items(g: Groups, lists: Lists, ct: CostTables, ucfg: UnitConfig, epoch: int, solos: bool) -> dict:
    """Epoch `epoch`'s items: its units (`unit_epoch`) and their counts; with `solos` its solo members (`solo_epoch`)
    and the interleaving (per item whether it is a solo, from (seed, 5, epoch): an epoch's steps each take their
    share of both)."""
    us, counts = unit_epoch(g, lists, ct, ucfg, epoch)
    if not len(us):
        raise ValueError("no group has two eligible members: there are no units")
    solo = solo_epoch(g, ucfg, us, epoch) if solos else None
    if ucfg.donors:
        pairs = matched_donors(g, lists, ucfg, epoch)
        if len(pairs):
            combined = UnitStream.concat([us, pairs])
            added = np.zeros(len(combined), bool)
            added[np.arange(len(pairs)) * len(combined) // len(pairs)] = True
            order = np.empty(len(combined), np.int64)
            order[added] = np.arange(len(us), len(combined))
            order[~added] = np.arange(len(us))
            us = combined.take(order)
        counts = counts | {"matched_units": len(pairs), "units": len(us), "members": len(us.member)}
    out = {"units": us, "counts": counts, "solo": None, "is_solo": np.zeros(len(us), bool)}
    if solos:
        out["solo"], out["is_solo"] = solo, np.random.default_rng((ucfg.seed, 5, epoch)).permutation(
            np.r_[np.zeros(len(us), bool), np.ones(len(solo[0]), bool)])
        out["counts"] = counts | {"solos": len(solo[0]), "solo_spectra": int(solo[1][-1])}
    return out


def epoch_keys(items: dict, lists: Lists) -> np.ndarray:
    """The (row, spectrum) keys (unique, sorted) of every instance `epoch_items`' items read: its units' and its solo
    members'. A plan-scoped count (`train.prepare`) counts these."""
    keys = [unit_keys(items["units"], lists)]
    if items["solo"] is not None:
        mol, spec, _ = nll_instances(*items["solo"])
        keys.append(ktrain.keys_of(mol, spec))
    return np.unique(np.concatenate(keys))

def epoch_parts(items: dict, lists: Lists, queries: bool):
    """`epoch_items`' packer input: its units' (`unit_parts`), or units and solos interleaved (`mixed_parts`); with
    Q's layout (`queries`) each instance's query, so the packer counts spectrum slots as the collator lays them out."""
    if items["solo"] is None:
        return unit_parts(items["units"], lists, queries)
    return mixed_parts(items["units"], items["solo"], lists, items["is_solo"], queries)


def pack_units(g: Groups, lists: Lists, ct: CostTables, ucfg: UnitConfig, limits: np.ndarray, rows: int,
               row_len: int, n_batches: int = 0, epochs: float = 0.0, cache: dict | None = None,
               solos: bool = False) -> tuple[UnitStream, Stream | None, int, dict, int]:
    """Epochs of units (with `solos`, and their solo members: `epoch_items`), each packed whole in order, until
    `n_batches` batches (the last epoch cut there) or, with `epochs` instead, that many epochs (a fraction of the
    last one's batches, at least one): the units (`ends` per batch), the solo items as a likelihood stream (None
    without), the epochs drawn, their summed counts and epoch 0's batches (whole: the run's unit epoch). `cache`:
    epoch -> `epoch_items`' result, filled as epochs are drawn. Raises `UnitOverflow` where an item alone does not
    fit."""
    if (n_batches > 0) == (epochs > 0):
        raise ValueError("pack units to n_batches or to epochs: one of them, positive")
    cache = {} if cache is None else cache
    u_parts, s_parts, u_ends, s_ends, n_u, n_s, e, epoch_steps = [], [], [], [], 0, 0, 0, 0
    counts: dict[str, int] = {}
    while len(u_ends) < n_batches if n_batches else e < epochs:
        if e not in cache:
            cache[e] = epoch_items(g, lists, ct, ucfg, e, solos)
        it = cache[e]
        i_mol, i_spec, item_off, item_cost, query = epoch_parts(it, lists, ucfg.queries)
        en, _, over = pack_items(ct, i_mol, i_spec, item_off, item_cost, limits, rows, row_len, query=query)
        if over.any():
            raise UnitOverflow(e)
        epoch_steps = epoch_steps or len(en)
        en = en[: n_batches - len(u_ends)] if n_batches else en[: max(1, round(min(1.0, epochs - e) * len(en)))]
        e += 1
        solo_before = np.r_[0, np.cumsum(it["is_solo"])]
        su = solo_before[en]  # solos (and so units) in the epoch's first batches
        uu = en - su
        u_parts.append(it["units"].slice(0, int(uu[-1])))
        u_ends += (uu + n_u).tolist()
        n_u += int(uu[-1])
        if solos:
            rows_, off, spec = it["solo"]
            k = int(su[-1])
            s_parts.append((rows_[:k], off[: k + 1], spec[: off[k]]))
            s_ends += (su + n_s).tolist()
            n_s += k
        for k_, v in it["counts"].items():
            counts[k_] = counts.get(k_, 0) + v
    units = UnitStream.concat(u_parts)
    units.ends = np.asarray(u_ends, np.int64)
    solo = None
    if solos:
        base = np.cumsum([0] + [int(o[-1]) for _, o, _ in s_parts])
        solo = Stream(np.concatenate([r for r, _, _ in s_parts]),
                      np.r_[0, np.concatenate([o[1:] + b for (_, o, _), b in zip(s_parts, base, strict=False)])].astype(np.int64),
                      np.concatenate([sp for _, _, sp in s_parts]), np.asarray(s_ends, np.int64))
    return units, solo, e, counts, epoch_steps


def nll_epoch_parts(cfg, g: Groups) -> tuple:
    """The two reference likelihood epochs that set the training schedule horizon."""
    def epoch(pool, phase):
        rng = np.random.default_rng((cfg.seed, 0, phase, 0))
        order = rng.permutation(pool)
        off, spec = pick(g.spec_off, g.spec, order, np.full(len(order), cfg.spectra_per_mol), rng)
        i_mol, i_spec, item_off = nll_instances(g.row[order], off, spec)
        return i_mol, i_spec, item_off, np.zeros((len(order), 0), np.int64)

    return epoch(np.flatnonzero(g.trains & ~g.is_r), 0), epoch(np.flatnonzero(g.trains), 1)


def nll_epoch_steps(cfg, g: Groups, ct: CostTables, pairs: int) -> int:
    """Pack the phase-A schedule epoch under rung 1's fitted shapes."""
    a, b = nll_epoch_parts(cfg, g)
    caps = stream_caps(ct, [a, b], pairs, cfg.shape_quantile)
    shape = ktrain.KShape.from_caps(caps_dict(caps), cfg.row_len, cfg.chunk_len, cands=cfg.cands)
    return len(pack_items(ct, *a, shape.limits(), shape.rows, cfg.row_len)[0])


# ------------------------------------------------------------------------------------------------------- plan


@dataclass
class OmniPlan(Plan):
    """`ktrain.Plan` with stream B either rung 1's rank stream (`units == "rank"`) or a `UnitStream`; every shape an
    `OmniShape` (with Q's and the prior's fields when the config reads them). `negatives`: per phase-A step of the
    combined stream, its candidate-direction negatives and how many of them have no spectra (`step_negatives`).
    With group units (one stream) `nll` is the solo members packed with the units (no items without the
    likelihood), `nll_shape` None (no NLL-only step), `nll_per_batch` the NLL's normaliser (the solo instances and the
    units' truth spectra a step; 0 without the likelihood) and `steps_per_epoch` the schedule's epoch
    (`nll_epoch_steps`)."""

    units: str = "rank"
    negatives: np.ndarray | None = None


def spectral_rows(g: Groups) -> np.ndarray:
    """The store rows (sorted) of every member with spectra: its database form and the form its list shows."""
    has = np.diff(g.spec_off) > 0
    return np.unique(np.r_[g.row[has], g.list_row[has]])


def step_negatives(plan: OmniPlan, g: Groups, lists: Lists | None) -> tuple[np.ndarray, dict]:
    """Per phase-A step (its stream-B batch) the candidate-direction negatives, summed over its terms (each real
    member against its list less its truth), and how many of them are rows without spectra (`spectral_rows`), (steps,
    2); and per unit (group units) or term (rank units) the share without spectra, summarised. C1's measure: where
    nearly every negative lacks spectra, a raw-score CE separates the truths on structure alone."""
    spectral = spectral_rows(g)
    if plan.units == "group":
        us = plan.rank
        unit_of = np.repeat(np.arange(len(us)), us.n)
        bare = np.bincount(unit_of, weights=~np.isin(lists.row[us.col], spectral), minlength=len(us)).astype(np.int64)
        terms, neg = us.k, us.n - 1
    else:  # rung 1's: a term per R member, its group's whole list
        grp = np.repeat(np.arange(len(g.g_off) - 1), np.diff(g.g_off))
        per_group = np.bincount(grp, weights=~np.isin(g.l_row, spectral), minlength=len(g.g_off) - 1).astype(np.int64)
        gi = g.group[plan.rank.item]
        bare, terms, neg = per_group[gi], np.ones(len(gi), np.int64), np.diff(g.g_off)[gi] - 1
    starts = np.r_[0, plan.rank.ends[:-1]]
    sums = lambda x: np.where(plan.rank.ends > starts, np.add.reduceat(x, np.minimum(starts, len(x) - 1)), 0)  # noqa: E731
    per_step = np.stack([sums(terms * neg), sums(terms * bare)], 1).astype(np.int64)
    share = bare / np.maximum(neg, 1)
    q = np.quantile(share, [0.1, 0.5, 0.9]) if len(share) else np.full(3, np.nan)
    info = {"share_mean": float(share.mean()) if len(share) else float("nan"), "share_p10_p50_p90": q.tolist(),
            "term_share": float(per_step[:, 1].sum() / max(per_step[:, 0].sum(), 1))}
    return per_step, info


def build_plan(cfg, g: Groups, ct: CostTables, lists: Lists | None = None,
               lattice: LatticeCounts | None = None) -> OmniPlan:
    """The run's streams and shapes. `cfg`: `train.OConfig` (a `KConfig`). With `units="rank"` (or the mle arm)
    rung 1's plan (`ktrain.build_plan`; the same digests as the control's); with group units one stream, the units
    and the solo members (module docstring). Combined shapes are bucketed by fragment chunks as rung 1's; with group
    units the steps are packed under the fitted capacities and laid out in size-class shapes (`canonical`), so plans
    that differ by a little (a seed, a list source, a share) compile the same graphs and reuse them from the
    caches."""
    t0 = time.monotonic()
    # No training shape carries the scalar prior's inputs: nothing trains it (`train.OConfig.omni`: it is fitted
    # after the run, from the reads), and a field no forward reads would only be collated.
    query, prior_inputs, drop = cfg.query, False, cfg.emission == "kinetics"
    if cfg.arm == "mle" or cfg.units == "rank":
        if cfg.pin_shapes:
            raise ValueError("--pin-shapes pins group-unit plans (`pin_shapes`); rank units are rung 1's plan")
        base = ktrain.build_plan(cfg, g, ct)
        plan = OmniPlan(**{f: getattr(base, f) for f in base.__dataclass_fields__}, units="rank")
        q_nll = int(np.diff(np.r_[0, plan.nll.ends]).max())
        q_comb = None
        if plan.rank is not None:
            q_comb = int((np.diff(np.r_[0, plan.nll.ends[: cfg.boundary]]) + np.diff(np.r_[0, plan.rank.ends])).max())
        plan = _with_lattice(_omni_shapes(plan, query, prior_inputs, drop, q_nll, q_comb, weighted=False), g, lattice)
        return _with_negatives(plan, g, None)
    assert lists is not None, "group units need their lists"
    assert lattice is None, "lattice rows are the rank units' (`train.OConfig`)"
    ucfg = unit_config(cfg)
    solos = cfg.likelihood
    # The unit shape is fitted over the epochs the stream uses (a unit's spectra are redrawn each epoch, so epoch
    # 0's largest unit need not bound a later one's): fitted on epoch 0, refitted with each epoch that overflows.
    cache = {0: epoch_items(g, lists, ct, ucfg, 0, solos)}
    fitted = [0]
    length = {"epochs": cfg.unit_epochs} if cfg.unit_epochs else {"n_batches": cfg.steps}
    while True:
        u_caps = stream_caps(ct, [epoch_parts(cache[e], lists, ucfg.queries) for e in fitted], cfg.rank_pairs,
                             cfg.shape_quantile)
        K = int(min(ucfg.members, max(cache[e]["units"].k.max() for e in fitted)))
        u_shape = OmniShape.from_caps(caps_dict(u_caps), cfg.row_len, cfg.chunk_len, units=int(u_caps[-1]),
                                      cands=cfg.cands, members=K)
        rows = max(unit_rows(cache[e]["units"], lists, ct, cfg.row_len) for e in fitted)
        if rows > u_shape.rows:  # chunks carry a row's padding each (`RaggedShape.from_caps`)
            u_shape = replace(u_shape, rows=rows, atoms=rows * cfg.row_len, chunks=u_shape.chunks + rows - u_shape.rows)
        try:
            units, solo, u_epochs, counts, epoch_steps = pack_units(
                g, lists, ct, ucfg, u_shape.unit_limits(), u_shape.rows, cfg.row_len, cache=cache, solos=solos, **length)
            break
        except UnitOverflow as e:
            assert e.epoch not in fitted
            fitted.append(e.epoch)
    z = np.zeros(0, np.int64)
    nll = solo if solo is not None else Stream(z, np.zeros(1, np.int64), z, np.zeros(len(units.ends), np.int64))
    solo_counts = {k: counts.pop(k, 0) for k in ("solos", "solo_spectra")}
    info = {"nll": {"members_a": solo_counts["solos"] // max(u_epochs, 1), "members_b": 0,
                    "spectra_per_epoch": solo_counts["solo_spectra"] / max(u_epochs, 1), "digest": nll.digest()}}
    comb = canonical(OmniShape.from_caps(caps_dict(u_shape.limits()), cfg.row_len, cfg.chunk_len,
                                         units=u_shape.units, cands=cfg.cands, members=K))
    ar = np.arange(len(units), dtype=np.int64)
    need = ktrain._combined_layout(nll.ends, nll.item, units.ends, ar, ar, units.c_off, lists.row[units.col], ct.atoms,
                                   ct.frags, cfg.row_len, cfg.chunk_len, comb.rows + 64)
    assert (need[:, 0] > 0).all(), "a combined step needs more token rows than allowed"
    # Buckets of size-class chunk caps (the steps' needs rounded up first, so the programme's caps are classes), each
    # bucket's token rows its steps' most, rounded up alike. A bucket's fragments and pair codes are what its chunks
    # and rows can hold (a fragment takes a chunk slot; a molecule's pair codes, its atoms squared, fill part of
    # its row's matrix), as its atoms are its rows': no capacity of their own to vary between plans, and padding
    # either costs no measurable step time (job 20920; the whole of size classes, pair codes 8-10x the fitted,
    # cost the omni plan 1.7 ms of its 79 a step: job 20926).
    classed = size_class(need[:, 1], SIZE_BITS["chunks"])
    caps = bucket_caps(classed, cfg.comb_shapes)
    bucket = np.searchsorted(caps, classed)
    rows = [size_class(int(need[bucket == b, 0].max()), SIZE_BITS["rows"]) for b in range(len(caps))]
    L, C = cfg.row_len, cfg.chunk_len
    comb_shapes = tuple(replace(comb, rows=r, atoms=r * L, codes=r * L * L, chunks=int(c), frags=int(c) * C)
                        for c, r in zip(caps, rows, strict=True))
    starts = np.r_[0, units.ends[:-1]]
    per_batch = np.diff(np.r_[0, units.ends])
    batch_sum = lambda x: np.where(per_batch > 0, np.add.reduceat(x, np.minimum(starts, len(x) - 1)), 0)  # noqa: E731
    terms = batch_sum(units.k)
    # A member's truth cell holds its spectra once each: the units' truth spectra a step.
    truth_draws = np.add.reduceat(np.diff(units.spec_off), units.m_off[:-1])
    if units.matched is not None:
        truth_draws = np.where(units.matched, 0, truth_draws)
    truths = batch_sum(truth_draws)
    solo_inst = np.diff(np.r_[0, nll.spec_off[nll.ends]])
    info["nll"]["spectra_per_batch"] = {"solo": float(solo_inst.mean()), "truth": float(truths.mean())}
    info["comb"] = {"chunks": caps.tolist(), "rows": rows, "steps": np.bincount(bucket, minlength=len(caps)).tolist(),
                    "chunks_needed": {"mean": float(need[:, 1].mean()), "max": int(need[:, 1].max())},
                    "chunks_padded_mean": float(caps[bucket].mean())}
    info["units"] = {"config": asdict(ucfg), "epochs": u_epochs, "epoch_steps": epoch_steps, "fitted_epochs": fitted,
                     "units": len(units), "members_k": K, "k_mean": float(units.k.mean()),
                     "units_per_batch": float(per_batch.mean()), "terms_per_batch": float(terms.mean()),
                     "spectra_per_member": float(np.diff(units.spec_off).mean()),
                     "truth_spectra_per_batch": float(truths.mean()), "cols_mean": float(units.n.mean()),
                     "counts": counts, "caps": caps_dict(u_caps) | {"units": int(u_caps[-1])}, "mined": lists.marked,
                     "digest": units.digest()}
    # The schedule's epoch: rung 1's NLL epoch at `nll_pairs` (one stream has no NLL epoch of its own; at 600k it is
    # the two-stream omni-full2's 694 steps, so the schedule did not move when stream A went).
    epoch = nll_epoch_steps(cfg, g, ct, cfg.nll_pairs)
    info["schedule"] = {"pairs": cfg.nll_pairs, "steps_per_epoch": epoch}
    plan = OmniPlan(nll=nll, rank=units, nll_shape=None, comb_shapes=comb_shapes, comb_bucket=bucket,
                    steps_per_epoch=epoch, nll_per_batch=float((solo_inst + truths).mean()) if solos else 0.0,
                    units_per_batch=float(terms.mean()), info=info, units="group")
    plan.info["seconds"] = time.monotonic() - t0
    q_comb = size_class(int((np.diff(np.r_[0, nll.ends]) + terms).max()), SIZE_BITS["queries"])
    plan = _omni_shapes(plan, query, prior_inputs, drop, 0, q_comb, weighted=lists.weighted)
    if ucfg.donors:
        plan.comb_shapes = tuple(replace(s, matched_donors=True) for s in plan.comb_shapes)
    if cfg.pin_shapes:
        plan = pin_shapes(plan, need, load_shapes(Path(cfg.pin_shapes)), cfg.pin_shapes)
    return _with_negatives(plan, g, lists)


# Shape fields a pin must match exactly: layout flags and the grid's fixed widths, not capacities.
PIN_EXACT = ("row_len", "chunk_len", "cands", "lattice_sample")


def load_shapes(path: Path) -> tuple[OmniShape, ...]:
    """Combined-step shapes from a JSON file: a list of `asdict(OmniShape)`, or an object holding one as
    "comb_shapes" (what `train.py plan` prints)."""
    raw = json.loads(path.read_text())
    return tuple(OmniShape(**d) for d in (raw["comb_shapes"] if isinstance(raw, dict) else raw))


def pin_shapes(plan: OmniPlan, need: np.ndarray, pinned: tuple[OmniShape, ...], source: str = "") -> OmniPlan:
    """The group plan with its combined steps laid out in `pinned`, shapes fixed outside the run, so that runs whose
    own size classes differ (fine-tune arms over a few percent more or less data) compile the same graphs and hit
    the persistent caches (docs/briefs/2026-11-20/common.md, "Compiles must hit the persistent cache"). The steps
    are as packed under the run's own fitted capacities; only their padding changes. Each step goes to the
    smallest pinned shape that holds its fragment chunks and token rows (`need`, per step); every other capacity of
    the run's own shapes must fit under every pinned shape's, and flags and fixed widths must match. Raises
    `ValueError` naming what does not fit: a pin never truncates."""
    if not pinned:
        raise ValueError(f"pin {source}: no shapes")
    chunks, rows = np.array([s.chunks for s in pinned]), np.array([s.rows for s in pinned])
    if (np.diff(chunks) <= 0).any():
        raise ValueError(f"pin {source}: shapes must be in increasing chunk order, not {chunks.tolist()}")
    derived = {"rows", "atoms", "codes", "chunks", "frags"}  # per shape: the bucket's (tested per step below)
    problems = []
    for name in asdict(plan.comb_shapes[0]):
        for own in plan.comb_shapes:
            mine = getattr(own, name)
            for p in pinned:
                theirs = getattr(p, name)
                if isinstance(mine, bool) or name in PIN_EXACT:
                    if mine != theirs:
                        problems.append(f"{name} {mine} vs pinned {theirs}")
                elif name not in derived and mine > theirs:
                    problems.append(f"{name} {mine} > pinned {theirs}")
    fits = (need[:, 1, None] <= chunks[None]) & (need[:, 0, None] <= rows[None])
    if not (fit := fits.any(axis=1)).all():
        worst = need[~fit].max(axis=0)
        problems.append(f"{int((~fit).sum())} steps need up to {int(worst[0])} rows / {int(worst[1])} "
                        f"chunks, over every pinned (rows, chunks) {list(zip(rows.tolist(), chunks.tolist(), strict=True))}")
    if problems:
        raise ValueError(f"pin {source}: the plan does not fit: " + "; ".join(dict.fromkeys(problems)))
    bucket = fits.argmax(axis=1)
    plan.comb_shapes, plan.comb_bucket = pinned, bucket
    plan.info["comb"] |= {"pinned": source, "chunks": chunks.tolist(), "rows": rows.tolist(),
                          "steps": np.bincount(bucket, minlength=len(pinned)).tolist(),
                          "chunks_padded_mean": float(chunks[bucket].mean())}
    return plan


def _with_negatives(plan: OmniPlan, g: Groups, lists: Lists | None) -> OmniPlan:
    """The plan with its phase-A steps' negatives (`step_negatives`), where it has a stream B."""
    if plan.rank is not None:
        plan.negatives, plan.info["negatives"] = step_negatives(plan, g, lists)
    return plan


def _with_lattice(plan: OmniPlan, g: Groups, lattice: LatticeCounts | None) -> OmniPlan:
    """The plan's shapes with lattice capacities (`lattice_caps`) and the counts' sample size, given the prepared
    counts (lattice rows on)."""
    if lattice is None:
        return plan
    n_cap, c_caps = lattice_caps(plan, g, lattice)
    k = lattice.sample
    plan.nll_shape = replace(plan.nll_shape, lattice=n_cap, lattice_sample=k)
    plan.comb_shapes = tuple(replace(sh, lattice=c, lattice_sample=k) for sh, c in zip(plan.comb_shapes, c_caps, strict=True))
    plan.info["lattice"] = {"nll": n_cap, "comb": c_caps, "sample": k}
    return plan


def _omni_shapes(plan: OmniPlan, query: bool, prior_inputs: bool, drop: bool, q_nll: int, q_comb: int | None,
                 weighted: bool) -> OmniPlan:
    """Every shape of the plan as an `OmniShape` with the fields the config reads: queries (the most a step holds:
    NLL items, plus unit members in combined steps), prior inputs, log-weights, dropout bits and raw peak counts
    (the kinetics emission's acquisition and cut flag). With none of them, the layout is `KShape`'s byte for byte."""
    up = lambda x: -(-int(max(x, 1)) // 64) * 64  # noqa: E731
    conv = lambda sh, nq, units: OmniShape(**asdict(sh) | {  # noqa: E731
        "prior_inputs": prior_inputs, "queries": up(nq) if query else 0, "weighted": weighted and units, "drop": drop,
        "raw_peaks": drop})
    plan.nll_shape = None if plan.nll_shape is None else conv(plan.nll_shape, q_nll, False)
    plan.comb_shapes = tuple(conv(sh, q_comb, True) for sh in plan.comb_shapes)
    plan.info["shapes_omni"] = {"queries": bool(query), "prior_inputs": prior_inputs, "weighted": weighted, "drop": drop}
    return plan


class LatticeCounts:
    """Per (row, spectrum) key its lattice rows (`casmi.omni.lattice.Lattice.counts`, the function the collator's
    rows come from, so the plan's capacities and the batches cannot disagree), as `count_lattice` stored them, with
    the sample size they were counted at (`sample`: the shapes' `lattice_sample`)."""

    def __init__(self, path: Path):
        z = np.load(path)
        self.keys, self.n, self.sample = z["keys"], z["lattice"], int(z["sample"])

    def __call__(self, i_mol: np.ndarray, i_spec: np.ndarray) -> np.ndarray:
        key = ktrain.keys_of(i_mol, i_spec)
        pos = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        if not (self.keys[pos] == key).all():
            raise KeyError("an instance without a counted lattice total: rerun prepare --lattice")
        return self.n[pos].astype(np.int64)


_LAT = None


def _lattice_init(groups: str, spectra: str, sample: int) -> None:
    global _LAT
    _LAT = Lattice(PackedStore(Path(groups)), PackedSpectra.load(Path(spectra)), sample)


def _lattice_chunk(keys: np.ndarray) -> np.ndarray:
    return _LAT.counts(keys >> 32, keys & 0xFFFFFFFF).astype(np.int32)


def count_lattice(store_dir: Path, spectra_dir: Path, keys: np.ndarray, sample: int, workers: int,
                  chunk: int = 100_000, log=print) -> np.ndarray:
    """Every (row, spectrum) of `keys` (sorted: a molecule's spectra, and a formula's molecules, adjacent): its
    lattice rows, selected plus at most `sample` sampled (the shapes' `lattice_sample`), over `workers` processes
    (int32, key order)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    parts = [keys[a : a + chunk] for a in range(0, len(keys), chunk)]
    out = []
    # forkserver, not fork: the caller holds polars' and torch's thread pools, and a fork beside a thread holding a
    # lock deadlocks the child.
    with ProcessPoolExecutor(workers, mp.get_context("forkserver"), initializer=_lattice_init, initargs=(str(store_dir), str(spectra_dir), sample)) as ex:
        for i, n in enumerate(ex.map(_lattice_chunk, parts)):
            out.append(n)
            if i % 50 == 0:
                log(f"  lattice: chunk {i}/{len(parts)}")
    return np.concatenate(out) if out else np.zeros(0, np.int32)


def lattice_caps(plan: OmniPlan, g: Groups, lc: LatticeCounts) -> tuple[int, list[int]]:
    """The lattice capacity of the NLL shape (the most rows any NLL step holds) and of each combined shape (the most
    any of its steps holds, NLL and the rank units together), from the prepared counts; each rounded up to 64."""
    up = lambda x: -(-int(max(x, 1)) // 64) * 64  # noqa: E731
    nll = plan.nll
    i_mol, i_spec, _ = nll_instances(nll.item, nll.spec_off, nll.spec)
    per_n = _batch_sums(lc(i_mol, i_spec), nll.spec_off[nll.ends])
    if plan.rank is None:
        return up(per_n.max()), []
    r = plan.rank
    r_mol, r_spec, item_off, _ = ktrain.rank_instances(g, r.item, r.spec_off, r.spec)
    per_b = _batch_sums(lc(r_mol, r_spec), item_off[plan.rank.ends])
    comb = per_n[: len(per_b)] + per_b
    return up(per_n.max()), [up(comb[plan.comb_bucket == b].max(initial=0)) for b in range(len(plan.comb_shapes))]


def _batch_sums(x: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Per batch (instances up to `ends`, cumulative) the sum of `x`."""
    c = np.r_[0, np.cumsum(x)]
    return c[ends] - c[np.r_[0, ends[:-1]]]


def unit_config(cfg) -> UnitConfig:
    """Stream B's settings from `train.OConfig`: a unit member's spectra are drawn from `unit_spectra_counts` if
    given, else `unit_spectra` (0: the NLL items' `spectra_per_mol`); `unit_dataset` its units' single class."""
    return UnitConfig(unit_members=cfg.unit_members, members=cfg.members, cands=cfg.cands,
                      rank_pairs=cfg.unit_pair_budget or cfg.rank_pairs, spectra_per_mol=cfg.unit_spectra or cfg.spectra_per_mol, delete_share=cfg.delete_share,
                      delete_near=cfg.delete_near, seed=cfg.seed, single_dataset=cfg.unit_dataset,
                      spectra_counts=tuple(cfg.unit_spectra_counts), coverage=cfg.unit_coverage,
                      donors=getattr(cfg, "unit_donors", ""), queries=cfg.query)


def step_counts(plan: OmniPlan, g: Groups, lists: Lists | None) -> dict[str, np.ndarray]:
    """Per NLL batch its items and instances; per stream-B batch (the combined steps') its units (group units; R
    members for rung 1's rank units) and instances: the run's throughput and data passes (`train.Run.steps`)."""
    nll = plan.nll
    out = {"nll_items": np.diff(np.r_[0, nll.ends]), "nll_instances": np.diff(np.r_[0, nll.spec_off[nll.ends]])}
    if plan.rank is None:
        return out
    if plan.units == "group":
        us = plan.rank
        per_unit = us.n * np.add.reduceat(np.diff(us.spec_off), us.m_off[:-1]) if len(us) else np.zeros(0, np.int64)
        ends = us.ends
    else:
        r = plan.rank
        per_unit = g.list_len(g.group[r.item]) * np.diff(r.spec_off)
        ends = r.ends
    c = np.r_[0, np.cumsum(per_unit)]
    out |= {"units": np.diff(np.r_[0, ends]), "unit_instances": c[ends] - c[np.r_[0, ends[:-1]]]}
    return out


def omni_universe(g: Groups, lists: Lists, members: str) -> np.ndarray:
    """Every (row, spectrum) key a group unit may score: each eligible member's list rows (before any deletion,
    which only removes rows) against all its spectra. With `ktrain.kgroups_universe` (the NLL, rank units and
    reads) it is what an omni run's edge counts must hold."""
    ok = np.flatnonzero(eligible(g, members))
    ok = ok[np.bincount(g.group[ok], minlength=len(g.g_off) - 1)[g.group[ok]] >= 2]
    n = lists.g_off[g.group[ok] + 1] - lists.g_off[g.group[ok]]
    nspec = np.diff(g.spec_off)[ok]
    cnt = n * nspec
    rep = np.repeat(np.arange(len(ok)), cnt)
    t = within(cnt)
    ks = nspec[rep]
    rows = lists.row[lists.g_off[g.group[ok]][rep] + t // ks]
    specs = g.spec[g.spec_off[ok][rep] + t % ks]
    return np.unique(ktrain.keys_of(rows, specs))


# --------------------------------------------------------------------------------------------------- collation


def fresh(nbytes: int) -> np.ndarray:
    """A zeroed batch buffer. `RaggedCollator` writes its large fields only up to their counts, into `np.empty`
    buffers otherwise: padding the device reads (and masks after: NaN * 0 is NaN) must hold numbers, so every omni
    batch starts from zeros (calloc'd pages: no cost beyond the first touch the copy makes anyway)."""
    return np.zeros(nbytes, np.uint8)


class OmniCollator:
    """A step's NLL batch and stream-B batch -> one `OmniShape` buffer (module docstring). Stream B is rung 1's rank
    batch (a tuple, `KCollator`'s) or a `UnitStream` batch. `prior`: per store row (class, literature count), for
    shapes with prior inputs."""

    def __init__(self, store: PackedStore, spectra: PackedSpectra, shape: OmniShape, g: Groups,
                 lists: Lists | None = None, prior: tuple[np.ndarray, np.ndarray] | None = None,
                 raw_peaks: np.ndarray | None = None, dropout: float | tuple[float, ...] = 0.0, seed: int = 0,
                 acquire=None):
        self.k = KCollator(store, spectra, shape, g)
        self.acquire = acquire  # `casmi.omni.acquire.Acquire`: each step's spectra read as another acquisition
        self.base, self.shape, self.g, self.lists, self.spectra = self.k.base, shape, g, lists, spectra
        self.nbytes = self.base.nbytes
        if shape.prior_inputs and prior is None:
            raise ValueError("the shape carries prior inputs: give the per-row (class, literature) table")
        self.has_raw = "s_raw_peaks" in self.base.layout
        if self.has_raw and (raw_peaks is None or len(raw_peaks) != len(spectra.off) - 1):
            raise ValueError("the shape carries raw peak counts: give one per spectrum (`store_peak_counts`)")
        self.prior, self.raw, self.dropout, self.seed = prior, raw_peaks, dropout, seed
        self.lat = Lattice(store, spectra, shape.lattice_sample) if shape.lattice else None
        # Whether a rank-unit batch needs anything beyond `KCollator`'s buffer (an augmented one rewrites its peaks).
        self.extras = acquire is not None or bool(set(self.base.layout) - set(ktrain.KShape(**{
            f: getattr(shape, f) for f in ktrain.KShape.__dataclass_fields__}).layout()[0]))

    def instances(self, nll: tuple, units=None) -> tuple[np.ndarray, np.ndarray]:
        """The step's instances (store rows, spectra), as collating it reads them (`KCollator.instances`; a
        `UnitStream` batch's likewise)."""
        if not isinstance(units, UnitStream):
            return self.k.instances(nll, units)
        n_mol, n_spec, _ = nll_instances(*nll)
        r_mol, r_spec, *_ = unit_instances(units, self.lists)
        return np.r_[n_mol, r_mol], np.r_[n_spec, r_spec]

    def read_ahead(self, nll: tuple, units=None) -> None:
        """Starts reading what collating this step will read into the page cache (`RaggedCollator.read_ahead`).
        The lattice reads the same records (formulas, peaks)."""
        self.base.read_ahead(*self.instances(nll, units))

    def __call__(self, nll: tuple, units=None, out: np.ndarray | None = None, step: int = -1, *,
                 include_mols: bool = False) -> dict:
        """Step `step`'s batch (the step seeds the dropout bits and the acquisition variants: a shape with `drop`, a
        lattice or an augmented collator needs it). Without `out`, into a zeroed buffer (`fresh`); rung 1's own
        batches are `KCollator`'s byte for byte, into the same buffer."""
        sh = self.shape
        if self.acquire is not None and sh.lattice:
            raise ValueError("lattice rows read the pack's peaks: an acquisition variant would contradict them")
        if out is None:  # rung 1's too: `np.empty` padding would hold a previous step's bytes, or NaNs
            out = fresh(self.nbytes)
        if (sh.drop or sh.lattice or self.acquire is not None) and step < 0:
            raise ValueError("a dropout, lattice or augmented batch is drawn for its step")
        n_items = len(nll[0])
        if units is None or isinstance(units, tuple):
            res = self.k(nll, units, out)
            if include_mols:
                n_mol_m, _, _ = nll_instances(*nll)
                if units is not None:
                    r_mol_m, _, _, _ = ktrain.rank_instances(self.g, *units)
                    res["mols"], _ = first_unique(np.r_[n_mol_m, r_mol_m])
                else:
                    res["mols"], _ = first_unique(np.asarray(n_mol_m, np.int64))
            if not self.extras:
                return res  # rung 1's buffer, byte for byte
            v = self.base.views(res["buf"].numpy())
            n_mol, n_spec, item_off = nll_instances(*nll)
            q = [np.repeat(np.arange(n_items), np.diff(item_off))]
            specs = [n_spec]
            nu = 0
            if units is not None:
                ug, off, spec = units
                r_mol, r_spec, r_off, _ = ktrain.rank_instances(self.g, ug, off, spec)
                nu = len(ug)
                q.append(n_items + np.repeat(np.arange(nu), np.diff(r_off)))
                specs.append(r_spec)
                if sh.queries:
                    v["q_query"][:] = 0
                    v["q_query"][:nu] = n_items + np.arange(nu)
            i_mol = n_mol if units is None else np.r_[n_mol, r_mol]
            self._extras(v, np.concatenate(q), np.concatenate(specs), i_mol, n_items + nu, nu, step)
            return res
        return self._units(nll, units, out, step, include_mols=include_mols)

    def _units(self, nll: tuple, us: UnitStream, out, step: int, *, include_mols: bool = False) -> dict:
        g, sh, lists = self.g, self.shape, self.lists
        U, K, C = sh.units, sh.members, sh.cands
        n_mol, n_spec, item_off_n = nll_instances(*nll)
        r_mol, r_spec, item_off, mem, col = unit_instances(us, lists)
        nu, nn_, nr = len(us), len(n_mol), len(r_mol)
        k, n = us.k, us.n
        if nu > U or (k > K).any() or (n > C).any():
            raise BatchOverflow(f"units: {nu} of {U}, k up to {k.max(initial=0)} of {K}, n up to {n.max(initial=0)} of {C}")
        # Host-side checks: every truth a column of its list, distinct within its unit.
        unit_of = np.repeat(np.arange(nu), k)
        if (us.truth >= n[unit_of]).any() or (us.truth < 0).any():
            raise ValueError("a member's truth column is outside its list")
        key = unit_of * C + us.truth
        if len(np.unique(key)) != len(key):
            raise ValueError("two members of a unit share a truth column")
        res = self.base(np.r_[n_mol, r_mol], np.r_[n_spec, r_spec], out, include_mols=include_mols)
        v = self.base.views(res["buf"].numpy())
        rep = np.repeat(np.arange(nu), np.diff(item_off))
        v["i_cell"][:] = U * K * C
        v["i_cell"][nn_ : nn_ + nr] = (rep * K + mem) * C + col
        # No cell lists a spectrum twice: R's list term counts each (cell, peak) of a step once (`readout.list_stats`
        # takes the step's elements as distinct; a read dedups its swap repeats, `readout.list_post`).
        pair = (v["i_cell"][nn_ : nn_ + nr].astype(np.int64) << 32) | np.asarray(r_spec, np.int64)
        if len(np.unique(pair)) != nr:
            raise ValueError("a unit cell lists a spectrum twice")
        v["i_nll"][:] = 0
        v["i_nll"][:nn_] = 1
        for f in ("q_truth", "q_n", "q_mol", "q_prior", "q_k", "q_logw", "q_query"):
            if f in v:
                v[f][:] = 0
        local = np.arange(len(us.member)) - us.m_off[unit_of]
        slot = unit_of * K + local
        v["q_truth"][slot] = us.truth
        v["q_n"][:nu] = n
        if "q_k" in v:
            v["q_k"][:nu] = k
        if sh.matched_donors:
            v["q_matched"][:] = 0
            if us.matched is not None:
                if ((k[us.matched] != 2) | (n[us.matched] != 2)).any():
                    raise ValueError("matched donor units require two members and their two truth columns")
                v["q_matched"][:nu] = us.matched
        # Column c's batch molecule: the first instance of (unit, member 0, c), member 0's spectra c-major.
        im = v["i_mol"][: nn_ + nr]
        k0 = np.diff(us.spec_off)[us.m_off[:-1]]
        cu = np.repeat(np.arange(nu), n)
        c = within(n)
        v["q_mol"][cu * C + c] = im[nn_ + item_off[:-1][cu] + c * k0[cu]]
        # The prior's denominator per (member, column): every row but another member's truth (rung 1's rule).
        ent = us.col[us.c_off[cu] + c]
        mi = np.repeat(np.arange(len(us.member)), n[unit_of])  # (member, column) pairs, member-major
        cc = within(n[unit_of])
        e2 = us.col[us.c_off[unit_of[mi]] + cc]
        own = (lists.kind[e2] != TRUTH) | (lists.owner[e2] == g.mol_id[us.member[mi]])
        v["q_prior"][(slot[mi]) * C + cc] = own
        if "q_logw" in v:
            v["q_logw"][cu * C + c] = np.where(lists.kind[ent] == TRUTH, 0, lists.logw[ent])
        n_items = len(nll[0])
        if sh.queries:
            v["q_query"][slot] = n_items + np.arange(len(us.member))
        q = np.r_[np.repeat(np.arange(n_items), np.diff(item_off_n)),
                  n_items + np.repeat(np.arange(len(us.member)), n[unit_of] * np.diff(us.spec_off))]
        self._extras(v, q, np.r_[n_spec, r_spec], np.r_[n_mol, r_mol], n_items + len(us.member), nu, step)
        return res

    def _extras(self, v: dict, inst_query: np.ndarray, inst_spec: np.ndarray, inst_mol: np.ndarray, n_queries: int,
                n_units: int, step: int) -> None:
        """Q's slot layout and counts, the slots' raw peak counts and dropout bits, and the prior's inputs, where the
        shape has them."""
        sh = self.shape
        if "n_omni" in v:
            v["n_omni"][:] = (n_queries if sh.queries else 0, n_units, 0, 0)
        if sh.queries:
            slot_spec = write_slots(v, self.spectra, inst_spec, inst_query, n_queries, sh)
        else:  # slots are the distinct spectra, in `RaggedCollator`'s (sorted) order
            slot_spec = np.unique(np.asarray(inst_spec, np.int64))
            pad_slots(v, len(slot_spec))
        if self.has_raw:
            v["s_raw_peaks"][:] = 0
            v["s_raw_peaks"][: len(slot_spec)] = self.raw[slot_spec]
        if self.acquire is not None:
            self.acquire(v, slot_spec, step, self.has_raw)
        if sh.drop:  # rung 2's draw (`ktrain.KCollator`, rung 2): every slot of the shape, padding too
            bits = np.random.default_rng((self.seed, 2, step)).random((sh.uspectra, len(DROP_BITS))) < np.asarray(self.dropout)
            v["s_drop"][:] = bits @ np.array(list(DROP_BITS.values()), np.uint8)
        if self.lat is not None:  # fills its fields whole; raises on overflow (the plan's capacity bounds it)
            # The sampled rows' draws: fresh each step, and a function of the step (a resumed run draws the same).
            seeds = np.random.default_rng((self.seed, 4, step)).integers(0, 2**63, len(inst_mol), dtype=np.uint64)
            self.lat(np.asarray(inst_mol, np.int64), np.asarray(inst_spec, np.int64), seeds, v)
        if sh.prior_inputs:
            mols, _ = first_unique(np.asarray(inst_mol, np.int64))  # the collator's molecule order
            cls_, lit = self.prior
            v["m_class"][:] = 0
            v["m_lit"][:] = 0
            v["m_class"][: len(mols)] = cls_[mols]
            v["m_lit"][: len(mols)] = lit[mols]


def pad_slots(v: dict, ns: int) -> None:
    """Zeroes every slot field (s_*) past the batch's `ns` slots, which `RaggedCollator` leaves unwritten: the omni
    contract writes every field in full, and a padding slot's condition indices must be valid where a part gathers
    before it masks."""
    for k, x in v.items():
        if k.startswith("s_"):
            x[ns:] = 0


def write_slots(v: dict, sp: PackedSpectra, inst_spec: np.ndarray, inst_query: np.ndarray, n_queries: int,
                sh: OmniShape) -> np.ndarray:
    """Rewrites a collated buffer's spectrum block per (query, spectrum) slot (`contracts`, "Queries"): slots in
    order of first appearance, which keeps a query's slots contiguous because its instances are (asserted); per
    slot its spectrum's conditions and peaks and its query (`s_query`); per instance its slot (`i_spec`). Returns
    each slot's spectrum."""
    key = (np.asarray(inst_query, np.int64) << 32) | np.asarray(inst_spec, np.int64)
    slots, inst_slot = first_unique(key)
    slot_q, slot_s = slots >> 32, slots & 0xFFFFFFFF
    if (np.diff(slot_q) < 0).any():
        raise ValueError("a query's instances are not contiguous: its slots would not be")
    if n_queries > sh.queries:
        raise BatchOverflow(f"queries: {n_queries} of {sh.queries}")
    ns = len(slots)
    npk = (sp.off[slot_s + 1] - sp.off[slot_s]).astype(np.int64)
    if ns > sh.uspectra:
        raise BatchOverflow("spectrum slots")
    if npk.sum() > sh.upeaks:
        raise BatchOverflow("slot peaks")
    if npk[inst_slot].sum() > sh.peaks - 1:
        raise BatchOverflow("instance peaks")
    for k, x in (("adduct", sp.adduct_id), ("lib", sp.lib_id), ("domain", sp.domain_id), ("charge", sp.charge),
                 ("ce", sp.ce), ("pmz", sp.precursor_mz), ("carrier_mass", sp.carrier_mass), ("carrier_h", sp.carrier_h)):
        v[f"s_{k}"][:] = 0  # padding slots too: a condition index must be valid wherever it is gathered
        v[f"s_{k}"][:ns] = x[slot_s]
    v["s_peaks"][:] = 0
    v["s_peaks"][:ns] = npk
    for name, src in (("p_mz", sp.mz), ("p_w", sp.w)):
        _copy_rows(v[name].reshape(-1), np.asarray(src), sp.off, slot_s, 1)
    if "p_feat" in v:
        _copy_rows(v["p_feat"].reshape(-1), np.asarray(sp.feat).reshape(-1), sp.off, slot_s, sh.peak_feats)
    v["i_spec"][: len(inst_slot)] = inst_slot
    v["s_query"][:] = 0
    v["s_query"][:ns] = slot_q
    return slot_s


class ReadCollator:
    """A read batch (instances; no units) -> one `OmniShape` buffer: `RaggedCollator`'s, plus each slot's raw peak
    count where the shape carries `s_raw_peaks` (slots are the distinct spectra in the collator's sorted order;
    padding slots 0) and the instances' lattice rows where it has a lattice capacity. The read layout of Q and R (per-query units, `contracts`, "Reads.") is not this one."""

    def __init__(self, store: PackedStore, spectra: PackedSpectra, shape: OmniShape, raw_peaks: np.ndarray | None = None):
        if shape.queries or shape.units or shape.drop or shape.edits:
            raise ValueError("a plain read shape: no queries, units, dropout or edits")
        self.base, self.shape = RaggedCollator(store, spectra, shape), shape
        self.nbytes = self.base.nbytes
        self.has_raw = "s_raw_peaks" in self.base.layout
        if self.has_raw and (raw_peaks is None or len(raw_peaks) != len(spectra.off) - 1):
            raise ValueError("the shape carries raw peak counts: give one per spectrum (`store_peak_counts`)")
        self.raw = raw_peaks
        self.lat = Lattice(store, spectra, shape.lattice_sample) if shape.lattice else None

    def __call__(self, i_mol: np.ndarray, i_spec: np.ndarray, out: np.ndarray | None = None, *,
                 include_mols: bool = False) -> dict:
        res = self.base(i_mol, i_spec, fresh(self.nbytes) if out is None else out, include_mols=include_mols)
        if self.lat is not None:  # a read's draw is its keys' (`pair_seeds`): every read samples the same rows
            v = self.base.views(res["buf"].numpy())
            i_mol, i_spec = np.asarray(i_mol, np.int64), np.asarray(i_spec, np.int64)
            self.lat(i_mol, i_spec, pair_seeds(i_mol, i_spec), v)
        if self.has_raw:
            v = self.base.views(res["buf"].numpy())
            slot_spec = np.unique(np.asarray(i_spec, np.int64))
            pad_slots(v, len(slot_spec))
            v["s_raw_peaks"][:] = 0
            v["s_raw_peaks"][: len(slot_spec)] = self.raw[slot_spec]
        return res


@dataclass
class QueryCells:
    """A read's cells in the per-query layout (`contracts`, "Reads."): per cell (an id of the caller's, `cell`) its
    query and store row; per query its spectra (CSR, sorted, with repeats: a donor read lists a donor spectrum once
    per own spectrum it was matched to, and rung 1's read counts each). A cell's instances are its row against every
    spectrum of its query, a repeated spectrum once per repeat (its instances share the query's one slot of it)."""

    cell: np.ndarray
    query: np.ndarray
    row: np.ndarray
    spec_off: np.ndarray
    spec: np.ndarray

    @classmethod
    def of_terms(cls, cell: np.ndarray, query: np.ndarray, row: np.ndarray, spectrum: np.ndarray) -> QueryCells:
        """From a read's terms (one per (cell, spectrum) and repeat; the cell's query and row repeated on each), which
        must be each cell's row against the same spectra, repeats included, as every other cell of its query (raises
        otherwise: such a read is not per query)."""
        cell, query, row, spectrum = (np.asarray(x, np.int64) for x in (cell, query, row, spectrum))
        o = np.lexsort((spectrum, cell))
        cell, query, row, spectrum = cell[o], query[o], row[o], spectrum[o]
        cells, first, per_cell = np.unique(cell, return_index=True, return_counts=True)
        c_query, c_row = query[first], row[first]
        at = np.repeat(np.arange(len(cells)), per_cell)
        if (query != c_query[at]).any() or (row != c_row[at]).any():
            raise ValueError("a cell's terms are not its row against every spectrum of its one query")
        # Each query's spectra: its first cell's; every cell of the query must hold that same sorted list.
        n_q = int(query.max()) + 1 if len(query) else 0
        ref = np.full(n_q, -1, np.int64)
        ref[c_query[::-1]] = np.arange(len(cells))[::-1]  # the query's first cell (lowest id)
        k = np.zeros(n_q, np.int64)
        has = ref >= 0
        k[has] = per_cell[ref[has]]
        spec_off = np.r_[0, np.cumsum(k)].astype(np.int64)
        spec = np.concatenate([spectrum[first[r] : first[r] + per_cell[r]] for r in ref[has]]) if has.any() \
            else np.zeros(0, np.int64)
        if (per_cell != k[c_query]).any() or (spectrum != spec[spec_off[c_query[at]] + within(per_cell)]).any():
            raise ValueError("a cell's terms are not its row against every spectrum of its one query")
        return cls(cells, c_query, c_row, spec_off, spec)

    def take(self, keep: np.ndarray) -> QueryCells:
        """The cells where `keep` (queries and their spectra unchanged)."""
        return QueryCells(self.cell[keep], self.query[keep], self.row[keep], self.spec_off, self.spec)


class QueryReadSet:
    """A read set in the per-query layout: units of K = 1, each a query against up to C of its cells (its cells in
    id order, cut into runs of C), every instance of a cell in its unit's batch; units of a query consecutive, so a
    query's slots are contiguous and a batch ships them once. Instances in unit order, then column, then the
    query's spectra (sorted): `i_mol`, `i_spec`, `i_cell` (the caller's cell id), `item_off` per unit. `ends`
    (units per batch, cumulative) and `buckets` (the read shape of each batch) are the reader's to set."""

    def __init__(self, name: str, store: PackedStore, spectra: PackedSpectra, cells: QueryCells, cands: int):
        self.name, self.store, self.spectra, self.cands = name, store, spectra, cands
        order = np.lexsort((cells.cell, cells.query))
        q = cells.query[order]
        runs = np.diff(np.flatnonzero(np.r_[True, q[1:] != q[:-1], True])) if len(q) else np.zeros(0, np.int64)
        pos = within(runs)
        new = pos % cands == 0
        unit = np.cumsum(new) - 1
        self.cell, self.row = cells.cell[order], cells.row[order]
        self.u_query = q[new]
        self.u_off = np.r_[np.flatnonzero(new), len(q)].astype(np.int64)
        self.col = pos % cands  # each ordered cell's column within its unit
        self.cell_k = k = np.diff(cells.spec_off)[q]  # each ordered cell's instances: its query's spectra
        t = within(k)
        rep = np.repeat(np.arange(len(q)), k)
        self.i_mol = self.row[rep]
        self.i_spec = cells.spec[cells.spec_off[q[rep]] + t]
        self.i_cell = self.cell[rep]
        per_unit = np.bincount(unit, weights=k, minlength=len(self.u_query)).astype(np.int64)
        self.item_off = np.r_[0, np.cumsum(per_unit)].astype(np.int64)
        self.ends = self.buckets = None

    def __len__(self) -> int:
        return len(self.u_query)

    def parts(self) -> tuple:
        """The packer's input (`ktrain.pack_items`, `stream_caps`): instances, units as items, one unit each."""
        return self.i_mol, self.i_spec, self.item_off, np.ones((len(self), 1), np.int64)

    def batch(self, b: int) -> tuple[int, int]:
        """Batch b's units [a, e)."""
        return (int(self.ends[b - 1]) if b else 0), int(self.ends[b])

    def instances(self, b: int) -> tuple[int, int]:
        a, e = self.batch(b)
        return int(self.item_off[a]), int(self.item_off[e])

    def cells_of(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Batch b's cells (caller ids) and each one's position in the batch's unit grid ((unit - a) C + column)."""
        a, e = self.batch(b)
        ca, ce = int(self.u_off[a]), int(self.u_off[e])
        unit = np.repeat(np.arange(e - a), np.diff(self.u_off[a : e + 1]))
        return self.cell[ca:ce], unit * self.cands + self.col[ca:ce]


class QueryReadCollator:
    """A `QueryReadSet` batch -> one `OmniShape` buffer (units of K = 1, no NLL instance): `RaggedCollator`'s
    fields, each instance's cell, per unit its column count and per column its batch molecule (q_truth 0: reads
    never train), and with Q the per-(query, spectrum) slots (`write_slots`), per unit its query; each slot's raw
    peak count where the shape carries it. No dropout bits (reads see every acquisition field)."""

    def __init__(self, store: PackedStore, spectra: PackedSpectra, shape: OmniShape, raw_peaks: np.ndarray | None = None):
        if not shape.units or shape.members != 1 or shape.drop or shape.edits or shape.lattice:
            raise ValueError("a per-query read shape: units of one member, no dropout, edits or lattice rows")
        self.base, self.shape, self.spectra = RaggedCollator(store, spectra, shape), shape, spectra
        self.nbytes = self.base.nbytes
        self.has_raw = "s_raw_peaks" in self.base.layout
        if self.has_raw and (raw_peaks is None or len(raw_peaks) != len(spectra.off) - 1):
            raise ValueError("the shape carries raw peak counts: give one per spectrum (`store_peak_counts`)")
        self.raw = raw_peaks

    def __call__(self, rs: QueryReadSet, b: int, out: np.ndarray | None = None, *,
                 include_physical_slots: bool = False, include_mols: bool = False) -> dict:
        sh = self.shape
        U, C = sh.units, sh.cands
        a, e = rs.batch(b)
        ia, ie = rs.instances(b)
        nu = e - a
        n = np.diff(rs.u_off[a : e + 1])
        if nu > U or (n > C).any():
            raise BatchOverflow(f"units: {nu} of {U}, columns up to {n.max(initial=0)} of {C}")
        i_mol, i_spec = rs.i_mol[ia:ie], rs.i_spec[ia:ie]
        res = self.base(i_mol, i_spec, fresh(self.nbytes) if out is None else out, include_mols=include_mols)
        v = self.base.views(res["buf"].numpy())
        # Each instance's grid cell: its unit within the batch, its cell's column.
        k = np.diff(rs.item_off[a : e + 1])
        unit = np.repeat(np.arange(nu), k)
        ca, ce = int(rs.u_off[a]), int(rs.u_off[e])
        kc = rs.cell_k[ca:ce]
        col = np.repeat(rs.col[ca:ce], kc)
        v["i_cell"][:] = U * C
        v["i_cell"][: ie - ia] = unit * C + col
        v["i_nll"][:] = 0
        for f in ("q_truth", "q_n", "q_mol", "q_prior", "q_query"):
            if f in v:
                v[f][:] = 0
        v["q_n"][:nu] = n
        # Column c's batch molecule: its cell's first instance.
        first = np.r_[0, np.cumsum(kc)[:-1]]
        cu = np.repeat(np.arange(nu), n)
        v["q_mol"][cu * C + rs.col[ca:ce]] = v["i_mol"][first]
        v["q_prior"][cu * C + rs.col[ca:ce]] = 1
        queries, unit_q = first_unique(rs.u_query[a:e])
        if "n_omni" in v:
            v["n_omni"][:] = (len(queries) if sh.queries else 0, nu, 0, 0)
        if sh.queries:
            v["q_query"][:nu] = unit_q
            slot_spec = write_slots(v, self.spectra, i_spec, unit_q[unit], len(queries), sh)
        else:
            slot_spec = np.unique(np.asarray(i_spec, np.int64))
            pad_slots(v, len(slot_spec))
        if self.has_raw:
            v["s_raw_peaks"][:] = 0
            v["s_raw_peaks"][: len(slot_spec)] = self.raw[slot_spec]
        if include_physical_slots:
            res["slot_spec"] = slot_spec
        return res


def store_peak_counts(spectra: PackedSpectra, store: Path | None = None) -> np.ndarray:
    """Per spectrum of a pack its peak count in the spectrum store it was built from (`SpectrumStore` at `store`,
    default the corpus's; rows aligned): the count before `PackedSpectra.build`'s cut. A store keeps at most
    `casmi.data.corpus.MAX_PEAKS` (512) of the cleaned peaks and does not record the count before that cut, so a
    spectrum it holds at exactly 512 is written as 513: cut (`s_raw_peaks > s_peaks`, the emission's rule), its true
    count unknown. (7% of training spectra and 19% of the test's have more than 512 raw peaks; the store recording
    the count would make this exact.)"""
    from casmi.data.corpus import MAX_PEAKS
    from casmi.spectra import CORPUS

    store = CORPUS / "spectra_store" if store is None else store
    n = np.diff(np.load(store / "peak_off.npy")).astype(np.int32)
    if len(n) != len(spectra.off) - 1:
        raise ValueError(f"{len(spectra.off) - 1} packed spectra against {store}'s {len(n)}: not its rows")
    assert n.max() <= MAX_PEAKS
    return np.where(n == MAX_PEAKS, MAX_PEAKS + 1, n).astype(np.int32)


class OmniStepBatches(StepBatches):
    """`ktrain.StepBatches` (its order and read-ahead) with each step's index handed to its collation (the dropout
    bits' and the acquisition variants' generator)."""

    def collate(self, s: int, b: int, batches: tuple) -> dict:
        return self.collates[b](*batches, step=s)


__all__ = ["Lists", "OmniCollator", "OmniPlan", "OmniStepBatches", "Stream", "UnitConfig", "UnitStream", "build_plan",
           "store_peak_counts", "eligible", "list_keys", "omni_universe", "pack_units", "unit_epoch", "unit_instances",
           "write_slots"]
