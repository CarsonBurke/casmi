"""Train IsoDiff-v2 (Differential Top-8 Finalist Arbitrator + Dual-Polarity / Multi-CE Self-Consistency)
on strictly V4 zero-exposure same-origin K=8 slates with frozen Forward-v5-10xData-ZeroCE.

Key design upgrades over SpecDuel v1 & ComplexJudge v1:
  1. Frozen Forward-v5-10xData-ZeroCE backbone (SpecDenoise ABC, LatentCEEstimator, 8-head hybrid DAG,
     domain-blind chemistry -> exact 0.0 ULP Zero-CE parity on H1!).
  2. Exact WIDTH=8 same-origin rival slates (mined catalogue hard rivals + same-fold same-formula
     component-disjoint measured isomers; ZERO edit / Writer-V5 origin shortcuts).
  3. Polarity-stratified scan sampling (100% preservation of dual-polarity [M+H]+ & [M-H]- views).
  4. Adversarial SAME-FORMULA foreign spectra (50% of foreign null controls have exact same formula
     as the Top-8 slate, directly hardening SwapGuard & mass/formula-matched foreign swap!).
  5. Direct non-dormant RR-weighted pairwise BCE/margin + Top-8 listwise CE + reciprocal flip +
     foreign-spectrum null & balanced spectrum-support gate supervision.

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO pc_sids, strict V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from numba import njit  # noqa: E402

from casmi import batchbuf, compile_cache, usage  # noqa: E402
from casmi.e2s.kpack import (  # noqa: E402
    COSTS,
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
)
from casmi.forward.data import N_PEAK_FEATURES, BatchOverflow  # noqa: E402
from casmi.isodiff_v2.extractor import load_forward_v5  # noqa: E402
from casmi.isodiff_v2.model import IsoDiffV2, IsoDiffV2Config, isodiff_v2_loss  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.fragment_reader import reciprocal_ranks  # noqa: E402
from casmi.training import EMA  # noqa: E402
from scripts.specworld.train_fragment_reader import plateau_roles, prefetch  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
DEFAULT_FWD5 = MAIN_ROOT / "runs/forward/v5_10x_zeroce/ema_fixed.pt"
DEFAULT_MINED = DATA / "tmp/c2_next_20261129/signed/mined"
QUARTER_BANK = DATA / "tmp/specreader_frag_quarter_20261128"
V4_BANKS = DATA / "tmp/specreader_frag_20261128/v4-banks"
V4_CORPUS = DATA / "tmp/omni_np_v4_20261125/corpus"

FORMAT = "casmi-isodiff-v2"
OWNERS = 16
WIDTH = 8
HITS = 20
MAX_TRAIN_SCANS = 6
MAX_VAL_SCANS = 12
G_CAP_BASE = 224
GPEAKS_CAP_BASE = 14336

# Base ragged tile capacities tuned for OWNERS=16, WIDTH=8, MAX_TRAIN_SCANS=6 (~5-7 GiB VRAM!)
BASE_CAPS = np.array(
    [160, 4096, 65536, 4096, 32768, 98304, 192, 24576, 768, 229376, 458752, 163840, 1048576],
    dtype=np.int64,
)


@dataclass(frozen=True)
class SimpleDraws:
    store: PackedStore
    qids: np.ndarray
    truth_rows: np.ndarray
    offsets: np.ndarray
    proposal_rows: np.ndarray
    proposal_keys: np.ndarray
    flags: np.ndarray


@dataclass(frozen=True)
class SimpleAcqs:
    spectra: PackedSpectra
    qids: np.ndarray
    right_offsets: np.ndarray
    right_scans: np.ndarray
    wrong_offsets: np.ndarray
    wrong_scans: np.ndarray
    donor_qids: np.ndarray


@dataclass(frozen=True)
class IsoDiffTileShape:
    raw: RaggedShape
    owners: int = OWNERS
    width: int = WIDTH
    groups: int = G_CAP_BASE
    gpeaks: int = GPEAKS_CAP_BASE

    def layout(self):
        cells = (self.owners, self.width)
        return batchbuf.layout(
            self.raw.fields()
            | {
                "bag_mols": (np.int32, cells),
                "inst_owner": (np.int32, (self.raw.spectra,)),
                "inst_cand": (np.int32, (self.raw.spectra,)),
                "inst_group": (np.int32, (self.raw.spectra,)),
                "group_bag": (np.int32, (self.groups,)),
                "group_spec": (np.int32, (self.groups,)),
                "group_real": (np.bool_, (self.groups,)),
                "valid": (np.bool_, cells),
                "wrong_valid": (np.bool_, cells),
                "positive": (np.bool_, cells),
                "donor_truth": (np.bool_, cells),
                "use_recip": (np.bool_, (self.owners,)),
            }
        )


def tile_shapes() -> tuple[IsoDiffTileShape, ...]:
    return tuple(
        IsoDiffTileShape(
            RaggedShape.from_caps(dict(zip(COSTS, (BASE_CAPS * mult).tolist(), strict=True)), 128, 256, N_PEAK_FEATURES),
            owners=OWNERS,
            width=WIDTH,
            groups=G_CAP_BASE * mult,
            gpeaks=GPEAKS_CAP_BASE * mult,
        )
        for mult in (1, 2)
    )


def _open_bank_direct(bank_dir: Path) -> tuple[SimpleDraws, SimpleAcqs]:
    """Open V4 drawing & acquisition banks directly from disk (verified paths via check_unsealed)."""
    d_dir = check_unsealed(bank_dir / "drawings")
    a_dir = check_unsealed(bank_dir / "acquisitions")
    draws = SimpleDraws(
        store=PackedStore(d_dir / "packed"),
        qids=np.load(d_dir / "qids.npy"),
        truth_rows=np.load(d_dir / "truth_rows.npy"),
        offsets=np.load(d_dir / "offsets.npy"),
        proposal_rows=np.load(d_dir / "proposal_rows.npy"),
        proposal_keys=np.load(d_dir / "proposal_keys.npy"),
        flags=np.load(d_dir / "flags.npy"),
    )
    acqs = SimpleAcqs(
        spectra=PackedSpectra.load(a_dir / "spectra"),
        qids=np.load(a_dir / "qids.npy"),
        right_offsets=np.load(a_dir / "right_offsets.npy"),
        right_scans=np.load(a_dir / "right_scans.npy"),
        wrong_offsets=np.load(a_dir / "wrong_offsets.npy"),
        wrong_scans=np.load(a_dir / "wrong_scans.npy"),
        donor_qids=np.load(a_dir / "donor_qids.npy"),
    )
    return draws, acqs


def _rebind_physical_domains(acqs: SimpleAcqs, members: pl.DataFrame, owners: pl.DataFrame, raw_domains: np.ndarray) -> SimpleAcqs:
    """Attach exact raw physical domain_id to PackedSpectra (matching Forward-v5 observation calibration)."""
    qids = owners["qid"].to_numpy()
    right = members.select("qid", "spectra").explode("spectra", empty_as_null=False).rename({"spectra": "scan"})
    ordered = np.sort(right["scan"].to_numpy())
    domains = acqs.spectra.domain_id.copy()
    n_ord = min(len(ordered), len(domains))
    domains[:n_ord] = raw_domains[ordered[:n_ord]]
    return replace(acqs, spectra=replace(acqs.spectra, domain_id=domains))


def _subsample_polarity_stratified(
    scans: np.ndarray,
    charges: np.ndarray,
    max_scans: int,
    seed_val: int,
) -> np.ndarray:
    """Deterministically keep up to max_scans scans, GUARANTEEING both + and - polarities survive whenever present!"""
    n = len(scans)
    if n <= max_scans:
        return scans
    chg = charges[scans]
    pos_sc = scans[chg > 0]
    neg_sc = scans[chg < 0]

    def _pick(arr: np.ndarray, k: int, s_off: int) -> np.ndarray:
        if len(arr) <= k:
            return arr
        step = len(arr) / k
        off = s_off % len(arr)
        idx = np.unique((np.floor(np.arange(k) * step).astype(np.int64) + off) % len(arr))
        return arr[idx]

    if len(pos_sc) > 0 and len(neg_sc) > 0:
        k_neg = min(len(neg_sc), max(1, max_scans // 2))
        k_pos = min(len(pos_sc), max_scans - k_neg)
        if k_pos + k_neg < max_scans and len(neg_sc) > k_neg:
            k_neg = min(len(neg_sc), max_scans - k_pos)
        return np.concatenate((_pick(pos_sc, k_pos, seed_val), _pick(neg_sc, k_neg, seed_val + 17)))
    return _pick(scans, max_scans, seed_val)


@njit(cache=True, nogil=True)
def _pack_owners_numba(cost: np.ndarray, cap: np.ndarray, max_owners: int) -> np.ndarray:
    ends = np.empty(len(cost), np.int64)
    n, start = 0, 0
    used = np.zeros(len(cap), np.int64)
    for i in range(len(cost)):
        if i > start and (i - start == max_owners or np.any(used + cost[i] > cap)):
            ends[n] = i
            n += 1
            start = i
            used[:] = 0
        used += cost[i]
    if len(cost):
        ends[n] = len(cost)
        n += 1
    return ends[:n]


class IsoDiffFoldFeed:
    """Strictly same-origin WIDTH=8 V4 fold feed with polarity-stratified scans & same-formula foreign controls."""

    def __init__(
        self,
        fold: int,
        draws: SimpleDraws,
        acqs: SimpleAcqs,
        owners: pl.DataFrame,
        held: np.ndarray,
        rivals: pl.DataFrame,
        is_pub: np.ndarray,
        held_keys: set[str],
        specs: tuple[IsoDiffTileShape, ...],
    ):
        self.fold = fold
        self.draws = draws
        self.acqs = acqs
        self.owners = owners
        self.held = held
        self.is_pub = is_pub
        self.specs = specs
        self.truth_keys = owners["truth_key"].to_numpy().astype("U14")
        self.proposal_keys = draws.proposal_keys.astype("U14")
        self.comps = owners["component_key"].to_list()
        self.formulas = owners["formula"].to_list()
        self.charges = acqs.spectra.charge

        # Detect dual-polarity owners for prioritization
        r_off = acqs.right_offsets
        r_sc = acqs.right_scans
        chg_r = self.charges[r_sc]
        has_p = np.array([(chg_r[a:b] > 0).any() for a, b in zip(r_off[:-1], r_off[1:])], dtype=bool)
        has_n = np.array([(chg_r[a:b] < 0).any() for a, b in zip(r_off[:-1], r_off[1:])], dtype=bool)
        self.is_dual_pol = has_p & has_n

        # Build same-origin catalogue rival table (up to WIDTH-1 per owner, mined hard rivals first)
        n_o = len(owners)
        qids = owners["qid"].to_numpy()
        is_cat = (draws.flags & 1) != 0
        is_held_k = np.array([k in held_keys for k in self.proposal_keys], dtype=bool)

        cat_rivals = rivals.filter((pl.col("source_flags") & 1) != 0)
        bank_tbl = pl.DataFrame(
            {
                "qid": np.repeat(qids, np.diff(draws.offsets)),
                "metric_key": self.proposal_keys,
                "bank_row": np.arange(len(self.proposal_keys), dtype=np.int64),
            }
        )
        mined_cat = (
            cat_rivals.select("qid", "metric_key", "incumbent_rank")
            .join(bank_tbl, on=["qid", "metric_key"], how="inner", validate="1:1")
            .sort("qid", "incumbent_rank")
        )
        mined_by_o: dict[int, list[int]] = defaultdict(list)
        if mined_cat.height:
            m_pos = np.searchsorted(qids, mined_cat["qid"].to_numpy())
            for o_i, br in zip(m_pos.tolist(), mined_cat["bank_row"].to_list(), strict=True):
                mined_by_o[o_i].append(int(br))

        self.cat_proposals = np.full((n_o, WIDTH - 1), -1, dtype=np.int64)
        self.has_mined_cat = np.zeros(n_o, dtype=bool)
        for i in range(n_o):
            lo, hi = int(draws.offsets[i]), int(draws.offsets[i + 1])
            is_val = bool(held[i])
            chosen: list[int] = []
            cset: set[int] = set()
            for br in mined_by_o.get(i, ()):
                if not is_val and is_held_k[br]:
                    continue
                if br not in cset and len(chosen) < WIDTH - 1:
                    chosen.append(br)
                    cset.add(br)
                    self.has_mined_cat[i] = True
            if len(chosen) < WIDTH - 1:
                for br in range(lo, hi):
                    if not is_cat[br]:
                        continue
                    if not is_val and is_held_k[br]:
                        continue
                    if br not in cset:
                        chosen.append(br)
                        cset.add(br)
                        if len(chosen) == WIDTH - 1:
                            break
            for slot_i, br in enumerate(chosen):
                self.cat_proposals[i, slot_i] = br

        # Build same-formula owner index (grouped by (formula, held)) for:
        #   (1) Backfilling same-origin measured isomers up to WIDTH=8,
        #   (2) Reciprocal measured-partner flips,
        #   (3) Adversarial SAME-FORMULA foreign spectra!
        self.formula_groups: dict[tuple[str, bool], np.ndarray] = {}
        fg_tmp: dict[tuple[str, bool], list[int]] = defaultdict(list)
        for i in range(n_o):
            fg_tmp[(self.formulas[i], bool(held[i]))].append(i)
        for key_f, idxs in fg_tmp.items():
            if len(idxs) >= 2:
                self.formula_groups[key_f] = np.asarray(idxs, dtype=np.int64)

        self.collators = tuple(RaggedCollator(draws.store, acqs.spectra, s.raw) for s in specs)
        self.layouts = tuple(s.layout() for s in specs)
        self.tier_caps = tuple(
            np.r_[BASE_CAPS * mult, G_CAP_BASE * mult, GPEAKS_CAP_BASE * mult].astype(np.int64)
            for mult in (1, 2)
        )
        self.n_scan_peaks = np.diff(acqs.spectra.off)

    def select_epoch_owners(self, visit: int, *, validate: bool = False, e180_ratio: float = 0.28) -> np.ndarray:
        """Select domain-rebalanced owners: 100% public NP/Orbitrap/QTOF + rotated hard/dual-pol E180."""
        eligible = (self.held == validate) & (self.cat_proposals[:, 0] >= 0)
        if validate:
            return np.flatnonzero(eligible)
        pub_idx = np.flatnonzero(eligible & self.is_pub)
        e180_idx = np.flatnonzero(eligible & ~self.is_pub)
        target_e180 = min(len(e180_idx), int(round(len(pub_idx) * e180_ratio)))
        if target_e180 < len(e180_idx):
            rng = np.random.default_rng(100003 * visit + 37 * self.fold + 13)
            prio = e180_idx[self.is_dual_pol[e180_idx] | self.has_mined_cat[e180_idx]]
            other = e180_idx[~(self.is_dual_pol[e180_idx] | self.has_mined_cat[e180_idx])]
            if len(prio) >= target_e180:
                chosen_e180 = rng.choice(prio, size=target_e180, replace=False)
            else:
                need = target_e180 - len(prio)
                extra = rng.choice(other, size=min(need, len(other)), replace=False)
                chosen_e180 = np.concatenate((prio, extra))
        else:
            chosen_e180 = e180_idx
        return np.sort(np.concatenate((pub_idx, chosen_e180)))

    def epoch(self, visit: int, *, validate: bool = False) -> list:
        owner_idxs = self.select_epoch_owners(visit, validate=validate)
        d, a = self.draws, self.acqs
        max_sc = MAX_VAL_SCANS if validate else MAX_TRAIN_SCANS
        n = len(owner_idxs)
        mol_rows = np.full((n, WIDTH), -1, dtype=np.int64)
        donor_truth = np.zeros((n, WIDTH), dtype=bool)
        use_recip = np.zeros(n, dtype=bool)
        right_list: list[np.ndarray] = []
        wrong_list: list[np.ndarray] = []

        rng = np.random.default_rng(7919 * visit + 101 * self.fold + (999 if validate else 0))

        for pos, o in enumerate(owner_idxs.tolist()):
            mol_rows[pos, 0] = int(d.truth_rows[o])
            tkey = self.truth_keys[o]
            comp_o = self.comps[o]
            used_keys = {tkey}
            slot = 1

            # Same-formula component-disjoint peers in this fold
            fg = self.formula_groups.get((self.formulas[o], bool(self.held[o])))
            peers: list[int] = []
            if fg is not None and len(fg) >= 2:
                # Sample up to 12 candidate peers deterministically
                pick_n = min(len(fg), 12)
                start_i = int(rng.integers(0, len(fg)))
                for step_k in range(pick_n):
                    cand_o = int(fg[(start_i + step_k) % len(fg)])
                    if cand_o != o and self.comps[cand_o] != comp_o and self.truth_keys[cand_o] != tkey:
                        peers.append(cand_o)

            # 1) Reciprocal measured-partner flip on ~35% of peer-eligible training owners
            recip_partner = -1
            if (not validate) and peers and ((o + visit) % 3 == 0):
                recip_partner = peers[0]
                mol_rows[pos, slot] = int(d.truth_rows[recip_partner])
                donor_truth[pos, slot] = True
                use_recip[pos] = True
                used_keys.add(self.truth_keys[recip_partner])
                slot += 1

            # 2) Fill same-origin catalogue rivals
            for br in self.cat_proposals[o].tolist():
                if br < 0 or slot >= WIDTH:
                    break
                pk = self.proposal_keys[br]
                if pk in used_keys:
                    continue
                mol_rows[pos, slot] = int(d.proposal_rows[br])
                used_keys.add(pk)
                slot += 1

            # 3) Backfill remaining slots up to WIDTH=8 with same-formula component-disjoint measured isomers!
            # Leave at least 1 peer outside the slate when possible for same-formula foreign spectrum control!
            foreign_same_f_peer = -1
            rem_peers = [p for p in peers if p != recip_partner and self.truth_keys[p] not in used_keys]
            if (not use_recip[pos]) and rem_peers:
                foreign_same_f_peer = rem_peers.pop()  # reserve strictly outside slate!
            for p_o in rem_peers:
                if slot >= WIDTH:
                    break
                pk = self.truth_keys[p_o]
                if pk in used_keys:
                    continue
                mol_rows[pos, slot] = int(d.truth_rows[p_o])
                used_keys.add(pk)
                slot += 1

            # Right scans (polarity-stratified!)
            r_sc = a.right_scans[a.right_offsets[o] : a.right_offsets[o + 1]]
            r_sc = _subsample_polarity_stratified(r_sc, self.charges, max_sc, o + 31 * visit)
            right_list.append(r_sc)

            # Wrong scans: reciprocal partner OR adversarial same-formula foreign spectrum OR bank foreign spectrum!
            if use_recip[pos] and recip_partner >= 0:
                w_sc = a.right_scans[a.right_offsets[recip_partner] : a.right_offsets[recip_partner + 1]]
                w_sc = _subsample_polarity_stratified(w_sc, self.charges, max_sc, recip_partner + 53 * visit)
            elif (not validate) and foreign_same_f_peer >= 0 and ((o + visit) % 2 == 0):
                # EXACT SAME-FORMULA FOREIGN SPECTRUM (hardest possible SwapGuard negative control!)
                w_sc = a.right_scans[a.right_offsets[foreign_same_f_peer] : a.right_offsets[foreign_same_f_peer + 1]]
                w_sc = _subsample_polarity_stratified(w_sc, self.charges, max(2, max_sc // 2), foreign_same_f_peer + 71 * visit)
            else:
                w_sc = a.wrong_scans[a.wrong_offsets[o] : a.wrong_offsets[o + 1]]
                w_sc = _subsample_polarity_stratified(w_sc, self.charges, max(2, max_sc // 2), o + 97 * visit)
            wrong_list.append(w_sc)

        # Vectorized per-owner resource cost [13 RaggedShape costs, groups, gpeaks]
        st = self.draws.store
        valid = mol_rows >= 0
        safe_m = np.maximum(mol_rows, 0)
        count = valid.sum(axis=1)
        atom = ((st.atom_off[safe_m + 1] - st.atom_off[safe_m]) * valid).sum(axis=1)
        frag = ((st.frag_off[safe_m + 1] - st.frag_off[safe_m]) * valid).sum(axis=1)
        bond = ((st.bond_off[safe_m + 1] - st.bond_off[safe_m]) * valid).sum(axis=1)
        form = ((st.formula_off[safe_m + 1] - st.formula_off[safe_m]) * valid).sum(axis=1)
        codes = (((st.atom_off[safe_m + 1] - st.atom_off[safe_m]) ** 2) * valid).sum(axis=1)
        pk_lens = self.n_scan_peaks
        r_n = np.array([len(s) for s in right_list], dtype=np.int64)
        w_n = np.array([len(s) for s in wrong_list], dtype=np.int64)
        r_pk = np.array([int(pk_lens[s].sum()) if len(s) else 0 for s in right_list], dtype=np.int64)
        w_pk = np.array([int(pk_lens[s].sum()) if len(s) else 0 for s in wrong_list], dtype=np.int64)
        scans = r_n + w_n
        pks = r_pk + w_pk
        cost = np.column_stack(
            (
                count,
                atom + count,
                frag,
                bond,
                form,
                codes,
                scans,
                pks,
                scans * count,
                form * scans,
                frag * scans,
                pks * count,
                np.zeros(n, dtype=np.int64),
                scans,
                pks,
            )
        )

        cap0 = self.tier_caps[0]
        cap1 = self.tier_caps[1]
        fit_mask = np.all(cost[:, :-3] <= cap1[:-3], axis=1) & (cost[:, -2] <= cap1[-2]) & (cost[:, -1] <= cap1[-1])
        keep = np.flatnonzero(fit_mask)
        order = keep if validate else keep[rng.permutation(len(keep))]

        tiles = []
        blocks = np.array_split(order, max(1, math.ceil(len(order) / 2048)))
        for blk in blocks:
            b_sub = np.max(cost[blk, :12] / np.maximum(cap0[:12], 1), axis=1)
            b_sub = np.maximum(b_sub, np.max(cost[blk, 13:] / np.maximum(cap0[13:], 1), axis=1))
            blk = blk[np.argsort(b_sub, kind="stable")]
            b_sub = np.sort(b_sub)
            for tier, members in enumerate((blk[b_sub <= 1.0], blk[b_sub > 1.0])):
                if len(members) == 0:
                    continue
                cap = self.tier_caps[tier]
                ends = _pack_owners_numba(cost[members], cap, self.specs[tier].owners)
                for lo, hi in zip(np.r_[0, ends[:-1]], ends, strict=True):
                    rows = members[lo:hi]
                    tiles.append(
                        (
                            self.fold,
                            tier,
                            mol_rows[rows],
                            donor_truth[rows],
                            use_recip[rows],
                            [right_list[r] for r in rows],
                            [wrong_list[r] for r in rows],
                        )
                    )
        if not validate:
            tiles = [tiles[i] for i in rng.permutation(len(tiles))]
        return tiles

    def stage(self, desc):
        _, tier, mol_rows, donor_truth, use_recip, right_list, wrong_list = desc
        mols, scans, i_own, i_cand, i_grp = [], [], [], [], []
        g_bag = []
        g_idx = 0
        n_own = len(mol_rows)
        for o in range(n_own):
            valid_c = [c for c in range(WIDTH) if mol_rows[o, c] >= 0]
            for s in right_list[o]:
                g_bag.append(2 * o)
                for c in valid_c:
                    mols.append(int(mol_rows[o, c]))
                    scans.append(int(s))
                    i_own.append(o)
                    i_cand.append(c)
                    i_grp.append(g_idx)
                g_idx += 1
            for s in wrong_list[o]:
                g_bag.append(2 * o + 1)
                for c in valid_c:
                    mols.append(int(mol_rows[o, c]))
                    scans.append(int(s))
                    i_own.append(o)
                    i_cand.append(c)
                    i_grp.append(g_idx)
                g_idx += 1
        mol_arr = np.asarray(mols, dtype=np.int64)
        scan_arr = np.asarray(scans, dtype=np.int64)
        self.collators[tier].read_ahead(mol_arr, scan_arr)
        return desc, (
            mol_arr,
            scan_arr,
            np.asarray(i_own, dtype=np.int32),
            np.asarray(i_cand, dtype=np.int32),
            np.asarray(i_grp, dtype=np.int32),
            np.asarray(g_bag, dtype=np.int32),
        )

    def collate(self, staged, pin: bool):
        desc, (mol_arr, scan_arr, i_own, i_cand, i_grp, g_bag) = staged
        _, tier, mol_rows, donor_truth, use_recip, right_list, wrong_list = desc
        shape = self.specs[tier]
        layout, size = self.layouts[tier]
        n_own = len(mol_rows)
        n_inst = len(mol_arr)
        n_grp = len(g_bag)

        buf = torch.empty(size, dtype=torch.uint8, pin_memory=pin)
        host = buf.numpy()
        try:
            self.collators[tier](mol_arr, scan_arr, out=host)
        except BatchOverflow:
            if tier == 0:
                tier = 1
                shape = self.specs[1]
                layout, size = self.layouts[1]
                buf = torch.empty(size, dtype=torch.uint8, pin_memory=pin)
                host = buf.numpy()
                self.collators[1](mol_arr, scan_arr, out=host)
            else:
                raise

        views = batchbuf.views(host, layout)
        i_mol_coll = views["i_mol"][:n_inst]
        i_spec_coll = views["i_spec"][:n_inst]

        bag_mols = np.full((shape.owners, shape.width), -1, dtype=np.int32)
        bag_mols[i_own, i_cand] = i_mol_coll
        views["bag_mols"][:] = bag_mols

        views["inst_owner"][:] = 0
        views["inst_owner"][:n_inst] = i_own
        views["inst_cand"][:] = 0
        views["inst_cand"][:n_inst] = i_cand
        views["inst_group"][:] = shape.groups
        views["inst_group"][:n_inst] = i_grp

        views["group_bag"][:] = 0
        views["group_bag"][:n_grp] = g_bag
        g_spec = np.zeros(shape.groups, dtype=np.int32)
        g_spec[i_grp] = i_spec_coll
        views["group_spec"][:] = g_spec
        views["group_real"][:] = False
        views["group_real"][:n_grp] = True

        valid_n = mol_rows >= 0
        has_w = np.array([len(w) > 0 for w in wrong_list], dtype=bool)
        wrong_n = valid_n & has_w[:, None]
        pos_n = np.zeros((n_own, WIDTH), dtype=bool)
        pos_n[:, 0] = valid_n[:, 0]

        for name, val in (
            ("valid", valid_n),
            ("wrong_valid", wrong_n),
            ("positive", pos_n),
            ("donor_truth", donor_truth),
        ):
            views[name][:n_own] = val
            views[name][n_own:] = 0
        views["use_recip"][:n_own] = use_recip
        views["use_recip"][n_own:] = False
        return tier, n_own, (buf,)


class JoinedIsoDiffFeed:
    def __init__(self, feeds: list[IsoDiffFoldFeed]):
        self.feeds = feeds

    def epoch(self, visit: int, *, validate: bool = False):
        if validate:
            return self.feeds[0].epoch(0, validate=True)
        tiles = [t for f in self.feeds for t in f.epoch(visit, validate=False)]
        rng = np.random.default_rng(7919 * visit + 29)
        return [tiles[i] for i in rng.permutation(len(tiles))]

    def stage(self, desc):
        return self.feeds[desc[0]].stage(desc)

    def collate(self, staged, pin: bool):
        return self.feeds[staged[0][0]].collate(staged, pin)


def open_v4_feeds(specs: tuple[IsoDiffTileShape, ...]) -> JoinedIsoDiffFeed:
    members = pl.read_parquet(check_unsealed(V4_CORPUS / "members.parquet"), columns=["mol_id", "spectra"]).rename(
        {"mol_id": "qid"}
    ).cast({"qid": pl.Int64})
    raw_meta_p = check_unsealed(DATA / "corpus/spectra_store/meta.parquet")
    raw_domains = pl.read_parquet(raw_meta_p, columns=["domain_id"])["domain_id"].to_numpy()
    owner_pub = (
        pl.read_parquet(raw_meta_p, columns=["mol_id", "lib"])
        .group_by("mol_id")
        .agg(is_pub=(pl.col("lib") != "enveda-180").any())
        .rename({"mol_id": "qid"})
        .cast({"qid": pl.Int64})
    )

    feeds: list[IsoDiffFoldFeed] = []
    held_keys_set: set[str] = set()
    for fold in range(4):
        folder = check_unsealed(DEFAULT_MINED / f"fold-{fold}")
        owners = pl.read_parquet(folder / "owners.parquet").sort("qid")
        rivals = pl.read_parquet(folder / "rivals.parquet")
        bdir = QUARTER_BANK if fold == 0 else (V4_BANKS / f"fold-{fold}")
        draws, acqs = _open_bank_direct(bdir)
        if not np.array_equal(owners["qid"].to_numpy(), draws.qids):
            raise ValueError(f"fold {fold}: owners/draws qid mismatch")
        held = plateau_roles(owners["component_key"].to_numpy()) if fold == 0 else np.zeros(len(owners), bool)
        if fold == 0:
            held_keys_set = set(owners.filter(held)["truth_key"].to_list())
        phys = owners.select("qid").join(members, on="qid", how="left", validate="1:1", maintain_order="left")
        acqs = _rebind_physical_domains(acqs, phys, owners, raw_domains)
        is_pub = (
            owners.select("qid")
            .join(owner_pub, on="qid", how="left", validate="1:1", maintain_order="left")["is_pub"]
            .fill_null(False)
            .to_numpy()
        )
        feeds.append(IsoDiffFoldFeed(fold, draws, acqs, owners, held, rivals, is_pub, held_keys_set, specs))
        print(
            f"  [fold {fold}] owners={len(owners)} pub={int(is_pub.sum())} dual_pol={int(feeds[-1].is_dual_pol.sum())} held={int(held.sum())}",
            flush=True,
        )
    return JoinedIsoDiffFeed(feeds)


def _forward_and_loss(model: IsoDiffV2, spec: IsoDiffTileShape, views: dict[str, torch.Tensor]):
    B_o, K = spec.owners, spec.width
    valid = views["valid"]
    wrong_valid = views["wrong_valid"]
    bag_cand_valid = torch.stack((valid, valid & wrong_valid), dim=1).reshape(2 * B_o, K)
    out = model.forward_ragged(
        views,
        spec.raw,
        HITS,
        bag_mols=views["bag_mols"].long(),
        bag_valid=valid,
        inst_owner=views["inst_owner"].long(),
        inst_cand=views["inst_cand"].long(),
        inst_group=views["inst_group"].long(),
        group_bag=views["group_bag"].long(),
        group_spec=views["group_spec"].long(),
        group_real=views["group_real"],
        bag_cand_valid=bag_cand_valid,
        gpeaks_cap=spec.gpeaks,
    )
    out_r = {
        "scores": out["scores"].view(B_o, 2, K)[:, 0],
        "delta_score": out["delta_score"].view(B_o, 2, K)[:, 0],
        "A_total": out["A_total"].view(B_o, 2, K, K)[:, 0],
        "A_neural": out["A_neural"].view(B_o, 2, K, K)[:, 0],
        "LL": out["LL"].view(B_o, 2, K)[:, 0],
        "rel_logit": out["rel_logit"],
        "bag_spec_gate": out["bag_spec_gate"].view(B_o, 2)[:, 0],
    }
    out_w = {
        "scores": out["scores"].view(B_o, 2, K)[:, 1],
        "delta_score": out["delta_score"].view(B_o, 2, K)[:, 1],
        "A_total": out["A_total"].view(B_o, 2, K, K)[:, 1],
        "A_neural": out["A_neural"].view(B_o, 2, K, K)[:, 1],
        "LL": out["LL"].view(B_o, 2, K)[:, 1],
        "bag_spec_gate": out["bag_spec_gate"].view(B_o, 2)[:, 1],
    }
    losses = isodiff_v2_loss(
        out_r,
        out_w,
        bag_valid=valid,
        positive=views["positive"],
        donor_truth=views["donor_truth"],
        use_recip=views["use_recip"],
    )
    return losses, out_r, out_w


@torch.no_grad()
def _validate_v4_held(
    model: IsoDiffV2,
    ema: EMA,
    specs: tuple[IsoDiffTileShape, ...],
    feed: JoinedIsoDiffFeed,
    device: torch.device,
    pool: ThreadPoolExecutor,
) -> dict:
    model.eval()
    tot_loss = 0.0
    tot_mrr_tot = 0.0
    tot_mrr_delta = 0.0
    tot_mrr_fwd = 0.0
    tot_gate_r = 0.0
    tot_gate_f = 0.0
    tot_max_delta = 0.0
    n_c = 0
    with ema.applied():
        for tier, _, buffers in prefetch(feed, feed.epoch(0, validate=True), pool, depth=2):
            spec = specs[tier]
            layout, _ = spec.layout()
            views = batchbuf.views(buffers[0].to(device, non_blocking=True), layout)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses, out_r, out_w = _forward_and_loss(model, spec, views)
            rr_tot, comp = reciprocal_ranks(out_r["scores"], views["positive"], views["valid"])
            rr_del, _ = reciprocal_ranks(out_r["delta_score"], views["positive"], views["valid"])
            rr_fwd, _ = reciprocal_ranks(out_r["LL"], views["positive"], views["valid"])
            c_cnt = int(comp.sum().item())
            if c_cnt > 0:
                tot_loss += float(losses["list_total"].item()) * c_cnt
                tot_mrr_tot += float(rr_tot.sum().item())
                tot_mrr_delta += float(rr_del.sum().item())
                tot_mrr_fwd += float(rr_fwd.sum().item())
                tot_gate_r += float(out_r["bag_spec_gate"][comp].sum().item())
                tot_gate_f += float(out_w["bag_spec_gate"][comp].sum().item())
                tot_max_delta += float(out_r["delta_score"][comp].abs().amax(dim=1).sum().item())
                n_c += c_cnt
    model.train()
    model.extractor.forward_v5.eval()
    d = max(1, n_c)
    return {
        "n_comp": n_c,
        "held_list_loss": round(tot_loss / d, 5),
        "held_mrr_total": round(tot_mrr_tot / d, 5),
        "held_mrr_delta": round(tot_mrr_delta / d, 5),
        "held_mrr_fwd5": round(tot_mrr_fwd / d, 5),
        "held_gate_r": round(tot_gate_r / d, 4),
        "held_gate_f": round(tot_gate_f / d, 4),
        "held_mean_max_delta": round(tot_max_delta / d, 4),
    }


def _save_trainable_ckpt(path: Path, model: IsoDiffV2, ema: EMA, cfg: IsoDiffV2Config, meta: dict) -> None:
    """Save ONLY trainable IsoDiff-v2 weights (~2 MB) cleanly."""
    with ema.applied():
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("extractor.forward_v5.")}
    torch.save({"format": FORMAT, "config": {"model": asdict(cfg)}, "weights": sd, "meta": meta}, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forward-v5", type=Path, default=DEFAULT_FWD5)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--start-epoch", type=int, default=0)
    ap.add_argument("--total-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--profile-steps", type=int, default=0)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    out_dir = check_unsealed(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = compile_cache.pool_size(args.workers)

    t0 = time.monotonic()
    with usage.Scope() as scope:
        if device.type == "cuda":
            torch.empty(0, device=device)
            torch.cuda.reset_peak_memory_stats(device)
            torch.set_float32_matmul_precision("high")

        print("[IsoDiff-v2] Opening strictly V4-clean 4-fold WIDTH=8 feeds...", flush=True)
        specs = tile_shapes()
        feed = open_v4_feeds(specs)

        print(f"[IsoDiff-v2] Loading frozen Forward-v5 ({args.forward_v5})...", flush=True)
        fwd5 = load_forward_v5(check_unsealed(args.forward_v5), device)
        cfg = IsoDiffV2Config()
        torch.manual_seed(20261203)
        model = IsoDiffV2(fwd5, cfg).to(device)
        model.extractor.forward_v5.eval()

        if args.resume is not None and args.resume.is_file():
            st = torch.load(args.resume, map_location="cpu", weights_only=False)
            model.load_state_dict(st["weights"], strict=False)
            print(f"[IsoDiff-v2] Resumed weights from {args.resume}", flush=True)

        t_params = list(model.trainable_parameters())
        n_params = sum(p.numel() for p in t_params)
        print(f"[IsoDiff-v2] Trainable parameters: {n_params:,} (Forward-v5 strictly frozen)", flush=True)

        opt = torch.optim.AdamW(t_params, lr=args.lr, weight_decay=1e-2)
        ema = EMA(t_params, decay=0.997)

        pool = ThreadPoolExecutor(max_workers=max(1, workers))
        try:
            # Estimate total steps for cosine schedule from epoch 0 tile count
            ep0_tiles = feed.epoch(args.start_epoch, validate=False)
            steps_per_epoch = len(ep0_tiles)
            total_steps = args.profile_steps if args.profile_steps > 0 else steps_per_epoch * args.total_epochs
            warmup_steps = min(300, max(20, total_steps // 20))
            print(f"[IsoDiff-v2] Epoch-{args.start_epoch} tiles: {steps_per_epoch}, total_steps: {total_steps}, warmup: {warmup_steps}", flush=True)

            def _set_lr(step_i: int) -> float:
                if step_i < warmup_steps:
                    lr_cur = args.lr * (step_i + 1) / max(1, warmup_steps)
                else:
                    prog = min(1.0, (step_i - warmup_steps) / max(1, total_steps - warmup_steps))
                    lr_cur = 3e-5 + 0.5 * (args.lr - 3e-5) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                return lr_cur

            global_step = args.start_epoch * steps_per_epoch
            best_mrr = -1.0
            history = []
            step_times = []
            nan_count = 0

            for ep in range(args.start_epoch, args.start_epoch + args.epochs):
                tiles = ep0_tiles if ep == args.start_epoch else feed.epoch(ep, validate=False)
                if args.profile_steps > 0:
                    tiles = tiles[: args.profile_steps]
                ep_t0 = time.monotonic()
                run_loss_t = torch.zeros((), device=device)
                run_n = 0
                stat_keys = ("pair_neural", "list_delta", "recip", "foreign_null", "gate_r_mean", "gate_f_mean")
                win_stats_t = {k_s: torch.zeros((), device=device) for k_s in stat_keys}
                win_max_delta_t = torch.zeros((), device=device)
                win_n = 0
                win_recip_t = torch.zeros((), dtype=torch.int64, device=device)
                win_tot_b = 0
                ev_start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                ev_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                model.train()
                model.extractor.forward_v5.eval()

                for tier, _n_own, buffers in prefetch(feed, tiles, pool, depth=2):
                    sample_time = (args.profile_steps > 0) or ((global_step + 1) % 25 == 0)
                    ts = time.monotonic()
                    if sample_time and ev_start is not None:
                        ev_start.record()
                    spec = specs[tier]
                    layout, _ = spec.layout()
                    views = batchbuf.views(buffers[0].to(device, non_blocking=True), layout)
                    lr_cur = _set_lr(global_step)
                    opt.zero_grad(set_to_none=True)

                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        losses, out_r, out_w = _forward_and_loss(model, spec, views)

                    loss = losses["loss"]
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(t_params, 1.0)
                    opt.step()
                    ema.update()

                    if sample_time and ev_end is not None:
                        ev_end.record()
                    run_loss_t = run_loss_t + loss.detach()
                    run_n += 1
                    win_n += 1
                    for k_s in stat_keys:
                        win_stats_t[k_s] = win_stats_t[k_s] + losses[k_s]
                    win_max_delta_t = win_max_delta_t + out_r["delta_score"].detach().abs().amax()
                    win_recip_t = win_recip_t + views["use_recip"][:_n_own].sum()
                    win_tot_b += int(_n_own)
                    global_step += 1

                    if sample_time:
                        if ev_end is not None and ev_start is not None:
                            ev_end.synchronize()
                            dt_ms = float(ev_start.elapsed_time(ev_end))
                        else:
                            dt_ms = (time.monotonic() - ts) * 1000.0
                        step_times.append(dt_ms)
                        if not bool(torch.isfinite(loss).item()):
                            nan_count += 1
                            diag = {k: float(v.item()) for k, v in losses.items()}
                            diag["grad_norm"] = float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
                            print(f"[NONFINITE step={global_step}] {json.dumps(diag)}", flush=True)
                            if nan_count > 3:
                                raise RuntimeError("Too many non-finite losses in IsoDiff-v2 training")

                    if global_step % 500 == 0 or (args.profile_steps > 0 and global_step == args.profile_steps):
                        med_ms = float(np.median(step_times[-100:])) if step_times else 0.0
                        wn = max(1, win_n)
                        print(
                            json.dumps(
                                {
                                    "event": "step",
                                    "ep": ep + 1,
                                    "step": global_step,
                                    "lr": round(lr_cur, 6),
                                    "loss": round(float(run_loss_t.item()) / max(1, run_n), 4),
                                    "pair_n": round(float(win_stats_t["pair_neural"].item()) / wn, 4),
                                    "list_d": round(float(win_stats_t["list_delta"].item()) / wn, 4),
                                    "recip": round(float(win_stats_t["recip"].item()) / wn, 4),
                                    "recip_frac": round(int(win_recip_t.item()) / max(1, win_tot_b), 3),
                                    "for_null": round(float(win_stats_t["foreign_null"].item()) / wn, 4),
                                    "gate_r": round(float(win_stats_t["gate_r_mean"].item()) / wn, 3),
                                    "gate_f": round(float(win_stats_t["gate_f_mean"].item()) / wn, 3),
                                    "max_delta": round(float(win_max_delta_t.item()) / wn, 3),
                                    "ms_p50": round(med_ms, 2),
                                    "vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
                                }
                            ),
                            flush=True,
                        )
                        for k_s in stat_keys:
                            win_stats_t[k_s].zero_()
                        win_max_delta_t.zero_()
                        win_recip_t.zero_()
                        win_n = 0
                        win_tot_b = 0
                    if args.profile_steps > 0 and global_step >= args.profile_steps:
                        break
                run_loss = float(run_loss_t.item())

                if args.profile_steps > 0:
                    prof = {
                        "profile_steps": global_step,
                        "nan_count": nan_count,
                        "ms_p50": round(float(np.median(step_times[5:])) if len(step_times) > 5 else float(np.median(step_times)), 2),
                        "ms_mean": round(float(np.mean(step_times[5:])) if len(step_times) > 5 else float(np.mean(step_times)), 2),
                        "steps_per_epoch": steps_per_epoch,
                        "projected_epoch_min": round(steps_per_epoch * float(np.median(step_times[5:])) / 60000.0, 2),
                        "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
                        "usage": scope.report(),
                    }
                    (out_dir / "profile.json").write_text(json.dumps(prof, indent=2) + "\n")
                    print(f"[PROFILE] {json.dumps(prof)}", flush=True)
                    return

                # End-of-epoch held V4 validation & checkpoint export
                val_res = _validate_v4_held(model, ema, specs, feed, device, pool)
                ep_s = round(time.monotonic() - ep_t0, 1)
                rec = {
                    "epoch": ep + 1,
                    "step": global_step,
                    "train_loss": round(run_loss / max(1, run_n), 5),
                    "ep_wall_s": ep_s,
                    "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
                    **val_res,
                }
                history.append(rec)
                print(f"[EPOCH {ep + 1}] {json.dumps(rec)}", flush=True)

                _save_trainable_ckpt(out_dir / f"epoch{ep + 1}.pt", model, ema, cfg, rec)
                _save_trainable_ckpt(out_dir / "last.pt", model, ema, cfg, rec)
                if val_res["held_mrr_total"] > best_mrr:
                    best_mrr = val_res["held_mrr_total"]
                    _save_trainable_ckpt(out_dir / "best.pt", model, ema, cfg, rec)

            summary = {
                "wall_s": round(time.monotonic() - t0, 2),
                "trainable_params": n_params,
                "nan_count": nan_count,
                "best_held_mrr": best_mrr,
                "history": history,
                "usage": scope.report(),
                "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
            }
            (out_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"[DONE] {json.dumps(summary)}", flush=True)
        finally:
            pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
