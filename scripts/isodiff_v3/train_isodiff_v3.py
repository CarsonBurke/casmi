"""Train IsoDiff-v3 (Anchored Latent-CE + Dual-Backbone Forward-v5 & Forward-v4.5 +
50% Bag-Level CE-Dropout + Hard-Rival Curriculum) on strictly V4 zero-exposure K=8 slates.

Fixes all three diagnosed root causes of IsoDiff-v2:
  1. 0%-CE OOD collapse -> Trunk-once Anchored Latent-CE ({native, 15, 30, 45, 65} eV) inside
     feature extraction + 22-d Zero-CE-safe scan features + Latent-CE multi-energy consistency
     + 50% bag-level CE-dropout during training (applied BEFORE both frozen backbones).
  2. Single-backbone Forward-v5 echo -> Dual-backbone frozen Forward-v4.5-Hybrid-DAG
     (reusing Forward-v5's exact compact_match!) feeding per-peak & per-scan consensus/disagreement.
  3. Easy training rivals (held_mrr=0.973 saturation) & Ep2-3 overfitting -> Hard same-formula
     Top-8 rivals (mined above_truth blockers + high-WL near-isomers + reciprocal real isomers),
     hard-owner curriculum, dropout=0.15, weight_decay=3e-2, label_smoothing=0.03, cosine decay
     over 2 epochs, and dual validation on BOTH native-CE AND 100%-masked 0%-CE held bags.

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO pc_sids, strict V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi import batchbuf, compile_cache, usage  # noqa: E402
from casmi.e2s.kpack import RaggedCollator  # noqa: E402
from casmi.isodiff_v3.extractor import load_forward_v5, load_forward_v45  # noqa: E402
from casmi.isodiff_v3.model import IsoDiffV3, IsoDiffV3Config, isodiff_v3_loss  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.fragment_reader import reciprocal_ranks  # noqa: E402
from casmi.training import EMA  # noqa: E402
from scripts.isodiff_v2.train_isodiff_v2 import (  # noqa: E402
    BASE_CAPS,
    DATA,
    DEFAULT_FWD5,
    DEFAULT_MINED,
    G_CAP_BASE,
    GPEAKS_CAP_BASE,
    HITS,
    MAIN_ROOT,
    MAX_TRAIN_SCANS,
    MAX_VAL_SCANS,
    QUARTER_BANK,
    V4_BANKS,
    V4_CORPUS,
    WIDTH,
    IsoDiffTileShape,
    SimpleAcqs,
    SimpleDraws,
    _open_bank_direct,
    _pack_owners_numba,
    _rebind_physical_domains,
    _subsample_polarity_stratified,
    tile_shapes,
)
from scripts.specworld.train_fragment_reader import plateau_roles, prefetch  # noqa: E402

DEFAULT_FWD45 = MAIN_ROOT / "runs/forward/v45-hybrid-dag/ema_fixed.pt"
FORMAT = "casmi-isodiff-v3"


class IsoDiffV3FoldFeed:
    """Hard-rival WIDTH=8 V4 fold feed combining mined above_truth blockers, high-WL near-isomers,
    real catalogue/measured isomers, polarity-stratified scans, and same-formula foreign null controls.
    """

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
        *,
        max_gen_rivals: int = 4,
    ):
        self.fold = fold
        self.draws = draws
        self.acqs = acqs
        self.owners = owners
        self.held = held
        self.is_pub = is_pub
        self.specs = specs
        self.max_gen_rivals = int(max_gen_rivals)
        self.truth_keys = owners["truth_key"].to_numpy().astype("U14")
        self.proposal_keys = draws.proposal_keys.astype("U14")
        self.comps = owners["component_key"].to_list()
        self.formulas = owners["formula"].to_list()
        self.truth_rank = owners["truth_rank"].fill_null(1).to_numpy().astype(np.int64)
        self.charges = acqs.spectra.charge

        # Detect dual-polarity and 0%-CE owners
        r_off = acqs.right_offsets
        r_sc = acqs.right_scans
        chg_r = self.charges[r_sc]
        has_p = np.array([(chg_r[a:b] > 0).any() for a, b in zip(r_off[:-1], r_off[1:], strict=True)], dtype=bool)
        has_n = np.array([(chg_r[a:b] < 0).any() for a, b in zip(r_off[:-1], r_off[1:], strict=True)], dtype=bool)
        self.is_dual_pol = has_p & has_n

        ce_arr = acqs.spectra.ce
        scan_has_ce = (np.isfinite(ce_arr) & (ce_arr > 0.0)).any(axis=-1)
        self.is_zero_ce = np.array(
            [not scan_has_ce[r_sc[a:b]].any() for a, b in zip(r_off[:-1], r_off[1:], strict=True)], dtype=bool
        )

        # Build HARD rival table per owner (up to WIDTH-1):
        #   1) Mined catalogue blockers (above_truth DESC, incumbent_rank ASC)
        #   2) Mined non-catalogue (writer/edit) hard blockers (above_truth DESC, incumbent_rank ASC, up to max_gen_rivals)
        #   3) Remaining draws catalogue proposals (flag & 1)
        #   4) Remaining draws writer/edit near-isomers (flag & 2 then flag & 4, total non-cat <= max_gen_rivals)
        n_o = len(owners)
        qids = owners["qid"].to_numpy()
        is_cat = (draws.flags & 1) != 0
        is_writer = (draws.flags & 2) != 0
        is_held_k = np.array([k in held_keys for k in self.proposal_keys], dtype=bool)

        bank_tbl = pl.DataFrame(
            {
                "qid": np.repeat(qids, np.diff(draws.offsets)),
                "metric_key": self.proposal_keys,
                "bank_row": np.arange(len(self.proposal_keys), dtype=np.int64),
            }
        )
        mined_all = (
            rivals.select("qid", "metric_key", "source_flags", "above_truth", "incumbent_rank")
            .join(bank_tbl, on=["qid", "metric_key"], how="inner", validate="1:1")
            .sort(["qid", "above_truth", "incumbent_rank"], descending=[False, True, False])
        )
        mined_cat_by_o: dict[int, list[int]] = defaultdict(list)
        mined_gen_by_o: dict[int, list[int]] = defaultdict(list)
        if mined_all.height:
            m_pos = np.searchsorted(qids, mined_all["qid"].to_numpy())
            for o_i, br, sf in zip(
                m_pos.tolist(),
                mined_all["bank_row"].to_list(),
                mined_all["source_flags"].to_list(),
                strict=True,
            ):
                if (int(sf) & 1) != 0:
                    mined_cat_by_o[o_i].append(int(br))
                else:
                    mined_gen_by_o[o_i].append(int(br))

        def _try_add(
            br: int, is_gen_row: bool, *, chosen: list[int], cset: set[int], is_val: bool, n_gen: int
        ) -> tuple[bool, int]:
            if len(chosen) >= WIDTH - 1 or br in cset:
                return False, n_gen
            if (not is_val) and is_held_k[br]:
                return False, n_gen
            if is_gen_row and n_gen >= self.max_gen_rivals:
                return False, n_gen
            chosen.append(br)
            cset.add(br)
            if is_gen_row:
                n_gen += 1
            return True, n_gen

        self.hard_proposals = np.full((n_o, WIDTH - 1), -1, dtype=np.int64)
        self.has_mined_hard = np.zeros(n_o, dtype=bool)
        for i in range(n_o):
            lo, hi = int(draws.offsets[i]), int(draws.offsets[i + 1])
            is_val = bool(held[i])
            chosen: list[int] = []
            cset: set[int] = set()
            n_gen = 0

            # 1) Mined catalogue blockers
            for br in mined_cat_by_o.get(i, ()):
                added, n_gen = _try_add(br, False, chosen=chosen, cset=cset, is_val=is_val, n_gen=n_gen)
                if added:
                    self.has_mined_hard[i] = True
            # 2) Mined writer/edit hard blockers (above_truth first!)
            for br in mined_gen_by_o.get(i, ()):
                added, n_gen = _try_add(br, True, chosen=chosen, cset=cset, is_val=is_val, n_gen=n_gen)
                if added:
                    self.has_mined_hard[i] = True
            # 3) Remaining writer near-isomers (WL-2 median 0.393 -> matches NP500!) up to 2 slots
            #    interleaved with catalogue proposals so EVERY bag has both real cat + tight near-isomers!
            cat_rem = [br for br in range(lo, hi) if is_cat[br] and br not in cset]
            wr_rem = [br for br in range(lo, hi) if (not is_cat[br]) and is_writer[br] and br not in cset]
            ed_rem = [br for br in range(lo, hi) if (not is_cat[br]) and (not is_writer[br]) and br not in cset]
            for br in wr_rem[:2]:
                _, n_gen = _try_add(br, True, chosen=chosen, cset=cset, is_val=is_val, n_gen=n_gen)
            for br in ed_rem[:1]:
                _, n_gen = _try_add(br, True, chosen=chosen, cset=cset, is_val=is_val, n_gen=n_gen)
            for br in cat_rem:
                _, n_gen = _try_add(br, False, chosen=chosen, cset=cset, is_val=is_val, n_gen=n_gen)
            for br in wr_rem[2:] + ed_rem[1:]:
                _, n_gen = _try_add(br, True, chosen=chosen, cset=cset, is_val=is_val, n_gen=n_gen)

            for slot_i, br in enumerate(chosen):
                self.hard_proposals[i, slot_i] = br

        # Same-formula owner index for reciprocal flips, backfill, & same-formula foreign SwapGuard controls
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

    def select_epoch_owners(
        self,
        visit: int,
        *,
        validate: bool = False,
        easy_pub_keep: float = 0.15,
        e180_ratio: float = 0.25,
    ) -> np.ndarray:
        """Hard-owner curriculum: keep 100% of hard/mined/dual-pol/0%-CE public owners + rotated easy pub
        + hard/dual-pol E180 timsTOF owners so starting MRR matches test difficulty instead of 0.973!
        """
        eligible = (self.held == validate) & (self.hard_proposals[:, 0] >= 0)
        if validate:
            return np.flatnonzero(eligible)

        rng = np.random.default_rng(100003 * visit + 37 * self.fold + 19)
        pub_el = eligible & self.is_pub
        is_hard = (self.truth_rank > 1) | self.has_mined_hard
        pub_prio = np.flatnonzero(pub_el & (is_hard | self.is_dual_pol | self.is_zero_ce))
        pub_easy = np.flatnonzero(pub_el & ~(is_hard | self.is_dual_pol | self.is_zero_ce))
        n_easy = min(len(pub_easy), int(round(len(pub_easy) * easy_pub_keep)))
        chosen_pub = (
            np.concatenate((pub_prio, rng.choice(pub_easy, size=n_easy, replace=False)))
            if n_easy > 0
            else pub_prio
        )

        e180_idx = np.flatnonzero(eligible & ~self.is_pub)
        target_e180 = min(len(e180_idx), int(round(len(chosen_pub) * e180_ratio)))
        if target_e180 < len(e180_idx):
            prio = e180_idx[is_hard[e180_idx] | self.is_dual_pol[e180_idx]]
            other = e180_idx[~(is_hard[e180_idx] | self.is_dual_pol[e180_idx])]
            if len(prio) >= target_e180:
                chosen_e180 = rng.choice(prio, size=target_e180, replace=False)
            else:
                need = target_e180 - len(prio)
                chosen_e180 = np.concatenate((prio, rng.choice(other, size=min(need, len(other)), replace=False)))
        else:
            chosen_e180 = e180_idx
        return np.sort(np.concatenate((chosen_pub, chosen_e180)))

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

            fg = self.formula_groups.get((self.formulas[o], bool(self.held[o])))
            peers: list[int] = []
            if fg is not None and len(fg) >= 2:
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

            # 2) Fill hard proposals (mined blockers + near-isomer writer/edit + catalogue)
            for br in self.hard_proposals[o].tolist():
                if br < 0 or slot >= WIDTH:
                    break
                pk = self.proposal_keys[br]
                if pk in used_keys:
                    continue
                mol_rows[pos, slot] = int(d.proposal_rows[br])
                used_keys.add(pk)
                slot += 1

            # 3) Backfill remaining slots with same-formula component-disjoint measured isomers
            foreign_same_f_peer = -1
            rem_peers = [p for p in peers if p != recip_partner and self.truth_keys[p] not in used_keys]
            if (not use_recip[pos]) and rem_peers:
                foreign_same_f_peer = rem_peers.pop()
            for p_o in rem_peers:
                if slot >= WIDTH:
                    break
                pk = self.truth_keys[p_o]
                if pk in used_keys:
                    continue
                mol_rows[pos, slot] = int(d.truth_rows[p_o])
                used_keys.add(pk)
                slot += 1

            r_sc = a.right_scans[a.right_offsets[o] : a.right_offsets[o + 1]]
            r_sc = _subsample_polarity_stratified(r_sc, self.charges, max_sc, o + 31 * visit)
            right_list.append(r_sc)

            if use_recip[pos] and recip_partner >= 0:
                w_sc = a.right_scans[a.right_offsets[recip_partner] : a.right_offsets[recip_partner + 1]]
                w_sc = _subsample_polarity_stratified(w_sc, self.charges, max_sc, recip_partner + 53 * visit)
            elif (not validate) and foreign_same_f_peer >= 0 and ((o + visit) % 2 == 0):
                w_sc = a.right_scans[a.right_offsets[foreign_same_f_peer] : a.right_offsets[foreign_same_f_peer + 1]]
                w_sc = _subsample_polarity_stratified(w_sc, self.charges, max(2, max_sc // 2), foreign_same_f_peer + 71 * visit)
            else:
                w_sc = a.wrong_scans[a.wrong_offsets[o] : a.wrong_offsets[o + 1]]
                w_sc = _subsample_polarity_stratified(w_sc, self.charges, max(2, max_sc // 2), o + 97 * visit)
            wrong_list.append(w_sc)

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
        from casmi.forward.data import BatchOverflow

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


class JoinedIsoDiffV3Feed:
    def __init__(self, feeds: list[IsoDiffV3FoldFeed]):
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


def open_v4_hard_feeds(specs: tuple[IsoDiffTileShape, ...], *, max_gen_rivals: int = 4) -> JoinedIsoDiffV3Feed:
    members = (
        pl.read_parquet(check_unsealed(V4_CORPUS / "members.parquet"), columns=["mol_id", "spectra"])
        .rename({"mol_id": "qid"})
        .cast({"qid": pl.Int64})
    )
    raw_meta_p = check_unsealed(DATA / "corpus/spectra_store/meta.parquet")
    raw_domains = pl.read_parquet(raw_meta_p, columns=["domain_id"])["domain_id"].to_numpy()
    owner_pub = (
        pl.read_parquet(raw_meta_p, columns=["mol_id", "lib"])
        .group_by("mol_id")
        .agg(is_pub=(pl.col("lib") != "enveda-180").any())
        .rename({"mol_id": "qid"})
        .cast({"qid": pl.Int64})
    )

    feeds: list[IsoDiffV3FoldFeed] = []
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
        feeds.append(
            IsoDiffV3FoldFeed(
                fold, draws, acqs, owners, held, rivals, is_pub, held_keys_set, specs, max_gen_rivals=max_gen_rivals
            )
        )
        print(
            f"  [fold {fold}] owners={len(owners)} pub={int(is_pub.sum())} "
            f"mined_hard={int(feeds[-1].has_mined_hard.sum())} dual_pol={int(feeds[-1].is_dual_pol.sum())} "
            f"zero_ce={int(feeds[-1].is_zero_ce.sum())} held={int(held.sum())}",
            flush=True,
        )
    return JoinedIsoDiffV3Feed(feeds)


def _forward_and_loss_v3(
    model: IsoDiffV3,
    spec: IsoDiffTileShape,
    views: dict[str, torch.Tensor],
    *,
    ce_drop_bag: torch.Tensor | None = None,
    label_smoothing: float = 0.03,
):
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
        ce_drop_bag=ce_drop_bag,
    )
    out_r = {
        "scores": out["scores"].view(B_o, 2, K)[:, 0],
        "delta_score": out["delta_score"].view(B_o, 2, K)[:, 0],
        "A_total": out["A_total"].view(B_o, 2, K, K)[:, 0],
        "A_neural": out["A_neural"].view(B_o, 2, K, K)[:, 0],
        "LL": out["LL"].view(B_o, 2, K)[:, 0],
        "LL_v45": out["LL_v45"].view(B_o, 2, K)[:, 0],
        "rel_logit": out["rel_logit"],
        "bag_spec_gate": out["bag_spec_gate"].view(B_o, 2)[:, 0],
        "bag_has_ce": out["bag_has_ce"].view(B_o, 2)[:, 0],
    }
    out_w = {
        "scores": out["scores"].view(B_o, 2, K)[:, 1],
        "delta_score": out["delta_score"].view(B_o, 2, K)[:, 1],
        "A_total": out["A_total"].view(B_o, 2, K, K)[:, 1],
        "A_neural": out["A_neural"].view(B_o, 2, K, K)[:, 1],
        "LL": out["LL"].view(B_o, 2, K)[:, 1],
        "LL_v45": out["LL_v45"].view(B_o, 2, K)[:, 1],
        "bag_spec_gate": out["bag_spec_gate"].view(B_o, 2)[:, 1],
        "bag_has_ce": out["bag_has_ce"].view(B_o, 2)[:, 1],
    }
    losses = isodiff_v3_loss(
        out_r,
        out_w,
        bag_valid=valid,
        positive=views["positive"],
        donor_truth=views["donor_truth"],
        use_recip=views["use_recip"],
        label_smoothing=label_smoothing,
    )
    return losses, out_r, out_w


@torch.no_grad()
def _validate_v4_held_v3(
    model: IsoDiffV3,
    ema: EMA,
    specs: tuple[IsoDiffTileShape, ...],
    feed: JoinedIsoDiffV3Feed,
    device: torch.device,
    pool: ThreadPoolExecutor,
    *,
    force_zero_ce: bool = False,
) -> dict:
    model.eval()
    tot_loss = tot_mrr_tot = tot_mrr_delta = tot_mrr_fwd5 = tot_mrr_v45 = 0.0
    tot_gate_r = tot_gate_f = tot_max_delta = tot_for_delta = 0.0
    n_c = 0
    with ema.applied():
        for tier, _, buffers in prefetch(feed, feed.epoch(0, validate=True), pool, depth=2):
            spec = specs[tier]
            layout, _ = spec.layout()
            views = batchbuf.views(buffers[0].to(device, non_blocking=True), layout)
            ce_drop_bag = (
                torch.ones(2 * spec.owners, dtype=torch.bool, device=device) if force_zero_ce else None
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses, out_r, out_w = _forward_and_loss_v3(
                    model, spec, views, ce_drop_bag=ce_drop_bag, label_smoothing=0.0
                )
            rr_tot, comp = reciprocal_ranks(out_r["scores"], views["positive"], views["valid"])
            rr_del, _ = reciprocal_ranks(out_r["delta_score"], views["positive"], views["valid"])
            rr_fwd, _ = reciprocal_ranks(out_r["LL"], views["positive"], views["valid"])
            rr_v45, _ = reciprocal_ranks(out_r["LL_v45"], views["positive"], views["valid"])
            c_cnt = int(comp.sum().item())
            if c_cnt > 0:
                tot_loss += float(losses["list_total"].item()) * c_cnt
                tot_mrr_tot += float(rr_tot.sum().item())
                tot_mrr_delta += float(rr_del.sum().item())
                tot_mrr_fwd5 += float(rr_fwd.sum().item())
                tot_mrr_v45 += float(rr_v45.sum().item())
                tot_gate_r += float(out_r["bag_spec_gate"][comp].sum().item())
                tot_gate_f += float(out_w["bag_spec_gate"][comp].sum().item())
                tot_max_delta += float(out_r["delta_score"][comp].abs().amax(dim=1).sum().item())
                tot_for_delta += float(out_w["delta_score"][comp].abs().amax(dim=1).sum().item())
                n_c += c_cnt
    model.train()
    model.extractor.forward_v5.eval()
    if model.extractor.forward_v45 is not None:
        model.extractor.forward_v45.eval()
    d = max(1, n_c)
    return {
        "n_comp": n_c,
        "list_loss": round(tot_loss / d, 5),
        "mrr_total": round(tot_mrr_tot / d, 5),
        "mrr_delta": round(tot_mrr_delta / d, 5),
        "mrr_fwd5_lce": round(tot_mrr_fwd5 / d, 5),
        "mrr_fwd45": round(tot_mrr_v45 / d, 5),
        "gate_r": round(tot_gate_r / d, 4),
        "gate_f": round(tot_gate_f / d, 4),
        "mean_max_delta": round(tot_max_delta / d, 4),
        "mean_for_delta": round(tot_for_delta / d, 4),
    }


def _save_trainable_ckpt_v3(path: Path, model: IsoDiffV3, ema: EMA, cfg: IsoDiffV3Config, meta: dict) -> None:
    with ema.applied():
        sd = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if not (k.startswith("extractor.forward_v5.") or k.startswith("extractor.forward_v45."))
        }
    torch.save({"format": FORMAT, "config": {"model": asdict(cfg)}, "weights": sd, "meta": meta}, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forward-v5", type=Path, default=DEFAULT_FWD5)
    ap.add_argument("--forward-v45", type=Path, default=DEFAULT_FWD45)
    ap.add_argument("--no-fwd45", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--start-epoch", type=int, default=0)
    ap.add_argument("--total-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--weight-decay", type=float, default=3e-2)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--ce-drop-prob", type=float, default=0.50)
    ap.add_argument("--max-gen-rivals", type=int, default=4)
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

        print("[IsoDiff-v3] Opening strictly V4-clean 4-fold HARD WIDTH=8 feeds...", flush=True)
        specs = tile_shapes()
        feed = open_v4_hard_feeds(specs, max_gen_rivals=args.max_gen_rivals)

        print(f"[IsoDiff-v3] Loading frozen Forward-v5 ({args.forward_v5})...", flush=True)
        fwd5 = load_forward_v5(check_unsealed(args.forward_v5), device)
        fwd45 = None
        if not args.no_fwd45:
            print(f"[IsoDiff-v3] Loading frozen Forward-v4.5 ({args.forward_v45})...", flush=True)
            fwd45 = load_forward_v45(check_unsealed(args.forward_v45), device)

        cfg = IsoDiffV3Config(dropout=args.dropout, use_fwd45=(not args.no_fwd45))
        torch.manual_seed(20261204)
        model = IsoDiffV3(fwd5, fwd45, cfg).to(device)
        model.extractor.forward_v5.eval()
        if model.extractor.forward_v45 is not None:
            model.extractor.forward_v45.eval()

        if args.resume is not None and args.resume.is_file():
            st = torch.load(args.resume, map_location="cpu", weights_only=False)
            model.load_state_dict(st["weights"], strict=False)
            print(f"[IsoDiff-v3] Resumed weights from {args.resume}", flush=True)

        t_params = list(model.trainable_parameters())
        n_params = sum(p.numel() for p in t_params)
        print(
            f"[IsoDiff-v3] Trainable params: {n_params:,} | ce_drop={args.ce_drop_prob:.2f} "
            f"| use_fwd45={cfg.use_fwd45} | dropout={cfg.dropout} | wd={args.weight_decay}",
            flush=True,
        )

        opt = torch.optim.AdamW(t_params, lr=args.lr, weight_decay=args.weight_decay)
        ema = EMA(t_params, decay=0.996)

        pool = ThreadPoolExecutor(max_workers=max(1, workers))
        try:
            ep0_tiles = feed.epoch(args.start_epoch, validate=False)
            steps_per_epoch = len(ep0_tiles)
            total_steps = args.profile_steps if args.profile_steps > 0 else steps_per_epoch * args.total_epochs
            warmup_steps = min(250, max(20, total_steps // 20))
            print(
                f"[IsoDiff-v3] Epoch-{args.start_epoch} tiles={steps_per_epoch}, total_steps={total_steps}, warmup={warmup_steps}",
                flush=True,
            )

            def _set_lr(step_i: int) -> float:
                if step_i < warmup_steps:
                    lr_cur = args.lr * (step_i + 1) / max(1, warmup_steps)
                else:
                    prog = min(1.0, (step_i - warmup_steps) / max(1, total_steps - warmup_steps))
                    lr_cur = 1e-5 + 0.5 * (args.lr - 1e-5) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                return lr_cur

            global_step = args.start_epoch * steps_per_epoch
            best_score = -1.0
            history = []
            step_times = []
            nan_count = 0

            # Measure step-0 baseline starting MRR on held validation during profile!
            if args.profile_steps > 0:
                val0_nat = _validate_v4_held_v3(model, ema, specs, feed, device, pool, force_zero_ce=False)
                val0_0ce = _validate_v4_held_v3(model, ema, specs, feed, device, pool, force_zero_ce=True)
                print(f"[STEP-0 HELD NAT] {json.dumps(val0_nat)}", flush=True)
                print(f"[STEP-0 HELD 0CE] {json.dumps(val0_0ce)}", flush=True)

            ce_gen = torch.Generator(device=device).manual_seed(20261204 + 1000 * args.start_epoch)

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
                ev_start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                ev_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                model.train()
                model.extractor.forward_v5.eval()
                if model.extractor.forward_v45 is not None:
                    model.extractor.forward_v45.eval()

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

                    # 50% bag-level CE-dropout (consistent across right & wrong views of each owner!)
                    ce_drop_bag = None
                    if args.ce_drop_prob > 0.0:
                        drop_o = torch.rand(spec.owners, generator=ce_gen, device=device) < args.ce_drop_prob
                        ce_drop_bag = drop_o.repeat_interleave(2)

                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        losses, out_r, _out_w = _forward_and_loss_v3(
                            model, spec, views, ce_drop_bag=ce_drop_bag, label_smoothing=0.03
                        )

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
                                raise RuntimeError("Too many non-finite losses in IsoDiff-v3 training")

                    if global_step % 400 == 0 or (args.profile_steps > 0 and global_step == args.profile_steps):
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
                                    "for_null": round(float(win_stats_t["foreign_null"].item()) / wn, 4),
                                    "gate_r": round(float(win_stats_t["gate_r_mean"].item()) / wn, 3),
                                    "gate_f": round(float(win_stats_t["gate_f_mean"].item()) / wn, 3),
                                    "max_delta": round(float(win_max_delta_t.item()) / wn, 3),
                                    "beta_v5": round(float(model.arbitrator.beta_v5.item()), 3),
                                    "beta_v45": round(float(model.arbitrator.beta_v45.item()), 3),
                                    "ms_p50": round(med_ms, 2),
                                    "vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
                                }
                            ),
                            flush=True,
                        )
                        for k_s in stat_keys:
                            win_stats_t[k_s].zero_()
                        win_max_delta_t.zero_()
                        win_n = 0
                    if args.profile_steps > 0 and global_step >= args.profile_steps:
                        break
                run_loss = float(run_loss_t.item())

                if args.profile_steps > 0:
                    p50 = float(np.median(step_times[5:])) if len(step_times) > 5 else float(np.median(step_times))
                    pmean = float(np.mean(step_times[5:])) if len(step_times) > 5 else float(np.mean(step_times))
                    prof = {
                        "profile_steps": global_step,
                        "nan_count": nan_count,
                        "ms_p50": round(p50, 2),
                        "ms_mean": round(pmean, 2),
                        "steps_per_epoch": steps_per_epoch,
                        "projected_epoch_min": round(steps_per_epoch * pmean / 60000.0, 2),
                        "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
                        "step0_held_nat": val0_nat,
                        "step0_held_0ce": val0_0ce,
                        "usage": scope.report(),
                    }
                    (out_dir / "profile.json").write_text(json.dumps(prof, indent=2) + "\n")
                    print(f"[PROFILE] {json.dumps(prof)}", flush=True)
                    return

                # End-of-epoch validation on BOTH native-CE AND 100%-masked 0%-CE held bags!
                val_nat = _validate_v4_held_v3(model, ema, specs, feed, device, pool, force_zero_ce=False)
                val_0ce = _validate_v4_held_v3(model, ema, specs, feed, device, pool, force_zero_ce=True)
                ep_s = round(time.monotonic() - ep_t0, 1)
                rec = {
                    "epoch": ep + 1,
                    "step": global_step,
                    "train_loss": round(run_loss / max(1, run_n), 5),
                    "ep_wall_s": ep_s,
                    "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
                    "beta_v5": round(float(model.arbitrator.beta_v5.item()), 4),
                    "beta_v45": round(float(model.arbitrator.beta_v45.item()), 4),
                    "held_nat": val_nat,
                    "held_0ce": val_0ce,
                }
                history.append(rec)
                print(f"[EPOCH {ep + 1}] {json.dumps(rec)}", flush=True)

                _save_trainable_ckpt_v3(out_dir / f"epoch{ep + 1}.pt", model, ema, cfg, rec)
                _save_trainable_ckpt_v3(out_dir / "last.pt", model, ema, cfg, rec)
                combo_mrr = 0.5 * (val_nat["mrr_delta"] + val_0ce["mrr_delta"])
                if combo_mrr > best_score:
                    best_score = combo_mrr
                    _save_trainable_ckpt_v3(out_dir / "best.pt", model, ema, cfg, rec)

            summary = {
                "wall_s": round(time.monotonic() - t0, 2),
                "trainable_params": n_params,
                "nan_count": nan_count,
                "best_combo_mrr_delta": round(best_score, 5),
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
