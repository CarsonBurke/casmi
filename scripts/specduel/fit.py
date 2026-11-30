"""Fit SpecDuel on domain-rebalanced, same-origin catalogue-only V4 slates with dense reciprocal pairs.

Red-team safeguards built in:
  1. Same-origin rivals ONLY: training rivals are strictly catalogue rivals ((draws.flags & 1) != 0)
     or same-origin measured V4 corpus partners (ZERO Writer-V5 or single-edit rivals).
  2. Domain rebalancing: >= 55% Public NP / Orbitrap / QTOF / ITFT owners, <= 45% enveda-180.
  3. Dense reciprocal measured-pair supervision: component-disjoint same-formula measured partners
     (within fold & held role, matched by public/e180 stratum) injected on ~33% of eligible owners
     (~20k reciprocal flips/epoch), while ~67% keep strictly foreign donors (~100k SwapGuard nulls/epoch).
  4. Strict V4 zero-exposure custody: check_unsealed enforced everywhere; fold-0 component-closed
     validation keys vetoed from all training rivals.
  5. Epoch-1 checkpoint exported cleanly for mandatory Epoch-1 SwapGuard hard kill gate before full fit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import count
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit

from casmi import batchbuf, receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.compile_cache import grant
from casmi.e2s.kpack import COSTS, Costs, RaggedCollator, RaggedShape
from casmi.forward.data import N_PEAK_FEATURES, BatchOverflow
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.specduel.model import SpecDuel, SpecDuelConfig, specduel_loss
from casmi.specworld.data import check_unsealed
from casmi.specworld.fragment_reader import reciprocal_ranks
from casmi.specworld.training import V4_EPOCH_OWNERS, FitThroughput, training_device
from casmi.training import EMA
from scripts.specworld.physics_data import FORWARD_CHECKPOINT
from scripts.specworld.prepare_fragment_reader_acquisitions import open_acquisitions
from scripts.specworld.prepare_fragment_reader_drawings import open_drawings
from scripts.specworld.train_fragment_reader import (
    BASE,
    VAL_MIN_GAIN,
    VAL_PATIENCE,
    plateau_roles,
    prefetch,
    save,
    scan_peaks,
)

FORMAT = "casmi-specduel-v1"
OWNERS = 32
WIDTH = 5
HITS = 20
MAX_TRAIN_SCANS = 8
MAX_VAL_SCANS = 16
G_CAP_BASE = 320
GPEAKS_CAP_BASE = 20480
CHECKPOINT_EVERY = 2000
PROGRESS_SECONDS = 180
DEFAULT_FORWARD = Path("runs/forward/v4-cascade-normuon/ema_fixed.pt")
DEFAULT_MINED = Path("data/tmp/c2_next_20261129/signed/mined")
V4_CORPUS = Path("tmp/omni_np_v4_20261125/corpus")
QUARTER_BANK = Path("tmp/specreader_frag_quarter_20261128")
V4_BANKS = Path("tmp/specreader_frag_20261128/v4-banks")
MINED_FORMAT = "casmi-c2-next-mined-fold-v2"
ROSTER_SHA256 = "5ca2e6ab882f144d214c5eb04fe20c93d76c0363a3e73db43d74cf3ceaaf1c63"


def bank(data: Path, fold: int) -> Path:
    return data / (QUARTER_BANK if fold == 0 else V4_BANKS / f"fold-{fold}")


@dataclass(frozen=True)
class SpecDuelShape:
    raw: RaggedShape
    owners: int = OWNERS
    width: int = WIDTH
    groups: int = G_CAP_BASE
    gpeaks: int = GPEAKS_CAP_BASE

    def layout(self):
        cells = (self.owners, self.width)
        return batchbuf.layout(self.raw.fields() | {
            "bag_mols": (np.int32, cells),
            "inst_owner": (np.int32, (self.raw.spectra,)),
            "inst_cand": (np.int32, (self.raw.spectra,)),
            "inst_group": (np.int32, (self.raw.spectra,)),
            "group_bag": (np.int32, (self.groups,)),
            "group_spec": (np.int32, (self.groups,)),
            "group_real": (np.bool_, (self.groups,)),
            "valid": (np.bool_, cells),
            "mined_valid": (np.bool_, cells),
            "wrong_valid": (np.bool_, cells),
            "positive": (np.bool_, cells),
            "donor_truth": (np.bool_, cells),
            "incumbent": (np.float32, cells),
        })

    def views(self, buffer):
        return batchbuf.views(buffer, self.layout()[0])


def shapes() -> tuple[SpecDuelShape, ...]:
    return tuple(
        SpecDuelShape(
            RaggedShape.from_caps(dict(zip(COSTS, (BASE * mult).tolist(), strict=True)), 128, 256, N_PEAK_FEATURES),
            owners=OWNERS,
            width=WIDTH,
            groups=G_CAP_BASE * mult,
            gpeaks=GPEAKS_CAP_BASE * mult,
        )
        for mult in (1, 2)
    )


def fold_table(root: Path, name: str, seal: dict) -> pl.DataFrame:
    path = require_digest(check_unsealed(root / f"{name}.parquet"), seal["outputs"][f"{name}.parquet"])
    return pl.read_parquet(path)


def physical_donors(acqs, members, owners, scans, held, raw_domains):
    """Bind native physical scan slots (including measured CE and domain) for right and wrong donors."""
    qids = owners["qid"].to_numpy()
    right = members.select("qid", "spectra").explode("spectra", empty_as_null=False).rename({"spectra": "scan"})
    ordered = np.sort(right["scan"].to_numpy())
    slot = np.searchsorted(ordered, right["scan"].to_numpy())
    if (not np.array_equal(slot, acqs.right_scans)
            or not np.array_equal(right["qid"].to_numpy(), np.repeat(qids, np.diff(acqs.right_offsets)))
            or not right.sort("qid", "scan").equals(scans.filter(role="right").select("qid", "scan").cast(right.schema))):
        raise ValueError("fit right acquisitions differ from the signed raw acquisition bank")
    donor = owners["donor_qid"].fill_null(-1).to_numpy()
    donor_i = np.searchsorted(qids, donor).clip(max=len(qids) - 1)
    allowed = (donor >= 0) & (donor == qids[donor_i]) & (held == held[donor_i])
    eligible = owners.filter(allowed).select("qid", "donor_qid")
    available = (scans.filter(role="wrong").join(eligible, on="qid", how="inner", validate="m:1")
                 .sort("qid", "scan"))
    wrong = np.searchsorted(ordered, available["scan"].to_numpy())
    owner_i = np.searchsorted(qids, available["qid"].to_numpy())
    offsets = np.r_[0, np.cumsum(np.bincount(owner_i, minlength=len(qids)))]
    domains = acqs.spectra.domain_id.copy()
    domains[:len(ordered)] = raw_domains[ordered]
    spectra = replace(acqs.spectra, domain_id=domains)
    return replace(
        acqs, spectra=spectra, wrong_offsets=offsets, wrong_scans=wrong,
        donor_qids=np.where(allowed, donor, -1), donor_keys=owners["donor_key"].fill_null("").to_numpy(),
    )


def build_catalogue_slates(draws, owners, rivals, held: np.ndarray, held_keys: set[str]):
    """Build strictly SAME-ORIGIN CATALOGUE-ONLY slates (flags & 1 != 0), prioritizing mined hard rivals."""
    n_owners = len(owners)
    qids = owners["qid"].to_numpy()
    pkeys = draws.proposal_keys.astype("U14")
    is_cat = (draws.flags & 1) != 0
    is_held_key = np.array([k in held_keys for k in pkeys], dtype=np.bool_)

    # Map mined catalogue hard rivals (strictly source_flags & 1 != 0) to (bank_row, margin).
    cat_rivals = rivals.filter((pl.col("source_flags") & 1) != 0)
    bank_table = pl.DataFrame({
        "qid": np.repeat(qids, np.diff(draws.offsets)),
        "metric_key": pkeys,
        "bank_row": np.arange(len(pkeys), dtype=np.int64),
    })
    mined_cat = (
        cat_rivals.select("qid", "metric_key", "incumbent_rank", "margin")
        .join(bank_table, on=["qid", "metric_key"], how="inner", validate="1:1")
        .sort("qid", "incumbent_rank")
    )
    mined_by_owner: dict[int, list[tuple[int, float]]] = defaultdict(list)
    if mined_cat.height:
        m_pos = np.searchsorted(qids, mined_cat["qid"].to_numpy())
        for o_i, br, mg in zip(m_pos.tolist(), mined_cat["bank_row"].to_list(), mined_cat["margin"].to_list(), strict=True):
            mined_by_owner[o_i].append((int(br), float(mg)))

    proposals = np.full((n_owners, WIDTH - 1), -1, dtype=np.int64)
    mined_mask = np.zeros((n_owners, WIDTH), dtype=np.bool_)
    margin = np.zeros((n_owners, WIDTH), dtype=np.float32)
    mined_mask[:, 0] = True

    for i in range(n_owners):
        lo, hi = int(draws.offsets[i]), int(draws.offsets[i + 1])
        is_val = bool(held[i])
        chosen: list[int] = []
        chosen_set: set[int] = set()
        # 1) Mined same-origin catalogue hard rivals first.
        for br, mg in mined_by_owner.get(i, ()):
            if not is_val and is_held_key[br]:
                continue
            if len(chosen) < WIDTH - 1 and br not in chosen_set:
                slot = len(chosen)
                proposals[i, slot] = br
                mined_mask[i, slot + 1] = True
                margin[i, slot + 1] = mg
                chosen.append(br)
                chosen_set.add(br)
        # 2) Backfill from remaining same-origin catalogue rivals in the signed V4 bank.
        if len(chosen) < WIDTH - 1:
            for br in range(lo, hi):
                if not is_cat[br]:
                    continue
                if not is_val and is_held_key[br]:
                    continue
                if br in chosen_set:
                    continue
                slot = len(chosen)
                proposals[i, slot] = br
                chosen.append(br)
                chosen_set.add(br)
                if len(chosen) == WIDTH - 1:
                    break

    return proposals, mined_mask, margin


def build_reciprocal_partners(owners: pl.DataFrame, held: np.ndarray, is_pub: np.ndarray, seed: int = 20261129) -> np.ndarray:
    """Mine dense same-fold, same-formula, component-disjoint measured partners matched by (held, is_pub)."""
    n = len(owners)
    partners = np.full(n, -1, dtype=np.int64)
    formulas = owners["formula"].to_list()
    comps = owners["component_key"].to_list()
    groups: dict[tuple[str, bool, bool], list[int]] = defaultdict(list)
    for i in range(n):
        groups[(formulas[i], bool(held[i]), bool(is_pub[i]))].append(i)

    rng = np.random.default_rng(seed)
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        arr = np.array(idxs, dtype=np.int64)
        rng.shuffle(arr)
        # Group by component_key so every pair crosses distinct structural families!
        by_comp: dict[str, list[int]] = defaultdict(list)
        for idx in arr.tolist():
            by_comp[comps[idx]].append(idx)
        if len(by_comp) < 2:
            continue
        # Interleave components (largest first) and pair each owner with a different-component owner.
        ordered_comps = sorted(by_comp.values(), key=len, reverse=True)
        flat = []
        max_len = len(ordered_comps[0])
        for k in range(max_len):
            for c_list in ordered_comps:
                if k < len(c_list):
                    flat.append(c_list[k])
        m = len(flat)
        for pos in range(m):
            a = flat[pos]
            b = flat[(pos + 1) % m]
            if comps[a] != comps[b]:
                partners[a] = b
    return partners


def _subsample_scans(scans: np.ndarray, max_scans: int, seed_val: int) -> np.ndarray:
    """Deterministically keep up to max_scans scans, spreading across scan order (which groups CEs/adducts)."""
    n = len(scans)
    if n <= max_scans:
        return scans
    step = n / max_scans
    off = seed_val % n
    idx = (np.floor(np.arange(max_scans) * step).astype(np.int64) + off) % n
    idx = np.unique(idx)
    return scans[idx]


@njit(cache=True, nogil=True)
def pack_owners_specduel(cost: np.ndarray, cap: np.ndarray, max_owners: int) -> np.ndarray:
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


class SpecDuelFoldFeed:
    """Same-origin catalogue-only fold feed with domain labels and dense reciprocal partners."""

    def __init__(self, fold: int, draws, acqs, owners: pl.DataFrame, held: np.ndarray,
                 rivals: pl.DataFrame, is_pub: np.ndarray, held_keys: set[str], specs: tuple[SpecDuelShape, ...]):
        self.fold = fold
        self.draws = draws
        self.acqs = acqs
        self.owners = owners
        self.held = held
        self.is_pub = is_pub
        self.specs = specs
        self.proposals, self.mined_mask, self.margin = build_catalogue_slates(draws, owners, rivals, held, held_keys)
        self.partners = build_reciprocal_partners(owners, held, is_pub, seed=20261129 + fold)
        self.truth_keys = owners["truth_key"].to_numpy().astype("U14")
        self.proposal_keys = draws.proposal_keys.astype("U14")
        self.donor_keys = acqs.donor_keys.astype("U14")
        self.has_foreign = acqs.donor_qids >= 0
        self.has_mined_cat = self.mined_mask[:, 1:].any(axis=1)
        self.collators = tuple(RaggedCollator(draws.store, acqs.spectra, s.raw) for s in specs)
        self.layouts = tuple(s.layout() for s in specs)
        self.tier_caps = tuple(
            np.r_[BASE * mult, G_CAP_BASE * mult, GPEAKS_CAP_BASE * mult].astype(np.int64)
            for mult in (1, 2)
        )

    def select_epoch_owners(self, visit: int, *, validate: bool = False, e180_ratio: float = 0.65) -> np.ndarray:
        """Select epoch owners: 100% eligible public NP/Orbitrap/QTOF + rotated E180 subsample (<= 45%)."""
        eligible = (self.held == validate) & ((self.proposals[:, 0] >= 0) | (self.partners >= 0))
        if validate:
            return np.flatnonzero(eligible)
        pub_idx = np.flatnonzero(eligible & self.is_pub)
        e180_idx = np.flatnonzero(eligible & ~self.is_pub)
        # Prioritize E180 owners with mined catalogue hard rivals, rotating deterministically by visit.
        target_e180 = min(len(e180_idx), int(round(len(pub_idx) * e180_ratio)))
        if target_e180 < len(e180_idx):
            rng = np.random.default_rng(100003 * visit + 37 * self.fold + 7)
            hard = e180_idx[self.has_mined_cat[e180_idx]]
            other = e180_idx[~self.has_mined_cat[e180_idx]]
            if len(hard) >= target_e180:
                chosen_e180 = rng.choice(hard, size=target_e180, replace=False)
            else:
                need = target_e180 - len(hard)
                extra = rng.choice(other, size=min(need, len(other)), replace=False)
                chosen_e180 = np.concatenate((hard, extra))
        else:
            chosen_e180 = e180_idx
        return np.sort(np.concatenate((pub_idx, chosen_e180)))

    def build_owner_plans(self, owner_idxs: np.ndarray, visit: int, *, validate: bool = False):
        """Construct per-owner molecule rows, right/wrong scans, and roles (reciprocal vs foreign)."""
        d, a = self.draws, self.acqs
        max_sc = MAX_VAL_SCANS if validate else MAX_TRAIN_SCANS
        n = len(owner_idxs)
        mol_rows = np.full((n, WIDTH), -1, dtype=np.int64)
        mined_v = np.zeros((n, WIDTH), dtype=np.bool_)
        inc_m = np.zeros((n, WIDTH), dtype=np.float32)
        donor_truth = np.zeros((n, WIDTH), dtype=np.bool_)
        use_recip = np.zeros(n, dtype=np.bool_)
        right_list: list[np.ndarray] = []
        wrong_list: list[np.ndarray] = []

        for idx_pos, o in enumerate(owner_idxs.tolist()):
            mol_rows[idx_pos, 0] = int(d.truth_rows[o])
            mined_v[idx_pos, 0] = True
            tkey = self.truth_keys[o]
            partner = int(self.partners[o])
            # Reciprocal flip on ~33% of partner-eligible training owners; foreign null on ~67%!
            recip_active = (not validate) and (partner >= 0) and ((o + visit) % 3 == 0)
            used_keys = {tkey}
            slot = 1
            if recip_active:
                pkey = self.truth_keys[partner]
                mol_rows[idx_pos, slot] = int(d.truth_rows[partner])
                donor_truth[idx_pos, slot] = True
                use_recip[idx_pos] = True
                used_keys.add(pkey)
                slot += 1

            # Fill remaining slots from same-origin catalogue rivals.
            for c in range(WIDTH - 1):
                if slot >= WIDTH:
                    break
                br = int(self.proposals[o, c])
                if br < 0:
                    continue
                rk = self.proposal_keys[br]
                if rk in used_keys:
                    continue
                mol_rows[idx_pos, slot] = int(d.proposal_rows[br])
                if self.mined_mask[o, c + 1]:
                    mined_v[idx_pos, slot] = True
                    inc_m[idx_pos, slot] = self.margin[o, c + 1]
                used_keys.add(rk)
                slot += 1

            r_scans = a.right_scans[a.right_offsets[o]:a.right_offsets[o + 1]]
            r_scans = _subsample_scans(r_scans, max_sc, o * 31 + visit)
            right_list.append(r_scans)

            if validate:
                wrong_list.append(np.empty(0, dtype=np.int64))
            elif recip_active:
                w_scans = a.right_scans[a.right_offsets[partner]:a.right_offsets[partner + 1]]
                w_scans = _subsample_scans(w_scans, max_sc, partner * 31 + visit)
                wrong_list.append(w_scans)
            elif self.has_foreign[o] and self.donor_keys[o] not in used_keys:
                w_scans = a.wrong_scans[a.wrong_offsets[o]:a.wrong_offsets[o + 1]]
                w_scans = _subsample_scans(w_scans, max_sc, o * 17 + visit)
                wrong_list.append(w_scans)
            else:
                wrong_list.append(np.empty(0, dtype=np.int64))

        return mol_rows, mined_v, inc_m, donor_truth, right_list, wrong_list

    def epoch(self, visit: int, *, validate: bool = False):
        owner_idxs = self.select_epoch_owners(visit, validate=validate)
        mol_rows, mined_v, inc_m, donor_truth, right_list, wrong_list = self.build_owner_plans(
            owner_idxs, visit, validate=validate
        )
        # Compute conservative per-owner resource cost for static tile packing.
        st = self.draws.store
        sp = self.acqs.spectra
        n = len(owner_idxs)
        valid = mol_rows >= 0
        safe_m = np.maximum(mol_rows, 0)
        count = valid.sum(axis=1)
        atom = ((st.atom_off[safe_m + 1] - st.atom_off[safe_m]) * valid).sum(axis=1)
        frag = ((st.frag_off[safe_m + 1] - st.frag_off[safe_m]) * valid).sum(axis=1)
        bond = ((st.bond_off[safe_m + 1] - st.bond_off[safe_m]) * valid).sum(axis=1)
        form = ((st.formula_off[safe_m + 1] - st.formula_off[safe_m]) * valid).sum(axis=1)
        codes = (((st.atom_off[safe_m + 1] - st.atom_off[safe_m]) ** 2) * valid).sum(axis=1)
        pk_lens = np.diff(sp.off)
        r_n = np.array([len(s) for s in right_list], dtype=np.int64)
        w_n = np.array([len(s) for s in wrong_list], dtype=np.int64)
        r_pk = np.array([int(pk_lens[s].sum()) if len(s) else 0 for s in right_list], dtype=np.int64)
        w_pk = np.array([int(pk_lens[s].sum()) if len(s) else 0 for s in wrong_list], dtype=np.int64)
        scans = r_n + w_n
        pks = r_pk + w_pk
        cost = np.column_stack((
            count, atom + count, frag, bond, form, codes,
            scans, pks, scans * count, form * scans, frag * scans, pks * count,
            np.zeros(n, dtype=np.int64),
            scans, pks,
        ))
        cap0 = self.tier_caps[0]
        cap1 = self.tier_caps[1]
        # Exclude any pathological single owner exceeding tier 1 (never expected with MAX_TRAIN_SCANS=8).
        fit_mask = np.all(cost[:, :-3] <= cap1[:-3], axis=1) & (cost[:, -2] <= cap1[-2]) & (cost[:, -1] <= cap1[-1])
        keep = np.flatnonzero(fit_mask)
        burden = np.max(cost[keep, :12] / np.maximum(cap0[:12], 1), axis=1)
        burden = np.maximum(burden, np.max(cost[keep, 13:] / np.maximum(cap0[13:], 1), axis=1))

        rng = np.random.default_rng(20261129 + 997 * visit + 13 * self.fold)
        order = keep[rng.permutation(len(keep))] if not validate else keep
        blocks = np.array_split(order, max(1, math.ceil(len(order) / 2048)))
        tiles = []
        for blk in blocks:
            b_sub = np.max(cost[blk, :12] / np.maximum(cap0[:12], 1), axis=1)
            b_sub = np.maximum(b_sub, np.max(cost[blk, 13:] / np.maximum(cap0[13:], 1), axis=1))
            blk = blk[np.argsort(b_sub, kind="stable")]
            b_sub = np.sort(b_sub)
            for tier, members in enumerate((blk[b_sub <= 1.0], blk[b_sub > 1.0])):
                if len(members) == 0:
                    continue
                cap = self.tier_caps[tier]
                ends = pack_owners_specduel(cost[members], cap, self.specs[tier].owners)
                for lo, hi in zip(np.r_[0, ends[:-1]], ends, strict=True):
                    rows = members[lo:hi]
                    tiles.append((
                        self.fold, tier,
                        mol_rows[rows], mined_v[rows], inc_m[rows], donor_truth[rows],
                        [right_list[r] for r in rows], [wrong_list[r] for r in rows],
                    ))
        if not validate:
            tiles = [tiles[i] for i in rng.permutation(len(tiles))]
        return tiles

    def stage(self, desc):
        _, tier, mol_rows, mined_v, inc_m, donor_truth, right_list, wrong_list = desc
        mols, scans, i_own, i_cand, i_grp = [], [], [], [], []
        g_bag, g_raw_spec = [], []
        g_idx = 0
        n_own = len(mol_rows)
        for o in range(n_own):
            valid_c = [c for c in range(WIDTH) if mol_rows[o, c] >= 0]
            for s in right_list[o]:
                g_bag.append(2 * o)
                g_raw_spec.append(int(s))
                for c in valid_c:
                    mols.append(int(mol_rows[o, c]))
                    scans.append(int(s))
                    i_own.append(o)
                    i_cand.append(c)
                    i_grp.append(g_idx)
                g_idx += 1
            if len(wrong_list[o]):
                for s in wrong_list[o]:
                    g_bag.append(2 * o + 1)
                    g_raw_spec.append(int(s))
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
        packed_meta = (
            mol_arr, scan_arr,
            np.asarray(i_own, dtype=np.int32),
            np.asarray(i_cand, dtype=np.int32),
            np.asarray(i_grp, dtype=np.int32),
            np.asarray(g_bag, dtype=np.int32),
        )
        return desc, packed_meta

    def collate(self, staged, pin: bool):
        desc, (mol_arr, scan_arr, i_own, i_cand, i_grp, g_bag) = staged
        _, tier, mol_rows, mined_v, inc_m, donor_truth, right_list, wrong_list = desc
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
            # Rare overflow on token rows/fragment slots: retry in tier 1 if currently in tier 0.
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
        # Map each (owner, cand) to its unique molecule index in the collated batch via i_mol!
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
        has_w = np.array([len(w) > 0 for w in wrong_list], dtype=np.bool_)
        wrong_n = valid_n & has_w[:, None]
        pos_n = np.zeros((n_own, WIDTH), dtype=np.bool_)
        pos_n[:, 0] = valid_n[:, 0]

        for name, val in (
            ("valid", valid_n),
            ("mined_valid", mined_v),
            ("wrong_valid", wrong_n),
            ("positive", pos_n),
            ("donor_truth", donor_truth),
            ("incumbent", inc_m),
        ):
            views[name][:n_own] = val
            views[name][n_own:] = 0

        return tier, n_own, (buf,)


class JoinedSpecDuelFeed:
    """Joins all 4 V4 folds cleanly for epoch iteration, staging, and collation."""

    def __init__(self, feeds: list[SpecDuelFoldFeed]):
        self.feeds = feeds

    def epoch(self, visit: int, *, validate: bool = False):
        if validate:
            return self.feeds[0].epoch(0, validate=True)
        tiles = [t for feed in self.feeds for t in feed.epoch(visit, validate=False)]
        rng = np.random.default_rng(7919 * visit + 29)
        return [tiles[i] for i in rng.permutation(len(tiles))]

    def stage(self, desc):
        return self.feeds[desc[0]].stage(desc)

    def collate(self, staged, pin: bool):
        return self.feeds[staged[0][0]].collate(staged, pin)


def open_feeds(data: Path, mined_root: Path, specs: tuple[SpecDuelShape, ...]):
    v4 = check_unsealed(data / V4_CORPUS / "manifest.json")
    corpus = json.loads(v4.read_text())
    source = require_digest(check_unsealed(v4.with_name("members.parquet")), corpus["outputs"]["members.parquet"])
    members = pl.read_parquet(source, columns=["mol_id", "spectra"]).rename({"mol_id": "qid"}).cast({"qid": pl.Int64})

    # Public vs E180 owner classification from signed raw spectrum metadata (no labels, pure library source).
    raw_meta_path = check_unsealed(data / "corpus/spectra_store/meta.parquet")
    owner_pub = (
        pl.read_parquet(raw_meta_path, columns=["mol_id", "lib"])
        .group_by("mol_id")
        .agg(is_pub=(pl.col("lib") != "enveda-180").any())
        .rename({"mol_id": "qid"})
        .cast({"qid": pl.Int64})
    )

    feeds, stamps, total_owners = [], [], 0
    held_keys_set: set[str] = set()
    raw_domains, raw_meta = None, None
    for fold in range(4):
        folder = check_unsealed(mined_root / f"fold-{fold}")
        stamp = folder / "manifest.json"
        seal = json.loads(stamp.read_text())
        if (seal["format"] != MINED_FORMAT or seal["fold"] != fold
                or seal["roster_root"]["sha256"] != ROSTER_SHA256
                or seal["roster"]["v4"] != receipt.file_digest(v4)):
            raise ValueError(f"fold {fold}: mined roster signature mismatch")
        owners = fold_table(folder, "owners", seal).sort("qid")
        rivals = fold_table(folder, "rivals", seal)
        scans = fold_table(folder, "scans", seal)
        home = bank(data, fold)
        draws = open_drawings(home / "drawings", fold=fold)
        acqs = open_acquisitions(home / "acquisitions", fold=fold)
        if not np.array_equal(owners["qid"].to_numpy(), draws.qids) or not np.array_equal(acqs.qids, draws.qids):
            raise ValueError(f"fold {fold}: mined rows disagree with signed drawing/acquisition bank")
        held = plateau_roles(owners["component_key"].to_numpy()) if fold == 0 else np.zeros(len(owners), bool)
        if fold == 0:
            held_keys_set = set(owners.filter(held)["truth_key"].to_list())
        physical = owners.select("qid").join(members, on="qid", how="left", validate="1:1", maintain_order="left")
        meta = check_unsealed(Path(seal["physical"]["raw"]) / "meta.parquet")
        if not receipt.matches_file_identity(meta, seal["physical"]["physical"]["meta.parquet"]):
            raise ValueError("signed Forward domain metadata changed")
        if raw_domains is None:
            raw_domains = pl.read_parquet(meta, columns=["domain_id"])["domain_id"].to_numpy()
            raw_meta = meta
        elif meta != raw_meta:
            raise ValueError("V4 folds disagree on raw domain source")
        acqs = physical_donors(acqs, physical, owners, scans, held, raw_domains)
        is_pub = (
            owners.select("qid")
            .join(owner_pub, on="qid", how="left", validate="1:1", maintain_order="left")["is_pub"]
            .fill_null(False)
            .to_numpy()
        )
        feeds.append(SpecDuelFoldFeed(fold, draws, acqs, owners, held, rivals, is_pub, held_keys_set, specs))
        stamps.append({"mined": receipt.file_digest(stamp), "drawings": draws.binding, "raw_bank": acqs.binding})
        total_owners += len(owners)
    if total_owners != V4_EPOCH_OWNERS:
        raise ValueError(f"expected {V4_EPOCH_OWNERS} signed V4 owners, got {total_owners}")
    return JoinedSpecDuelFeed(feeds), stamps


def open_forward(path: Path, device: torch.device):
    stamp = receipt.file_digest(check_unsealed(path))
    if stamp["sha256"] != FORWARD_CHECKPOINT:
        raise ValueError("expected the zero-exposure Forward-v4.0 checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    forward = ForwardModel(ForwardConfig(**saved["config"]["model"]))
    forward.load_state_dict(saved["weights"], strict=True)
    return forward.to(device), stamp


def _to_device_views(buf: torch.Tensor, spec: SpecDuelShape, device: torch.device) -> dict[str, torch.Tensor]:
    layout, _ = spec.layout()
    dev_buf = buf.to(device, non_blocking=True)
    return batchbuf.views(dev_buf, layout)


def _forward_and_loss(model: SpecDuel, spec: SpecDuelShape, views: dict[str, torch.Tensor]):
    B_o, K = spec.owners, spec.width
    valid = views["valid"]
    wrong_valid = views["wrong_valid"]
    bag_cand_valid = torch.stack((valid, valid & wrong_valid), dim=1).reshape(2 * B_o, K)
    out = model.forward_ragged(
        views, spec.raw, HITS,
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
    scores = out["scores"].view(B_o, 2, K)
    scores_neural = out["scores_neural"].view(B_o, 2, K)
    A = out["A"].view(B_o, 2, K, K)
    A_neural = out["A_neural"].view(B_o, 2, K, K)
    bg = out["bag_spec_gate"].view(B_o, 2)
    s_right, s_wrong = scores[:, 0], scores[:, 1]
    A_right, A_wrong = A[:, 0], A[:, 1]
    A_neural_wrong = A_neural[:, 1]
    s_neural_wrong = scores_neural[:, 1]
    loss, parts = specduel_loss(
        s_right, A_right, s_wrong, A_wrong, A_neural_wrong,
        incumbent=views["incumbent"],
        positive=views["positive"],
        valid=valid,
        mined_valid=views["mined_valid"],
        wrong_valid=wrong_valid,
        donor_truth=views["donor_truth"],
        anchor_scale=model.arbitrator.anchor_scale,
        s_neural_wrong=s_neural_wrong,
        rel_logit=out["rel_logit"],
        group_real=views["group_real"],
        bag_spec_gate_right=bg[:, 0],
        bag_spec_gate_wrong=bg[:, 1],
    )
    return loss, parts, s_right, out["LL"].view(B_o, 2, K)[:, 0]


@torch.no_grad()
def validate(model: SpecDuel, ema: EMA, specs: tuple[SpecDuelShape, ...], feed: JoinedSpecDuelFeed,
             device: torch.device, pool: ThreadPoolExecutor, depth: int):
    model.eval()
    totals = torch.zeros(4, dtype=torch.float64, device=device)  # loss, mrr_specduel, mrr_fwd, n_comp
    with ema.applied():
        for tier, _, buffers in prefetch(feed, feed.epoch(0, validate=True), pool, depth):
            spec = specs[tier]
            views = _to_device_views(buffers[0], spec, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, parts, s_right, ll_right = _forward_and_loss(model, spec, views)
            rr_sd, comp = reciprocal_ranks(s_right, views["positive"], views["valid"])
            rr_fw, _ = reciprocal_ranks(ll_right, views["positive"], views["valid"])
            c_sum = comp.sum().double()
            totals[0] += parts["standalone"].double() * c_sum
            totals[1] += rr_sd.double().sum()
            totals[2] += rr_fw.double().sum()
            totals[3] += c_sum
    model.train()
    model.extractor.forward_model.eval()
    l_sum, mrr_sd, mrr_fw, n_c = totals.tolist()
    if not n_c or not math.isfinite(l_sum):
        raise ValueError("held validation has no finite competitive rows")
    return l_sum / n_c, mrr_sd / n_c, mrr_fw / n_c, int(n_c)


def log(event: str, **values):
    print(json.dumps({"event": event, **values}), flush=True)


def fit(data: Path, mined: Path, forward_path: Path, out: Path, *,
        profile_steps: int | None = None, max_epochs: int = 5, total_epochs: int = 3, lr: float = 3e-4,
        use_compile: bool = True, soft_seconds: float | None = None):
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("SpecDuel fit requires mlq and gpuscope")
    out.mkdir(parents=True, exist_ok=True)
    last, end = out / "last.pt", out / "result.json"
    if end.exists() or (profile_steps and last.exists()):
        raise FileExistsError(out)

    specs = shapes()
    log("open_inputs")
    joined, parts_stamp = open_feeds(data, mined, specs)
    device = training_device()
    forward_model, fwd_stamp = open_forward(forward_path, device)
    cfg = SpecDuelConfig()
    torch.manual_seed(29)
    model = SpecDuel(forward_model, cfg).to(device)
    model.extractor.forward_model.eval()

    binding = {
        "format": FORMAT,
        "folds": parts_stamp,
        "forward": fwd_stamp,
        "cfg": asdict(cfg),
        "code": receipt.file_digest(Path(__file__)),
        "model_code": receipt.file_digest(Path(SpecDuel.forward_ragged.__code__.co_filename)),
    }
    params = model.trainable_parameters()
    n_trainable = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2, fused=True)
    ema = EMA(params, decay=0.995, fused=True)

    step, start_epoch, cursor, best, stale, history = 0, 1, 0, math.inf, 0, []
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        if state["binding"] != binding:
            raise ValueError("fit inputs or model code changed since last checkpoint")
        model.extractor.adapter.load_state_dict(state["adapter"])
        model.arbitrator.load_state_dict(state["arbitrator"])
        opt.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        step, start_epoch, cursor, best, stale, history = (
            state[k] for k in ("step", "epoch", "cursor", "best", "stale", "history")
        )

    def trainable_state():
        return {
            "adapter": model.extractor.adapter.state_dict(),
            "arbitrator": model.arbitrator.state_dict(),
            "cfg": asdict(cfg),
            "binding": binding,
            "format": FORMAT,
        }

    def checkpoint(epoch: int, at: int):
        save(last, {
            **trainable_state(),
            "optimizer": opt.state_dict(),
            "ema": ema.state_dict(),
            "step": step, "epoch": epoch, "cursor": at,
            "best": best, "stale": stale, "history": history,
        })

    stop = False

    def request_yield(_sig, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGUSR1, request_yield)
    workers = max(1, min(4, grant() - 1))
    started = time.monotonic()
    progress = started

    # Log exact domain composition of Epoch 1.
    e1_pub = sum(int(f.is_pub[f.select_epoch_owners(1)].sum()) for f in joined.feeds)
    e1_tot = sum(len(f.select_epoch_owners(1)) for f in joined.feeds)
    e1_rec = sum(int((f.partners[f.select_epoch_owners(1)] >= 0).sum()) for f in joined.feeds)
    log(
        "fit_start",
        updates=step, trainable_params=n_trainable,
        epoch1_owners=e1_tot, epoch1_public_owners=e1_pub,
        epoch1_public_share=round(e1_pub / max(e1_tot, 1), 4),
        epoch1_recip_eligible=e1_rec,
    )

    step_fns = []
    for spec in specs:
        def _fn(views, spec=spec):
            return _forward_and_loss(model, spec, views)
        step_fns.append(torch.compile(_fn, dynamic=False) if use_compile else _fn)

    # Pre-fit baseline check on fold-0 held validation (step 0 should match Forward-v4.0!).
    with ThreadPoolExecutor(workers) as threads, FitThroughput() as timing, usage.Scope() as scope:
        if step == 0 and not profile_steps:
            l0, mrr_sd0, mrr_fw0, n0 = validate(model, ema, specs, joined, device, threads, workers * 2)
            log("step0_val", held_loss=l0, held_mrr=mrr_sd0, held_fwd_mrr=mrr_fw0, held_owners=n0)

        for epoch in count(start_epoch):
            if epoch > max_epochs:
                break
            offset = cursor if epoch == start_epoch else 0
            plan = joined.epoch(epoch, validate=False)
            if not 0 <= offset < len(plan):
                raise ValueError(f"resume cursor {offset} outside epoch len {len(plan)}")
            parts = plan[offset:]
            if profile_steps:
                parts = parts[:profile_steps]
            run_start = time.monotonic()
            begin, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            warm_start = run_start
            begin.record()

            loss_keys = ("total", "standalone", "pair", "anchor", "recip", "null_ent", "null_quad", "gate_r", "gate_f")
            acc_gpu = torch.zeros(len(loss_keys), dtype=torch.float64, device=device)
            acc_n = 0
            warmup_steps = 300
            sched_total = max(total_epochs * len(plan), warmup_steps + 1)

            for i, (tier, _, buffers) in enumerate(prefetch(joined, parts, threads, workers * 2), offset + 1):
                if i - offset == 17:
                    torch.cuda.synchronize()
                    warm_start = time.monotonic()
                    begin.record()
                spec = specs[tier]
                views = _to_device_views(buffers[0], spec, device)

                # Linear warmup for first 300 steps, then cosine decay to 0.1*lr across total_epochs.
                if step < warmup_steps:
                    cur_lr = lr * float(step + 1) / float(warmup_steps)
                else:
                    frac = min(1.0, float(step - warmup_steps) / float(sched_total - warmup_steps))
                    cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, lparts, _, _ = step_fns[tier](views)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                ema.update()
                step += 1

                # Accumulate loss breakdown on GPU with ZERO host-device synchronization per step!
                acc_gpu += torch.stack([lparts[k] for k in loss_keys]).double()
                acc_n += 1

                now = time.monotonic()
                if now - progress >= PROGRESS_SECONDS:
                    vals = (acc_gpu / max(acc_n, 1)).tolist()
                    avg = {k: round(v, 4) for k, v in zip(loss_keys, vals, strict=True)}
                    log("fit_progress", epoch=epoch, cursor=i, updates=step, epoch_updates=len(plan),
                        peak_vram_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3), **avg)
                    acc_gpu.zero_()
                    acc_n = 0
                    progress = now

                if not profile_steps and i < len(plan) and step % CHECKPOINT_EVERY == 0:
                    checkpoint(epoch, i)
                if stop or (soft_seconds and now - started >= soft_seconds):
                    if not profile_steps and i < len(plan):
                        checkpoint(epoch, i)
                        return 75
                    stop = True
                    break

            finish.record()
            finish.synchronize()
            completed = len(parts)
            warm = completed - 16 if completed > 16 else completed
            elapsed = max(time.monotonic() - warm_start, 1e-6)
            timing_row = timing.packed_report([(warm_start, elapsed, warm, begin.elapsed_time(finish))])
            peak_vram = torch.cuda.max_memory_reserved() / 2**30

            if profile_steps:
                vals = (acc_gpu / max(acc_n, 1)).tolist()
                avg = {k: round(v, 4) for k, v in zip(loss_keys, vals, strict=True)}
                report = {
                    "format": FORMAT,
                    "binding": binding,
                    "profile_updates": step,
                    "epoch_updates": len(plan),
                    "projected_warm_epoch_s": elapsed / warm * len(plan),
                    "peak_vram_gib": peak_vram,
                    "losses": avg,
                    "timing": timing_row,
                    "usage": scope.report(),
                }
                receipt.write(out / "profile.json", report)
                log("profile_done", **report)
                return 0

            held_loss, held_mrr, held_fwd_mrr, n_val = validate(model, ema, specs, joined, device, threads, workers * 2)
            stale = stale + 1 if held_loss >= best - VAL_MIN_GAIN else 0
            with ema.applied():
                save(out / f"epoch_{epoch}.pt", {**trainable_state(), "epoch": epoch, "step": step, "held_loss": held_loss, "held_mrr": held_mrr})
                if held_loss < best:
                    best = held_loss
                    save(out / "best.pt", {**trainable_state(), "epoch": epoch, "step": step, "held_loss": held_loss, "held_mrr": held_mrr})

            row = {
                "epoch": epoch, "updates": step,
                "held_loss": held_loss, "held_mrr": held_mrr, "held_fwd_mrr": held_fwd_mrr,
                "held_delta_mrr": held_mrr - held_fwd_mrr,
                "held_owners": n_val, "stale": stale,
                "beta_fwd": float(model.arbitrator.beta_fwd.detach()),
                "anchor_scale": float(model.arbitrator.anchor_scale.detach()),
                "wall_s": time.monotonic() - run_start,
                "peak_vram_gib": peak_vram,
                "timing": timing_row,
            }
            history.append(row)
            log("epoch", **row)
            checkpoint(epoch + 1, 0)

            if stale >= VAL_PATIENCE or epoch >= max_epochs:
                if stale >= VAL_PATIENCE or max_epochs > 1:
                    receipt.write(end, {
                        "format": FORMAT,
                        "endpoint": "validation_plateau" if stale >= VAL_PATIENCE else f"max_epochs_{max_epochs}",
                        "binding": binding,
                        "checkpoint": receipt.file_digest(out / "best.pt"),
                        "history": history,
                        "usage": scope.report(),
                    })
                return 0
            if stop:
                return 75
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--mined", default=DEFAULT_MINED, type=Path)
    parser.add_argument("--forward", default=DEFAULT_FORWARD, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--profile-steps", type=int)
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--total-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--soft-seconds", type=float)
    args = parser.parse_args()
    if args.profile_steps is not None and args.profile_steps < 32:
        parser.error("use at least 32 real tiles for a representative warm profile")
    return fit(
        check_unsealed(args.data), check_unsealed(args.mined),
        check_unsealed(args.forward), check_unsealed(args.out),
        profile_steps=args.profile_steps, max_epochs=args.max_epochs,
        total_epochs=args.total_epochs,
        lr=args.lr, use_compile=not args.no_compile, soft_seconds=args.soft_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
