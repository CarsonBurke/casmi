"""Truth-anchored on-policy rollout DPO for `analog_v5_24k` (`C3-Writer-DPO`).

Directly targets the `-18.49 nats` teacher-forced `log q` collapse on hard natural products
without verifier Goodhart risk:
  - `y_w` is ALWAYS the exact V4-train ground truth (0% Goodhart risk).
  - `y_l` are the highest-`log q` on-policy `FormulaConstrainedGrammar` wrong-structure rollouts
    from frozen `analog_v5_24k` on strictly V4-zero-exposure training molecules.
  - Loss = `L_dpo(y_w > y_l; beta) + sft_weight * NLL(y_w) + pos_weight * relu(ref_w - s_w) / len_w`,
    anchored to reference `analog_v5_24k` with frozen encoder + `FormulaHead`.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit, prange
from torch.nn import functional as F

from casmi.aligned import writer
from casmi.aligned.analog_store import AnalogStore
from casmi.aligned.pack import WriterPack
from casmi.chem import ELEMENT_INDEX
from casmi.denovo.smiles_grammar import _AROMATIC_CAP, _BONDS, _ORDINARY_CAP
from casmi.denovo.tokens import HEAVY
from casmi.writer.constrained import FormulaConstrainedGrammar, _constrained_tables

DECODER_DPO_PREFIXES: tuple[str, ...] = (
    "token.",
    "position.",
    "remaining.",
    "decoder.",
    "decoder_norm.",
    "ctx_attn.",
    "output.",
)


def assert_zero_exposure(
    train_keys: Iterable[str],
    forbidden_sources: dict[str, Iterable[str]],
) -> dict[str, int]:
    """Assert strictly zero key overlap between `train_keys` and every forbidden/held-out key set."""
    tset = {str(k) for k in train_keys if k}
    counts: dict[str, int] = {}
    for name, keys in forbidden_sources.items():
        fset = {str(k) for k in keys if k}
        overlap = tset & fset
        counts[name] = len(overlap)
        if overlap:
            sample = sorted(overlap)[:5]
            raise ValueError(
                f"V4 zero-exposure violation: {len(overlap)} training keys overlap {name!r} (sample: {sample})"
            )
    return counts


def collect_v4_forbidden_keys(data_root: Path, pack: WriterPack, an_store_dir: Path) -> dict[str, set[str]]:
    """Gather all V4-embargoed and held-out evaluation keys (never touching sealed H2)."""
    sources: dict[str, set[str]] = {}
    fb_path = an_store_dir / "forbidden_keys.npy"
    if fb_path.is_file():
        sources["analog_store_forbidden"] = set(np.load(fb_path, allow_pickle=True).astype(str).tolist())

    # All non-train molecules in wpack2_p128_guarded (includes W1, H1, NP500, z_np, z_other, guard)
    mols = pl.read_parquet(pack.path / "molecules.parquet", columns=["key", "train"])
    sources["wpack_non_train"] = set(mols.filter(~pl.col("train"))["key"].to_list())

    # Explicit checks against z_np and np500 meta files if present
    c3_meta_dir = data_root / "data/tmp/c3_writer_next_20261129/phase1_v2"
    for pname in ("z_np", "np500"):
        mp = c3_meta_dir / f"{pname}_meta.parquet"
        if mp.is_file():
            sources[f"{pname}_meta"] = set(pl.read_parquet(mp, columns=["key"])["key"].to_list())
    return sources


def select_v4_train_cohort(
    pack: WriterPack,
    an_store: AnalogStore,
    forbidden: dict[str, set[str]],
    *,
    n_heavy: int = 1800,
    n_medium: int = 600,
    max_canon_len: int = 160,
    max_spectra: int = 9,
    single_scan_prob: float = 0.35,
    dev_frac: float = 0.10,
    seed: int = 20261130,
) -> dict:
    """Select strictly V4-clean training molecules enriched for heavy/NP chemistry with `s_role == 1` scans."""
    rng = np.random.default_rng(seed)
    mols = pl.read_parquet(pack.path / "molecules.parquet")
    n_mols = mols.height
    train_mask = mols["train"].to_numpy()
    keys_arr = mols["key"].to_numpy()
    formulas_arr = mols["formula"].to_numpy()

    all_forbidden: set[str] = set()
    for s in forbidden.values():
        all_forbidden.update(s)

    # Map each molecule to its s_role == 1 scans
    role1_scans = np.flatnonzero(pack.s_role == 1)
    s_mol_r1 = pack.s_mol[role1_scans]
    order = np.argsort(s_mol_r1, kind="mergesort")
    s_mol_sorted = s_mol_r1[order]
    scans_sorted = role1_scans[order]
    uniq_m, starts, counts = np.unique(s_mol_sorted, return_index=True, return_counts=True)
    mol_scan_span = {int(m): (int(st), int(st + cnt)) for m, st, cnt in zip(uniq_m, starts, counts, strict=True)}

    # Eligible molecules: train=True, not forbidden, has role-1 scans, canonical length fits, valid canonical tokens
    eligible_heavy: list[int] = []
    eligible_med: list[int] = []
    masses = np.asarray(an_store.m_mass, dtype=np.float64)
    clens = np.asarray(an_store.m_canon_len, dtype=np.int64)
    has_canon = mols["canonical"].to_numpy()

    for m_idx in range(n_mols):
        if not train_mask[m_idx] or not has_canon[m_idx]:
            continue
        if m_idx not in mol_scan_span:
            continue
        if clens[m_idx] <= 2 or clens[m_idx] > max_canon_len:
            continue
        k = str(keys_arr[m_idx])
        if k in all_forbidden:
            continue
        mass = float(masses[m_idx])
        if mass >= 350.0:
            eligible_heavy.append(m_idx)
        elif mass >= 200.0:
            eligible_med.append(m_idx)

    n_h = min(n_heavy, len(eligible_heavy))
    n_m = min(n_medium, len(eligible_med))
    chosen_h = rng.choice(eligible_heavy, size=n_h, replace=False) if n_h > 0 else np.zeros(0, dtype=np.int64)
    chosen_m = rng.choice(eligible_med, size=n_m, replace=False) if n_m > 0 else np.zeros(0, dtype=np.int64)
    chosen = np.concatenate([chosen_h, chosen_m]).astype(np.int64)
    rng.shuffle(chosen)

    selected_keys = [str(keys_arr[int(i)]) for i in chosen]
    overlap_report = assert_zero_exposure(selected_keys, forbidden)

    # Build per-query scan lists, formulas, analog lists, and canonical truth tokens
    spectra_list: list[np.ndarray] = []
    an_list: list[tuple[np.ndarray, np.ndarray]] = []
    truth_tokens: list[np.ndarray] = []
    truth_keys: list[str] = []
    truth_formulas: list[str] = []

    for m_idx_np in chosen:
        m_idx = int(m_idx_np)
        st, en = mol_scan_span[m_idx]
        avail = scans_sorted[st:en]
        if rng.random() < single_scan_prob or len(avail) == 1:
            pick = np.array([int(avail[int(rng.integers(0, len(avail)))])], dtype=np.int64)
        else:
            k_sc = min(max_spectra, len(avail))
            pick = np.sort(rng.choice(avail, size=k_sc, replace=False)).astype(np.int64)
        spectra_list.append(pick)

        # Strictly exclude self or same-key neighbors from train_nb
        nb = np.asarray(an_store.train_nb[m_idx], dtype=np.int32)
        sim = np.asarray(an_store.train_sim[m_idx], dtype=np.float32)
        keep_nb = []
        keep_sim = []
        mk = str(keys_arr[m_idx])
        for nbi, simi in zip(nb.tolist(), sim.tolist(), strict=True):
            if nbi < 0 or nbi == m_idx:
                continue
            if str(keys_arr[nbi]) == mk:
                continue
            keep_nb.append(nbi)
            keep_sim.append(simi)
            if len(keep_nb) >= 4:
                break
        if keep_nb:
            an_list.append((np.asarray(keep_nb, dtype=np.int32), np.asarray(keep_sim, dtype=np.float32)))
        else:
            an_list.append((np.zeros(0, dtype=np.int32), np.zeros((0, 2), dtype=np.float32)))

        # Canonical token sequence for this molecule (spelling 0 in pack)
        sp_idx = int(pack.m_sp[m_idx])
        tok = np.asarray(pack.sp_tok[pack.sp_off[sp_idx] : pack.sp_off[sp_idx + 1]], dtype=np.int64)
        truth_tokens.append(tok)
        truth_keys.append(mk)
        truth_formulas.append(str(formulas_arr[m_idx]))

    n_sel = len(chosen)
    n_dev = max(1, int(round(n_sel * dev_frac)))
    fit_dev = np.zeros(n_sel, dtype=bool)
    fit_dev[:n_dev] = True
    rng.shuffle(fit_dev)

    formula_arr = np.asarray(pack.m_formula[chosen], dtype=np.int64)
    return {
        "mol_idx": chosen,
        "qid": chosen.astype(np.int64),
        "formula": formula_arr,
        "formula_str": truth_formulas,
        "key": truth_keys,
        "spectra": spectra_list,
        "an_list": an_list,
        "truth_tokens": truth_tokens,
        "fit_dev": fit_dev,
        "overlap_report": overlap_report,
        "n_heavy": int(n_h),
        "n_medium": int(n_m),
    }


def dpo_nll_loss(
    scores: torch.Tensor,
    ref_scores: torch.Tensor,
    target_counts: torch.Tensor,
    is_truth: torch.Tensor,
    owner: torch.Tensor,
    valid: torch.Tensor,
    groups: int,
    *,
    beta: float = 0.05,
    sft_weight: float = 0.5,
    pos_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Truth-anchored on-policy DPO + NLL anchor + DPO-Positive guard.

    Parameters
    ----------
    scores:
        Current policy EOS-inclusive sequence log-probability `[N]` (sum over tokens).
    ref_scores:
        Frozen reference policy sequence log-probability `[N]`.
    target_counts:
        Number of non-pad target tokens `[N]`.
    is_truth:
        Boolean mask `[N]`, True for the ground-truth row of each query, False for on-policy decoys.
    owner:
        Query index `[N]` in `0..groups-1`.
    valid:
        Boolean mask `[N]` for non-padding rows in the packed minibatch.
    groups:
        Number of queries in the minibatch.
    """
    sc = scores.float()
    ref = ref_scores.float()
    rel = sc - ref
    lengths = target_counts.float().clamp_min(1.0)

    # Truth-vs-decoy pair mask within the same query
    w_mask = valid & is_truth
    l_mask = valid & (~is_truth)
    pair_mask = (owner[:, None] == owner[None, :]) & w_mask[:, None] & l_mask[None, :]

    # DPO loss averaged per query, then across queries with >= 1 pair
    margin_gain = rel[:, None] - rel[None, :]
    pair_loss = F.softplus(-beta * margin_gain).masked_fill(~pair_mask, 0.0)
    pair_cnt_per_row = pair_mask.sum(dim=1).to(pair_loss.dtype)
    q_pair_cnt = pair_loss.new_zeros(groups).scatter_add_(0, owner, pair_cnt_per_row)
    q_pair_sum = pair_loss.new_zeros(groups).scatter_add_(0, owner, pair_loss.sum(dim=1))
    active_q = (q_pair_cnt > 0).sum().clamp_min(1)
    l_dpo = (q_pair_sum / q_pair_cnt.clamp_min(1.0)).sum() / active_q

    # Per-token NLL anchor on truth rows (prevents probability mass collapse on y_w)
    w_cnt = w_mask.sum().clamp_min(1)
    nll_per_tok = (-sc / lengths).masked_fill(~w_mask, 0.0)
    l_nll = nll_per_tok.sum() / w_cnt

    # DPO-Positive guard: penalize any decrease of s(y_w) below ref(y_w)
    pos_pen = (F.relu(ref - sc) / lengths).masked_fill(~w_mask, 0.0)
    l_pos = pos_pen.sum() / w_cnt

    total = l_dpo + sft_weight * l_nll + pos_weight * l_pos

    with torch.no_grad():
        mean_mg = (margin_gain.masked_fill(~pair_mask, 0.0).sum()) / pair_mask.sum().clamp_min(1)
        w_drift = ((sc - ref).masked_fill(~w_mask, 0.0).sum()) / w_cnt
        l_drift = ((sc - ref).masked_fill(~l_mask, 0.0).sum()) / l_mask.sum().clamp_min(1)
        raw_gap = ((sc[:, None] - sc[None, :]).masked_fill(~pair_mask, 0.0).sum()) / pair_mask.sum().clamp_min(1)
        ref_gap = ((ref[:, None] - ref[None, :]).masked_fill(~pair_mask, 0.0).sum()) / pair_mask.sum().clamp_min(1)

    metrics = {
        "l_dpo": l_dpo.detach(),
        "l_nll": l_nll.detach(),
        "l_pos": l_pos.detach(),
        "margin_gain": mean_mg.detach(),
        "w_drift": w_drift.detach(),
        "l_drift": l_drift.detach(),
        "raw_gap": raw_gap.detach(),
        "ref_gap": ref_gap.detach(),
    }
    return total, metrics


def pad_canonical_sequences(
    seqs: list[np.ndarray],
    vocab: writer.Vocab,
    max_len: int,
) -> np.ndarray:
    """Wrap raw token arrays (without BOS/EOS) as `[BOS, ...tokens..., EOS, PAD...]`."""
    out = np.full((len(seqs), max_len), vocab.pad, dtype=np.int16)
    for i, tok in enumerate(seqs):
        t = np.asarray(tok, dtype=np.int64)
        # Strip leading BOS or trailing EOS/PAD if already present
        if len(t) and t[0] == vocab.bos:
            t = t[1:]
        if len(t):
            eos_pos = np.flatnonzero(t == vocab.eos)
            if len(eos_pos):
                t = t[: int(eos_pos[0])]
            t = t[t != vocab.pad]
        n = min(len(t), max_len - 2)
        out[i, 0] = vocab.bos
        out[i, 1 : 1 + n] = t[:n]
        out[i, 1 + n] = vocab.eos
    return out


@lru_cache(maxsize=8)
def _grammar_numba_tables(vocab: writer.Vocab) -> dict:
    """Precompute and cache read-only numpy tables for Numba-accelerated `compute_grammar_valid_masks`."""
    tables = _constrained_tables(vocab)
    v_size = len(vocab.tokens)
    token_atoms = np.ascontiguousarray(vocab.atoms(), dtype=np.int32)
    elem_hpd = np.ascontiguousarray(tables["elem_h_plus_d_max"], dtype=np.int32)
    elem_min_h = np.ascontiguousarray(tables["elem_min_h"], dtype=np.int32)
    elem_pos_q = np.ascontiguousarray(tables["elem_max_pos_q"], dtype=np.int32)
    elem_neg_q = np.ascontiguousarray(tables["elem_max_neg_q"], dtype=np.int32)
    tok_hpd = np.ascontiguousarray((token_atoms * elem_hpd[None]).sum(axis=-1), dtype=np.int32)
    tok_min_h = np.ascontiguousarray((token_atoms * elem_min_h[None]).sum(axis=-1), dtype=np.int32)
    tok_pos_q = np.ascontiguousarray((token_atoms * elem_pos_q[None]).sum(axis=-1), dtype=np.int32)
    tok_neg_q = np.ascontiguousarray((token_atoms * elem_neg_q[None]).sum(axis=-1), dtype=np.int32)

    feasible = np.ascontiguousarray(tables["feasible"], dtype=np.bool_)
    is_atom = np.ascontiguousarray(feasible[:, 0, 0], dtype=np.bool_)
    bond_tokens = np.ascontiguousarray([_BONDS.get(t, 0) for t in vocab.tokens], dtype=np.int32)
    rings = [i for i, t in enumerate(vocab.tokens) if t.isdecimal() or t.startswith("%")]
    ring_tokens = np.ascontiguousarray(rings, dtype=np.int32)
    ring_slots = np.zeros(v_size, dtype=np.int32)
    for idx_r, rt in enumerate(rings):
        ring_slots[rt] = idx_r + 1

    return {
        "aromatic": np.ascontiguousarray(tables["aromatic"], dtype=np.bool_),
        "hydrogen": np.ascontiguousarray(tables["hydrogen"], dtype=np.int32),
        "feasible": feasible,
        "charge": np.ascontiguousarray(tables["charge"], dtype=np.int32),
        "min_future_h": np.ascontiguousarray(tables["min_future_h"], dtype=np.int32),
        "h_plus_d_max": np.ascontiguousarray(tables["h_plus_d_max"], dtype=np.int32),
        "elem_h_plus_d_max": elem_hpd,
        "elem_min_h": elem_min_h,
        "elem_max_pos_q": elem_pos_q,
        "elem_max_neg_q": elem_neg_q,
        "token_atoms": token_atoms,
        "tok_hpd": tok_hpd,
        "tok_min_h": tok_min_h,
        "tok_pos_q": tok_pos_q,
        "tok_neg_q": tok_neg_q,
        "is_atom": is_atom,
        "bond_tokens": bond_tokens,
        "ring_tokens": ring_tokens,
        "ring_slots": ring_slots,
        "open_branch": int(vocab.index.get("(", vocab.pad)),
        "close_branch": int(vocab.index.get(")", vocab.pad)),
        "has_open_branch": bool("(" in vocab.index),
        "has_close_branch": bool(")" in vocab.index),
        "pad": int(vocab.pad),
        "eos": int(vocab.eos),
    }


@njit(cache=True)
def _nb_extra_bond_deg(order: np.int32) -> np.int32:
    ord_part = np.int32(1) if order == 4 else order
    d = ord_part - np.int32(1)
    return np.int32(2 * d) if d > 0 else np.int32(0)


@njit(parallel=True, cache=True)
def _compute_grammar_valid_masks_numba(
    targets: np.ndarray,  # (B, L-1) int64
    remaining_init: np.ndarray,  # (B, N_HEAVY) int32
    target_h_arr: np.ndarray,  # (B,) int32
    seq_len: int,
    aromatic: np.ndarray,  # (V,) bool
    hydrogen: np.ndarray,  # (V, ORD_CAP+1, AROM_CAP+1) int32
    feasible: np.ndarray,  # (V, ORD_CAP+1, AROM_CAP+1) bool
    charge: np.ndarray,  # (V,) int32
    min_future_h: np.ndarray,  # (V, ORD_CAP+1, AROM_CAP+1) int32
    h_plus_d_max: np.ndarray,  # (V, ORD_CAP+1, AROM_CAP+1) int32
    elem_hpd: np.ndarray,  # (N_HEAVY,) int32
    elem_min_h: np.ndarray,  # (N_HEAVY,) int32
    elem_pos_q: np.ndarray,  # (N_HEAVY,) int32
    elem_neg_q: np.ndarray,  # (N_HEAVY,) int32
    token_atoms: np.ndarray,  # (V, N_HEAVY) int32
    tok_hpd: np.ndarray,  # (V,) int32
    tok_min_h: np.ndarray,  # (V,) int32
    tok_pos_q: np.ndarray,  # (V,) int32
    tok_neg_q: np.ndarray,  # (V,) int32
    is_atom: np.ndarray,  # (V,) bool
    bond_tokens: np.ndarray,  # (V,) int32
    ring_tokens: np.ndarray,  # (R,) int32
    ring_slots: np.ndarray,  # (V,) int32
    open_branch: int,
    close_branch: int,
    has_open_branch: bool,
    has_close_branch: bool,
    pad_id: int,
    eos_id: int,
    ord_cap: int,
    arom_cap: int,
) -> np.ndarray:
    bsz = targets.shape[0]
    t_steps = targets.shape[1]
    v_size = aromatic.shape[0]
    n_heavy = remaining_init.shape[1]
    n_rings = ring_tokens.shape[0]
    n_words = seq_len // 64 + 1

    valid_mask = np.zeros((bsz, t_steps, v_size), dtype=np.bool_)

    for b in prange(bsz):
        # Compute target_charge over non-pad target tokens
        target_charge = np.int32(0)
        for t in range(t_steps):
            tk = targets[b, t]
            if tk != pad_id:
                target_charge += charge[tk]
        target_h = target_h_arr[b]

        rem = np.empty(n_heavy, dtype=np.int32)
        for e in range(n_heavy):
            rem[e] = remaining_init[b, e]

        atom_token = np.zeros(seq_len + 1, dtype=np.int32)
        ordinary = np.zeros(seq_len + 1, dtype=np.int32)
        arom = np.zeros(seq_len + 1, dtype=np.int32)
        ref_count = np.zeros(seq_len + 1, dtype=np.int32)
        branches = np.zeros(seq_len + 1, dtype=np.int32)
        edge_bits = np.zeros((seq_len + 1, n_words), dtype=np.int64)
        ring_atom = np.zeros(n_rings + 1, dtype=np.int32)
        ring_bond = np.zeros(n_rings + 1, dtype=np.int32)
        heavy_allowed = np.empty(v_size, dtype=np.bool_)

        current = np.int32(0)
        n_atoms = np.int32(0)
        depth = np.int32(0)
        need_atom = False
        pending = np.int32(0)
        total_h = np.int32(0)
        invalid_atoms = np.int32(0)
        sealed_h = np.int32(0)
        open_min_h = np.int32(0)
        open_h_plus_d = np.int32(0)
        open_rings = np.int32(0)
        ring_bond_extra = np.int32(0)
        net_charge = np.int32(0)

        for t in range(t_steps):
            tok = targets[b, t]
            if tok == pad_id:
                continue

            pos = t + 1
            rem_slots = (seq_len - 1) - pos

            # Remaining heavy-atom sums
            rem_heavy = np.int32(0)
            rem_hpd = np.int32(0)
            rem_min_h = np.int32(0)
            rem_pos_q = np.int32(0)
            rem_neg_q = np.int32(0)
            heavy_complete = True
            for e in range(n_heavy):
                re = rem[e]
                if re != 0:
                    heavy_complete = False
                rem_heavy += re
                rem_hpd += re * elem_hpd[e]
                rem_min_h += re * elem_min_h[e]
                rem_pos_q += re * elem_pos_q[e]
                rem_neg_q += re * elem_neg_q[e]

            for v in range(v_size):
                ok_h = True
                for e in range(n_heavy):
                    if token_atoms[v, e] > rem[e]:
                        ok_h = False
                        break
                heavy_allowed[v] = ok_h

            left = atom_token[current]
            cur_ord = ordinary[current]
            cur_arom = arom[current]
            cur_ref = ref_count[current]
            have_atom = current > 0
            active_atom = have_atom and (not need_atom) and (pending == 0)
            seals_cur = have_atom and (cur_ref == 1)

            co_c = cur_ord if cur_ord <= ord_cap else ord_cap
            ca_c = cur_arom if cur_arom <= arom_cap else arom_cap
            cur_min_h = min_future_h[left, co_c, ca_c] if have_atom else np.int32(0)
            cur_hpd = h_plus_d_max[left, co_c, ca_c] if have_atom else np.int32(0)
            left_h_old = hydrogen[left, co_c, ca_c] if have_atom else np.int32(0)
            left_h_old_pos = left_h_old if left_h_old > 0 else np.int32(0)
            left_h_old_inv = np.int32(1) if left_h_old < 0 else np.int32(0)
            left_arom = aromatic[left]

            is_terminal_atom = (rem_heavy == 1) and (open_rings == 0) and (depth == 0)
            rem_heavy_after = rem_heavy - np.int32(1) if rem_heavy > 1 else np.int32(0)
            min_edges_atom = rem_heavy_after + open_rings

            # --- 1. Atom tokens ---
            if n_atoms < seq_len:
                for v in range(v_size):
                    if not (heavy_allowed[v] and is_atom[v]):
                        continue
                    if pending > 0:
                        order = pending
                    else:
                        order = np.int32(4) if (left_arom and aromatic[v]) else np.int32(1)
                    added_ord = np.int32(0) if order == 4 else order
                    added_arom = np.int32(1) if order == 4 else np.int32(0)
                    lo_a = cur_ord + added_ord
                    la_a = cur_arom + added_arom
                    lo_ac = lo_a if lo_a <= ord_cap else ord_cap
                    la_ac = la_a if la_a <= arom_cap else arom_cap
                    ao_c = added_ord if added_ord <= ord_cap else ord_cap
                    aa_c = added_arom if added_arom <= arom_cap else arom_cap

                    if have_atom:
                        if not (feasible[left, lo_ac, la_ac] and feasible[v, ao_c, aa_c]):
                            continue
                        left_h_after = hydrogen[left, lo_ac, la_ac]
                        if seals_cur and (left_h_after < 0):
                            continue
                        r_ord = added_ord
                        r_arom = added_arom
                    else:
                        left_h_after = np.int32(0)
                        r_ord = np.int32(0)
                        r_arom = np.int32(0)

                    ro_c = r_ord if r_ord <= ord_cap else ord_cap
                    ra_c = r_arom if r_arom <= arom_cap else arom_cap
                    right_h = hydrogen[v, ro_c, ra_c]
                    right_min_h = min_future_h[v, ro_c, ra_c]
                    right_hpd = h_plus_d_max[v, ro_c, ra_c]

                    if have_atom:
                        if seals_cur:
                            lh_pos = left_h_after if left_h_after > 0 else np.int32(0)
                            sealed_h_after = sealed_h + lh_pos
                            open_min_h_after = open_min_h - cur_min_h + right_min_h
                            open_hpd_after = open_h_plus_d - cur_hpd + right_hpd
                        else:
                            sealed_h_after = sealed_h
                            open_min_h_after = open_min_h - cur_min_h + min_future_h[left, lo_ac, la_ac] + right_min_h
                            open_hpd_after = open_h_plus_d - cur_hpd + h_plus_d_max[left, lo_ac, la_ac] + right_hpd
                    else:
                        sealed_h_after = sealed_h
                        open_min_h_after = open_min_h - cur_min_h + right_min_h
                        open_hpd_after = open_h_plus_d - cur_hpd + right_hpd

                    h_min_a = sealed_h_after + open_min_h_after + (rem_min_h - tok_min_h[v])
                    h_max_a = sealed_h_after + open_hpd_after + (rem_hpd - tok_hpd[v]) - 2 * min_edges_atom - ring_bond_extra
                    if h_min_a > target_h or h_max_a < target_h:
                        continue

                    if is_terminal_atom:
                        rh_pos = right_h if right_h > 0 else np.int32(0)
                        rh_inv = np.int32(1) if right_h < 0 else np.int32(0)
                        if have_atom:
                            lh_pos = left_h_after if left_h_after > 0 else np.int32(0)
                            lh_inv = np.int32(1) if left_h_after < 0 else np.int32(0)
                            tot_h_a = total_h + (lh_pos - left_h_old_pos) + rh_pos
                            inv_a = invalid_atoms + (lh_inv - left_h_old_inv) + rh_inv
                        else:
                            tot_h_a = total_h + rh_pos
                            inv_a = invalid_atoms + rh_inv
                        if tot_h_a != target_h or inv_a != 0:
                            continue

                    q_after = net_charge + charge[v]
                    if (q_after + (rem_pos_q - tok_pos_q[v]) < target_charge) or (
                        q_after - (rem_neg_q - tok_neg_q[v]) > target_charge
                    ):
                        continue

                    valid_mask[b, t, v] = True

            # --- 2. Branch tokens ---
            if (
                has_open_branch
                and active_atom
                and (not heavy_complete)
                and (rem_heavy + (depth + 1) + open_rings + 1 <= rem_slots)
            ):
                valid_mask[b, t, open_branch] = True

            if has_close_branch and active_atom and (depth != 0):
                close_seals = cur_ref == 1
                if (not close_seals) or (left_h_old >= 0):
                    if close_seals:
                        sa = sealed_h + left_h_old_pos
                        om = open_min_h - cur_min_h
                        oh = open_h_plus_d - cur_hpd
                    else:
                        sa = sealed_h
                        om = open_min_h
                        oh = open_h_plus_d
                    hm_c = sa + om + rem_min_h
                    hx_c = sa + oh + rem_hpd - 2 * (rem_heavy + open_rings) - ring_bond_extra
                    if hm_c <= target_h and hx_c >= target_h:
                        is_term_close = (rem_heavy == 0) and (open_rings == 0) and (depth == 1)
                        if (not is_term_close) or ((total_h == target_h) and (invalid_atoms == 0)):
                            valid_mask[b, t, close_branch] = True

            # --- 3. Ring tokens ---
            any_existing_endpoint = False
            if n_rings > 0:
                can_ring = have_atom and (not need_atom)
                is_term_ring = (rem_heavy == 0) and (open_rings == 1) and (depth == 0)
                for r_i in range(n_rings):
                    ra = ring_atom[r_i + 1]
                    if ra != 0 and ra != current:
                        any_existing_endpoint = True
                    if not can_ring:
                        continue
                    rtok = ring_tokens[r_i]
                    if ra != 0:
                        if ra == current:
                            continue
                        rb = ring_bond[r_i + 1]
                        if (pending != 0) and (rb != 0) and (pending != rb):
                            continue
                        w_idx = ra // 64
                        if ((edge_bits[current, w_idx] >> (ra % 64)) & 1) != 0:
                            continue
                        right = atom_token[ra]
                        r_ord_old = ordinary[ra]
                        r_arom_old = arom[ra]
                        r_ref = ref_count[ra]
                        eff_exp = rb if rb != 0 else pending
                        if eff_exp > 0:
                            r_order = eff_exp
                        else:
                            r_order = np.int32(4) if (left_arom and aromatic[right]) else np.int32(1)
                        r_oa = np.int32(0) if r_order == 4 else r_order
                        r_aa = np.int32(1) if r_order == 4 else np.int32(0)
                        lo_n = cur_ord + r_oa
                        la_n = cur_arom + r_aa
                        ro_n = r_ord_old + r_oa
                        ra_n = r_arom_old + r_aa
                        lo_nc = lo_n if lo_n <= ord_cap else ord_cap
                        la_nc = la_n if la_n <= arom_cap else arom_cap
                        ro_nc = ro_n if ro_n <= ord_cap else ord_cap
                        ra_nc = ra_n if ra_n <= arom_cap else arom_cap
                        if not (feasible[left, lo_nc, la_nc] and feasible[right, ro_nc, ra_nc]):
                            continue
                        seals_re = r_ref == 1
                        r_h_new = hydrogen[right, ro_nc, ra_nc]
                        if seals_re and (r_h_new < 0):
                            continue
                        ro_oc = r_ord_old if r_ord_old <= ord_cap else ord_cap
                        ra_oc = r_arom_old if r_arom_old <= arom_cap else arom_cap
                        l_min_new = min_future_h[left, lo_nc, la_nc]
                        l_hpd_new = h_plus_d_max[left, lo_nc, la_nc]
                        r_min_old = min_future_h[right, ro_oc, ra_oc]
                        r_hpd_old = h_plus_d_max[right, ro_oc, ra_oc]
                        r_min_new = min_future_h[right, ro_nc, ra_nc]
                        r_hpd_new = h_plus_d_max[right, ro_nc, ra_nc]
                        rh_n_pos = r_h_new if r_h_new > 0 else np.int32(0)
                        c_sealed = sealed_h + (rh_n_pos if seals_re else np.int32(0))
                        c_open_min = open_min_h - cur_min_h + l_min_new - r_min_old + (np.int32(0) if seals_re else r_min_new)
                        c_open_hpd = open_h_plus_d - cur_hpd + l_hpd_new - r_hpd_old + (np.int32(0) if seals_re else r_hpd_new)
                        c_ring_extra = ring_bond_extra - _nb_extra_bond_deg(rb)
                        c_min_edges = rem_heavy + (open_rings - np.int32(1) if open_rings > 1 else np.int32(0))
                        c_h_min = c_sealed + c_open_min + rem_min_h
                        c_h_max = c_sealed + c_open_hpd + rem_hpd - 2 * c_min_edges - c_ring_extra
                        if c_h_min > target_h or c_h_max < target_h:
                            continue
                        if is_term_ring:
                            l_h_new = hydrogen[left, lo_nc, la_nc]
                            r_h_old = hydrogen[right, ro_oc, ra_oc]
                            lh_n_pos = l_h_new if l_h_new > 0 else np.int32(0)
                            rh_o_pos = r_h_old if r_h_old > 0 else np.int32(0)
                            c_tot_h = total_h + (lh_n_pos - left_h_old_pos) + (rh_n_pos - rh_o_pos)
                            lh_n_inv = np.int32(1) if l_h_new < 0 else np.int32(0)
                            rh_n_inv = np.int32(1) if r_h_new < 0 else np.int32(0)
                            rh_o_inv = np.int32(1) if r_h_old < 0 else np.int32(0)
                            c_inv = invalid_atoms + (lh_n_inv - left_h_old_inv) + (rh_n_inv - rh_o_inv)
                            if c_tot_h != target_h or c_inv != 0:
                                continue
                        valid_mask[b, t, rtok] = True
                    else:
                        if (not heavy_complete) or (depth > 0):
                            o_ring_extra = ring_bond_extra + _nb_extra_bond_deg(pending)
                            o_min_edges = rem_heavy + open_rings + np.int32(1)
                            o_h_max = sealed_h + open_h_plus_d + rem_hpd - 2 * o_min_edges - o_ring_extra
                            if o_h_max >= target_h and (rem_heavy + depth + open_rings + 2 <= rem_slots):
                                valid_mask[b, t, rtok] = True

            # --- 4. Bond tokens (-, =, #, :) ---
            can_bond = have_atom and (pending == 0)
            if can_bond and heavy_complete:
                can_bond = (not need_atom) and ((depth > 0) or any_existing_endpoint)
            if can_bond and (rem_heavy + depth + open_rings + 1 <= rem_slots):
                is_term_bond = (rem_heavy == 1) and (open_rings == 0) and (depth == 0)
                min_edges_b = rem_heavy + open_rings
                base_b_h_max = sealed_h + open_h_plus_d + rem_hpd - 2 * min_edges_b - ring_bond_extra
                # Precompute terminal-bond order feasibility only when is_term_bond is True
                order_ok_1 = True
                order_ok_2 = True
                order_ok_3 = True
                order_ok_4 = True
                if is_term_bond:
                    order_ok_1 = False
                    order_ok_2 = False
                    order_ok_3 = False
                    order_ok_4 = False
                    for b_ord in range(1, 5):
                        bo = np.int32(0) if b_ord == 4 else np.int32(b_ord)
                        ba = np.int32(1) if b_ord == 4 else np.int32(0)
                        lo_n = cur_ord + bo
                        la_n = cur_arom + ba
                        lo_nc = lo_n if lo_n <= ord_cap else ord_cap
                        la_nc = la_n if la_n <= arom_cap else arom_cap
                        if not feasible[left, lo_nc, la_nc]:
                            continue
                        lh_n = hydrogen[left, lo_nc, la_nc]
                        if seals_cur and (lh_n < 0):
                            continue
                        lh_n_pos = lh_n if lh_n > 0 else np.int32(0)
                        lh_n_inv = np.int32(1) if lh_n < 0 else np.int32(0)
                        bo_c = bo if bo <= ord_cap else ord_cap
                        ba_c = ba if ba <= arom_cap else arom_cap
                        found_any = False
                        for v in range(v_size):
                            if not (heavy_allowed[v] and is_atom[v]):
                                continue
                            if not feasible[v, bo_c, ba_c]:
                                continue
                            rh_n = hydrogen[v, bo_c, ba_c]
                            rh_n_pos = rh_n if rh_n > 0 else np.int32(0)
                            rh_n_inv = np.int32(1) if rh_n < 0 else np.int32(0)
                            tot_hb = total_h + (lh_n_pos - left_h_old_pos) + rh_n_pos
                            inv_b = invalid_atoms + (lh_n_inv - left_h_old_inv) + rh_n_inv
                            if tot_hb == target_h and inv_b == 0:
                                found_any = True
                                break
                        if b_ord == 1:
                            order_ok_1 = found_any
                        elif b_ord == 2:
                            order_ok_2 = found_any
                        elif b_ord == 3:
                            order_ok_3 = found_any
                        else:
                            order_ok_4 = found_any

                for v in range(v_size):
                    bt = bond_tokens[v]
                    if bt == 0:
                        continue
                    bo = np.int32(0) if bt == 4 else bt
                    ba = np.int32(1) if bt == 4 else np.int32(0)
                    lo_n = cur_ord + bo
                    la_n = cur_arom + ba
                    lo_nc = lo_n if lo_n <= ord_cap else ord_cap
                    la_nc = la_n if la_n <= arom_cap else arom_cap
                    if not feasible[left, lo_nc, la_nc]:
                        continue
                    if base_b_h_max - _nb_extra_bond_deg(bt) < target_h:
                        continue
                    if is_term_bond:
                        if bt == 1 and not order_ok_1:
                            continue
                        if bt == 2 and not order_ok_2:
                            continue
                        if bt == 3 and not order_ok_3:
                            continue
                        if bt == 4 and not order_ok_4:
                            continue
                    valid_mask[b, t, v] = True

            # --- 5. EOS token ---
            if (
                active_atom
                and (depth == 0)
                and (open_rings == 0)
                and heavy_complete
                and (invalid_atoms == 0)
                and (total_h == target_h)
                and (net_charge == target_charge)
            ):
                valid_mask[b, t, eos_id] = True

            # Guarantee the true non-pad token itself is always marked valid.
            valid_mask[b, t, tok] = True

            if tok == eos_id:
                break

            # --- Advance grammar state ---
            t_is_atom = is_atom[tok]
            t_open_b = has_open_branch and (tok == open_branch)
            t_close_b = has_close_branch and (tok == close_branch)
            r_slot = ring_slots[tok]
            t_is_ring = r_slot > 0
            ring_end = ring_atom[r_slot] if t_is_ring else np.int32(0)
            closing = t_is_ring and (ring_end > 0)
            opening = t_is_ring and (ring_end == 0)

            new_atom = np.int32(0)
            if t_is_atom:
                na_next = n_atoms + np.int32(1)
                new_atom = na_next if na_next <= seq_len else np.int32(seq_len)
                atom_token[new_atom] = tok
                ordinary[new_atom] = 0
                arom[new_atom] = 0
                for w_i in range(n_words):
                    edge_bits[new_atom, w_i] = 0
                ref_count[new_atom] = 1
                nh = hydrogen[tok, 0, 0]
                if nh > 0:
                    total_h += nh
                elif nh < 0:
                    invalid_atoms += 1
                open_min_h += min_future_h[tok, 0, 0]
                open_h_plus_d += h_plus_d_max[tok, 0, 0]
                net_charge += charge[tok]

            right_idx = new_atom if t_is_atom else (ring_end if closing else np.int32(0))
            rb_val = ring_bond[r_slot] if t_is_ring else np.int32(0)
            if right_idx != 0 and current != 0:
                ltok = atom_token[current]
                rtok_a = atom_token[right_idx]
                exp_b = rb_val if (closing and rb_val != 0) else pending
                if exp_b > 0:
                    b_ord_e = exp_b
                else:
                    b_ord_e = np.int32(4) if (aromatic[ltok] and aromatic[rtok_a]) else np.int32(1)
                a_add = np.int32(1) if b_ord_e == 4 else np.int32(0)
                o_add = np.int32(0) if b_ord_e == 4 else b_ord_e

                # Update both endpoints (current, right_idx)
                for ep_idx in range(2):
                    first = current if ep_idx == 0 else right_idx
                    second = right_idx if ep_idx == 0 else current
                    ft = atom_token[first]
                    oo = ordinary[first]
                    oa = arom[first]
                    no = oo + o_add
                    na_a = oa + a_add
                    oh = hydrogen[ft, oo, oa]
                    nh = hydrogen[ft, no, na_a]
                    oh_p = oh if oh > 0 else np.int32(0)
                    nh_p = nh if nh > 0 else np.int32(0)
                    total_h += nh_p - oh_p
                    oh_i = np.int32(1) if oh < 0 else np.int32(0)
                    nh_i = np.int32(1) if nh < 0 else np.int32(0)
                    invalid_atoms += nh_i - oh_i
                    open_min_h += min_future_h[ft, no, na_a] - min_future_h[ft, oo, oa]
                    open_h_plus_d += h_plus_d_max[ft, no, na_a] - h_plus_d_max[ft, oo, oa]
                    ordinary[first] = no
                    arom[first] = na_a
                    edge_bits[first, second // 64] |= np.int64(1) << np.int64(second % 64)

            if t_open_b or opening:
                ref_count[current] += 1
            if (t_is_atom or t_close_b) and (current > 0):
                ref_count[current] -= 1
                if ref_count[current] == 0:
                    ct = atom_token[current]
                    co = ordinary[current]
                    ca = arom[current]
                    ch = hydrogen[ct, co, ca]
                    sealed_h += ch if ch > 0 else np.int32(0)
                    open_min_h -= min_future_h[ct, co, ca]
                    open_h_plus_d -= h_plus_d_max[ct, co, ca]
            if closing:
                ref_count[ring_end] -= 1
                if ring_end > 0 and ref_count[ring_end] == 0:
                    rt_e = atom_token[ring_end]
                    ro_e = ordinary[ring_end]
                    ra_e = arom[ring_end]
                    rh_e = hydrogen[rt_e, ro_e, ra_e]
                    sealed_h += rh_e if rh_e > 0 else np.int32(0)
                    open_min_h -= min_future_h[rt_e, ro_e, ra_e]
                    open_h_plus_d -= h_plus_d_max[rt_e, ro_e, ra_e]

            if opening:
                open_rings += 1
                ring_bond_extra += _nb_extra_bond_deg(pending)
                ring_atom[r_slot] = current
                ring_bond[r_slot] = pending
            elif closing:
                open_rings -= 1
                ring_bond_extra -= _nb_extra_bond_deg(rb_val)
                ring_atom[r_slot] = 0
                ring_bond[r_slot] = 0

            if t_open_b:
                branches[depth + 1] = current
            branch_prev = branches[depth]
            if t_is_atom:
                current = new_atom
                n_atoms += 1
            elif t_close_b:
                current = branch_prev
            if t_open_b:
                depth += 1
            elif t_close_b:
                depth -= 1
            need_atom = t_open_b or (need_atom and (not t_is_atom))
            btok = bond_tokens[tok]
            if btok > 0:
                pending = btok
            elif t_is_atom or t_is_ring:
                pending = 0

            # Subtract remaining heavy atoms
            for e in range(n_heavy):
                rem[e] -= token_atoms[tok, e]

    return valid_mask


@torch.no_grad()
def _compute_grammar_valid_masks_torch(
    tokens: torch.Tensor,
    formula: torch.Tensor,
    vocab: writer.Vocab,
) -> torch.Tensor:
    """Reference PyTorch implementation of `compute_grammar_valid_masks` (used for parity testing)."""
    bsz, seq_len = tokens.shape
    v_size = len(vocab.tokens)
    device = tokens.device
    targets = tokens[:, 1:].long()

    heavy_cols = [ELEMENT_INDEX[e] for e in HEAVY]
    h_col = ELEMENT_INDEX["H"]
    remaining = formula[:, heavy_cols].to(device=device, dtype=torch.int32).clone()
    target_h = formula[:, h_col].to(device=device, dtype=torch.int32)

    grammar = FormulaConstrainedGrammar(vocab, bsz, seq_len, device)
    non_pad = targets != vocab.pad
    target_charge = grammar.charge[targets].masked_fill(~non_pad, 0).sum(dim=1).to(torch.int32)
    grammar.reset(target_h, target_charge)

    atoms = grammar.token_atoms
    valid_mask = torch.zeros((bsz, seq_len - 1, v_size), dtype=torch.bool, device=device)
    done = torch.zeros(bsz, dtype=torch.bool, device=device)
    rows = torch.arange(bsz, device=device)

    for t in range(seq_len - 1):
        tok_t = targets[:, t]
        active = ~done & (tok_t != vocab.pad)
        if not bool(active.any()):
            break
        heavy_allowed = (atoms[None] <= remaining[:, None]).all(-1)
        heavy_complete = (remaining == 0).all(-1)
        m_t = grammar.mask(heavy_allowed, heavy_complete, remaining, pos=t + 1)
        m_t = m_t & active[:, None]
        m_t[rows[active], tok_t[active]] = True
        valid_mask[:, t] = m_t

        adv_active = active & (tok_t != vocab.eos)
        grammar.advance(tok_t, adv_active)
        remaining.sub_(atoms[tok_t] * adv_active.int()[:, None])
        done.logical_or_(active & (tok_t == vocab.eos))

    return valid_mask


@torch.no_grad()
def compute_grammar_valid_masks(
    tokens: torch.Tensor | np.ndarray,
    formula: torch.Tensor | np.ndarray,
    vocab: writer.Vocab,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute exact `FormulaConstrainedGrammar` valid-token masks `M_valid(t)` for teacher-forced sequences.

    Uses a cached parallel Numba kernel with 100% bit-exact parity against `FormulaConstrainedGrammar`,
    eliminating per-step Python loops and GPU->CPU syncs. Accepts either CPU/CUDA `torch.Tensor` or
    `np.ndarray` inputs (passing CPU arrays avoids any D2H synchronization).

    Parameters
    ----------
    tokens:
        Padded canonical token sequences `[B, L]` starting with `vocab.bos` and ending with `vocab.eos` + `vocab.pad`.
    formula:
        Full element-count matrix `[B, N_ELEMENTS]` (aligned with `casmi.chem.ELEMENTS`).
    vocab:
        Writer token vocabulary.
    device:
        Optional output device (defaults to `tokens.device` when `tokens` is a Tensor, else CPU).

    Returns
    -------
    torch.Tensor
        Boolean mask `[B, L - 1, V]` where `valid_mask[b, t, v]` is True iff token `v` is strictly
        grammar-, formula-, H-budget-, charge-, and length-valid when predicting `tokens[b, t + 1]`.
    """
    if isinstance(tokens, torch.Tensor):
        out_dev = tokens.device if device is None else torch.device(device)
        tok_np = np.ascontiguousarray(tokens.detach().cpu().numpy(), dtype=np.int64)
    else:
        out_dev = torch.device("cpu") if device is None else torch.device(device)
        tok_np = np.ascontiguousarray(tokens, dtype=np.int64)

    if isinstance(formula, torch.Tensor):
        frm_np = np.ascontiguousarray(formula.detach().cpu().numpy(), dtype=np.int32)
    else:
        frm_np = np.ascontiguousarray(formula, dtype=np.int32)

    bsz, seq_len = tok_np.shape
    v_size = len(vocab.tokens)
    if bsz == 0 or seq_len <= 1:
        return torch.zeros((bsz, max(0, seq_len - 1), v_size), dtype=torch.bool, device=out_dev)

    heavy_cols = [ELEMENT_INDEX[e] for e in HEAVY]
    h_col = ELEMENT_INDEX["H"]
    rem_init = np.ascontiguousarray(frm_np[:, heavy_cols], dtype=np.int32)
    target_h = np.ascontiguousarray(frm_np[:, h_col], dtype=np.int32)
    targets_np = np.ascontiguousarray(tok_np[:, 1:], dtype=np.int64)

    tb = _grammar_numba_tables(vocab)
    mask_np = _compute_grammar_valid_masks_numba(
        targets_np,
        rem_init,
        target_h,
        int(seq_len),
        tb["aromatic"],
        tb["hydrogen"],
        tb["feasible"],
        tb["charge"],
        tb["min_future_h"],
        tb["h_plus_d_max"],
        tb["elem_h_plus_d_max"],
        tb["elem_min_h"],
        tb["elem_max_pos_q"],
        tb["elem_max_neg_q"],
        tb["token_atoms"],
        tb["tok_hpd"],
        tb["tok_min_h"],
        tb["tok_pos_q"],
        tb["tok_neg_q"],
        tb["is_atom"],
        tb["bond_tokens"],
        tb["ring_tokens"],
        tb["ring_slots"],
        tb["open_branch"],
        tb["close_branch"],
        tb["has_open_branch"],
        tb["has_close_branch"],
        tb["pad"],
        tb["eos"],
        int(_ORDINARY_CAP),
        int(_AROMATIC_CAP),
    )
    out = torch.from_numpy(mask_np)
    if out_dev.type != "cpu":
        out = out.to(device=out_dev, non_blocking=True)
    return out


def grammar_smoothed_target_probs(
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pad_id: int,
    eps: float,
    *,
    ref_logits: torch.Tensor | None = None,
    ref_temp: float = 1.5,
) -> torch.Tensor:
    """Build target probability distribution with `eps` smoothing mass strictly over grammar-valid tokens.

    For every non-pad position:
      - Invalid tokens (`~valid_mask`) receive exactly `0.0` probability.
      - When `ref_logits` is None: smoothing mass `eps` is uniform over `M_valid(t)`:
        `q[v] = (1 - eps) * 1[v == target] + (eps / |M_valid|) * 1[v in M_valid]`.
      - When `ref_logits` is provided: smoothing mass `eps` follows the tempered reference distribution
        restricted strictly to `M_valid(t)`:
        `q[v] = (1 - eps) * 1[v == target] + eps * softmax(ref_logits / ref_temp, masked to M_valid)[v]`.
      - Total probability sums to `1.0`.
    """
    if not (0.0 <= eps <= 1.0):
        raise ValueError(f"eps must be in [0, 1], got {eps}")
    if ref_temp <= 0.0:
        raise ValueError(f"ref_temp must be > 0, got {ref_temp}")
    targets_l = targets.long()
    non_pad = targets_l != pad_id
    safe_idx = targets_l.clamp_min(0).unsqueeze(-1)

    m = valid_mask.bool().clone()
    m.scatter_(-1, safe_idx, non_pad.unsqueeze(-1))
    m = m & non_pad.unsqueeze(-1)

    if ref_logits is None:
        k_valid = m.sum(dim=-1, keepdim=True).float().clamp_min(1.0)
        smooth_dist = m.float() / k_valid
    else:
        scaled = ref_logits.float() / float(ref_temp)
        masked_logits = scaled.masked_fill(~m, -torch.inf)
        # Avoid NaN on all-False pad rows by placing 0.0 at index 0 before softmax, then zeroing pad rows.
        all_false = ~non_pad.unsqueeze(-1)
        safe_logits = torch.where(all_false, torch.zeros_like(masked_logits), masked_logits)
        smooth_dist = F.softmax(safe_logits, dim=-1) * m.float()

    probs = smooth_dist * float(eps)
    src = non_pad.float().unsqueeze(-1) * (1.0 - float(eps))
    probs.scatter_add_(-1, safe_idx, src)
    return probs


def grammar_smoothed_nll_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pad_id: int,
    eps: float,
    *,
    ref_logits: torch.Tensor | None = None,
    ref_temp: float = 1.5,
) -> torch.Tensor:
    """Token-averaged cross-entropy with label smoothing restricted strictly to `valid_mask` tokens."""
    non_pad = targets != pad_id
    denom = non_pad.sum().float().clamp_min(1.0)
    target_probs = grammar_smoothed_target_probs(
        targets, valid_mask, pad_id, eps, ref_logits=ref_logits, ref_temp=ref_temp
    )
    log_p = F.log_softmax(logits.float(), dim=-1)
    # Zero out any -inf * 0 edge cases explicitly via where (pad rows have target_probs == 0)
    terms = torch.where(target_probs > 0.0, -target_probs * log_p, torch.zeros_like(log_p))
    return terms.sum() / denom
