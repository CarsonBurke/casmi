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
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from casmi.aligned import writer
from casmi.aligned.analog_store import AnalogStore
from casmi.aligned.pack import WriterPack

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
