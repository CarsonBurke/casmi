"""Phase-2 forward (topic fwd) shared pieces: isomer populations, batching and a per-peak / per-fragment head.

Populations (one row per (spectrum, molecule) "unit"):
  train  training spectra (train mask of runs/forward/v2), one random spectrum per sampled molecule
  val    training-validation spectra (data/splits/val_spectra.npy), <= 3 per molecule
  npx    enveda-np-examples spectra (held out of training; test-like timstof), <= 5 per molecule
Each spectrum is scored against its true molecule and up to K corpus molecules of the same molecular formula
(distinct corpus mol ids, store status != 2): the formula-matched isomer set.

The head re-expresses ForwardModel._forward_tensor after `forward_probe.encode` (same ops, BF16 autocast) and
additionally returns per-peak quantities and fragment-level prior / posterior masses.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi.forward.data import ITEMS, N_CARRIER, N_LOSS
from casmi.forward.likelihood import scatter_lse
from casmi.forward.model import LOGIT_CAP, NOISE_GATE_BOUND
from casmi.forward.train import TrainConfig
from casmi.molstore import MolStore
from casmi.spectra import LIBS, SpectrumStore
from casmi.training import eligible_spectra

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/phase2/fwd"
CKPT = ROOT / "runs/forward/v2/best.pt"
POPS = ("train", "val", "npx")

# item index j -> (h shift, water losses, carrier), as casmi.forward.data.item_table
ITEM_H = np.array([(j // N_CARRIER) // N_LOSS - 3 for j in range(ITEMS)])
ITEM_W = np.array([(j // N_CARRIER) % N_LOSS for j in range(ITEMS)])
ITEM_K = np.array([j % N_CARRIER for j in range(ITEMS)])


def populations(K: int, seed: int = 0, n_train: int = 3000, val_per_mol: int = 3, npx_per_mol: int = 5,
                min_iso: int = 3) -> pl.DataFrame:
    """Units table: unit, spec, mol, truth (bool), pop, query (one per spectrum), n_iso."""
    rng = np.random.default_rng(seed)
    sp = SpectrumStore()
    store = MolStore(ROOT / "data/molstore/corpus")
    cfg = TrainConfig()
    ok = eligible_spectra(sp, store, cfg)
    train = ok.copy()
    train[np.isin(sp.mol_id, np.load(ROOT / "data/splits/train_excluded_mols.npy"))] = False
    train[np.load(ROOT / "data/splits/train_excluded_spectra.npy")] = False
    val = np.load(ROOT / "data/splits/val_spectra.npy")
    val = val[ok[val]]
    npx = np.flatnonzero(ok & (sp.lib_id == LIBS.index("enveda-np-examples")))
    s = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "formula"])
    assert (s["mol_id"].to_numpy() == np.arange(s.height)).all()
    code = s["formula"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    usable = np.asarray(store.status) != 2
    um = np.flatnonzero(usable)
    order = um[np.argsort(code[um], kind="stable")]
    sc = code[order]
    lo_of = np.searchsorted(sc, np.arange(code.max() + 1))
    hi_of = np.searchsorted(sc, np.arange(code.max() + 1), side="right")
    n_same = hi_of[code] - lo_of[code]  # usable molecules of each molecule's formula (incl. itself if usable)

    def pick(spec_ids: np.ndarray, per_mol: int, n_mols: int | None):
        m_of = sp.mol_id[spec_ids]
        mols = np.unique(m_of)
        mols = mols[usable[mols] & (n_same[mols] - 1 >= min_iso)]
        if n_mols is not None and len(mols) > n_mols:
            mols = np.sort(rng.choice(mols, n_mols, replace=False))
        keep = np.isin(m_of, mols)
        ss_all, mm_all = spec_ids[keep], m_of[keep]
        o = np.lexsort((ss_all, mm_all))
        ss_all, mm_all = ss_all[o], mm_all[o]
        starts = np.flatnonzero(np.r_[True, mm_all[1:] != mm_all[:-1]])
        out = []
        for a, z in zip(starts, np.r_[starts[1:], len(mm_all)], strict=True):
            m = int(mm_all[a])
            ss = ss_all[a:z]
            if len(ss) > per_mol:
                ss = np.sort(rng.choice(ss, per_mol, replace=False))
            others = order[lo_of[code[m]]:hi_of[code[m]]]
            others = others[others != m]
            iso = np.sort(rng.choice(others, min(K, len(others)), replace=False))  # one isomer set per molecule
            for x in ss:
                out.append((int(x), m, iso))
        return out

    rows = []
    q = 0
    for pop, ids, per, n in (("train", np.flatnonzero(train), 1, n_train), ("val", val, val_per_mol, None),
                             ("npx", npx, npx_per_mol, None)):
        for spec, m, iso in pick(ids, per, n):
            rows.append((spec, m, True, pop, q, len(iso)))
            rows.extend((spec, int(i), False, pop, q, len(iso)) for i in iso)
            q += 1
    t = pl.DataFrame(rows, schema=["spec", "mol", "truth", "pop", "query", "n_iso"], orient="row")
    return t.with_row_index("unit")


def head_full(model, b, E, cond):
    """frag_mlp .. likelihood from encode() outputs, returning per-peak and per-pair quantities (base model)."""
    first = model.frag_mlp[0]
    dev = cond.device.type
    act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else cond.dtype
    W = first.weight.split(model.cfg.d_model, 1)
    Wcat = torch.cat([W[0], W[1], W[2], W[3], W[4], W[6]], 1).to(act)
    h = F.linear(torch.cat(E["blocks"], -1), Wcat, first.bias.to(act))
    frag = model.frag_mlp[1:](h + E["cuts_term"])
    row_spec = b["row_spec"]
    pair_row = b["pair_row"]
    pair_spec = row_spec[pair_row]
    gamma, beta = model.film(cond).chunk(2, -1)
    projected = model.frag_proj(frag)
    hh = projected[b["pair_frag"]] * (1 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]
    hidden = model.item_hidden(hh)
    R = row_spec.shape[0]
    S = cond.shape[0]
    with torch.autocast(dev, enabled=False):
        raw = model.item_out(hidden.float())
        logits = LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)
        item_valid = ((b["item_valid"][:, None] >> torch.arange(ITEMS, device=logits.device)) & 1) == 1
        row_logits = scatter_lse(logits, pair_row, R).masked_fill(~item_valid, -torch.inf)
        raw_t = model.noise_head(torch.cat([E["glob"][b["spec_mol"]], cond], -1)).float().squeeze(-1)
        t = NOISE_GATE_BOUND * torch.tanh(raw_t / NOISE_GATE_BOUND)
        spec_lse = scatter_lse(torch.logsumexp(row_logits, -1), row_spec, S)
        spec_lse = torch.where(torch.isfinite(spec_lse), spec_lse, torch.zeros_like(spec_lse))
        log_free = row_logits - spec_lse[row_spec, None]  # gate-free item log prior (R, ITEMS)
        log_item = log_free + F.logsigmoid(-t)[row_spec, None]
        peak_spec = b["peak_spec"]
        Q = peak_spec.shape[0]
        e_peak, e_item = b["e_peak"], b["e_item"]
        e_spec = peak_spec[e_peak]
        dom, mode = b["domain_id"][e_spec], b["mode"][e_spec]
        mz = b["e_mz"]
        dmz = b["e_dmz"] - model.offset_ppm[dom, mode] * mz * 1e-6
        var = (torch.exp(model.log_sigma_ppm[dom]) * mz * 1e-6) ** 2 + torch.exp(model.log_sigma_abs) ** 2
        gauss = -0.5 * dmz * dmz / var - 0.5 * torch.log(2 * math.pi * var)
        e_lp = log_item.reshape(-1)[e_item] + gauss
        peak_items = scatter_lse(e_lp, e_peak, Q)
        log_range = b["log_range"][peak_spec]
        peak_noise = F.logsigmoid(t)[peak_spec] - log_range
        peak_ll = torch.logaddexp(peak_items, peak_noise)
        w = b["peak_w"]
        spec_ll = torch.zeros(S, device=w.device).index_add_(0, peak_spec, w * peak_ll)
        # gate-free density relative to uniform, and predicted (prior) share of the matched items
        dens = peak_items + F.softplus(t)[peak_spec] + log_range
        e_free = log_free.reshape(-1)[e_item]
        pi_peak = torch.zeros(Q, device=w.device).index_add_(0, e_peak, torch.exp(e_free))
        # posterior: edge responsibility weighted by peak weight -> (row, item) observed mass
        # padded peaks/edges have -inf - -inf = nan and may point at real item slots: zero them
        post = torch.nan_to_num(torch.exp(e_lp - peak_ll[e_peak]) * w[e_peak], nan=0.0, posinf=0.0)
        obs_ri = torch.zeros(R * ITEMS, device=w.device).index_add_(0, e_item, post).view(R, ITEMS)
        # pair-level prior and observed masses (gate-free prior; observed sums to explained weight)
        lp_pair = (logits - spec_lse[pair_spec, None]).masked_fill(~item_valid[pair_row], -torch.inf)
        prior_pj = torch.exp(lp_pair)
        share = torch.exp(logits - row_logits[pair_row]).masked_fill(~item_valid[pair_row], 0.0)
        obs_pj = obs_ri[pair_row] * share
    return {"spec_ll": spec_ll, "t": t, "peak_ll": peak_ll, "peak_items": peak_items, "dens": dens,
            "pi_peak": pi_peak, "prior_pj": prior_pj, "obs_pj": obs_pj, "cond": cond, "gamma": gamma}


def peak_ll_only(model, b, E, cond):
    """Differentiable per-peak log-likelihood and gate logit (same ops as head_full, nothing extra)."""
    o = head_full(model, b, E, cond)
    return o["peak_ll"], o["t"]


def spectrum_peaks(sp: SpectrumStore, s: int, max_peaks: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """The peaks the collator keeps (casmi.forward.data.Collator.peaks), in its order."""
    mz, it = sp.peaks(s)
    if len(mz) > max_peaks:
        keep = np.sort(np.argpartition(-it, max_peaks)[:max_peaks])
        mz, it = mz[keep], it[keep]
    return np.asarray(mz, np.float64), np.asarray(it, np.float32)


def peak_table(units: pl.DataFrame, sp: SpectrumStore | None = None) -> pl.DataFrame:
    """Per (query, peak j): mz, intensity, precursor m/z, intensity rank, precursor flag, relative mass."""
    sp = sp or SpectrumStore()
    q = units.filter(pl.col("truth")).select("query", "spec").sort("query")
    rows = {k: [] for k in ("query", "j", "mz", "inten", "prec_mz")}
    for qq, s in q.iter_rows():
        mz, it = spectrum_peaks(sp, int(s))
        rows["query"].append(np.full(len(mz), qq, np.int32))
        rows["j"].append(np.arange(len(mz), dtype=np.int16))
        rows["mz"].append(mz)
        rows["inten"].append(it)
        rows["prec_mz"].append(np.full(len(mz), sp.precursor_mz[s]))
    t = pl.DataFrame({k: np.concatenate(v) for k, v in rows.items()})
    tol = pl.max_horizontal(pl.col("prec_mz") * 30e-6, pl.lit(0.003))
    return t.with_columns(
        irank=pl.col("inten").rank("ordinal", descending=True).over("query"),
        prec=(pl.col("mz") - pl.col("prec_mz")).abs() <= tol,
        relm=pl.col("mz") / pl.col("prec_mz"))
