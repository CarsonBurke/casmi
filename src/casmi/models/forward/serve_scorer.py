"""Clean, self-contained native-CE ``ForwardPhysicsV5`` GPU serving scorer.

Provides exact bag-joint ``ll_sum = sum_{s in bag(q)} bilateral_ll(cand, s)`` scoring
matching ``scripts/eval/eval_forward_on_clean_gate.py`` with:
  - strict checkpoint loading (native-CE only, zero latent-CE paths)
  - automatic T4 FP16 / Ampere+ BF16 autocast with automatic FP32 retry on nonfinite outputs
  - single static ``RaggedShape`` per call + double-buffered host prefetch
  - zero dependency on ``scripts/eval/`` (works cleanly under ``python -I`` from ``casmi_src.zip``)
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from casmi.chem import ELEMENT_MASSES, adduct_carrier, parse_adduct
from casmi.data.domains import DOMAIN_INDEX
from casmi.e2s.gpumatch import expand, match as cpu_match, segments
from casmi.e2s.kpack import (
    SIZE_BITS,
    BatchOverflow,
    PackedSpectra,
    RaggedShape,
    _copy_rows,
    first_fit,
    first_unique,
    gather_into,
    gather_views,
    size_class,
)
from casmi.forward.data import ITEMS, ITEMS_V8
from casmi.forward.kinetics import peak_features as gpu_peak_features
from casmi.forward.likelihood import measurement_log_density, mixture_likelihood, scatter_lse
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    PhysicsV5Config,
    apply_count_noise_weights,
    detect_count_spectra,
    grass_safe_weights,
    safe_row_lse,
    segment_lse_1d,
    segment_lse_2d,
    spec_denoise_keep_mask,
)
from casmi.forward.tta import TTA_DOMAIN_IDS, infer_query_shared_em
from casmi.kernels.match_lik import _compact_op, _edge_op
from casmi.molstore import Heavy3CutMolStore, MolStore, build_store
from casmi.spectra import MAX_CE_VALUES, AdductVocab


@dataclass(frozen=True)
class ServeScanRecord:
    """Minimal MS2 scan record for ``ForwardPhysicsV5`` bag-joint scoring."""

    mz: np.ndarray
    intensity: np.ndarray
    precursor_mz: float
    adduct: str
    ce: tuple[float, ...] = ()
    domain: str = "timstof"
    base_peak_intensity: float = 0.0


def _map_domain_name(name: str) -> int:
    key = str(name or "").strip().lower()
    if key in DOMAIN_INDEX:
        return int(DOMAIN_INDEX[key])
    if "tims" in key:
        return int(DOMAIN_INDEX.get("timstof", 0))
    if "orbi" in key:
        return int(DOMAIN_INDEX.get("orbitrap", 0))
    if "itft" in key or "fticr" in key:
        return int(DOMAIN_INDEX.get("itft", 0))
    return int(DOMAIN_INDEX.get("qtof", 0))


def _sanitize_bpi(val: Any) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    return f if (math.isfinite(f) and f > 0.0) else 0.0


# Canonical spellings for common MS/MS adducts and solvent aliases (ported from 13982bf25).
_CANONICAL_ADDUCTS: dict[str, str] = {
    "[m+h]+": "[M+H]+",
    "m+h": "[M+H]+",
    "[m+h]": "[M+H]+",
    "[m-h]-": "[M-H]-",
    "m-h": "[M-H]-",
    "[m-h]": "[M-H]-",
    "[m+na]+": "[M+Na]+",
    "m+na": "[M+Na]+",
    "[m+k]+": "[M+K]+",
    "m+k": "[M+K]+",
    "[m+nh4]+": "[M+NH4]+",
    "m+nh4": "[M+NH4]+",
    "[m+cl]-": "[M+Cl]-",
    "m+cl": "[M+Cl]-",
    "[m+h2o+h]+": "[M+H2O+H]+",
    "[m-h2o+h]+": "[M-H2O+H]+",
    "[m-h2o-h]-": "[M-H2O-H]-",
    # Formate in the competition's canonical spelling (`[M+CH2O2-H]-`)
    "[m+fa-h]-": "[M+CH2O2-H]-",
    "[m+hcoo]-": "[M+CH2O2-H]-",
    "[m+ch2o2-h]-": "[M+CH2O2-H]-",
    # Acetate in canonical spelling (`[M+C2H4O2-H]-`)
    "[m+hac-h]-": "[M+C2H4O2-H]-",
    "[m+ac-h]-": "[M+C2H4O2-H]-",
    "[m+acoh-h]-": "[M+C2H4O2-H]-",
    "[m+ch3coo]-": "[M+C2H4O2-H]-",
    "[m+c2h4o2-h]-": "[M+C2H4O2-H]-",
    # Acetonitrile / Methanol protonated solvent adducts
    "[m+acn+h]+": "[M+C2H3N+H]+",
    "[m+mecn+h]+": "[M+C2H3N+H]+",
    "[m+c2h3n+h]+": "[M+C2H3N+H]+",
    "[m+meoh+h]+": "[M+CH4O+H]+",
    "[m+ch4o+h]+": "[M+CH4O+H]+",
    # Radical anion / cation aliases (preserve exact [M]-/[M]+ neutral mass; _pack_scan_records handles vocab fallback)
    "[m+e]-": "[M]-",
    "[m]-": "[M]-",
    "[m]-*": "[M]-",
    "[m-e]+": "[M]+",
    "[m]+": "[M]+",
    "[m]+*": "[M]+",
    # Doubly / multiply charged adducts (canonicalized to `]z+` / `]z-`)
    "[m+2h]2+": "[M+2H]2+",
    "[m+2h]++": "[M+2H]2+",
    "[m+2h]+2": "[M+2H]2+",
    "m+2h": "[M+2H]2+",
    "[m-2h]2-": "[M-2H]2-",
    "[m-2h]--": "[M-2H]2-",
    "[m-2h]-2": "[M-2H]2-",
    "[m+h+na]2+": "[M+H+Na]2+",
    "[m+na+h]2+": "[M+H+Na]2+",
    "[m+h+na]++": "[M+H+Na]2+",
    "[m+h+na]+2": "[M+H+Na]2+",
    "[m+2na]2+": "[M+2Na]2+",
    "[m+3h]3+": "[M+3H]3+",
    "[m-3h]3-": "[M-3H]3-",
}

# Solvent abbreviations that `casmi.chem` cannot parse as chemical formulas.
_ADDUCT_ALIASES: dict[str, str] = {
    "fa": "CH2O2",
    "hac": "C2H4O2",
    "ac": "C2H4O2",
    "acoh": "C2H4O2",
    "acn": "C2H3N",
    "mecn": "C2H3N",
    "dmso": "C2H6OS",
    "meoh": "CH4O",
    "etoh": "C2H6O",
    "tfa": "C2HF3O2",
    "isoprop": "C3H8O",
    "ipa": "C3H8O",
}
_ADDUCT_ALIAS_RE = re.compile(r"(?<=[+-])(\d*)([A-Za-z]+)(?=[+\-\]])")
_LEADING_M_RE = re.compile(r"^\[(\d*)[mM](?=[+\-\]])")
_ADDUCT_CHARGE_SUFFIX_RE = re.compile(r"\](\d*[+-]+|[+-]\d+)$")


def _canonicalize_charge_suffix(m: re.Match[str]) -> str:
    """Canonicalize bracket charge suffix: `]+2` / `]++` -> `]2+`, `]-2` / `]--` -> `]2-`."""
    tail = m.group(1)
    if tail[0] in "+-" and len(tail) > 1 and tail[1:].isdigit():
        sign, mag = tail[0], int(tail[1:])
        return f"]{'' if mag == 1 else mag}{sign}"
    if all(c == tail[0] for c in tail) and len(tail) > 1:
        return f"]{len(tail)}{tail[0]}"
    return m.group(0)


def _infer_polarity_default(raw: str, ionization_mode: Any = None) -> str:
    """Return ``'[M-H]-'`` for negative polarity cues, otherwise ``'[M+H]+'``."""
    s = raw.strip()
    if s.endswith("-") or re.search(r"-\d+$", s):
        return "[M-H]-"
    if ionization_mode is not None:
        im = str(ionization_mode).strip().lower()
        if im.startswith("neg") or im in {"-", "-1"}:
            return "[M-H]-"
    return "[M+H]+"


def _adduct_is_parseable(name: str) -> bool:
    """True iff both ``parse_adduct`` and ``adduct_carrier`` accept ``name`` without raising."""
    try:
        if parse_adduct(name) is None:
            return False
        adduct_carrier(name)
    except Exception:
        return False
    return True


def try_normalize_adduct_alias(adduct: Any) -> str | None:
    """Normalize whitespace, casing, and solvent-adduct aliases; return ``None`` if unparseable.

    Unlike ``normalize_adduct_alias``, this NEVER silently remaps unknown/garbage adducts to
    ``[M+H]+`` or ``[M-H]-``, so callers can drop unparseable-adduct scans whenever valid-adduct
    scans exist in the same bag.
    """
    raw = "" if adduct is None else str(adduct).strip()
    if not raw:
        return None
    compact = re.sub(r"\s+", "", raw)
    key = compact.lower()
    if key in _CANONICAL_ADDUCTS:
        return _CANONICAL_ADDUCTS[key]

    if compact.startswith("[") and _ADDUCT_CHARGE_SUFFIX_RE.search(compact):
        expanded = _ADDUCT_CHARGE_SUFFIX_RE.sub(_canonicalize_charge_suffix, compact)
        expanded = _LEADING_M_RE.sub(r"[\1M", expanded)
        expanded = _ADDUCT_ALIAS_RE.sub(
            lambda m: m.group(1)
            + (
                _ADDUCT_ALIASES[m.group(2).lower()]
                if m.group(2).lower() in _ADDUCT_ALIASES
                else ("H" if m.group(2) == "h" else m.group(2))
            ),
            expanded,
        )
        if expanded.lower() in _CANONICAL_ADDUCTS:
            return _CANONICAL_ADDUCTS[expanded.lower()]
        return expanded if _adduct_is_parseable(expanded) else None
    return None


def normalize_adduct_alias(adduct: Any, *, ionization_mode: Any = None) -> str:
    """Normalize whitespace, casing, and solvent-adduct aliases with safe polarity fallback.

    Maps e.g. ``[M+FA-H]-`` -> ``[M+CH2O2-H]-``, ``[M+Hac-H]-`` / ``[M+Ac-H]-`` -> ``[M+C2H4O2-H]-``,
    ``[M+ACN+H]+`` -> ``[M+C2H3N+H]+``, ``[M+MeOH+H]+`` -> ``[M+CH4O+H]+``,
    ``[M+2H]2+`` / ``[M+2H]++`` / ``[M+2H]+2`` -> ``[M+2H]2+``, and
    ``[M+e]-`` / ``[M]-`` -> ``[M]-`` (preserving exact electron-capture neutral mass;
    ``_pack_scan_records`` handles forward-vocab fallback). Unparseable adducts fall back
    to the polarity default.
    """
    parsed = try_normalize_adduct_alias(adduct)
    if parsed is not None:
        return parsed
    raw = "" if adduct is None else str(adduct).strip()
    return _infer_polarity_default(raw, ionization_mode=ionization_mode)


def load_native_forward_v5(
    ckpt_path: Path,
    *,
    device: torch.device,
) -> tuple[ForwardPhysicsV5, PhysicsV5Config, tuple[str, ...]]:
    """Load a native-CE ``ForwardPhysicsV5`` checkpoint with ``strict=True``."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg: dict[str, Any] = {}
    sib = ckpt_path.parent / "config.json"
    if sib.is_file():
        raw_cfg = json.loads(sib.read_text(encoding="utf-8"))
    if isinstance(ck, dict) and isinstance(ck.get("config"), dict):
        merged = dict(raw_cfg)
        merged.update(ck["config"])
        if isinstance(raw_cfg.get("model"), dict) and isinstance(ck["config"].get("model"), dict):
            m = dict(raw_cfg["model"])
            m.update(ck["config"]["model"])
            merged["model"] = m
        raw_cfg = merged

    model_cfg = dict(raw_cfg.get("model", raw_cfg))
    adducts = tuple(str(a) for a in (raw_cfg.get("adducts") or model_cfg.get("adducts") or ()))
    if "adducts" in model_cfg and isinstance(model_cfg["adducts"], list):
        model_cfg["adducts"] = tuple(str(a) for a in model_cfg["adducts"])
    if bool(model_cfg.get("use_isotope_envelope", False)) and not model_cfg.get("adducts") and adducts:
        model_cfg["adducts"] = adducts
    if adducts and "n_adducts" not in model_cfg:
        model_cfg["n_adducts"] = len(adducts)

    valid_fields = set(PhysicsV5Config.__dataclass_fields__.keys())
    cfg = PhysicsV5Config(**{k: v for k, v in model_cfg.items() if k in valid_fields})
    model = ForwardPhysicsV5(cfg)

    sd = ck.get("weights") or ck.get("ema") or ck.get("model") or ck.get("state_dict") or ck
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    return model, cfg, adducts or tuple(cfg.adducts)


def _pack_scan_records(
    scan_records: Sequence[ServeScanRecord],
    adduct_vocab: tuple[str, ...],
    *,
    max_peaks: int = 128,
    power: float = 0.5,
) -> tuple[PackedSpectra, np.ndarray]:
    n = len(scan_records)
    ad = AdductVocab(list(adduct_vocab))
    carrier_h_tbl = np.zeros(len(ad.names), dtype=np.int64)
    carrier_key_to_aid: dict[tuple[int, tuple[tuple[str, int], ...]], int] = {}
    for i, nm in enumerate(ad.names):
        _, carrier = adduct_carrier(nm)
        carrier_h_tbl[i] = int(carrier.get("H", 0)) if carrier else 0
        ckey = (int(ad.charge[i]), tuple(sorted((k, int(v)) for k, v in (carrier or {}).items() if int(v) != 0)))
        carrier_key_to_aid.setdefault(ckey, i)

    pos_fallback_aid = ad.index.get("[M+H]+")
    neg_fallback_aid = ad.index.get("[M-H]-")

    def _resolve_adduct_id(raw_adduct: str) -> int | None:
        norm_ad = normalize_adduct_alias(raw_adduct)
        aid_found = ad.index.get(norm_ad)
        if aid_found is not None:
            return aid_found
        # Match formula/carrier-equivalent spellings in vocab (e.g. [M+C2H3N+H]+ <-> [M+C2H4N]+,
        # [M+CH4O+H]+ <-> [M+CH5O]+).
        try:
            parsed = parse_adduct(norm_ad)
            if parsed is not None:
                _, carrier = adduct_carrier(norm_ad)
                ckey = (
                    int(parsed.charge),
                    tuple(sorted((k, int(v)) for k, v in (carrier or {}).items() if int(v) != 0)),
                )
                aid_found = carrier_key_to_aid.get(ckey)
                if aid_found is not None:
                    return aid_found
        except Exception:
            pass
        # Safe polarity fallback rather than silently dropping the scan or crashing the batch.
        is_neg = norm_ad.endswith("-") or str(raw_adduct or "").strip().endswith("-")
        return neg_fallback_aid if is_neg else pos_fallback_aid

    mzs_list: list[np.ndarray] = []
    ws_list: list[np.ndarray] = []
    lens = np.zeros(n, dtype=np.int64)
    adduct_id = np.zeros(n, dtype=np.int64)
    lib_id = np.zeros(n, dtype=np.int64)
    domain_id = np.zeros(n, dtype=np.int64)
    ce = np.full((n, MAX_CE_VALUES), np.nan, dtype=np.float32)
    pmz = np.zeros(n, dtype=np.float64)
    charge = np.ones(n, dtype=np.int64)
    carrier_mass = np.full(n, np.nan, dtype=np.float64)
    carrier_h = np.zeros(n, dtype=np.int64)
    kept = np.zeros(n, dtype=np.bool_)

    for i, rec in enumerate(scan_records):
        aid = _resolve_adduct_id(str(rec.adduct))
        if aid is None:
            continue
        mz_raw = np.asarray(rec.mz, dtype=np.float64)
        it_raw = np.asarray(rec.intensity, dtype=np.float32)
        if mz_raw.size == 0 or mz_raw.shape != it_raw.shape:
            continue
        ok_p = np.isfinite(mz_raw) & np.isfinite(it_raw) & (it_raw > 0.0) & (mz_raw > 0.0)
        if rec.precursor_mz is not None and math.isfinite(float(rec.precursor_mz)) and float(rec.precursor_mz) > 0.0:
            ok_p &= mz_raw <= (float(rec.precursor_mz) + 2.0)
        if not np.any(ok_p):
            continue
        mz_p = mz_raw[ok_p]
        it_p = it_raw[ok_p]
        if mz_p.size > max_peaks:
            top = np.argpartition(-it_p, max_peaks)[:max_peaks]
            mz_p = mz_p[top]
            it_p = it_p[top]
        if mz_p.size > 1 and np.any(np.diff(mz_p) < 0.0):
            ord_p = np.argsort(mz_p, kind="mergesort")
            mz_p = mz_p[ord_p]
            it_p = it_p[ord_p]
        w64 = it_p.astype(np.float64) ** float(power)
        w_sum = float(w64.sum())
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            continue
        w32 = (w64 / w_sum).astype(np.float32)

        mzs_list.append(mz_p)
        ws_list.append(w32)
        lens[i] = mz_p.size
        adduct_id[i] = aid
        domain_id[i] = _map_domain_name(rec.domain)
        pmz[i] = float(rec.precursor_mz)
        charge[i] = int(ad.charge[aid])
        carrier_mass[i] = float(ad.carrier_mass[aid])
        carrier_h[i] = int(carrier_h_tbl[aid])
        ce_arr = np.asarray(rec.ce, dtype=np.float32).reshape(-1)
        if ce_arr.size > 0:
            k_ce = min(MAX_CE_VALUES, int(ce_arr.size))
            ce[i, :k_ce] = ce_arr[:k_ce]
        kept[i] = True

    mz_cat = np.concatenate(mzs_list).astype(np.float64) if mzs_list else np.empty(0, dtype=np.float64)
    w_cat = np.concatenate(ws_list).astype(np.float32) if ws_list else np.empty(0, dtype=np.float32)
    off = np.concatenate(([0], np.cumsum(lens))).astype(np.int64)
    packed = PackedSpectra(
        mz=mz_cat,
        w=w_cat,
        off=off,
        feat=None,
        adduct_id=adduct_id,
        lib_id=lib_id,
        domain_id=domain_id,
        ce=ce,
        precursor_mz=pmz,
        charge=charge,
        carrier_mass=carrier_mass,
        carrier_h=carrier_h,
        kept=kept,
    )
    return packed, kept


@dataclass(frozen=True)
class _PlannedChunk:
    a: int
    b: int
    mols: np.ndarray
    im: np.ndarray
    specs: np.ndarray
    isp: np.ndarray
    na: np.ndarray
    nb: np.ndarray
    nu: np.ndarray
    nf: np.ndarray
    npk: np.ndarray
    row: np.ndarray
    off: np.ndarray
    slot0: np.ndarray
    chunks: np.ndarray
    nr: int
    row_len: int
    chunk_len: int
    n_chunks: int
    atoms: int
    bonds: int
    formulas: int
    frags: int
    codes: int
    upeaks: int
    item_rows: int
    pairs: int
    peaks: int


def _plan_ragged_chunk(
    atom_off: np.ndarray,
    bond_off: np.ndarray,
    formula_off: np.ndarray,
    frag_off: np.ndarray,
    sp_off: np.ndarray,
    inst_mol: np.ndarray,
    inst_spec: np.ndarray,
    a: int,
    b: int,
    *,
    row_len: int,
    chunk_len: int,
    ms: MolStore | None = None,
) -> _PlannedChunk:
    sub_m = inst_mol[a:b]
    sub_s = inst_spec[a:b]
    mols, im = first_unique(sub_m)
    specs, isp = first_unique(sub_s)
    nm = len(mols)

    na = (atom_off[mols + 1] - atom_off[mols]).astype(np.int64)
    nb = (bond_off[mols + 1] - bond_off[mols]).astype(np.int64)
    if ms is not None and getattr(ms, "has_overlay", False):
        nu = ms.group_sizes("formula_off", mols).astype(np.int64)
        nf = ms.group_sizes("frag_off", mols).astype(np.int64)
    else:
        nu = (formula_off[mols + 1] - formula_off[mols]).astype(np.int64)
        nf = (frag_off[mols + 1] - frag_off[mols]).astype(np.int64)
    npk = (sp_off[specs + 1] - sp_off[specs]).astype(np.int64)

    max_rows = max(2, int((na + 1).sum()) // row_len + nm + 2)
    row, off = first_fit(na + 1, row_len, max_rows)
    if (row < 0).any():
        raise BatchOverflow("token rows")
    order = np.lexsort((off, row))
    nr = int(row.max()) + 1 if nm else 1
    row_tot = np.bincount(row, weights=nf, minlength=nr).astype(np.int64)
    row_pad = -(-row_tot // chunk_len) * chunk_len
    row_base = np.cumsum(row_pad) - row_pad
    cum = np.cumsum(nf[order]) - nf[order]
    first_of_row = np.cumsum(row_tot) - row_tot
    slot0 = np.empty(nm, dtype=np.int64)
    slot0[order] = row_base[row[order]] + cum - first_of_row[row[order]]
    chunks = row_pad // chunk_len
    n_chunks = max(1, int(chunks.sum()))

    return _PlannedChunk(
        a=a,
        b=b,
        mols=mols,
        im=im,
        specs=specs,
        isp=isp,
        na=na,
        nb=nb,
        nu=nu,
        nf=nf,
        npk=npk,
        row=row,
        off=off,
        slot0=slot0,
        chunks=chunks,
        nr=nr,
        row_len=row_len,
        chunk_len=chunk_len,
        n_chunks=n_chunks,
        atoms=int(na.sum()),
        bonds=int(nb.sum()),
        formulas=int(nu.sum()),
        frags=int(nf.sum()),
        codes=int((na * na).sum()),
        upeaks=int(npk.sum()),
        item_rows=int(nu[im].sum()),
        pairs=int(nf[im].sum()),
        peaks=int(npk[isp].sum()),
    )


def _static_shape_for_plans(
    plans: Sequence[_PlannedChunk],
    *,
    use_isotope_envelope: bool,
    n_items: int = ITEMS,
    snap: bool = False,
    min_shape: RaggedShape | None = None,
    headroom: float = 1.0,
) -> RaggedShape:
    row_len = plans[0].row_len
    chunk_len = plans[0].chunk_len
    max_inst = max(p.b - p.a for p in plans)
    max_item_rows = max(p.item_rows for p in plans)
    max_peaks = max(p.peaks for p in plans)
    base_edges = max(256, max_peaks * 6, max_item_rows * 2)
    if n_items > ITEMS_V8:
        base_edges = int(math.ceil(base_edges * 1.5))
    edges = base_edges * 3 if use_isotope_envelope else base_edges
    hr = max(1.0, float(headroom))

    def _cap(val: int, key: str, min_val: int = 1, floor: int = 0) -> int:
        v = max(min_val, int(math.ceil(int(val) * hr)), int(floor))
        return size_class(v, SIZE_BITS.get(key, 3)) if snap else v

    ms = min_shape
    return RaggedShape(
        rows=_cap(max(p.nr for p in plans), "rows", floor=ms.rows if ms else 0),
        row_len=max(row_len, ms.row_len) if ms else row_len,
        chunks=_cap(max(p.n_chunks for p in plans), "chunks", floor=ms.chunks if ms else 0),
        chunk_len=max(chunk_len, ms.chunk_len) if ms else chunk_len,
        mols=_cap(max(len(p.mols) for p in plans), "mols", floor=ms.mols if ms else 0),
        atoms=_cap(max(p.atoms for p in plans), "bonds", floor=ms.atoms if ms else 0),
        bonds=_cap(max(p.bonds for p in plans), "bonds", floor=ms.bonds if ms else 0),
        formulas=_cap(max(p.formulas for p in plans), "formulas", floor=ms.formulas if ms else 0),
        frags=_cap(max(p.frags for p in plans), "frags", floor=ms.frags if ms else 0),
        codes=_cap(max(p.codes for p in plans), "codes", floor=ms.codes if ms else 0),
        uspectra=_cap(max(len(p.specs) for p in plans), "uspectra", floor=ms.uspectra if ms else 0),
        upeaks=_cap(max(p.upeaks for p in plans), "upeaks", floor=ms.upeaks if ms else 0),
        spectra=_cap(max_inst + 1, "spectra", 2, floor=ms.spectra if ms else 0),
        item_rows=_cap(max_item_rows + 1, "item_rows", 2, floor=ms.item_rows if ms else 0),
        pairs=_cap(max(p.pairs for p in plans) + 1, "pairs", 2, floor=ms.pairs if ms else 0),
        peaks=_cap(max_peaks + 1, "peaks", 2, floor=ms.peaks if ms else 0),
        edges=size_class(max(int(math.ceil(edges * hr)), ms.edges if ms else 0), SIZE_BITS["edges"]),
        peak_feats=0,
    )


def _fill_ragged_batch_into(
    buf: np.ndarray,
    layout: Mapping[str, tuple[np.dtype, tuple[int, ...], int]],
    ms: MolStore,
    sp: PackedSpectra,
    plan: _PlannedChunk,
    *,
    gather_threads: int = 1,
) -> None:
    v = {k: buf[o : o + int(np.prod(s)) * d.itemsize].view(d).reshape(s) for k, (d, s, o) in layout.items()}
    for k in (
        "n",
        "m_tok0",
        "m_atoms",
        "m_bonds",
        "m_formulas",
        "m_frags",
        "m_slot0",
        "chunk_row",
        "s_peaks",
        "s_adduct",
        "s_lib",
        "s_domain",
        "s_pmz",
        "s_carrier_h",
        "i_mol",
        "i_spec",
    ):
        v[k][...] = 0
    v["s_charge"][...] = 1
    v["s_ce"][...] = np.nan
    v["s_carrier_mass"][...] = np.nan

    nm = len(plan.mols)
    ns = len(plan.specs)
    n_inst = plan.b - plan.a

    v["chunk_row"][: plan.n_chunks] = np.repeat(np.arange(plan.nr), plan.chunks)
    v["n"][:] = (nm, n_inst)
    v["m_tok0"][:nm] = plan.row * plan.row_len + plan.off
    v["m_atoms"][:nm] = plan.na
    v["m_bonds"][:nm] = plan.nb
    v["m_formulas"][:nm] = plan.nu
    v["m_frags"][:nm] = plan.nf
    v["m_slot0"][:nm] = plan.slot0
    gather_into(ms, plan.mols, gather_views(v), sort_formulas=True, threads=max(1, int(gather_threads)))

    v["s_peaks"][:ns] = plan.npk
    v["s_adduct"][:ns] = sp.adduct_id[plan.specs]
    v["s_lib"][:ns] = sp.lib_id[plan.specs]
    v["s_domain"][:ns] = sp.domain_id[plan.specs]
    v["s_charge"][:ns] = sp.charge[plan.specs]
    v["s_ce"][:ns] = sp.ce[plan.specs]
    v["s_pmz"][:ns] = sp.precursor_mz[plan.specs]
    v["s_carrier_mass"][:ns] = sp.carrier_mass[plan.specs]
    v["s_carrier_h"][:ns] = sp.carrier_h[plan.specs]

    sp_off = np.asarray(sp.off)
    _copy_rows(v["p_mz"].reshape(-1), np.asarray(sp.mz), sp_off, plan.specs, 1)
    _copy_rows(v["p_w"].reshape(-1), np.asarray(sp.w), sp_off, plan.specs, 1)

    v["i_mol"][:n_inst] = plan.im
    v["i_spec"][:n_inst] = plan.isp


def _expand_with_peak_features(
    raw: dict[str, torch.Tensor],
    shape: RaggedShape,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    batch, matching = expand(raw, shape)
    if "peak_feat" not in batch:
        s_peaks = raw["s_peaks"].long()
        up_spec, _, up_valid, _ = segments(s_peaks, int(shape.upeaks))
        up_spec_pad = torch.where(up_valid, up_spec, int(s_peaks.shape[0]))
        up_feat = gpu_peak_features(
            raw["p_mz"].double(),
            raw["p_w"].float(),
            up_spec_pad,
            raw["s_pmz"].double(),
            s_peaks,
        )
        up_feat = torch.where(up_valid[:, None], up_feat, torch.zeros_like(up_feat))
        batch["peak_feat"] = up_feat[matching["peak_u"].long()]
    return batch, matching


FRAG_TOKEN_SLOTS: int = 8
FRAG_TOKEN_TOP_K: int = 7
FRAG_TOKEN_DIM: int = 64

POST_ATTR_CHANNELS: tuple[str, ...] = (
    "p_ll_norm",
    "p_int_resid",
    "p_post_h2o",
    "p_post_nl64",
    "p_post_cuts",
    "p_post_ent",
)
N_POST_ATTR: int = len(POST_ATTR_CHANNELS)


@torch.no_grad()
def compute_peak_posterior_attribution(
    log_p_det: torch.Tensor,
    iv: torch.Tensor,
    ep: torch.Tensor,
    ei: torch.Tensor,
    dm: torch.Tensor,
    emz: torch.Tensor,
    n_edges: torch.Tensor | int,
    row_spec: torch.Tensor,
    pair_row: torch.Tensor,
    pair_frag: torch.Tensor,
    frag_cuts: torch.Tensor,
    peak_spec: torch.Tensor,
    peak_w_safe: torch.Tensor,
    peak_ll: torch.Tensor,
    peak_noise: torch.Tensor,
    log_range: torch.Tensor,
    domain_id: torch.Tensor,
    mode: torch.Tensor,
    offset_ppm: torch.Tensor,
    log_sigma_ppm: torch.Tensor,
    log_sigma_abs: torch.Tensor,
) -> torch.Tensor:
    """Compute exact 6-channel per-peak posterior attribution `(Q, 6)` float32 in the SAME scoring pass.

    Channels (`POST_ATTR_CHANNELS`):
      0. `p_ll_norm`:   `(peak_ll - peak_noise) / log_range` (dimensionless gain over noise; 0 if unmatched)
      1. `p_int_resid`: `clamp(log(w_safe) - log P_pred(peak), -10, 10)` (intensity residual; 0 if unmatched)
      2. `p_post_h2o`:  exact posterior P(dehydration lane | peak) in `[0, 1]`
      3. `p_post_nl64`: exact posterior P(NL64 lane j >= 42 | peak) in `[0, 1]`
      4. `p_post_cuts`: exact posterior E[min_cuts / 3.0 | peak] in `[0, 1]`
      5. `p_post_ent`:  exact posterior entropy H(edge | peak) >= 0.0 in nats
    Strictly finite everywhere and identically 0.0 on all unmatched peaks.
    """
    dev = log_p_det.device
    Q = int(peak_spec.shape[0])
    R, n_items = int(log_p_det.shape[0]), int(log_p_det.shape[1])
    S = int(log_range.shape[0])
    out = torch.zeros((Q, N_POST_ATTR), device=dev, dtype=torch.float32)
    k = int(n_edges.item()) if isinstance(n_edges, torch.Tensor) else int(n_edges)
    k = min(k, int(ep.shape[0]))
    if k <= 0 or Q == 0 or R == 0:
        return out

    with torch.autocast(dev.type, enabled=False):
        j_ar = torch.arange(n_items, device=dev, dtype=torch.int64)
        item_valid = ((iv.to(torch.int64)[:, None] >> j_ar[None, :]) & 1) != 0
        lp = torch.where(item_valid, log_p_det.float(), torch.full_like(log_p_det, -torch.inf, dtype=torch.float32))
        rs = row_spec.long()
        z_s = segment_lse_1d(safe_row_lse(lp, item_valid), rs, S, presorted=True)
        z_s_safe = torch.where(torch.isfinite(z_s), z_s, torch.zeros_like(z_s))

        ep_r = ep[:k].long()
        ei_r = ei[:k].long()
        dm_r = dm[:k].float()
        emz_r = emz[:k].float()
        ps_long = peak_spec.long()
        e_spec = ps_long[ep_r]
        e_row = torch.div(ei_r, n_items, rounding_mode="floor").clamp(0, R - 1)
        e_col = torch.remainder(ei_r, n_items)

        lp_flat = lp.reshape(-1)
        log_p_edge = lp_flat[ei_r] - z_s_safe[e_spec]
        log_gauss = measurement_log_density(
            emz_r,
            dm_r,
            domain_id.long()[e_spec],
            mode.long()[e_spec],
            offset_ppm.float(),
            log_sigma_ppm.float(),
            log_sigma_abs.float(),
        )
        log_a = log_p_edge + log_gauss
        log_u = scatter_lse(log_a, ep_r, Q)
        matched = torch.isfinite(log_u)
        edge_ok = torch.isfinite(log_a) & matched[ep_r]
        q_edge = torch.where(
            edge_ok,
            torch.exp(torch.where(edge_ok, log_a - log_u[ep_r], torch.zeros_like(log_a)).clamp(max=0.0)),
            torch.zeros_like(log_a),
        )

        # Normalize q_edge per peak against tiny FP32 drift so sum_{e in E(p)} q_edge == 1.0 exactly.
        q_sum = torch.zeros(Q, device=dev, dtype=torch.float32).index_add_(0, ep_r, q_edge)
        q_edge = torch.where(edge_ok, q_edge / q_sum[ep_r].clamp(min=1e-12), torch.zeros_like(q_edge))

        # Per-lane physical indicators
        is_h2o_lane = (((j_ar < ITEMS_V8) & (((j_ar // 2) % 3) > 0)) | (j_ar == 60)).float()
        is_nl64_lane = (j_ar >= ITEMS_V8).float()

        # Per-row minimum normalized cleavage depth in [0, 1]
        pr = pair_row.long().clamp(0, R - 1)
        fc = (frag_cuts[pair_frag.long()].float() / 3.0).clamp(0.0, 1.0)
        row_cuts = torch.full((R,), float("inf"), device=dev, dtype=torch.float32)
        row_cuts.scatter_reduce_(0, pr, fc, reduce="amin", include_self=True)
        row_cuts = torch.where(torch.isfinite(row_cuts), row_cuts, torch.zeros_like(row_cuts)).clamp(0.0, 1.0)

        p_ll_norm = torch.where(
            matched,
            ((peak_ll.float() - peak_noise.float()) / log_range.float()[ps_long].clamp(min=1.0)).clamp(-10.0, 20.0),
            torch.zeros(Q, device=dev, dtype=torch.float32),
        )
        log_p_pred = scatter_lse(log_p_edge, ep_r, Q)
        p_int_resid = torch.where(
            matched & torch.isfinite(log_p_pred),
            (torch.log(peak_w_safe.float().clamp(min=1e-6)) - log_p_pred).clamp(-10.0, 10.0),
            torch.zeros(Q, device=dev, dtype=torch.float32),
        )
        p_post_h2o = torch.zeros(Q, device=dev, dtype=torch.float32).index_add_(0, ep_r, q_edge * is_h2o_lane[e_col]).clamp(0.0, 1.0)
        p_post_nl64 = torch.zeros(Q, device=dev, dtype=torch.float32).index_add_(0, ep_r, q_edge * is_nl64_lane[e_col]).clamp(0.0, 1.0)
        p_post_cuts = torch.zeros(Q, device=dev, dtype=torch.float32).index_add_(0, ep_r, q_edge * row_cuts[e_row]).clamp(0.0, 1.0)
        ent_edge = torch.where(
            q_edge > 1e-12,
            -q_edge * torch.log(q_edge.clamp(min=1e-12)),
            torch.zeros_like(q_edge),
        )
        p_post_ent = torch.zeros(Q, device=dev, dtype=torch.float32).index_add_(0, ep_r, ent_edge).clamp(min=0.0)

        stacked = torch.stack((p_ll_norm, p_int_resid, p_post_h2o, p_post_nl64, p_post_cuts, p_post_ent), dim=-1)
        stacked = torch.where(matched[:, None], stacked, torch.zeros_like(stacked))
        return torch.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)


def extract_basis_invariant_frag_tokens(
    model: ForwardPhysicsV5,
    projected: torch.Tensor,
    indexed: Mapping[str, torch.Tensor],
    elem_masses: torch.Tensor | None = None,
    fg_slot_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract basis-invariant ``(M_mols, 8, 64)`` fp16 physical fragment-identity + provenance tokens.

    Slot 0 is a molecule-level salience-weighted summary; slots 1..7 are the Top-7 highest-salience
    fragments per unique molecule. Every coordinate lies in a fixed physical basis directly comparable
    across checkpoints and 2-fold OOF models, with zero extra trunk work and static-shape CUDA-graph safety:
      - ``[0..41]`` (42 dims): centered relative cleavage logits ``base_logits - logsumexp(base_logits)``
        over the 42 physical ``±3H / 0..2 H2O`` channels.
      - ``[42..51]`` (10 dims): **cleavage bond provenance** (distinguishes regioisomers sharing an
        identical fragment formula!): ``frag_cuts/3``, ``n_ring_cuts/3``, ``n_chain_cuts/3``,
        ``arom_cut_frac``, ``conj_or_mult_cut_frac``, ``cut_CO_frac``, ``cut_CN_frac``,
        ``cut_CS_PO_halo_hh_frac``, cleaved-bond endpoint aromaticity, cleaved-bond endpoint degree/4.
      - ``[52..57]`` (6 dims): **fragment substructure provenance** from atom bitmasks:
        ``arom_frac``, ``ring_frac``, ``hetero_frac``, ``sp2_frac``, ``fused_ring_frac``, ``mean_deg/4``.
      - ``[58..63]`` (6 dims): strictly dimensionless/scale-free provenance: ``frag_mass/mol_mass``,
        ``nl_mass/mol_mass``, ``frag_atom_frac`` (``n_frag_atoms/mol_atoms``), ``sp3_frac``,
        ``rel_salience``, ``is_global_slot`` (ZERO absolute mass coordinates!).
    """
    dev = projected.device
    M_mols = int(indexed["mol_atoms"].shape[0])
    SL = int(projected.shape[0])
    if M_mols == 0 or SL == 0:
        return torch.zeros((M_mols, FRAG_TOKEN_SLOTS, FRAG_TOKEN_DIM), device=dev, dtype=torch.float16)

    with torch.autocast(dev.type, enabled=False):
        pre_base = model.item_hidden_pre(projected.float())
        raw_base = model.item_out(F.gelu(pre_base))
        base_logits = LOGIT_CAP * torch.tanh(raw_base / LOGIT_CAP)  # (SL, n_items)
        if fg_slot_bias is not None:
            base_logits = base_logits + fg_slot_bias.float()
        salience = torch.logsumexp(base_logits, dim=-1)  # (SL,)
        rel_logits = (base_logits[:, :ITEMS_V8] - salience[:, None]).clamp(-20.0, 0.0)  # (SL, 42)

        is_real = (indexed["frag_lo"] != 0) | (indexed["frag_hi"] != 0)
        frag_mol = indexed["frag_mol"].long().clamp(0, M_mols - 1)
        fm_safe = torch.where(is_real, frag_mol, torch.zeros_like(frag_mol))
        mol_key = torch.where(is_real, frag_mol, torch.full_like(frag_mol, M_mols))

        # Exact real fragment count per unique molecule (static-shape, zero .item() / bincount).
        mol_cnt_ext = torch.zeros(M_mols + 1, device=dev, dtype=torch.int64)
        mol_cnt_ext.scatter_add_(0, mol_key, is_real.to(torch.int64))
        mol_cnt = mol_cnt_ext[:M_mols]
        has_mol = mol_cnt > 0

        # Salience-softmax-weighted global summary of rel_logits per unique molecule.
        sal_masked = torch.where(is_real, salience, torch.full_like(salience, -1e9))
        max_sal_mol = torch.full((M_mols,), -1e9, device=dev, dtype=torch.float32).scatter_reduce(
            0, fm_safe, sal_masked, reduce="amax", include_self=True
        )
        max_sal_safe = torch.where(has_mol, max_sal_mol, torch.zeros_like(max_sal_mol))
        sal_exp = torch.where(
            is_real,
            torch.exp((salience - max_sal_safe[fm_safe]).clamp(-30.0, 0.0)),
            torch.zeros_like(salience),
        )
        sal_z = torch.zeros(M_mols, device=dev, dtype=torch.float32)
        sal_z.scatter_add_(0, fm_safe, sal_exp)
        w_sal = torch.where(is_real, sal_exp / sal_z.clamp(min=1e-8)[fm_safe], torch.zeros_like(sal_exp))
        glob_rel_logits = torch.zeros((M_mols, ITEMS), device=dev, dtype=torch.float32)
        glob_rel_logits.index_add_(0, fm_safe, w_sal[:, None] * rel_logits)

        # Fragment & intact root-molecule neutral masses from formula_vec.
        fv_all = indexed["formula_vec"].float()
        U, E = int(fv_all.shape[0]), int(fv_all.shape[1])
        ff_safe = indexed["frag_formula"].long().clamp(0, max(U - 1, 0))
        frag_fv = fv_all[ff_safe]  # (SL, E)
        frag_fv_real = torch.where(is_real[:, None], frag_fv, torch.zeros_like(frag_fv))
        mol_fv = torch.zeros((M_mols, E), device=dev, dtype=torch.float32).scatter_reduce(
            0, fm_safe[:, None].expand(SL, E), frag_fv_real, reduce="amax", include_self=True
        )
        em = (
            elem_masses.to(device=dev, dtype=torch.float32)
            if elem_masses is not None
            else torch.as_tensor(ELEMENT_MASSES[:E], device=dev, dtype=torch.float32)
        )
        frag_mass = frag_fv @ em  # (SL,)
        mol_mass = (mol_fv @ em).clamp(min=1.0)  # (M_mols,)

        # Vectorized segmented Top-7 per unique molecule via two-pass stable sort (zero loops, graph-safe).
        ord_sal = torch.argsort(sal_masked, descending=True, stable=True)
        ord_all = ord_sal[torch.argsort(mol_key[ord_sal], descending=False, stable=True)]
        mol_end = torch.cumsum(mol_cnt, dim=0)
        mol_start = mol_end - mol_cnt
        k_off = torch.arange(FRAG_TOKEN_TOP_K, device=dev, dtype=torch.int64)[None, :]
        rank_valid = k_off < mol_cnt[:, None]  # (M_mols, 7)
        pos_in_ord = (mol_start[:, None] + k_off).clamp(max=SL - 1)
        top7_slots = ord_all[pos_in_ord]  # (M_mols, 7)

        t7_rel = rel_logits[top7_slots]  # (M_mols, 7, 42)
        tok_feat = indexed["tok_feat"].long()  # (T, 9)
        T = int(tok_feat.shape[0])

        # Group A [42..51]: Cleavage bond provenance (10 dims) for Top-7 fragments.
        t7_cuts = (indexed["frag_cuts"].float()[top7_slots] / 3.0).clamp(0.0, 2.0)  # (M_mols, 7)
        bond_feat = indexed["bond_feat"].long()  # (B_bonds, 3)
        B_bonds = int(bond_feat.shape[0])
        if B_bonds > 0 and T > 0:
            t7_cb = indexed["frag_cut_bonds"].long()[top7_slots]  # (M_mols, 7, MAX_K)
            cb_valid = (t7_cb >= 0) & (t7_cb < B_bonds)
            cb_v = cb_valid.float()
            cb_safe = t7_cb.clamp(0, B_bonds - 1)
            bf = bond_feat[cb_safe]  # (M_mols, 7, MAX_K, 3): [bond_type, is_conj, is_in_ring]
            b_type = bf[..., 0]
            b_conj = bf[..., 1]
            b_ring = bf[..., 2]

            bt = indexed["bond_tok"].long()[cb_safe].clamp(0, T - 1)  # (M_mols, 7, MAX_K, 2)
            af_u = tok_feat[bt[..., 0]]
            af_v = tok_feat[bt[..., 1]]
            eu, ev = af_u[..., 0], af_v[..., 0]  # 0=C, 2=N, 3=O, 4=P, 5=S, 6..9=Halogens
            is_co = ((eu == 0) & (ev == 3)) | ((eu == 3) & (ev == 0))
            is_cn = ((eu == 0) & (ev == 2)) | ((eu == 2) & (ev == 0))
            is_other_het = (eu >= 4) | (ev >= 4) | ((eu >= 2) & (ev >= 2))
            end_arom = 0.5 * ((af_u[..., 4] > 0).float() + (af_v[..., 4] > 0).float())
            end_deg = (0.5 * (af_u[..., 1].float() + af_v[..., 1].float()) / 4.0).clamp(0.0, 1.5)

            n_cb = cb_v.sum(dim=-1).clamp(min=1.0)
            n_ring_cuts = (((b_ring > 0).float() * cb_v).sum(dim=-1) / 3.0).clamp(0.0, 2.0)
            n_chain_cuts = (((b_ring == 0).float() * cb_v).sum(dim=-1) / 3.0).clamp(0.0, 2.0)
            arom_cut_frac = ((b_type == 4).float() * cb_v).sum(dim=-1) / n_cb
            conj_mult_frac = (((b_conj > 0) | (b_type == 2) | (b_type == 3)).float() * cb_v).sum(dim=-1) / n_cb
            co_frac = (is_co.float() * cb_v).sum(dim=-1) / n_cb
            cn_frac = (is_cn.float() * cb_v).sum(dim=-1) / n_cb
            other_het_frac = (is_other_het.float() * cb_v).sum(dim=-1) / n_cb
            end_arom_mean = (end_arom * cb_v).sum(dim=-1) / n_cb
            end_deg_mean = (end_deg * cb_v).sum(dim=-1) / n_cb

            t7_cleav = torch.stack(
                (
                    t7_cuts,
                    n_ring_cuts,
                    n_chain_cuts,
                    arom_cut_frac,
                    conj_mult_frac,
                    co_frac,
                    cn_frac,
                    other_het_frac,
                    end_arom_mean,
                    end_deg_mean,
                ),
                dim=-1,
            )  # (M_mols, 7, 10)
        else:
            t7_cleav = torch.zeros((M_mols, FRAG_TOKEN_TOP_K, 10), device=dev, dtype=torch.float32)
            t7_cleav[..., 0] = t7_cuts

        # Group B [52..57]: Fragment & intact-molecule substructure provenance (6 dims) via atom bitmasks.
        if T > 0:
            j128 = torch.arange(128, device=dev, dtype=torch.int64)
            mol_na = indexed["mol_atoms"].long()
            atom_in_mol = j128[None, :] < mol_na[:, None]  # (M_mols, 128)
            atom_tok_idx = (indexed["mol_tok"].long()[:, None] + 1 + j128[None, :]).clamp(0, T - 1)
            af_mol = tok_feat[atom_tok_idx]  # (M_mols, 128, 9)
            a_props = torch.stack(
                (
                    (af_mol[..., 4] > 0).float(),                     # aromatic
                    (af_mol[..., 5] > 0).float(),                     # in-ring
                    (af_mol[..., 0] != 0).float(),                    # heteroatom (non-C)
                    (af_mol[..., 7] == 2).float(),                    # sp2 hybridized
                    (af_mol[..., 5] >= 2).float(),                    # fused/junction ring atom
                    (af_mol[..., 1].float() / 4.0).clamp(0.0, 1.5),   # degree / 4
                    (af_mol[..., 7] == 3).float(),                    # sp3 hybridized (scale-free!)
                ),
                dim=-1,
            )  # (M_mols, 128, 7)
            a_props = torch.where(atom_in_mol.unsqueeze(-1), a_props, torch.zeros_like(a_props))

            t7_lo = indexed["frag_lo"][top7_slots]  # (M_mols, 7)
            t7_hi = indexed["frag_hi"][top7_slots]  # (M_mols, 7)
            word = torch.where(j128[None, None, :] < 64, t7_lo[:, :, None], t7_hi[:, :, None])
            in_frag = (((word >> (j128[None, None, :] & 63)) & 1) == 1) & atom_in_mol[:, None, :]
            in_frag_f = in_frag.float()
            n_frag_atoms = in_frag_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            t7_sub_all = torch.bmm(in_frag_f, a_props) / n_frag_atoms  # (M_mols, 7, 7)
            t7_substruct = t7_sub_all[..., :6]  # (M_mols, 7, 6)
            t7_sp3_frac = t7_sub_all[..., 6:7]  # (M_mols, 7, 1)
            t7_atom_frac = (n_frag_atoms / mol_na.float().clamp(min=1.0)[:, None, None]).clamp(0.0, 1.0)
            g_sub_all = a_props.sum(dim=1) / mol_na.float().clamp(min=1.0).unsqueeze(-1)  # (M_mols, 7)
            g_substruct = g_sub_all[:, :6]
            g_sp3_frac = g_sub_all[:, 6:7]
        else:
            t7_substruct = torch.zeros((M_mols, FRAG_TOKEN_TOP_K, 6), device=dev, dtype=torch.float32)
            t7_sp3_frac = torch.zeros((M_mols, FRAG_TOKEN_TOP_K, 1), device=dev, dtype=torch.float32)
            t7_atom_frac = torch.zeros((M_mols, FRAG_TOKEN_TOP_K, 1), device=dev, dtype=torch.float32)
            g_substruct = torch.zeros((M_mols, 6), device=dev, dtype=torch.float32)
            g_sp3_frac = torch.zeros((M_mols, 1), device=dev, dtype=torch.float32)

        # Group C [58..63]: Strictly scale-free mass/NL/atom-retention/sp3/salience/slot provenance (6 dims, ZERO absolute mass).
        t7_mass = frag_mass[top7_slots]
        mm_exp = mol_mass[:, None]
        t7_mfrac = (t7_mass / mm_exp).clamp(0.0, 1.5).unsqueeze(-1)
        t7_nlfrac = ((mm_exp - t7_mass) / mm_exp).clamp(0.0, 1.5).unsqueeze(-1)
        t7_rel_sal = ((salience[top7_slots] - max_sal_safe[:, None]) / 5.0).clamp(-10.0, 0.0).unsqueeze(-1)
        t7_is_glob = torch.zeros_like(t7_mfrac)

        top7_tok = torch.cat(
            (t7_rel, t7_cleav, t7_substruct, t7_mfrac, t7_nlfrac, t7_atom_frac, t7_sp3_frac, t7_rel_sal, t7_is_glob),
            dim=-1,
        )  # (M_mols, 7, 64)
        top7_tok = torch.where(rank_valid.unsqueeze(-1), top7_tok, torch.zeros_like(top7_tok))

        # Slot 0: global summary token (M_mols, 1, 64) with salience-weighted cleavage summary + mol substructure.
        t7_sal_exp = torch.where(
            rank_valid,
            torch.exp((salience[top7_slots] - max_sal_safe[:, None]).clamp(-30.0, 0.0)),
            torch.zeros_like(t7_cuts),
        )
        t7_w = t7_sal_exp / t7_sal_exp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        g_cleav = (t7_w.unsqueeze(-1) * t7_cleav).sum(dim=1)  # (M_mols, 10)
        g_mfrac = torch.ones((M_mols, 1), device=dev, dtype=torch.float32)
        g_nlfrac = torch.zeros((M_mols, 1), device=dev, dtype=torch.float32)
        g_atom_frac = torch.ones((M_mols, 1), device=dev, dtype=torch.float32)
        g_rel_sal = torch.zeros((M_mols, 1), device=dev, dtype=torch.float32)
        g_is_glob = torch.ones((M_mols, 1), device=dev, dtype=torch.float32)

        glob_tok = torch.cat(
            (glob_rel_logits, g_cleav, g_substruct, g_mfrac, g_nlfrac, g_atom_frac, g_sp3_frac, g_rel_sal, g_is_glob),
            dim=-1,
        )  # (M_mols, 64)
        glob_tok = torch.where(has_mol.unsqueeze(-1), glob_tok, torch.zeros_like(glob_tok)).unsqueeze(1)

        toks = torch.cat((glob_tok, top7_tok), dim=1)  # (M_mols, 8, 64)
        return torch.nan_to_num(toks, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float16)


class _ServeTrunkMod(torch.nn.Module):
    """Condition-independent molecule/fragment/cascade + base FiLM trunk for ForwardPhysicsV5."""

    def __init__(self, model: ForwardPhysicsV5, *, return_frag_tokens: bool = False):
        super().__init__()
        self.model = model
        self.return_frag_tokens = bool(return_frag_tokens)
        self.register_buffer(
            "elem_masses",
            torch.as_tensor(ELEMENT_MASSES, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, indexed: dict[str, torch.Tensor]):
        frag, glob, local_fg = self.model.fragment_states_with_fg(indexed)
        fg_slot_bias = self.model.local_fg_item_bias(local_fg)
        dev = indexed["row_spec"].device
        with torch.autocast(dev.type, enabled=False):
            cond_base = self.model.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
            gamma_base, beta_base = self.model.film(cond_base).chunk(2, dim=-1)
        row_spec_l = indexed["row_spec"]
        pair_row_l = indexed["pair_row"]
        pair_frag_l = indexed["pair_frag"]
        pair_spec_l = row_spec_l[pair_row_l]
        projected = self.model.frag_proj(frag)
        if self.model.cfg.frag_layers:
            projected = self.model.fragment_context(projected, indexed, glob)
        pair_x = projected[pair_frag_l]
        h_pair = pair_x * (1.0 + torch.tanh(gamma_base[pair_spec_l])) + beta_base[pair_spec_l]
        h_in = h_pair if self.model.cfg.energy_before_hidden else self.model.item_hidden_pre(h_pair)
        fg_pair_bias = fg_slot_bias[pair_frag_l] if fg_slot_bias is not None else None
        if self.return_frag_tokens:
            mol_frag_tokens = extract_basis_invariant_frag_tokens(
                self.model, projected, indexed, self.elem_masses, fg_slot_bias=fg_slot_bias
            )
            return h_in, cond_base, pair_spec_l, pair_row_l, fg_pair_bias, mol_frag_tokens
        return h_in, cond_base, pair_spec_l, pair_row_l, fg_pair_bias


class _ServeEnergyMod(torch.nn.Module):
    """Per-energy FiLM + item decoder for ForwardPhysicsV5."""

    def __init__(self, model: ForwardPhysicsV5):
        super().__init__()
        self.model = model

    def forward(
        self,
        h_in: torch.Tensor,
        g_k: torch.Tensor,
        b_k: torch.Tensor,
        pair_spec: torch.Tensor,
    ) -> torch.Tensor:
        return self.model._energy_capped(h_in, g_k, b_k, pair_spec)


def _forward_matched_3dom(
    model: ForwardPhysicsV5,
    trunk_fn: Any,
    energy_fn: Any,
    batch: dict[str, torch.Tensor],
    matching: dict[str, torch.Tensor],
    *,
    edges: int,
    hits: int,
    return_per_peak: bool = False,
    return_frag_tokens: bool = False,
    export_post_attr: bool = False,
    allow_overflow: bool = False,
) -> dict[str, Any]:
    """Trunk-once 3-domain (`timstof, qtof, orbitrap`) scorer with fixed measurement domain.

    Reuses molecule/fragment/cascade states and exact FP64 peak-to-ion matching ONCE per batch,
    then evaluates `obs.calibrate_ce` + `apply_latent_ce` + `obs.transmission` under each of the
    3 chemistry/observation domains while keeping `meas_domain = full["domain_id"]` fixed in
    `_edge_op` / `mixture_likelihood`.
    """
    full = batch | matching
    indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
    dev = indexed["row_spec"].device
    n_items = model.n_items
    S_b = int(batch["spec_valid"].shape[0])
    R_rows = int(indexed["row_spec"].shape[0])
    Q_peaks = int(batch["peak_w"].shape[0])
    denoise_on = model.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")
    need_pp = bool(return_per_peak or export_post_attr)

    with torch.autocast(dev.type, enabled=False):
        peak_keep = spec_denoise_keep_mask(
            full["peak_mz"],
            batch["peak_w"],
            batch["peak_spec"],
            full["spec_pmz"],
            full["spec_charge"],
            batch["spec_valid"],
            model.cfg.denoise_mode,
            presorted=True,
        )
        w_safe, f_obs = grass_safe_weights(
            batch["peak_w"],
            batch["peak_spec"],
            batch["spec_valid"],
            model.cfg.grass_tau,
            presorted=True,
            peak_keep=peak_keep if denoise_on else None,
        )
        if model.cfg.use_count_noise:
            spec_bpi = batch.get("spec_bpi", matching.get("spec_bpi", batch.get("bpi", None)))
            is_count, peak_cnt = detect_count_spectra(
                batch["peak_w"],
                batch["peak_spec"],
                batch["spec_valid"],
                spec_bpi,
                presorted=True,
                peak_keep=peak_keep if denoise_on else None,
            )
            w_safe = apply_count_noise_weights(
                w_safe, peak_cnt, is_count, batch["peak_spec"], batch["spec_valid"], presorted=True
            )
        else:
            spec_bpi = None
            is_count = None

        m_c = full.get("row_c") if n_items > ITEMS_V8 else None
        m_n = full.get("row_n") if n_items > ITEMS_V8 else None
        if dev.type == "cuda":
            iv_m, ep, ei, dm, emz, info = _compact_op(
                full["row_mass"],
                full["row_h"],
                full["row_o"],
                full["row_spec"],
                full["spec_charge"],
                full["spec_carrier_mass"],
                full["spec_carrier_h"],
                full["spec_pmz"],
                full["spec_valid"],
                full["peak_spec"],
                full["peak_mz"],
                edges,
                hits,
                None,
                None,
                n_items,
                m_c,
                m_n,
            )
            n_edges = info[0]
            e_ov = int(info[1].item())
            h_ov = int(info[2].item())
            cpu_fields = None
        else:
            cpu_fields, cpu_info = cpu_match(full, edges, hits, n_items=n_items)
            cpu_fields |= {"e_dmz": cpu_fields["e_dmz"].float(), "e_mz": cpu_fields["e_mz"].float()}
            iv_m = cpu_fields["item_valid"]
            ep = cpu_fields["e_peak"]
            ei = cpu_fields["e_item"]
            dm = cpu_fields["e_dmz"].float()
            emz = cpu_fields["e_mz"].float()
            n_edges = cpu_info["edges"]
            e_ov = int(cpu_info["edge_overflow"].item())
            h_ov = int(cpu_info["hit_overflow"].item())

        if (e_ov > 0 or h_ov > 0) and not allow_overflow:
            return {"edge_overflow": e_ov, "hit_overflow": h_ov}

    # Trunk ONCE per batch
    trunk_out = trunk_fn(indexed)
    if return_frag_tokens:
        h_in, cond_base, pair_spec_l, pair_row_l, fg_pair_bias, mol_frag_tokens = trunk_out
    else:
        h_in, cond_base, pair_spec_l, pair_row_l, fg_pair_bias = trunk_out
        mol_frag_tokens = None

    off_c = model.obs.offset_ppm.float().contiguous()
    lsp_c = model.obs.log_sigma_ppm.float().contiguous()
    lsa_c = model.obs.log_sigma_abs.float().contiguous()
    true_dom = full["domain_id"]
    true_dom_c = true_dom.contiguous()
    rs_c = full["row_spec"].contiguous()
    ps_c = full["peak_spec"].contiguous()
    ws_c = w_safe.contiguous()
    mode_c = full["mode"].contiguous()
    lr_c = full["log_range"].float().contiguous()
    sv_c = full["spec_valid"].contiguous()
    abs_w = float(model.cfg.absence_weight)

    bilat_3d = torch.empty((S_b, 3), dtype=torch.float32, device=dev)
    ll_obs_3d = torch.empty((S_b, 3), dtype=torch.float32, device=dev) if return_per_peak else None
    unmatched_3d = torch.empty((S_b, 3), dtype=torch.float32, device=dev) if return_per_peak else None
    smooth_log_m_3d = torch.empty((S_b, 3), dtype=torch.float32, device=dev) if return_per_peak else None
    pp_ll_3d = torch.empty((Q_peaks, 3), dtype=torch.float32, device=dev) if return_per_peak else None
    pp_exp_3d = torch.empty((Q_peaks, 3), dtype=torch.float32, device=dev) if return_per_peak else None
    pp_llr_3d = torch.empty((Q_peaks, 3), dtype=torch.float32, device=dev) if return_per_peak else None
    pp_post_attr_3d = (
        torch.empty((Q_peaks, 3, N_POST_ATTR), dtype=torch.float32, device=dev) if export_post_attr else None
    )
    pp_matched_out: torch.Tensor | None = None

    for d_i, d_id in enumerate(TTA_DOMAIN_IDS):
        dom_t = torch.full((S_b,), int(d_id), dtype=true_dom.dtype, device=dev)
        with torch.autocast(dev.type, enabled=False):
            ce_eff, live, log_pi, has_ce = model.obs.calibrate_ce(indexed["ce"], indexed["precursor_mz"], dom_t.long())
            log_pi = model.apply_stepped_weights(
                ce_eff, live, log_pi, has_ce, indexed["precursor_mz"], indexed["adduct_id"]
            )
            ce_eff, log_pi, _ = model.apply_latent_ce(
                ce_eff,
                log_pi,
                has_ce,
                dom_t.long(),
                full["peak_mz"],
                w_safe,
                peak_keep,
                batch["peak_spec"],
                full["spec_pmz"],
                full["spec_charge"],
                batch["spec_valid"],
                ce_true=None,
                presorted=True,
            )
            gamma_e, beta_e = model.energy_cond(ce_eff, has_ce)
        K_e = ce_eff.shape[1]
        per_k = [energy_fn(h_in, gamma_e[:, k], beta_e[:, k], pair_spec_l) for k in range(K_e)]
        if fg_pair_bias is not None:
            per_k = [ck + fg_pair_bias for ck in per_k]
        with torch.autocast(dev.type, enabled=False):
            capped_all = per_k[0] if K_e == 1 else torch.cat(per_k, dim=-1)
            pooled = segment_lse_2d(capped_all, pair_row_l, R_rows, presorted=True, all_finite=True)
            rl_k = pooled.view(R_rows, K_e, n_items).permute(1, 0, 2)
        t_out = model.noise_logits(
            indexed,
            cond_base,
            ce_eff=ce_eff,
            live=live,
            has_ce=has_ce,
            peak_valid=peak_keep if denoise_on else None,
        )
        with torch.autocast(dev.type, enabled=False):
            trans_d = model.obs.transmission(full["row_mass"], full["spec_pmz"], full["row_spec"], dom_t, presorted=True)
            log_p_det, item_valid = model.combine_energies_and_observe(
                rl_k,
                iv_m,
                full["row_mass"],
                full["spec_pmz"],
                full["row_spec"],
                dom_t,
                live,
                log_pi,
                f_obs,
                presorted=True,
                is_count=is_count,
                spec_bpi=spec_bpi,
                trans=trans_d,
            )
            if dev.type == "cuda":
                edge_out, _edge_z, peak_u, *_ = _edge_op(
                    log_p_det.contiguous(),
                    t_out.contiguous(),
                    iv_m,
                    rs_c,
                    ps_c,
                    ws_c,
                    true_dom_c,  # ALWAYS fixed true measurement domain!
                    mode_c,
                    lr_c,
                    ep,
                    ei,
                    dm,
                    emz,
                    off_c,
                    lsp_c,
                    lsa_c,
                    sv_c,
                    None,
                    True,
                    False,
                    False,
                )
                spec_ll = edge_out[:, 0]
            else:
                assert cpu_fields is not None
                lik = mixture_likelihood(
                    full | cpu_fields | {"peak_w": w_safe},
                    log_p_det,
                    t_out,
                    off_c,
                    lsp_c,
                    lsa_c,
                    per_peak=True,
                    peak_signal=need_pp,
                )
                spec_ll = lik["spec_ll"]
                peak_u = lik.get("peak_signal", None)
            if need_pp:
                assert peak_u is not None
                ps_long = full["peak_spec"].long()
                peak_signal = peak_u.float() + torch.nn.functional.logsigmoid(-t_out.float())
                peak_noise = torch.nn.functional.logsigmoid(t_out.float()) - lr_c[ps_long]
                peak_ll_d = torch.logaddexp(peak_signal, peak_noise)
                if return_per_peak:
                    assert pp_ll_3d is not None and pp_exp_3d is not None and pp_llr_3d is not None
                    pp_ll_3d[:, d_i] = peak_ll_d
                    pp_exp_3d[:, d_i] = torch.sigmoid(peak_signal - peak_noise)
                    pp_llr_3d[:, d_i] = (peak_signal - peak_noise).clamp(-15.0, 25.0)
                    if pp_matched_out is None:
                        pp_matched_out = torch.isfinite(peak_u)
                if export_post_attr:
                    assert pp_post_attr_3d is not None
                    pp_post_attr_3d[:, d_i, :] = compute_peak_posterior_attribution(
                        log_p_det,
                        iv_m,
                        ep,
                        ei,
                        dm,
                        emz,
                        n_edges,
                        rs_c,
                        pair_row_l,
                        indexed["pair_frag"],
                        indexed["frag_cuts"],
                        ps_c,
                        w_safe,
                        peak_ll_d,
                        peak_noise,
                        lr_c,
                        true_dom_c,
                        mode_c,
                        off_c,
                        lsp_c,
                        lsa_c,
                    )
            smooth_log_m, unmatched_mass = model.censored_absence_score(
                log_p_det,
                item_valid,
                ei,
                n_edges,
                full["row_spec"],
                full["spec_valid"],
                presorted=True,
                e_peak=ep if denoise_on else None,
                peak_keep=peak_keep if denoise_on else None,
            )
            bilat_3d[:, d_i] = (spec_ll + abs_w * smooth_log_m).float()
            if return_per_peak:
                assert ll_obs_3d is not None and unmatched_3d is not None and smooth_log_m_3d is not None
                ll_obs_3d[:, d_i] = spec_ll.float()
                unmatched_3d[:, d_i] = unmatched_mass.float()
                smooth_log_m_3d[:, d_i] = smooth_log_m.float()

    res: dict[str, Any] = {
        "bilat_3d": bilat_3d,
        "edge_overflow": 0,
        "hit_overflow": 0,
    }
    if return_per_peak:
        res["peak_ll_3d"] = pp_ll_3d
        res["peak_exp_3d"] = pp_exp_3d
        res["peak_llr_3d"] = pp_llr_3d
        res["peak_w_safe"] = w_safe
        res["peak_matched"] = pp_matched_out
        res["ll_obs_3d"] = ll_obs_3d
        res["unmatched_3d"] = unmatched_3d
        res["smooth_log_m_3d"] = smooth_log_m_3d
    if export_post_attr and pp_post_attr_3d is not None:
        res["peak_post_attr_3d"] = pp_post_attr_3d
    if return_frag_tokens and mol_frag_tokens is not None:
        res["mol_frag_tokens"] = mol_frag_tokens
    return res


def _default_amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    try:
        if torch.cuda.is_bf16_supported(including_emulation=False):
            return torch.bfloat16
    except TypeError:
        try:
            major, _ = torch.cuda.get_device_capability(device)
            if major >= 8:
                return torch.bfloat16
        except Exception:
            pass
    except Exception:
        pass
    return torch.float16


def score_bags_forward_v5(
    model: ForwardPhysicsV5,
    adduct_vocab: tuple[str, ...],
    mol_store: MolStore,
    cand_mol_idx: np.ndarray,
    cand_q_idx: np.ndarray,
    query_scans: Sequence[Sequence[ServeScanRecord]],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    pair_budget: int | None = None,
    max_inst_per_batch: int | None = None,
    max_peaks: int = 128,
    workers: int = 1,
    return_per_peak: bool = False,
    return_frag_tokens: bool = False,
    export_post_attr: bool = False,
    use_domain_em: bool = False,
    domain_em_top_k: int = 32,
    domain_em_beta: float = 4.0,
    domain_em_prior_alpha: float = 0.5,
    fixed_domain_posterior: Mapping[int, Sequence[float]] | None = None,
    cand_adducts: Sequence[str | None] | None = None,
    use_compile: bool | None = None,
    min_shape: RaggedShape | None = None,
    shape_headroom: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Score candidates with exact native ``ForwardPhysicsV5`` bag-joint ``ll_sum``.

    When ``use_domain_em=True``, runs the winning trunk-once 3-domain ``b_dom_unif`` EM
    (uniform prior over ``{timstof, qtof, orbitrap}``, fixed true measurement domain,
    query-shared posterior estimated on top-``domain_em_top_k`` candidates and applied to all
    candidates in the bag, including ``return_per_peak=True`` in the same single pass).
    """
    t0 = time.monotonic()
    n_cands = len(cand_mol_idx)
    ll_sum = np.full(n_cands, np.nan, dtype=np.float64)
    eff_amp = amp_dtype if amp_dtype is not None else _default_amp_dtype(device)
    if pair_budget is None:
        # T4 SM75 FP16 (15 GiB VRAM) needs tighter batching; SM80+ BF16 >=20 GiB uses 1.5M pairs.
        if eff_amp == torch.float16:
            pair_budget = 192_000
        elif device.type == "cuda":
            try:
                vram_gib = torch.cuda.get_device_properties(device).total_memory / float(1 << 30)
            except Exception:
                vram_gib = 16.0
            pair_budget = 1_536_000 if vram_gib >= 20.0 else 512_000
        else:
            pair_budget = 512_000
    if max_inst_per_batch is None:
        max_inst_per_batch = 1024 if eff_amp == torch.float16 else (4096 if pair_budget >= 1_000_000 else 2048)

    if n_cands == 0:
        empty_f64 = np.full(0, np.nan, dtype=np.float64)
        empty_stats: dict[str, Any] = {
            "wall_s": 0.0,
            "n_cands": 0,
            "n_scored": 0,
            "n_inst": 0,
            "n_batches": 0,
            "fp32_fallbacks": 0,
            "n_bisections": 0,
            "pair_budget": int(pair_budget),
            "max_inst_per_batch": int(max_inst_per_batch),
            "ll_fwd_max": empty_f64.copy(),
            "ll_fwd_mh_mean": empty_f64.copy(),
            "ll_fwd_nonmh_mean": empty_f64.copy(),
        }
        if return_frag_tokens:
            empty_ft = np.zeros((0, FRAG_TOKEN_SLOTS, FRAG_TOKEN_DIM), dtype=np.float16)
            empty_stats["cand_frag_tokens"] = empty_ft
            empty_stats["per_peak"] = {"cand_frag_tokens": empty_ft}
        if export_post_attr:
            empty_stats["post_attr_channels"] = POST_ATTR_CHANNELS
            empty_stats["post_attr_per_bag"] = [
                np.zeros((0, 0, N_POST_ATTR), dtype=np.float16) for _ in query_scans
            ]
        return ll_sum, empty_stats

    flat_scans: list[ServeScanRecord] = []
    q_scan_ranges: list[tuple[int, int]] = []
    q_kept_scans: list[list[ServeScanRecord]] = []
    for scans in query_scans:
        a = len(flat_scans)
        valid_adduct_scans = [s for s in scans if try_normalize_adduct_alias(s.adduct) is not None]
        kept_scans = valid_adduct_scans if valid_adduct_scans else list(scans)
        q_kept_scans.append(kept_scans)
        flat_scans.extend(kept_scans)
        q_scan_ranges.append((a, len(flat_scans)))

    # T217: Deduplicated synthetic scan copies for alt-precursor-hypothesis candidates with hyp_adduct.
    alt_q_ad_ranges: dict[tuple[int, str], tuple[int, int]] = {}
    cand_alt_adduct: list[str | None] | None = None
    if cand_adducts is not None and len(cand_adducts) == n_cands:
        adduct_set = set(adduct_vocab)
        cand_alt_adduct = [None] * n_cands
        for ci, raw_ad in enumerate(cand_adducts):
            if not raw_ad:
                continue
            norm_ad = try_normalize_adduct_alias(str(raw_ad))
            if norm_ad is None or norm_ad not in adduct_set:
                continue
            qi = int(cand_q_idx[ci])
            kept_q = q_kept_scans[qi]
            if not kept_q:
                continue
            if all(normalize_adduct_alias(s.adduct) == norm_ad for s in kept_q):
                continue
            cand_alt_adduct[ci] = norm_ad
            key_qa = (qi, norm_ad)
            if key_qa not in alt_q_ad_ranges:
                a_alt = len(flat_scans)
                for s in kept_q:
                    flat_scans.append(
                        ServeScanRecord(
                            mz=s.mz,
                            intensity=s.intensity,
                            precursor_mz=s.precursor_mz,
                            adduct=norm_ad,
                            ce=s.ce,
                            domain=s.domain,
                            base_peak_intensity=s.base_peak_intensity,
                        )
                    )
                alt_q_ad_ranges[key_qa] = (a_alt, len(flat_scans))

    packed_sp, scan_kept = _pack_scan_records(flat_scans, adduct_vocab, max_peaks=max_peaks)
    flat_bpi = np.fromiter(
        (_sanitize_bpi(s.base_peak_intensity) for s in flat_scans),
        dtype=np.float64,
        count=len(flat_scans),
    )
    use_count_noise = bool(model.cfg.use_count_noise)
    q_valid_sids: list[np.ndarray] = []
    for a, b in q_scan_ranges:
        if b > a:
            sids = np.arange(a, b, dtype=np.int64)
            q_valid_sids.append(sids[scan_kept[a:b]])
        else:
            q_valid_sids.append(np.empty(0, dtype=np.int64))
    alt_valid_sids: dict[tuple[int, str], np.ndarray] = {}
    for key_qa, (a_alt, b_alt) in alt_q_ad_ranges.items():
        if b_alt > a_alt:
            sids_alt = np.arange(a_alt, b_alt, dtype=np.int64)
            sids_alt = sids_alt[scan_kept[a_alt:b_alt]]
            if len(sids_alt) == len(q_valid_sids[key_qa[0]]):
                alt_valid_sids[key_qa] = sids_alt

    mol_ok = np.asarray(mol_store.status)[cand_mol_idx] != 2
    cand_n_scans = np.fromiter((len(q_valid_sids[int(q)]) for q in cand_q_idx), dtype=np.int64, count=n_cands)
    valid_cands = np.flatnonzero(mol_ok & (cand_n_scans > 0))
    if len(valid_cands) == 0:
        nan_c = np.full(n_cands, np.nan, dtype=np.float64)
        inv_stats: dict[str, Any] = {
            "wall_s": round(time.monotonic() - t0, 3),
            "n_cands": n_cands,
            "n_scored": 0,
            "n_inst": 0,
            "n_batches": 0,
            "fp32_fallbacks": 0,
            "n_bisections": 0,
            "pair_budget": int(pair_budget),
            "max_inst_per_batch": int(max_inst_per_batch),
            "ll_fwd_max": nan_c.copy(),
            "ll_fwd_mh_mean": nan_c.copy(),
            "ll_fwd_nonmh_mean": nan_c.copy(),
        }
        if return_frag_tokens:
            z_ft = np.zeros((n_cands, FRAG_TOKEN_SLOTS, FRAG_TOKEN_DIM), dtype=np.float16)
            inv_stats["cand_frag_tokens"] = z_ft
            inv_stats["per_peak"] = {"cand_frag_tokens": z_ft}
        if export_post_attr:
            inv_stats["post_attr_channels"] = POST_ATTR_CHANNELS
            q_counts = np.bincount(cand_q_idx, minlength=len(query_scans))
            inv_stats["post_attr_per_bag"] = [
                np.zeros(
                    (
                        int(q_counts[qi]),
                        int(sum(int(packed_sp.off[sid + 1] - packed_sp.off[sid]) for sid in q_valid_sids[qi].tolist())),
                        N_POST_ATTR,
                    ),
                    dtype=np.float16,
                )
                for qi in range(len(query_scans))
            ]
        return ll_sum, inv_stats

    # Cross-query molecule dedup: sort valid_cands by mol_idx so `first_unique` deduplicates shared molecules per batch.
    valid_cands_ordered = valid_cands[np.argsort(cand_mol_idx[valid_cands], kind="stable")]
    tot_inst = int(cand_n_scans[valid_cands_ordered].sum())
    inst_cand = np.empty(tot_inst, dtype=np.int64)
    inst_mol = np.empty(tot_inst, dtype=np.int64)
    inst_spec = np.empty(tot_inst, dtype=np.int64)
    inst_q = np.empty(tot_inst, dtype=np.int64)
    inst_spos = np.empty(tot_inst, dtype=np.int64)
    pos = 0
    for ci in valid_cands_ordered.tolist():
        qi = int(cand_q_idx[ci])
        alt_ad = cand_alt_adduct[ci] if cand_alt_adduct is not None else None
        sids = alt_valid_sids.get((qi, alt_ad), q_valid_sids[qi]) if alt_ad is not None else q_valid_sids[qi]
        ln = len(sids)
        inst_cand[pos : pos + ln] = ci
        inst_mol[pos : pos + ln] = int(cand_mol_idx[ci])
        inst_spec[pos : pos + ln] = sids
        inst_q[pos : pos + ln] = qi
        inst_spos[pos : pos + ln] = np.arange(ln, dtype=np.int64)
        pos += ln

    atom_off = np.asarray(mol_store.atom_off)
    bond_off = np.asarray(mol_store.bond_off)
    formula_off = np.asarray(mol_store.formula_off)
    frag_off = np.asarray(mol_store.frag_off)
    sp_off = np.asarray(packed_sp.off)
    uniq_valid_mols = np.unique(inst_mol)
    if getattr(mol_store, "has_overlay", False):
        if len(uniq_valid_mols):
            mol_store.precompute_rows(uniq_valid_mols, threads=max(1, int(workers)))
        inst_pairs = mol_store.group_sizes("frag_off", inst_mol).astype(np.int64)
    else:
        inst_pairs = (frag_off[inst_mol + 1] - frag_off[inst_mol]).astype(np.int64)

    chunks: list[tuple[int, int]] = []
    cur_start = 0
    cur_pairs = 0
    for idx in range(tot_inst):
        p = int(inst_pairs[idx])
        if idx > cur_start and (cur_pairs + p > pair_budget or (idx - cur_start) >= max_inst_per_batch):
            chunks.append((cur_start, idx))
            cur_start = idx
            cur_pairs = p
        else:
            cur_pairs += p
    if cur_start < tot_inst:
        chunks.append((cur_start, tot_inst))

    max_tok_all = int((atom_off[uniq_valid_mols + 1] - atom_off[uniq_valid_mols] + 1).max()) if len(uniq_valid_mols) else 1
    row_len = max(64, 256 if len(uniq_valid_mols) >= 32 else 64, ((max_tok_all + 63) // 64) * 64)
    chunk_len = 128 if len(uniq_valid_mols) >= 32 else 32
    if min_shape is not None:
        row_len = max(row_len, int(min_shape.row_len))
        chunk_len = max(chunk_len, int(min_shape.chunk_len))
    plans = [
        _plan_ragged_chunk(
            atom_off, bond_off, formula_off, frag_off, sp_off, inst_mol, inst_spec, a, b,
            row_len=row_len, chunk_len=chunk_len, ms=mol_store,
        )
        for a, b in chunks
    ]

    use_iso = bool(model.cfg.use_isotope_envelope)
    pin_mem = device.type == "cuda"
    shape = _static_shape_for_plans(
        plans,
        use_isotope_envelope=use_iso,
        n_items=model.n_items,
        snap=pin_mem,
        min_shape=min_shape,
        headroom=shape_headroom,
    )
    layout, nbytes = shape.layout()
    eff_hits = size_class(32 if use_iso else 4, SIZE_BITS["hits"])
    use_amp = (device.type == "cuda") and (eff_amp is not None)
    gather_threads = max(1, int(workers))

    n_bufs = 2 if (pin_mem and len(plans) > 1) else 1
    host_bufs_t: list[torch.Tensor] = []
    host_bufs_np: list[np.ndarray] = []
    for _ in range(n_bufs):
        if pin_mem:
            bt = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            host_bufs_t.append(bt)
            host_bufs_np.append(bt.numpy())
        else:
            bn = np.empty(nbytes, dtype=np.uint8)
            host_bufs_np.append(bn)
            host_bufs_t.append(torch.from_numpy(bn))

    buf_dev = torch.empty(nbytes, dtype=torch.uint8, device=device) if pin_mem else None
    s_bpi_host = torch.zeros(shape.uspectra, dtype=torch.float64, pin_memory=pin_mem) if use_count_noise else None
    s_bpi_dev = torch.zeros(shape.uspectra, dtype=torch.float64, device=device) if (use_count_noise and pin_mem) else None
    spec_bpi_zero = torch.zeros(shape.spectra, dtype=torch.float64, device=device) if use_count_noise else None
    inst_bilat = np.empty(tot_inst, dtype=np.float64)
    inst_bilat_3d: np.ndarray | None = np.empty((tot_inst, 3), dtype=np.float32) if use_domain_em else None
    inst_ll_obs: np.ndarray | None = np.empty(tot_inst, dtype=np.float64) if return_per_peak else None
    inst_unmatched: np.ndarray | None = np.empty(tot_inst, dtype=np.float64) if return_per_peak else None
    inst_smooth_log_m: np.ndarray | None = np.empty(tot_inst, dtype=np.float64) if return_per_peak else None
    inst_ll_obs_3d: np.ndarray | None = (
        np.empty((tot_inst, 3), dtype=np.float32) if (return_per_peak and use_domain_em) else None
    )
    inst_unmatched_3d: np.ndarray | None = (
        np.empty((tot_inst, 3), dtype=np.float32) if (return_per_peak and use_domain_em) else None
    )
    inst_smooth_log_m_3d: np.ndarray | None = (
        np.empty((tot_inst, 3), dtype=np.float32) if (return_per_peak and use_domain_em) else None
    )
    inst_pk_off: np.ndarray | None = None
    pp_ll: np.ndarray | None = None
    pp_exp: np.ndarray | None = None
    pp_llr: np.ndarray | None = None
    pp_wsafe: np.ndarray | None = None
    pp_matched: np.ndarray | None = None
    pp_ll_3d: np.ndarray | None = None
    pp_exp_3d: np.ndarray | None = None
    pp_llr_3d: np.ndarray | None = None
    pp_post_attr: np.ndarray | None = None
    pp_post_attr_3d: np.ndarray | None = None
    if return_per_peak or export_post_attr:
        inst_pk_len = (sp_off[inst_spec + 1] - sp_off[inst_spec]).astype(np.int64)
        inst_pk_off = np.concatenate(([0], np.cumsum(inst_pk_len))).astype(np.int64)
        tot_pk = int(inst_pk_off[-1])
        if return_per_peak:
            if use_domain_em:
                pp_ll_3d = np.empty((tot_pk, 3), dtype=np.float32)
                pp_exp_3d = np.empty((tot_pk, 3), dtype=np.float32)
                pp_llr_3d = np.empty((tot_pk, 3), dtype=np.float32)
            else:
                pp_ll = np.empty(tot_pk, dtype=np.float32)
                pp_exp = np.empty(tot_pk, dtype=np.float32)
                pp_llr = np.empty(tot_pk, dtype=np.float32)
            pp_wsafe = np.empty(tot_pk, dtype=np.float32)
            pp_matched = np.empty(tot_pk, dtype=np.bool_)
        if export_post_attr:
            if use_domain_em:
                pp_post_attr_3d = np.empty((tot_pk, 3, N_POST_ATTR), dtype=np.float32)
            else:
                pp_post_attr = np.empty((tot_pk, N_POST_ATTR), dtype=np.float16)

    cand_frag_tokens: np.ndarray | None = (
        np.zeros((n_cands, FRAG_TOKEN_SLOTS, FRAG_TOKEN_DIM), dtype=np.float16)
        if return_frag_tokens
        else None
    )
    elem_masses_dev: torch.Tensor | None = (
        torch.as_tensor(ELEMENT_MASSES, device=device, dtype=torch.float32)
        if (return_frag_tokens and not use_domain_em)
        else None
    )

    # Compile trunk & energy step ONCE per model (cached across calls!) on SM80+ CUDA when beneficial
    trunk_fn: Any = None
    energy_fn: Any = None
    if use_domain_em:
        do_compile = use_compile
        if do_compile is None:
            do_compile = bool(device.type == "cuda" and eff_amp == torch.bfloat16 and len(plans) >= 2)
        if do_compile and device.type == "cuda":
            cache_key = (str(device), eff_amp, bool(return_frag_tokens))
            compiled_cache = getattr(model, "_serve_compiled_3dom", None)
            if compiled_cache is None:
                compiled_cache = {}
                setattr(model, "_serve_compiled_3dom", compiled_cache)
            cached_pair = compiled_cache.get(cache_key)
            if cached_pair is None:
                from casmi.cuda_graph import compiled as cg_compiled

                trunk_mod = _ServeTrunkMod(model, return_frag_tokens=return_frag_tokens).to(device).eval()
                energy_mod = _ServeEnergyMod(model).eval()
                cached_pair = (
                    cg_compiled(trunk_mod, variants=16, dynamic=False),
                    cg_compiled(energy_mod, variants=16, dynamic=False),
                )
                compiled_cache[cache_key] = cached_pair
            trunk_fn, energy_fn = cached_pair
        else:
            trunk_fn = _ServeTrunkMod(model, return_frag_tokens=return_frag_tokens).to(device).eval()
            energy_fn = _ServeEnergyMod(model).eval()
    edge_ov_tot = 0
    hit_ov_tot = 0
    fp32_fallbacks = 0
    n_bisections = 0

    def _extract_pp(
        out_dict: dict[str, torch.Tensor], n_pk: int, n_b: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p_ll = out_dict["peak_ll"][:n_pk].float().cpu().numpy()
        p_ex = out_dict["peak_explained"][:n_pk].float().cpu().numpy()
        p_llr = (out_dict["peak_signal"][:n_pk].float() - out_dict["peak_noise"][:n_pk].float()).clamp(-15.0, 25.0).cpu().numpy()
        p_ws = out_dict["peak_w_safe"][:n_pk].float().cpu().numpy()
        p_mt = out_dict["peak_matched"][:n_pk].bool().cpu().numpy()
        i_obs = out_dict["spec_ll"][:n_b].float().cpu().numpy().astype(np.float64)
        i_unm = out_dict["unmatched_mass"][:n_b].float().cpu().numpy().astype(np.float64)
        i_slm = out_dict["smooth_log_m"][:n_b].float().cpu().numpy().astype(np.float64)
        return p_ll, p_ex, p_llr, p_ws, p_mt, i_obs, i_unm, i_slm

    def _extract_pp_3d(
        out_dict: dict[str, torch.Tensor], n_pk: int, n_b: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            out_dict["peak_ll_3d"][:n_pk].float().cpu().numpy(),
            out_dict["peak_exp_3d"][:n_pk].float().cpu().numpy(),
            out_dict["peak_llr_3d"][:n_pk].float().cpu().numpy(),
            out_dict["peak_w_safe"][:n_pk].float().cpu().numpy(),
            out_dict["peak_matched"][:n_pk].bool().cpu().numpy(),
            out_dict["ll_obs_3d"][:n_b].float().cpu().numpy(),
            out_dict["unmatched_3d"][:n_b].float().cpu().numpy(),
            out_dict["smooth_log_m_3d"][:n_b].float().cpu().numpy(),
        )

    def _extract_post_attr_single(
        out_dict: dict[str, torch.Tensor],
        cur_batch: dict[str, torch.Tensor],
        cur_matching: dict[str, torch.Tensor],
        n_pk: int,
    ) -> np.ndarray:
        full_pa = cur_batch | cur_matching
        pa_t = compute_peak_posterior_attribution(
            out_dict["post_log_p"],
            out_dict["post_iv"],
            out_dict["post_ep"],
            out_dict["post_ei"],
            out_dict["post_dm"],
            out_dict["post_emz"],
            out_dict["edges"],
            full_pa["row_spec"],
            cur_batch["pair_row"],
            cur_batch["pair_frag"],
            cur_batch["frag_cuts"],
            full_pa["peak_spec"],
            out_dict["peak_w_safe"],
            out_dict["peak_ll"],
            out_dict["peak_noise"],
            full_pa["log_range"],
            full_pa["domain_id"],
            full_pa["mode"],
            model.obs.offset_ppm,
            model.obs.log_sigma_ppm,
            model.obs.log_sigma_abs,
        )
        return pa_t[:n_pk].to(torch.float16).cpu().numpy()

    def _run_plan_on_device(
        cur_plan: _PlannedChunk,
        cur_shape: RaggedShape,
        dev_t: torch.Tensor,
        bpi_host: torch.Tensor | None,
        bpi_dev: torch.Tensor | None,
        bpi_zero: torch.Tensor | None,
    ) -> tuple[np.ndarray, int, int, int, tuple[np.ndarray, ...] | None, np.ndarray | None, np.ndarray | None]:
        raw = cur_shape.views(dev_t)
        batch, matching = _expand_with_peak_features(raw, cur_shape)
        if use_count_noise:
            assert bpi_host is not None and bpi_zero is not None
            ns = len(cur_plan.specs)
            bpi_host.zero_()
            if ns > 0:
                bpi_host[:ns].copy_(torch.from_numpy(flat_bpi[cur_plan.specs]))
            if bpi_dev is not None:
                bpi_dev.copy_(bpi_host, non_blocking=True)
                s_bpi_use = bpi_dev
            else:
                s_bpi_use = bpi_host.to(device)
            batch["spec_bpi"] = torch.where(
                batch["spec_valid"],
                s_bpi_use[matching["inst_spec"].long()],
                bpi_zero,
            )

        edges_cap = cur_shape.edges
        hits_cap = eff_hits
        n_b = cur_plan.b - cur_plan.a
        nm_plan = len(cur_plan.mols)
        vals: np.ndarray | None = None
        pp_vals: tuple[np.ndarray, ...] | None = None
        mol_ft_np: np.ndarray | None = None
        pa_np: np.ndarray | None = None
        e_ov = 0
        h_ov = 0
        out: dict[str, torch.Tensor] | None = None
        max_retries = 6
        for _retry in range(max_retries):
            out = None
            is_last_retry = (_retry == max_retries - 1)
            if use_domain_em:
                if use_amp:
                    with torch.autocast("cuda", dtype=eff_amp):
                        out = _forward_matched_3dom(
                            model, trunk_fn, energy_fn, batch, matching,
                            edges=edges_cap, hits=hits_cap, return_per_peak=return_per_peak,
                            return_frag_tokens=return_frag_tokens,
                            export_post_attr=export_post_attr,
                            allow_overflow=is_last_retry,
                        )
                else:
                    out = _forward_matched_3dom(
                        model, trunk_fn, energy_fn, batch, matching,
                        edges=edges_cap, hits=hits_cap, return_per_peak=return_per_peak,
                        return_frag_tokens=return_frag_tokens,
                        export_post_attr=export_post_attr,
                        allow_overflow=is_last_retry,
                    )
                e_ov = int(out["edge_overflow"])
                h_ov = int(out["hit_overflow"])
                if e_ov == 0 and h_ov == 0:
                    vals = out["bilat_3d"][:n_b].float().cpu().numpy()
                    if return_per_peak:
                        pp_vals = _extract_pp_3d(out, cur_plan.peaks, n_b)
                    if export_post_attr and "peak_post_attr_3d" in out:
                        pa_np = out["peak_post_attr_3d"][: cur_plan.peaks].float().cpu().numpy()
                    if return_frag_tokens and "mol_frag_tokens" in out:
                        mol_ft_np = out["mol_frag_tokens"][:nm_plan].cpu().numpy()
                    break
            else:
                fm_kwargs: dict[str, Any] = {"edges": edges_cap, "hits": hits_cap, "presorted": True}
                if return_per_peak:
                    fm_kwargs["return_per_peak"] = True
                if export_post_attr:
                    fm_kwargs["return_post_attr_state"] = True
                if use_amp:
                    with torch.autocast("cuda", dtype=eff_amp):
                        out = model.forward_matched(batch, matching, **fm_kwargs)
                else:
                    out = model.forward_matched(batch, matching, **fm_kwargs)
                e_ov = int(out["edge_overflow"].item())
                h_ov = int(out["hit_overflow"].item())
                if e_ov == 0 and h_ov == 0:
                    vals = out["bilateral_ll"][:n_b].float().cpu().numpy().astype(np.float64)
                    if return_per_peak:
                        pp_vals = _extract_pp(out, cur_plan.peaks, n_b)
                    if export_post_attr:
                        pa_np = _extract_post_attr_single(out, batch, matching, cur_plan.peaks)
                    break
            if e_ov > 0:
                edges_cap = size_class(edges_cap * 2, SIZE_BITS["edges"])
            if h_ov > 0:
                hits_cap = size_class(hits_cap * 2, SIZE_BITS["hits"])
        if vals is None:
            assert out is not None
            if use_domain_em:
                vals = out["bilat_3d"][:n_b].float().cpu().numpy()
                if return_per_peak:
                    pp_vals = _extract_pp_3d(out, cur_plan.peaks, n_b)
                if export_post_attr and "peak_post_attr_3d" in out:
                    pa_np = out["peak_post_attr_3d"][: cur_plan.peaks].float().cpu().numpy()
                if return_frag_tokens and "mol_frag_tokens" in out:
                    mol_ft_np = out["mol_frag_tokens"][:nm_plan].cpu().numpy()
            else:
                vals = out["bilateral_ll"][:n_b].float().cpu().numpy().astype(np.float64)
                if return_per_peak:
                    pp_vals = _extract_pp(out, cur_plan.peaks, n_b)
                if export_post_attr:
                    pa_np = _extract_post_attr_single(out, batch, matching, cur_plan.peaks)
        local_fp32 = 0
        if not np.isfinite(vals).all() and use_amp:
            # Release FP16 activations before retrying in FP32 to avoid peak VRAM doubling on T4.
            del out
            if device.type == "cuda":
                torch.cuda.empty_cache()
            local_fp32 = 1
            if use_domain_em:
                out = _forward_matched_3dom(
                    model,
                    _ServeTrunkMod(model, return_frag_tokens=return_frag_tokens).to(device).eval(),
                    _ServeEnergyMod(model).eval(),
                    batch,
                    matching,
                    edges=edges_cap,
                    hits=hits_cap,
                    return_per_peak=return_per_peak,
                    return_frag_tokens=return_frag_tokens,
                    export_post_attr=export_post_attr,
                    allow_overflow=True,
                )
                vals = out["bilat_3d"][:n_b].float().cpu().numpy()
                if return_per_peak:
                    pp_vals = _extract_pp_3d(out, cur_plan.peaks, n_b)
                if export_post_attr and "peak_post_attr_3d" in out:
                    pa_np = out["peak_post_attr_3d"][: cur_plan.peaks].float().cpu().numpy()
                if return_frag_tokens and "mol_frag_tokens" in out:
                    mol_ft_np = out["mol_frag_tokens"][:nm_plan].cpu().numpy()
            else:
                fm_kwargs_fp32: dict[str, Any] = {"edges": edges_cap, "hits": hits_cap, "presorted": True}
                if return_per_peak:
                    fm_kwargs_fp32["return_per_peak"] = True
                if export_post_attr:
                    fm_kwargs_fp32["return_post_attr_state"] = True
                out = model.forward_matched(batch, matching, **fm_kwargs_fp32)
                vals = out["bilateral_ll"][:n_b].float().cpu().numpy().astype(np.float64)
                if return_per_peak:
                    pp_vals = _extract_pp(out, cur_plan.peaks, n_b)
                if export_post_attr:
                    pa_np = _extract_post_attr_single(out, batch, matching, cur_plan.peaks)
        if not np.isfinite(vals).all():
            raise RuntimeError("ForwardPhysicsV5 produced nonfinite bilateral_ll values")
        if return_frag_tokens and mol_ft_np is None:
            indexed_ft = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
            frag_s, glob_s, local_fg_s = model.fragment_states_with_fg(indexed_ft)
            fg_slot_bias_s = model.local_fg_item_bias(local_fg_s)
            proj_s = model.frag_proj(frag_s)
            if model.cfg.frag_layers:
                proj_s = model.fragment_context(proj_s, indexed_ft, glob_s)
            mol_ft_t = extract_basis_invariant_frag_tokens(
                model, proj_s, indexed_ft, elem_masses_dev, fg_slot_bias=fg_slot_bias_s
            )
            mol_ft_np = mol_ft_t[:nm_plan].cpu().numpy()
        return vals, e_ov, h_ov, local_fp32, pp_vals, mol_ft_np, pa_np

    def _store_post_attr(a: int, b: int, pa_np: np.ndarray | None) -> None:
        if not export_post_attr or pa_np is None:
            return
        assert inst_pk_off is not None
        pa, pb = int(inst_pk_off[a]), int(inst_pk_off[b])
        if use_domain_em:
            assert pp_post_attr_3d is not None
            pp_post_attr_3d[pa:pb] = pa_np
        else:
            assert pp_post_attr is not None
            pp_post_attr[pa:pb] = pa_np

    def _store_frag_tokens(cur_plan: _PlannedChunk, mol_ft_np: np.ndarray | None) -> None:
        if not return_frag_tokens or cand_frag_tokens is None or mol_ft_np is None:
            return
        c_slice = inst_cand[cur_plan.a : cur_plan.b]
        if len(c_slice) == 0:
            return
        first_m = np.empty(len(c_slice), dtype=np.bool_)
        first_m[0] = True
        first_m[1:] = c_slice[1:] != c_slice[:-1]
        cand_frag_tokens[c_slice[first_m]] = mol_ft_np[cur_plan.im[first_m]]

    def _store_pp(a: int, b: int, pp_vals: tuple[np.ndarray, ...] | None) -> None:
        if not return_per_peak or pp_vals is None:
            return
        assert inst_pk_off is not None and pp_wsafe is not None and pp_matched is not None
        pa, pb = int(inst_pk_off[a]), int(inst_pk_off[b])
        p_ll, p_ex, p_llr, p_ws, p_mt, i_obs, i_unm, i_slm = pp_vals
        if use_domain_em:
            assert pp_ll_3d is not None and pp_exp_3d is not None and pp_llr_3d is not None
            assert inst_ll_obs_3d is not None and inst_unmatched_3d is not None and inst_smooth_log_m_3d is not None
            pp_ll_3d[pa:pb] = p_ll
            pp_exp_3d[pa:pb] = p_ex
            pp_llr_3d[pa:pb] = p_llr
            inst_ll_obs_3d[a:b] = i_obs
            inst_unmatched_3d[a:b] = i_unm
            inst_smooth_log_m_3d[a:b] = i_slm
        else:
            assert pp_ll is not None and pp_exp is not None and pp_llr is not None
            assert inst_ll_obs is not None and inst_unmatched is not None and inst_smooth_log_m is not None
            pp_ll[pa:pb] = p_ll
            pp_exp[pa:pb] = p_ex
            pp_llr[pa:pb] = p_llr
            inst_ll_obs[a:b] = i_obs
            inst_unmatched[a:b] = i_unm
            inst_smooth_log_m[a:b] = i_slm
        pp_wsafe[pa:pb] = p_ws
        pp_matched[pa:pb] = p_mt

    def _score_range_bisect(a: int, b: int) -> None:
        nonlocal edge_ov_tot, hit_ov_tot, fp32_fallbacks, n_bisections
        sub_plan = _plan_ragged_chunk(
            atom_off, bond_off, formula_off, frag_off, sp_off, inst_mol, inst_spec, a, b,
            row_len=row_len, chunk_len=chunk_len, ms=mol_store,
        )
        # Tight unsnapped shape minimizes peak VRAM during OOM recovery.
        sub_shape = _static_shape_for_plans(
            [sub_plan], use_isotope_envelope=use_iso, n_items=model.n_items, snap=False
        )
        sub_layout, sub_nbytes = sub_shape.layout()
        sub_host_np = np.empty(sub_nbytes, dtype=np.uint8)
        _fill_ragged_batch_into(sub_host_np, sub_layout, mol_store, packed_sp, sub_plan, gather_threads=gather_threads)
        sub_bpi_host = torch.zeros(sub_shape.uspectra, dtype=torch.float64) if use_count_noise else None
        sub_bpi_zero = torch.zeros(sub_shape.spectra, dtype=torch.float64, device=device) if use_count_noise else None
        try:
            sub_dev_t = torch.from_numpy(sub_host_np).to(device)
            vals, e_ov, h_ov, loc_fp32, pp_vals, mol_ft_np, pa_np = _run_plan_on_device(
                sub_plan, sub_shape, sub_dev_t, sub_bpi_host, None, sub_bpi_zero
            )
            del sub_dev_t
            edge_ov_tot += e_ov
            hit_ov_tot += h_ov
            fp32_fallbacks += loc_fp32
            if use_domain_em:
                assert inst_bilat_3d is not None
                inst_bilat_3d[a:b] = vals
            else:
                inst_bilat[a:b] = vals
            _store_pp(a, b, pp_vals)
            _store_frag_tokens(sub_plan, mol_ft_np)
            _store_post_attr(a, b, pa_np)
        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if (b - a) <= 1:
                raise
            n_bisections += 1
            mid = (a + b) // 2
            _score_range_bisect(a, mid)
            _score_range_bisect(mid, b)

    def _fill_slot(slot: int, plan_idx: int) -> int:
        _fill_ragged_batch_into(
            host_bufs_np[slot], layout, mol_store, packed_sp, plans[plan_idx], gather_threads=gather_threads
        )
        return slot

    use_prefetch = n_bufs == 2
    pool = ThreadPoolExecutor(max_workers=1) if use_prefetch else None
    try:
        next_fut = pool.submit(_fill_slot, 0, 0) if pool is not None else None
        with torch.no_grad():
            for bi, plan in enumerate(plans):
                slot = next_fut.result() if next_fut is not None else _fill_slot(0, bi)
                if buf_dev is not None:
                    buf_dev.copy_(host_bufs_t[slot], non_blocking=True)
                    dev_t = buf_dev
                else:
                    dev_t = host_bufs_t[slot].to(device)

                if pool is not None and (bi + 1) < len(plans):
                    next_fut = pool.submit(_fill_slot, 1 - slot, bi + 1)
                else:
                    next_fut = None

                try:
                    vals, e_ov, h_ov, loc_fp32, pp_vals, mol_ft_np, pa_np = _run_plan_on_device(
                        plan, shape, dev_t, s_bpi_host, s_bpi_dev, spec_bpi_zero
                    )
                    edge_ov_tot += e_ov
                    hit_ov_tot += h_ov
                    fp32_fallbacks += loc_fp32
                    if use_domain_em:
                        assert inst_bilat_3d is not None
                        inst_bilat_3d[plan.a : plan.b] = vals
                    else:
                        inst_bilat[plan.a : plan.b] = vals
                    _store_pp(plan.a, plan.b, pp_vals)
                    _store_frag_tokens(plan, mol_ft_np)
                    _store_post_attr(plan.a, plan.b, pa_np)
                except torch.cuda.OutOfMemoryError:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    if (plan.b - plan.a) <= 1:
                        raise
                    n_bisections += 1
                    mid = (plan.a + plan.b) // 2
                    _score_range_bisect(plan.a, mid)
                    _score_range_bisect(mid, plan.b)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    domain_posteriors: dict[int, list[float]] | None = None
    ll_nom: np.ndarray | None = None
    if use_domain_em:
        assert inst_bilat_3d is not None
        domain_posteriors = {}
        unif_prior = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        spec_dom_all = np.asarray(packed_sp.domain_id, dtype=np.int64)
        spec_tta_d = np.where(spec_dom_all == 0, 0, np.where(spec_dom_all == 1, 1, 2))
        inst_bilat_nom = inst_bilat_3d[np.arange(tot_inst), spec_tta_d[inst_spec]].astype(np.float64)
        summed_nom = np.bincount(inst_cand, weights=inst_bilat_nom, minlength=n_cands)
        ll_nom = np.full(n_cands, np.nan, dtype=np.float64)
        ll_nom[valid_cands] = summed_nom[valid_cands]
        if return_per_peak or export_post_attr:
            assert inst_pk_off is not None
            alpha_by_q = np.empty((len(query_scans), 3), dtype=np.float32)

        order_q = np.argsort(inst_q, kind="stable")
        q_splits = np.flatnonzero(np.diff(inst_q[order_q])) + 1
        for grp in np.split(order_q, q_splits):
            qi = int(inst_q[grp[0]])
            sids = q_valid_sids[qi]
            S = len(sids)
            if S == 0:
                continue
            c_ids = inst_cand[grp]
            u_cands, inv_c = np.unique(c_ids, return_inverse=True)
            K = len(u_cands)
            sp_idx = inst_spos[grp]
            L_3d = np.zeros((K, S, 3), dtype=np.float64)
            L_3d[inv_c, sp_idx] = inst_bilat_3d[grp]

            alpha_q: np.ndarray | None = None
            if fixed_domain_posterior is not None and qi in fixed_domain_posterior:
                raw_fp = np.asarray(fixed_domain_posterior[qi], dtype=np.float64).reshape(-1)
                if raw_fp.size == 3 and np.all(np.isfinite(raw_fp)) and float(raw_fp.sum()) > 0.0 and np.all(raw_fp >= 0.0):
                    alpha_q = raw_fp / float(raw_fp.sum())
            if alpha_q is None:
                # Select top-K candidates by nominal true-domain score for posterior estimation
                tta_s = spec_tta_d[sids]
                nom_k = np.sum(L_3d[:, np.arange(S), tta_s], axis=1)
                k_est = min(K, max(1, int(domain_em_top_k)))
                if K > k_est:
                    top_idx = np.argpartition(nom_k, -k_est)[-k_est:]
                    L_est = L_3d[top_idx]
                else:
                    L_est = L_3d

                _, alpha_q = infer_query_shared_em(
                    L_est,
                    prior=unif_prior,
                    beta=float(domain_em_beta),
                    prior_alpha=float(domain_em_prior_alpha),
                    n_iters=3,
                    score_mode="expected",
                )
            domain_posteriors[qi] = [round(float(x), 6) for x in alpha_q]
            inst_bilat[grp] = inst_bilat_3d[grp].astype(np.float64) @ alpha_q
            if return_per_peak:
                assert inst_ll_obs is not None and inst_unmatched is not None and inst_smooth_log_m is not None
                assert inst_ll_obs_3d is not None and inst_unmatched_3d is not None and inst_smooth_log_m_3d is not None
                inst_ll_obs[grp] = inst_ll_obs_3d[grp].astype(np.float64) @ alpha_q
                inst_unmatched[grp] = inst_unmatched_3d[grp].astype(np.float64) @ alpha_q
                inst_smooth_log_m[grp] = inst_smooth_log_m_3d[grp].astype(np.float64) @ alpha_q
            if return_per_peak or export_post_attr:
                alpha_by_q[qi] = alpha_q.astype(np.float32)

        if return_per_peak or export_post_attr:
            assert inst_pk_off is not None
            inst_pk_len_arr = np.diff(inst_pk_off)
            pk_alpha = np.repeat(alpha_by_q[inst_q], inst_pk_len_arr, axis=0)
            if return_per_peak:
                assert pp_ll_3d is not None and pp_exp_3d is not None and pp_llr_3d is not None
                np.multiply(pp_ll_3d, pk_alpha, out=pp_ll_3d)
                pp_ll = pp_ll_3d.sum(axis=1, dtype=np.float32)
                pp_ll_3d = None
                np.multiply(pp_exp_3d, pk_alpha, out=pp_exp_3d)
                pp_exp = pp_exp_3d.sum(axis=1, dtype=np.float32)
                pp_exp_3d = None
                np.multiply(pp_llr_3d, pk_alpha, out=pp_llr_3d)
                pp_llr = pp_llr_3d.sum(axis=1, dtype=np.float32)
                pp_llr_3d = None
            if export_post_attr and pp_post_attr_3d is not None:
                mixed_pa = np.einsum("pdc,pd->pc", pp_post_attr_3d, pk_alpha, optimize=True)
                pp_post_attr = np.nan_to_num(mixed_pa, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
                pp_post_attr_3d = None
            del pk_alpha

    summed = np.bincount(inst_cand, weights=inst_bilat, minlength=n_cands)
    ll_sum[valid_cands] = summed[valid_cands]

    # Per-adduct & max forward aggregation (so mixed-adduct bags don't drown out crisp [M+H]+/[M-H]- scans)
    ll_max = np.full(n_cands, -np.inf, dtype=np.float64)
    np.maximum.at(ll_max, inst_cand, inst_bilat)
    ll_max = np.where(np.isfinite(ll_max), ll_max, np.nan)

    spec_is_mh = np.fromiter(
        (normalize_adduct_alias(s.adduct) in ("[M+H]+", "[M-H]-") for s in flat_scans),
        dtype=np.bool_,
        count=len(flat_scans),
    )
    inst_is_mh = spec_is_mh[inst_spec]
    ll_mh_mean = np.full(n_cands, np.nan, dtype=np.float64)
    ll_nonmh_mean = np.full(n_cands, np.nan, dtype=np.float64)
    if np.any(inst_is_mh):
        mh_c = inst_cand[inst_is_mh]
        mh_sum = np.bincount(mh_c, weights=inst_bilat[inst_is_mh], minlength=n_cands)
        mh_cnt = np.bincount(mh_c, minlength=n_cands)
        has_mh = mh_cnt > 0
        ll_mh_mean[has_mh] = mh_sum[has_mh] / mh_cnt[has_mh]
    if np.any(~inst_is_mh):
        nmh_c = inst_cand[~inst_is_mh]
        nmh_sum = np.bincount(nmh_c, weights=inst_bilat[~inst_is_mh], minlength=n_cands)
        nmh_cnt = np.bincount(nmh_c, minlength=n_cands)
        has_nmh = nmh_cnt > 0
        ll_nonmh_mean[has_nmh] = nmh_sum[has_nmh] / nmh_cnt[has_nmh]

    stats_out: dict[str, Any] = {
        "wall_s": round(time.monotonic() - t0, 3),
        "n_cands": int(n_cands),
        "n_scored": int(len(valid_cands)),
        "n_inst": int(tot_inst),
        "n_batches": int(len(plans)),
        "fp32_fallbacks": int(fp32_fallbacks),
        "n_bisections": int(n_bisections),
        "edge_overflow": int(edge_ov_tot),
        "hit_overflow": int(hit_ov_tot),
        "pair_budget": int(pair_budget),
        "max_inst_per_batch": int(max_inst_per_batch),
        "ll_fwd_max": ll_max,
        "ll_fwd_mh_mean": ll_mh_mean,
        "ll_fwd_nonmh_mean": ll_nonmh_mean,
        "use_domain_em": bool(use_domain_em),
        "ragged_shape": shape,
    }
    if domain_posteriors is not None:
        stats_out["domain_posteriors"] = domain_posteriors
    if ll_nom is not None:
        stats_out["ll_fwd_nom"] = ll_nom
    if return_per_peak:
        assert inst_ll_obs is not None and inst_unmatched is not None and inst_smooth_log_m is not None
        cand_ll_obs = np.nan_to_num(
            np.bincount(inst_cand, weights=inst_ll_obs, minlength=n_cands),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)
        cand_unmatched_mass = np.nan_to_num(
            np.bincount(inst_cand, weights=inst_unmatched, minlength=n_cands),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)
        cand_smooth_log_m = np.nan_to_num(
            np.bincount(inst_cand, weights=inst_smooth_log_m, minlength=n_cands),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)
        stats_out["per_peak"] = {
            "inst_cand": inst_cand,
            "inst_spec": inst_spec,
            "inst_q": inst_q,
            "inst_spos": inst_spos,
            "inst_pk_off": inst_pk_off,
            "inst_bilat": inst_bilat,
            "peak_ll": pp_ll,
            "peak_explained": pp_exp,
            "peak_llr": pp_llr,
            "peak_w_safe": pp_wsafe,
            "peak_matched": pp_matched,
            "packed_sp": packed_sp,
            "q_valid_sids": q_valid_sids,
            "cand_ll_obs": cand_ll_obs,
            "cand_unmatched_mass": cand_unmatched_mass,
            "cand_smooth_log_m": cand_smooth_log_m,
        }
    if return_frag_tokens and cand_frag_tokens is not None:
        stats_out["cand_frag_tokens"] = cand_frag_tokens
        if "per_peak" in stats_out:
            stats_out["per_peak"]["cand_frag_tokens"] = cand_frag_tokens
        else:
            stats_out["per_peak"] = {"cand_frag_tokens": cand_frag_tokens}
    if export_post_attr and pp_post_attr is not None:
        assert inst_pk_off is not None
        n_q = len(query_scans)
        cand_local_pos = np.empty(n_cands, dtype=np.int64)
        q_cand_counts = np.zeros(n_q, dtype=np.int64)
        for ci in range(n_cands):
            qi = int(cand_q_idx[ci])
            cand_local_pos[ci] = q_cand_counts[qi]
            q_cand_counts[qi] += 1
        q_scan_pk_offs: list[np.ndarray] = []
        post_attr_per_bag: list[np.ndarray] = []
        for qi in range(n_q):
            sids = q_valid_sids[qi]
            lens_q = (sp_off[sids + 1] - sp_off[sids]).astype(np.int64) if len(sids) else np.zeros(0, dtype=np.int64)
            offs_q = np.concatenate(([0], np.cumsum(lens_q))).astype(np.int64)
            q_scan_pk_offs.append(offs_q)
            post_attr_per_bag.append(
                np.zeros((int(q_cand_counts[qi]), int(offs_q[-1]), N_POST_ATTR), dtype=np.float16)
            )
        for ii in range(tot_inst):
            qi = int(inst_q[ii])
            ci_loc = int(cand_local_pos[int(inst_cand[ii])])
            spos = int(inst_spos[ii])
            pa, pb = int(inst_pk_off[ii]), int(inst_pk_off[ii + 1])
            da, db = int(q_scan_pk_offs[qi][spos]), int(q_scan_pk_offs[qi][spos + 1])
            if (pb - pa) == (db - da) and (pb > pa):
                post_attr_per_bag[qi][ci_loc, da:db, :] = pp_post_attr[pa:pb]
        stats_out["post_attr_channels"] = POST_ATTR_CHANNELS
        stats_out["post_attr_per_bag"] = post_attr_per_bag
        if "per_peak" in stats_out:
            stats_out["per_peak"]["peak_post_attr"] = pp_post_attr
        else:
            stats_out["per_peak"] = {"peak_post_attr": pp_post_attr}
    return ll_sum, stats_out


def score_smiles_for_bags(
    model: ForwardPhysicsV5,
    adduct_vocab: tuple[str, ...],
    query_scans: Sequence[Sequence[ServeScanRecord]],
    cand_smiles_per_query: Sequence[Sequence[str]],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    pair_budget: int | None = None,
    max_inst_per_batch: int | None = None,
    max_peaks: int = 128,
    workers: int = 1,
    tmp_root: Path | None = None,
    use_heavy_3cut: bool = True,
    use_domain_em: bool = True,
    domain_em_top_k: int = 32,
    domain_em_beta: float = 4.0,
    domain_em_prior_alpha: float = 0.5,
    fixed_domain_posterior: Mapping[int, Sequence[float]] | None = None,
    cand_adducts_per_query: Sequence[Sequence[str | None]] | None = None,
    use_compile: bool | None = None,
    return_per_peak: bool = False,
    return_frag_tokens: bool = False,
    export_post_attr: bool = False,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Build an ephemeral ``Heavy3CutMolStore`` (default) for all unique candidate SMILES and score with ``ForwardPhysicsV5``."""
    uniq_smiles: list[str] = []
    smi_to_idx: dict[str, int] = {}
    cand_mol_idx_list: list[int] = []
    cand_q_idx_list: list[int] = []
    cand_adducts_flat: list[str | None] | None = [] if cand_adducts_per_query is not None else None
    q_slices: list[tuple[int, int]] = []

    for qi, smis in enumerate(cand_smiles_per_query):
        a = len(cand_mol_idx_list)
        ads_q = cand_adducts_per_query[qi] if (cand_adducts_per_query is not None and qi < len(cand_adducts_per_query)) else None
        for ci_local, s in enumerate(smis):
            idx = smi_to_idx.get(s)
            if idx is None:
                idx = len(uniq_smiles)
                smi_to_idx[s] = idx
                uniq_smiles.append(s)
            cand_mol_idx_list.append(idx)
            cand_q_idx_list.append(qi)
            if cand_adducts_flat is not None:
                cand_adducts_flat.append(ads_q[ci_local] if (ads_q is not None and ci_local < len(ads_q)) else None)
        q_slices.append((a, len(cand_mol_idx_list)))

    if not uniq_smiles:
        nan_list = [np.full(len(s), np.nan, dtype=np.float64) for s in cand_smiles_per_query]
        empty_st: dict[str, Any] = {
            "wall_s": 0.0,
            "n_unique_smiles": 0,
            "n_cands": 0,
            "n_scored": 0,
            "n_unscorable": 0,
            "fwd_valid": [np.zeros(len(s), dtype=np.bool_) for s in cand_smiles_per_query],
            "ll_fwd_max": [a.copy() for a in nan_list],
            "ll_fwd_mh_mean": [a.copy() for a in nan_list],
            "ll_fwd_nonmh_mean": [a.copy() for a in nan_list],
            "fp32_fallbacks": 0,
            "n_bisections": 0,
        }
        if return_frag_tokens:
            empty_ft = np.zeros((0, FRAG_TOKEN_SLOTS, FRAG_TOKEN_DIM), dtype=np.float16)
            empty_st["cand_frag_tokens"] = empty_ft
            empty_st["per_peak"] = {"cand_frag_tokens": empty_ft}
        if export_post_attr:
            empty_st["post_attr_channels"] = POST_ATTR_CHANNELS
            empty_st["post_attr_per_bag"] = [
                np.zeros((0, 0, N_POST_ATTR), dtype=np.float16) for _ in query_scans
            ]
        return nan_list, empty_st

    t0 = time.monotonic()
    tmp_dir = Path(tempfile.mkdtemp(prefix="casmi_fwd_molstore_", dir=str(tmp_root) if tmp_root else None))
    try:
        build_store(uniq_smiles, tmp_dir, workers=max(1, int(workers)), chunk=min(256, max(16, len(uniq_smiles))))
        ms = Heavy3CutMolStore(tmp_dir, max_cache_bytes=512 << 20) if use_heavy_3cut else MolStore(tmp_dir)
        ll_all, stats = score_bags_forward_v5(
            model,
            adduct_vocab,
            ms,
            np.asarray(cand_mol_idx_list, dtype=np.int64),
            np.asarray(cand_q_idx_list, dtype=np.int64),
            query_scans,
            device=device,
            amp_dtype=amp_dtype,
            pair_budget=pair_budget,
            max_inst_per_batch=max_inst_per_batch,
            max_peaks=max_peaks,
            workers=workers,
            return_per_peak=return_per_peak,
            return_frag_tokens=return_frag_tokens,
            export_post_attr=export_post_attr,
            use_domain_em=use_domain_em,
            domain_em_top_k=domain_em_top_k,
            domain_em_beta=domain_em_beta,
            domain_em_prior_alpha=domain_em_prior_alpha,
            fixed_domain_posterior=fixed_domain_posterior,
            cand_adducts=cand_adducts_flat,
            use_compile=use_compile,
        )
        # Preserve NaN for unscorable candidates instead of coercing NaN -> 0.0
        # (0.0 ranks above ~97% of real negative log-likelihoods).
        fwd_valid_all = np.isfinite(ll_all)
        ll_all = np.where(fwd_valid_all, ll_all, np.nan)
        stats["n_unique_smiles"] = len(uniq_smiles)
        stats["n_unscorable"] = int(np.sum(~fwd_valid_all))
        stats["fwd_valid"] = [fwd_valid_all[a:b].copy() for a, b in q_slices]
        for k_agg in ("ll_fwd_max", "ll_fwd_mh_mean", "ll_fwd_nonmh_mean"):
            agg_all = np.asarray(stats.get(k_agg, np.full(len(ll_all), np.nan, dtype=np.float64)), dtype=np.float64)
            stats[k_agg] = [agg_all[a:b].copy() for a, b in q_slices]
        stats["total_wall_s"] = round(time.monotonic() - t0, 3)
        return [ll_all[a:b].copy() for a, b in q_slices], stats
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
