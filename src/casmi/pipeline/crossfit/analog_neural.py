from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch

from casmi.core.chem import normalize_adduct_alias, parse_adduct
from casmi.pipeline.crossfit import ROOT, c1_gate

SCHEMA_VERSION = "analog_neural_bank_v1"
DEFAULT_DIM = 256


def bit_head_digest(model: object) -> str:
    bit_head = getattr(model, "bit_head", None)
    if bit_head is None:
        return ""
    last_lin = bit_head[-1] if hasattr(bit_head, "__getitem__") else bit_head
    w = last_lin.weight.detach().float().cpu().contiguous().numpy()
    h = hashlib.sha256()
    h.update(f"w:{tuple(w.shape)}".encode("ascii"))
    h.update(w.tobytes())
    if getattr(last_lin, "bias", None) is not None:
        b = last_lin.bias.detach().float().cpu().contiguous().numpy()
        h.update(f"b:{tuple(b.shape)}".encode("ascii"))
        h.update(b.tobytes())
    return h.hexdigest()


def svd_projection_from_bag_model(model: object, dim: int = DEFAULT_DIM) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bit_head = getattr(model, "bit_head", None)
    if bit_head is None:
        raise ValueError("BagModel has no bit_head")
    last_lin = bit_head[-1] if hasattr(bit_head, "__getitem__") else bit_head
    w = last_lin.weight.detach().float().cpu()
    b = last_lin.bias.detach().float().cpu() if last_lin.bias is not None else torch.zeros(w.shape[0], dtype=torch.float32)
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    k = min(int(dim), int(s.shape[0]))
    u_k = u[:, :k].contiguous().numpy().astype(np.float32)
    v_s_k = (vh[:k].T * s[:k].unsqueeze(0)).contiguous().numpy().astype(np.float32)
    b_np = b.contiguous().numpy().astype(np.float32)
    return u_k, v_s_k, b_np


def project_bit_query(
    bit_query: np.ndarray | torch.Tensor,
    u_k: np.ndarray | torch.Tensor,
    bias: np.ndarray | torch.Tensor,
) -> np.ndarray:
    bq = bit_query.detach().float().cpu().numpy() if isinstance(bit_query, torch.Tensor) else np.asarray(bit_query, dtype=np.float32)
    if bq.ndim == 1:
        bq = bq[None, :]
    u_np = u_k.detach().float().cpu().numpy() if isinstance(u_k, torch.Tensor) else np.asarray(u_k, dtype=np.float32)
    b_np = bias.detach().float().cpu().numpy() if isinstance(bias, torch.Tensor) else np.asarray(bias, dtype=np.float32)
    proj = (bq - b_np[None, :]) @ u_np
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    ok = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-12)
    out = np.zeros_like(proj, dtype=np.float32)
    if ok.any():
        out[ok] = proj[ok] / norms[ok]
    return out


def encode_bag_neural_embeddings(
    model: object,
    spectra: object,
    scans: np.ndarray,
    mass: np.ndarray,
    device: object,
    v_s_k: np.ndarray,
    *,
    batch_size: int = 256,
    amp_dtype: object | None = None,
    total_peaks: int = 384,
    row_len: int = 512,
) -> np.ndarray:
    from casmi.models.inverse.bag.spectra import CROSS_PEAKS, UnitShape, units
    from casmi.nn import batchbuf

    n = len(scans)
    dim = int(v_s_k.shape[1])
    if n == 0:
        return np.zeros((0, dim), dtype=np.float16)

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    cfg = model.cfg
    multi = bool(getattr(cfg, "multi", True))
    raw_iso = bool(getattr(cfg, "raw_iso", False))
    raw_iso_m2 = bool(getattr(cfg, "raw_iso_m2", False))
    cross_peaks = int(getattr(cfg, "cross_peaks", CROSS_PEAKS))
    eff_amp = amp_dtype
    use_amp = dev.type == "cuda" and eff_amp in (torch.float16, torch.bfloat16)

    v_s_t = torch.from_numpy(np.ascontiguousarray(v_s_k, dtype=np.float32)).to(dev)
    bit_head = model.bit_head
    has_prefix = hasattr(bit_head, "__len__") and len(bit_head) >= 2
    prefix = bit_head[:-1] if has_prefix else None
    last_lin = bit_head[-1] if has_prefix else bit_head
    u_k_t = None
    if prefix is None:
        u_k_np, _, _ = svd_projection_from_bag_model(model, dim=dim)
        u_k_t = torch.from_numpy(np.ascontiguousarray(u_k_np, dtype=np.float32)).to(dev)

    eu = min(max(int(batch_size), 1), n)
    er = min(max(eu, 16), 192)
    us = UnitShape(eu, er, row_len, cross_peaks=cross_peaks)
    lay, nbytes = batchbuf.layout(us.fields())
    buf = np.zeros(nbytes, dtype=np.uint8)
    v = batchbuf.views(buf, lay)

    emb_parts: list[np.ndarray] = []
    order: list[np.ndarray] = []
    todo = np.arange(n, dtype=np.int64)
    with torch.no_grad():
        while len(todo):
            take = todo[:eu]
            buf.fill(0)
            info = units(
                spectra,
                us,
                v,
                scans[take],
                mass[take],
                multi,
                total_peaks,
                raw_iso=raw_iso,
                raw_iso_m2=raw_iso_m2,
            )
            ok = np.asarray(info["fit"], dtype=np.bool_)
            if not ok.any():
                raise RuntimeError("failed to pack bag unit for neural analog encoding")
            d = batchbuf.views(torch.from_numpy(buf).to(dev, non_blocking=False), lay)
            with torch.autocast(dev.type, dtype=eff_amp if use_amp else torch.float32, enabled=use_amp):
                x = model.spec(d)
                if multi:
                    h = x[d["u_tok"].long()]
                    u_n = h.shape[0]
                    rep = (
                        torch.cat([h.float(), model._segment_pool(x, d["tok_unit"], d["tok_kind"], u_n)], dim=-1)
                        if getattr(cfg, "n_pool_queries", 0)
                        else h
                    )
                    inp = rep.to(h.dtype) if getattr(cfg, "bit_mlp_hidden", 0) else rep
                    if prefix is not None:
                        hid = prefix(inp).float()
                        proj = hid @ v_s_t
                    else:
                        b_t = last_lin.bias.float() if last_lin.bias is not None else 0.0
                        proj = (last_lin(inp).float() - b_t) @ u_k_t
                else:
                    u_n = d["u_tok"].shape[0]
                    hs = x[d["sc_tok"].long()]
                    w_sc = d["sc_valid"].float().view(u_n, -1, 1)
                    n_sc = w_sc.sum(1).clamp(min=1)
                    if prefix is not None:
                        hid = (prefix(hs).float().view(u_n, w_sc.shape[1], -1) * w_sc).sum(1) / n_sc
                        proj = hid @ v_s_t
                    else:
                        b_t = last_lin.bias.float() if last_lin.bias is not None else 0.0
                        raw_sc = ((last_lin(hs).float().view(u_n, w_sc.shape[1], -1) * w_sc).sum(1) / n_sc) - b_t
                        proj = raw_sc @ u_k_t
            ok_t = torch.from_numpy(ok).to(dev)
            p_ok = proj[: len(take)][ok_t].float()
            p_ok = torch.nn.functional.normalize(p_ok, dim=-1)
            emb_parts.append(np.ascontiguousarray(p_ok.half().cpu().numpy(), dtype=np.float16))
            order.append(take[ok])
            todo = np.r_[take[~ok], todo[eu:]]

    at = np.concatenate(order)
    inv = np.argsort(at)
    return np.concatenate(emb_parts, axis=0)[inv]


def _pick_diverse_scans(
    rows: list[int],
    adducts: Sequence[str],
    pols: np.ndarray,
    insts: Sequence[str],
    n_peaks: np.ndarray,
    max_scans: int = 7,
) -> list[int]:
    if len(rows) <= max_scans:
        return rows
    ranked = sorted(
        rows,
        key=lambda r: (
            0 if 12 <= int(n_peaks[r]) <= 80 else (1 if int(n_peaks[r]) >= 5 else 2),
            0 if adducts[r] in ("[M+H]+", "[M-H]-") else 1,
            abs(int(n_peaks[r]) - 40),
        ),
    )
    picked = [ranked[0]]
    seen_pol = {int(pols[ranked[0]])}
    seen_ia = {(int(pols[ranked[0]]), str(insts[ranked[0]]), str(adducts[ranked[0]]))}
    for r in ranked[1:]:
        if len(picked) >= max_scans:
            break
        if int(pols[r]) not in seen_pol:
            picked.append(r)
            seen_pol.add(int(pols[r]))
            seen_ia.add((int(pols[r]), str(insts[r]), str(adducts[r])))
    for r in ranked[1:]:
        if len(picked) >= max_scans:
            break
        if r in picked:
            continue
        ia = (int(pols[r]), str(insts[r]), str(adducts[r]))
        if ia not in seen_ia:
            picked.append(r)
            seen_ia.add(ia)
    for r in ranked[1:]:
        if len(picked) >= max_scans:
            break
        if r not in picked:
            picked.append(r)
    return picked


class BagAnalogBank:
    def __init__(
        self,
        embeddings: np.ndarray,
        keys: np.ndarray,
        smiles: np.ndarray,
        nm: np.ndarray,
        row_ids: list[np.ndarray],
        u_k: np.ndarray,
        bias: np.ndarray,
        *,
        device: str = "cpu",
        bit_head_digest: str = "",
        alias_keys: list[list[str]] | None = None,
        held_fold: int | None = None,
        fold_generation: str = "",
    ) -> None:
        req = torch.device(device)
        self.device = req if (req.type == "cuda" and torch.cuda.is_available()) else torch.device("cpu")
        self.embeddings_np = np.ascontiguousarray(embeddings, dtype=np.float16)
        self.embeddings_t = (
            torch.from_numpy(self.embeddings_np).to(self.device) if self.device.type == "cuda" else None
        )
        self.keys = keys
        self.smiles = smiles
        self.nm = np.array(nm, dtype=np.float64, copy=True)
        self.row_ids = row_ids
        self.u_k = np.ascontiguousarray(u_k, dtype=np.float32)
        self.bias = np.ascontiguousarray(bias, dtype=np.float32)
        self.bit_head_digest = str(bit_head_digest or "")
        self.held_fold = int(held_fold) if held_fold is not None else None
        self.fold_generation = str(fold_generation or "")
        self.alias_keys: list[list[str]] = (
            [list(a) for a in alias_keys]
            if alias_keys is not None and len(alias_keys) == len(keys)
            else [[str(k)] if k else [] for k in keys.tolist()]
        )
        self.key_to_rows: dict[str, list[int]] = {}
        for idx, (k, a_list) in enumerate(zip(keys.tolist(), self.alias_keys, strict=True)):
            seen_local: set[str] = set()
            if k:
                ks = str(k)
                seen_local.add(ks)
                self.key_to_rows.setdefault(ks, []).append(idx)
            for ak in a_list:
                if ak:
                    aks = str(ak)
                    if aks not in seen_local:
                        seen_local.add(aks)
                        self.key_to_rows.setdefault(aks, []).append(idx)
        self.train_row_to_bank: dict[int, list[int]] = {}
        for b_idx, r_arr in enumerate(row_ids):
            for r in r_arr.tolist():
                if r >= 0:
                    self.train_row_to_bank.setdefault(int(r), []).append(b_idx)

    @classmethod
    def load(cls, bank_dir: Path, *, device: str = "cpu") -> BagAnalogBank:
        d = Path(bank_dir)
        emb = np.load(d / "embeddings.npy", mmap_mode=None)
        u_k = np.load(d / "proj_u.npy")
        bias = np.load(d / "proj_b.npy")
        meta = pl.read_parquet(d / "meta.parquet")
        keys = np.asarray(meta["key"].cast(pl.String).fill_null("").to_list(), dtype=object)
        smiles = np.asarray(meta["smiles"].cast(pl.String).fill_null("").to_list(), dtype=object)
        nm = meta["nm"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        rids = [np.asarray(r or (), dtype=np.int64) for r in meta["row_ids"].to_list()]
        alias_keys = (
            [[str(x) for x in (a or ()) if x] for a in meta["alias_keys"].to_list()]
            if "alias_keys" in meta.columns
            else None
        )
        bh_digest = ""
        held_fold = None
        fold_gen = ""
        man_p = d / "manifest.json"
        if man_p.is_file():
            try:
                man = json.loads(man_p.read_text(encoding="utf-8"))
                bh_digest = str(man.get("bit_head_digest") or "")
                if man.get("held_fold") is not None:
                    held_fold = int(man["held_fold"])
                fold_gen = str(man.get("fold_generation") or "")
            except Exception:
                bh_digest = ""
        return cls(
            emb,
            keys,
            smiles,
            nm,
            rids,
            u_k,
            bias,
            device=device,
            bit_head_digest=bh_digest,
            alias_keys=alias_keys,
            held_fold=held_fold,
            fold_generation=fold_gen,
        )

    def save(self, out_dir: Path, *, extra_meta: dict | None = None) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "embeddings.npy", self.embeddings_np)
        np.save(d / "proj_u.npy", self.u_k)
        np.save(d / "proj_b.npy", self.bias)
        pl.DataFrame(
            {
                "key": [str(k) for k in self.keys.tolist()],
                "smiles": [str(s) for s in self.smiles.tolist()],
                "nm": self.nm,
                "row_ids": [r.tolist() for r in self.row_ids],
                "alias_keys": self.alias_keys,
            }
        ).write_parquet(d / "meta.parquet")
        info = {
            "schema": SCHEMA_VERSION,
            "n_entries": int(self.embeddings_np.shape[0]),
            "dim": int(self.embeddings_np.shape[1]),
            "dtype": str(self.embeddings_np.dtype),
            "bit_head_digest": self.bit_head_digest,
            "held_fold": self.held_fold,
            "fold_generation": self.fold_generation,
        }
        if extra_meta:
            info.update(extra_meta)
        (d / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    @torch.no_grad()
    def search_bit_queries(
        self,
        mol_ids: Sequence[str],
        q_bit_queries: Mapping[str, np.ndarray | torch.Tensor],
        q_nms: Mapping[str, float],
        *,
        removed_rows: np.ndarray | None = None,
        removed_keys: set[str] | None = None,
        per_mol_removed_keys: Mapping[str, set[str]] | None = None,
        top_k: int = 64,
        analog_win: float = 360.0,
        min_cos: float = 0.50,
        search_device: str | torch.device | None = None,
    ) -> dict[str, list[dict]]:
        valid_mids = [m for m in mol_ids if m in q_bit_queries]
        n_bank = int(self.embeddings_np.shape[0])
        if not valid_mids or n_bank == 0:
            return {}
        if search_device is not None:
            req_d = torch.device(search_device)
            eff_dev = req_d if (req_d.type == "cuda" and torch.cuda.is_available()) else torch.device("cpu")
        else:
            eff_dev = self.device
        transient_emb = self.embeddings_t is None or self.embeddings_t.device != eff_dev
        emb_t = (
            torch.from_numpy(self.embeddings_np).to(eff_dev, dtype=torch.float16 if eff_dev.type == "cuda" else torch.float32)
            if transient_emb
            else self.embeddings_t
        )
        raw_q = np.stack(
            [
                (
                    q_bit_queries[m].detach().float().cpu().numpy()
                    if isinstance(q_bit_queries[m], torch.Tensor)
                    else np.asarray(q_bit_queries[m], dtype=np.float32)
                )
                for m in valid_mids
            ],
            axis=0,
        )
        q_proj = project_bit_query(raw_q, self.u_k, self.bias)
        q_t = torch.from_numpy(q_proj).to(eff_dev, dtype=emb_t.dtype)

        allowed = np.ones(n_bank, dtype=np.bool_)
        if removed_rows is not None and len(removed_rows):
            for r in np.asarray(removed_rows, dtype=np.int64).tolist():
                b_list = self.train_row_to_bank.get(int(r))
                if b_list:
                    for b_i in b_list:
                        allowed[b_i] = False
        if removed_keys:
            for rk in removed_keys:
                b_list = self.key_to_rows.get(rk)
                if b_list:
                    for b_i in b_list:
                        allowed[b_i] = False
        allowed_t = torch.from_numpy(allowed).to(eff_dev)
        nm_t = torch.from_numpy(self.nm.astype(np.float32)).to(eff_dev)

        out: dict[str, list[dict]] = {}
        chunk = 128
        fetch_k = min(max(int(top_k) * 2, 96), n_bank)
        try:
            for st in range(0, len(valid_mids), chunk):
                ed = min(st + chunk, len(valid_mids))
                sims = (q_t[st:ed] @ emb_t.T).float()
                sims.masked_fill_(~allowed_t.unsqueeze(0), -2.0)
                if analog_win > 0.0:
                    qnm_b = torch.tensor(
                        [float(q_nms.get(valid_mids[i], float("nan"))) for i in range(st, ed)],
                        device=eff_dev,
                        dtype=torch.float32,
                    )
                    fin_q = torch.isfinite(qnm_b)
                    if fin_q.any():
                        dm_ok = (~fin_q.unsqueeze(1)) | (torch.abs(nm_t.unsqueeze(0) - qnm_b.unsqueeze(1)) <= float(analog_win))
                        sims.masked_fill_(~dm_ok, -2.0)
                top_v, top_i = torch.topk(sims, k=fetch_k, dim=1)
                tv_np = top_v.cpu().numpy()
                ti_np = top_i.cpu().numpy()
                for loc in range(ed - st):
                    mid = valid_mids[st + loc]
                    ban_m = per_mol_removed_keys.get(mid) if per_mol_removed_keys else None
                    qnm_v = float(q_nms.get(mid, float("nan")))
                    seen_k: set[str] = set()
                    hits: list[dict] = []
                    for sc_v, bi in zip(tv_np[loc].tolist(), ti_np[loc].tolist(), strict=True):
                        if sc_v < min_cos:
                            break
                        rk = str(self.keys[bi])
                        if not rk or rk in seen_k:
                            continue
                        if ban_m and (rk in ban_m or any(ak in ban_m for ak in self.alias_keys[bi])):
                            continue
                        seen_k.add(rk)
                        rnm = float(self.nm[bi])
                        dm = float(qnm_v - rnm) if (math.isfinite(qnm_v) and math.isfinite(rnm)) else 0.0
                        hits.append(
                            {
                                "ref_key": rk,
                                "ref_metric_key": rk,
                                "ref_smiles": str(self.smiles[bi]),
                                "neural_cos": float(sc_v),
                                "delta_mass": dm,
                                "ref_nm": rnm,
                            }
                        )
                        if len(hits) >= top_k:
                            break
                    if hits:
                        out[mid] = hits
        finally:
            del q_t, allowed_t, nm_t
            if transient_emb:
                del emb_t
                if eff_dev.type == "cuda":
                    torch.cuda.empty_cache()
        return out


def build_bank_from_c1_lib(
    bag_model: object,
    adduct_names: Sequence[str],
    c1_lib: c1_gate.LibraryIndex,
    device: object,
    *,
    dim: int = DEFAULT_DIM,
    max_scans: int = 7,
    batch_size: int = 256,
    chunk_bags: int = 32768,
    amp_dtype: object | None = None,
    train_inst_is_tims: np.ndarray | None = None,
    held_fold: int | None = None,
    fold_generation: str = "",
) -> BagAnalogBank:
    t0 = time.time()
    bh_digest = bit_head_digest(bag_model)
    u_k, v_s_k, bias = svd_projection_from_bag_model(bag_model, dim=dim)

    by_grp: dict[tuple[str, int], list[int]] = {}
    key_smi: dict[str, str] = {}
    key_nm: dict[str, float] = {}
    key_aliases: dict[str, set[str]] = {}
    alt_ik_map = getattr(c1_lib, "alt_ik14s", None)
    canon_map = getattr(c1_lib, "ik14_to_canon", None)
    for r in range(c1_lib.n):
        raw_k = c1_lib.key[r] or c1_lib.ik14[r]
        k = canon_map.get(raw_k, raw_k) if (canon_map and raw_k) else raw_k
        smi = c1_lib.smiles[r]
        m_val = float(c1_lib.mass[r])
        if not k or not smi or not math.isfinite(m_val) or m_val <= 0.0:
            continue
        if int(c1_lib.pol[r]) == 0 or bool(c1_lib.dimer[r]):
            continue
        key_smi.setdefault(k, smi)
        key_nm.setdefault(k, m_val)
        aset = key_aliases.setdefault(k, set())
        aset.add(str(k))
        if raw_k:
            aset.add(str(raw_k))
        if c1_lib.ik14[r]:
            aset.add(str(c1_lib.ik14[r]))
        if alt_ik_map is not None:
            ex_alts = alt_ik_map.get(r)
            if ex_alts:
                for ak in ex_alts:
                    if ak:
                        aset.add(str(ak))
        is_t = 1 if (train_inst_is_tims is not None and r < len(train_inst_is_tims) and bool(train_inst_is_tims[r])) else 0
        by_grp.setdefault((k, is_t), []).append(r)

    grp_items = sorted(by_grp.items(), key=lambda kv: min(kv[1]))
    n_bags = len(grp_items)
    all_embs = np.zeros((n_bags, int(v_s_k.shape[1])), dtype=np.float16)
    all_keys = np.empty(n_bags, dtype=object)
    all_smis = np.empty(n_bags, dtype=object)
    all_nms = np.zeros(n_bags, dtype=np.float64)
    all_rids: list[np.ndarray] = []
    all_aliases: list[list[str]] = []

    dummy_npk = np.full(c1_lib.n, 32, dtype=np.int32)
    dummy_inst = [""] * c1_lib.n
    chosen_bags: list[list[int]] = []
    for idx, ((k, _), rlist) in enumerate(grp_items):
        picked = _pick_diverse_scans(rlist, c1_lib.adduct, c1_lib.pol, dummy_inst, dummy_npk, max_scans=max_scans)
        chosen_bags.append(picked)
        all_keys[idx] = k
        all_smis[idx] = key_smi[k]
        all_nms[idx] = key_nm[k]
        train_rids = sorted({int(c1_lib.row_ids[r]) for r in rlist if int(c1_lib.row_ids[r]) >= 0})
        all_rids.append(np.asarray(train_rids, dtype=np.int64))
        all_aliases.append(sorted(key_aliases.get(k, {str(k)})))

    for st in range(0, n_bags, chunk_bags):
        ed = min(st + chunk_bags, n_bags)
        sub_bags = chosen_bags[st:ed]
        uniq_r = sorted({r for b in sub_bags for r in b})
        peaks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        c1_lib.load_peaks(set(uniq_r), peaks)
        ref_spec, ref_nm = c1_gate._pack_lib_ref_spectra(
            c1_lib,
            uniq_r,
            peaks,
            list(adduct_names),
            max_peaks=96,
            above_precursor_da=2.5,
        )
        r_to_slot = {r: j for j, r in enumerate(uniq_r)}
        scans = np.full((len(sub_bags), max_scans), -1, dtype=np.int32)
        masses = np.zeros(len(sub_bags), dtype=np.float64)
        valid_b = np.zeros(len(sub_bags), dtype=np.bool_)
        for j, b in enumerate(sub_bags):
            slots = [r_to_slot[r] for r in b if math.isfinite(float(ref_nm[r_to_slot[r]])) and float(ref_nm[r_to_slot[r]]) > 0.0]
            if slots:
                scans[j, : len(slots)] = slots
                masses[j] = float(np.median(ref_nm[np.asarray(slots, dtype=np.int64)]))
                valid_b[j] = True
        v_idx = np.flatnonzero(valid_b)
        if len(v_idx):
            embs = encode_bag_neural_embeddings(
                bag_model,
                ref_spec,
                scans[v_idx],
                masses[v_idx],
                device,
                v_s_k,
                batch_size=batch_size,
                amp_dtype=amp_dtype,
            )
            all_embs[st + v_idx] = embs
        del peaks, ref_spec
        print(
            f"[BagAnalogBank] chunk {ed:,}/{n_bags:,} encoded in {time.time() - t0:.1f}s",
            flush=True,
        )

    print(
        f"[BagAnalogBank] built {n_bags:,} entries (dim={all_embs.shape[1]}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return BagAnalogBank(
        all_embs,
        all_keys,
        all_smis,
        all_nms,
        all_rids,
        u_k,
        bias,
        device="cpu",
        bit_head_digest=bh_digest,
        alias_keys=all_aliases,
        held_fold=held_fold,
        fold_generation=fold_generation,
    )
