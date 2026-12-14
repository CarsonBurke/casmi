from __future__ import annotations

import contextlib
import json
import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from casmi.core.cache import random_access
from casmi.core.chem import ELEMENTS, formula_vector, hill, metric_key, parse_formula
from casmi.models.generate import couple as gen_couple
from casmi.models.generate import cuts as gen_cuts
from casmi.pipeline.crossfit import ROOT, analog_bridge, analog_edits, analog_score

RDLogger.DisableLog("rdApp.*")

COCO9216_SCHEMA = "coco_bag9216_v1"
VOCAB_SCHEMA = "rgroup_vocab_f0clean_v2"
PARTNER_BANK_SCHEMA = "couple_partner_bank_f0clean_v2"
DEFAULT_COCO9216_CACHE = ROOT / "data/tmp/crossfit_20261212/coco_bag9216_index"
DEFAULT_VOCAB_CACHE = ROOT / "data/tmp/crossfit_20261212/rgroup_vocab_f0clean_v2.parquet"
DEFAULT_PARTNER_CACHE = ROOT / "data/tmp/crossfit_20261212/couple_partner_bank_f0clean_v2.parquet"

NONZERO_EDITS: tuple[analog_edits.Edit, ...] = analog_bridge.NONZERO_EDITS
MOVE_EDITS: tuple[analog_edits.Edit, ...] = tuple(e for e in analog_edits.ALL_EDITS if e.kind == "move")

EDIT_DELTA_VECS: np.ndarray = np.vstack(
    [np.asarray(formula_vector(analog_edits.edit_delta_counts(e)), dtype=np.int16)[None, :] for e in NONZERO_EDITS]
)


def attach_inverse_src() -> None:
    return None


def _featurize_bag9216_chunk(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    attach_inverse_src()
    from casmi.models.inverse.bag.molecules import WORDS, bit_words
    from casmi.models.inverse.fingerprint import fingerprint

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n = len(smiles_list)
    morgan_u64 = np.zeros((n, 32), dtype=np.uint64)
    m2_u8 = np.zeros((n, 256), dtype=np.uint8)
    forms = np.zeros((n, 16), dtype=np.int16)
    idx_parts: list[np.ndarray] = []
    lens = np.zeros(n, dtype=np.int64)
    empty_u16 = np.zeros(0, dtype=np.uint16)

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None or mol.GetNumAtoms() == 0:
            idx_parts.append(empty_u16)
            continue
        bits = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
        packed_u8 = np.packbits(bits)
        m2_u8[i] = packed_u8
        morgan_u64[i] = packed_u8.view(np.uint64)
        fi, _ = fingerprint(smi)
        fi_a = np.asarray(fi, dtype=np.uint16)
        idx_parts.append(fi_a)
        lens[i] = len(fi_a)
        with contextlib.suppress(Exception):
            forms[i] = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(mol)))

    off = np.r_[0, np.cumsum(lens)].astype(np.int64)
    idx = np.concatenate(idx_parts) if off[-1] else empty_u16
    words = np.zeros((n, WORDS), dtype=np.uint64)
    bit_words(morgan_u64, off, idx, words)
    return words.view(np.int64), forms, m2_u8


class Coco9216Index:
    def __init__(
        self,
        *,
        cache_dir: Path = DEFAULT_COCO9216_CACHE,
        bridge_cache: Path = analog_bridge.DEFAULT_CACHE,
        workers: int = 16,
        force_rebuild: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        meta_p = self.cache_dir / "meta.json"
        tbl_p = self.cache_dir / "seeds.parquet"
        words_p = self.cache_dir / "words.npy"
        forms_p = self.cache_dir / "forms.npy"
        m2_p = self.cache_dir / "m2.npy"
        mass_p = self.cache_dir / "mass.npy"

        ready = False
        if not force_rebuild and all(p.is_file() for p in (meta_p, tbl_p, words_p, forms_p, m2_p, mass_p)):
            meta = json.loads(meta_p.read_text())
            if meta.get("schema") == COCO9216_SCHEMA:
                ready = True

        if not ready:
            self._build(bridge_cache=bridge_cache, workers=workers)

        tbl = pl.read_parquet(tbl_p)
        self.ik14 = np.asarray(tbl["ik14"].to_list(), dtype=object)
        self.smiles = np.asarray(tbl["smiles"].to_list(), dtype=object)
        self.source = tbl["source"].to_numpy().astype(np.uint8)
        self.mass = np.load(mass_p).astype(np.float64)
        self.forms = np.load(forms_p).astype(np.int16)
        self.words = np.load(words_p, mmap_mode="r")
        self.m2 = np.load(m2_p, mmap_mode="r")
        random_access(self.words)
        random_access(self.m2)
        self._gpu_m2_norm: torch.Tensor | None = None
        self._gpu_device: torch.device | None = None

    def release_gpu(self) -> None:
        self._gpu_m2_norm = None
        self._gpu_device = None

    @torch.no_grad()
    def _ensure_gpu_m2(self, device: torch.device) -> torch.Tensor:
        if self._gpu_m2_norm is not None and self._gpu_device == device:
            return self._gpu_m2_norm
        from casmi.models.inverse.bag.model import unpack_bits

        n = len(self.mass)
        out = torch.empty((n, 2048), dtype=torch.float16, device=device)
        for a in range(0, n, 32768):
            z = min(a + 32768, n)
            w_t = torch.from_numpy(np.asarray(self.words[a:z, :32], dtype=np.int64)).to(device)
            b = unpack_bits(w_t, dtype=torch.float32)
            nb = b.sum(dim=-1, keepdim=True).clamp(min=1.0).rsqrt()
            out[a:z] = (b * nb).to(torch.float16)
        self._gpu_m2_norm = out
        self._gpu_device = device
        return out

    def _build(self, *, bridge_cache: Path, workers: int) -> None:
        t0 = time.time()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        b_idx = analog_bridge.AnalogBridgeIndex(cache_dir=bridge_cache, workers=workers)
        keep = np.flatnonzero((b_idx.source == 1) | (b_idx.source == 2))
        smis = [str(b_idx.smiles[i]) for i in keep.tolist()]
        iks = [str(b_idx.ik14[i]) for i in keep.tolist()]
        masses = b_idx.mass[keep].astype(np.float64)
        sources = b_idx.source[keep].astype(np.uint8)

        chunk = 4096
        chunks = [smis[i : i + chunk] for i in range(0, len(smis), chunk)]
        if workers <= 1 or len(smis) < 1024:
            parts = [_featurize_bag9216_chunk(c) for c in chunks]
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                parts = list(ex.map(_featurize_bag9216_chunk, chunks))

        words = np.concatenate([p[0] for p in parts], axis=0)
        forms = np.concatenate([p[1] for p in parts], axis=0)
        m2 = np.concatenate([p[2] for p in parts], axis=0)

        pl.DataFrame({"ik14": iks, "smiles": smis, "source": sources}).write_parquet(self.cache_dir / "seeds.parquet")
        np.save(self.cache_dir / "mass.npy", masses)
        np.save(self.cache_dir / "forms.npy", forms)
        np.save(self.cache_dir / "words.npy", words)
        np.save(self.cache_dir / "m2.npy", m2)
        (self.cache_dir / "meta.json").write_text(
            json.dumps(
                {
                    "schema": COCO9216_SCHEMA,
                    "n_seeds": len(smis),
                    "elapsed_s": round(time.time() - t0, 2),
                },
                indent=2,
            )
            + "\n"
        )
        print(f"[Coco9216Index] built {len(smis):,} bio seeds in {time.time() - t0:.1f}s", flush=True)

    @torch.no_grad()
    def select_guided_parents(
        self,
        q_nm: float,
        bit_q: torch.Tensor,
        bit_scale: float,
        formula_u: torch.Tensor | None,
        formula_module,
        formula_w: float,
        *,
        guided_m2: np.ndarray | None = None,
        analog_m2: np.ndarray | None = None,
        analog_sim: np.ndarray | None = None,
        exclude_ik14s: set[str] | None = None,
        top_k: int = 48,
        max_edits_per_parent: int = 2,
        w_guided: float = 6.0,
        w_analog: float = 10.0,
        tol_da: float = 0.015,
        tol_ppm: float = 15.0,
        device: torch.device,
    ) -> list[tuple[str, str, analog_edits.Edit, float, float, float]]:
        attach_inverse_src()
        from casmi.models.inverse.bag.model import unpack_bits

        if not np.isfinite(q_nm):
            return []
        tol = max(tol_da, tol_ppm * 1e-6 * q_nm)
        target_ms = np.array([q_nm - e.mass for e in NONZERO_EDITS], dtype=np.float64)
        valid_e = np.flatnonzero(target_ms >= 50.0)
        if len(valid_e) == 0:
            return []
        los = np.searchsorted(self.mass, target_ms[valid_e] - tol, "left")
        his = np.searchsorted(self.mass, target_ms[valid_e] + tol, "right")
        lens = his - los
        nz = np.flatnonzero(lens > 0)
        if len(nz) == 0:
            return []

        all_idx = np.concatenate([np.arange(int(los[k]), int(his[k]), dtype=np.int64) for k in nz.tolist()])
        all_eid = np.concatenate([np.full(int(lens[k]), int(valid_e[k]), dtype=np.int16) for k in nz.tolist()])

        child_f = self.forms[all_idx] + EDIT_DELTA_VECS[all_eid]
        f_ok = (child_f.min(axis=1) >= 0) & (child_f.sum(axis=1) > child_f[:, 1])
        if not f_ok.any():
            return []
        all_idx = all_idx[f_ok]
        all_eid = all_eid[f_ok]
        child_f = child_f[f_ok]

        if formula_u is not None and formula_module is not None and formula_w != 0.0:
            u_f, inv_f = np.unique(child_f, axis=0, return_inverse=True)
            f_t = torch.from_numpy(u_f).to(device)
            f_ll = (formula_w * formula_module.loglik(formula_u[None, None], f_t[None]).squeeze(0).float()).cpu().numpy()
            pair_f_sc = f_ll[inv_f.ravel()].astype(np.float32)
        else:
            pair_f_sc = np.zeros(len(all_idx), dtype=np.float32)

        u_idx, inv_p = np.unique(all_idx, return_inverse=True)
        n_u = len(u_idx)
        s_bit = np.empty(n_u, dtype=np.float32)
        bq = bit_q.to(device).float()
        for a in range(0, n_u, 4096):
            z = min(a + 4096, n_u)
            w_t = torch.from_numpy(np.asarray(self.words[u_idx[a:z]], dtype=np.int64)).to(device)
            fb = F.normalize(unpack_bits(w_t).float(), dim=-1)
            s_bit[a:z] = (bit_scale * (fb @ bq)).cpu().numpy()

        s_guided = np.zeros(n_u, dtype=np.float32)
        s_analog = np.zeros(n_u, dtype=np.float32)
        has_g = guided_m2 is not None and len(guided_m2) > 0 and w_guided > 0.0
        has_a = analog_m2 is not None and analog_sim is not None and len(analog_m2) > 0 and w_analog > 0.0
        if has_g or has_a:
            cand_bits = analog_score.unpack_fp_slice(np.asarray(self.m2[u_idx], dtype=np.uint8), 0, 256, device)
            if has_g:
                g_bits = analog_score.unpack_fp_slice(guided_m2, 0, 256, device)
                t_g = analog_score.tanimoto_matrix(cand_bits, g_bits).cpu().numpy().astype(np.float32)
                gw = np.linspace(1.0, 0.5, len(guided_m2), dtype=np.float32)
                s_guided = (t_g * gw[None, :]).max(axis=1)
            if has_a:
                a_bits = analog_score.unpack_fp_slice(analog_m2, 0, 256, device)
                t_a = analog_score.tanimoto_matrix(cand_bits, a_bits).cpu().numpy().astype(np.float32)
                aw = np.power(np.clip(analog_sim.astype(np.float32), 0.0, 1.0), 2.0)
                s_analog = (t_a * aw[None, :]).max(axis=1)

        parent_base = s_bit + w_guided * s_guided + w_analog * s_analog
        pair_tot = parent_base[inv_p] + pair_f_sc

        order = np.argsort(-pair_tot)
        excl = exclude_ik14s or set()
        picked: list[tuple[str, str, analog_edits.Edit, float, float, float]] = []
        per_parent: Counter[int] = Counter()
        large_quota = max(top_k // 3, 12)
        small_quota = top_k - large_quota
        small_pos: list[int] = []
        large_pos: list[int] = []
        for pos in order.tolist():
            ei = int(all_eid[pos])
            if abs(float(NONZERO_EDITS[ei].mass)) >= 45.0:
                large_pos.append(pos)
            else:
                small_pos.append(pos)

        def _take_pos(pos_list: list[int], quota: int) -> None:
            taken = 0
            for pos in pos_list:
                if taken >= quota or len(picked) >= top_k:
                    break
                g_idx = int(all_idx[pos])
                if per_parent[g_idx] >= max_edits_per_parent:
                    continue
                k14 = str(self.ik14[g_idx])
                if k14 in excl:
                    continue
                per_parent[g_idx] += 1
                taken += 1
                ei = int(all_eid[pos])
                ui = int(inv_p[pos])
                picked.append(
                    (
                        str(self.smiles[g_idx]),
                        k14,
                        NONZERO_EDITS[ei],
                        float(pair_tot[pos]),
                        float(s_bit[ui]),
                        float(pair_f_sc[pos]),
                    )
                )

        _take_pos(small_pos, small_quota)
        _take_pos(large_pos, large_quota)
        if len(picked) < top_k:
            _take_pos(small_pos, top_k - len(picked))
        if len(picked) < top_k:
            _take_pos(large_pos, top_k - len(picked))
        return picked

    @torch.no_grad()
    def select_scaffold_parents(
        self,
        q_nm: float,
        bit_q: torch.Tensor,
        bit_scale: float,
        *,
        guided_m2: np.ndarray | None = None,
        analog_m2: np.ndarray | None = None,
        analog_sim: np.ndarray | None = None,
        exclude_ik14s: set[str] | None = None,
        top_k: int = 24,
        max_dm: float = 180.0,
        w_guided: float = 8.0,
        w_analog: float = 10.0,
        device: torch.device,
    ) -> list[tuple[str, str, float, float]]:
        if not np.isfinite(q_nm):
            return []
        lo = int(np.searchsorted(self.mass, max(50.0, q_nm - max_dm), "left"))
        hi = int(np.searchsorted(self.mass, q_nm + max_dm, "right"))
        if hi <= lo:
            return []
        m2_gpu = self._ensure_gpu_m2(device)
        q_m2 = F.normalize(bit_q[:2048].float().to(device), dim=-1).to(torch.float16)
        s_bit_t = (m2_gpu[lo:hi] @ q_m2).float() * float(bit_scale)
        n_u = hi - lo
        k_pre = min(n_u, 2048)
        top_vals, top_rel = torch.topk(s_bit_t, k_pre)
        cand_idx = lo + top_rel.cpu().numpy().astype(np.int64)
        s_bit = top_vals.cpu().numpy().astype(np.float32)

        s_guided = np.zeros(k_pre, dtype=np.float32)
        s_analog = np.zeros(k_pre, dtype=np.float32)
        has_g = guided_m2 is not None and len(guided_m2) > 0 and w_guided > 0.0
        has_a = analog_m2 is not None and analog_sim is not None and len(analog_m2) > 0 and w_analog > 0.0
        if has_g or has_a:
            m2_b = analog_score.unpack_fp_slice(np.asarray(self.m2[cand_idx], dtype=np.uint8), 0, 256, device)
            if has_g:
                g_bits = analog_score.unpack_fp_slice(guided_m2, 0, 256, device)
                gw = np.linspace(1.0, 0.5, len(guided_m2), dtype=np.float32)
                t_g = analog_score.tanimoto_matrix(m2_b, g_bits).cpu().numpy().astype(np.float32)
                s_guided = (t_g * gw[None, :]).max(axis=1)
            if has_a:
                a_bits = analog_score.unpack_fp_slice(analog_m2, 0, 256, device)
                aw = np.power(np.clip(analog_sim.astype(np.float32), 0.0, 1.0), 2.0)
                t_a = analog_score.tanimoto_matrix(m2_b, a_bits).cpu().numpy().astype(np.float32)
                s_analog = (t_a * aw[None, :]).max(axis=1)

        tot = s_bit + w_guided * s_guided + w_analog * s_analog
        order = np.argsort(-tot)
        excl = exclude_ik14s or set()
        out: list[tuple[str, str, float, float]] = []
        seen_ik: set[str] = set()
        for pos in order.tolist():
            g_idx = int(cand_idx[pos])
            ik = str(self.ik14[g_idx])
            if not ik or ik in excl or ik in seen_ik:
                continue
            seen_ik.add(ik)
            out.append((str(self.smiles[g_idx]), ik, float(self.mass[g_idx]), float(tot[pos])))
            if len(out) >= top_k:
                break
        return out


def _cut_vocab_chunk(smiles_list: list[str]) -> Counter[tuple[str, str, int]]:
    cnt: Counter[tuple[str, str, int]] = Counter()
    for smi in smiles_list:
        if not smi or len(smi) > 140:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() > 60:
            continue
        seen_sub: set[tuple[str, str, int]] = set()
        for b in mol.GetBonds():
            if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
                continue
            if b.GetBeginAtom().GetAtomicNum() <= 1 or b.GetEndAtom().GetAtomicNum() <= 1:
                continue
            for c in gen_cuts.cut(mol, bonds=(b.GetIdx(),)):
                sub = c.subs[0]
                n_sub = c.n_subs[0]
                sf = c.sub_formulas[0]
                if 1 <= n_sub <= 14 and sub != gen_cuts.HYDROGEN:
                    seen_sub.add((sf, sub, n_sub))
        for item in seen_sub:
            cnt[item] += 1
    return cnt


def _clean_fit_and_coco_smiles(held_fold: int, max_fit: int = 120_000, max_coco: int = 150_000) -> list[str]:
    from casmi.pipeline.crossfit import roster

    folds = pl.read_parquet(ROOT / "data/tmp/crossfit_20261212/folds.parquet", columns=["mol_id", "fold", "buffer"])
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key", "smiles"])
    bit = 1 << int(held_fold)
    excl_df = folds.filter((pl.col("fold") == int(held_fold)) | ((pl.col("buffer") & bit) != 0)).join(struct, on="mol_id")
    excl_keys = set(excl_df["key"].drop_nulls().to_list())
    excl_keys |= set(roster.load().filter(pl.col("absent"))["key"].drop_nulls().to_list())
    fit = folds.filter((pl.col("fold") != int(held_fold)) & ((pl.col("buffer") & bit) == 0)).join(struct, on="mol_id")
    fit_smis = fit.filter(~pl.col("key").is_in(list(excl_keys)))["smiles"].drop_nulls().unique().to_list()[:max_fit]

    coco_smis: list[str] = []
    b_idx = analog_bridge.AnalogBridgeIndex(workers=4)
    keep = np.flatnonzero(b_idx.source == 1)
    for idx in keep.tolist():
        if str(b_idx.ik14[idx]) not in excl_keys:
            s = str(b_idx.smiles[idx])
            if s:
                coco_smis.append(s)
                if len(coco_smis) >= max_coco:
                    break
    return list(dict.fromkeys(fit_smis + coco_smis))


def load_or_build_rgroup_vocab(
    *,
    cache_path: Path = DEFAULT_VOCAB_CACHE,
    held_fold: int = 0,
    min_count: int = 8,
    max_per_formula: int = 12,
    workers: int = 16,
    force_rebuild: bool = False,
) -> dict[str, list[tuple[str, int, int]]]:
    if not force_rebuild and cache_path.is_file():
        df = pl.read_parquet(cache_path)
    else:
        t0 = time.time()
        smis = _clean_fit_and_coco_smiles(held_fold, max_fit=120_000, max_coco=150_000)
        chunks = [smis[i : i + 4000] for i in range(0, len(smis), 4000)]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            parts = list(ex.map(_cut_vocab_chunk, chunks))
        total: Counter[tuple[str, str, int]] = Counter()
        for p in parts:
            total.update(p)
        rows = [
            {"formula": sf, "sub": sub, "n_sub": n_sub, "count": cnt}
            for (sf, sub, n_sub), cnt in total.items()
            if cnt >= min_count
        ]
        df = pl.DataFrame(rows).sort(["formula", "count", "sub"], descending=[False, True, False])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(cache_path)
        print(f"[RGroupVocab] built {df.height:,} substituents from {len(smis):,} fit mols in {time.time() - t0:.1f}s", flush=True)

    vocab: dict[str, list[tuple[str, int, int]]] = {}
    for f, sub, n_sub, cnt in df.select("formula", "sub", "n_sub", "count").iter_rows():
        lst = vocab.setdefault(str(f), [])
        if len(lst) < max_per_formula:
            lst.append((str(sub), int(n_sub), int(cnt)))
    return vocab


def formula_vec_to_hill(vec: np.ndarray) -> str:
    return hill({ELEMENTS[i]: int(vec[i]) for i in range(len(ELEMENTS)) if int(vec[i]) > 0})


def expand_rgroup_exchange(
    seed_smiles: list[str],
    target_formulas: list[str],
    vocab: dict[str, list[tuple[str, int, int]]],
    *,
    max_out: int = 96,
    compute_keys: bool = True,
) -> list[tuple[str, str, str]]:
    seen_smi: set[str] = set()
    out: list[tuple[str, str, str]] = []
    for smi in seed_smiles:
        if not smi or len(smi) > 320:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() > 128:
            continue
        bonds, _ = gen_cuts.sites(mol)
        raw_cuts = [c for b in bonds for c in gen_cuts.cut(mol, bonds=(b,))]
        cut_tuples = list(dict.fromkeys((c.core, c.subs[0], c.n_core, c.core_formula) for c in raw_cuts))
        for tf in target_formulas:
            em = gen_cuts.emitted(cut_tuples, vocab, tf)
            for (core, sub), _ in sorted(em.items(), key=lambda kv: -kv[1])[:16]:
                prod = gen_cuts.couple(core, (sub,))
                if not prod or prod in seen_smi:
                    continue
                seen_smi.add(prod)
                out.append((prod, prod, f"exchange:{tf}"))
                if len(out) >= max_out:
                    break
            if len(out) >= max_out:
                break
        if len(out) >= max_out:
            break
    if not compute_keys:
        return out
    by_key: dict[str, tuple[str, str, str]] = {}
    for prod, _, tag in out:
        mk = metric_key(prod)
        if not mk:
            continue
        k = mk.decode() if isinstance(mk, bytes) else str(mk)
        if k not in by_key:
            by_key[k] = (prod, k, tag)
    return list(by_key.values())


_M2_MOVE_GEN = None


def _rank_move_products(
    smis: set[str] | list[str],
    q_m2_unit: np.ndarray | None,
    limit: int,
) -> list[str]:
    global _M2_MOVE_GEN
    if limit <= 0 or not smis:
        return []
    uniq = sorted(smis) if isinstance(smis, set) else list(dict.fromkeys(smis))
    if q_m2_unit is None or len(uniq) <= limit:
        return uniq[:limit]
    if _M2_MOVE_GEN is None:
        _M2_MOVE_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    scored: list[tuple[float, str]] = []
    for gs in uniq:
        mol = Chem.MolFromSmiles(gs)
        if mol is None:
            continue
        raw = _M2_MOVE_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
        bits = raw.reshape(256, 8)[:, ::-1].reshape(2048)
        nb = float(bits.sum())
        sc = float(bits @ q_m2_unit) / (nb**0.5) if nb > 0.0 else 0.0
        scored.append((sc, gs))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [gs for _, gs in scored[:limit]]


def _move_applicable(edit_name: str, atoms_present: frozenset[str]) -> bool:
    if edit_name == "move:fluoro":
        return "F" in atoms_present
    if edit_name == "move:chloro":
        return "Cl" in atoms_present
    if edit_name in ("move:amino", "move:ring_N"):
        return "N" in atoms_present
    if edit_name in (
        "move:hydroxyl",
        "move:methoxy",
        "move:acetyl",
        "move:hexose",
        "move:deoxyhexose",
        "move:pentose",
        "move:glucuronide",
        "move:formyl",
        "move:hydroxymethyl",
        "move:carboxyl",
        "move:carbonyl",
        "move:swap_O_groups",
        "move:tiglyl",
        "move:coumaroyl",
        "move:caffeoyl",
        "move:feruloyl",
        "move:galloyl",
    ):
        return "O" in atoms_present
    return True


def expand_isomer_moves(
    seed_smiles: list[str],
    *,
    max_per_seed: int = 16,
    max_out: int = 64,
    compute_keys: bool = True,
    q_m2_unit: np.ndarray | None = None,
) -> list[tuple[str, str, str]]:
    seen_smi: set[str] = set()
    out: list[tuple[str, str]] = []
    for smi in seed_smiles:
        if not smi or len(smi) > 320:
            continue
        smol = Chem.MolFromSmiles(smi)
        if smol is None or smol.GetNumHeavyAtoms() > 128:
            continue
        atoms_p = frozenset(a.GetSymbol() for a in smol.GetAtoms())
        seed_cands: dict[str, str] = {}
        for e in MOVE_EDITS:
            if not _move_applicable(e.name, atoms_p):
                continue
            outs = analog_edits.apply_extended_edit(smi, e)
            for gs in _rank_move_products(outs, q_m2_unit, max_per_seed):
                if gs not in seen_smi and gs not in seed_cands:
                    seed_cands[gs] = e.name
        ranked_seed = _rank_move_products(list(seed_cands.keys()), q_m2_unit, max_per_seed)
        for gs in ranked_seed:
            seen_smi.add(gs)
            out.append((gs, seed_cands[gs]))
            if len(out) >= max_out:
                break
        if len(out) >= max_out:
            break
    if not compute_keys:
        return [(gs, gs, ename) for gs, ename in out]
    by_key: dict[str, tuple[str, str, str]] = {}
    for gs, ename in out:
        mk = metric_key(gs)
        if not mk:
            continue
        k = mk.decode() if isinstance(mk, bytes) else str(mk)
        if k not in by_key:
            by_key[k] = (gs, k, ename)
    return list(by_key.values())


def is_derivative_seed_leak(
    seed_smiles: str,
    truth_smiles: str,
    edit_kind: str,
    *,
    truth_mol: Chem.Mol | None = None,
) -> bool:
    if not seed_smiles or (truth_mol is None and not truth_smiles):
        return False
    if edit_kind == "detach":
        s_mol = Chem.MolFromSmiles(seed_smiles)
        t_mol = truth_mol if truth_mol is not None else Chem.MolFromSmiles(truth_smiles)
        if s_mol is not None and t_mol is not None and s_mol.HasSubstructMatch(t_mol):
            return True
    return False


def top_partner_specs(
    bank: dict[tuple[str, str], list[tuple[str, int, int]]],
    *,
    per_role: dict[str, int] | None = None,
) -> list[tuple[str, str, np.ndarray]]:
    limits = per_role or {"glycosyl": 32, "acid": 32, "alcohol": 16, "amine": 16}
    by_role: dict[str, list[tuple[int, str]]] = {}
    for (role, fstr), entries in bank.items():
        if role not in limits:
            continue
        tot = sum(int(e[2]) for e in entries)
        by_role.setdefault(role, []).append((tot, fstr))
    out: list[tuple[str, str, np.ndarray]] = []
    for role, lim in limits.items():
        items = sorted(by_role.get(role, ()), key=lambda x: (-x[0], x[1]))[:lim]
        for _tot, fstr in items:
            with contextlib.suppress(Exception):
                fv = np.asarray(formula_vector(parse_formula(fstr)), dtype=np.int16)
                if int(fv[0]) > 0:
                    out.append((role, fstr, fv))
    return out


_DISC_ROLES = {d.name: (d.e_role, d.n_role) for d in gen_couple.DISCONNECTIONS}


def _partner_bank_chunk(smiles_list: list[str]) -> Counter[tuple[str, str, str, int]]:
    cnt: Counter[tuple[str, str, str, int]] = Counter()
    for smi in smiles_list:
        if not smi or len(smi) > 160:
            continue
        seen: set[tuple[str, str, str, int]] = set()
        for kind, e_smi, e_site, n_smi, n_site in gen_couple.hydrolyse(smi):
            e_role, n_role = _DISC_ROLES[kind]
            for role, fsmi, site in ((e_role, e_smi, e_site), (n_role, n_smi, n_site)):
                m = Chem.MolFromSmiles(fsmi)
                if m is None or m.GetNumHeavyAtoms() < 2 or m.GetNumHeavyAtoms() > 40:
                    continue
                with contextlib.suppress(Exception):
                    fstr = rdMolDescriptors.CalcMolFormula(m)
                    seen.add((role, fstr, fsmi, int(site)))
        for item in seen:
            cnt[item] += 1
    return cnt


def load_or_build_partner_bank(
    *,
    cache_path: Path = DEFAULT_PARTNER_CACHE,
    held_fold: int = 0,
    min_count: int = 3,
    max_per_formula: int = 16,
    workers: int = 16,
    force_rebuild: bool = False,
) -> dict[tuple[str, str], list[tuple[str, int, int]]]:
    if not force_rebuild and cache_path.is_file():
        df = pl.read_parquet(cache_path)
    else:
        t0 = time.time()
        smis = _clean_fit_and_coco_smiles(held_fold, max_fit=120_000, max_coco=150_000)
        chunks = [smis[i : i + 4000] for i in range(0, len(smis), 4000)]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            parts = list(ex.map(_partner_bank_chunk, chunks))
        total: Counter[tuple[str, str, str, int]] = Counter()
        for p in parts:
            total.update(p)
        rows = [
            {"role": role, "formula": fstr, "smiles": fsmi, "site": site, "count": cnt}
            for (role, fstr, fsmi, site), cnt in total.items()
            if cnt >= min_count
        ]
        df = pl.DataFrame(rows).sort(["role", "formula", "count", "smiles"], descending=[False, False, True, False])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(cache_path)
        print(f"[PartnerBank] built {df.height:,} partners from {len(smis):,} fit mols in {time.time() - t0:.1f}s", flush=True)

    bank: dict[tuple[str, str], list[tuple[str, int, int]]] = {}
    for role, fstr, fsmi, site, cnt in df.select("role", "formula", "smiles", "site", "count").iter_rows():
        lst = bank.setdefault((str(role), str(fstr)), [])
        if len(lst) < max_per_formula:
            lst.append((str(fsmi), int(site), int(cnt)))
    return bank


def expand_retrosynthetic_couple(
    seed_smiles: list[str],
    target_formula_vecs: list[np.ndarray],
    bank: dict[tuple[str, str], list[tuple[str, int, int]]],
    *,
    max_out: int = 64,
    compute_keys: bool = True,
) -> list[tuple[str, str, str]]:
    h2o = gen_couple.H2O.astype(np.int16)
    seen_smi: set[str] = set()
    out: list[tuple[str, str, str]] = []
    t_vecs = [np.asarray(v, dtype=np.int16) for v in target_formula_vecs]
    for smi in seed_smiles:
        if not smi or len(smi) > 320:
            continue
        discs = gen_couple.hydrolyse(smi)
        if not discs:
            continue
        for kind, e_smi, e_site, n_smi, n_site in discs:
            e_role, n_role = _DISC_ROLES[kind]
            em = Chem.MolFromSmiles(e_smi)
            nm = Chem.MolFromSmiles(n_smi)
            if em is None or nm is None:
                continue
            try:
                fe = np.asarray(formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(em))), dtype=np.int16)
                fn = np.asarray(formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(nm))), dtype=np.int16)
            except Exception:
                continue
            for tf in t_vecs:
                req_n = tf + h2o - fe
                if req_n.min() >= 0 and int(req_n[0]) > 0:
                    f_req_n = formula_vec_to_hill(req_n)
                    for cand_n, cand_n_site, _ in bank.get((n_role, f_req_n), ())[:8]:
                        if cand_n == n_smi:
                            continue
                        prod = gen_couple.couple(e_smi, e_site, cand_n, cand_n_site)
                        if prod and prod not in seen_smi:
                            seen_smi.add(prod)
                            out.append((prod, prod, f"couple:{kind}:n"))
                            if len(out) >= max_out:
                                break
                if len(out) >= max_out:
                    break
                req_e = tf + h2o - fn
                if req_e.min() >= 0 and int(req_e[0]) > 0:
                    f_req_e = formula_vec_to_hill(req_e)
                    for cand_e, cand_e_site, _ in bank.get((e_role, f_req_e), ())[:8]:
                        if cand_e == e_smi:
                            continue
                        prod = gen_couple.couple(cand_e, cand_e_site, n_smi, n_site)
                        if prod and prod not in seen_smi:
                            seen_smi.add(prod)
                            out.append((prod, prod, f"couple:{kind}:e"))
                            if len(out) >= max_out:
                                break
                if len(out) >= max_out:
                    break
            if len(out) >= max_out:
                break
        if len(out) >= max_out:
            break
    if not compute_keys:
        return out
    by_key: dict[str, tuple[str, str, str]] = {}
    for prod, _, tag in out:
        mk = metric_key(prod)
        if not mk:
            continue
        k = mk.decode() if isinstance(mk, bytes) else str(mk)
        if k not in by_key:
            by_key[k] = (prod, k, tag)
    return list(by_key.values())


_DIRECT_COUPLE_PAIRS = (
    ("alcohol", "glycosyl", "acetal"),
    ("alcohol", "acid", "ester"),
    ("amine", "acid", "amide"),
    ("acid", "alcohol", "ester"),
    ("acid", "amine", "amide"),
    ("glycosyl", "alcohol", "acetal"),
)


def expand_direct_couple(
    seed_smiles: list[str],
    target_formula_vecs: list[np.ndarray],
    bank: dict[tuple[str, str], list[tuple[str, int, int]]],
    *,
    max_out: int = 128,
    max_per_seed: int = 12,
    compute_keys: bool = True,
) -> list[tuple[str, str, str]]:
    h2o = gen_couple.H2O.astype(np.int16)
    seen_smi: set[str] = set()
    out: list[tuple[str, str, str]] = []
    t_vecs = [np.asarray(v, dtype=np.int16) for v in target_formula_vecs]
    for smi in seed_smiles:
        if not smi or len(smi) > 320:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() > 128:
            continue
        try:
            fs = np.asarray(formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(mol))), dtype=np.int16)
        except Exception:
            continue
        req_hills: list[str] = []
        for tf in t_vecs:
            req = tf + h2o - fs
            if req.min() >= 0 and int(req[0]) > 0:
                req_hills.append(formula_vec_to_hill(req))
        if not req_hills:
            continue
        emitted_seed = 0
        for seed_role, partner_role, kind in _DIRECT_COUPLE_PAIRS:
            has_partner = any((partner_role, fh) in bank for fh in req_hills)
            if not has_partner:
                continue
            sites = gen_couple.role_sites(smi, seed_role)
            if not sites:
                continue
            for fh in req_hills:
                for p_smi, p_site, _ in bank.get((partner_role, fh), ())[:8]:
                    for s_site in sites[:6]:
                        if seed_role in ("acid", "glycosyl"):
                            prod = gen_couple.couple(smi, s_site, p_smi, p_site)
                        else:
                            prod = gen_couple.couple(p_smi, p_site, smi, s_site)
                        if prod and prod not in seen_smi:
                            seen_smi.add(prod)
                            out.append((prod, prod, f"dcouple:{kind}"))
                            emitted_seed += 1
                            if emitted_seed >= max_per_seed or len(out) >= max_out:
                                break
                    if emitted_seed >= max_per_seed or len(out) >= max_out:
                        break
                if emitted_seed >= max_per_seed or len(out) >= max_out:
                    break
            if emitted_seed >= max_per_seed or len(out) >= max_out:
                break
        if len(out) >= max_out:
            break
    if not compute_keys:
        return out
    by_key: dict[str, tuple[str, str, str]] = {}
    for prod, _, tag in out:
        mk = metric_key(prod)
        if not mk:
            continue
        k = mk.decode() if isinstance(mk, bytes) else str(mk)
        if k not in by_key:
            by_key[k] = (prod, k, tag)
    return list(by_key.values())
