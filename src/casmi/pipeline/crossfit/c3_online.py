from __future__ import annotations

import contextlib
import importlib
import inspect
import math
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from casmi.core.chem import formula_vector, metric_key, parse_formula
from casmi.core.runtime import deadline_exceeded, shard_workers
from casmi.pipeline.crossfit import (
    analog_edits,
    analog_score,
    c3_guided,
    c3_prior,
    c3_pseudo_ms3,
    c3_pubchem_guided,
    c3_site_score,
)

ONLINE_C3_SCHEMA = "casmi.c3_online.v1"
RGROUP_VOCAB_FILENAMES: tuple[str, ...] = ("rgroup_vocab.parquet", "rgroup_vocab_f0clean_v2.parquet")
PARTNER_BANK_FILENAMES: tuple[str, ...] = ("partner_bank.parquet", "couple_partner_bank_f0clean_v2.parquet")
_M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=65536)
def _fast_ik14(smi: str) -> str:
    if not smi:
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    Chem.RemoveStereochemistry(mol)
    try:
        return str(Chem.MolToInchiKey(mol))[:14]
    except (ValueError, RuntimeError):
        return ""


@lru_cache(maxsize=65536)
def _canon_metric_key(smi: str) -> str:
    if not smi:
        return ""
    mk = metric_key(smi)
    if isinstance(mk, bytes):
        return mk.decode("utf-8")
    return mk or _fast_ik14(smi) or smi


def _pack_m2_u64(smiles_list: list[str]) -> np.ndarray:
    out = np.zeros((len(smiles_list), 32), dtype=np.uint64)
    for i, smi in enumerate(smiles_list):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is not None and mol.GetNumAtoms() > 0:
            out[i] = np.packbits(_M2_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)).view(np.uint64)
    return out


def load_rgroup_vocab_parquet(
    path: Path,
    *,
    max_per_formula: int = 12,
) -> dict[str, list[tuple[str, int, int]]]:
    df = pl.read_parquet(path)
    vocab: dict[str, list[tuple[str, int, int]]] = {}
    for f, sub, n_sub, cnt in df.select("formula", "sub", "n_sub", "count").iter_rows():
        lst = vocab.setdefault(str(f), [])
        if len(lst) < max_per_formula:
            lst.append((str(sub), int(n_sub), int(cnt)))
    return vocab


def load_partner_bank_parquet(
    path: Path,
    *,
    max_per_formula: int = 16,
) -> dict[tuple[str, str], list[tuple[str, int, int]]]:
    df = pl.read_parquet(path)
    bank: dict[tuple[str, str], list[tuple[str, int, int]]] = {}
    for role, fstr, fsmi, site, cnt in df.select("role", "formula", "smiles", "site", "count").iter_rows():
        lst = bank.setdefault((str(role), str(fstr)), [])
        if len(lst) < max_per_formula:
            lst.append((str(fsmi), int(site), int(cnt)))
    return bank


def resolve_c3_vocab_paths(
    search_dirs: list[Path],
    vocab_dir: str | Path | None = None,
) -> tuple[Path | None, Path | None]:
    candidates: list[Path] = []
    if vocab_dir is not None and str(vocab_dir):
        vp = Path(vocab_dir)
        if vp.is_absolute():
            candidates.append(vp)
        else:
            for base in search_dirs:
                candidates.append(base / vp)
            candidates.append(vp)
    for base in search_dirs:
        candidates.append(base / "c3_vocab")
        candidates.append(base)
    seen: set[Path] = set()
    uniq_dirs: list[Path] = []
    for d in candidates:
        if d.is_dir():
            rd = d.resolve()
            if rd not in seen:
                seen.add(rd)
                uniq_dirs.append(d)
    vocab_p: Path | None = None
    bank_p: Path | None = None
    for d in uniq_dirs:
        if vocab_p is None:
            for name in RGROUP_VOCAB_FILENAMES:
                p = d / name
                if p.is_file():
                    vocab_p = p
                    break
        if bank_p is None:
            for name in PARTNER_BANK_FILENAMES:
                p = d / name
                if p.is_file():
                    bank_p = p
                    break
        if vocab_p is not None and bank_p is not None:
            break
    return vocab_p, bank_p


def should_run_c3(
    c1_s1: float,
    cat_top1_iso: float | None,
    *,
    cat_top1_ll_gen: float | None = None,
    gate_c1_max: float = 0.75,
    gate_iso_max: float = 2.0,
    gate_ll_gen_max: float = 0.75,
    gate_iso_metric: str = "ll_gen",
) -> bool:
    if math.isfinite(float(c1_s1)) and float(c1_s1) >= float(gate_c1_max):
        return False
    if (
        gate_iso_metric == "ll_gen"
        and cat_top1_ll_gen is not None
        and math.isfinite(float(cat_top1_ll_gen))
    ):
        return float(cat_top1_ll_gen) < float(gate_ll_gen_max)
    return not (
        cat_top1_iso is not None
        and math.isfinite(float(cat_top1_iso))
        and float(cat_top1_iso) >= float(gate_iso_max)
    )


def _normalize_extra_candidates(raw_items: object) -> list[tuple[str, str, float]]:
    if not raw_items:
        return []
    out: list[tuple[str, str, float]] = []
    for item in raw_items:
        if isinstance(item, str):
            if item:
                out.append((item, "extra", 0.0))
        elif isinstance(item, dict):
            smi = str(item.get("smiles") or "")
            if smi:
                route = str(item.get("route") or "extra")
                pms3 = float(item.get("pms3") or 0.0)
                out.append((smi, route, pms3 if math.isfinite(pms3) else 0.0))
        elif isinstance(item, (tuple, list)) and len(item) >= 1:
            smi = str(item[0] or "")
            if smi:
                route = str(item[1]) if len(item) >= 2 and item[1] else "extra"
                pms3 = float(item[2]) if len(item) >= 3 and item[2] is not None else 0.0
                out.append((smi, route, pms3 if math.isfinite(pms3) else 0.0))
    return out


def _clear_cuda_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextlib.contextmanager
def _staged_model(model: object | None, device: torch.device, stage_gpu: bool):
    if model is None or not stage_gpu or device.type != "cuda":
        yield model
        return
    to_fn = getattr(model, "to", None)
    if callable(to_fn):
        to_fn(device)
    try:
        yield model
    finally:
        if callable(to_fn):
            to_fn(torch.device("cpu"))
        _clear_cuda_cache(device)


def _select_candidate_formulas(
    qm: float,
    formula_u: torch.Tensor | None,
    formula_mod: object | None,
    formula_w: float,
    group_mass_sorted: np.ndarray | None,
    group_mass_ord: np.ndarray | None,
    group_formula: np.ndarray | None,
    guided_smis: list[str],
    device: torch.device,
    *,
    top_k: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    f_map: dict[tuple[int, ...], np.ndarray] = {}
    if np.isfinite(qm) and qm > 0.0 and group_mass_sorted is not None and group_formula is not None and len(group_mass_sorted) > 0:
        tol = max(0.015, 15e-6 * max(abs(qm), 200.0))
        lo = int(np.searchsorted(group_mass_sorted, qm - tol, "left"))
        hi = int(np.searchsorted(group_mass_sorted, qm + tol, "right"))
        if hi > lo:
            gids = (
                group_mass_ord[lo:hi]
                if group_mass_ord is not None
                else np.arange(lo, hi, dtype=np.int64)
            )
            if len(gids) > 256:
                masses_win = group_mass_sorted[lo:hi]
                closest = np.argsort(np.abs(masses_win - qm), kind="mergesort")[:256]
                gids = gids[closest]
            for fv in group_formula[gids]:
                if int(fv[0]) > 0 and int(fv.sum()) > int(fv[1]):
                    f_map[tuple(fv.tolist())] = np.asarray(fv, dtype=np.int16)
    for smi in guided_smis[:12]:
        with contextlib.suppress(Exception):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                fv = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(mol)))
                if int(fv[0]) > 0:
                    f_map[tuple(fv.tolist())] = np.asarray(fv, dtype=np.int16)
    if not f_map:
        return np.zeros((0, 16), dtype=np.int16), np.zeros(0, dtype=np.float32)
    f_arr = np.vstack(list(f_map.values())).astype(np.int16)
    if formula_u is not None and formula_mod is not None and formula_w != 0.0:
        with torch.no_grad():
            f_t = torch.from_numpy(f_arr).to(device)
            u_t = formula_u.to(device)
            ll = (formula_w * formula_mod.loglik(u_t[None, None], f_t[None]).squeeze(0).float()).cpu().numpy()
        ord_f = np.argsort(-ll)[:top_k]
        return f_arr[ord_f], ll[ord_f].astype(np.float32)
    return f_arr[:top_k], np.zeros(min(len(f_arr), top_k), dtype=np.float32)


class OnlineC3Engine:
    def __init__(
        self,
        assets: object,
        *,
        vocab: dict[str, list[tuple[str, int, int]]] | None = None,
        bank: dict[tuple[str, str], list[tuple[str, int, int]]] | None = None,
        vocab_path: Path | None = None,
        bank_path: Path | None = None,
        pubchem_index: c3_pubchem_guided.PubChemFormulaIndex | None = None,
        use_pubchem: bool = True,
        use_pubchem_2edit: bool = True,
        pubchem_large_group_limit: int = c3_pubchem_guided.DEFAULT_ONLINE_LARGE_GROUP_LIMIT,
        gate_c1_max: float = 0.75,
        gate_iso_max: float = 2.0,
        gate_ll_gen_max: float = 0.75,
        gate_iso_metric: str = "ll_gen",
        max_iso_cands: int = 48,
        batch_size: int = 64,
        workers: int | None = None,
        extra_candidates_fn: Callable[[dict, dict], list] | None = None,
        extra_candidates_model: object | None = None,
    ) -> None:
        if gate_iso_metric not in ("ll_gen", "score"):
            raise ValueError(f"gate_iso_metric must be 'll_gen' or 'score', got {gate_iso_metric!r}")
        self.assets = assets
        self.device: torch.device = getattr(assets, "device", torch.device("cpu"))
        self.gate_c1_max = float(gate_c1_max)
        self.gate_iso_max = float(gate_iso_max)
        self.gate_ll_gen_max = float(gate_ll_gen_max)
        self.gate_iso_metric = str(gate_iso_metric)
        self.max_iso_cands = int(max_iso_cands)
        self.batch_size = max(int(batch_size), 1)
        self.workers = shard_workers(4) if workers is None else max(int(workers), 1)
        self.use_pubchem_2edit = bool(use_pubchem_2edit)
        self.pubchem_large_group_limit = int(pubchem_large_group_limit)
        self.extra_candidates_fn = extra_candidates_fn
        self.extra_candidates_model = extra_candidates_model

        if vocab is not None:
            self.vocab = vocab
        elif vocab_path is not None and Path(vocab_path).is_file():
            self.vocab = load_rgroup_vocab_parquet(Path(vocab_path))
        else:
            self.vocab = {}

        if bank is not None:
            self.bank = bank
        elif bank_path is not None and Path(bank_path).is_file():
            self.bank = load_partner_bank_parquet(Path(bank_path))
        else:
            self.bank = {}

        self._pms3_specs = (
            (
                c3_pseudo_ms3.clean_partner_specs(self.bank)
                + c3_pseudo_ms3.composite_partner_specs(self.bank)
                + c3_pseudo_ms3.edit_conjugate_specs()
            )
            if self.bank
            else c3_pseudo_ms3.edit_conjugate_specs()
        )
        self._pc_partner_specs = c3_guided.top_partner_specs(self.bank) if self.bank else []
        self._edit_by_name = {e.name: e for e in analog_edits.ALL_EDITS}

        analog_index = getattr(assets, "analog_index", None)
        self._pms3_index: c3_pseudo_ms3.AnalogPseudoMS3Index | None = (
            c3_pseudo_ms3.AnalogPseudoMS3Index(analog_index)
            if (analog_index is not None and hasattr(analog_index, "by_pol"))
            else None
        )
        self._ref_smiles: dict[str, str] = (
            dict(getattr(analog_index, "ref_smiles", {})) if analog_index is not None else {}
        )

        cat = getattr(assets, "cat", None)
        store_smi = getattr(assets, "store_smi", None)
        self._group_formula: np.ndarray | None = None
        self._group_mass_sorted: np.ndarray | None = None
        self._group_mass_ord: np.ndarray | None = None
        if cat is not None and getattr(cat, "group_formula", None) is not None and getattr(cat, "group_mass", None) is not None:
            self._group_formula = np.asarray(cat.group_formula, dtype=np.int16)
            gm = np.asarray(cat.group_mass, dtype=np.float64)
            if len(gm) <= 1 or bool(np.all(gm[:-1] <= gm[1:])):
                self._group_mass_sorted = gm
                self._group_mass_ord = None
            else:
                ord_m = np.argsort(gm, kind="mergesort")
                self._group_mass_sorted = gm[ord_m]
                self._group_mass_ord = ord_m

        if pubchem_index is not None:
            self.pubchem_index: c3_pubchem_guided.PubChemFormulaIndex | None = pubchem_index
        elif (
            use_pubchem
            and cat is not None
            and store_smi is not None
            and getattr(cat, "fp", None) is not None
            and getattr(cat, "group_formula", None) is not None
            and getattr(cat, "group_off", None) is not None
        ):
            self.pubchem_index = c3_pubchem_guided.PubChemFormulaIndex.from_catalogue(
                cat,
                store_smi=store_smi,
                default_large_group_limit=self.pubchem_large_group_limit,
            )
        else:
            self.pubchem_index = None

    def should_run(
        self,
        c1_s1: float,
        cat_top1_iso: float | None,
        *,
        cat_top1_ll_gen: float | None = None,
    ) -> bool:
        return should_run_c3(
            c1_s1,
            cat_top1_iso,
            cat_top1_ll_gen=cat_top1_ll_gen,
            gate_c1_max=self.gate_c1_max,
            gate_iso_max=self.gate_iso_max,
            gate_ll_gen_max=self.gate_ll_gen_max,
            gate_iso_metric=self.gate_iso_metric,
        )

    def _expand_single(
        self,
        mid: str,
        qm: float,
        q_scans: list[dict],
        guided_smis: list[str],
        top_formulas: list[str],
        top_fvecs: list[np.ndarray],
        pms3_cores: list[tuple[str, str, str, float]],
        pc_seeds: list[tuple[str, str, analog_edits.Edit]],
        pc_seeds2: list[tuple[str, str, str, str]],
        pc_scafs: list[str],
        pc_cores: list[tuple[str, str, str, float]],
        spec_seeds: list[tuple[str, str, float, float]],
        rlist: list[dict],
        excl_m: set[str],
        q_m2: np.ndarray | None,
        formula_u_np: np.ndarray | None,
        extra_fn: Callable[[dict, dict], list] | None,
    ) -> list[tuple[str, str, str, float]]:
        by_smi: dict[str, tuple[str, float]] = {}

        if pms3_cores:
            for gs, _csmi, tag, psim in c3_pseudo_ms3.couple_targeted_cores(
                pms3_cores, self.bank, max_out=128, max_per_core=16, max_partners=3
            ):
                prev = by_smi.get(gs)
                if prev is None or psim > prev[1]:
                    by_smi[gs] = (tag, float(psim))

        if self.bank and pc_cores:
            for gs, _csmi, tag, _psim in c3_pseudo_ms3.couple_targeted_cores(
                pc_cores, self.bank, max_out=64, max_per_core=8, max_partners=3
            ):
                if gs not in by_smi:
                    by_smi[gs] = (f"dcouple:{tag}", 0.0)

        n_pc = 0
        for smi, _p_ik, edit in pc_seeds:
            if n_pc >= 160:
                break
            for gs in sorted(analog_edits.apply_extended_edit(smi, edit))[:12]:
                if gs not in by_smi:
                    by_smi[gs] = (f"pc1:{edit.name}", 0.0)
                    n_pc += 1
                    if n_pc >= 160:
                        break

        n_pc2 = 0
        for smi, _p_ik, e1, e2 in pc_seeds2:
            if n_pc2 >= 96 or not smi:
                break
            for gs in analog_edits.apply_named_2edit(smi, e1, e2, max_mid=8, max_out=12):
                if gs not in by_smi:
                    by_smi[gs] = (f"pc2:{e1}+{e2}", 0.0)
                    n_pc2 += 1
                    if n_pc2 >= 96:
                        break

        tol = max(0.015, 15e-6 * max(abs(qm), 200.0)) if np.isfinite(qm) else 0.015
        n_spec = 0
        for s_idx, (_rk, smi, ref_nm, sim_j) in enumerate(spec_seeds):
            if not np.isfinite(qm) or n_spec >= 160:
                break
            dm = qm - ref_nm
            for e in analog_edits.ALL_EDITS:
                if abs(e.mass - dm) > tol:
                    continue
                if e.kind == "move" and len(smi) > 120:
                    continue
                for gs in sorted(analog_edits.apply_extended_edit(smi, e))[:12]:
                    if gs not in by_smi:
                        by_smi[gs] = (f"spec:{e.name}", 0.0)
                        n_spec += 1
            if s_idx < 6 and sim_j >= 0.30:
                for gs, tag in analog_edits.apply_targeted_2edits(smi, dm, tol, max_mid=8, max_out=24):
                    if gs not in by_smi:
                        by_smi[gs] = (f"spec2:{tag}", 0.0)

        move_seeds = list(dict.fromkeys(pc_scafs[:8] + guided_smis[:6]))
        for gs, _, ename in c3_guided.expand_isomer_moves(move_seeds, max_per_seed=10, max_out=40, compute_keys=False):
            if gs not in by_smi:
                by_smi[gs] = (f"gmove:{ename}", 0.0)

        sw_seeds = list(dict.fromkeys(pc_scafs[:4] + guided_smis[:4]))
        sw_refs = list(dict.fromkeys(pc_scafs[:8] + guided_smis[:6]))
        if sw_seeds:
            for gs, tag in c3_site_score.expand_graph_switches(sw_seeds, sw_refs, max_per_seed=6, max_out=32):
                if gs not in by_smi:
                    by_smi[gs] = (f"pcswitch:{tag}", 0.0)

        if self.vocab and top_formulas:
            ex_seeds = list(
                dict.fromkeys(
                    pc_scafs[:8]
                    + guided_smis[:6]
                    + [s[0] for s in pc_seeds[:10]]
                    + [s[1] for s in spec_seeds[:6]]
                )
            )
            for gs, _, tag in c3_guided.expand_rgroup_exchange(
                ex_seeds, top_formulas[:6], self.vocab, max_out=64, compute_keys=False
            ):
                if gs not in by_smi:
                    by_smi[gs] = (tag, 0.0)

        if self.bank and top_fvecs:
            cp_seeds = list(
                dict.fromkeys(
                    pc_scafs[:8]
                    + guided_smis[:6]
                    + [s[0] for s in pc_seeds[:10]]
                    + [s[1] for s in spec_seeds[:6]]
                )
            )
            for gs, _, tag in c3_guided.expand_retrosynthetic_couple(
                cp_seeds, top_fvecs[:6], self.bank, max_out=64, compute_keys=False
            ):
                if gs not in by_smi:
                    by_smi[gs] = (tag, 0.0)
            dc_seeds = list(dict.fromkeys([s[0] for s in pc_seeds[:16]] + [s[1] for s in spec_seeds[:6]]))
            for gs, _, tag in c3_guided.expand_direct_couple(
                dc_seeds, top_fvecs[:6], self.bank, max_out=64, max_per_seed=8, compute_keys=False
            ):
                if gs not in by_smi:
                    by_smi[gs] = (tag, 0.0)

        if extra_fn is not None:
            bag_ctx = {
                "molecule_id": mid,
                "query_mass": qm,
                "scans": q_scans,
                "top_formulas": top_formulas,
                "top_formula_vecs": top_fvecs,
                "cat_top_smiles": guided_smis,
                "bit_query": q_m2,
                "formula_u": formula_u_np,
            }
            seeds_ctx = {
                "spec_seeds": spec_seeds,
                "pms3_cores": pms3_cores,
                "pc_seeds": pc_seeds,
                "pc_seeds2": pc_seeds2,
                "pc_scafs": pc_scafs,
                "pc_cores": pc_cores,
                "analog_neighbors": rlist,
                "exclude_keys": excl_m,
            }
            for gs, route, psim in _normalize_extra_candidates(extra_fn(bag_ctx, seeds_ctx)):
                prev = by_smi.get(gs)
                if prev is None or psim > prev[1]:
                    by_smi[gs] = (route, psim)

        by_key: dict[str, tuple[str, str, float]] = {}
        for gs, (route, psim) in by_smi.items():
            if not _fast_ik14(gs):
                continue
            ck = _canon_metric_key(gs)
            if not ck:
                continue
            prev = by_key.get(ck)
            if prev is None or psim > prev[2]:
                by_key[ck] = (gs, route, psim)
        return [(ck, v[0], v[1], v[2]) for ck, v in by_key.items()]

    def _score_analog_chunk(
        self,
        chunk_mids: list[str],
        gen_raw_by_mid: dict[str, list[tuple[str, str, str, float]]],
        analog_neighbors_by_mid: dict[str, list[dict]],
        q_mass_by_mid: dict[str, float],
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {m: np.zeros(len(gen_raw_by_mid[m]), dtype=np.float32) for m in chunk_mids}
        uniq_set: dict[str, int] = {}
        for m in chunk_mids:
            nbs = analog_neighbors_by_mid.get(m)
            if not nbs or not gen_raw_by_mid[m]:
                continue
            for _ik, smi, _rt, _ps in gen_raw_by_mid[m]:
                if smi and smi not in uniq_set:
                    uniq_set[smi] = len(uniq_set)
            for nb in nbs:
                rs = str(nb.get("ref_smiles") or self._ref_smiles.get(str(nb.get("ref_key") or ""), ""))
                if rs and rs not in uniq_set:
                    uniq_set[rs] = len(uniq_set)
        if not uniq_set:
            return out
        uniq_smis = list(uniq_set.keys())
        fp_workers = 1 if len(uniq_smis) < 512 else self.workers
        packed, forms, _ = analog_score.compute_multi_fp(uniq_smis, workers=fp_workers)
        for m in chunk_mids:
            g_list = gen_raw_by_mid[m]
            nbs_all = analog_neighbors_by_mid.get(m, [])
            if not g_list or not nbs_all:
                continue
            nbs = []
            r_idxs: list[int] = []
            r_smis: list[str] = []
            for nb in nbs_all:
                rs = str(nb.get("ref_smiles") or self._ref_smiles.get(str(nb.get("ref_key") or ""), ""))
                idx = uniq_set.get(rs)
                if idx is not None:
                    nbs.append(nb)
                    r_idxs.append(idx)
                    r_smis.append(rs)
            if not nbs:
                continue
            c_idxs = np.array([uniq_set[x[1]] for x in g_list], dtype=np.int64)
            r_arr = np.asarray(r_idxs, dtype=np.int64)
            t_m2, t_multi = analog_score.multi_fp_tanimoto(packed[c_idxs], packed[r_arr], device=self.device)
            qm_v = float(q_mass_by_mid.get(m, float("nan")))
            exp_dm = (
                np.array([float(nb.get("delta_mass", qm_v - float(nb.get("ref_nm", qm_v)))) for nb in nbs], dtype=np.float64)
                if np.isfinite(qm_v)
                else None
            )
            f_cons = analog_score.formula_consistency_matrix(forms[c_idxs], forms[r_arr], expected_delta_mass=exp_dm)
            an_res = analog_score.neighbor_propagation_scores(
                t_m2,
                t_multi,
                f_cons,
                [_canon_metric_key(x[1]) for x in g_list],
                [
                    str(nb.get("ref_metric_key") or "") or _canon_metric_key(rs) or str(nb.get("ref_key") or "")
                    for nb, rs in zip(nbs, r_smis, strict=True)
                ],
                np.array([float(nb["sim_joint"]) for nb in nbs], dtype=np.float32),
                np.array([float(nb["sim_unshifted"]) for nb in nbs], dtype=np.float32),
                np.array([float(nb["sim_shifted"]) for nb in nbs], dtype=np.float32),
                np.array([int(nb["n_unshifted"]) for nb in nbs], dtype=np.int32),
                np.array([int(nb["n_shifted"]) for nb in nbs], dtype=np.int32),
                np.array([bool(nb["is_plausible_edit"]) for nb in nbs], dtype=np.bool_),
                np.array([int(nb["n_spec_hits"]) for nb in nbs], dtype=np.int32),
                withhold_own=True,
            )
            out[m] = an_res["joint_chem"].astype(np.float32)
        return out

    @torch.no_grad()
    def generate_and_score(
        self,
        mol_ids: list[str],
        q_scans_by_mid: dict[str, list[dict]],
        q_mass_by_mid: dict[str, float],
        *,
        c1_s1_by_mid: dict[str, float] | None = None,
        cat_top1_iso_by_mid: dict[str, float | None] | None = None,
        cat_top1_ll_gen_by_mid: dict[str, float | None] | None = None,
        cat_top_smis_by_mid: dict[str, list[str]] | None = None,
        cat_keys_by_mid: dict[str, set[str]] | None = None,
        analog_neighbors_by_mid: dict[str, list[dict]] | None = None,
        bag_spectra: object | None = None,
        bag_scans_by_mid: dict[str, np.ndarray] | None = None,
        removed_rows: np.ndarray | None = None,
        removed_keys: set[str] | None = None,
        per_mol_removed_keys: dict[str, set[str]] | None = None,
        strict: bool = False,
        extra_candidates_fn: Callable[[dict, dict], list] | None = None,
        iso_tta_ppm: tuple[float, ...] = (0.0,),
        iso_tta_ce: tuple[float, ...] = (0.0,),
        iso_pair_budget: int = 400_000,
        stage_gpu: bool = False,
    ) -> tuple[dict[str, list[dict]], dict]:
        t0 = time.perf_counter()
        c1_map = c1_s1_by_mid or {}
        iso_map_in = cat_top1_iso_by_mid or {}
        ll_gen_map_in = cat_top1_ll_gen_by_mid or {}
        top_smis_map = cat_top_smis_by_mid or {}
        cat_keys_map = cat_keys_by_mid or {}
        an_map = analog_neighbors_by_mid or {}
        eff_extra_fn = extra_candidates_fn if extra_candidates_fn is not None else self.extra_candidates_fn

        gated_mids: list[str] = []
        n_skipped_c1 = 0
        n_skipped_iso = 0
        for mid in mol_ids:
            c1_v = float(c1_map.get(mid, 0.0))
            iso_v = iso_map_in.get(mid)
            lg_v = ll_gen_map_in.get(mid)
            if math.isfinite(c1_v) and c1_v >= self.gate_c1_max:
                n_skipped_c1 += 1
                continue
            if not should_run_c3(
                0.0,
                iso_v,
                cat_top1_ll_gen=lg_v,
                gate_c1_max=1.0,
                gate_iso_max=self.gate_iso_max,
                gate_ll_gen_max=self.gate_ll_gen_max,
                gate_iso_metric=self.gate_iso_metric,
            ):
                n_skipped_iso += 1
                continue
            gated_mids.append(mid)

        stats: dict[str, object] = {
            "schema": ONLINE_C3_SCHEMA,
            "n_total": len(mol_ids),
            "n_gated": len(gated_mids),
            "n_skipped_c1": n_skipped_c1,
            "n_skipped_iso": n_skipped_iso,
            "n_generated_total": 0,
            "n_scored_total": 0,
            "skipped_deadline": False,
            "has_pubchem": self.pubchem_index is not None,
            "has_vocab": bool(self.vocab),
            "has_partner_bank": bool(self.bank),
            "has_pms3": self._pms3_index is not None,
            "pubchem_fadvise_calls": 0,
            "elapsed_s": 0.0,
        }
        if not gated_mids or self.max_iso_cands <= 0:
            stats["elapsed_s"] = round(time.perf_counter() - t0, 3)
            return {}, stats
        if not strict and deadline_exceeded(margin_s=300.0):
            stats["skipped_deadline"] = True
            stats["elapsed_s"] = round(time.perf_counter() - t0, 3)
            return {}, stats

        eff_bag_fn = getattr(self.assets, "effective_bag_models", None)
        bag_models = (
            list(eff_bag_fn())
            if callable(eff_bag_fn)
            else ([getattr(self.assets, "bag_model", None)] if getattr(self.assets, "bag_model", None) is not None else [])
        )
        eff_iso_fn = getattr(self.assets, "effective_iso_models", None)
        iso_models = (
            list(eff_iso_fn())
            if callable(eff_iso_fn)
            else ([getattr(self.assets, "isophys_model", None)] if getattr(self.assets, "isophys_model", None) is not None else [])
        )
        bag_model = bag_models[0] if bag_models else None
        isophys_model = iso_models[0] if iso_models else None
        use_bag = bool(bag_models) and bag_spectra is not None and bag_scans_by_mid is not None
        bag_serve = importlib.import_module("casmi.models.inverse.bag.serve") if use_bag else None
        bag_smi_score = importlib.import_module("casmi.models.inverse.bag.smiles_score") if use_bag else None
        iso_score = importlib.import_module("casmi.models.isophys.score") if iso_models else None
        has_mask = (
            (removed_rows is not None and len(removed_rows) > 0)
            or bool(removed_keys)
            or bool(per_mol_removed_keys)
        )

        out_by_mid: dict[str, list[dict]] = {}
        n_gen_total = 0
        n_scored_total = 0
        fadvise_start = self.pubchem_index._fadvise_count if self.pubchem_index is not None else 0
        extra_clear_ws = getattr(eff_extra_fn, "clear_workspaces", None) if eff_extra_fn is not None else None

        def _select_top_for_chunk(
            c_mids: list[str],
            g_raw: dict[str, list[tuple[str, str, str, float]]],
            ga_map: dict[str, np.ndarray],
            s1_map: dict[str, np.ndarray],
            sel_out: dict[str, dict],
        ) -> tuple[list[str], int]:
            added = 0
            min_grp = max(4, min(18, self.max_iso_cands // 3))
            for m in c_mids:
                g_list = g_raw[m]
                if not g_list:
                    continue
                ga_full = ga_map[m].astype(np.float64)
                gp_full = np.array([x[3] for x in g_list], dtype=np.float64)
                s1_full = s1_map[m]
                db_keys = cat_keys_map.get(m, set())
                keep_idx = [
                    j
                    for j, x in enumerate(g_list)
                    if x[0]
                    and x[0] not in db_keys
                    and (not use_bag or (math.isfinite(float(s1_full[j])) and float(s1_full[j]) > -1e6))
                ]
                if not keep_idx:
                    continue
                keep_arr = np.asarray(keep_idx, dtype=np.int64)
                ga = ga_full[keep_arr]
                gp = gp_full[keep_arr]
                s1_arr = s1_full[keep_arr]
                routes = [g_list[j][2] for j in keep_idx]
                pre_sc = s1_arr + 20.0 * ga + 12.0 * gp
                pms_rank = 30.0 * gp + 0.35 * s1_arr
                ord_local = c3_site_score.select_stratified_topk(
                    pre_sc,
                    routes,
                    max_gen=self.max_iso_cands,
                    min_per_group=min_grp,
                    group_scores={"pms3": pms_rank},
                )
                seen_ck: set[str] = set()
                k_sel: list[str] = []
                s_sel: list[str] = []
                a_sel: list[float] = []
                p_sel: list[float] = []
                r_sel: list[str] = []
                s1_sel: list[float] = []
                for loc_j in ord_local.tolist():
                    orig_j = keep_idx[loc_j]
                    ck = g_list[orig_j][0]
                    smi_j = g_list[orig_j][1]
                    if not ck or ck in db_keys or ck in seen_ck:
                        continue
                    seen_ck.add(ck)
                    k_sel.append(ck)
                    s_sel.append(smi_j)
                    a_sel.append(float(ga[loc_j]))
                    p_sel.append(float(gp[loc_j]))
                    r_sel.append(routes[loc_j])
                    s1_sel.append(float(s1_arr[loc_j]))
                if not s_sel:
                    continue
                q_np_est = c3_prior.estimate_query_np(list(top_smis_map.get(m, ()))[:8])
                pr_sel, _, _ = c3_prior.score_chemical_prior(s_sel, query_np_est=q_np_est)
                sel_out[m] = {
                    "keys": k_sel,
                    "smiles": s_sel,
                    "an": a_sel,
                    "pms3": p_sel,
                    "prior": pr_sel.tolist(),
                    "routes": r_sel,
                    "s1": s1_sel,
                    "cross": [0.0] * len(s_sel),
                    "iso": [0.0] * len(s_sel),
                    "iso_valid": [False] * len(s_sel),
                }
                added += len(s_sel)
            return [m for m in c_mids if m in sel_out], added

        try:
            for start in range(0, len(gated_mids), self.batch_size):
                if not strict and deadline_exceeded(margin_s=300.0):
                    stats["skipped_deadline"] = True
                    break
                chunk_mids = gated_mids[start : start + self.batch_size]
                n_ch = len(chunk_mids)

                u_chunk: dict[str, torch.Tensor] | None = None
                bq_np: np.ndarray | None = None
                formula_u_np_all: np.ndarray | None = None
                scans_arr: np.ndarray | None = None
                valid_bag_idx: dict[str, int] = {}
                top_f_by_mid: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                sel_by_mid: dict[str, dict] = {}
                sc_mids: list[str] = []

                if use_bag and bag_serve is not None and bag_smi_score is not None:
                    with _staged_model(bag_model, self.device, stage_gpu):
                        scans_rows = [bag_scans_by_mid[m] for m in chunk_mids if m in bag_scans_by_mid]
                        bag_mids = [m for m in chunk_mids if m in bag_scans_by_mid]
                        formula_u_all: torch.Tensor | None = None
                        formula_mod = None
                        formula_w = 0.0
                        if bag_mids:
                            scans_arr = np.stack(scans_rows, axis=0).astype(np.int32, copy=False)
                            bag_mass_arr = np.array([float(q_mass_by_mid.get(m, 0.0)) for m in bag_mids], dtype=np.float64)
                            dummy_mem = bag_smi_score.InMemoryMolecules.from_smiles(["CCO"], workers=1, need_graphs=False)
                            eng = bag_serve.ServeEngine(
                                bag_model,
                                dummy_mem,
                                bag_spectra,
                                self.device,
                                eval_units=min(64, max(len(bag_mids), 1)),
                                eval_rows=min(64, max(len(bag_mids), 4)),
                            )
                            try:
                                u_chunk = eng.encode_units(scans_arr, bag_mass_arr)
                            finally:
                                eng.pool.shutdown(wait=True)
                            bq_t = u_chunk.get("bit_query", u_chunk.get("bits"))
                            if bq_t is not None and bq_t.shape[-1] >= 2048:
                                bq_np = bq_t[:, :2048].float().cpu().numpy()
                            if getattr(getattr(bag_model, "cfg", None), "formula", False):
                                formula_u_all = u_chunk.get("formula")
                                if formula_u_all is not None:
                                    formula_u_np_all = formula_u_all.float().cpu().numpy()
                                formula_mod = getattr(bag_model, "formula", None)
                                formula_w = float(bag_model.formula_w().float().item())
                            valid_bag_idx = {m: j for j, m in enumerate(bag_mids)}
                        for m in chunk_mids:
                            qm = float(q_mass_by_mid.get(m, float("nan")))
                            guided_smis = list(top_smis_map.get(m, ()))[:16]
                            bi = valid_bag_idx.get(m)
                            f_u = formula_u_all[bi] if (formula_u_all is not None and bi is not None) else None
                            top_f_by_mid[m] = _select_candidate_formulas(
                                qm,
                                f_u,
                                formula_mod,
                                formula_w,
                                self._group_mass_sorted,
                                self._group_mass_ord,
                                self._group_formula,
                                guided_smis,
                                self.device,
                                top_k=6,
                            )
                        if u_chunk is not None and (stage_gpu or len(bag_models) > 1):
                            if len(bag_models) > 1:
                                u_chunk = None
                            else:
                                u_chunk = {
                                    k: (v.cpu() if torch.is_tensor(v) else v) for k, v in u_chunk.items()
                                }
                        formula_u_all = None
                    _clear_cuda_cache(self.device)
                else:
                    for m in chunk_mids:
                        qm = float(q_mass_by_mid.get(m, float("nan")))
                        guided_smis = list(top_smis_map.get(m, ()))[:16]
                        top_f_by_mid[m] = _select_candidate_formulas(
                            qm,
                            None,
                            None,
                            0.0,
                            self._group_mass_sorted,
                            self._group_mass_ord,
                            self._group_formula,
                            guided_smis,
                            self.device,
                            top_k=6,
                        )

                excl_by_mid: dict[str, set[str]] = {}
                base_excl = set(removed_keys) if removed_keys else set()
                for m in chunk_mids:
                    pm_excl = per_mol_removed_keys.get(m) if per_mol_removed_keys else None
                    excl_by_mid[m] = (base_excl | pm_excl) if pm_excl else base_excl

                pms3_cores_by_mid: dict[str, list[tuple[str, str, str, float]]] = {m: [] for m in chunk_mids}
                if self._pms3_index is not None and self._pms3_specs:
                    chunk_scans = {m: q_scans_by_mid.get(m, []) for m in chunk_mids}
                    pms3_det = {
                        m: c3_pseudo_ms3.detect_neutral_losses(chunk_scans[m], self._pms3_specs, min_inten=0.015, top_k=12)
                        for m in chunk_mids
                    }
                    if any(pms3_det.values()):
                        pms3_raw = c3_pseudo_ms3.search_pseudo_ms3_cores(
                            chunk_scans,
                            pms3_det,
                            excl_by_mid,
                            analog_index=self._pms3_index,
                            removed_rows=removed_rows,
                        )
                        for m, lst in pms3_raw.items():
                            if lst:
                                pms3_cores_by_mid[m] = [(smi_c, pr, pf, sim_c) for _rk, smi_c, pr, pf, sim_c in lst]

                gen_raw_by_mid: dict[str, list[tuple[str, str, str, float]]] = {}
                extra_stage_model = (
                    self.extra_candidates_model
                    if (eff_extra_fn is not None and extra_candidates_fn is None)
                    else None
                )
                with _staged_model(extra_stage_model, self.device, stage_gpu):
                    try:
                        for m in chunk_mids:
                            qm = float(q_mass_by_mid.get(m, float("nan")))
                            q_scans = q_scans_by_mid.get(m, [])
                            guided_smis = list(top_smis_map.get(m, ()))[:16]
                            rlist = an_map.get(m, [])
                            excl_m = excl_by_mid[m]
                            bi = valid_bag_idx.get(m)
                            q_m2 = bq_np[bi] if (bq_np is not None and bi is not None) else None
                            f_u_np = formula_u_np_all[bi] if (formula_u_np_all is not None and bi is not None) else None

                            t_fvecs_arr, t_flls_arr = top_f_by_mid[m]
                            top_fvecs = [t_fvecs_arr[j] for j in range(len(t_fvecs_arr))]
                            top_formulas = [c3_guided.formula_vec_to_hill(fv) for fv in top_fvecs]

                            spec_seeds: list[tuple[str, str, float, float]] = []
                            for nb in rlist:
                                sim_j = float(nb.get("sim_joint", 0.0))
                                if sim_j < 0.12:
                                    continue
                                rk = str(nb.get("ref_key") or "")
                                rs = str(nb.get("ref_smiles") or self._ref_smiles.get(rk, ""))
                                if not rs:
                                    continue
                                ref_nm = float(nb.get("ref_nm", float("nan")))
                                if not np.isfinite(ref_nm) and np.isfinite(qm):
                                    ref_nm = qm - float(nb.get("delta_mass", 0.0))
                                if np.isfinite(ref_nm):
                                    spec_seeds.append((rk, rs, ref_nm, sim_j))

                            pc_seeds: list[tuple[str, str, analog_edits.Edit]] = []
                            pc_seeds2: list[tuple[str, str, str, str]] = []
                            pc_scafs: list[str] = []
                            pc_cores: list[tuple[str, str, str, float]] = []

                            if self.pubchem_index is not None and len(t_fvecs_arr) > 0:
                                g_m2_u64 = _pack_m2_u64(guided_smis[:12]) if guided_smis else None
                                a_smis = [s[1] for s in spec_seeds[:12]]
                                a_m2_u64 = _pack_m2_u64(a_smis) if a_smis else None
                                a_w = (
                                    np.power(np.clip(np.array([s[3] for s in spec_seeds[:12]], dtype=np.float32), 0.0, 1.0), 2.0)
                                    if a_smis
                                    else None
                                )
                                p1_hits = self.pubchem_index.select_parents(
                                    t_fvecs_arr,
                                    t_flls_arr,
                                    q_m2=q_m2,
                                    guided_m2_u64=g_m2_u64,
                                    analog_m2_u64=a_m2_u64,
                                    analog_w=a_w,
                                    exclude_ik14s=excl_m,
                                    top_k=48,
                                    large_group_limit=self.pubchem_large_group_limit,
                                )
                                for h in p1_hits:
                                    e_obj = self._edit_by_name.get(str(h["edit_name"]))
                                    if e_obj is not None and h["smiles"]:
                                        pc_seeds.append((str(h["smiles"]), str(h["ik14"]), e_obj))

                                if self.use_pubchem_2edit:
                                    p2_hits = self.pubchem_index.select_parents_2edit(
                                        t_fvecs_arr[:3],
                                        t_flls_arr[:3],
                                        q_m2=q_m2,
                                        guided_m2_u64=g_m2_u64,
                                        analog_m2_u64=a_m2_u64,
                                        analog_w=a_w,
                                        exclude_ik14s=excl_m,
                                        top_k=16,
                                        large_group_limit=min(self.pubchem_large_group_limit, 2_000),
                                    )
                                    for h in p2_hits:
                                        if h["smiles"]:
                                            pc_seeds2.append((str(h["smiles"]), str(h["ik14"]), str(h["edit1"]), str(h["edit2"])))

                                sc_hits = self.pubchem_index.select_same_formula_scaffolds(
                                    t_fvecs_arr[:4],
                                    t_flls_arr[:4],
                                    q_m2=q_m2,
                                    guided_m2_u64=g_m2_u64,
                                    analog_m2_u64=a_m2_u64,
                                    analog_w=a_w,
                                    exclude_ik14s=excl_m,
                                    top_k=12,
                                    large_group_limit=self.pubchem_large_group_limit,
                                )
                                pc_scafs = [str(h["smiles"]) for h in sc_hits if h["smiles"]]

                                if self._pc_partner_specs:
                                    cr_hits = self.pubchem_index.select_retrosynthetic_cores(
                                        t_fvecs_arr[:4],
                                        t_flls_arr[:4],
                                        self._pc_partner_specs,
                                        q_m2=q_m2,
                                        guided_m2_u64=g_m2_u64,
                                        analog_m2_u64=a_m2_u64,
                                        analog_w=a_w,
                                        exclude_ik14s=excl_m,
                                        top_k=24,
                                        large_group_limit=self.pubchem_large_group_limit,
                                    )
                                    pc_cores = [
                                        (str(h["smiles"]), str(h["partner_role"]), str(h["partner_formula"]), 0.0)
                                        for h in cr_hits
                                        if h["smiles"]
                                    ]

                            db_keys = cat_keys_map.get(m, set())
                            extra_excl_m = (excl_m | db_keys) if db_keys else excl_m
                            raw_cands = self._expand_single(
                                m,
                                qm,
                                q_scans,
                                guided_smis,
                                top_formulas,
                                top_fvecs,
                                pms3_cores_by_mid.get(m, []),
                                pc_seeds,
                                pc_seeds2,
                                pc_scafs,
                                pc_cores,
                                spec_seeds,
                                rlist,
                                extra_excl_m,
                                q_m2,
                                f_u_np,
                                eff_extra_fn,
                            )
                            filtered = [x for x in raw_cands if x[0] not in db_keys]
                            gen_raw_by_mid[m] = filtered
                            n_gen_total += len(filtered)
                    finally:
                        if stage_gpu and callable(extra_clear_ws):
                            extra_clear_ws()
                            if extra_stage_model is None:
                                _clear_cuda_cache(self.device)

                ga_by_mid = self._score_analog_chunk(chunk_mids, gen_raw_by_mid, an_map, q_mass_by_mid)

                s1_pre_by_mid: dict[str, np.ndarray] = {
                    m: np.zeros(len(gen_raw_by_mid[m]), dtype=np.float64) for m in chunk_mids
                }

                if use_bag and bag_smi_score is not None and scans_arr is not None:
                    pre_mids = [m for m in chunk_mids if gen_raw_by_mid[m] and m in valid_bag_idx]
                    if len(bag_models) == 1:
                        with _staged_model(bag_model, self.device, stage_gpu):
                            u_dev = (
                                {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in u_chunk.items()}
                                if u_chunk is not None
                                else None
                            )
                            if pre_mids and u_dev is not None:
                                pre_idxs = np.array([valid_bag_idx[m] for m in pre_mids], dtype=np.int64)
                                pre_s_lists = [[x[1] for x in gen_raw_by_mid[m]] for m in pre_mids]
                                u_pre = {
                                    k: v[pre_idxs]
                                    for k, v in u_dev.items()
                                    if torch.is_tensor(v) and v.shape[0] == len(valid_bag_idx)
                                }
                                pre_masses = np.array([float(q_mass_by_mid.get(m, 0.0)) for m in pre_mids], dtype=np.float64)
                                bag_s1_pre, _ = bag_smi_score.score_smiles_candidates(
                                    bag_model,
                                    bag_spectra,
                                    scans_arr[pre_idxs],
                                    pre_masses,
                                    pre_s_lists,
                                    self.device,
                                    workers=1 if sum(len(s) for s in pre_s_lists) < 256 else self.workers,
                                    score_cross=False,
                                    u_precomputed=u_pre,
                                )
                                for m, sc_arr in zip(pre_mids, bag_s1_pre, strict=True):
                                    s1_pre_by_mid[m] = sc_arr
                            sc_mids, n_added = _select_top_for_chunk(
                                chunk_mids, gen_raw_by_mid, ga_by_mid, s1_pre_by_mid, sel_by_mid
                            )
                            n_scored_total += n_added
                            if sc_mids and u_dev is not None:
                                bag_sc_mids = [m for m in sc_mids if m in valid_bag_idx]
                                if bag_sc_mids:
                                    sc_idxs = np.array([valid_bag_idx[m] for m in bag_sc_mids], dtype=np.int64)
                                    sc_s_lists = [sel_by_mid[m]["smiles"] for m in bag_sc_mids]
                                    u_sc = {
                                        k: v[sc_idxs]
                                        for k, v in u_dev.items()
                                        if torch.is_tensor(v) and v.shape[0] == len(valid_bag_idx)
                                    }
                                    sc_masses = np.array([float(q_mass_by_mid.get(m, 0.0)) for m in bag_sc_mids], dtype=np.float64)
                                    bag_s1_top, bag_x_top = bag_smi_score.score_smiles_candidates(
                                        bag_model,
                                        bag_spectra,
                                        scans_arr[sc_idxs],
                                        sc_masses,
                                        sc_s_lists,
                                        self.device,
                                        workers=1 if sum(len(s) for s in sc_s_lists) < 256 else self.workers,
                                        score_cross=True,
                                        u_precomputed=u_sc,
                                    )
                                    for m, s1_a, x_a in zip(bag_sc_mids, bag_s1_top, bag_x_top, strict=True):
                                        sel_by_mid[m]["s1"] = [float(v) for v in s1_a.tolist()]
                                        sel_by_mid[m]["cross"] = [float(v) for v in x_a.tolist()]
                            u_dev = None
                    else:
                        if pre_mids:
                            pre_idxs = np.array([valid_bag_idx[m] for m in pre_mids], dtype=np.int64)
                            pre_s_lists = [[x[1] for x in gen_raw_by_mid[m]] for m in pre_mids]
                            pre_masses = np.array([float(q_mass_by_mid.get(m, 0.0)) for m in pre_mids], dtype=np.float64)
                            bag_s1_pre, _ = bag_smi_score.score_smiles_candidates_ensemble(
                                bag_models,
                                bag_spectra,
                                scans_arr[pre_idxs],
                                pre_masses,
                                pre_s_lists,
                                self.device,
                                workers=1 if sum(len(s) for s in pre_s_lists) < 256 else self.workers,
                                score_cross=False,
                                stage_gpu=stage_gpu,
                            )
                            for m, sc_arr in zip(pre_mids, bag_s1_pre, strict=True):
                                s1_pre_by_mid[m] = sc_arr
                        sc_mids, n_added = _select_top_for_chunk(
                            chunk_mids, gen_raw_by_mid, ga_by_mid, s1_pre_by_mid, sel_by_mid
                        )
                        n_scored_total += n_added
                        if sc_mids:
                            bag_sc_mids = [m for m in sc_mids if m in valid_bag_idx]
                            if bag_sc_mids:
                                sc_idxs = np.array([valid_bag_idx[m] for m in bag_sc_mids], dtype=np.int64)
                                sc_s_lists = [sel_by_mid[m]["smiles"] for m in bag_sc_mids]
                                sc_masses = np.array([float(q_mass_by_mid.get(m, 0.0)) for m in bag_sc_mids], dtype=np.float64)
                                bag_s1_top, bag_x_top = bag_smi_score.score_smiles_candidates_ensemble(
                                    bag_models,
                                    bag_spectra,
                                    scans_arr[sc_idxs],
                                    sc_masses,
                                    sc_s_lists,
                                    self.device,
                                    workers=1 if sum(len(s) for s in sc_s_lists) < 256 else self.workers,
                                    score_cross=True,
                                    stage_gpu=stage_gpu,
                                )
                                for m, s1_a, x_a in zip(bag_sc_mids, bag_s1_top, bag_x_top, strict=True):
                                    sel_by_mid[m]["s1"] = [float(v) for v in s1_a.tolist()]
                                    sel_by_mid[m]["cross"] = [float(v) for v in x_a.tolist()]
                else:
                    sc_mids, n_added = _select_top_for_chunk(
                        chunk_mids, gen_raw_by_mid, ga_by_mid, s1_pre_by_mid, sel_by_mid
                    )
                    n_scored_total += n_added

                u_chunk = None
                _clear_cuda_cache(self.device)

                if not sc_mids:
                    if self.pubchem_index is not None and n_ch > 0:
                        self.pubchem_index.release_page_cache()
                    continue

                if iso_models and iso_score is not None and (strict or not deadline_exceeded(margin_s=300.0)):
                    iso_bags = [q_scans_by_mid.get(m, []) for m in sc_mids]
                    iso_smis: list[list[str]] = []
                    iso_n_gen: list[int] = []
                    iso_has_rank1_anc: list[bool] = []
                    for m in sc_mids:
                        g_smis = sel_by_mid[m]["smiles"]
                        g_set = set(g_smis)
                        top_list = top_smis_map.get(m, ())[:16]
                        rank1_smi = next((s for s in top_list if s), "")
                        anchors = [s for s in top_list if s and s not in g_set]
                        iso_n_gen.append(len(g_smis))
                        iso_has_rank1_anc.append(bool(rank1_smi and anchors and anchors[0] == rank1_smi))
                        iso_smis.append(g_smis + anchors)
                    iso_kw: dict[str, object] = {
                        "use_cache": False,
                        "workers": self.workers,
                        "pair_budget": iso_pair_budget,
                        "use_bilateral": True,
                    }
                    iso_fn = (
                        iso_score.score_raw_bags_candidates
                        if len(iso_models) == 1
                        else iso_score.score_raw_bags_candidates_ensemble
                    )
                    sig_p = inspect.signature(iso_fn).parameters
                    if strict and "deadline_margin_s" in sig_p:
                        iso_kw["deadline_margin_s"] = -1e9
                    if "pre_denoise_abc_iso" in sig_p:
                        iso_kw["pre_denoise_abc_iso"] = bool(
                            getattr(getattr(isophys_model, "cfg", None), "pre_denoise_abc_iso", False)
                        )
                    if "tta_ppm_grid" in sig_p:
                        iso_kw["tta_ppm_grid"] = iso_tta_ppm
                    if "tta_ce_grid" in sig_p:
                        iso_kw["tta_ce_grid"] = iso_tta_ce
                    if "analog_index" in sig_p and not has_mask:
                        iso_an = getattr(self.assets, "isophys_analog_index", None)
                        if iso_an is None:
                            cand_an = getattr(self.assets, "analog_index", None)
                            if cand_an is not None and hasattr(cand_an, "to_gpu_tables"):
                                iso_an = cand_an
                        if iso_an is not None:
                            iso_kw["analog_index"] = iso_an
                    if len(iso_models) == 1:
                        with _staged_model(iso_models[0], self.device, stage_gpu):
                            iso_out = iso_score.score_raw_bags_candidates(
                                iso_models[0],
                                iso_bags,
                                iso_smis,
                                self.device,
                                **iso_kw,
                            )
                    else:
                        iso_out = iso_score.score_raw_bags_candidates_ensemble(
                            iso_models,
                            iso_bags,
                            iso_smis,
                            self.device,
                            stage_gpu=stage_gpu,
                            **iso_kw,
                        )
                    _clear_cuda_cache(self.device)
                    for m, n_g, has_r1, res in zip(sc_mids, iso_n_gen, iso_has_rank1_anc, iso_out, strict=True):
                        arr_all = np.asarray(res["score"], dtype=np.float64)
                        arr = arr_all[:n_g]
                        raw_valid = res.get("valid")
                        res_valid = (
                            np.asarray(raw_valid, dtype=np.bool_)[:n_g]
                            if raw_valid is not None
                            else np.ones(len(arr), dtype=np.bool_)
                        )
                        valid_i = res_valid & np.isfinite(arr) & (arr > -1e8)
                        if valid_i.any():
                            fill = float(np.min(arr[valid_i])) - 2.0
                            clean = np.where(valid_i, arr, fill)
                            sel_by_mid[m]["iso"] = [float(v) for v in clean.tolist()]
                            sel_by_mid[m]["iso_valid"] = [bool(v) for v in valid_i.tolist()]
                        arr_anc = arr_all[n_g:]
                        if has_r1 and len(arr_anc) > 0:
                            anc_valid = (
                                np.asarray(raw_valid, dtype=np.bool_)[n_g:]
                                if raw_valid is not None
                                else np.ones(len(arr_anc), dtype=np.bool_)
                            )
                            valid_a = anc_valid & np.isfinite(arr_anc) & (arr_anc > -1e8)
                            if bool(valid_a[0]):
                                sel_by_mid[m]["cat_anchor_iso_joint"] = float(arr_anc[0])

                for m in sc_mids:
                    rec = sel_by_mid[m]
                    anc_joint = rec.get("cat_anchor_iso_joint")
                    cands_out: list[dict] = []
                    for ck, smi, s1v, crv, isov, isok, anv, pmv, prv, rt in zip(
                        rec["keys"],
                        rec["smiles"],
                        rec["s1"],
                        rec["cross"],
                        rec["iso"],
                        rec["iso_valid"],
                        rec["an"],
                        rec["pms3"],
                        rec["prior"],
                        rec["routes"],
                        strict=True,
                    ):
                        if not math.isfinite(s1v) or s1v <= -1e6:
                            continue
                        item = {
                            "smiles": smi,
                            "key": ck,
                            "s1": float(s1v),
                            "cross": float(crv) if math.isfinite(crv) else 0.0,
                            "iso": float(isov) if (isok and math.isfinite(isov)) else 0.0,
                            "iso_valid": bool(isok),
                            "an": float(anv) if math.isfinite(anv) else 0.0,
                            "pms3": float(pmv) if math.isfinite(pmv) else 0.0,
                            "prior": float(prv) if math.isfinite(prv) else 0.0,
                            "route": rt,
                        }
                        if anc_joint is not None and math.isfinite(float(anc_joint)):
                            item["cat_anchor_iso_joint"] = float(anc_joint)
                        cands_out.append(item)
                    if cands_out:
                        out_by_mid[m] = cands_out

                if self.pubchem_index is not None and n_ch > 0:
                    self.pubchem_index.release_page_cache()
        finally:
            if stage_gpu and callable(extra_clear_ws):
                extra_clear_ws()
                _clear_cuda_cache(self.device)

        stats["n_generated_total"] = n_gen_total
        stats["n_scored_total"] = n_scored_total
        stats["pubchem_fadvise_calls"] = (
            self.pubchem_index._fadvise_count - fadvise_start if self.pubchem_index is not None else 0
        )
        stats["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return out_by_mid, stats
