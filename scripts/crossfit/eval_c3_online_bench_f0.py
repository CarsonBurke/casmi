from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.core.chem import normalize_adduct_alias
from casmi.core.metric import MAX_RANK
from casmi.core.spectra import AdductVocab
from casmi.models.inverse.bag.serve import _pack_test_spectra, load_bag_checkpoint
from casmi.models.inverse.bag.spectra import MAX_SCANS
from casmi.models.isophys.analog import AnalogIndex as IsoPhysAnalogIndex
from casmi.models.isophys.score import load_isophys_checkpoint
from casmi.models.writer.annotate import adduct_carrier_table, carrier_of_adduct
from casmi.models.writer.decode import (
    PORTFOLIO_PRESETS,
    WriterCandidateProvider,
    make_extra_candidates_fn,
)
from casmi.pipeline.crossfit import (
    ROOT,
    analog_engine,
    bench_f0,
    c3_gate,
    c3_online,
    c3_pubchem_guided,
    catalogue,
    panel,
)
from casmi.pipeline.crossfit import inference as cf_inference
from casmi.pipeline.crossfit.serve import _load_smiles_lookup

RDLogger.DisableLog("rdApp.*")

BENCH_MID_PREFIX = "__CASMI_C3_BENCH_MID__:"
SUBSET_ORDER: tuple[str, ...] = ("c3a_fold_disjoint", "c3a_tan85", "c3b_tan65", "c3b_tan85")
_M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _data_root() -> Path:
    if (ROOT / "data").exists() and (ROOT / "runs").exists():
        return ROOT
    git_marker = ROOT / ".git"
    if git_marker.is_file():
        with contextlib.suppress(OSError):
            line = git_marker.read_text(encoding="utf-8").strip()
            if line.startswith("gitdir:"):
                gd = Path(line.split(":", 1)[1].strip())
                gd = (ROOT / gd).resolve() if not gd.is_absolute() else gd.resolve()
                if gd.parent.name == "worktrees" and gd.parent.parent.name == ".git":
                    main_root = gd.parent.parent.parent
                    if (main_root / "data").is_dir():
                        return main_root
    return ROOT


DATA_ROOT = _data_root()
DEFAULT_BENCH_DIR = DATA_ROOT / "runs/crossfit/panel_s2/c3_bench_f0"
DEFAULT_PANEL_DIR = DATA_ROOT / "data/tmp/crossfit_20261212/panel_s2"
DEFAULT_QUERIES_DIR = DATA_ROOT / "data/tmp/crossfit_20261212/panel_s2_queries"
DEFAULT_CORPUS_STRUCT = DATA_ROOT / "data/corpus/structures.parquet"
DEFAULT_TRAIN_PATH = DATA_ROOT / "data/raw/competition/train.parquet"
DEFAULT_ADDUCTS_PATH = DATA_ROOT / "data/corpus/spectra_store/adducts.txt"
DEFAULT_STORE_DIR = DATA_ROOT / "data/e2s/isomers"
DEFAULT_CAT_DIR = DATA_ROOT / "data/tmp/crossfit_20261212/catalogue"
DEFAULT_DB_STRUCTURES = DATA_ROOT / "data/db/structures.parquet"
DEFAULT_BAG_CKPT = DATA_ROOT / "runs/inverse_base/v6-s2-f0/last.pt"
DEFAULT_ISO_CKPT = DATA_ROOT / "runs/isophys/v4_1_on_v3_p2/final.pt"
DEFAULT_ISO_ANALOG_IDX = DATA_ROOT / "data/tmp/isophys_analog_idx_f0_s2_v1.npz"
DEFAULT_VOCAB_DIR = DATA_ROOT / "data/tmp/crossfit_20261212"
DEFAULT_RAW_TOP = DATA_ROOT / "runs/isophys/v4_1_on_v3_p2/panel_s2_v6_k128_raw_top_f0.parquet"
DEFAULT_GNPS_DIR = DATA_ROOT / "data/tmp/public_nb532_ds/casmi26-extlib-gnps-full"
DEFAULT_MASSBANK_PATH = DATA_ROOT / "data/tmp/public_nb532_ds/casmi-2026-spectral-library-massbankharmonized/spectra.parquet"
DEFAULT_EXT_CANON_CACHE = DATA_ROOT / "data/tmp/crossfit_20261212/extlib_canon_keys_v1.parquet"


@dataclass(frozen=True)
class SubsetSpec:
    name: str
    mask_file: str
    lib_col: str
    db_col: str
    tan_cap: float
    exclude_ingest_libs: tuple[str, ...]
    exclude_enveda_only: bool
    exclude_f0_panel: bool
    exclude_fold_disjoint: bool
    exclude_gnps_sub: bool
    exclude_absent: bool = True


SUBSET_SPECS: dict[str, SubsetSpec] = {
    "c3a_fold_disjoint": SubsetSpec(
        name="c3a_fold_disjoint",
        mask_file="c3a_absent_np_f0_masks.parquet",
        lib_col="remove_ik14s_fold_disjoint",
        db_col="remove_db_ik14s_fold_disjoint",
        tan_cap=0.65,
        exclude_ingest_libs=("enveda-180",),
        exclude_enveda_only=True,
        exclude_f0_panel=True,
        exclude_fold_disjoint=True,
        exclude_gnps_sub=True,
    ),
    "c3a_tan85": SubsetSpec(
        name="c3a_tan85",
        mask_file="c3a_absent_np_f0_masks.parquet",
        lib_col="remove_ik14s_tan85",
        db_col="remove_db_ik14s_tan85",
        tan_cap=0.85,
        exclude_ingest_libs=("enveda-180",),
        exclude_enveda_only=True,
        exclude_f0_panel=True,
        exclude_fold_disjoint=False,
        exclude_gnps_sub=True,
    ),
    "c3b_tan65": SubsetSpec(
        name="c3b_tan65",
        mask_file="c3b_timstof_f0_masks.parquet",
        lib_col="remove_ik14s_tan65",
        db_col="remove_db_ik14s_tan65",
        tan_cap=0.65,
        exclude_ingest_libs=("enveda-180", "enveda-np-examples"),
        exclude_enveda_only=True,
        exclude_f0_panel=False,
        exclude_fold_disjoint=True,
        exclude_gnps_sub=False,
    ),
    "c3b_tan85": SubsetSpec(
        name="c3b_tan85",
        mask_file="c3b_timstof_f0_masks.parquet",
        lib_col="remove_ik14s_tan85",
        db_col="remove_db_ik14s_tan85",
        tan_cap=0.85,
        exclude_ingest_libs=("enveda-180", "enveda-np-examples"),
        exclude_enveda_only=True,
        exclude_f0_panel=False,
        exclude_fold_disjoint=False,
        exclude_gnps_sub=False,
    ),
}


def generic_skel(mol: Chem.Mol | None) -> str:
    if mol is None:
        return ""
    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        if sc is None or sc.GetNumHeavyAtoms() < 6:
            return ""
        gs = MurckoScaffold.MakeScaffoldGeneric(sc)
        return Chem.MolToSmiles(gs, isomericSmiles=False) if gs is not None else ""
    except (ValueError, RuntimeError):
        return ""


def seed_fp_and_skel(smi: str, cache: dict[str, tuple[object | None, str]]) -> tuple[object | None, str]:
    hit = cache.get(smi)
    if hit is not None:
        return hit
    mol = Chem.MolFromSmiles(smi) if smi else None
    val = (_M2_GEN.GetFingerprint(mol), generic_skel(mol)) if mol is not None else (None, "")
    cache[smi] = val
    return val


def seed_cap_reason(
    smi: str,
    truth_fp: object | None,
    truth_skel: str,
    tan_cap: float | None,
    cache: dict[str, tuple[object | None, str]],
) -> str:
    if tan_cap is None or truth_fp is None or not smi:
        return ""
    sfp, sskel = seed_fp_and_skel(smi, cache)
    if sfp is None:
        return ""
    if float(DataStructs.TanimotoSimilarity(truth_fp, sfp)) >= float(tan_cap):
        return "tan_cap"
    if truth_skel and sskel and sskel == truth_skel:
        return "skel"
    return ""


def _canon_key_cached(smi: str, cache: dict[str, str]) -> str:
    if not smi:
        return ""
    hit = cache.get(smi)
    if hit is not None:
        return hit
    val = c3_online._canon_metric_key(smi)
    if val == smi and Chem.MolFromSmiles(smi) is None:
        val = ""
    cache[smi] = val
    return val


def _fast_ik14_cached(smi: str, cache: dict[str, str]) -> str:
    if not smi:
        return ""
    hit = cache.get(smi)
    if hit is not None:
        return hit
    mol = Chem.MolFromSmiles(smi)
    val = ""
    if mol is not None:
        Chem.RemoveStereochemistry(mol)
        with contextlib.suppress(ValueError, RuntimeError):
            val = str(Chem.MolToInchiKey(mol))[:14]
    cache[smi] = val
    return val


@dataclass
class SeedMaskPolicy:
    tan_cap: float | None
    removed_keys: set[str]
    per_mol_removed_keys: dict[str, set[str]]
    truth_fp_skel: dict[str, tuple[object | None, str]]
    seed_cache: dict[str, tuple[object | None, str]] = field(default_factory=dict)
    mk_cache: dict[str, str] = field(default_factory=dict)
    ik_cache: dict[str, str] = field(default_factory=dict)

    def excl_for(self, mid: str) -> set[str]:
        pm = self.per_mol_removed_keys.get(mid)
        return (self.removed_keys | pm) if pm else self.removed_keys

    def check_seed(self, mid: str, smi: str = "", *, key: str = "", ik14: str = "") -> str:
        excl = self.per_mol_removed_keys.get(mid)
        if key and (key in self.removed_keys or (excl is not None and key in excl)):
            return "excl"
        if ik14 and (ik14 in self.removed_keys or (excl is not None and ik14 in excl)):
            return "excl"
        if smi:
            ik_s = _fast_ik14_cached(smi, self.ik_cache)
            if ik_s and (ik_s in self.removed_keys or (excl is not None and ik_s in excl)):
                return "excl"
            mk_s = _canon_key_cached(smi, self.mk_cache)
            if mk_s and (mk_s in self.removed_keys or (excl is not None and mk_s in excl)):
                return "excl"
            tfp, tsk = self.truth_fp_skel.get(mid, (None, ""))
            reason = seed_cap_reason(smi, tfp, tsk, self.tan_cap, self.seed_cache)
            if reason:
                return reason
        return ""

    def filter_analog_neighbors(
        self,
        mid: str,
        neighbors: list[dict],
        *,
        ref_smiles: dict[str, str] | None = None,
    ) -> tuple[list[dict], Counter[str]]:
        kept: list[dict] = []
        drops: Counter[str] = Counter()
        for nb in neighbors:
            rk = str(nb.get("ref_key") or "")
            rik = str(nb.get("ref_ik14") or "")
            rmk = str(nb.get("ref_metric_key") or "")
            rsmi = str(nb.get("ref_smiles") or "")
            if not rsmi and ref_smiles is not None:
                rsmi = ref_smiles.get(rk) or ref_smiles.get(rik, "")
            reason = self.check_seed(mid, rsmi, key=rmk or rk, ik14=rik)
            if not reason and rk and rk != (rmk or rk):
                reason = self.check_seed(mid, "", key=rk)
            if reason:
                drops[reason] += 1
                continue
            item = dict(nb)
            if rsmi and not item.get("ref_smiles"):
                item["ref_smiles"] = rsmi
            if "sim" not in item and item.get("sim_joint") is not None:
                item["sim"] = float(item["sim_joint"])
            kept.append(item)
        return kept, drops

    def filter_smiles_pairs(
        self,
        mid: str,
        pairs: list[tuple[str, str]],
        *,
        limit: int = 16,
    ) -> tuple[list[str], Counter[str]]:
        out: list[str] = []
        seen: set[str] = set()
        drops: Counter[str] = Counter()
        for key, smi in pairs:
            if not smi or smi in seen:
                continue
            reason = self.check_seed(mid, smi, key=key, ik14=key)
            if reason:
                drops[reason] += 1
                continue
            seen.add(smi)
            out.append(smi)
            if len(out) >= limit:
                break
        return out, drops

    def filter_pms3_cores(
        self,
        mid: str,
        cores: list[tuple[str, str, str, float]],
    ) -> tuple[list[tuple[str, str, str, float]], Counter[str]]:
        out: list[tuple[str, str, str, float]] = []
        drops: Counter[str] = Counter()
        for core in cores:
            reason = self.check_seed(mid, str(core[0]))
            if reason:
                drops[reason] += 1
                continue
            out.append(core)
        return out, drops


def _extract_bench_mid(exclude_ik14s: set[str] | None) -> str:
    if not exclude_ik14s:
        return ""
    for item in exclude_ik14s:
        if isinstance(item, str) and item.startswith(BENCH_MID_PREFIX):
            return item[len(BENCH_MID_PREFIX) :]
    return ""


class MaskedPubChemFormulaIndex:
    def __init__(self, base: object, policy: SeedMaskPolicy) -> None:
        self.base = base
        self.policy = policy
        self.filtered_counts: Counter[str] = Counter()

    @property
    def _fadvise_count(self) -> int:
        return int(getattr(self.base, "_fadvise_count", 0))

    def release_page_cache(self) -> int:
        fn = getattr(self.base, "release_page_cache", None)
        return int(fn()) if callable(fn) else 0

    def _filter_hits(self, hits: list[dict], exclude_ik14s: set[str] | None, top_k: int) -> list[dict]:
        mid = _extract_bench_mid(exclude_ik14s)
        if not mid:
            raise ValueError(f"missing {BENCH_MID_PREFIX} molecule tag in exclude_ik14s")
        out: list[dict] = []
        for h in hits:
            smi = str(h.get("smiles") or "")
            ik = str(h.get("ik14") or "")
            reason = self.policy.check_seed(mid, smi, key=ik, ik14=ik)
            if reason:
                self.filtered_counts[reason] += 1
                continue
            out.append(h)
            if len(out) >= top_k:
                break
        return out

    def select_parents(self, *args, exclude_ik14s: set[str] | None = None, top_k: int = 48, **kwargs) -> list[dict]:
        raw = self.base.select_parents(
            *args,
            exclude_ik14s=exclude_ik14s,
            top_k=max(int(top_k) * 2, int(top_k) + 16),
            **kwargs,
        )
        return self._filter_hits(raw, exclude_ik14s, int(top_k))

    def select_parents_2edit(self, *args, exclude_ik14s: set[str] | None = None, top_k: int = 16, **kwargs) -> list[dict]:
        raw = self.base.select_parents_2edit(
            *args,
            exclude_ik14s=exclude_ik14s,
            top_k=max(int(top_k) * 2, int(top_k) + 16),
            **kwargs,
        )
        return self._filter_hits(raw, exclude_ik14s, int(top_k))

    def select_same_formula_scaffolds(
        self, *args, exclude_ik14s: set[str] | None = None, top_k: int = 12, **kwargs
    ) -> list[dict]:
        raw = self.base.select_same_formula_scaffolds(
            *args,
            exclude_ik14s=exclude_ik14s,
            top_k=max(int(top_k) * 2, int(top_k) + 16),
            **kwargs,
        )
        return self._filter_hits(raw, exclude_ik14s, int(top_k))

    def select_retrosynthetic_cores(
        self, *args, exclude_ik14s: set[str] | None = None, top_k: int = 24, **kwargs
    ) -> list[dict]:
        raw = self.base.select_retrosynthetic_cores(
            *args,
            exclude_ik14s=exclude_ik14s,
            top_k=max(int(top_k) * 2, int(top_k) + 16),
            **kwargs,
        )
        return self._filter_hits(raw, exclude_ik14s, int(top_k))


class AuditedOnlineC3Engine(c3_online.OnlineC3Engine):
    def __init__(self, assets: object, *, policy: SeedMaskPolicy, **kwargs) -> None:
        kwargs.setdefault("use_coco", False)
        super().__init__(assets, **kwargs)
        self._policy = policy
        self.pms3_filtered: Counter[str] = Counter()
        self.leak_counts: Counter[str] = Counter()
        self.expand_times: dict[str, float] = {}

    def _audit_seed(self, mid: str, smi: str = "", *, key: str = "", ik14: str = "") -> None:
        reason = self._policy.check_seed(mid, smi, key=key, ik14=ik14)
        if reason:
            self.leak_counts[reason] += 1

    def _expand_single(
        self,
        mid: str,
        qm: float,
        q_scans: list[dict],
        guided_smis: list[str],
        top_formulas: list[str],
        top_fvecs: list[np.ndarray],
        pms3_cores: list[tuple[str, str, str, float]],
        pc_seeds: list[tuple[str, str, object]],
        pc_seeds2: list[tuple[str, str, str, str]],
        pc_scafs: list[str],
        pc_cores: list[tuple[str, str, str, float]],
        spec_seeds: list[tuple[str, str, float, float]],
        rlist: list[dict],
        excl_m: set[str],
        q_m2: np.ndarray | None,
        formula_u_np: np.ndarray | None,
        extra_fn,
        *,
        query_fp_probs: np.ndarray | None = None,
        top_formula_lls: np.ndarray | None = None,
        coco_seeds: list[tuple[str, str, object]] | None = None,
        db_keys: set[str] | None = None,
    ) -> list[tuple[str, str, str, float, float | None, int]]:
        clean_pms3, p_drops = self._policy.filter_pms3_cores(mid, pms3_cores)
        self.pms3_filtered.update(p_drops)

        for smi in guided_smis:
            self._audit_seed(mid, smi)
        for core in clean_pms3:
            self._audit_seed(mid, str(core[0]))
        for smi, ik, _ed in pc_seeds:
            self._audit_seed(mid, smi, key=ik, ik14=ik)
        for smi, ik, _ed in coco_seeds or ():
            self._audit_seed(mid, smi, key=ik, ik14=ik)
        for smi, ik, _e1, _e2 in pc_seeds2:
            self._audit_seed(mid, smi, key=ik, ik14=ik)
        for smi in pc_scafs:
            self._audit_seed(mid, smi)
        for core in pc_cores:
            self._audit_seed(mid, str(core[0]))
        for rk, smi, _nm, _sj in spec_seeds:
            self._audit_seed(mid, smi, key=rk)
        for nb in rlist:
            rk = str(nb.get("ref_key") or "")
            rik = str(nb.get("ref_ik14") or "")
            rmk = str(nb.get("ref_metric_key") or "")
            rsmi = str(nb.get("ref_smiles") or "")
            self._audit_seed(mid, rsmi, key=rmk or rk, ik14=rik)
            if rk and rk != (rmk or rk):
                self._audit_seed(mid, "", key=rk)

        t0 = time.perf_counter()
        out = super()._expand_single(
            mid,
            qm,
            q_scans,
            guided_smis,
            top_formulas,
            top_fvecs,
            clean_pms3,
            pc_seeds,
            pc_seeds2,
            pc_scafs,
            pc_cores,
            spec_seeds,
            rlist,
            excl_m,
            q_m2,
            formula_u_np,
            extra_fn,
            query_fp_probs=query_fp_probs,
            top_formula_lls=top_formula_lls,
            coco_seeds=coco_seeds,
            db_keys=db_keys,
        )
        self.expand_times[mid] = time.perf_counter() - t0
        return out


def _is_neg_pol(pol: object, add: str) -> bool:
    if isinstance(pol, (int, np.integer)) and int(pol) != 0:
        return int(pol) < 0
    if isinstance(pol, str):
        low = pol.strip().lower()
        if low in ("neg", "negative", "-1", "-"):
            return True
        if low in ("pos", "positive", "1", "+1", "+"):
            return False
    return add.rstrip().endswith("-")


def build_analog_lookup(
    analog_index: object | None,
    adduct_vocab: AdductVocab,
    *,
    removed_rows: np.ndarray | None = None,
    removed_keys: set[str] | None = None,
):
    if analog_index is None or not hasattr(analog_index, "by_pol"):
        return None
    ad_index = adduct_vocab.index
    ad_carrier = adduct_carrier_table(adduct_vocab.names)
    rem_row_set = (
        {int(r) for r in np.asarray(removed_rows, dtype=np.int64).tolist()}
        if (removed_rows is not None and len(removed_rows) > 0)
        else set()
    )
    rem_keys = set(removed_keys) if removed_keys else set()
    ref_smiles: dict[str, str] = dict(getattr(analog_index, "ref_smiles", {}))
    best_by_key_pol: dict[tuple[str, bool], tuple[int, dict]] = {}
    best_any: dict[str, tuple[int, dict]] = {}
    for pol, pidx in getattr(analog_index, "by_pol", {}).items():
        n_rep = len(pidx.keys)
        for j in range(n_rep):
            if rem_row_set and int(pidx.row_ids[j]) in rem_row_set:
                continue
            rk = str(pidx.keys[j])
            ik = str(pidx.ik14s[j])
            if rem_keys and (rk in rem_keys or ik in rem_keys):
                continue
            smi = ref_smiles.get(rk) or ref_smiles.get(ik, "")
            if not smi:
                continue
            a = int(pidx.off[j])
            b = int(pidx.off[j + 1])
            n_pk = b - a
            if n_pk <= 0:
                continue
            add_raw = str(pidx.adducts[j] or "")
            add_norm = normalize_adduct_alias(add_raw) or add_raw
            if add_norm in ad_index:
                add = add_norm
                carrier = int(ad_carrier[ad_index[add_norm]])
            elif add_raw in ad_index:
                add = add_raw
                carrier = int(ad_carrier[ad_index[add_raw]])
            else:
                add = add_norm
                carrier = int(carrier_of_adduct(add_norm)) if add_norm else -1
            is_neg = _is_neg_pol(pol, add)
            prev_pol = best_by_key_pol.get((rk, is_neg))
            prev_any = best_any.get(rk)
            need_pol = prev_pol is None or n_pk > prev_pol[0]
            need_any = prev_any is None or n_pk > prev_any[0]
            need_ik_pol = bool(ik and ik != rk and (ik, is_neg) not in best_by_key_pol)
            need_ik_any = bool(ik and ik != rk and ik not in best_any)
            if need_pol or need_any or need_ik_pol or need_ik_any:
                mz_a = np.asarray(pidx.mz[a:b], dtype=np.float32)
                in_a = np.asarray(pidx.inten[a:b], dtype=np.float32)
                mx = float(in_a.max()) if len(in_a) else 0.0
                w_a = np.sqrt(np.maximum(in_a, 0.0) / max(mx, 1e-12)).astype(np.float32)
                rec = {"smiles": smi, "mz": mz_a, "w": w_a, "adduct": add, "carrier": carrier, "is_neg": is_neg}
                if need_pol:
                    best_by_key_pol[(rk, is_neg)] = (n_pk, rec)
                if need_ik_pol:
                    best_by_key_pol[(ik, is_neg)] = (n_pk, rec)
                if need_any:
                    best_any[rk] = (n_pk, rec)
                if need_ik_any:
                    best_any[ik] = (n_pk, rec)

    lookup_pol = {k: v[1] for k, v in best_by_key_pol.items()}
    lookup_any = {k: v[1] for k, v in best_any.items()}

    def _lookup(key_or_smi: str, is_neg: bool | None = None) -> dict | None:
        if is_neg is not None:
            got = lookup_pol.get((key_or_smi, bool(is_neg)))
            if got is None:
                got = lookup_pol.get((key_or_smi, not bool(is_neg)))
            return dict(got) if got is not None else None
        got = lookup_any.get(key_or_smi)
        return dict(got) if got is not None else None

    return _lookup


def make_masked_writer_extra_fn(
    provider: WriterCandidateProvider,
    policy: SeedMaskPolicy,
    *,
    analog_lookup=None,
    db_seed_lookup=None,
    max_formulas: int = 4,
    max_candidates: int | None = None,
    device: torch.device | None = None,
    stage_gpu: bool = False,
    audit: Counter[str] | None = None,
    ref_smiles: dict[str, str] | None = None,
):
    inner = make_extra_candidates_fn(
        provider,
        analog_lookup=analog_lookup,
        db_seed_lookup=db_seed_lookup,
        max_formulas=max_formulas,
        max_candidates=max_candidates,
    )
    audit_c = audit if audit is not None else Counter()
    unwrapped = c3_online._unwrap_writer_extra_fn(inner)
    seeds_fn = unwrapped[1] if unwrapped is not None else None

    def _clean_pair(bag_ctx: dict, seeds_ctx: dict) -> tuple[dict, dict]:
        mid = str(bag_ctx.get("molecule_id") or "")
        raw_nbs = list(seeds_ctx.get("analog_neighbors") or ())
        clean_nbs, nb_drops = policy.filter_analog_neighbors(mid, raw_nbs, ref_smiles=ref_smiles)
        for k, v in nb_drops.items():
            audit_c[f"writer_filtered_nb_{k}"] += v

        clean_specs = []
        for item in seeds_ctx.get("spec_seeds") or ():
            rk, smi = str(item[0]), str(item[1])
            reason = policy.check_seed(mid, smi, key=rk)
            if reason:
                audit_c[f"writer_filtered_spec_{reason}"] += 1
                continue
            clean_specs.append(item)

        is_r2_self = bool(bag_ctx.get("is_round2_self_seed"))
        clean_cat = []
        if is_r2_self:
            clean_cat = [str(smi or "") for smi in (bag_ctx.get("cat_top_smiles") or ()) if str(smi or "")]
        else:
            for smi in bag_ctx.get("cat_top_smiles") or ():
                smi_s = str(smi or "")
                reason = policy.check_seed(mid, smi_s)
                if reason:
                    audit_c[f"writer_filtered_cat_{reason}"] += 1
                    continue
                clean_cat.append(smi_s)

        clean_pms3 = []
        for item in seeds_ctx.get("pms3_cores") or ():
            smi_p = str(item[0] or "") if item else ""
            reason = policy.check_seed(mid, smi_p)
            if reason:
                audit_c[f"writer_filtered_pms3_{reason}"] += 1
                continue
            clean_pms3.append(item)

        for nb in clean_nbs:
            if policy.check_seed(
                mid,
                str(nb.get("ref_smiles") or ""),
                key=str(nb.get("ref_metric_key") or nb.get("ref_key") or ""),
                ik14=str(nb.get("ref_ik14") or ""),
            ):
                audit_c["writer_seed_leaks"] += 1
        for item in clean_specs:
            if policy.check_seed(mid, str(item[1]), key=str(item[0])):
                audit_c["writer_seed_leaks"] += 1
        for item in clean_pms3:
            if policy.check_seed(mid, str(item[0])):
                audit_c["writer_seed_leaks"] += 1
        if not is_r2_self:
            for smi_s in clean_cat:
                if policy.check_seed(mid, smi_s):
                    audit_c["writer_seed_leaks"] += 1

        clean_bag_ctx = {**bag_ctx, "cat_top_smiles": clean_cat}
        clean_seeds_ctx = {
            **seeds_ctx,
            "analog_neighbors": clean_nbs,
            "spec_seeds": clean_specs,
            "pms3_cores": clean_pms3,
            "exclude_keys": set(seeds_ctx.get("exclude_keys") or ()) if is_r2_self else set(),
        }
        return clean_bag_ctx, clean_seeds_ctx

    def _masked_extra(bag_ctx: dict, seeds_ctx: dict) -> list[dict]:
        clean_bag_ctx, clean_seeds_ctx = _clean_pair(bag_ctx, seeds_ctx)
        if stage_gpu and device is not None and device.type == "cuda":
            provider.model.to(device)
            try:
                rows = inner(clean_bag_ctx, clean_seeds_ctx)
            finally:
                clear_ws = getattr(provider, "clear_workspaces", None)
                if callable(clear_ws):
                    clear_ws()
                provider.model.to(torch.device("cpu"))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            rows = inner(clean_bag_ctx, clean_seeds_ctx)
        audit_c["writer_queries"] += 1
        audit_c["writer_emitted"] += len(rows)
        return rows

    def _masked_batch(bag_ctxs: list[dict], seeds_ctxs: list[dict], *, batch_q: int = 16) -> list[list[dict]]:
        if seeds_fn is None or not callable(getattr(provider, "generate_for_queries", None)):
            return [_masked_extra(b, s) for b, s in zip(bag_ctxs, seeds_ctxs, strict=True)]
        out: list[list[dict]] = [[] for _ in range(len(bag_ctxs))]
        active_pos: list[int] = []
        writer_queries: list[dict] = []
        for idx, (b_ctx, s_ctx) in enumerate(zip(bag_ctxs, seeds_ctxs, strict=True)):
            clean_bag_ctx, clean_seeds_ctx = _clean_pair(b_ctx, s_ctx)
            scans = list(clean_bag_ctx.get("scans") or ())
            raw_f = clean_bag_ctx.get("top_formula_vecs") or clean_bag_ctx.get("top_formulas") or ()
            target_formulas = list(raw_f)[:max_formulas]
            if not scans or not target_formulas:
                audit_c["writer_queries"] += 1
                continue
            spec_seeds, db_seeds = seeds_fn(clean_bag_ctx, clean_seeds_ctx)
            q_fp = clean_bag_ctx.get("query_fp_probs")
            if q_fp is None:
                q_fp = clean_seeds_ctx.get("query_fp_probs")
            f_lls = clean_bag_ctx.get("top_formula_lls")
            excl_q = set(clean_seeds_ctx.get("exclude_keys") or ()) or None
            eff_max_c = (
                int(clean_bag_ctx["writer_max_candidates"])
                if clean_bag_ctx.get("writer_max_candidates") is not None
                else max_candidates
            )
            q_dict: dict[str, object] = {
                "scans": scans,
                "target_formulas": target_formulas,
                "spectral_analogs": spec_seeds or None,
                "db_seeds": db_seeds or None,
                "exclude_keys": excl_q,
                "max_candidates": eff_max_c,
            }
            if q_fp is not None:
                q_dict["query_fp_probs"] = q_fp
            if f_lls is not None:
                q_dict["formula_logliks"] = f_lls[: len(target_formulas)]
            if clean_bag_ctx.get("writer_preset") is not None:
                q_dict["preset"] = str(clean_bag_ctx["writer_preset"])
            if clean_bag_ctx.get("writer_draws_per_slice") is not None:
                q_dict["draws_per_slice"] = int(clean_bag_ctx["writer_draws_per_slice"])
            active_pos.append(idx)
            writer_queries.append(q_dict)
        if not writer_queries:
            return out
        eff_dev = device if device is not None else torch.device("cpu")
        if stage_gpu and eff_dev.type == "cuda":
            provider.model.to(eff_dev)
            try:
                decoded = c3_online._run_provider_generate_for_queries(
                    provider,
                    writer_queries,
                    batch_q=batch_q,
                    device=eff_dev,
                    cuda_graph_fallback=bool(getattr(provider, "use_cuda_graph", False)),
                )
            finally:
                clear_ws = getattr(provider, "clear_workspaces", None)
                if callable(clear_ws):
                    clear_ws()
                provider.model.to(torch.device("cpu"))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            decoded = c3_online._run_provider_generate_for_queries(
                provider,
                writer_queries,
                batch_q=batch_q,
                device=eff_dev,
                cuda_graph_fallback=bool(getattr(provider, "use_cuda_graph", False)),
            )
        for pos, rows in zip(active_pos, decoded, strict=True):
            out[pos] = rows
            audit_c["writer_queries"] += 1
            audit_c["writer_emitted"] += len(rows)
        return out

    _masked_extra.generate_batch = _masked_batch
    clear_ws = getattr(inner, "clear_workspaces", None) or getattr(provider, "clear_workspaces", None)
    if callable(clear_ws):
        _masked_extra.clear_workspaces = clear_ws
    return _masked_extra


def rank_c3_candidates(
    cands: list[dict],
    *,
    params: c3_gate.BayesianInterleaveParams = c3_gate.DEFAULT_BAYESIAN_INTERLEAVE,
    max_rank: int = MAX_RANK,
) -> list[dict]:
    if not cands or max_rank <= 0:
        return []
    valid_isos = [
        float(c["iso"])
        for c in cands
        if bool(c.get("iso_valid", False)) and math.isfinite(float(c.get("iso", 0.0)))
    ]
    has_iso = bool(valid_isos)
    iso_floor = (min(valid_isos) - 1.0) if has_iso else 0.0
    w_iso_eff = float(params.w_iso_rank) if has_iso else 0.0

    valid_wlps = [
        float(c["writer_logp"])
        for c in cands
        if c.get("writer_logp") is not None and math.isfinite(float(c["writer_logp"]))
    ]
    wlp_mean = float(np.mean(valid_wlps)) if len(valid_wlps) >= 2 else 0.0
    wlp_std = float(np.std(valid_wlps)) if len(valid_wlps) >= 2 else 0.0
    scored: list[tuple[float, str, dict]] = []
    for c in cands:
        key = str(c.get("key") or "")
        if not key:
            continue
        s1 = float(c.get("s1", 0.0))
        cr = float(c.get("cross", 0.0))
        isok = bool(c.get("iso_valid", False))
        iso = float(c.get("iso", 0.0)) if (isok and math.isfinite(float(c.get("iso", 0.0)))) else iso_floor
        an = float(c.get("an", 0.0))
        pm = float(c.get("pms3", 0.0))
        pr = float(c.get("prior", 0.0))
        wlp_raw = c.get("writer_logp")
        wlp_z = (
            float(np.clip((float(wlp_raw) - wlp_mean) / wlp_std, -4.0, 4.0))
            if (wlp_raw is not None and math.isfinite(float(wlp_raw)) and wlp_std > 1e-6)
            else 0.0
        )
        wc_t = math.log1p(max(float(c.get("writer_count", 0) or 0), 0.0))
        tot = (
            float(params.w_s1_rank) * s1
            + float(params.w_cross_rank) * cr
            + w_iso_eff * iso
            + float(params.w_an_rank) * an
            + float(params.w_pms3_rank) * pm
            + float(params.w_prior_rank) * pr
            + float(params.w_writer_logp_rank) * wlp_z
            + float(params.w_writer_count_rank) * wc_t
        )
        scored.append((tot, key, c))
    scored.sort(key=lambda x: (-x[0], x[1]))

    seen: set[str] = set()
    ranked: list[dict] = []
    for tot, key, c in scored:
        if key in seen:
            continue
        seen.add(key)
        ranked.append({**c, "rank_score": float(tot)})
        if len(ranked) >= max_rank:
            break
    return ranked


def build_issued_dataframe(ranked_by_mid: dict[str, list[dict]], mol_ids: list[str] | None = None) -> pl.DataFrame:
    rows: list[dict] = []
    ordered_mids = mol_ids if mol_ids is not None else sorted(ranked_by_mid.keys())
    for mid in ordered_mids:
        cands = ranked_by_mid.get(mid, ())
        for rk_i, c in enumerate(cands[:MAX_RANK], 1):
            rows.append({"molecule_id": str(mid), "rank": int(rk_i), "key": str(c["key"])})
    if not rows:
        return pl.DataFrame(schema={"molecule_id": pl.String, "rank": pl.Int64, "key": pl.String})
    return pl.DataFrame(rows, schema={"molecule_id": pl.String, "rank": pl.Int64, "key": pl.String})


def summarize_subset_results(
    mol_ids: list[str],
    truth_key: dict[str, str],
    ranked_by_mid: dict[str, list[dict]],
    raw_by_mid: dict[str, list[dict]],
    query_times: list[float],
    total_elapsed_s: float,
    leak_report: dict[str, int],
) -> dict:
    n = max(len(mol_ids), 1)
    rrs: list[float] = []
    t1 = 0
    t5 = 0
    h25 = 0
    top1_routes: Counter[str] = Counter()
    top5_routes: Counter[str] = Counter()
    hit25_routes: Counter[str] = Counter()
    scored_routes: Counter[str] = Counter()
    writer_hits = {"top1": 0, "top5": 0, "hit25": 0, "scored_cands": 0}
    edit_hits = {"top1": 0, "top5": 0, "hit25": 0, "scored_cands": 0}

    for mid in mol_ids:
        tk = truth_key[mid]
        for c in raw_by_mid.get(mid, ()):
            rt_head = str(c.get("route") or "other").split(":", 1)[0]
            scored_routes[rt_head] += 1
            if rt_head == "c3_writer":
                writer_hits["scored_cands"] += 1
            else:
                edit_hits["scored_cands"] += 1
        ranked = ranked_by_mid.get(mid, [])
        pos = next((j for j, c in enumerate(ranked[:MAX_RANK]) if str(c["key"]) == tk), -1)
        if pos >= 0:
            rrs.append(1.0 / (pos + 1))
            rt_head = str(ranked[pos].get("route") or "other").split(":", 1)[0]
            h25 += 1
            hit25_routes[rt_head] += 1
            target_bucket = writer_hits if rt_head == "c3_writer" else edit_hits
            target_bucket["hit25"] += 1
            if pos < 5:
                t5 += 1
                top5_routes[rt_head] += 1
                target_bucket["top5"] += 1
            if pos == 0:
                t1 += 1
                top1_routes[rt_head] += 1
                target_bucket["top1"] += 1
        else:
            rrs.append(0.0)

    med_q = float(np.median(query_times)) if query_times else 0.0
    mean_q = float(np.mean(query_times)) if query_times else 0.0
    return {
        "n": len(mol_ids),
        "rr": round(float(np.mean(rrs)), 4),
        "top1": round(t1 / n, 4),
        "top1_count": t1,
        "top5": round(t5 / n, 4),
        "top5_count": t5,
        "hit25": round(h25 / n, 4),
        "hit25_count": h25,
        "median_query_s": round(med_q, 4),
        "mean_query_s": round(mean_q, 4),
        "total_elapsed_s": round(float(total_elapsed_s), 2),
        "route_breakdown": {
            "top1_routes": dict(top1_routes.most_common()),
            "top5_routes": dict(top5_routes.most_common()),
            "hit25_routes": dict(hit25_routes.most_common()),
            "scored_routes": dict(scored_routes.most_common()),
            "writer_hits": writer_hits,
            "edit_hits": edit_hits,
        },
        "mask_leaks": leak_report,
    }


def _raw_ce_list(val: object) -> list[float]:
    if val is None:
        return []
    if isinstance(val, (int, float)):
        return [float(val)] if np.isfinite(float(val)) else []
    if isinstance(val, (list, tuple)):
        return [float(x) for x in val if x is not None and np.isfinite(float(x))]
    out: list[float] = []
    for tok in str(val).replace(";", ",").replace("/", ",").split(","):
        tok = tok.strip().lower().replace("ev", "").replace("v", "").strip()
        try:
            f = float(tok)
            if np.isfinite(f):
                out.append(f)
        except ValueError:
            pass
    return out


def _build_own_groups(analog_index: object | None) -> dict[str, set[str]]:
    own_map = getattr(analog_index, "own_map", None) if analog_index is not None else None
    if not isinstance(own_map, dict) or not own_map:
        return {}
    by_ck: dict[str, set[str]] = {}
    for ik, ck in own_map.items():
        grp = by_ck.get(ck)
        if grp is None:
            grp = {ck}
            by_ck[ck] = grp
        grp.add(ik)
    groups: dict[str, set[str]] = {}
    for ck, grp in by_ck.items():
        groups[ck] = grp
        for member in grp:
            prev = groups.get(member)
            if prev is None:
                groups[member] = grp
            elif prev is not grp:
                merged = prev | grp
                for item in merged:
                    groups[item] = merged
    return groups


def _expand_analog_keys(
    raw_keys: set[str],
    mk_aliases: dict[str, set[str]],
    own_groups: dict[str, set[str]] | None = None,
    *,
    analog_index: object | None = None,
) -> set[str]:
    if not raw_keys:
        return set()
    eff_own = own_groups if own_groups is not None else _build_own_groups(analog_index)
    out = set(raw_keys)
    frontier = set(raw_keys)
    while frontier:
        nxt: set[str] = set()
        for k in frontier:
            if eff_own:
                grp = eff_own.get(k)
                if grp:
                    for m in grp:
                        if m not in out:
                            out.add(m)
                            nxt.add(m)
            als = mk_aliases.get(k)
            if als:
                for m in als:
                    if m not in out:
                        out.add(m)
                        nxt.add(m)
        frontier = nxt
    return out


def _build_analog_mk_aliases(analog_index: object | None, workers: int = 1) -> dict[str, set[str]]:
    del workers
    if analog_index is None:
        return {}
    stub = SimpleNamespace(analog_index=analog_index, c1_lib=None, analog_mk_aliases=None)
    return cf_inference._get_analog_mk_aliases(stub)


def resolve_output_dirs(
    bench_dir: Path,
    tag: str,
    *,
    limit: int | None = None,
    out_dir: Path | None = None,
) -> tuple[Path, Path]:
    if out_dir is not None:
        return out_dir, out_dir / tag
    if limit is not None and int(limit) > 0:
        smoke_dir = bench_dir / "issued" / "_smoke" / tag
        return smoke_dir, smoke_dir
    iss_dir = bench_dir / "issued"
    return iss_dir, iss_dir / tag


def build_issued_meta(spec: SubsetSpec, gnps_sub_mode: str, leak_report: dict[str, int]) -> dict[str, object]:
    return {
        "subset": spec.name,
        "exclude_gnps_sub": bool(spec.exclude_gnps_sub and gnps_sub_mode == "strict"),
        "gnps_sub_mode": str(gnps_sub_mode),
        "exclude_f0_panel": bool(spec.exclude_f0_panel),
        "exclude_enveda_only": bool(spec.exclude_enveda_only),
        "tan_cap": float(spec.tan_cap),
        "total_leaks": int(leak_report.get("total_leaks", 0)),
    }


def write_issued_if_clean(
    iss_df: pl.DataFrame,
    iss_path: Path,
    leak_report: dict[str, int],
    subset: str,
    *,
    meta: dict[str, object] | None = None,
) -> None:
    if int(leak_report.get("total_leaks", 0)) != 0:
        raise AssertionError(f"mask leak detected on {subset}: {leak_report}")
    iss_path.parent.mkdir(parents=True, exist_ok=True)
    iss_df.write_parquet(iss_path)
    if meta is not None:
        iss_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _load_raw_top_candidates(
    raw_top_path: Path | None,
    all_mids: list[str],
    cat: object,
    store_smi: tuple[np.ndarray, np.ndarray] | None,
    ext_smi: list[str],
    store_dir: Path,
    *,
    qm_map: dict[str, float] | None = None,
    max_ext_ppm: float = 500.0,
) -> dict[str, list[tuple[str, str]]]:
    if raw_top_path is None or not raw_top_path.is_file():
        return {}
    df = pl.read_parquet(raw_top_path).filter(pl.col("molecule_id").is_in(all_mids))
    if df.is_empty():
        return {}
    store_ik_p = store_dir / "ik14.npy"
    store_ik = np.load(store_ik_p, mmap_mode="r") if store_ik_p.is_file() else None
    cat_n = int(getattr(cat, "n", 0))
    cat_x = int(getattr(cat, "x", len(ext_smi)))
    ext_df = getattr(cat, "ext", None)
    ext_ik = ext_df["ik14"].fill_null("").to_list() if (cat_x > 0 and ext_df is not None and "ik14" in ext_df.columns) else []
    ext_mass = getattr(cat, "ext_mass", None)
    heap, off = store_smi if store_smi is not None else (None, None)

    def _row_key_smi(row_i: int) -> tuple[str, str, float | None]:
        if 0 <= row_i < cat_n and heap is not None and off is not None:
            a = int(off[row_i])
            b = int(off[row_i + 1])
            smi = bytes(heap[a:b]).decode("ascii", errors="ignore")
            ik = ""
            if store_ik is not None:
                raw_ik = store_ik[row_i]
                ik = raw_ik.decode("ascii", errors="ignore") if isinstance(raw_ik, (bytes, np.bytes_)) else str(raw_ik)
            return ik, smi, None
        if cat_n <= row_i < cat_n + cat_x:
            ei = row_i - cat_n
            em = float(ext_mass[ei]) if (ext_mass is not None and ei < len(ext_mass)) else None
            return (str(ext_ik[ei]) if ei < len(ext_ik) else ""), str(ext_smi[ei]), em
        if row_i >= cat_n + cat_x:
            raise ValueError(
                f"raw_top row {row_i} out of bounds for catalogue (n={cat_n}, x={cat_x}); check --cat-dir vs --raw-top"
            )
        return "", "", None

    ext_ppms: list[float] = []
    out: dict[str, list[tuple[str, str]]] = {}
    for mid_t, grp in df.group_by("molecule_id", maintain_order=True):
        mid = str(mid_t[0])
        qm_val = float(qm_map[mid]) if (qm_map is not None and mid in qm_map and qm_map[mid] is not None) else float("nan")
        sc = (
            grp["s1"].to_numpy().astype(np.float64)
            + grp["cross"].to_numpy().astype(np.float64)
            + 0.75 * grp["prior"].to_numpy().astype(np.float64)
            + (4.0 * grp["isophys_score"].to_numpy().astype(np.float64) if "isophys_score" in grp.columns else 0.0)
        )
        rows = grp["row"].to_numpy().astype(np.int64)
        ord_g = np.argsort(-sc, kind="stable")[:64]
        pairs: list[tuple[str, str]] = []
        for idx in ord_g.tolist():
            ik, smi, em = _row_key_smi(int(rows[idx]))
            if em is not None and math.isfinite(em) and math.isfinite(qm_val) and qm_val > 0.0:
                ext_ppms.append(abs(em - qm_val) / qm_val * 1e6)
            if smi:
                pairs.append((ik, smi))
        out[mid] = pairs
    if ext_ppms:
        med_ppm = float(np.median(ext_ppms))
        if med_ppm > float(max_ext_ppm):
            raise ValueError(
                f"raw_top extension rows mismatch catalogue: median |ext_mass - qm| = {med_ppm:.1f} ppm > {max_ext_ppm:.1f} ppm "
                f"(n_ext={len(ext_ppms)}); pass matching --cat-dir for --raw-top"
            )
    return out


def _search_analog_neighbors_for_subset(
    analog_index: analog_engine.AnalogIndex,
    q_df_sub: pl.DataFrame,
    removed_rows: np.ndarray,
    removed_keys: set[str],
    policy: SeedMaskPolicy,
    *,
    top_k: int = 128,
) -> tuple[dict[str, list[dict]], Counter[str]]:
    if q_df_sub.is_empty():
        return {}, Counter()
    has_inst = "instrument_type" in q_df_sub.columns
    raw_rows: list[dict] = []
    if has_inst:
        is_tims = pl.col("instrument_type").eq_missing(panel.TIMSTOF)
        parts = [(q_df_sub.filter(is_tims), True), (q_df_sub.filter(~is_tims), False)]
    else:
        parts = [(q_df_sub, True)]
    extra_k = min(256, max((len(v) for v in policy.per_mol_removed_keys.values()), default=0))
    for part_df, use_shift in parts:
        if part_df.is_empty():
            continue
        raw_rows.extend(
            analog_index.search_batch(
                part_df,
                removed_rows,
                removed_keys=removed_keys,
                top_k=top_k + extra_k,
                hidden_electron_shift=use_shift,
            )
        )
    ref_smiles = getattr(analog_index, "ref_smiles", {})
    by_mid_raw: dict[str, list[dict]] = {}
    for row in raw_rows:
        by_mid_raw.setdefault(str(row["molecule_id"]), []).append(row)

    out: dict[str, list[dict]] = {}
    drops_total: Counter[str] = Counter()
    mk_cache: dict[str, str] = {}
    for mid, rlist in by_mid_raw.items():
        clean_list, drops = policy.filter_analog_neighbors(mid, rlist, ref_smiles=ref_smiles)
        drops_total.update(drops)
        dedup: dict[str, dict] = {}
        for nb in clean_list:
            rsmi = str(nb.get("ref_smiles") or "")
            rk = str(nb.get("ref_key") or "")
            rmk = _canon_key_cached(rsmi, mk_cache) if rsmi else rk
            nb["ref_metric_key"] = rmk
            prev = dedup.get(rmk)
            if prev is None or float(nb["sim_joint"]) > float(prev["sim_joint"]):
                dedup[rmk] = nb
        out[mid] = sorted(dedup.values(), key=lambda r: -float(r["sim_joint"]))[:top_k]
    return out, drops_total


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--bag-ckpt", type=Path, default=DEFAULT_BAG_CKPT)
    ap.add_argument("--iso-ckpt", type=Path, default=DEFAULT_ISO_CKPT)
    ap.add_argument("--iso-analog-idx", type=Path, default=DEFAULT_ISO_ANALOG_IDX)
    ap.add_argument("--no-iso-analog", action="store_true")
    ap.add_argument("--writer-ckpt", type=Path, default=None)
    ap.add_argument("--writer-draws", type=int, default=256)
    ap.add_argument("--writer-temp", type=float, default=0.9)
    ap.add_argument("--writer-top-k", type=int, default=64)
    ap.add_argument("--round2-refine", action="store_true")
    ap.add_argument("--round2-draws", type=int, default=64)
    ap.add_argument("--round2-max-cands", type=int, default=48)
    ap.add_argument("--writer-preset", type=str, default="auto", choices=("auto", *PORTFOLIO_PRESETS.keys()))
    ap.add_argument("--writer-max-formulas", type=int, default=4)
    ap.add_argument("--writer-seed", type=int, default=0)
    ap.add_argument("--writer-compile", action="store_true")
    ap.add_argument("--writer-cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gnps-sub-mode", choices=("strict", "none"), default="strict")
    ap.add_argument("--vocab-dir", type=Path, default=DEFAULT_VOCAB_DIR)
    ap.add_argument("--subsets", type=str, default=",".join(SUBSET_ORDER))
    ap.add_argument("--stage-gpu", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bench-dir", type=Path, default=DEFAULT_BENCH_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--cat-dir", type=Path, default=DEFAULT_CAT_DIR)
    ap.add_argument("--raw-top", type=Path, default=DEFAULT_RAW_TOP)
    ap.add_argument("--max-iso-cands", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-extlib", action="store_true")
    ap.add_argument("--no-pubchem", action="store_true")
    ap.add_argument("--no-pubchem-2edit", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_all = time.perf_counter()

    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    unknown = [s for s in subsets if s not in SUBSET_SPECS]
    if unknown:
        raise ValueError(f"unknown subsets {unknown}; expected subset of {SUBSET_ORDER}")

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_dev = torch.device("cpu") if (args.stage_gpu and device.type == "cuda") else device

    bench_dir: Path = args.bench_dir
    mask_dfs: dict[str, pl.DataFrame] = {}
    subset_mids: dict[str, list[str]] = {}
    all_mids_set: set[str] = set()
    for sub in subsets:
        spec = SUBSET_SPECS[sub]
        df_m = pl.read_parquet(bench_dir / spec.mask_file).sort("bag")
        if args.limit is not None and args.limit > 0:
            df_m = df_m.head(int(args.limit))
        mask_dfs[sub] = df_m
        mids = [str(m) for m in df_m["molecule_id"].to_list()]
        subset_mids[sub] = mids
        all_mids_set.update(mids)
    all_mids = sorted(all_mids_set)

    ann_f0 = (
        pl.read_parquet(DEFAULT_PANEL_DIR / "annotated_cal.parquet")
        .filter(pl.col("fold") == 0)
        .join(
            pl.read_parquet(DEFAULT_PANEL_DIR / "staged_bags.parquet", columns=["molecule_id", "query_mass"]),
            on="molecule_id",
            how="left",
        )
    )
    struct = pl.read_parquet(DEFAULT_CORPUS_STRUCT, columns=["mol_id", "key", "smiles", "libs", "train_ik14s"])
    smi_by_key = dict(zip(struct["key"].to_list(), struct["smiles"].to_list(), strict=True))
    mol_id_to_keys: dict[int, tuple[str, ...]] = {}
    key_to_all_keys: dict[str, tuple[str, ...]] = {}
    enveda_keys: set[str] = set()
    for mid_i, k, lbs, tiks in zip(
        struct["mol_id"].to_list(),
        struct["key"].to_list(),
        struct["libs"].to_list(),
        struct["train_ik14s"].to_list(),
        strict=True,
    ):
        ks = tuple(x for x in (str(k) if k else "", *(str(t) for t in (tiks or ()) if t)) if x)
        mol_id_to_keys[int(mid_i)] = ks
        if k:
            key_to_all_keys[str(k)] = ks
        if lbs and all(str(lb).startswith("enveda") for lb in lbs):
            enveda_keys.update(ks)

    def _keys_from_mol_id_npy(path: Path) -> set[str]:
        if not path.is_file():
            return set()
        out_k: set[str] = set()
        for mi in np.load(path).tolist():
            out_k.update(mol_id_to_keys.get(int(mi), ()))
        return out_k

    enveda_keys |= _keys_from_mol_id_npy(bench_dir / "exclude_enveda_only_mol_ids.npy")
    f0_panel_keys: set[str] = set(ann_f0["key"].drop_nulls().to_list())
    for k in list(f0_panel_keys):
        f0_panel_keys.update(key_to_all_keys.get(k, ()))
    f0_panel_keys |= _keys_from_mol_id_npy(bench_dir / "exclude_f0_panel_mol_ids.npy")

    absent_keys: set[str] = set()
    roster_p = DATA_ROOT / "data/tmp/crossfit_20261212/roster.parquet"
    if roster_p.is_file():
        for k in pl.read_parquet(roster_p, columns=["key", "absent"]).filter(pl.col("absent"))["key"].unique().to_list():
            ks = str(k)
            absent_keys.add(ks)
            absent_keys.update(key_to_all_keys.get(ks, ()))

    fold0_buf_keys: set[str] = set()
    folds_p = DATA_ROOT / "data/tmp/crossfit_20261212/folds.parquet"
    if folds_p.is_file():
        fdf = pl.read_parquet(folds_p, columns=["mol_id", "key", "fold", "buffer"]).filter(
            (pl.col("fold") == 0) | ((pl.col("buffer") & 1) != 0)
        )
        for mi, k in zip(fdf["mol_id"].to_list(), fdf["key"].to_list(), strict=True):
            if k:
                fold0_buf_keys.add(str(k))
            fold0_buf_keys.update(mol_id_to_keys.get(int(mi), ()))

    gnps_sub_keys: dict[str, set[str]] = {}
    gnps_sub_p = bench_dir / "gnps_sub_mol_ids.parquet"
    if gnps_sub_p.is_file():
        gdf = pl.read_parquet(gnps_sub_p)
        for g_name, mids_g in zip(gdf["gnps_sub"].to_list(), gdf["mol_ids"].to_list(), strict=True):
            ks_g: set[str] = set()
            for mi in mids_g or ():
                ks_g.update(mol_id_to_keys.get(int(mi), ()))
            gnps_sub_keys[str(g_name)] = ks_g

    sub_f0 = ann_f0.filter(pl.col("molecule_id").is_in(all_mids))
    truth_key = {str(m): str(k) for m, k in zip(sub_f0["molecule_id"].to_list(), sub_f0["key"].to_list(), strict=True)}
    for df_m in mask_dfs.values():
        for m, k in zip(df_m["molecule_id"].to_list(), df_m["key"].to_list(), strict=True):
            truth_key.setdefault(str(m), str(k))
    truth_smi = {m: smi_by_key.get(k, "") for m, k in truth_key.items()}
    qm_map = {
        str(m): float(q) if q is not None else float("nan")
        for m, q in zip(sub_f0["molecule_id"].to_list(), sub_f0["query_mass"].to_list(), strict=True)
    }
    mid_to_batch = {
        str(m): int(b) for m, b in zip(sub_f0["molecule_id"].to_list(), sub_f0["batch"].to_list(), strict=True)
    }
    batches = sorted(set(mid_to_batch.values()))

    q_df = pl.concat(
        [
            pl.read_parquet(DEFAULT_QUERIES_DIR / f"batch{b:02d}/test.parquet").filter(pl.col("molecule_id").is_in(all_mids))
            for b in batches
        ]
    )
    q_scans_by_mid: dict[str, list[dict]] = {}
    for row in q_df.iter_rows(named=True):
        q_scans_by_mid.setdefault(str(row["molecule_id"]), []).append(
            {
                "mz": np.asarray(row["ms2_mzs"] or [], dtype=np.float64),
                "intensity": np.asarray(row["ms2_normalized_intensities"] or [], dtype=np.float32),
                "precursor_mz": float(row["precursor_mz"]) if row["precursor_mz"] is not None else float("nan"),
                "adduct": str(row["adduct"] or "[M+H]+"),
                "ce": _raw_ce_list(row.get("collision_energy_ev")),
            }
        )

    train_meta = pl.read_parquet(DEFAULT_TRAIN_PATH, columns=["ingest_lib", "inchikey14"])
    train_libs = train_meta["ingest_lib"].fill_null("").to_list()
    train_iks = train_meta["inchikey14"].fill_null("").to_list()
    rows_by_lib: dict[str, list[int]] = {}
    for r_i, lb in enumerate(train_libs):
        rows_by_lib.setdefault(lb, []).append(r_i)
    batch_rem_rows: dict[int, np.ndarray] = {}
    rem_batch_p = DEFAULT_PANEL_DIR / "removal_by_batch.parquet"
    if rem_batch_p.is_file():
        rbf = pl.read_parquet(rem_batch_p)
        for b_i, r_all in zip(rbf["batch"].to_list(), rbf["remove_rows_all"].to_list(), strict=True):
            batch_rem_rows[int(b_i)] = np.asarray(r_all, dtype=np.int64)

    bag_model, _, bag_adduct_names, _ = load_bag_checkpoint(args.bag_ckpt, load_dev)
    bag_spectra, neutral, mol_ids_bag, scan_groups = _pack_test_spectra(q_df, bag_adduct_names)
    bag_scans_by_mid: dict[str, np.ndarray] = {}
    for mid_b, grp in zip(mol_ids_bag, scan_groups, strict=True):
        row_s = np.full(MAX_SCANS, -1, dtype=np.int32)
        use = grp[:MAX_SCANS]
        row_s[: len(use)] = use
        bag_scans_by_mid[str(mid_b)] = row_s
        if str(mid_b) not in qm_map or not math.isfinite(qm_map[str(mid_b)]):
            ms = neutral[np.asarray(use, dtype=np.int64)]
            ms = ms[np.isfinite(ms)]
            qm_map[str(mid_b)] = float(np.median(ms)) if len(ms) else float("nan")

    iso_model = load_isophys_checkpoint(args.iso_ckpt, load_dev, use_ema=True)
    iso_analog_index = None
    if (
        not args.no_iso_analog
        and bool(getattr(getattr(iso_model, "cfg", None), "bilat_analog", False))
        and args.iso_analog_idx is not None
    ):
        iso_an_p = Path(args.iso_analog_idx)
        iso_an_mm = iso_an_p.with_suffix(".mmap")
        if iso_an_p.is_file() or (iso_an_mm.is_dir() and (iso_an_mm / "schema.txt").is_file()):
            iso_analog_index = IsoPhysAnalogIndex.load(iso_an_p)

    cat = catalogue.Catalogue(store=DEFAULT_STORE_DIR, directory=args.cat_dir)
    store_smi, ext_smi = _load_smiles_lookup(DEFAULT_STORE_DIR, cat)
    base_pc_index = (
        None
        if args.no_pubchem
        else c3_pubchem_guided.PubChemFormulaIndex.from_catalogue(cat, store_smi=store_smi)
    )
    raw_top_pairs = _load_raw_top_candidates(
        args.raw_top,
        all_mids,
        cat,
        store_smi,
        ext_smi,
        DEFAULT_STORE_DIR,
        qm_map=qm_map,
    )

    ext_gnps = None if args.no_extlib else (DEFAULT_GNPS_DIR if (DEFAULT_GNPS_DIR / "ext_meta.parquet").is_file() else None)
    ext_mb = None if args.no_extlib else (DEFAULT_MASSBANK_PATH if DEFAULT_MASSBANK_PATH.is_file() else None)
    ext_canon = DEFAULT_EXT_CANON_CACHE if DEFAULT_EXT_CANON_CACHE.is_file() else None
    analog_index = analog_engine.AnalogIndex(
        DEFAULT_TRAIN_PATH,
        device=str(device),
        ext_gnps_dir=ext_gnps,
        ext_mb_path=ext_mb,
        ext_canon_cache=ext_canon,
        write_ext_canon_cache=False,
        offload_coo=bool(args.stage_gpu and device.type == "cuda"),
        use_own_map=True,
    )
    mk_aliases = _build_analog_mk_aliases(analog_index, workers=int(args.workers))
    own_groups = _build_own_groups(analog_index)

    vocab_p, bank_p = c3_online.resolve_c3_vocab_paths([args.vocab_dir, DATA_ROOT / "data/tmp/crossfit_20261212"], args.vocab_dir)
    vocab = c3_online.load_rgroup_vocab_parquet(vocab_p) if vocab_p is not None else {}
    bank = c3_online.load_partner_bank_parquet(bank_p) if bank_p is not None else {}

    writer_provider: WriterCandidateProvider | None = None
    writer_adduct_vocab: AdductVocab | None = None
    if args.writer_ckpt is not None:
        writer_adduct_vocab = AdductVocab(DEFAULT_ADDUCTS_PATH.read_text(encoding="utf-8").splitlines())
        n_slices = (
            len(PORTFOLIO_PRESETS[args.writer_preset][0])
            if args.writer_preset in PORTFOLIO_PRESETS
            else len(PORTFOLIO_PRESETS["lib_only"][0])
        )
        draws_per_slice = max(1, (int(args.writer_draws) + n_slices - 1) // n_slices)
        width = min(64, draws_per_slice)
        writer_provider = WriterCandidateProvider.from_checkpoint(
            args.writer_ckpt,
            writer_adduct_vocab,
            device=load_dev,
            preset=args.writer_preset,
            draws_per_slice=draws_per_slice,
            total_draws=int(args.writer_draws),
            width=width,
            max_candidates=int(args.writer_top_k),
            seed=int(args.writer_seed),
            temp_scale=float(args.writer_temp),
            use_compile=bool(args.writer_compile),
            use_cuda_graph=bool(args.writer_cuda_graph and device.type == "cuda"),
        )

    seed_cache: dict[str, tuple[object | None, str]] = {}
    truth_fp_skel = {m: seed_fp_and_skel(truth_smi.get(m, ""), seed_cache) for m in all_mids}

    assets = SimpleNamespace(
        device=device,
        bag_model=bag_model,
        isophys_model=iso_model,
        isophys_analog_index=iso_analog_index,
        analog_index=analog_index,
        cat=cat,
        store_smi=store_smi,
    )

    iss_dir, tag_dir = resolve_output_dirs(bench_dir, args.tag, limit=args.limit, out_dir=args.out_dir)
    iss_dir.mkdir(parents=True, exist_ok=True)
    tag_dir.mkdir(parents=True, exist_ok=True)

    shared_ik14_to_mk: dict[str, set[str]] | None = None
    if args.limit is None:
        union_iks: set[str] = set()
        for sub_u in subsets:
            spec_u = SUBSET_SPECS[sub_u]
            df_u = mask_dfs[sub_u]
            for col_u in (spec_u.lib_col, spec_u.db_col):
                if col_u in df_u.columns:
                    for lst in df_u[col_u].to_list():
                        if lst:
                            union_iks.update(str(x) for x in lst)
        shared_ik14_to_mk = bench_f0._resolve_ik14_metric_keys(union_iks, db_path=DEFAULT_DB_STRUCTURES)

    all_summaries: dict[str, dict] = {}
    for sub in subsets:
        t_sub = time.perf_counter()
        spec = SUBSET_SPECS[sub]
        df_m = mask_dfs[sub]
        mids = subset_mids[sub]

        base_rem_keys: set[str] = set()
        if spec.exclude_enveda_only:
            base_rem_keys |= enveda_keys
        if spec.exclude_absent:
            base_rem_keys |= absent_keys
        if spec.exclude_f0_panel:
            base_rem_keys |= f0_panel_keys
        if spec.exclude_fold_disjoint:
            base_rem_keys |= fold0_buf_keys
        rem_keys_eff = _expand_analog_keys(base_rem_keys, mk_aliases, own_groups)

        rem_row_parts: list[np.ndarray] = []
        for lb in spec.exclude_ingest_libs:
            r_lb = rows_by_lib.get(lb)
            if r_lb:
                rem_row_parts.append(np.asarray(r_lb, dtype=np.int64))
        ik_row_hits = [r_i for r_i, ik in enumerate(train_iks) if ik and ik in rem_keys_eff]
        if ik_row_hits:
            rem_row_parts.append(np.asarray(ik_row_hits, dtype=np.int64))
        sub_batches = sorted({mid_to_batch[m] for m in mids if m in mid_to_batch})
        for b_i in sub_batches:
            if b_i in batch_rem_rows and len(batch_rem_rows[b_i]) > 0:
                rem_row_parts.append(batch_rem_rows[b_i])
        removed_rows = np.unique(np.concatenate(rem_row_parts)) if rem_row_parts else np.zeros(0, dtype=np.int64)

        per_mol_rem: dict[str, set[str]] = {}
        for row in df_m.iter_rows(named=True):
            mid = str(row["molecule_id"])
            raw_pm = (
                {str(x) for x in (row[spec.lib_col] or ()) if x}
                | {str(x) for x in (row[spec.db_col] or ()) if x}
                | {str(row["key"])}
            )
            if spec.exclude_gnps_sub and args.gnps_sub_mode == "strict" and "gnps_sub" in row:
                for g_name in row["gnps_sub"] or ():
                    raw_pm |= gnps_sub_keys.get(str(g_name), set())
            per_mol_rem[mid] = _expand_analog_keys(raw_pm, mk_aliases, own_groups)

        policy = SeedMaskPolicy(
            tan_cap=spec.tan_cap,
            removed_keys=rem_keys_eff,
            per_mol_removed_keys=per_mol_rem,
            truth_fp_skel={m: truth_fp_skel[m] for m in mids},
            seed_cache=seed_cache,
        )

        q_df_sub = q_df.filter(pl.col("molecule_id").is_in(mids))
        an_by_mid, an_drops = _search_analog_neighbors_for_subset(
            analog_index,
            q_df_sub,
            removed_rows,
            rem_keys_eff,
            policy,
            top_k=128,
        )

        cat_top_smis: dict[str, list[str]] = {}
        cat_drops: Counter[str] = Counter()
        for m in mids:
            clean_smis, c_d = policy.filter_smiles_pairs(m, raw_top_pairs.get(m, []), limit=16)
            cat_top_smis[m] = clean_smis
            cat_drops.update(c_d)

        masked_pc = MaskedPubChemFormulaIndex(base_pc_index, policy) if base_pc_index is not None else None

        writer_audit: Counter[str] = Counter()
        extra_fn = None
        if writer_provider is not None and writer_adduct_vocab is not None:
            an_lookup = build_analog_lookup(
                analog_index,
                writer_adduct_vocab,
                removed_rows=removed_rows,
                removed_keys=rem_keys_eff,
            )
            extra_fn = make_masked_writer_extra_fn(
                writer_provider,
                policy,
                analog_lookup=an_lookup,
                max_formulas=int(args.writer_max_formulas),
                max_candidates=int(args.writer_top_k),
                device=device,
                stage_gpu=False,
                audit=writer_audit,
                ref_smiles=getattr(analog_index, "ref_smiles", {}),
            )

        engine = AuditedOnlineC3Engine(
            assets,
            policy=policy,
            vocab=vocab,
            bank=bank,
            pubchem_index=masked_pc,
            use_pubchem=masked_pc is not None,
            use_pubchem_2edit=not args.no_pubchem_2edit,
            gate_c1_max=1e9,
            gate_iso_max=1e9,
            max_iso_cands=int(args.max_iso_cands),
            batch_size=int(args.batch_size),
            workers=int(args.workers),
            extra_candidates_fn=extra_fn,
            extra_candidates_model=writer_provider.model if writer_provider is not None else None,
            round2_refine=bool(args.round2_refine),
            round2_draws=int(args.round2_draws),
            round2_max_cands=int(args.round2_max_cands),
        )

        per_mol_tagged = {m: (per_mol_rem[m] | {f"{BENCH_MID_PREFIX}{m}"}) for m in mids}

        t_gen = time.perf_counter()
        raw_out, engine_stats = engine.generate_and_score(
            mids,
            {m: q_scans_by_mid.get(m, []) for m in mids},
            {m: qm_map.get(m, float("nan")) for m in mids},
            cat_top_smis_by_mid=cat_top_smis,
            analog_neighbors_by_mid=an_by_mid,
            bag_spectra=bag_spectra,
            bag_scans_by_mid={m: bag_scans_by_mid[m] for m in mids if m in bag_scans_by_mid},
            removed_rows=removed_rows,
            removed_keys=rem_keys_eff,
            per_mol_removed_keys=per_mol_tagged,
            strict=True,
            stage_gpu=bool(args.stage_gpu),
        )
        gen_elapsed_s = time.perf_counter() - t_gen
        total_elapsed_s = time.perf_counter() - t_sub

        ranked_by_mid = {m: rank_c3_candidates(raw_out.get(m, []), max_rank=MAX_RANK) for m in mids}
        iss_df = build_issued_dataframe(ranked_by_mid, mids)
        iss_path = iss_dir / f"{args.tag}__{sub}.parquet"

        expand_sum = sum(engine.expand_times.get(m, 0.0) for m in mids)
        shared_per_q = max(0.0, gen_elapsed_s - expand_sum) / max(len(mids), 1)
        query_times = [engine.expand_times.get(m, 0.0) + shared_per_q for m in mids]

        total_leaks = (
            int(engine.leak_counts["excl"])
            + int(engine.leak_counts["tan_cap"])
            + int(engine.leak_counts["skel"])
            + int(writer_audit["writer_seed_leaks"])
        )
        leak_report = {
            "total_leaks": total_leaks,
            "seed_excl_leaks": int(engine.leak_counts["excl"]),
            "seed_tan_cap_leaks": int(engine.leak_counts["tan_cap"]),
            "seed_skel_leaks": int(engine.leak_counts["skel"]),
            "writer_seed_leaks": int(writer_audit["writer_seed_leaks"]),
            "pubchem_filtered_excl": int(masked_pc.filtered_counts["excl"]) if masked_pc is not None else 0,
            "pubchem_filtered_tan_cap": int(masked_pc.filtered_counts["tan_cap"]) if masked_pc is not None else 0,
            "pubchem_filtered_skel": int(masked_pc.filtered_counts["skel"]) if masked_pc is not None else 0,
            "analog_filtered_excl": int(an_drops["excl"]),
            "analog_filtered_tan_cap": int(an_drops["tan_cap"]),
            "analog_filtered_skel": int(an_drops["skel"]),
            "pms3_filtered_excl": int(engine.pms3_filtered["excl"]),
            "pms3_filtered_tan_cap": int(engine.pms3_filtered["tan_cap"]),
            "pms3_filtered_skel": int(engine.pms3_filtered["skel"]),
            "cat_filtered_excl": int(cat_drops["excl"]),
            "cat_filtered_tan_cap": int(cat_drops["tan_cap"]),
            "cat_filtered_skel": int(cat_drops["skel"]),
        }

        write_issued_if_clean(
            iss_df,
            iss_path,
            leak_report,
            sub,
            meta=build_issued_meta(spec, str(args.gnps_sub_mode), leak_report),
        )

        res = summarize_subset_results(
            mids,
            {m: truth_key[m] for m in mids if m in truth_key},
            ranked_by_mid,
            raw_out,
            query_times,
            total_elapsed_s,
            leak_report,
        )
        res["issued_path"] = str(iss_path)
        res["engine_stats"] = engine_stats
        if args.limit is None:
            judged = bench_f0.judge_c3_bench(
                iss_path,
                sub,
                bench_dir=bench_dir,
                db_structures_path=DEFAULT_DB_STRUCTURES,
                ik14_to_mk=shared_ik14_to_mk,
                draws=0,
            )
            res["scoreboard_judge"] = {
                "rr": round(float(judged["overall"]["rr"]), 4),
                "top1": round(float(judged["top1"]), 4),
                "top5": round(float(judged["top5"]), 4),
                "hit25": round(float(judged["hit25"]), 4),
                "lib_mask_hits": int(judged["lib_mask_hits"]),
                "db_mask_hits": int(judged["db_mask_hits"]),
                "flags": list(judged["flags"]),
            }
        all_summaries[sub] = res

        rb = res["route_breakdown"]
        wh = rb["writer_hits"]
        eh = rb["edit_hits"]
        print(
            f"[c3-online-bench:{sub}] n={res['n']} RR={res['rr']:.4f} "
            f"Top1={res['top1']:.4f} ({res['top1_count']}/{res['n']}) "
            f"Top5={res['top5']:.4f} ({res['top5_count']}/{res['n']}) "
            f"Hit@25={res['hit25']:.4f} ({res['hit25_count']}/{res['n']}) "
            f"med_q={res['median_query_s']:.2f}s total={res['total_elapsed_s']:.1f}s "
            f"leaks={leak_report['total_leaks']} "
            f"writer_hits={wh['hit25']}(t1={wh['top1']}) edit_hits={eh['hit25']}(t1={eh['top1']}) "
            f"hit25_routes={rb['hit25_routes']} top1_routes={rb['top1_routes']}",
            flush=True,
        )

    payload = {
        "tag": args.tag,
        "bag_ckpt": str(args.bag_ckpt),
        "iso_ckpt": str(args.iso_ckpt),
        "cat_dir": str(args.cat_dir),
        "writer_ckpt": str(args.writer_ckpt) if args.writer_ckpt is not None else None,
        "writer_draws": int(args.writer_draws),
        "writer_temp": float(args.writer_temp),
        "writer_top_k": int(args.writer_top_k),
        "writer_cuda_graph": bool(args.writer_cuda_graph),
        "gnps_sub_mode": str(args.gnps_sub_mode),
        "vocab_dir": str(args.vocab_dir),
        "stage_gpu": bool(args.stage_gpu),
        "limit": args.limit,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "subsets": all_summaries,
    }
    summary_path = tag_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    hdr = f"{'subset':18s} | {'n':>3s} {'RR':>6s} {'Top1':>6s} {'Top5':>6s} {'Hit25':>6s} | {'medQ':>6s} {'totS':>6s} | {'leaks':>5s} | {'wrH25':>5s} {'edH25':>5s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for sub in subsets:
        r = all_summaries[sub]
        wh = r["route_breakdown"]["writer_hits"]
        eh = r["route_breakdown"]["edit_hits"]
        print(
            f"{sub:18s} | {r['n']:3d} {r['rr']:6.4f} {r['top1']:6.4f} {r['top5']:6.4f} {r['hit25']:6.4f} | "
            f"{r['median_query_s']:6.2f} {r['total_elapsed_s']:6.1f} | {r['mask_leaks']['total_leaks']:5d} | "
            f"{wh['hit25']:5d} {eh['hit25']:5d}"
        )
    print(f"\nWrote issued parquets to {iss_dir} and summary to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
