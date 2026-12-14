from __future__ import annotations

import contextlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from casmi.core.chem import metric_key
from casmi.pipeline.crossfit import analog_edits, analog_score

RDLogger.DisableLog("rdApp.*")

SCHEMA_VERSION = "analog_bridge_v1"
ROOT = Path(__file__).resolve().parents[4]
DEFAULT_COCONUT = ROOT / "data/tmp/public_cal_20261212/ds/casmi26-coconut-202609/coconut_structures.parquet"
DEFAULT_EXT_DIR = ROOT / "data/tmp/crossfit_20261212/catalogue"
DEFAULT_STRUCT = ROOT / "data/corpus/structures.parquet"
DEFAULT_CACHE = ROOT / "data/tmp/crossfit_20261212/analog_bridge_index"

NONZERO_EDITS: tuple[analog_edits.Edit, ...] = tuple(e for e in analog_edits.ALL_EDITS if abs(e.mass) >= 0.05)

_M2_GEN = None


def _get_m2_gen():
    global _M2_GEN
    if _M2_GEN is None:
        _M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=analog_score.FP_NBITS_M2)
    return _M2_GEN


def _fp_chunk(smiles_list: list[str]) -> np.ndarray:
    gen = _get_m2_gen()
    n = len(smiles_list)
    out = np.zeros((n, 256), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        if not smi:
            continue
        with contextlib.suppress(Exception):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            arr = gen.GetFingerprintAsNumPy(mol)
            out[i] = np.packbits(arr)
    return out


def compute_m2_packed(smiles_list: list[str], *, workers: int = 16, chunk_size: int = 8192) -> np.ndarray:
    n = len(smiles_list)
    if n == 0:
        return np.zeros((0, 256), dtype=np.uint8)
    if workers <= 1 or n < 1024:
        return _fp_chunk(smiles_list)
    chunks = [smiles_list[i : i + chunk_size] for i in range(0, n, chunk_size)]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        parts = list(ex.map(_fp_chunk, chunks))
    return np.vstack(parts)


class AnalogBridgeIndex:
    def __init__(
        self,
        *,
        cache_dir: Path = DEFAULT_CACHE,
        coconut_path: Path = DEFAULT_COCONUT,
        ext_dir: Path | None = DEFAULT_EXT_DIR,
        struct_path: Path | None = DEFAULT_STRUCT,
        workers: int = 16,
        force_rebuild: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        meta_p = self.cache_dir / "meta.json"
        tbl_p = self.cache_dir / "seeds.parquet"
        fp_p = self.cache_dir / "fp_m2.npy"
        mass_p = self.cache_dir / "mass.npy"

        ready = False
        if not force_rebuild and meta_p.exists() and tbl_p.exists() and fp_p.exists() and mass_p.exists():
            meta = json.loads(meta_p.read_text())
            if meta.get("schema") == SCHEMA_VERSION:
                ready = True

        if not ready:
            self._build(
                coconut_path=coconut_path,
                ext_dir=ext_dir,
                struct_path=struct_path,
                workers=workers,
            )

        tbl = pl.read_parquet(tbl_p)
        self.ik14 = np.asarray(tbl["ik14"].to_list(), dtype=object)
        self.smiles = np.asarray(tbl["smiles"].to_list(), dtype=object)
        self.source = tbl["source"].to_numpy().astype(np.uint8)
        self.mass = np.load(mass_p).astype(np.float64)
        self.fp_m2 = np.load(fp_p, mmap_mode="r")

    def _build(
        self,
        *,
        coconut_path: Path,
        ext_dir: Path | None,
        struct_path: Path | None,
        workers: int,
    ) -> None:
        t0 = time.time()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        seen: dict[str, tuple[str, float, int]] = {}

        if coconut_path.exists():
            coco = pl.read_parquet(
                coconut_path,
                columns=["inchikey", "canonical_smiles", "exact_mass", "annotation_level"],
            ).sort("annotation_level", descending=True)
            for ik, smi, m in zip(
                coco["inchikey"].to_list(),
                coco["canonical_smiles"].to_list(),
                coco["exact_mass"].to_list(),
                strict=True,
            ):
                if not ik or len(ik) < 14 or not smi or len(smi) > 180 or m is None or not np.isfinite(m) or m < 50.0 or m > 1500.0:
                    continue
                k14 = ik[:14]
                if k14 not in seen:
                    seen[k14] = (smi, float(m), 1)

        if ext_dir is not None and (ext_dir / "ext.parquet").exists() and (ext_dir / "ext_mass.npy").exists():
            ext = pl.read_parquet(ext_dir / "ext.parquet", columns=["ik14", "smiles", "charge"])
            emass = np.load(ext_dir / "ext_mass.npy")
            for k14, smi, chg, m in zip(
                ext["ik14"].to_list(),
                ext["smiles"].to_list(),
                ext["charge"].to_list(),
                emass.tolist(),
                strict=True,
            ):
                if not k14 or not smi or len(smi) > 180 or (chg is not None and chg != 0) or not np.isfinite(m) or m < 50.0 or m > 1500.0:
                    continue
                if k14 not in seen:
                    seen[k14] = (smi, float(m), 2)

        if struct_path is not None and struct_path.exists():
            st = pl.read_parquet(struct_path, columns=["key", "smiles", "mass", "charge"])
            for k14, smi, m, chg in zip(
                st["key"].to_list(),
                st["smiles"].to_list(),
                st["mass"].to_list(),
                st["charge"].to_list(),
                strict=True,
            ):
                if not k14 or not smi or len(smi) > 180 or (chg is not None and chg != 0) or m is None or not np.isfinite(m) or m < 50.0 or m > 1500.0:
                    continue
                if k14 not in seen:
                    seen[k14] = (smi, float(m), 3)

        items = sorted(seen.items(), key=lambda kv: kv[1][1])
        ik14s = [k for k, _ in items]
        smis = [v[0] for _, v in items]
        masses = np.array([v[1] for _, v in items], dtype=np.float64)
        sources = np.array([v[2] for _, v in items], dtype=np.uint8)
        fp_m2 = compute_m2_packed(smis, workers=workers)

        pl.DataFrame({"ik14": ik14s, "smiles": smis, "source": sources}).write_parquet(self.cache_dir / "seeds.parquet")
        np.save(self.cache_dir / "mass.npy", masses)
        np.save(self.cache_dir / "fp_m2.npy", fp_m2)
        (self.cache_dir / "meta.json").write_text(
            json.dumps(
                {
                    "schema": SCHEMA_VERSION,
                    "n_seeds": len(ik14s),
                    "n_coconut": int((sources == 1).sum()),
                    "n_ext": int((sources == 2).sum()),
                    "n_train": int((sources == 3).sum()),
                    "elapsed_s": round(time.time() - t0, 2),
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"[AnalogBridgeIndex] built {len(ik14s):,} seeds "
            f"(coco={(sources == 1).sum():,}, ext={(sources == 2).sum():,}, train={(sources == 3).sum():,}) "
            f"in {time.time() - t0:.1f}s",
            flush=True,
        )

    @torch.no_grad()
    def select_seeds(
        self,
        q_nm: float,
        ref_fp_m2: np.ndarray,
        ref_sim_joint: np.ndarray,
        *,
        exclude_ik14s: set[str] | None = None,
        allowed_sources: tuple[int, ...] = (1, 2, 3),
        edits: tuple[analog_edits.Edit, ...] = NONZERO_EDITS,
        top_k: int = 24,
        max_edits_per_parent: int = 2,
        min_bridge_tanimoto: float = 0.25,
        tol_da: float = 0.015,
        tol_ppm: float = 15.0,
        device: torch.device | None = None,
    ) -> list[tuple[str, str, analog_edits.Edit, float, float, int]]:
        if len(ref_fp_m2) == 0 or not np.isfinite(q_nm):
            return []
        dev = device if device is not None else torch.device("cpu")
        tol = max(tol_da, tol_ppm * 1e-6 * q_nm)

        target_ms = np.array([q_nm - e.mass for e in edits], dtype=np.float64)
        valid_e = np.flatnonzero(target_ms >= 50.0)
        if len(valid_e) == 0:
            return []
        los = np.searchsorted(self.mass, target_ms[valid_e] - tol, "left")
        his = np.searchsorted(self.mass, target_ms[valid_e] + tol, "right")
        lens = his - los
        nz = np.flatnonzero(lens > 0)
        if len(nz) == 0:
            return []

        idx_parts = [np.arange(int(los[k]), int(his[k]), dtype=np.int64) for k in nz.tolist()]
        eid_parts = [np.full(int(lens[k]), int(valid_e[k]), dtype=np.int16) for k in nz.tolist()]
        all_idx = np.concatenate(idx_parts)
        all_eid = np.concatenate(eid_parts)

        src_lut = np.zeros(8, dtype=np.bool_)
        for s in allowed_sources:
            if 0 <= s < 8:
                src_lut[s] = True
        keep = src_lut[self.source[all_idx]]
        if not keep.any():
            return []
        all_idx = all_idx[keep]
        all_eid = all_eid[keep]

        u_idx = np.unique(all_idx)
        cand_fp = np.asarray(self.fp_m2[u_idx], dtype=np.uint8)
        cand_bits = analog_score.unpack_fp_slice(cand_fp, 0, 256, dev)
        ref_bits = analog_score.unpack_fp_slice(ref_fp_m2, 0, 256, dev)
        t_mat = analog_score.tanimoto_matrix(cand_bits, ref_bits).cpu().numpy().astype(np.float32)

        w = np.power(np.clip(ref_sim_joint.astype(np.float32), 0.0, 1.0), 2.0)
        weighted = t_mat * w[None, :]
        mx = weighted.max(axis=1)
        if weighted.shape[1] > 1:
            k_eff = min(5, weighted.shape[1])
            part = np.partition(weighted, -k_eff, axis=1)[:, -k_eff:]
            b_score = (mx + 0.30 * part.mean(axis=1)).astype(np.float32)
        else:
            b_score = mx.astype(np.float32)
        max_tani = t_mat.max(axis=1)

        pass_m = (max_tani >= min_bridge_tanimoto) & (b_score > 0.0)
        if not pass_m.any():
            return []
        pass_pos = np.flatnonzero(pass_m)
        order = pass_pos[np.argsort(-b_score[pass_pos])]

        excl = exclude_ik14s or set()
        picked: list[tuple[str, str, analog_edits.Edit, float, float, int]] = []
        for pos in order.tolist():
            g_idx = int(u_idx[pos])
            k14 = str(self.ik14[g_idx])
            if k14 in excl:
                continue
            smi = str(self.smiles[g_idx])
            src = int(self.source[g_idx])
            sc = float(b_score[pos])
            mt = float(max_tani[pos])
            eids = all_eid[all_idx == g_idx]
            for ei in eids[:max_edits_per_parent].tolist():
                picked.append((smi, k14, edits[ei], sc, mt, src))
                if len(picked) >= top_k:
                    return picked
        return picked


def expand_bridge_seeds(
    seeds: list[tuple[str, str, analog_edits.Edit, float, float, int]],
    *,
    max_per_seed: int = 24,
) -> list[tuple[str, str, str, str, float, float, int]]:
    seen_smi: set[str] = set()
    by_key: dict[str, tuple[str, str, str, str, float, float, int]] = {}
    for smi, parent_ik, edit, b_score, max_tani, src in seeds:
        outs = analog_edits.apply_extended_edit(smi, edit)
        if not outs:
            continue
        outs_iter = sorted(outs)[:max_per_seed] if len(outs) > max_per_seed else list(outs)
        for gs in outs_iter:
            if gs in seen_smi:
                continue
            seen_smi.add(gs)
            mk = metric_key(gs)
            if not mk:
                continue
            mk_s = mk.decode() if isinstance(mk, bytes) else str(mk)
            prev = by_key.get(mk_s)
            if prev is None or b_score > prev[4]:
                by_key[mk_s] = (gs, mk_s, parent_ik, f"bridge:{edit.name}", b_score, max_tani, src)
    return list(by_key.values())
