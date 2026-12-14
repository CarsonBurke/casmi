from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.chem import metric_key
from casmi.pipeline.crossfit import (
    analog_bridge,
    analog_edits,
    analog_engine,
    analog_score,
)


@dataclass(frozen=True)
class AnalogServeConfig:
    w_analog: float = 24.0
    c3_pen: float = 2.0
    resc_pen: float = 0.0
    ps_w: float = 0.0
    withhold_own: bool = True
    max_reps: int = 4
    ext_max_reps: int = 2
    max_gen_per_bag: int = 64
    max_resc_per_bag: int = 10
    use_2edits: bool = True
    use_bridge: bool = True
    bridge_top_k: int = 24
    bridge_min_tani: float = 0.30
    workers: int = 0
    offload_coo: bool = True
    hidden_electron_shift: bool = False


@dataclass
class AnalogQueryBundle:
    a4_an: np.ndarray
    resc_smis: list[str]
    resc_keys: list[str]
    resc_an: np.ndarray
    gen_smis: list[str]
    gen_keys: list[str]
    gen_an: np.ndarray
    gen_psim: np.ndarray


def _find_optional_file(roots: list[Path], predicate) -> Path | None:
    for root in roots:
        if not root.exists():
            continue
        if root.is_file() and predicate(root):
            return root
        if not root.is_dir():
            continue
        seen: set[tuple[int, int]] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            st = os.stat(dirpath)
            key = (st.st_dev, st.st_ino)
            if key in seen:
                dirnames.clear()
                continue
            seen.add(key)
            dirnames.sort()
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if predicate(p):
                    return p
    return None


def discover_analog_assets(
    roots: list[Path],
    *,
    ext_gnps_dir: Path | None = None,
    ext_mb_path: Path | None = None,
    bridge_dir: Path | None = None,
) -> tuple[Path | None, Path | None, Path | None]:
    gnps = ext_gnps_dir
    if gnps is None:
        hit = _find_optional_file(
            roots,
            lambda p: p.name == "ext_meta.parquet"
            and (p.parent / "ext_mz.npy").is_file()
            and (p.parent / "ext_in.npy").is_file(),
        )
        if hit is not None:
            gnps = hit.parent

    mb = ext_mb_path
    if mb is None:
        mb = _find_optional_file(
            roots,
            lambda p: p.name == "spectra.parquet"
            and "massbank" in str(p.parent).lower(),
        )

    bdir = bridge_dir
    if bdir is None:
        hit = _find_optional_file(
            roots,
            lambda p: p.name == "fp_m2.npy"
            and (p.parent / "mass.npy").is_file()
            and (p.parent / "seeds.parquet").is_file()
            and (p.parent / "meta.json").is_file(),
        )
        if hit is not None:
            bdir = hit.parent

    return gnps, mb, bdir


def _gen_edits_worker(
    args: tuple[str, float, list[tuple[str, str, float, float, int, int]], bool],
) -> tuple[str, list[tuple[str, str, str, str, float, int, int]]]:
    mid, q_nm, seeds, use_2edits = args
    if not np.isfinite(q_nm) or not seeds:
        return mid, []
    tol = max(0.015, 15e-6 * max(abs(q_nm), 200.0))
    smi_best: dict[str, tuple[str, str, float, int, int]] = {}
    for s_idx, (rk, smi, ref_nm, sim_j, nu, ns) in enumerate(seeds):
        dm = q_nm - ref_nm
        for e in analog_edits.ALL_EDITS:
            if abs(e.mass - dm) > tol:
                continue
            if e.kind == "move" and len(smi) > 120:
                continue
            gen_set = analog_edits.apply_extended_edit(smi, e)
            if e.kind == "move" and len(gen_set) > 48:
                gen_set = sorted(gen_set)[:48]
            for g_smi in gen_set:
                prev = smi_best.get(g_smi)
                if prev is None or sim_j > prev[2]:
                    smi_best[g_smi] = (rk, e.name, sim_j, nu, ns)
        if use_2edits and s_idx < 8 and sim_j >= 0.30:
            for g_smi, tag in analog_edits.apply_targeted_2edits(smi, dm, tol, max_mid=12, max_out=48):
                eff_sim = sim_j * 0.85
                prev = smi_best.get(g_smi)
                if prev is None or eff_sim > prev[2]:
                    smi_best[g_smi] = (rk, tag, eff_sim, nu, ns)
    items = sorted(smi_best.items(), key=lambda kv: -kv[1][2])[:400]
    cands: dict[str, tuple[str, str, str, float, int, int]] = {}
    for g_smi, (rk, ename, sim_j, nu, ns) in items:
        mk = metric_key(g_smi)
        if not mk:
            continue
        k = mk.decode() if isinstance(mk, bytes) else str(mk)
        prev = cands.get(k)
        if prev is None or sim_j > prev[3]:
            cands[k] = (g_smi, rk, ename, sim_j, nu, ns)
    return mid, [(k, v[0], v[1], v[2], v[3], v[4], v[5]) for k, v in cands.items()]


def _score_cand_set(
    cand_keys: list[str],
    cand_idx: np.ndarray,
    rlist: list[dict],
    ref_smi: dict[str, str],
    s2i: dict[str, int],
    packed: np.ndarray,
    forms: np.ndarray,
    device: torch.device,
    *,
    withhold_own: bool,
) -> np.ndarray:
    n_c = len(cand_keys)
    if n_c == 0 or not rlist:
        return np.zeros(n_c, dtype=np.float32)
    r_valid = [
        (j, s2i[ref_smi[r["ref_key"]]])
        for j, r in enumerate(rlist)
        if r["ref_key"] in ref_smi and ref_smi[r["ref_key"]] in s2i
    ]
    if not r_valid:
        return np.zeros(n_c, dtype=np.float32)
    ri = np.array([x[1] for x in r_valid], dtype=np.int64)
    c_ok = cand_idx >= 0
    p_cand = np.zeros((n_c, packed.shape[1]), dtype=np.uint8)
    f_cand = np.zeros((n_c, 16), dtype=np.int16)
    if c_ok.any():
        p_cand[c_ok] = packed[cand_idx[c_ok]]
        f_cand[c_ok] = forms[cand_idx[c_ok]]
    t_m2, t_multi = analog_score.multi_fp_tanimoto(p_cand, packed[ri], device=device)
    f_cons = analog_score.formula_consistency_matrix(f_cand, forms[ri])
    r_sub = [rlist[x[0]] for x in r_valid]
    sc_d = analog_score.neighbor_propagation_scores(
        t_m2,
        t_multi,
        f_cons,
        cand_keys,
        [r["ref_key"] for r in r_sub],
        np.array([r["sim_joint"] for r in r_sub], dtype=np.float32),
        np.array([r["sim_unshifted"] for r in r_sub], dtype=np.float32),
        np.array([r["sim_shifted"] for r in r_sub], dtype=np.float32),
        np.array([r["n_unshifted"] for r in r_sub], dtype=np.int16),
        np.array([r["n_shifted"] for r in r_sub], dtype=np.int16),
        np.array([r["is_plausible_edit"] for r in r_sub], dtype=np.bool_),
        np.array([r["n_spec_hits"] for r in r_sub], dtype=np.int32),
        withhold_own=withhold_own,
    )
    return sc_d["joint_chem"]


def _rescue_from_bridge(
    b_idx: analog_bridge.AnalogBridgeIndex,
    q_nm: float,
    ref_fp_m2: np.ndarray,
    ref_sim_joint: np.ndarray,
    db_keys: set[str],
    *,
    top_k: int,
    device: torch.device,
) -> list[tuple[str, str]]:
    if top_k <= 0 or len(ref_fp_m2) == 0 or not np.isfinite(q_nm):
        return []
    tol = max(0.015, 15e-6 * max(abs(q_nm), 200.0))
    lo = int(np.searchsorted(b_idx.mass, q_nm - tol, "left"))
    hi = int(np.searchsorted(b_idx.mass, q_nm + tol, "right"))
    if hi <= lo:
        return []
    idx = np.arange(lo, hi, dtype=np.int64)
    bio_m = (b_idx.source[idx] == 1) | (b_idx.source[idx] == 2)
    idx = idx[bio_m]
    if len(idx) == 0:
        return []
    cand_fp = np.asarray(b_idx.fp_m2[idx], dtype=np.uint8)
    cand_bits = analog_score.unpack_fp_slice(cand_fp, 0, 256, device)
    ref_bits = analog_score.unpack_fp_slice(ref_fp_m2, 0, 256, device)
    t_mat = analog_score.tanimoto_matrix(cand_bits, ref_bits).cpu().numpy().astype(np.float32)
    w = np.power(np.clip(ref_sim_joint.astype(np.float32), 0.0, 1.0), 2.0)
    sc = (t_mat * w[None, :]).max(axis=1)
    order = np.argsort(-sc)
    out: list[tuple[str, str]] = []
    seen_k: set[str] = set()
    for pos in order.tolist():
        g_idx = int(idx[pos])
        smi = str(b_idx.smiles[g_idx])
        mk = metric_key(smi)
        k = mk.decode() if isinstance(mk, bytes) else (mk or str(b_idx.ik14[g_idx]))
        if k in db_keys or k in seen_k:
            continue
        seen_k.add(k)
        out.append((k, smi))
        if len(out) >= top_k:
            break
    return out


def run_analog_phase(
    df: pl.DataFrame,
    valid_mids: list[str],
    valid_mass: np.ndarray,
    smis_all: list[list[str]],
    *,
    train_path: Path,
    device: torch.device,
    cfg: AnalogServeConfig,
    ext_gnps_dir: Path | None = None,
    ext_mb_path: Path | None = None,
    bridge_dir: Path | None = None,
) -> tuple[list[AnalogQueryBundle], dict]:
    t0 = time.time()
    n_q = len(valid_mids)
    n_workers = cfg.workers if cfg.workers > 0 else max(1, min(4, (os.cpu_count() or 2) // 2))
    if n_q <= 16:
        n_workers = 1

    idx = analog_engine.AnalogIndex(
        train_path,
        max_reps=cfg.max_reps,
        device=str(device),
        ext_gnps_dir=ext_gnps_dir,
        ext_mb_path=ext_mb_path,
        ext_max_reps=cfg.ext_max_reps,
        offload_coo=cfg.offload_coo,
        use_own_map=False,
    )
    nb_rows = idx.search_batch(
        df,
        np.empty(0, dtype=np.int64),
        hidden_electron_shift=cfg.hidden_electron_shift,
    )
    ref_smi = dict(idx.ref_smiles)
    n_ext_smi = len(idx.ext_smiles)
    del idx
    if device.type == "cuda":
        torch.cuda.empty_cache()

    nb_by_mid: dict[str, list[dict]] = {}
    for r in nb_rows:
        if int(r["rank"]) < 32:
            nb_by_mid.setdefault(str(r["molecule_id"]), []).append(r)
    for lst in nb_by_mid.values():
        lst.sort(key=lambda r: int(r["rank"]))

    cat_keys_all: list[list[str]] = []
    for smis in smis_all:
        ks = []
        for s in smis:
            mk = metric_key(s)
            ks.append(mk.decode() if isinstance(mk, bytes) else (mk or s))
        cat_keys_all.append(ks)

    gen_tasks = []
    for mid, qm in zip(valid_mids, valid_mass.tolist(), strict=True):
        seeds = []
        for r in nb_by_mid.get(mid, []):
            if float(r["sim_joint"]) < 0.12:
                continue
            sm = ref_smi.get(str(r["ref_key"]))
            if sm:
                seeds.append((str(r["ref_key"]), sm, float(r["ref_nm"]), float(r["sim_joint"]), int(r["n_unshifted"]), int(r["n_shifted"])))
        gen_tasks.append((mid, float(qm), seeds, cfg.use_2edits))

    if n_workers > 1 and len(gen_tasks) >= 16:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            gen_map = dict(ex.map(_gen_edits_worker, gen_tasks))
    else:
        gen_map = dict(_gen_edits_worker(t) for t in gen_tasks)

    resc_raw_by_mid: dict[str, list[tuple[str, str]]] = {}
    has_bridge = False
    if cfg.use_bridge and bridge_dir is not None and (bridge_dir / "meta.json").is_file():
        b_idx = analog_bridge.AnalogBridgeIndex(
            cache_dir=bridge_dir,
            coconut_path=Path("/nonexistent"),
            ext_dir=None,
            struct_path=None,
            workers=1,
            force_rebuild=False,
        )
        has_bridge = True
        ref_smis_u = sorted({ref_smi[r["ref_key"]] for lst in nb_by_mid.values() for r in lst if r["ref_key"] in ref_smi})
        rs2i = {s: i for i, s in enumerate(ref_smis_u)}
        ref_m2 = analog_bridge.compute_m2_packed(ref_smis_u, workers=n_workers)

        b_tasks = []
        for mid, qm, db_ks in zip(valid_mids, valid_mass.tolist(), cat_keys_all, strict=True):
            rlist = [r for r in nb_by_mid.get(mid, []) if float(r["sim_joint"]) >= 0.15 and r["ref_key"] in ref_smi and ref_smi[r["ref_key"]] in rs2i]
            if not np.isfinite(qm) or not rlist:
                continue
            rfp = ref_m2[np.array([rs2i[ref_smi[r["ref_key"]]] for r in rlist], dtype=np.int64)]
            rsim = np.array([r["sim_joint"] for r in rlist], dtype=np.float32)
            resc_raw_by_mid[mid] = _rescue_from_bridge(
                b_idx, float(qm), rfp, rsim, set(db_ks), top_k=cfg.max_resc_per_bag, device=device
            )
            excl = {str(r["ref_key"]) for r in rlist} | {str(r["ref_ik14"]) for r in rlist}
            b_seeds = b_idx.select_seeds(
                float(qm),
                rfp,
                rsim,
                exclude_ik14s=excl,
                top_k=cfg.bridge_top_k,
                min_bridge_tanimoto=cfg.bridge_min_tani,
                device=device,
            )
            if b_seeds:
                b_tasks.append((mid, b_seeds))

        if b_tasks:
            if n_workers > 1 and len(b_tasks) >= 16:
                ctx = mp.get_context("spawn")
                with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                    b_outs = list(ex.map(analog_bridge.expand_bridge_seeds, [t[1] for t in b_tasks]))
            else:
                b_outs = [analog_bridge.expand_bridge_seeds(t[1]) for t in b_tasks]
            for (mid, _), bcands in zip(b_tasks, b_outs, strict=True):
                cur = {x[0]: x for x in gen_map.get(mid, [])}
                for gs, mk_s, p_ik, ename, b_sc, _, _ in bcands:
                    eff_p = min(0.95, float(np.sqrt(max(b_sc, 0.0))))
                    if mk_s not in cur:
                        cur[mk_s] = (mk_s, gs, p_ik, ename, eff_p, 0, 0)
                gen_map[mid] = list(cur.values())
        del b_idx

    all_smis: set[str] = set()
    for smis in smis_all:
        all_smis.update(s for s in smis if s)
    for lst in nb_by_mid.values():
        for r in lst:
            if r["ref_key"] in ref_smi:
                all_smis.add(ref_smi[r["ref_key"]])
    for lst in resc_raw_by_mid.values():
        for _, s in lst:
            all_smis.add(s)
    for lst in gen_map.values():
        for _, s, _, _, _, _, _ in lst:
            all_smis.add(s)

    uniq_s = sorted(all_smis)
    s2i = {s: i for i, s in enumerate(uniq_s)}
    packed, forms, _ = analog_score.compute_multi_fp(uniq_s, workers=n_workers)

    bundles: list[AnalogQueryBundle] = []
    tot_resc = 0
    tot_gen = 0
    for mid, smis, cks in zip(valid_mids, smis_all, cat_keys_all, strict=True):
        rlist = nb_by_mid.get(mid, [])
        c_idx = np.array([s2i.get(s, -1) for s in smis], dtype=np.int64)
        a4_an = _score_cand_set(cks, c_idx, rlist, ref_smi, s2i, packed, forms, device, withhold_own=cfg.withhold_own)

        db_set = set(cks)
        resc_pairs = [x for x in resc_raw_by_mid.get(mid, []) if x[0] not in db_set][: cfg.max_resc_per_bag]
        resc_ks = [x[0] for x in resc_pairs]
        resc_smis = [x[1] for x in resc_pairs]
        resc_an = (
            _score_cand_set(
                resc_ks,
                np.array([s2i[s] for s in resc_smis], dtype=np.int64),
                rlist,
                ref_smi,
                s2i,
                packed,
                forms,
                device,
                withhold_own=cfg.withhold_own,
            )
            if resc_ks
            else np.zeros(0, dtype=np.float32)
        )

        resc_set = set(resc_ks)
        gen_raw = [x for x in gen_map.get(mid, []) if x[4] >= 0.20 and x[0] not in db_set and x[0] not in resc_set]
        gen_ks: list[str] = []
        gen_smis: list[str] = []
        gen_an = np.zeros(0, dtype=np.float32)
        gen_psim = np.zeros(0, dtype=np.float32)
        if gen_raw:
            gk = [x[0] for x in gen_raw]
            gs = [x[1] for x in gen_raw]
            gp = np.array([x[4] for x in gen_raw], dtype=np.float32)
            ga = _score_cand_set(
                gk,
                np.array([s2i[s] for s in gs], dtype=np.int64),
                rlist,
                ref_smi,
                s2i,
                packed,
                forms,
                device,
                withhold_own=True,
            )
            ord_g = np.argsort(-(ga + 0.5 * gp))[: cfg.max_gen_per_bag]
            gen_ks = [gk[i] for i in ord_g.tolist()]
            gen_smis = [gs[i] for i in ord_g.tolist()]
            gen_an = ga[ord_g]
            gen_psim = gp[ord_g]

        tot_resc += len(resc_ks)
        tot_gen += len(gen_ks)
        bundles.append(
            AnalogQueryBundle(
                a4_an=a4_an,
                resc_smis=resc_smis,
                resc_keys=resc_ks,
                resc_an=resc_an,
                gen_smis=gen_smis,
                gen_keys=gen_ks,
                gen_an=gen_an,
                gen_psim=gen_psim,
            )
        )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    stats = {
        "analog_elapsed_s": round(time.time() - t0, 2),
        "analog_queries_with_nb": len(nb_by_mid),
        "analog_ext_smiles": n_ext_smi,
        "analog_has_gnps": ext_gnps_dir is not None,
        "analog_has_mb": ext_mb_path is not None,
        "analog_has_bridge": has_bridge,
        "analog_resc_total": tot_resc,
        "analog_gen_total": tot_gen,
    }
    return bundles, stats
