"""Fully Decoupled GPU-Saturated Eval for `GraphCompletionDecoder v4` (Core-Rewrite + Spectrum CFG)
head-to-head against `gc_real_distill_v3` on `z_np (204q, 96 heavy)` and `W1 C3/np (97q, 15 heavy)`
under BOTH `masked` and `v4clean`, with 2x2 Right/Foreign decode checks, full-chain `W1 C3/np` MRR +
`SwapGuard`, portfolio unions, forensic 0-truth-copy audit, and pure FP16 `2xT4` 0-NaN benchmark.

ZERO CPU RDKit inside GPU leases:
  1. `--phase cpu_donors` (`cpujob --threads 4`): builds `v4` donor jobs (full same-formula regioisomer
     seeds + `0.62` fallback cosine gate when `< 2` pass `0.70`) from cached `donors_raw.pkl`.
  2. `--phase gpu_decode`: pure GPU batched decode (`allow_core_rewrite=True`, `cfg_scale`, parallel Numba
     `prange`, plus pure FP16 heavy16 timing check).
  3. `--phase cpu_render` (`cpujob --threads 4`): parallel RDKit render, dedupe before capping, native scores.
  4. `--phase gpu_rerank`: `SpecUni v29 + Atom-pLDDT` reranking, portfolio unions, `W1` MRR + `SwapGuard`,
     4-bucket comparison vs `gc_v3`, and forensic 0-truth-copy audit.

ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import multiprocessing as mp
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numba
import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import compile_cache, usage  # noqa: E402
from casmi.absent.error_map_edit import DEFAULT_SPECTRA_STORE  # noqa: E402
from casmi.chem import MetricKeys, metric_key  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.metric import grouped_rr  # noqa: E402
from casmi.plddt.mcs_data import mol_from_packed  # noqa: E402
from casmi.plddt.search import load_plddt_head, score_smiles_bags_plddt  # noqa: E402
from casmi.plddt.train import DEFAULT_SPECUNI_CKPT, load_frozen_specuni  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.bond_frontier import BondFrontierState  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.discrete_generator import (  # noqa: E402
    GraphCompletionConfig,
    GraphCompletionDecoder,
)
from casmi.specworld.graph_completion_data import (  # noqa: E402
    _build_store_adduct_lut,
    _build_store_pol_lut,
)
from scripts.specworld.diagnose_gc_v3_2x2_taxonomy import (  # noqa: E402
    FAST_DECODE_BUCKETS,
    _build_v4_forbid,
    _load_panels,
    _summarize_4bucket,
)
from scripts.specworld.eval_graph_completion import (  # noqa: E402
    DEFAULT_PLDDT_CKPT,
    _derangement,
    _formula_vec_and_mass,
    _load_fh_top2_map,
    _load_query_scans,
    _mol_kekule_arrays,
    _resolve_mkeys_and_fps,
    _soft_fp_tanimoto,
    compute_portfolio_union,
)
from scripts.specworld.eval_graph_completion_v3 import (  # noqa: E402
    _bucket_for_formula,
    _record_donor_forbid,
    _render_payload_chunk,
    build_partial_donors_v3,
    filter_embargoed_cross_donors,
    filter_embargoed_smiles,
)

RDLogger.DisableLog("rdApp.*")


def build_partial_donors_v4(
    seed_smiles: list[str],
    target_formula: str,
    atom_scores: dict[str, np.ndarray] | None = None,
    cross_formula_donors: list[tuple[str, float, str]] | None = None,
    *,
    cos_gate: float = 0.70,
    fallback_cos_gate: float = 0.62,
    max_donors: int = 12,
    base_draws: int = 8,
) -> list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray], int]]:
    """`GC v4` donor builder: preserves `v3`'s homologous multi-donor cores PLUS:
      1. Adds up to 2 full same-formula regioisomer seeds (`m == n`, `e_rem == 0`) so `GC v4`'s
         Round-0 core-rewrite can directly relocate wrong carbonyls/hydroxyls/ethers/linkers!
      2. When `< 2` cross-formula donors pass `cos_gate = 0.70`, relaxes gate to `fallback_cos_gate = 0.62`
         (recovering the 12-17 `z_np` queries whose only `>=40%` MCS donor sits in `[0.62, 0.70)`!).
    """
    eff_gate = cos_gate
    if cross_formula_donors:
        n_hi = sum(1 for _, s, _ in cross_formula_donors if float(s) >= cos_gate)
        if n_hi < 2:
            eff_gate = min(cos_gate, fallback_cos_gate)

    # Start with full same-formula seeds (up to 2 slots when max_donors >= 6, or 1 when >= 4)
    full_seeds: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray], int]] = []
    seen_sig: set[bytes] = set()
    full_cap = 2 if max_donors >= 6 else (1 if max_donors >= 4 else 0)
    for smi in seed_smiles[:3]:
        if len(full_seeds) >= full_cap:
            break
        arr = _mol_kekule_arrays(smi)
        if arr is None:
            continue
        _mol, elems, kek, charges, _in_ring = arr
        if len(elems) < 4:
            continue
        sig = elems.tobytes() + kek.tobytes()
        if sig in seen_sig:
            continue
        if BondFrontierState.can_seed(target_formula, elems, kek, charges):
            seen_sig.add(sig)
            full_seeds.append(((elems, kek, charges), base_draws))

    v3_donors = build_partial_donors_v3(
        seed_smiles,
        target_formula,
        atom_scores=atom_scores,
        cross_formula_donors=cross_formula_donors,
        cos_gate=eff_gate,
        max_donors=max(1, max_donors - len(full_seeds)),
        base_draws=base_draws,
    )
    out = list(v3_donors)
    for sub, ndr in full_seeds:
        sig = sub[0].tobytes() + sub[1].tobytes()
        if all((s[0].tobytes() + s[1].tobytes()) != sig for s, _ in out) and len(out) < max_donors:
            out.append((sub, ndr))
    return out


def _build_v4_jobs_worker(item: dict[str, Any]) -> dict[str, Any]:
    RDLogger.DisableLog("rdApp.*")
    qi = int(item["qi"])
    f_menu: list[tuple[str, float]] = list(item["f_menu"])
    quotas: list[int] = list(item["quotas"])
    donor_forbid: set[str] | None = item["donor_forbid"]
    key_cache: dict[str, tuple[str, str] | None] = {}
    clean_seeds, _ = filter_embargoed_smiles(
        list(item["seed_smiles"]), donor_forbid, key_hints=item.get("seed_mks"), key_cache=key_cache
    )
    c_don, _ = filter_embargoed_cross_donors(item["cross_donors"], donor_forbid, key_cache=key_cache)
    atom_scores: dict[str, np.ndarray] = item["atom_scores"]

    jobs: list[tuple[int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]] = []
    empty_jobs: list[tuple[int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]] = []
    for fi, ((form, _fp), quota) in enumerate(zip(f_menu, quotas, strict=True)):
        scale = quota / 32.0
        n_d_max = max(2, int(round(int(item["max_donors"]) * scale))) if len(f_menu) > 1 else int(item["max_donors"])
        n_emp_q = max(8, int(round(max(16, int(item["draws_empty"]) // 2) * scale)))
        donors = build_partial_donors_v4(
            clean_seeds,
            form,
            atom_scores=atom_scores,
            cross_formula_donors=c_don,
            cos_gate=float(item["cos_gate"]),
            fallback_cos_gate=float(item["fallback_cos_gate"]),
            max_donors=n_d_max,
            base_draws=int(item["base_draws"]),
        )
        for d_sub, n_dr in donors:
            jobs.append((qi, fi, quota, form, d_sub, n_dr))
        jobs.append((qi, fi, quota, form, None, n_emp_q))
        empty_jobs.append((qi, fi, quota, form, None, int(item["draws_empty"])))
    return {"qi": qi, "jobs": jobs, "empty_jobs": empty_jobs}


def run_phase_cpu_donors(args: argparse.Namespace) -> None:
    """Build `v4` prebuilt donor jobs on CPU (`cpujob --threads 4`, ~10s, 0 GPU) from cached `donors_raw.pkl`."""
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as sc:
        t0 = time.monotonic()
        with (args.stage1_dir / "donors_raw.pkl").open("rb") as fh:
            raw = pickle.load(fh)
        znp_records, npex_records, w1_c3_records = _load_panels()
        v4_h2_forbid = _build_v4_forbid(znp_records, npex_records)
        fh_znp = _load_fh_top2_map("z_np")
        n_workers = args.workers if args.workers > 0 else max(1, min(4, compile_cache.grant()))
        ctx = mp.get_context("forkserver")

        prebuilt: dict[str, dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for regime in ("masked", "v4clean"):
                forbid_base = v4_h2_forbid if regime == "v4clean" else None
                d = raw["by_regime"][regime]
                prebuilt[regime] = {}
                for panel, recs, fh_map, key_pref in (
                    ("z_np", znp_records, fh_znp, "z"),
                    ("w1_c3np", w1_c3_records, None, "w1"),
                ):
                    for ret_tag in ("Rret", "Fret"):
                        se_list = d[f"{key_pref}_se_{'real' if ret_tag == 'Rret' else 'shuf'}"]
                        asc_list = d[f"{key_pref}_atom_{'real' if ret_tag == 'Rret' else 'shuf'}"]
                        items = []
                        for qi, rec in enumerate(recs):
                            qid = int(rec["qid"])
                            if fh_map is not None:
                                f_menu = fh_map.get(qid)
                                if not f_menu:
                                    bf = str(rec.get("blind_formula") or "").strip()
                                    f_menu = [(bf, 1.0)] if bf else []
                                quotas = ([20, 12] if f_menu[1][1] >= 0.05 else [24, 8]) if len(f_menu) == 2 else ([32] if f_menu else [])
                            else:
                                bf = str(rec.get("blind_formula") or "").strip()
                                f_menu = [(bf, 1.0)] if bf else []
                                quotas = [32] if f_menu else []
                            items.append(
                                {
                                    "qi": qi,
                                    "f_menu": f_menu,
                                    "quotas": quotas,
                                    "seed_smiles": rec.get("seed_smiles", []),
                                    "seed_mks": rec.get("seed_mks", []),
                                    "donor_forbid": _record_donor_forbid(rec, forbid_base),
                                    "cross_donors": se_list[qi],
                                    "atom_scores": asc_list[qi],
                                    "cos_gate": args.cos_gate,
                                    "fallback_cos_gate": args.fallback_cos_gate,
                                    "max_donors": args.max_donors,
                                    "base_draws": args.draws_per_donor,
                                    "draws_empty": args.draws_empty,
                                }
                            )
                        res_list = list(ex.map(_build_v4_jobs_worker, items, chunksize=4))
                        q_top0_form = [(it["f_menu"][0][0] if it["f_menu"] else "") for it in items]
                        prebuilt[regime][f"{panel}_{ret_tag}"] = {
                            "jobs": [j for r in res_list for j in r["jobs"]],
                            "q_top0_form": q_top0_form,
                        }
                        if ret_tag == "Rret" and panel == "w1_c3np":
                            prebuilt[regime]["w1_c3np_empty"] = {
                                "jobs": [j for r in res_list for j in r["empty_jobs"]],
                                "q_top0_form": q_top0_form,
                            }

        out_pkl = args.work_dir / "v4_prebuilt_donors.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump({"prebuilt": prebuilt, "wall_s": round(time.monotonic() - t0, 2)}, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[cpu_donors DONE] wall={time.monotonic()-t0:.1f}s saved {out_pkl}", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


@torch.inference_mode()
def _decode_v4_arm(
    model: GraphCompletionDecoder,
    records: list[dict[str, Any]],
    sp_store: SpectrumStore,
    adduct_lut: np.ndarray,
    pol_lut: np.ndarray,
    spec_field: str,
    device: torch.device,
    pre: dict[str, Any],
    *,
    rounds: int,
    allow_core_rewrite: bool,
    rewrite_thresholds: tuple[float, ...],
    max_round0_breaks: int,
    max_mid_breaks: int,
    cfg_scale: float,
    shuffle_spec: bool,
    seed: int,
) -> dict[str, Any]:
    t0 = time.monotonic()
    n_q = len(records)
    perm = _derangement(n_q, seed=20269999) if (shuffle_spec and n_q > 1) else np.arange(n_q, dtype=np.int64)
    packed_specs = [
        _load_query_scans(sp_store, adduct_lut, pol_lut, [int(s) for s in records[int(perm[i])][spec_field]])
        for i in range(n_q)
    ]

    spec_items: list[tuple[int, str]] = []
    spec_key_to_idx: dict[tuple[int, str], int] = {}
    q_top0_sidx: list[int] = []
    for qi, form0 in enumerate(pre["q_top0_form"]):
        if form0:
            k0 = (qi, form0)
            if k0 not in spec_key_to_idx:
                spec_key_to_idx[k0] = len(spec_items)
                spec_items.append(k0)
            q_top0_sidx.append(spec_key_to_idx[k0])
        else:
            q_top0_sidx.append(-1)

    jobs_meta: list[tuple[int, int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]] = []
    for qi, fi, quota, form, d_sub, n_dr in pre["jobs"]:
        sk = (qi, form)
        if sk not in spec_key_to_idx:
            spec_key_to_idx[sk] = len(spec_items)
            spec_items.append(sk)
        jobs_meta.append((qi, fi, quota, spec_key_to_idx[sk], form, d_sub, n_dr))

    n_spec = len(spec_items)
    pmz_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_mz"] for qi, _ in spec_items])).to(device)
    pnl_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_nl"] for qi, _ in spec_items])).to(device)
    pint_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_int"] for qi, _ in spec_items])).to(device)
    padd_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_adduct"] for qi, _ in spec_items])).to(device)
    pce_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_ce"] for qi, _ in spec_items])).to(device)
    phce_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_has_ce"] for qi, _ in spec_items])).to(device)
    ppol_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_pol"] for qi, _ in spec_items])).to(device)
    pmask_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_mask"] for qi, _ in spec_items])).to(device)
    fvecs, pmasses = zip(*(_formula_vec_and_mass(f) for _, f in spec_items), strict=True)
    fvec_t = torch.from_numpy(np.stack(fvecs)).to(device)
    pmass_t = torch.from_numpy(np.asarray(pmasses, dtype=np.float32)).to(device)

    hq_chunks, hp_chunks, fp_chunks = [], [], []
    hq_null_chunks, hp_null_chunks = [], []
    null_pmask_t = torch.zeros_like(pmask_t) if cfg_scale > 0.0 else None
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
        for s0 in range(0, n_spec, 128):
            s1 = min(s0 + 128, n_spec)
            hq_b, hp_b = model.encode_spectrum(
                pmz_t[s0:s1], pnl_t[s0:s1], pint_t[s0:s1], padd_t[s0:s1],
                pce_t[s0:s1], phce_t[s0:s1], ppol_t[s0:s1], pmask_t[s0:s1],
                pmass_t[s0:s1], fvec_t[s0:s1],
            )
            hq_chunks.append(hq_b)
            hp_chunks.append(hp_b)
            fp_chunks.append(torch.sigmoid(model.fp_head(hq_b).float()).cpu().numpy())
            if null_pmask_t is not None:
                hq_u, hp_u = model.encode_spectrum(
                    pmz_t[s0:s1], pnl_t[s0:s1], pint_t[s0:s1], padd_t[s0:s1],
                    pce_t[s0:s1], phce_t[s0:s1], ppol_t[s0:s1], null_pmask_t[s0:s1],
                    pmass_t[s0:s1], fvec_t[s0:s1],
                )
                hq_null_chunks.append(hq_u)
                hp_null_chunks.append(hp_u)
    hq_all = torch.cat(hq_chunks, dim=0)
    hp_all = torch.cat(hp_chunks, dim=0)
    fp_all = np.concatenate(fp_chunks, axis=0)
    null_spec = (torch.cat(hq_null_chunks, dim=0), torch.cat(hp_null_chunks, dim=0)) if hq_null_chunks else None
    pred_fp_by_q = np.zeros((n_q, fp_all.shape[1]), dtype=np.float16)
    for qi, sidx in enumerate(q_top0_sidx):
        if sidx >= 0:
            pred_fp_by_q[qi] = fp_all[sidx].astype(np.float16)

    by_bucket: dict[int, list[int]] = defaultdict(list)
    for j_idx, job in enumerate(jobs_meta):
        by_bucket[_bucket_for_formula(job[4])].append(j_idx)

    unique_payloads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str]] = []
    sig_to_uid: dict[bytes, int] = {}
    q_refs: list[list[tuple[int, int, int, float]]] = [[] for _ in range(n_q)]
    total_draws = 0
    total_completed = 0

    for bi in sorted(by_bucket.keys()):
        j_list = by_bucket[bi]
        max_dr_batch = FAST_DECODE_BUCKETS[bi][1]
        pos = 0
        batch_seq = 0
        while pos < len(j_list):
            cur_idxs: list[int] = []
            cur_dr = 0
            while pos < len(j_list):
                ji = j_list[pos]
                dr_j = jobs_meta[ji][6]
                if cur_idxs and cur_dr + dr_j > max_dr_batch:
                    break
                cur_idxs.append(ji)
                cur_dr += dr_j
                pos += 1

            sub_forms = [jobs_meta[ji][4] for ji in cur_idxs]
            sub_sidxs = [jobs_meta[ji][3] for ji in cur_idxs]
            sub_dons = [jobs_meta[ji][5] for ji in cur_idxs]
            sub_drs = [jobs_meta[ji][6] for ji in cur_idxs]

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
                out_g = model.sample_complete_graphs(
                    sub_forms,
                    pmz_t, pnl_t, pint_t, padd_t, pce_t, phce_t, ppol_t, pmask_t, pmass_t, fvec_t,
                    donor_subgraphs=sub_dons,
                    query_indices=sub_sidxs,
                    draws_per_job=sub_drs,
                    rounds=rounds,
                    temperatures=(0.25, 0.45, 0.70, 1.00),
                    allow_core_rewrite=allow_core_rewrite,
                    rewrite_thresholds=rewrite_thresholds,
                    max_round0_breaks=max_round0_breaks,
                    max_mid_breaks=max_mid_breaks,
                    cfg_scale=cfg_scale,
                    seed=seed + bi * 100003 + batch_seq * 97,
                    precomputed_spec=(hq_all, hp_all),
                    precomputed_null_spec=null_spec,
                    max_total_draws=max_dr_batch,
                )
            batch_seq += 1

            for ji, row_g in zip(cur_idxs, out_g, strict=True):
                qi, fi, quota, _, _, _, want_d = jobs_meta[ji]
                for item in row_g[:want_d]:
                    total_draws += 1
                    if item is None:
                        continue
                    total_completed += 1
                    az, bm, chg, vals, rem_h, ht, qt, form, sc = item
                    sig = az.tobytes() + bm.tobytes() + chg.tobytes() + rem_h.tobytes()
                    uid = sig_to_uid.get(sig)
                    if uid is None:
                        uid = len(unique_payloads)
                        sig_to_uid[sig] = uid
                        unique_payloads.append((az, bm, chg, vals, rem_h, ht, qt, form))
                    q_refs[qi].append((fi, quota, uid, float(sc)))

    wall_s = time.monotonic() - t0
    print(
        f"[v4 gpu_decode] n={n_q} shuf={shuffle_spec} rw={allow_core_rewrite} cfg={cfg_scale}: "
        f"draws={total_draws:,} comp={total_completed:,} uniq={len(unique_payloads):,} "
        f"gpu={wall_s:.1f}s ({total_draws / max(wall_s, 1e-3):.1f} dr/s)",
        flush=True,
    )
    return {
        "n_queries": n_q,
        "shuffle_spec": shuffle_spec,
        "seed": seed,
        "total_draws": total_draws,
        "total_completed": total_completed,
        "n_unique_graphs": len(unique_payloads),
        "gpu_wall_s": round(wall_s, 2),
        "pred_fp_by_q": pred_fp_by_q,
        "unique_payloads": unique_payloads,
        "q_refs": q_refs,
    }


def run_phase_gpu_decode(args: argparse.Namespace) -> None:
    out_dir = args.work_dir / f"{args.tag}_{args.regime}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)
    numba.set_num_threads(max(1, compile_cache.grant()))

    with usage.Scope() as sc:
        t0 = time.monotonic()
        with (args.stage1_dir / "prebuilt_donors_mcs.pkl").open("rb") as fh:
            s1_bundle = pickle.load(fh)
        if args.donor_mode == "v3_exact":
            pre_reg = s1_bundle["prebuilt"][args.regime]
        else:
            with (args.work_dir / "v4_prebuilt_donors.pkl").open("rb") as fh:
                v4_pre = pickle.load(fh)
            pre_reg = v4_pre["prebuilt"][args.regime]

        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        cfg = GraphCompletionConfig.from_dict(ckpt["config"])
        model = GraphCompletionDecoder(cfg).to(device).eval()
        weights = ckpt.get("ema_model", ckpt["model"])
        cleaned = {k.removeprefix("_orig_mod."): v for k, v in weights.items()}
        model.load_state_dict(cleaned, strict=True)

        sp_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        adduct_lut = _build_store_adduct_lut(sp_store)
        pol_lut = _build_store_pol_lut(sp_store)
        znp_records, _, w1_c3_records = _load_panels()

        rw_th = tuple(float(x) for x in args.rewrite_thresholds.split(","))
        dec_kw = dict(
            rounds=args.rounds,
            allow_core_rewrite=not args.no_core_rewrite,
            rewrite_thresholds=rw_th,
            max_round0_breaks=args.max_round0_breaks,
            max_mid_breaks=args.max_mid_breaks,
            cfg_scale=args.cfg_scale,
        )
        arms: dict[str, dict[str, Any]] = {}
        for tag, ret_tag, shuf_dec in (
            ("Rret_Rdec", "Rret", False),
            ("Rret_Fdec", "Rret", True),
            ("Fret_Fdec", "Fret", True),
        ):
            arms[f"z_np_{tag}"] = _decode_v4_arm(
                model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device,
                pre_reg[f"z_np_{ret_tag}"], shuffle_spec=shuf_dec, seed=args.seed, **dec_kw,
            )
        for tag, ret_tag, shuf_dec in (
            ("Rret_Rdec", "Rret", False),
            ("Rret_Fdec", "Rret", True),
            ("Fret_Fdec", "Fret", True),
        ):
            arms[f"w1_c3np_{tag}"] = _decode_v4_arm(
                model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device,
                pre_reg[f"w1_c3np_{ret_tag}"], shuffle_spec=shuf_dec, seed=args.seed + 101, **dec_kw,
            )

        # Pure FP16 heavy-NP safety & timing check (16 heavy z_np x 16 draws with core-rewrite + CFG!)
        heavy_16 = [r for r in znp_records if r["is_heavy_500"]][:16]
        m16 = copy.deepcopy(model).to(device=device, dtype=torch.float16).eval()
        sp16 = [_load_query_scans(sp_store, adduct_lut, pol_lut, [int(s) for s in r["raw_spectra"]]) for r in heavy_16]
        fv16, pm16 = zip(*(_formula_vec_and_mass(str(r["blind_formula"])) for r in heavy_16), strict=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_fp16 = time.monotonic()
        g16 = m16.sample_complete_graphs(
            [str(r["blind_formula"]) for r in heavy_16],
            torch.from_numpy(np.stack([s["peak_mz"] for s in sp16])).to(device),
            torch.from_numpy(np.stack([s["peak_nl"] for s in sp16])).to(device),
            torch.from_numpy(np.stack([s["peak_int"] for s in sp16])).to(device=device, dtype=torch.float16),
            torch.from_numpy(np.stack([s["peak_adduct"] for s in sp16])).to(device),
            torch.from_numpy(np.stack([s["peak_ce"] for s in sp16])).to(device=device, dtype=torch.float16),
            torch.from_numpy(np.stack([s["peak_has_ce"] for s in sp16])).to(device=device, dtype=torch.float16),
            torch.from_numpy(np.stack([s["peak_pol"] for s in sp16])).to(device),
            torch.from_numpy(np.stack([s["peak_mask"] for s in sp16])).to(device),
            torch.tensor(pm16, dtype=torch.float32, device=device),
            torch.from_numpy(np.stack(fv16)).to(device=device, dtype=torch.float16),
            draws=16,
            rounds=args.rounds,
            allow_core_rewrite=not args.no_core_rewrite,
            rewrite_thresholds=rw_th,
            cfg_scale=args.cfg_scale,
            seed=args.seed + 500,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        fp16_gpu_wall = time.monotonic() - t_fp16
        del m16

        peak_vram = round(torch.cuda.max_memory_reserved() / (1024**3), 3) if device.type == "cuda" else 0.0
        bundle = {
            "meta": {
                "ckpt": str(args.ckpt),
                "ckpt_step": int(ckpt.get("step", 0)),
                "regime": args.regime,
                "tag": args.tag,
                "donor_mode": args.donor_mode,
                "allow_core_rewrite": not args.no_core_rewrite,
                "rewrite_thresholds": list(rw_th),
                "cfg_scale": args.cfg_scale,
                "rounds": args.rounds,
                "seed": args.seed,
                "gpu_decode_wall_s": round(time.monotonic() - t0, 2),
                "gpu_decode_peak_vram_gib": peak_vram,
            },
            "mcs_per_panel": s1_bundle["mcs_summary"][args.regime],
            "arms": arms,
            "fp16_heavy16_graphs": g16,
            "fp16_heavy16_gpu_wall_s": round(fp16_gpu_wall, 3),
        }
        out_pkl = out_dir / "v4_phase_a.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"[v4 gpu_decode DONE] {args.tag}_{args.regime} wall={bundle['meta']['gpu_decode_wall_s']}s "
            f"vram={peak_vram} GiB fp16={fp16_gpu_wall:.2f}s saved {out_pkl}",
            flush=True,
        )
    print(f"[scope] {sc.report()}", flush=True)


def run_phase_cpu_render(args: argparse.Namespace) -> None:
    out_dir = args.work_dir / f"{args.tag}_{args.regime}"
    with usage.Scope() as scope:
        t0 = time.monotonic()
        with (out_dir / "v4_phase_a.pkl").open("rb") as fh:
            bundle = pickle.load(fh)
        znp_records, _, w1_c3_records = _load_panels()
        n_workers = args.workers if args.workers > 0 else max(1, min(4, compile_cache.grant()))

        global_payloads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str]] = []
        sig_to_gid: dict[bytes, int] = {}
        arm_uid_to_gid: dict[str, list[int]] = {}
        for aname, adata in bundle["arms"].items():
            mapping: list[int] = []
            for p in adata["unique_payloads"]:
                az, bm, chg, vals, rem_h, ht, qt, form = p
                sig = az.tobytes() + bm.tobytes() + chg.tobytes() + rem_h.tobytes()
                gid = sig_to_gid.get(sig)
                if gid is None:
                    gid = len(global_payloads)
                    sig_to_gid[sig] = gid
                    global_payloads.append(p)
                mapping.append(gid)
            arm_uid_to_gid[aname] = mapping

        print(f"[v4 cpu_render] {args.tag}_{args.regime} rendering {len(global_payloads):,} unique graphs on {n_workers} CPUs...", flush=True)
        indexed = list(enumerate(global_payloads))
        chunks = [indexed[i : i + 128] for i in range(0, len(indexed), 128)]
        rendered: dict[int, tuple[str, str, str, np.ndarray]] = {}
        ctx = mp.get_context("forkserver")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for res_c in ex.map(_render_payload_chunk, chunks):
                for gid, smi, ik14, mk, fp_b in res_c:
                    rendered[gid] = (smi, ik14, mk, np.frombuffer(fp_b, dtype=np.uint8).copy())

        mk_store: MetricKeys | None = None
        with contextlib.suppress(Exception):
            mk_store = MetricKeys()
        seed_mk_cache: dict[str, str] = {}
        seed_fp_cache: dict[str, np.ndarray] = {}
        all_seed_smis = [s for r in (*znp_records, *w1_c3_records) for s in r.get("seed_smiles", [])]
        _resolve_mkeys_and_fps(all_seed_smis, seed_mk_cache, seed_fp_cache, mk_store, workers=n_workers)

        fp16_nans = fp16_valid = fp16_draws = 0
        for row_g in bundle["fp16_heavy16_graphs"]:
            for item in row_g:
                fp16_draws += 1
                if item is None:
                    continue
                if not np.isfinite(item[8]):
                    fp16_nans += 1
                smi, ik14, _mk, _ = GraphCompletionDecoder.render_graph_payload(item, compute_metric_key=False)
                if smi and ik14:
                    fp16_valid += 1

        arms_rendered: dict[str, Any] = {}
        for aname, adata in bundle["arms"].items():
            recs = znp_records if aname.startswith("z_np") else w1_c3_records
            uid2gid = arm_uid_to_gid[aname]
            pred_fp = adata["pred_fp_by_q"].astype(np.float32)

            dedup_by_q: list[dict[int, tuple[int, dict[str, tuple[str, float, int]]]]] = []
            pre_cap_hits: list[int] = []
            total_valid = 0
            for qi, rec in enumerate(recs):
                qid = int(rec["qid"])
                tkey = str(rec["truth_key"])
                excl = set(rec.get("seed_mks", []))
                for ss in rec.get("seed_smiles", []):
                    ms = seed_mk_cache.get(ss)
                    if ms:
                        excl.add(ms)
                by_fi_mk: dict[int, tuple[int, dict[str, tuple[str, float, int]]]] = {}
                all_mks: set[str] = set()
                fp_q = pred_fp[qi]
                for fi, quota, uid, sc in adata["q_refs"][qi]:
                    smi, ik14, mk, fp_arr = rendered[uid2gid[uid]]
                    if not (smi and ik14):
                        continue
                    total_valid += 1
                    if not mk or mk in excl:
                        continue
                    all_mks.add(mk)
                    if fi not in by_fi_mk:
                        by_fi_mk[fi] = (quota, {})
                    d_mk = by_fi_mk[fi][1]
                    sc_nat = float(sc) + 1.5 * _soft_fp_tanimoto(fp_q, fp_arr)
                    prev = d_mk.get(mk)
                    if prev is None:
                        d_mk[mk] = (smi, sc_nat, 1)
                    else:
                        d_mk[mk] = (prev[0] if prev[1] >= sc_nat else smi, max(prev[1], sc_nat), prev[2] + 1)
                if tkey in all_mks:
                    pre_cap_hits.append(qid)
                dedup_by_q.append(by_fi_mk)

            arms_rendered[aname] = {
                "meta": {k: v for k, v in adata.items() if k not in ("pred_fp_by_q", "unique_payloads", "q_refs")},
                "total_valid": total_valid,
                "validity_rate": round(total_valid / max(int(adata["total_draws"]), 1), 5),
                "raw_hits_pre_cap": len(pre_cap_hits),
                "pre_cap_hit_qids": pre_cap_hits,
                "dedup_by_q": dedup_by_q,
            }
            print(f"[v4 cpu_render] {args.tag}_{args.regime} {aname:20s} valid={total_valid:,}/{adata['total_draws']:,} ({arms_rendered[aname]['validity_rate']:.5f}) pre_cap={len(pre_cap_hits):2d}", flush=True)

        out_b = {
            "meta": bundle["meta"],
            "seed_mk_cache": seed_mk_cache,
            "arms": arms_rendered,
            "mcs_per_panel": bundle["mcs_per_panel"],
            "fp16_t4_safety": {
                "n_heavy_queries": 16,
                "draws": fp16_draws,
                "valid": fp16_valid,
                "validity_rate": round(fp16_valid / max(fp16_draws, 1), 5),
                "nans": fp16_nans,
                "ms_per_query_5090_gpu": round(1000.0 * bundle["fp16_heavy16_gpu_wall_s"] / 16.0, 1),
                "proj_2xt4_400q_min": round(
                    (1000.0 * bundle["fp16_heavy16_gpu_wall_s"] / 16.0) * 1.25 * 400.0 / 60_000.0, 2
                ),
            },
            "cpu_wall_s": round(time.monotonic() - t0, 2),
        }
        out_pkl = out_dir / "v4_phase_b.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump(out_b, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[v4 cpu_render DONE] wall={out_b['cpu_wall_s']}s fp16={out_b['fp16_t4_safety']}", flush=True)
    print(f"[scope] {scope.report()}", flush=True)


def run_phase_gpu_rerank(args: argparse.Namespace) -> None:
    out_dir = args.work_dir / f"{args.tag}_{args.regime}"
    out_json = args.out if args.out is not None else (args.work_dir / f"eval_{args.tag}_{args.regime}.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)

    with usage.Scope() as sc:
        t0 = time.monotonic()
        with (out_dir / "v4_phase_b.pkl").open("rb") as fh:
            bdata = pickle.load(fh)
        with (args.stage1_dir / "donors_raw.pkl").open("rb") as fh:
            raw_dons = pickle.load(fh)["by_regime"][args.regime]

        sp_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        znp_records, _, w1_c3_records = _load_panels()
        seed_mk_cache: dict[str, str] = bdata["seed_mk_cache"]

        scan_ids_z = sorted({int(s) for r in znp_records for s in r["raw_spectra"]})
        spectra_znp = PackedSpectra.build(sp_store, ids=np.asarray(scan_ids_z, dtype=np.int64), max_peaks=128)
        spectra_w1 = PackedSpectra.load(check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed/spectra"))
        specuni = load_frozen_specuni(DATA_ROOT / DEFAULT_SPECUNI_CKPT, device)
        plddt_head, _ = load_plddt_head(DATA_ROOT / DEFAULT_PLDDT_CKPT, device)

        def _cap_and_score(
            recs: list[dict[str, Any]],
            dedup_by_q: list[dict[int, tuple[int, dict[str, tuple[str, float, int]]]]],
            su_by_qid: dict[int, dict[str, dict]],
            use_specuni: bool,
        ) -> tuple[list[list[tuple[str, str, float]]], dict[str, Any]]:
            props_out: list[list[tuple[str, str, float]]] = []
            h8, h16, h25, h32, hh32 = [], [], [], [], []
            for qi, rec in enumerate(recs):
                qid = int(rec["qid"])
                tkey = str(rec["truth_key"])
                excl = set(rec.get("seed_mks", []))
                for ss in rec.get("seed_smiles", []):
                    ms = seed_mk_cache.get(ss)
                    if ms:
                        excl.add(ms)
                su_q = su_by_qid.get(qid, {}) if use_specuni else {}
                final_props: list[tuple[str, str, float]] = []
                seen_mk: set[str] = set(excl)
                for fi in sorted(dedup_by_q[qi].keys()):
                    quota, d_mk = dedup_by_q[qi][fi]
                    if use_specuni and su_q:
                        def _kf(kv, _su=su_q):
                            smi_k, sc_k, cnt_k = kv[1]
                            st_k = _su.get(smi_k)
                            if st_k is not None and np.isfinite(st_k["ll_fwd"]):
                                return -(float(st_k["ll_fwd"]) + 0.15 * float(st_k["mol_score"]))
                            return -(sc_k + 0.15 * np.log1p(cnt_k) - 100.0)
                        ranked = sorted(d_mk.items(), key=_kf)
                    else:
                        ranked = sorted(d_mk.items(), key=lambda kv: -(kv[1][1] + 0.15 * np.log1p(kv[1][2])))
                    added = 0
                    for mk, (smi, sc_v, _cnt) in ranked:
                        if mk in seen_mk:
                            continue
                        seen_mk.add(mk)
                        st_k = su_q.get(smi) if use_specuni else None
                        out_sc = float(st_k["ll_fwd"] + 0.15 * st_k["mol_score"]) if st_k is not None else float(sc_v)
                        final_props.append((mk, smi, out_sc))
                        added += 1
                        if added >= quota or len(final_props) >= 32:
                            break
                final_props = final_props[:32]
                props_out.append(final_props)
                if tkey in {x[0] for x in final_props[:8]}:
                    h8.append(qid)
                if tkey in {x[0] for x in final_props[:16]}:
                    h16.append(qid)
                if tkey in {x[0] for x in final_props[:25]}:
                    h25.append(qid)
                if tkey in {x[0] for x in final_props[:32]}:
                    h32.append(qid)
                    if rec.get("is_heavy_500"):
                        hh32.append(qid)
            return props_out, {
                "hits_8": len(h8),
                "hits_16": len(h16),
                "hits_25": len(h25),
                "hits_32": len(h32),
                "heavy_hits_32": len(hh32),
                "hit_qids_8": h8,
                "hit_qids_16": h16,
                "hit_qids_25": h25,
                "hit_qids_32": h32,
                "heavy_hit_qids_32": hh32,
            }

        report: dict[str, Any] = {
            **bdata["meta"],
            "cpu_wall_s": bdata["cpu_wall_s"],
            "fp16_t4_safety": bdata["fp16_t4_safety"],
        }
        w1_rr_props: list[list[tuple[str, str, float]]] = []

        for aname, adata in bdata["arms"].items():
            is_z = aname.startswith("z_np")
            recs = znp_records if is_z else w1_c3_records
            spec_field = "raw_spectra" if is_z else "w1_spectra"
            pk_spec = spectra_znp if is_z else spectra_w1
            shuf = bool(adata["meta"]["shuffle_spec"])
            n_q = len(recs)
            perm = _derangement(n_q, seed=20269999) if (shuf and n_q > 1) else np.arange(n_q, dtype=np.int64)

            bags = []
            for qi, rec in enumerate(recs):
                cand_smis = list(
                    dict.fromkeys(
                        smi for _, d_mk in adata["dedup_by_q"][qi].values() for smi, _sc, _cnt in d_mk.values()
                    )
                )
                scans = [int(s) for s in recs[int(perm[qi])][spec_field]]
                if cand_smis and scans:
                    bags.append({"qid": int(rec["qid"]), "spectra": scans, "smiles": cand_smis})
            su_by_qid = (
                score_smiles_bags_plddt(
                    specuni, plddt_head, bags, pk_spec, out_dir / f"rr_{aname}", device,
                    batch_queries=4, chunk_k=32, need_atom_maps=False,
                )
                if bags
                else {}
            )
            _, nat_m = _cap_and_score(recs, adata["dedup_by_q"], {}, use_specuni=False)
            rr_props, rr_m = _cap_and_score(recs, adata["dedup_by_q"], su_by_qid, use_specuni=bool(su_by_qid))
            if aname == "w1_c3np_Rret_Rdec":
                w1_rr_props = rr_props
            report[aname] = {
                "total_draws": adata["meta"]["total_draws"],
                "validity_rate": adata["validity_rate"],
                "raw_hits_pre_cap": adata["raw_hits_pre_cap"],
                "pre_cap_hit_qids": adata["pre_cap_hit_qids"],
                "native": nat_m,
                "specuni_rerank": rr_m,
            }
            print(
                f"[v4 rerank] {args.tag}_{args.regime} {aname:20s} pre={adata['raw_hits_pre_cap']:2d} "
                f"nat@32={nat_m['hits_32']:2d} (H={nat_m['heavy_hits_32']:2d}) "
                f"su@8/16/25/32={rr_m['hits_8']:2d}/{rr_m['hits_16']:2d}/{rr_m['hits_25']:2d}/{rr_m['hits_32']:2d} "
                f"(H={rr_m['heavy_hits_32']:2d})",
                flush=True,
            )

        # 4-bucket taxonomy breakdown (including how many contaminated-core queries GC v4 cracked!)
        tax: dict[str, Any] = {}
        for pname in ("z_np", "w1_c3np"):
            arm = report[f"{pname}_Rret_Rdec"]
            tax[pname] = {
                "all": _summarize_4bucket(
                    bdata["mcs_per_panel"][pname],
                    set(arm["pre_cap_hit_qids"]),
                    set(arm["specuni_rerank"]["hit_qids_32"]),
                    set(arm["specuni_rerank"]["hit_qids_25"]),
                    set(arm["native"]["hit_qids_32"]),
                    heavy_only=False,
                ),
                "heavy_500": _summarize_4bucket(
                    bdata["mcs_per_panel"][pname],
                    set(arm["pre_cap_hit_qids"]),
                    set(arm["specuni_rerank"]["hit_qids_32"]),
                    set(arm["specuni_rerank"]["hit_qids_25"]),
                    set(arm["native"]["hit_qids_32"]),
                    heavy_only=True,
                ),
            }
        report["taxonomy_4bucket"] = tax

        # Portfolio unions
        mod_reg = "v4clean" if args.regime == "v4clean" else "masked"
        report["union_vs_portfolio_specuni_rerank"] = compute_portfolio_union(
            znp_records, w1_c3_records,
            report["z_np_Rret_Rdec"]["specuni_rerank"],
            report["w1_c3np_Rret_Rdec"]["specuni_rerank"],
            modular_regime=mod_reg,
        )

        # Full-chain W1 C3/np MRR + SwapGuard
        if not args.skip_mrr and w1_rr_props:
            w1_in = check_unsealed(DATA_ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input")
            w1_pk = check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed")
            lists_in = pl.read_parquet(w1_in / "lists_s3.parquet")
            store_w1 = PackedStore(w1_pk / "packed")
            c3_bags = {int(r["bag_id"]) for r in w1_c3_records}
            lists_c3 = lists_in.filter(pl.col("bag_id").is_in(list(c3_bags))).sort("bag_id", "rank")
            row_smi_cache: dict[int, str] = {}
            db_by_bag: dict[int, list[tuple[str, str]]] = defaultdict(list)
            for r in lists_c3.iter_rows(named=True):
                bid = int(r["bag_id"])
                if len(db_by_bag[bid]) >= 64:
                    continue
                rid = int(r["row"])
                smi = row_smi_cache.get(rid)
                if smi is None:
                    mol = mol_from_packed(store_w1, rid)
                    smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False) if mol is not None else ""
                    row_smi_cache[rid] = smi
                if smi:
                    db_by_bag[bid].append((str(r.get("key") or r.get("ik14") or "")[:14], smi))

            def _score_mrr(props_l: list[list[tuple[str, str, float]]], tag: str, swap_spec: bool = False) -> dict[str, Any]:
                cands_db_gc: dict[int, list[tuple[str, str]]] = {}
                for qi, rec in enumerate(w1_c3_records):
                    qid, bid, tk = int(rec["qid"]), int(rec["bag_id"]), str(rec["truth_key"])
                    db_rows = [(mk, s) for mk, s in db_by_bag.get(bid, []) if mk != tk]
                    seen = {mk for mk, _ in db_rows}
                    comb = list(db_rows)
                    for mk, smi, _sc in props_l[qi]:
                        if mk not in seen:
                            seen.add(mk)
                            comb.append((mk, smi))
                    cands_db_gc[qid] = comb
                perm_w = _derangement(len(w1_c3_records), seed=20268888) if swap_spec else np.arange(len(w1_c3_records))
                q_bags = [
                    {
                        "qid": int(rec["qid"]),
                        "spectra": [int(s) for s in w1_c3_records[int(perm_w[qi])]["w1_spectra"]],
                        "smiles": [s for _, s in cands_db_gc[int(rec["qid"])]],
                    }
                    for qi, rec in enumerate(w1_c3_records)
                ]
                s_map = score_smiles_bags_plddt(
                    specuni, plddt_head, q_bags, spectra_w1, out_dir / f"mrr_{tag}", device, need_atom_maps=False
                )
                starts, q_rows, is_t, sc_l, k_l = [], [], [], [], []
                reach = 0
                for qi, rec in enumerate(w1_c3_records):
                    qid, tk = int(rec["qid"]), str(rec["truth_key"])
                    rows = cands_db_gc.get(qid, [])
                    if not rows:
                        continue
                    starts.append(len(is_t))
                    q_rows.append(qi)
                    sc_q = s_map.get(qid, {})
                    found = False
                    for mk, smi in rows:
                        t = mk == tk
                        if t:
                            found = True
                        st = sc_q.get(smi)
                        is_t.append(t)
                        sc_l.append(float(st["ll_fwd"] + 0.15 * st["mol_score"]) if st is not None else float("nan"))
                        k_l.append(mk)
                    if found:
                        reach += 1
                rr = np.zeros(len(w1_c3_records), dtype=np.float64)
                if starts:
                    sub_rr = grouped_rr(
                        np.asarray(starts, dtype=np.int64),
                        np.asarray(is_t, dtype=np.bool_),
                        np.asarray(sc_l, dtype=np.float64),
                        keys=np.asarray(k_l, dtype=object),
                    )
                    sub_rr = np.where(np.isnan(sub_rr), 0.0, sub_rr)
                    for si, qi in enumerate(q_rows):
                        rr[qi] = sub_rr[si]
                return {
                    "reach": int(reach),
                    "mrr_expected": round(float(rr.mean()), 5),
                    "top1": round(float((rr >= 0.999).mean()), 4),
                    "top10": round(float((rr >= 0.1).mean()), 4),
                }

            report["w1_c3np_mrr_reranked32"] = _score_mrr(w1_rr_props, "rr", swap_spec=False)
            report["w1_c3np_swapguard_perm_mrr"] = _score_mrr(w1_rr_props, "swapguard", swap_spec=True)

        # Forensic 0-truth-copy audit on z_np hits
        z_hit_set = set(report["z_np_Rret_Rdec"]["specuni_rerank"]["hit_qids_32"])
        z_copy_leaks = 0
        for qi, rec in enumerate(znp_records):
            if int(rec["qid"]) not in z_hit_set:
                continue
            tk = str(rec["truth_key"])[:14]
            for smi, _sim, _src in raw_dons["z_se_real"][qi]:
                if (metric_key(smi) or "")[:14] == tk:
                    z_copy_leaks += 1
        report["forensic_audit"] = {"z_np_hits_32": len(z_hit_set), "z_np_donor_truth_copy_leaks": z_copy_leaks}
        report["rerank_wall_s"] = round(time.monotonic() - t0, 2)
        out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[v4 rerank DONE] saved {out_json}", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("cpu_donors", "gpu_decode", "cpu_render", "gpu_rerank"), required=True)
    ap.add_argument("--stage1-dir", type=Path, default=DATA_ROOT / "data/tmp/specworld_gc_v4_20261205/stage1")
    ap.add_argument("--work-dir", type=Path, default=DATA_ROOT / "data/tmp/specworld_gc_v4_20261205/eval_v4")
    ap.add_argument("--ckpt", type=Path, default=DATA_ROOT / "runs/specworld/gc_real_distill_v4/best.pt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--regime", choices=("masked", "v4clean"), default="masked")
    ap.add_argument("--tag", type=str, default="gc_v4")
    ap.add_argument("--donor-mode", choices=("v3_exact", "v4_rewrite"), default="v4_rewrite")
    ap.add_argument("--no-core-rewrite", action="store_true")
    ap.add_argument("--rewrite-thresholds", type=str, default="1e9,1.8,1.1,0.55")
    ap.add_argument("--max-round0-breaks", type=int, default=5)
    ap.add_argument("--max-mid-breaks", type=int, default=2)
    ap.add_argument("--cfg-scale", type=float, default=0.6)
    ap.add_argument("--cos-gate", type=float, default=0.70)
    ap.add_argument("--fallback-cos-gate", type=float, default=0.62)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--draws-empty", type=int, default=32)
    ap.add_argument("--draws-per-donor", type=int, default=8)
    ap.add_argument("--max-donors", type=int, default=12)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--skip-mrr", action="store_true")
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    if args.phase == "cpu_donors":
        run_phase_cpu_donors(args)
    elif args.phase == "gpu_decode":
        run_phase_gpu_decode(args)
    elif args.phase == "cpu_render":
        run_phase_cpu_render(args)
    else:
        run_phase_gpu_rerank(args)


if __name__ == "__main__":
    main()
