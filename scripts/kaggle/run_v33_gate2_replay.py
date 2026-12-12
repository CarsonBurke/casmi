#!/usr/bin/env python3
"""Local Gate-2 Verification for ``v33-joint`` (isolated ``casmi_src.zip``, ``python -I``, Rule-4 parity).

Runs three mandatory checks before pushing to Kaggle:
  1. **Isolated Contract Check** (``python -I`` importing ONLY from extracted ``casmi_src.zip``):
     - ``git_sha.txt == v33_release_manifest.json["git_head"]`` (fail-closed Landmine 1)
     - Zero legacy packages (``v8_unify``, ``v10_native``, ``run_v27_bayesian_serve``) in zip
     - ``load_joint_v33_checkpoint(joint_v33.pt)`` loads cleanly with ``identical_numerics=True``
     - ``Reflib`` (with calibration) + ``ReflibV10SketchStore`` load cleanly
     - Rule-5 hard lock (``np_likeness == 0.0`` on ``is_c3 == 1``) + S9 T4 guard verified
  2. **End-to-End Raw ``test.parquet`` -> ``submission.csv``** under isolated ``casmi_src.zip``
     (using ``--python-bin`` e.g. Kaggle-image venv or current interpreter, ``--strict-no-failsafe``):
     - Validates exact competition schema (``molecule_id,smiles``, 25 unique valid ``metric_key``s),
       zero fallbacks, zero NaNs, per-stage wall times, peak RSS & VRAM, projected ``2xT4`` wall
       time for 1,000 test queries.
  3. **Rule-4 ``Serve == Eval`` Parity on 30-query stratified slice of ``eval_1012_v13cond``**:
     - **(3a) Exact Same-Slate Serve Scorer/Packer vs ``eval_joint_v33_panel.py``**: feeds the
       exact ``eval_1012_v13cond`` candidate slates + raw scans + ``eval_exclusions`` through
       ``serve_pipeline.py`` and verifies ``top25_overlap >= 0.99`` and score parity against
       ``data/tmp/v33_joint_bags_20261211/eval_1012_v13cond``.
     - **(3b) Full Raw-Parquet Serve vs ``eval_joint_v33_panel.py``**: runs packaged
       ``run_v33_serve.py`` from raw ``test.parquet`` with exact ``Reflib.eval_exclusions``,
       fixed IsoRefine seed, and ``--pin-ppm-cal``, measuring end-to-end ``top25_overlap`` and
       diagnosing any slate-vs-scoring discrepancy.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/db").is_dir() else _WT_ROOT.parents[1]
for _p in (str(_WT_ROOT / "src"), str(_WT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from casmi.chem import metric_key  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402

DEFAULT_STAGE_ROOT = _DATA_ROOT / "data/tmp/v33_joint_stage_20261211"
DEFAULT_EVAL_BAGS_DIR = _DATA_ROOT / "data/tmp/v33_joint_bags_20261211/eval_1012_v13cond"
DEFAULT_EVAL_SLATES_DIR = _DATA_ROOT / "data/tmp/v32_full_run_20261211/slates/eval_1012_v13cond"
DEFAULT_COMP_TEST_PQ = _DATA_ROOT / "data/raw/competition/test.parquet"
FIXED_SEED = 20261211


def _resolve_templates_store(dataset_dir: Path, sketches_dataset_dir: Path | None) -> Path:
    for cand in (
        dataset_dir / "reflib_v2_v10_sketches",
        (sketches_dataset_dir / "reflib_v2_v10_sketches") if sketches_dataset_dir else None,
        sketches_dataset_dir,
        _DATA_ROOT / "data/cache/reflib_v2_v10_sketches",
    ):
        if cand is not None and cand.is_dir() and (cand / "frag_sketch_32.npy").is_file():
            return cand
    raise FileNotFoundError(f"Could not locate reflib_v2_v10_sketches under {dataset_dir} or {sketches_dataset_dir}")


def validate_submission_csv(sub_csv: Path, expected_n_bags: int | None = None) -> dict[str, Any]:
    rows: list[tuple[str, str]] = []
    with sub_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        for r in reader:
            rows.append((str(r["molecule_id"]).strip(), str(r["smiles"]).strip()))

    mk_cache: dict[str, str | None] = {}

    def _mk(s: str) -> str | None:
        if s not in mk_cache:
            mk_cache[s] = metric_key(s)
        return mk_cache[s]

    n_valid_25 = 0
    bad_bags: list[str] = []
    seen_mids: set[str] = set()
    dup_mids = 0
    for mid, smi_str in rows:
        if mid in seen_mids:
            dup_mids += 1
        seen_mids.add(mid)
        parts = [p.strip() for p in smi_str.split(";") if p.strip()]
        mks = [_mk(p) for p in parts]
        valid_mks = [m for m in mks if m]
        if len(parts) == 25 and len(valid_mks) == 25 and len(set(valid_mks)) == 25:
            n_valid_25 += 1
        else:
            bad_bags.append(f"{mid}(len={len(parts)},valid={len(valid_mks)},uniq={len(set(valid_mks))})")

    exp = len(rows) if expected_n_bags is None else int(expected_n_bags)
    passed = (
        exp > 0 and "" not in seen_mids
        and header == ["molecule_id", "smiles"]
        and len(rows) == exp
        and n_valid_25 == exp
        and dup_mids == 0
    )
    return {
        "header": header,
        "n_rows": len(rows),
        "expected_n_bags": exp,
        "n_valid_25_unique": n_valid_25,
        "dup_molecule_ids": dup_mids,
        "bad_bags_sample": bad_bags[:5],
        "passed": passed,
    }


def _verify_contracts_isolated(
    zip_extract_dir: Path,
    dataset_dir: Path,
    templates_store: Path,
    *,
    python_bin: str,
) -> dict[str, Any]:
    code = f"""
import hashlib, inspect, json, os, sys
from pathlib import Path
z = {str(zip_extract_dir)!r}
sys.path = [p for p in sys.path if '/src' not in p and '.worktrees' not in p]
sys.path.insert(0, z)
import casmi
assert os.path.realpath(casmi.__file__).startswith(os.path.realpath(z)), f"LEAKED: {{casmi.__file__}}"

forbidden = ("v8_unify", "v10_native", "run_v27_bayesian_serve")
casmi_dir = Path(z) / "casmi"
leaked = [d for d in forbidden if (casmi_dir / d).exists()]
assert not leaked, f"Legacy packages found in casmi_src.zip: {{leaked}}"

from casmi.retrieval.reflib_v2 import Reflib
from casmi.v33.forward_scoring import ReflibV10SketchStore
from casmi.v33 import serve_pipeline
from casmi.v33.serve_pipeline import build_ctx_feat_24_from_cands, load_joint_v33_checkpoint

ds = Path({str(dataset_dir)!r})
manifest = json.loads((ds / "v33_release_manifest.json").read_text(encoding="utf-8"))
got_sha = (Path(z) / "git_sha.txt").read_text(encoding="utf-8").strip()
assert got_sha == manifest["git_head"], f"git_sha mismatch: {{got_sha}} != {{manifest['git_head']}}"

for filename, digest in (
    ("casmi_src.zip", "casmi_src_zip_sha256"),
    ("run_v33_serve.py", "run_v33_serve_sha256"),
    ("joint_v33.pt", "joint_ckpt_sha256"),
):
    with (ds / filename).open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != manifest[digest]:
            raise ValueError(f"Staged artifact differs from release manifest: {{filename}}")

model, adducts, meta = load_joint_v33_checkpoint(ds / "joint_v33.pt", device="cpu", min_k_total=640)
assert model.joint_cfg.identical_numerics is True
assert len(adducts) == 22

# Rule-5 hard lock check
ctx_test = build_ctx_feat_24_from_cands([
    {{"is_c3": 1.0, "np_likeness": 3.7, "in_coconut": 1.0, "in_isorefine": 1.0}},
    {{"is_c3": 0.0, "np_likeness": 1.5, "in_coconut": 1.0, "c1_lib_n": 4.0, "c1_isomer_density": 8.0}},
])
assert ctx_test.shape == (2, 24)
assert float(ctx_test[0, 1]) == 0.0, f"Rule-5 violation on C3 np_likeness: {{ctx_test[0, 1]}}"
assert float(ctx_test[0, 2]) == 0.0, "DB prior leaked onto C3 row"
assert float(ctx_test[1, 16]) > 0.0 and float(ctx_test[1, 17]) > 0.0, "c1_lib_n/c1_isomer_density missing"

rl = Reflib(ds / "reflib_v2")
sk = ReflibV10SketchStore(Path({str(templates_store)!r}))
s9_ok = "including_emulation=False" in inspect.getsource(serve_pipeline)

print(json.dumps({{
    "casmi_file": casmi.__file__,
    "git_sha": got_sha,
    "leaked_legacy_packages": leaked,
    "ckpt_meta": meta,
    "reflib_n_spec": int(rl.n_spec),
    "reflib_has_calib": bool(rl.calib is not None),
    "sketches_n_spec": int(sk.n_spectra),
    "rule5_c3_np_zero": True,
    "s9_t4_guard": s9_ok,
    "passed": bool(not leaked and s9_ok and rl.calib is not None and sk.n_spectra > 0),
}}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(zip_extract_dir)
    env["CASMI_SRC"] = str(zip_extract_dir)
    res = subprocess.run([python_bin, "-I", "-c", code], env=env, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"Isolated v33 contract check failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def _v33_cli_args(
    dataset_dir: Path,
    templates_store: Path,
    data_root: Path,
    test_pq: Path,
    output_csv: Path,
    report_json: Path,
    *,
    workers: int = 2,
    amp_dtype: str = "auto",
    max_queries: int | None = None,
    pin_ppm_cal: bool = True,
    disable_alt_hyps: bool = False,
    mol_store_dir: Path | None = None,
) -> list[str]:
    args = [
        "--joint-ckpt", str(dataset_dir / "joint_v33.pt"),
        "--spec2fp-ckpt", str(dataset_dir / "spec2fp_v4_final.pt"),
        "--reflib-v2", str(dataset_dir / "reflib_v2"),
        "--templates-store", str(templates_store),
        "--curated-prior", str(dataset_dir / "curated_prior_v2.parquet"),
        "--curated-missing", str(dataset_dir / "curated_missing_structures_v2.parquet"),
        "--brics-index", str(dataset_dir / "brics_synthon_index.pkl"),
        "--isorefine-ckpt", str(dataset_dir / "isorefine_v11" / "best.pt"),
        "--isorefine-trunk-ckpt", str(dataset_dir / "isorefine_v11" / "specuni_ema_stage2b.pt"),
        "--isorefine-max-candidates", "32",
        "--isomers-index-dir", str(data_root / "data/e2s/isomers"),
        "--isomers-morgan2-dir", str(data_root / "data/e2s/isomers"),
        "--a1-priors", str(dataset_dir / "a1_priors_u8.npy"),
        "--test-parquet", str(test_pq),
        "--output-csv", str(output_csv),
        "--report-json", str(report_json),
        "--ppm-sigma-floor", "2.0",
        "--max-db-candidates", "256",
        "--max-candidates", "608",
        "--chunk-size", "32",
        "--joint-batch-size", "1",
        "--pass1-max-inst", "1024",
        "--workers", str(workers),
        "--device", "cuda",
        "--amp-dtype", str(amp_dtype),
        "--strict-no-failsafe",
    ]
    if pin_ppm_cal:
        args.append("--pin-ppm-cal")
    if disable_alt_hyps:
        args.append("--disable-alt-hyps")
    if max_queries is not None and int(max_queries) > 0:
        args.extend(["--max-queries", str(int(max_queries))])
    if mol_store_dir is not None:
        args.extend(["--mol-store", str(mol_store_dir)])
    return args


def _run_e2e_raw_parquet(
    zip_extract_dir: Path,
    dataset_dir: Path,
    templates_store: Path,
    data_root: Path,
    test_pq: Path,
    out_dir: Path,
    *,
    python_bin: str,
    amp_dtype: str = "auto",
    max_queries: int | None = None,
    tag: str = "raw_e2e",
) -> dict[str, Any]:
    e2e_dir = out_dir / tag
    e2e_dir.mkdir(parents=True, exist_ok=True)
    sub_csv = e2e_dir / "submission.csv"
    rep_json = e2e_dir / "report.json"
    cache_root = e2e_dir / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    df_in = pl.read_parquet(test_pq, columns=["molecule_id"])
    n_total_mids = int(df_in["molecule_id"].n_unique())
    expected_n = min(n_total_mids, int(max_queries)) if (max_queries is not None and int(max_queries) > 0) else n_total_mids

    runner_path = dataset_dir / "run_v33_serve.py"
    cli = _v33_cli_args(
        dataset_dir,
        templates_store,
        data_root,
        test_pq,
        sub_csv,
        rep_json,
        workers=2,
        amp_dtype=amp_dtype,
        max_queries=max_queries,
        pin_ppm_cal=True,
    )
    bootstrap = f"""
import os, runpy, sys
z = {str(zip_extract_dir)!r}
sys.path = [p for p in sys.path if '/src' not in p and '.worktrees' not in p]
sys.path.insert(0, z)
import casmi
assert os.path.realpath(casmi.__file__).startswith(os.path.realpath(z)), f"LEAKED: {{casmi.__file__}}"
sys.argv = [{str(runner_path)!r}, *{cli!r}]
runpy.run_path({str(runner_path)!r}, run_name="__main__")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(zip_extract_dir)
    env["CASMI_SRC"] = str(zip_extract_dir)
    env["CASMI_CACHE_ROOT"] = str(cache_root)
    env["CASMI_RERUN_FAILSAFE"] = "0"

    t0 = time.perf_counter()
    res = subprocess.run([python_bin, "-I", "-c", bootstrap], env=env, text=True, capture_output=True)
    wall_s = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(
            f"E2E {tag} failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-3000:]}\nSTDERR:\n{res.stderr[-3000:]}"
        )

    rep = json.loads(rep_json.read_text(encoding="utf-8"))
    val = validate_submission_csv(sub_csv, expected_n_bags=expected_n)
    infer_s = float(rep.get("total_wall_s") or wall_s)
    sec_per_q = infer_s / max(1, expected_n)

    # Conservative 5090 -> 2xT4 projection for 1,000 test queries:
    # CPU stages scale ~1.0x (4 vCPU Kaggle vs 2 workers here -> split across 2 GPU workers),
    # GPU stages (Spec2FP + Pass-1 v10 + IsoRefine + JointForwardPairformerV33) scale ~4.0x per T4 / 2 GPUs = 2.0x.
    t_map = rep.get("timings_s") or {}
    gpu_s = float(t_map.get("spec2fp_wall_s", 0.0)) + float(t_map.get("pass1_v10_wall_s", 0.0)) + float(t_map.get("pass2_isorefine_wall_s", 0.0)) + float(t_map.get("joint_score_wall_s", 0.0))
    cpu_s = max(0.0, infer_s - gpu_s)
    proj_1000_2xt4_min = ((cpu_s * 0.55 + gpu_s * 2.0) / max(1, expected_n) * 1000.0) / 60.0
    proj_1000_2xt4_conservative_min = ((cpu_s * 1.0 + gpu_s * 3.0) / max(1, expected_n) * 1000.0) / 60.0

    budget_ok = True if "stress" in tag else (proj_1000_2xt4_conservative_min < 450.0)
    passed = (
        int(rep.get("n_fallbacks", 999)) == 0
        and int(rep.get("n_fp32_fallbacks", 999)) == 0
        and rep["n_deadline_skips"] == 0
        and rep["n_queries"] == expected_n
        and bool(val["passed"])
        and budget_ok
    )
    return {
        "tag": tag,
        "test_parquet": str(test_pq),
        "n_queries": expected_n,
        "subprocess_wall_s": round(wall_s, 2),
        "sec_per_query_5090": round(sec_per_q, 3),
        "proj_1000q_2xt4_min": round(proj_1000_2xt4_min, 1),
        "proj_1000q_2xt4_conservative_min": round(proj_1000_2xt4_conservative_min, 1),
        "peak_rss_mb": rep.get("peak_rss_mb"),
        "peak_vram_mb": rep.get("peak_vram_mb"),
        "timings_s": t_map,
        "runner_report": rep,
        "validation": val,
        "passed": passed,
    }


def _select_30_stratified_uids(meta: dict[str, Any]) -> list[tuple[str, str]]:
    slices = meta["slices_uids"]
    is_c3_map = meta["uid_is_c3_query"]

    def _pick(pool: list[str], seen: set[str], k: int, label: str) -> list[tuple[str, str]]:
        cands = [u for u in dict.fromkeys(pool) if u not in seen and not is_c3_map[u]]
        step = max(1, len(cands) // k)
        out = []
        for u in cands[::step][:k]:
            seen.add(u)
            out.append((u, label))
        return out

    seen: set[str] = set()
    chosen: list[tuple[str, str]] = []
    chosen.extend(_pick(list(slices["timstof_np_250"]), seen, 10, "timstof_np_250"))
    chosen.extend(_pick(list(slices["e180_clean"]), seen, 10, "e180_clean"))
    pub_heavy = list(slices["writer_unexposed_pub"]) + list(slices["non_mh_and_heavy550"])
    chosen.extend(_pick(pub_heavy, seen, 10, "pub_heavy550"))
    _validate_replay_roster(chosen)
    return chosen


_REPLAY_GROUPS = ("timstof_np_250", "e180_clean", "pub_heavy550")


def _validate_replay_roster(chosen: list[tuple[str, str]]) -> None:
    if len({u for u, _ in chosen}) != 30 or len(chosen) != 30 or any(
        sum(g == name for _, g in chosen) != 10 for name in _REPLAY_GROUPS
    ):
        raise ValueError("Rule-4 requires exactly ten distinct queries in each group")


def _parity_by_group(
    chosen: list[tuple[str, str]], overlap: list[float], top1: list[float],
) -> tuple[dict[str, dict[str, float]], bool]:
    _validate_replay_roster(chosen)
    grouped = {}
    for group in _REPLAY_GROUPS:
        values = [(o, a) for (_, g), o, a in zip(chosen, overlap, top1, strict=True) if g == group]
        grouped[group] = {
            "n": len(values),
            "mean_top25_overlap": round(float(np.mean([o for o, _ in values])), 4),
            "top1_agreement": round(float(np.mean([a for _, a in values])), 4),
        }
    return grouped, all(v["mean_top25_overlap"] >= 0.99 for v in grouped.values())


def _reference_exclusions(
    raw_pq: Path, data_root: Path, dataset_dir: Path, eval_meta: dict[str, Any], chosen: list[tuple[str, str]],
) -> dict[str, list[int]]:
    """Resolve reference indices outside the isolated scorer. No answer keys in its inputs.

    This parity panel only exercises unmasked catalogue retrieval. A C3 simulation
    also requires removals from the catalogue, prior and edit seed universes.
    """
    from casmi.retrieval.reflib_v2 import Reflib
    from casmi.v32.input import load_test_bags
    from casmi.v32.retrieval import bag_to_reflib_scans

    q_df = pl.read_parquet(data_root / "data/splits/queries.parquet", columns=["mol_id", "spectra"])
    mid_to_sids = dict(q_df.iter_rows())
    requests = {u for u, _ in chosen}
    if any(eval_meta["uid_is_c3_query"][u] for u in requests):
        raise ValueError("Reference masking alone is insufficient for C3 catalogue replay")
    library = Reflib(dataset_dir / "reflib_v2")
    masks = {}
    for bag in load_test_bags(raw_pq):
        uid = str(bag.molecule_id)
        if uid not in requests or uid in masks:
            raise ValueError("Unexpected or duplicate raw query")
        key = eval_meta["truth_key_by_uid"][uid]
        own_rows = mid_to_sids[int(uid.split(":")[1])]
        if not key or not own_rows:
            raise ValueError(f"Incomplete replay exclusion metadata for {uid}")
        masks[uid] = library.eval_exclusions(
            bag_to_reflib_scans(bag), key,
            own_rows=own_rows, withhold_structure=not eval_meta["uid_is_c1"][uid],
        ).tolist()
    if masks.keys() != requests:
        raise ValueError("Raw replay dropped a requested query")
    return masks


def _write_raw_test_parquet(chosen: list[tuple[str, str]], data_root: Path, out_pq: Path) -> None:
    q_df = pl.read_parquet(data_root / "data/splits/queries.parquet", columns=["mol_id", "spectra"])
    mid_to_sids = dict(zip(q_df["mol_id"].to_list(), q_df["spectra"].to_list(), strict=True))
    sstore = SpectrumStore(data_root / "data/corpus/spectra_store")
    smeta_dom = pl.read_parquet(data_root / "data/corpus/spectra_store/meta.parquet", columns=["domain"])["domain"]
    ad_names = list(sstore.adducts.names)

    rows: list[dict[str, Any]] = []
    for uid, _grp in chosen:
        mid = int(uid.split(":")[1])
        for si_raw in mid_to_sids.get(mid) or []:
            si = int(si_raw)
            mzs, ints = sstore.peaks(si)
            if len(mzs) == 0:
                continue
            aid = int(sstore.adduct_id[si])
            ad = str(ad_names[aid]) if 0 <= aid < len(ad_names) else "[M+H]+"
            pmz = float(sstore.precursor_mz[si])
            ce_raw = sstore.ce[si] if hasattr(sstore, "ce") else None
            if ce_raw is not None:
                ce_arr = np.asarray(ce_raw, dtype=np.float64).reshape(-1)
                ce_list = [float(x) for x in ce_arr if math.isfinite(float(x)) and float(x) >= 0.0]
            else:
                ce_list = []
            rows.append(
                {
                    "molecule_id": uid,
                    "spectrum_id": f"s_{si}",
                    "ms2_mzs": mzs.astype(np.float64).tolist(),
                    "ms2_normalized_intensities": ints.astype(np.float64).tolist(),
                    "base_peak_intensity": 1.0,
                    "adduct": ad,
                    "ionization_mode": "NEGATIVE" if ad.endswith("-") else "POSITIVE",
                    "instrument_type": str(smeta_dom[si]) if 0 <= si < len(smeta_dom) else "timstof",
                    "precursor_mz": pmz,
                    "collision_energy_orig": ",".join(str(int(x)) for x in ce_list) if ce_list else "",
                    "collision_energy_ev": ce_list if ce_list else None,
                    "collision_energy_orig_units": "eV",
                }
            )
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(out_pq)


def _run_rule4_parity_30q(
    zip_extract_dir: Path,
    dataset_dir: Path,
    templates_store: Path,
    data_root: Path,
    eval_bags_dir: Path,
    eval_slates_dir: Path,
    out_dir: Path,
    *,
    python_bin: str,
    amp_dtype_name: str = "auto",
    issued_keys: Path | None = None,
) -> dict[str, Any]:
    """Run BOTH (3a) Same-Slate Serve-Scorer vs Eval-Panel AND (3b) Full Raw-Parquet Serve vs Eval-Panel.

    Step (3a) runs in its own subprocess so 100% of its host RAM and CUDA context are released
    before Step (3b) launches the isolated ``run_v33_serve.py`` subprocess.
    """
    eval_meta = json.loads((eval_slates_dir / "panel_meta.json").read_text(encoding="utf-8"))
    chosen_init = _select_30_stratified_uids(eval_meta)

    p_dir = out_dir / "rule4_30q"
    p_dir.mkdir(parents=True, exist_ok=True)
    same_slate_json = p_dir / "same_slate_30q.json"
    raw_pq = p_dir / "test.parquet"
    _write_raw_test_parquet(chosen_init, data_root, raw_pq)
    mask_map_json = p_dir / "reference_exclusions.json"
    masks = _reference_exclusions(raw_pq, data_root, dataset_dir, eval_meta, chosen_init)
    mask_map_json.write_text(json.dumps(masks), encoding="utf-8")

    # --- (3a) Same-Slate Serve Scorer Parity in an isolated subprocess ---
    step3a_script = f"""
import json, sys
from pathlib import Path
import numpy as np
import polars as pl
import torch

for _p in ({str(_WT_ROOT / "src")!r}, {str(_WT_ROOT)!r}):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from casmi.chem import metric_key
from casmi.e2s.kpack import PackedSpectra
from casmi.molstore import Heavy3CutMolStore, mol_cache
from casmi.v33.serve_pipeline import (
    load_joint_v33_checkpoint,
    rank_joint_predictions_top_k,
    resolve_serve_amp_dtype,
    score_joint_bags_v33,
)
from scripts.v33.eval_joint_v33_panel import (
    DEFAULT_V32_ROWS, bind_issued_keys, list_bag_shards, load_bags_and_meta, run_joint_inference,
)

chosen_init = {chosen_init!r}
chosen_uids = {{u for u, _ in chosen_init}}
eval_bags_dir = Path({str(eval_bags_dir)!r})
dataset_dir = Path({str(dataset_dir)!r})
amp_dtype_name = {amp_dtype_name!r}

all_bags, all_metas = load_bags_and_meta(list_bag_shards([eval_bags_dir]))
eval_bag_map = {{}}
for b, m in zip(all_bags, all_metas, strict=True):
    qid = str(m["query_id"])
    if qid in chosen_uids:
        if qid in eval_bag_map:
            raise ValueError("Duplicate query in evaluation bags")
        eval_bag_map[qid] = (b, m)

if eval_bag_map.keys() != chosen_uids:
    raise ValueError("Missing requested evaluation bags")
chosen = chosen_init
eval_bags_30 = [eval_bag_map[u][0] for u, _ in chosen]
eval_metas_30 = [eval_bag_map[u][1] for u, _ in chosen]
del all_bags, all_metas, eval_bag_map

dev = torch.device("cuda")
amp_dt = resolve_serve_amp_dtype(amp_dtype_name, dev)
eval_spectra = PackedSpectra.load(eval_bags_dir / "spectra")
ms = Heavy3CutMolStore(mol_cache())

model, _adducts, _ = load_joint_v33_checkpoint(
    dataset_dir / "joint_v33.pt", device=dev, min_k_total=640, fast_eval_kernels=True
)

if any(len(b.cand_mc_rows) > model.joint_cfg.k_total for b in eval_bags_30):
    raise ValueError("Parity requires full slates")
# Reference inference uses the panel model with its unaccelerated training numerics.
# Enable the serving implementation only for the second pass.
from dataclasses import replace
serve_cfg = model.joint_cfg
model.joint_cfg = replace(serve_cfg, fast_eval_kernels=False)
eval_df = run_joint_inference(
    model, eval_bags_30, eval_metas_30, ms, eval_spectra, batch_size=1,
    use_bf16=resolve_serve_amp_dtype("auto", dev) == torch.bfloat16,
)
model.joint_cfg = serve_cfg

key_map = {str(issued_keys) if issued_keys is not None else None!r} or DEFAULT_V32_ROWS
key_rows = (
    pl.scan_parquet(key_map)
    .select("uid", "metric_key", "smiles", "mk")
    .filter(pl.col("uid").is_in(list(chosen_uids)))
    .collect()
)
eval_df = bind_issued_keys(eval_df, key_rows)
eval_top25 = {{}}
eval_all_mks = {{}}
for uid, _grp in chosen:
    g = eval_df.filter(pl.col("qid") == uid)
    mks = g["issued_key"].to_list()
    lt = g["ll_total"].to_numpy().astype(np.float64)
    lp = g["ll_phys"].to_numpy().astype(np.float64)
    if not np.isfinite(lt).all() or not np.isfinite(lp).all():
        raise ValueError(f"Non-finite reference scores for {{uid}}")
    eval_all_mks[uid] = sorted(set(mks))
    order = sorted(range(len(mks)), key=lambda i: (-float(lt[i]), -float(lp[i]), mks[i]))
    seen_e = set()
    top25_e = []
    for idx in order:
        if mks[idx] not in seen_e:
            seen_e.add(mks[idx])
            top25_e.append(mks[idx])
            if len(top25_e) == 25:
                break
    eval_top25[uid] = top25_e

serve_same_outs, _ = score_joint_bags_v33(
    model,
    eval_bags_30,
    ms,
    eval_spectra,
    batch_size=1,
    amp_dtype=amp_dt,
    strict_no_failsafe=True,
)
same_slate_ov25 = []
same_slate_top1 = []
same_slate_max_abs_diff = 0.0
for (uid, _grp), meta_u, s_out in zip(chosen, eval_metas_30, serve_same_outs, strict=True):
    assert s_out is not None
    g = eval_df.filter(pl.col("qid") == uid)
    if g["metric_key"].to_list() != list(meta_u["metric_keys"]) or g["smiles"].to_list() != list(meta_u["smiles"]):
        raise ValueError(f"Eval metadata misalignment for {{uid}}")
    cands_u = g.select("smiles", pl.col("issued_key").alias("metric_key")).to_dicts()
    smi_to_mk = dict(g.select("smiles", "issued_key").iter_rows())
    def issued(s):
        return smi_to_mk.get(s) or metric_key(s)
    top_smis = rank_joint_predictions_top_k(cands_u, s_out["ll_total"], s_out["ll_phys"], top_k=25, mk_fn=issued)
    s25 = [issued(s) for s in top_smis]
    e25 = eval_top25[uid]
    same_slate_ov25.append(len(set(e25) & set(s25)) / 25.0)
    same_slate_top1.append(1.0 if (e25 and s25 and e25[0] == s25[0]) else 0.0)
    diff = np.abs(s_out["ll_total"] - g["ll_total"].to_numpy())
    same_slate_max_abs_diff = max(same_slate_max_abs_diff, float(diff.max()))

payload = {{
    "chosen": chosen,
    "eval_top25": eval_top25,
    "eval_all_mks": eval_all_mks,
    "same_slate_ov25": same_slate_ov25,
    "same_slate_top1": same_slate_top1,
    "same_slate_max_abs_diff": same_slate_max_abs_diff,
}}
Path({str(same_slate_json)!r}).write_text(json.dumps(payload), encoding="utf-8")
"""
    res_3a = subprocess.run([python_bin, "-c", step3a_script], text=True, capture_output=True)
    if res_3a.returncode != 0:
        raise RuntimeError(
            f"Rule-4 30q Step (3a) failed (rc={res_3a.returncode}):\nSTDOUT:\n{res_3a.stdout[-3000:]}\nSTDERR:\n{res_3a.stderr[-3000:]}"
        )
    s3a = json.loads(same_slate_json.read_text(encoding="utf-8"))
    chosen: list[tuple[str, str]] = [(str(u), str(g)) for u, g in s3a["chosen"]]
    eval_top25: dict[str, list[str]] = s3a["eval_top25"]
    eval_all_mks_map: dict[str, list[str]] = s3a["eval_all_mks"]
    same_slate_ov25: list[float] = [float(x) for x in s3a["same_slate_ov25"]]
    same_slate_top1: list[float] = [float(x) for x in s3a["same_slate_top1"]]
    same_slate_max_abs_diff = float(s3a["same_slate_max_abs_diff"])

    # --- (3b) Full Raw-Parquet End-to-End Serve vs Eval-Panel (with exact Reflib.eval_exclusions!) ---
    sub_csv = p_dir / "serve_sub.csv"
    rep_json = p_dir / "serve_report.json"

    runner_path = dataset_dir / "run_v33_serve.py"
    cli = _v33_cli_args(
        dataset_dir,
        templates_store,
        data_root,
        raw_pq,
        sub_csv,
        rep_json,
        workers=2,
        amp_dtype=amp_dtype_name,
        pin_ppm_cal=True,
        disable_alt_hyps=False,
    )
    bootstrap = f"""
import importlib.util, json, os, random, sys
from pathlib import Path
import numpy as np
import torch

random.seed({FIXED_SEED})
np.random.seed({FIXED_SEED})
torch.manual_seed({FIXED_SEED})
if torch.cuda.is_available():
    torch.cuda.manual_seed_all({FIXED_SEED})

z = {str(zip_extract_dir)!r}
sys.path = [p for p in sys.path if '/src' not in p and '.worktrees' not in p]
sys.path.insert(0, z)
import casmi
assert os.path.realpath(casmi.__file__).startswith(os.path.realpath(z)), f"LEAKED: {{casmi.__file__}}"

mask_map = json.loads(Path({str(mask_map_json)!r}).read_text(encoding="utf-8"))
def _exclude(bag, r_scans):
    return np.asarray(mask_map[str(bag.molecule_id)], dtype=np.int64)

runner_path = {str(runner_path)!r}
spec = importlib.util.spec_from_file_location("_v33_runner", runner_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["_v33_runner"] = mod
spec.loader.exec_module(mod)
sys.exit(mod.main({cli!r}, reflib_exclude_fn=_exclude))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(zip_extract_dir)
    env["CASMI_SRC"] = str(zip_extract_dir)
    env["CASMI_CACHE_ROOT"] = str(p_dir / "cache")
    env["CASMI_RERUN_FAILSAFE"] = "0"

    t0 = time.perf_counter()
    res = subprocess.run([python_bin, "-I", "-c", bootstrap], env=env, text=True, capture_output=True)
    serve_wall_s = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(
            f"Rule-4 30q raw serve failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-3000:]}\nSTDERR:\n{res.stderr[-3000:]}"
        )
    serve_rep = json.loads(rep_json.read_text(encoding="utf-8"))

    serve_top25: dict[str, list[str]] = {}
    mk_cache: dict[str, str] = {}
    with sub_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            uid = str(r["molecule_id"]).strip()
            parts = [p.strip() for p in str(r["smiles"]).split(";") if p.strip()]
            mks = []
            for s in parts[:25]:
                if s not in mk_cache:
                    mk_cache[s] = (metric_key(s) or "")[:14]
                mks.append(mk_cache[s])
            serve_top25[uid] = mks

    if set(serve_top25) != {u for u, _ in chosen}:
        raise ValueError("Served query IDs differ from requested roster")
    valid = validate_submission_csv(sub_csv, expected_n_bags=len(chosen))
    per_group_same, same_pass = _parity_by_group(chosen, same_slate_ov25, same_slate_top1)
    overlap = []
    top1 = []
    per_query: list[dict[str, Any]] = []
    for uid, grp in chosen:
        e25 = eval_top25[uid]
        s25 = serve_top25.get(uid, [])
        ov25 = len(set(e25) & set(s25)) / 25.0
        top1_eq = 1.0 if (e25 and s25 and e25[0] == s25[0]) else 0.0
        overlap.append(ov25)
        top1.append(top1_eq)
        # Diagnose any missing eval top-25 keys vs full eval candidate set
        eval_all_mks = set(eval_all_mks_map.get(uid, []))
        s25_in_eval_slate = sum(1 for k in s25 if k in eval_all_mks)
        per_query.append(
            {
                "uid": uid,
                "group": grp,
                "top25_overlap": round(ov25, 4),
                "top1_match": bool(top1_eq > 0.5),
                "serve_top25_in_eval_slate": int(s25_in_eval_slate),
            }
        )

    by_group, raw_pass = _parity_by_group(chosen, overlap, top1)
    raw_pass = (
        raw_pass and valid["passed"] and serve_rep["n_queries"] == len(chosen)
        and serve_rep["n_fallbacks"] == serve_rep["n_fp32_fallbacks"] == serve_rep["n_deadline_skips"] == 0
    )
    mean_raw_ov25 = float(np.mean(overlap))
    mean_same_ov25 = float(np.mean(same_slate_ov25)) if same_slate_ov25 else 0.0

    return {
        "n_queries": len(chosen),
        "same_slate_scorer_parity": {
            "mean_top25_overlap": round(mean_same_ov25, 4),
            "top1_agreement": round(float(np.mean(same_slate_top1)), 4) if same_slate_top1 else 0.0,
            "max_abs_diff_ll_total": round(float(same_slate_max_abs_diff), 6),
            "by_group": per_group_same,
            "passed": same_pass,
        },
        "raw_e2e_parity": {
            "serve_wall_s": round(serve_wall_s, 2),
            "mean_top25_overlap": round(mean_raw_ov25, 4),
            "by_group": by_group,
            "per_query": per_query,
            "serve_report": serve_rep,
            "validation": valid,
            "passed": raw_pass,
        },
        "passed": same_pass and raw_pass,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-dir", type=Path, default=DEFAULT_STAGE_ROOT / "dataset")
    ap.add_argument("--sketches-dataset-dir", type=Path, default=DEFAULT_STAGE_ROOT / "sketches_dataset")
    ap.add_argument("--eval-bags-dir", type=Path, default=DEFAULT_EVAL_BAGS_DIR)
    ap.add_argument("--eval-slates-dir", type=Path, default=DEFAULT_EVAL_SLATES_DIR)
    ap.add_argument("--issued-keys", type=Path, help="Canonical key mapping used by the evaluation panel")
    ap.add_argument("--test-parquet", type=Path, default=DEFAULT_COMP_TEST_PQ)
    ap.add_argument("--max-test-queries", type=int, default=40, help="Cap for raw competition test.parquet E2E (0=all 400)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE_ROOT / "gate2")
    ap.add_argument("--python-bin", type=str, default=sys.executable, help="Python executable (e.g. Kaggle-image venv python)")
    ap.add_argument("--amp-dtype", type=str, default="auto", choices=("auto", "none", "fp32", "fp16", "bf16"))
    ap.add_argument("--skip-raw-e2e", action="store_true")
    ap.add_argument("--skip-stress", action="store_true")
    ap.add_argument("--skip-rule4", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    templates_store = _resolve_templates_store(args.dataset_dir, args.sketches_dataset_dir)

    with tempfile.TemporaryDirectory(prefix="casmi_v33_gate2_zip_") as tmp_dir:
        zip_extract_dir = Path(tmp_dir) / "casmi_src"
        zip_extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.dataset_dir / "casmi_src.zip", "r") as zf:
            zf.extractall(zip_extract_dir)

        print("[v33-Gate2] 1/4 Running isolated contract checks...", flush=True)
        c_rep = _verify_contracts_isolated(
            zip_extract_dir, args.dataset_dir, templates_store, python_bin=args.python_bin
        )
        print("[v33-Gate2] Contracts:", json.dumps(c_rep), flush=True)

        stress_rep: dict[str, Any] | None = None
        if not args.skip_stress:
            stress_pq = args.dataset_dir / "commit_stub_heavy_stress.parquet"
            print(f"[v33-Gate2] 2/4 Running 10-bag heavy stress E2E ({stress_pq.name})...", flush=True)
            stress_rep = _run_e2e_raw_parquet(
                zip_extract_dir,
                args.dataset_dir,
                templates_store,
                _DATA_ROOT,
                stress_pq,
                args.out_dir,
                python_bin=args.python_bin,
                amp_dtype=args.amp_dtype,
                max_queries=None,
                tag="heavy_stress_10q",
            )
            print(
                f"[v33-Gate2] Heavy stress: passed={stress_rep['passed']} fallbacks={stress_rep['runner_report'].get('n_fallbacks')} "
                f"valid25={stress_rep['validation']['n_valid_25_unique']}/{stress_rep['n_queries']} "
                f"proj_1000q_2xT4={stress_rep['proj_1000q_2xt4_min']}min",
                flush=True,
            )

        raw_rep: dict[str, Any] | None = None
        if not args.skip_raw_e2e:
            max_q = None if int(args.max_test_queries) <= 0 else int(args.max_test_queries)
            print(f"[v33-Gate2] 3/4 Running raw competition test.parquet E2E (max_queries={max_q})...", flush=True)
            raw_rep = _run_e2e_raw_parquet(
                zip_extract_dir,
                args.dataset_dir,
                templates_store,
                _DATA_ROOT,
                args.test_parquet,
                args.out_dir,
                python_bin=args.python_bin,
                amp_dtype=args.amp_dtype,
                max_queries=max_q,
                tag="comp_test_e2e",
            )
            print(
                f"[v33-Gate2] Raw test E2E: passed={raw_rep['passed']} fallbacks={raw_rep['runner_report'].get('n_fallbacks')} "
                f"valid25={raw_rep['validation']['n_valid_25_unique']}/{raw_rep['n_queries']} "
                f"peak_rss={raw_rep['peak_rss_mb']}MB peak_vram={raw_rep['peak_vram_mb']}MB "
                f"proj_1000q_2xT4={raw_rep['proj_1000q_2xt4_min']}min",
                flush=True,
            )

        r4_rep: dict[str, Any] | None = None
        if not args.skip_rule4:
            print("[v33-Gate2] 4/4 Running Rule-4 30q Serve == Eval parity check...", flush=True)
            r4_rep = _run_rule4_parity_30q(
                zip_extract_dir,
                args.dataset_dir,
                templates_store,
                _DATA_ROOT,
                args.eval_bags_dir,
                args.eval_slates_dir,
                args.out_dir,
                python_bin=args.python_bin,
                amp_dtype_name=args.amp_dtype,
                issued_keys=args.issued_keys,
            )
            print(
                f"[v33-Gate2] Rule-4 30q: same_slate_ov25={r4_rep['same_slate_scorer_parity']['mean_top25_overlap']} "
                f"(max_diff={r4_rep['same_slate_scorer_parity']['max_abs_diff_ll_total']}), "
                f"raw_e2e_ov25={r4_rep['raw_e2e_parity']['mean_top25_overlap']} "
                f"by_group={json.dumps(r4_rep['raw_e2e_parity']['by_group'])}",
                flush=True,
            )

    checks = (c_rep, stress_rep, raw_rep, r4_rep)
    requested_passed = all(r["passed"] for r in checks if r is not None)
    complete = all(r is not None for r in checks)
    trained = int(c_rep["ckpt_meta"].get("step") or 0) > 0
    summary = {
        "trained_checkpoint": trained,
        "contracts": c_rep,
        "heavy_stress_10q": stress_rep,
        "comp_test_e2e": raw_rep,
        "rule4_parity_30q": r4_rep,
        "requested_passed": requested_passed,
        "all_passed": trained and requested_passed and complete,
    }
    out_json = args.out_dir / "gate2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[v33-Gate2] Saved summary to {out_json} | all_passed={summary['all_passed']}", flush=True)
    return 0 if requested_passed and (trained or not complete) else 1


if __name__ == "__main__":
    raise SystemExit(main())
