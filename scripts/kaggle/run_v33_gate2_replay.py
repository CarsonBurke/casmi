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
     - Assemble the current policy from raw queries in the worktree. Score its saved
       inputs independently with panel numerics, then replay the serving scorer on those inputs.
     - Run the staged zip from raw queries, with a fresh store and no exported candidates.
       Require identical semantic inputs and >=0.99 top-25 overlap in every stratum, both
       same-slate and raw. Also require the original same-slate and raw thresholds
       for comparisons on the v8-seeded archive. Excludes masked-catalogue C3.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
from casmi.v33.precursor_policy import check_physics, check_precursor_policy  # noqa: E402
from casmi.v33.rule4_trace import fingerprint, mask_digest  # noqa: E402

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


def validate_submission_csv(
    sub_csv: Path, expected_n_bags: int | None = None, *, expected_ids: list[str] | None = None,
) -> dict[str, Any]:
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
    roster_matches = expected_ids is None or [mid for mid, _ in rows] == expected_ids
    passed = (
        roster_matches and exp > 0 and "" not in seen_mids
        and header == ["molecule_id", "smiles"]
        and len(rows) == exp
        and n_valid_25 == exp
        and dup_mids == 0
    )
    return {
        "header": header,
        "roster_matches": roster_matches if expected_ids is not None else None,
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
    scan_selection: str | None = None,
    disable_alt_hyps: bool = False,
    precursor_physics: str | None = None,
) -> dict[str, Any]:
    from kaggle.v33_joint.casmi_v33_joint import verify_release

    frozen = verify_release(
        dataset_dir, templates_store, zip_extract_dir,
        scan_selection=scan_selection, disable_alt_hyps=disable_alt_hyps, precursor_physics=precursor_physics,
    )
    code = f"""
import inspect, json, os, sys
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
from casmi.v33.serve_pipeline import CANONICAL_ADDUCT_VOCAB, build_ctx_feat_24_from_cands, load_joint_v33_checkpoint

ds = Path({str(dataset_dir)!r})
manifest = json.loads((ds / "v33_release_manifest.json").read_text(encoding="utf-8"))
got_sha = (Path(z) / "git_sha.txt").read_text(encoding="utf-8").strip()
assert got_sha == manifest["git_head"], f"git_sha mismatch: {{got_sha}} != {{manifest['git_head']}}"

model, adducts, meta = load_joint_v33_checkpoint(ds / "joint_v33.pt", device="cpu", min_k_total=640)
assert model.joint_cfg.identical_numerics is True
if adducts != CANONICAL_ADDUCT_VOCAB:
    raise ValueError("Forward adduct order differs from the training spectral packer")
if (
    {{k: v for k, v in meta.items() if k != "ckpt_path"}} !=
    {{k: v for k, v in manifest["joint_ckpt_meta"].items() if k != "ckpt_path"}}
):
    raise ValueError("Effective checkpoint metadata differs from the release")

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
    "verified_release": {frozen},
    "passed": bool({frozen} and not leaked and s9_ok and rl.calib is not None
                   and sk.n_spectra == rl.n_spec > 0 and meta["used_ema"]),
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
    precursor_physics: str | None = None,
    mol_store_dir: Path | None = None,
    scan_selection: str | None = None,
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
    if scan_selection is not None:
        args.extend(["--scan-selection", scan_selection])
    if pin_ppm_cal:
        args.append("--pin-ppm-cal")
    check_physics(precursor_physics, disabled=disable_alt_hyps)
    if precursor_physics:
        args.extend(["--precursor-physics", precursor_physics])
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
    scan_selection: str | None = None,
    disable_alt_hyps: bool = False,
    precursor_physics: str | None = None,
) -> dict[str, Any]:
    e2e_dir = out_dir / tag
    e2e_dir.mkdir(parents=True, exist_ok=True)
    sub_csv = e2e_dir / "submission.csv"
    rep_json = e2e_dir / "report.json"
    ids = pl.read_parquet(test_pq, columns=["molecule_id"])["molecule_id"].unique(maintain_order=True)
    expected_ids = [str(mid or "").strip() for mid in ids]
    if max_queries and max_queries > 0:
        expected_ids = expected_ids[:max_queries]
    expected_n = len(expected_ids)

    runner_path = dataset_dir / "run_v33_serve.py"
    # Use the same seeded launcher as Rule 4 and fresh outputs on every invocation.
    attempt = Path(tempfile.mkdtemp(dir=e2e_dir, prefix="attempt_"))
    cli = _v33_cli_args(
        dataset_dir,
        templates_store,
        data_root,
        test_pq,
        attempt / sub_csv.name,
        attempt / rep_json.name,
        workers=2,
        amp_dtype=amp_dtype,
        max_queries=max_queries,
        disable_alt_hyps=disable_alt_hyps, precursor_physics=precursor_physics,
        scan_selection=scan_selection,
        pin_ppm_cal=True,
    )
    wall_s = _run_replay_runner(python_bin, zip_extract_dir, runner_path, cli, attempt / "runner")
    for dst in (sub_csv, rep_json):
        (attempt / dst.name).replace(dst)

    rep = json.loads(rep_json.read_text(encoding="utf-8"))
    check_precursor_policy(disable_alt_hyps, None, rep, precursor_physics=precursor_physics)
    if rep.get("scan_selection") != scan_selection:
        raise ValueError("Raw serving used a different scan policy")
    val = validate_submission_csv(sub_csv, expected_n_bags=expected_n, expected_ids=expected_ids)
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
        and rep["n_queries"] == expected_n and not rep["errors"] and not rep["assembly_only"]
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
        # An original InChI key and its canonical metric key can identify
        # different reference rows. Match the panel's union outside the runner.
        original = eval_meta.get("truth_ik14_by_uid", {}).get(uid)
        keys = []
        for raw_key in (key, original):
            if raw_key is None:
                continue
            value = raw_key.strip()
            for alias in (value, value.upper(), value.upper()[:14]):
                if alias and alias not in keys:
                    keys.append(alias)
        if not keys:
            raise ValueError(f"Missing reference mask keys for {uid}")
        masks[uid] = library.eval_exclusions(
            bag_to_reflib_scans(bag), keys,
            own_rows=own_rows, withhold_structure=not eval_meta["uid_is_c1"][uid],
        ).tolist()
    if masks.keys() != requests:
        raise ValueError("Raw replay dropped a requested query")
    return masks


def _write_raw_test_parquet(
    chosen: list[tuple[str, str]], data_root: Path, out_pq: Path, *, aliases: dict[str, str] | None = None,
) -> None:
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
                    "molecule_id": uid if aliases is None else aliases[uid],
                    "spectrum_id": f"s_{si}" if aliases is None else f"r{len(rows)}",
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


def _run_replay_child(command: list[str], log: Path, *, env: dict[str, str] | None = None) -> float:
    """One model process at a time. Keep large generation logs out of the gate process."""
    start = time.perf_counter()
    with log.open("xb") as stream:
        result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 4000))
            tail = stream.read().decode(errors="replace")
        raise RuntimeError(f"Rule-4 child failed ({result.returncode}), see {log}\n{tail}")
    return time.perf_counter() - start


def _run_replay_runner(
    python_bin: str, src: Path, runner: Path, cli: list[str], work: Path,
) -> float:
    """Fresh process, package root and caches. Supply raw inputs and numeric reference masks only."""
    work.mkdir()
    bootstrap = f"""
import os, random, runpy, sys
import numpy as np
import torch

random.seed({FIXED_SEED})
np.random.seed({FIXED_SEED})
torch.manual_seed({FIXED_SEED})
if torch.cuda.is_available():
    torch.cuda.manual_seed_all({FIXED_SEED})
z = {str(src)!r}
sys.path = [p for p in sys.path if '/src' not in p and '.worktrees' not in p]
sys.path.insert(0, z)
import casmi
if os.path.commonpath([os.path.realpath(casmi.__file__), os.path.realpath(z)]) != os.path.realpath(z):
    raise RuntimeError(f"LEAKED: {{casmi.__file__}}")
sys.argv = [{str(runner)!r}, *{cli!r}]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    env = dict(os.environ, PYTHONPATH=str(src), CASMI_SRC=str(src),
               CASMI_CACHE_ROOT=str(work / "cache"), CASMI_RERUN_FAILSAFE="0", TMPDIR=str(work.resolve()))
    return _run_replay_child([python_bin, "-I", "-c", bootstrap], work / "runner.log", env=env)


def _semantic_parity(
    chosen: list[tuple[str, str]], exported: dict[str, Any], raw: dict[str, Any],
) -> dict[str, Any]:
    expected = {uid for uid, _ in chosen}
    if exported["assembly_only"] is not True or raw["assembly_only"] is not False:
        raise ValueError("Expected independent assembly-only and raw scoring runs")
    for receipt in (exported, raw):
        roster = receipt["roster"]
        if (receipt["version"] != 1 or len(roster) != len(expected) or set(roster) != expected
                or list(receipt["digests"]) != roster
                or any(not isinstance(v, str) or len(v) != 64 or not set(v) <= set("0123456789abcdef")
                       for v in receipt["digests"].values())):
            raise ValueError("Semantic digest query roster mismatch")
    if exported["roster"] != raw["roster"] or exported["provenance"] != raw["provenance"]:
        raise ValueError("Query order, checkpoint, raw data, masks or replay policies differ")
    mismatches = [uid for uid, _ in chosen if exported["digests"][uid] != raw["digests"][uid]]
    return {"mismatches": mismatches, "n_matched": len(expected) - len(mismatches), "passed": not mismatches}


_PACKED = (
    "packed_scans", "raw_mz", "issued_set", "issued_slots", "templates", "static_physics", "static_context",
)
_ASSEMBLY = (
    "query", "reference_rows", "packed_scans", "raw_mz", "base_set", "base_slots", "n_base", "aux_seeds",
    "forward_ll", "seed_scores", "isorefine_seeds", "added_set", "added_slots", "n_added", "routes", *_PACKED[2:],
)
_MODEL = (
    "precision", "fast_kernels", "axis_policy", "effective_context", "effective_static_physics", "ll_fwd",
    "peak_axis", "peak_scan_pmz", "template_axis", "p_pred", "p_occ", "ll_phys", "delta_ctx", "ll_total",
)


def _require_trace(uid, trace, schema):
    if not isinstance(trace, dict) or set(trace) != set(schema):
        raise ValueError(f"{uid}: incomplete Rule 4 stage trace")
    for name, value in trace.items():
        if name in ("n_base", "n_added"):
            valid = type(value) is int and value >= 0
        elif name == "fast_kernels":
            valid = type(value) is bool
        elif name == "precision":
            valid = value in ("none", "torch.bfloat16", "torch.float16")
        else:
            valid = isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")
        if not valid:
            raise ValueError(f"{uid}: invalid Rule 4 stage {name}")


def _stage_parity(chosen, masks, exported, raw, checks, historical, served):
    """Localize the first observable change without ascribing causality to unrecorded history.

    Assembly, masks and execution policies are exact. Byte differences from
    arithmetic (including GPU reductions) are diagnostics. The mandatory
    same-slate and raw top-25 gates in each stratum remain independent.
    """
    arithmetic = {"forward_ll", "seed_scores", "ll_fwd", "peak_axis", "peak_scan_pmz", "template_axis",
                  "p_pred", "p_occ", "ll_phys", "delta_ctx", "ll_total", "ordered_submission"}
    traces = []
    for receipt in (exported, raw):
        trace = receipt.get("trace", {})
        if (list(trace.get("assembly", {})) != receipt["roster"]
                or list(trace.get("model", {})) != ([] if receipt["assembly_only"] else receipt["roster"])):
            raise ValueError("Missing or reordered Rule 4 trace roster")
        traces.append(trace)
    reference, production = traces
    rows = []
    for uid, group in chosen:
        build = reference["assembly"][uid]
        actual = production["assembly"][uid]
        for snapshot in (build, actual):
            _require_trace(uid, snapshot, _ASSEMBLY)
        check = checks[uid]
        panel, fast, live = check["panel_trace"], check["serve_trace"], production["model"][uid]
        history = historical[uid]
        for snapshot in (panel, fast, live, history["panel_trace"], history["serve_trace"]):
            _require_trace(uid, snapshot, _MODEL)
        for snapshot in (check["packed"], historical[uid]["packed"]):
            _require_trace(uid, snapshot, _PACKED)
        issued = check["eval_slots"]
        if (len(issued) != build["n_base"] + build["n_added"]
                or fingerprint(issued) != build["issued_slots"]
                or fingerprint(sorted(set(issued))) != build["issued_set"]):
            raise ValueError(f"{uid}: issued slots differ from the traced export")
        changed = []
        if build["reference_rows"] != mask_digest(masks[uid]):
            changed.append("expected_reference_rows")
        changed.extend(k for k in _ASSEMBLY if build[k] != actual[k])
        changed.extend(f"archive.{k}" for k in _PACKED if build[k] != check["packed"][k])
        if exported["digests"][uid] != raw["digests"][uid]:
            changed.append("semantic_inputs")
        if panel["fast_kernels"] or not fast["fast_kernels"]:
            changed.append("kernel_contract")
        changed.extend(k for k in _MODEL if fast[k] != live[k])
        if check["serve_top25"] != served[uid]:
            same_scores = all(fast[key] == live[key] for key in ("ll_phys", "ll_total"))
            changed.append("ranking_same_scores" if same_scores else "ordered_submission")
        historical_inputs = [k for k in _PACKED if check["packed"][k] != history["packed"][k]]
        # Attribute only observed slot origins. A key with both a base drawing
        # and a generated alias is never counted as newly supplied by Pass 2.
        base = set(issued[:build["n_base"]])
        added = set(issued) - base
        unavailable = set(served[uid]) - set(history["eval_all_mks"])
        rows.append({
            "uid": uid, "group": group, "first_difference": next(iter(changed), None), "differences": changed,
            "blocking_differences": [k for k in changed if k not in arithmetic],
            "panel_vs_fast": [k for k in _MODEL if panel[k] != fast[k]],
            "historical_panel_vs_fast": [
                k for k in _MODEL if history["panel_trace"][k] != history["serve_trace"][k]
            ],
            "historical_input_differences": historical_inputs,
            "historical_unavailable": {
                "base": len(base & unavailable), "added_only": len(added & unavailable),
                "outside_export": len(unavailable - base - added),
            },
        })
    return {"per_query": rows, "passed": all(not row["blocking_differences"] for row in rows)}


def _rr25_bound(reference: list[str], actual: list[str]) -> float:
    """Tight per-query absolute RR@25 change over every possible single truth.

    Top-25 set overlap is invariant to a reversal. This is a label-free bound
    on the ordered predictions only, not an estimate of the leaderboard score.
    """
    def weights(ranking):
        return {key: 1 / rank for rank, key in enumerate(ranking[:25], start=1)}

    left, right = weights(reference), weights(actual)
    return max((abs(left.get(k, 0.0) - right.get(k, 0.0)) for k in left.keys() | right.keys()), default=0.0)


def _ranking_parity(chosen, checks, served) -> tuple[dict[str, Any], dict[str, Any]]:
    if set(checks) != set(served) or set(checks) != {uid for uid, _ in chosen}:
        raise ValueError("Scored queries differ from requested roster")
    same = [checks[u]["same_slate_ov25"] for u, _ in chosen]
    same_top1 = [checks[u]["same_slate_top1"] for u, _ in chosen]
    by_group, same_pass = _parity_by_group(chosen, same, same_top1)
    same_report = {
        "mean_top25_overlap": round(float(np.mean(same)), 4),
        "top1_agreement": round(float(np.mean(same_top1)), 4),
        "max_abs_diff_ll_total": round(max(c["same_slate_max_abs_diff"] for c in checks.values()), 6),
        "by_group": by_group, "passed": same_pass,
    }
    overlap, top1, per_query = [], [], []
    for uid, group in chosen:
        e25, s25 = checks[uid]["eval_top25"], served[uid]
        ov = len(set(e25) & set(s25)) / 25.0
        match = bool(e25 and s25 and e25[0] == s25[0])
        overlap.append(ov)
        top1.append(float(match))
        eligible = set(s25) & set(checks[uid]["eval_all_mks"])
        per_query.append({
            "uid": uid, "group": group, "top25_overlap": round(ov, 4), "top1_match": match,
            "serve_top25_in_eval_slate": len(eligible), "rr25_abs_bound": _rr25_bound(e25, s25),
            "missing_from_eval": len(set(s25) - eligible), "shared_reordered": len(eligible - set(e25)),
        })
    by_group, raw_pass = _parity_by_group(chosen, overlap, top1)
    for group, summary in by_group.items():
        summary["mean_rr25_abs_bound"] = float(np.mean([
            row["rr25_abs_bound"] for row in per_query if row["group"] == group
        ]))
    return same_report, {
        "mean_top25_overlap": round(float(np.mean(overlap)), 4),
        "by_group": by_group, "per_query": per_query, "passed": raw_pass,
    }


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
    scan_selection: str | None = None,
    disable_alt_hyps: bool = False,
    precursor_physics: str | None = None,
) -> dict[str, Any]:
    """Test independent assembly and scoring of unmasked queries, keeping the historical read separate."""
    eval_meta = json.loads((eval_slates_dir / "panel_meta.json").read_text())
    chosen = _select_30_stratified_uids(eval_meta)
    parent = out_dir / "rule4_30q"
    parent.mkdir(parents=True, exist_ok=True)
    p_dir = Path(tempfile.mkdtemp(prefix="replay_", dir=parent)).resolve()
    raw_pq = p_dir / "test.parquet"
    _write_raw_test_parquet(chosen, data_root, raw_pq)
    masks = _reference_exclusions(raw_pq, data_root, dataset_dir, eval_meta, chosen)
    mask_path = p_dir / "reference_exclusions.json"
    mask_path.write_text(json.dumps(masks))

    def runner_args(tag: str) -> list[str]:
        return _v33_cli_args(
            dataset_dir, templates_store, data_root, raw_pq, p_dir / f"{tag}.csv", p_dir / f"{tag}.json",
            workers=2, amp_dtype=amp_dtype_name, pin_ppm_cal=True, disable_alt_hyps=disable_alt_hyps, precursor_physics=precursor_physics,
            scan_selection=scan_selection,
        ) + ["--reference-exclusions", str(mask_path), "--audit-stages"]

    # No joint scoring or ranking in this child. It operates on raw inputs and the real Pass-1 checkpoint.
    export = p_dir / "export"
    _run_replay_runner(
        python_bin, _WT_ROOT / "src", _WT_ROOT / "scripts/kaggle/run_v33_serve.py",
        runner_args("assembly") + ["--export-slates", str(export)], p_dir / "builder",
    )
    assembly = json.loads((p_dir / "assembly.json").read_text())
    if not assembly["assembly_only"] or assembly["output_csv"] is not None or (p_dir / "assembly.csv").exists():
        raise ValueError("Stage-6 export unexpectedly produced a submission")

    def score(tag: str, inputs: list[str]) -> dict[str, Any]:
        dest = p_dir / tag
        command = [
            python_bin, str(_WT_ROOT / "scripts/kaggle/score_v33_slates.py"),
            "--joint-ckpt", str(dataset_dir / "joint_v33.pt"), "--output-dir", str(dest),
            "--amp-dtype", amp_dtype_name, "--check-serving", *inputs,
        ]
        env = dict(os.environ, CASMI_SRC=str(_WT_ROOT / "src"), PYTHONPATH=str(_WT_ROOT / "src"))
        _run_replay_child(command, p_dir / f"{tag}.log", env=env)
        return json.loads((dest / "summary.json").read_text())

    offline = score("offline", ["--export-dir", str(export)])
    receipt_bytes = (export / "receipt.json").read_bytes()
    if offline.get("input_precursor_physics") != precursor_physics:
        raise ValueError("Offline scorer used different precursor physics")
    if offline["receipt_sha256"] != hashlib.sha256(receipt_bytes).hexdigest():
        raise ValueError("Scored receipt differs from export")
    exported = json.loads(receipt_bytes)

    # This fresh packaged runner never receives the export path, scores, historical bags or answer keys.
    raw_digest_path = p_dir / "raw_digests.json"
    serve_wall_s = _run_replay_runner(
        python_bin, zip_extract_dir, dataset_dir / "run_v33_serve.py",
        runner_args("serve") + ["--slate-digests", str(raw_digest_path)], p_dir / "raw",
    )
    serve_rep = json.loads((p_dir / "serve.json").read_text())
    if (assembly.get("scan_selection") != scan_selection or serve_rep.get("scan_selection") != scan_selection
            or exported["provenance"].get("policy", {}).get("scan_selection") != scan_selection):
        raise ValueError("Rule 4 replay differs from the staged scan policy")
    raw_receipt = json.loads(raw_digest_path.read_text())
    semantic = _semantic_parity(chosen, exported, raw_receipt)
    for receipt, report in ((exported, assembly), (raw_receipt, serve_rep)):
        check_precursor_policy(
            disable_alt_hyps, receipt["provenance"].get("policy", {}), report, precursor_physics=precursor_physics
        )
        if receipt.get("precursor_physics") != precursor_physics:
            raise ValueError("Stage-6 receipt has a different precursor physics policy")
    if assembly.get("n_alt_pass1") != serve_rep.get("n_alt_pass1"):
        raise ValueError("Rule 4 alternative precursor counts differ before Pass-1")
    sub_csv = p_dir / "serve.csv"
    valid = validate_submission_csv(sub_csv, expected_n_bags=len(chosen), expected_ids=exported["roster"])
    served: dict[str, list[str]] = {}
    mk_cache: dict[str, str] = {}
    with sub_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            uid = row["molecule_id"].strip()
            if uid in served:
                raise ValueError("Repeated submission query")
            served[uid] = []
            for smi in row["smiles"].split(";"):
                smi = smi.strip()
                if smi not in mk_cache:
                    mk_cache[smi] = (metric_key(smi) or "")[:14]
                served[uid].append(mk_cache[smi])

    same, raw = _ranking_parity(chosen, offline["checks"], served)
    complete = all(
        report["n_queries"] == len(chosen) and not report["errors"]
        and report["n_fallbacks"] == report["n_fp32_fallbacks"] == report["n_deadline_skips"] == 0
        for report in (assembly, serve_rep)
    )
    raw.update(
        serve_wall_s=round(serve_wall_s, 2), serve_report=serve_rep, validation=valid,
        passed=raw["passed"] and valid["passed"] and semantic["passed"] and complete and not serve_rep["assembly_only"],
    )

    # Agreement between two builds of the current policy cannot validate the
    # historical panel. Keep the panel's two original thresholds independently.
    historical_args = ["--historical-bags", str(eval_bags_dir), "--historical-uids", *[u for u, _ in chosen]]
    if issued_keys is not None:
        historical_args += ["--historical-keys", str(issued_keys)]
    historical = score("historical", historical_args)
    legacy_same, legacy_raw = _ranking_parity(chosen, historical["checks"], served)
    stages = _stage_parity(chosen, masks, exported, raw_receipt, offline["checks"], historical["checks"], served)
    current_ok = same["passed"] and raw["passed"] and stages["passed"]
    historical_ok = legacy_same["passed"] and legacy_raw["passed"]
    return {
        "n_queries": len(chosen), "run_dir": str(p_dir), "assembly_report": assembly,
        "semantic_input_parity": semantic, "same_slate_scorer_parity": same, "raw_e2e_parity": raw,
        "stage_parity": stages,
        "historical_same_slate_scorer_parity": legacy_same,
        "historical_raw_parity": legacy_raw,
        "current_policy_passed": current_ok,
        "historical_panel_passed": historical_ok,
        "masked_c3_covered": False,
        "passed": current_ok and historical_ok,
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
    ap.add_argument("--precursor-physics", choices=("observed-ion-v1",))
    ap.add_argument("--disable-alt-hyps", action="store_true", help="Must match the staged release")
    ap.add_argument("--scan-selection", choices=("coverage-v1",), help="Must match the staged release")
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
            zip_extract_dir, args.dataset_dir, templates_store, python_bin=args.python_bin,
            scan_selection=args.scan_selection, disable_alt_hyps=args.disable_alt_hyps, precursor_physics=args.precursor_physics,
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
                scan_selection=args.scan_selection, disable_alt_hyps=args.disable_alt_hyps, precursor_physics=args.precursor_physics,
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
                scan_selection=args.scan_selection, disable_alt_hyps=args.disable_alt_hyps, precursor_physics=args.precursor_physics,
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
                scan_selection=args.scan_selection, disable_alt_hyps=args.disable_alt_hyps, precursor_physics=args.precursor_physics,
            )
            print(
                f"[v33-Gate2] Rule-4 30q: same_slate_ov25={r4_rep['same_slate_scorer_parity']['mean_top25_overlap']} "
                f"(max_diff={r4_rep['same_slate_scorer_parity']['max_abs_diff_ll_total']}), "
                f"raw_e2e_ov25={r4_rep['raw_e2e_parity']['mean_top25_overlap']} "
                f"by_group={json.dumps(r4_rep['raw_e2e_parity']['by_group'])}, "
                f"current_policy_passed={r4_rep['current_policy_passed']}, "
                f"historical_raw_ov25={r4_rep['historical_raw_parity']['mean_top25_overlap']}, "
                f"historical_panel_passed={r4_rep['historical_panel_passed']}",
                flush=True,
            )

    checks = (c_rep, stress_rep, raw_rep, r4_rep)
    requested_passed = all(r["passed"] for r in checks if r is not None)
    complete = all(r is not None for r in checks)
    trained = int(c_rep["ckpt_meta"].get("step") or 0) > 0
    summary = {
        **({"scan_selection": args.scan_selection} if args.scan_selection is not None else {}),
        **({"disable_alt_hyps": True} if args.disable_alt_hyps else {}),
        **({"precursor_physics": args.precursor_physics} if args.precursor_physics else {}),
        "trained_checkpoint": trained,
        "contracts": c_rep,
        "heavy_stress_10q": stress_rep,
        "comp_test_e2e": raw_rep,
        "rule4_parity_30q": r4_rep,
        "requested_passed": requested_passed,
        "all_passed": trained and requested_passed and complete,
        "allow_promotion": False,
    }
    out_json = args.out_dir / "gate2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[v33-Gate2] Saved summary to {out_json} | all_passed={summary['all_passed']}", flush=True)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
