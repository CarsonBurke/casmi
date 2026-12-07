#!/usr/bin/env python3
"""Equal-Evidence Stage-A (`DB + SA_edit + SA_wri`) Scoring with SpecDelta v2 + SpecUni v31 Stage-1.

Builds `data/tmp/issuer_v23_equal_sawri_20261206/export/{w1,h1,np500,sg_right,sg_perm}.parquet`
with 100% finite `sdelta_score` and `su31_{score,ll_fwd,r_cross,s_duel}` coverage across ALL
Stage-A (`DB + SA_edit + SA_wri`) rows on all 5 slates (symmetrically on `sg_right` and
registered `table_perm` `sg_perm`).

Stages:
  1. `prep_sdelta` (CPU via `cpujob`): ensure the 56 missing valid SMILES are in `mol_cache`,
     then prepack 44-dim `SpecDelta v2` features (`x.npy`, `valid.npy`, `meta.parquet`) for
     all 5 Stage-A slates.
  2. `score_sdelta` (GPU via `mlq --priority 2` + `gpuscope --mem 8G --vram 4`): score all 5
     prepacked slates in FP16 with `runs/specworld/specdelta_v2/current/best.pt`.
  3. `score_su31` (GPU via `mlq --priority 2` + `gpuscope --mem 12G --vram 8`): score all 5
     Stage-A slates in FP16 (`cap120k, chunk_k=24`) with `runs/specuni/v31_fullcorpus_stage1/ema_stage2a.pt`
     using zero-copy `GatheredStore(MolStore(mol_cache))`.
  4. `merge` (CPU, also auto-run at end of `score_su31` if `sdelta_scores` exist): join
     `su31_*` and `sdelta_score` on `(qid, ik14)` and fail-closed assert 100.00% finite
     coverage on `DB + SA_edit + SA_wri` across all 5 slates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import RDLogger

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/db").is_dir() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))

from casmi import compile_cache, usage  # noqa: E402
from casmi.analogs_embed import (  # noqa: E402
    load_specembed_checkpoint,
    validate_specembed_index_compatibility,
)
from casmi.e2s.kpack import GatheredStore, PackedSpectra  # noqa: E402
from casmi.molstore import MolStore, mol_cache  # noqa: E402
from casmi.specuni.eval import score_specuni_panel  # noqa: E402
from casmi.specuni.model import SpecUni, SpecUniConfig  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.specdelta import (  # noqa: E402
    N_PAIR_FEATURES_V2,
    build_consensus_from_packed,
    encode_packed_spectra_specembed,
    prepare_sorted_cand_formulas,
    score_candidate_against_analogs_v2,
    wl_atom_hashes,
)
from casmi.specworld.specdelta_model import SpecDeltaNetV2, SpecDeltaV2Config  # noqa: E402
from scripts.specworld.prep_specdelta_v2_data import (  # noqa: E402
    LIB_SE3_DIR,
    SE3_CKPT,
    _bank_analog_pmz,
)
from scripts.specworld.specdelta_phase1_diag import LibraryAnalogBank, _topk_cpu  # noqa: E402
from scripts.specworld.train_eval_specdelta_v2 import score_prepacked_eval_v2  # noqa: E402

RDLogger.DisableLog("rdApp.*")

DATA = _DATA_ROOT / "data"
RUNS = _DATA_ROOT / "runs"
ENRICHED_SLATES_DIR = DATA / "tmp/specmaster_zero_lgbm_issuer_20261205/slates"
CLEAN_SLATES_DIR = DATA / "tmp/v15_mixed_slate_20261205/clean_r2/slates"
DEFAULT_OUT = DATA / "tmp/issuer_v23_equal_sawri_20261206"
SDELTA_V2_CKPT = RUNS / "specworld/specdelta_v2/current/best.pt"
SU31_S1_CKPT = RUNS / "specuni/v31_fullcorpus_stage1/ema_stage2a.pt"

PANELS = ("w1", "h1", "np500", "sg_right", "sg_perm")
SG_PERM_QUERIES_PATH = DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of `path` in 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_specuni_provenance(
    out_dir: Path,
    pfx_tag: str,
    ckpt_path: Path,
    ckpt_sha256: str,
    panels: tuple[str, ...] = PANELS,
) -> Path:
    """Write `<out_dir>/<pfx_tag>_provenance.json` binding checkpoint + per-slate parquet SHA-256s."""
    su_dir = out_dir / f"{pfx_tag}_scores"
    parquet_sha256: dict[str, str] = {}
    for p in panels:
        pq = su_dir / f"{p}.parquet"
        if not pq.is_file():
            raise RuntimeError(f"[provenance] FAIL-CLOSED: missing scored parquet {pq} while writing provenance!")
        parquet_sha256[p] = _sha256_file(pq)
    prov_path = out_dir / f"{pfx_tag}_provenance.json"
    prov = {
        "prefix": f"{pfx_tag}_",
        "specuni_ckpt": str(ckpt_path.resolve()),
        "specuni_ckpt_sha256": ckpt_sha256,
        "parquet_sha256": parquet_sha256,
    }
    prov_path.write_text(json.dumps(prov, indent=2) + "\n")
    return prov_path


def _verify_specuni_ckpt_provenance(
    out_dir: Path,
    pfx_tag: str,
    ckpt_path: Path | None = None,
    panels: tuple[str, ...] = PANELS,
) -> str:
    """Fail-closed check that `<pfx_tag>_provenance.json` exists and matches per-slate parquet SHA-256s
    (and exact checkpoint SHA-256 when `ckpt_path` is provided)."""
    prov_path = out_dir / f"{pfx_tag}_provenance.json"
    if not prov_path.is_file():
        raise RuntimeError(
            f"[provenance] FAIL-CLOSED: missing provenance sidecar {prov_path}; "
            "cannot verify checkpoint and per-slate parquet SHA-256s!"
        )
    prov = json.loads(prov_path.read_text())
    recorded_sha = str(prov.get("specuni_ckpt_sha256", "")).strip()
    if not recorded_sha:
        raise RuntimeError(f"[provenance] FAIL-CLOSED: {prov_path} missing `specuni_ckpt_sha256`!")
    if ckpt_path is not None:
        req_sha = _sha256_file(ckpt_path)
        if req_sha != recorded_sha:
            raise RuntimeError(
                f"[provenance] FAIL-CLOSED: checkpoint SHA-256 mismatch: "
                f"requested {req_sha} ({ckpt_path}) != recorded {recorded_sha} ({prov_path})!"
            )
    recorded_parquets = prov.get("parquet_sha256")
    if not isinstance(recorded_parquets, dict):
        raise RuntimeError(f"[provenance] FAIL-CLOSED: {prov_path} missing `parquet_sha256` map!")
    su_dir = out_dir / f"{pfx_tag}_scores"
    for p in panels:
        rec_p_sha = str(recorded_parquets.get(p, "")).strip()
        if not rec_p_sha:
            raise RuntimeError(f"[provenance] FAIL-CLOSED: {prov_path} missing `parquet_sha256[{p!r}]`!")
        pq = su_dir / f"{p}.parquet"
        if not pq.is_file():
            raise RuntimeError(f"[provenance] FAIL-CLOSED: missing scored parquet {pq}!")
        cur_p_sha = _sha256_file(pq)
        if cur_p_sha != rec_p_sha:
            raise RuntimeError(
                f"[provenance] FAIL-CLOSED: parquet SHA-256 mismatch for {p}: "
                f"actual {cur_p_sha} ({pq}) != recorded {rec_p_sha} ({prov_path})!"
            )
    return recorded_sha


def _write_sdelta_packed_provenance(
    p_dir: Path,
    sg_perm_queries_path: Path = SG_PERM_QUERIES_PATH,
) -> Path:
    """Write `<p_dir>/packed_provenance.json` binding `sg_perm` packed feature files to `table_perm/queries.parquet`."""
    prov = {
        "sg_perm_donor_sha256": _sha256_file(sg_perm_queries_path),
        "x_npy_sha256": _sha256_file(p_dir / "x.npy"),
        "valid_npy_sha256": _sha256_file(p_dir / "valid.npy"),
        "meta_parquet_sha256": _sha256_file(p_dir / "meta.parquet"),
    }
    prov_path = p_dir / "packed_provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2) + "\n")
    return prov_path


def _verify_sdelta_packed_provenance(
    p_dir: Path,
    sg_perm_queries_path: Path = SG_PERM_QUERIES_PATH,
) -> dict:
    """Fail-closed check that `sdelta_packed/sg_perm/packed_provenance.json` matches BOTH current
    `table_perm/queries.parquet` AND the packed feature files on disk."""
    prov_path = p_dir / "packed_provenance.json"
    if not prov_path.is_file():
        raise RuntimeError(
            f"[score_sdelta] FAIL-CLOSED: missing packed provenance sidecar {prov_path}; "
            "cannot certify sg_perm donor provenance!"
        )
    prov = json.loads(prov_path.read_text())
    reg_sha = _sha256_file(sg_perm_queries_path)
    rec_donor = str(prov.get("sg_perm_donor_sha256", "")).strip()
    if rec_donor != reg_sha:
        raise RuntimeError(
            f"[score_sdelta] FAIL-CLOSED: packed_provenance sg_perm_donor_sha256 {rec_donor} != registered {reg_sha}!"
        )
    for key, fname in (
        ("x_npy_sha256", "x.npy"),
        ("valid_npy_sha256", "valid.npy"),
        ("meta_parquet_sha256", "meta.parquet"),
    ):
        rec_sha = str(prov.get(key, "")).strip()
        fpath = p_dir / fname
        if not rec_sha or not fpath.is_file():
            raise RuntimeError(f"[score_sdelta] FAIL-CLOSED: missing {key} or packed file {fpath}!")
        cur_sha = _sha256_file(fpath)
        if cur_sha != rec_sha:
            raise RuntimeError(
                f"[score_sdelta] FAIL-CLOSED: packed file SHA-256 mismatch for {fname}: "
                f"actual {cur_sha} != recorded {rec_sha}!"
            )
    return prov


def _verify_sdelta_sg_perm_provenance(
    sd_dir: Path,
    sg_perm_queries_path: Path = SG_PERM_QUERIES_PATH,
    *,
    min_diff_frac: float = 0.95,
) -> dict:
    """Fail-closed check that `sdelta_scores/sg_perm.parquet` has a verified `sdelta_provenance.json`
    sidecar matching registered `table_perm/queries.parquet` and is NOT a silent substitution of `sg_right`."""
    perm_path = sd_dir / "sg_perm.parquet"
    right_path = sd_dir / "sg_right.parquet"
    if not perm_path.is_file() or not right_path.is_file():
        raise RuntimeError(f"[merge] FAIL-CLOSED: missing sdelta sg_perm/sg_right parquet in {sd_dir}!")

    sidecar_path = sd_dir / "sdelta_provenance.json"
    if not sidecar_path.is_file():
        raise RuntimeError(
            f"[merge] FAIL-CLOSED: missing sdelta provenance sidecar {sidecar_path}; "
            "cannot verify sg_perm donor provenance!"
        )
    sc = json.loads(sidecar_path.read_text())
    sc_q_sha = str(sc.get("sg_perm_donor_sha256", "")).strip()
    sc_p_sha = str(sc.get("sg_perm_parquet_sha256", "")).strip()
    if not sc_q_sha or not sc_p_sha:
        raise RuntimeError(
            f"[merge] FAIL-CLOSED: {sidecar_path} missing required `sg_perm_donor_sha256` or `sg_perm_parquet_sha256`!"
        )
    sc_packed = sc.get("sg_perm_packed_provenance")
    if not isinstance(sc_packed, dict):
        raise RuntimeError(
            f"[merge] FAIL-CLOSED: {sidecar_path} missing required `sg_perm_packed_provenance`!"
        )
    for k in ("sg_perm_donor_sha256", "x_npy_sha256", "valid_npy_sha256", "meta_parquet_sha256"):
        if not str(sc_packed.get(k, "")).strip():
            raise RuntimeError(
                f"[merge] FAIL-CLOSED: {sidecar_path} `sg_perm_packed_provenance` missing required `{k}`!"
            )

    reg_sha = _sha256_file(sg_perm_queries_path)
    perm_sha = _sha256_file(perm_path)
    if sc_q_sha != reg_sha:
        raise RuntimeError(
            f"[merge] FAIL-CLOSED: sdelta sidecar sg_perm_donor_sha256 {sc_q_sha} != registered {reg_sha}!"
        )
    if str(sc_packed["sg_perm_donor_sha256"]).strip() != reg_sha:
        raise RuntimeError(
            f"[merge] FAIL-CLOSED: sdelta sidecar sg_perm_packed_provenance.sg_perm_donor_sha256 "
            f"{sc_packed['sg_perm_donor_sha256']} != registered {reg_sha}!"
        )
    if sc_p_sha != perm_sha:
        raise RuntimeError(
            f"[merge] FAIL-CLOSED: sdelta sidecar sg_perm_parquet_sha256 {sc_p_sha} != actual {perm_sha}!"
        )
    packed_dir = sd_dir.parent / "sdelta_packed" / "sg_perm"
    live_packed = _verify_sdelta_packed_provenance(packed_dir, sg_perm_queries_path)
    for k in ("sg_perm_donor_sha256", "x_npy_sha256", "valid_npy_sha256", "meta_parquet_sha256"):
        if str(sc_packed[k]).strip() != str(live_packed[k]).strip():
            raise RuntimeError(
                f"[merge] FAIL-CLOSED: sdelta sidecar sg_perm_packed_provenance.{k} "
                f"{sc_packed[k]} != packed_provenance.{k} {live_packed[k]}!"
            )

    sd_r = (
        pl.read_parquet(right_path)
        .select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.col("sdelta_score").cast(pl.Float64).alias("r"))
        .unique(["qid", "ik14"], keep="first")
    )
    sd_p = (
        pl.read_parquet(perm_path)
        .select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.col("sdelta_score").cast(pl.Float64).alias("p"))
        .unique(["qid", "ik14"], keep="first")
    )
    joined = sd_r.join(sd_p, on=["qid", "ik14"], how="inner")
    if joined.height == 0:
        raise RuntimeError(f"[merge] FAIL-CLOSED: zero common (qid, ik14) rows between sdelta sg_right and sg_perm in {sd_dir}!")
    diff_frac = float(((joined["r"] - joined["p"]).abs() > 1e-6).mean())
    if diff_frac <= min_diff_frac:
        raise RuntimeError(
            f"[merge] FAIL-CLOSED: sdelta sg_perm differs from sg_right on only {diff_frac:.4f} <= {min_diff_frac:.2f} "
            f"of {joined.height} common rows (possible sg_right substitution)!"
        )
    return {
        "sdelta_scores_dir": str(sd_dir.resolve()),
        "sg_perm_donor_sha256": reg_sha,
        "sg_perm_parquet_sha256": perm_sha,
        "sdelta_perm_vs_right_diff_frac": round(diff_frac, 6),
        "n_common_rows": int(joined.height),
        "sidecar_verified": True,
    }


def _load_stagea_candidates(panel: str) -> pl.DataFrame:
    """Return deduplicated `(qid, ik14, metric_key, smiles, formula, bucket)` for 100% of Stage-A."""
    enr = check_unsealed(ENRICHED_SLATES_DIR)
    src = check_unsealed(CLEAN_SLATES_DIR)

    if panel in ("w1", "h1", "np500"):
        df = pl.read_parquet(enr / f"{panel}_enriched.parquet")
        is_db = pl.col("is_db").fill_null(False)
        is_sa = pl.col("is_stagea").fill_null(False)
        is_wri = pl.col("is_wri_stagea").fill_null(False)
        sub = df.filter(is_db | is_sa).select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("metric_key").cast(pl.String).fill_null(pl.col("ik14").cast(pl.String)),
            pl.col("smiles").cast(pl.String),
            pl.col("formula").cast(pl.String).fill_null(""),
            pl.when(is_db)
            .then(pl.lit("DB"))
            .when(is_wri)
            .then(pl.lit("SA_wri"))
            .otherwise(pl.lit("SA_edit"))
            .alias("bucket"),
        )
        return sub.unique(["qid", "ik14"], keep="first")

    if panel in ("sg_right", "sg_perm"):
        side = "right" if panel == "sg_right" else "perm"
        db = pl.read_parquet(enr / f"sg_{side}_enriched.parquet").select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("metric_key").cast(pl.String).fill_null(pl.col("ik14").cast(pl.String)),
            pl.col("smiles").cast(pl.String),
            pl.lit("").alias("formula"),
            pl.lit("DB").alias("bucket"),
        )
        wri = pl.read_parquet(src / f"sg_wri_{side}.parquet").select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("metric_key").cast(pl.String).fill_null(pl.col("ik14").cast(pl.String)),
            pl.col("smiles").cast(pl.String),
            pl.lit("").alias("formula"),
            pl.lit("SA_wri").alias("bucket"),
        )
        return pl.concat([db, wri], how="vertical").unique(["qid", "ik14"], keep="first")

    raise ValueError(f"Unknown panel: {panel}")


def _load_panel_queries_and_spectra(panel: str) -> tuple[pl.DataFrame, Path]:
    """Return `(qdf[qid, spectra], spectra_dir)` for each of the 5 panels."""
    if panel == "w1":
        w1_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/w1-input")
        bags = pl.read_parquet(w1_in / "bags.parquet").select("bag_id", "spectra")
        b2q = pl.read_parquet(w1_in / "lists_s3.parquet", columns=["bag_id", "qid"]).unique("qid", keep="first")
        qdf = b2q.join(bags, on="bag_id", how="inner").select(pl.col("qid").cast(pl.Int64), pl.col("spectra"))
        return qdf, check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/spectra")

    if panel in ("h1", "np500"):
        p_in = check_unsealed(DATA / f"tmp/iso_rag_20261125/wide-donors/{panel}-k128-input")
        p_ev = check_unsealed(DATA / f"tmp/iso_unified_20261124/eval/{panel}-k128")
        lbl_b = pl.read_parquet(p_ev / "bags.parquet").filter(pl.col("variant") == "primary").select("bag_id")
        b2q = (
            pl.read_parquet(p_ev / "lists_s3.parquet", columns=["bag_id", "qid"])
            .join(lbl_b, on="bag_id", how="inner")
            .unique("qid", keep="first")
        )
        bags = pl.read_parquet(p_in / "bags.parquet").select("bag_id", "spectra")
        qdf = b2q.join(bags, on="bag_id", how="inner").select(pl.col("qid").cast(pl.Int64), pl.col("spectra"))
        return qdf, check_unsealed(p_in / "read-table/spectra")

    if panel == "sg_right":
        tbl = check_unsealed(DATA / "tmp/verifier_20261122/np500/table")
        qdf = pl.read_parquet(tbl / "queries.parquet").select(pl.col("qid").cast(pl.Int64), pl.col("spectra"))
        return qdf, check_unsealed(tbl / "spectra")

    if panel == "sg_perm":
        tbl = check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm")
        qdf = pl.read_parquet(tbl / "queries.parquet").select(pl.col("qid").cast(pl.Int64), pl.col("spectra"))
        return qdf, check_unsealed(tbl / "spectra")

    raise ValueError(f"Unknown panel: {panel}")


def _ensure_stagea_in_mol_cache(mc, n_threads: int, panels: tuple[str, ...] = PANELS) -> int:
    """Add any valid Stage-A SMILES missing from `mol_cache` (expected ~56 SMILES, <1s)."""
    all_smis: set[str] = set()
    for p in panels:
        df = _load_stagea_candidates(p)
        all_smis.update(df["smiles"].drop_nulls().to_list())
    found = mc.found(pl.Series("smiles", list(all_smis), dtype=pl.String))
    have = set(found["smiles"].to_list())
    missing = sorted(all_smis - have)
    if missing:
        print(f"[mol_cache] Computing & adding {len(missing)} missing Stage-A SMILES to mol_cache...", flush=True)
        mc.rows(missing, workers=min(n_threads, 4))
        found2 = mc.found(pl.Series("smiles", missing, dtype=pl.String))
        print(f"[mol_cache] Added {found2.height}/{len(missing)} SMILES.", flush=True)
    return len(missing)


def run_prep_sdelta(out_dir: Path, n_threads: int, top_m: int = 8) -> dict:
    """CPU stage: prepack 44-dim SpecDelta v2 features for 100% of Stage-A across all 5 slates."""
    t0 = time.monotonic()
    mc = mol_cache(DATA / "cache")
    n_added = _ensure_stagea_in_mol_cache(mc, n_threads=n_threads)

    cols = mc.columns()
    mc_status = cols["status"]
    mc_atom_feat = cols["atom_feat"]
    mc_atom_off = cols["atom_off"]
    mc_bonds = cols["bonds"]
    mc_bond_feat = cols["bond_feat"]
    mc_bond_off = cols["bond_off"]
    mc_frag_lo = cols["frag_lo"]
    mc_frag_hi = cols["frag_hi"]
    mc_frag_cuts = cols["frag_cuts"]
    mc_frag_formula = cols["frag_formula"]
    mc_frag_off = cols["frag_off"]
    mc_formula_mass = cols["formula_mass"]
    mc_formula_off = cols["formula_off"]

    validate_specembed_index_compatibility(check_unsealed(LIB_SE3_DIR), se_ckpt_path=check_unsealed(SE3_CKPT))
    se_model, _ = load_specembed_checkpoint(check_unsealed(SE3_CKPT), torch.device("cpu"))
    se_model.eval()
    bank = LibraryAnalogBank(DATA)

    packed_root = out_dir / "sdelta_packed"
    packed_root.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict] = {}

    for panel in PANELS:
        tp = time.monotonic()
        cands = _load_stagea_candidates(panel)
        qdf, spec_dir = _load_panel_queries_and_spectra(panel)
        spectra = PackedSpectra.load(spec_dir)

        uniq_smis = cands["smiles"].drop_nulls().unique().to_list()
        found = mc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
        smi_to_mc: dict[str, int] = dict(zip(found["smiles"].to_list(), found["row"].to_list(), strict=True))

        q_scans_map: dict[int, list[int]] = {
            int(q): [int(s) for s in (sp or ())]
            for q, sp in qdf.select("qid", "spectra").iter_rows()
            if sp
        }

        cand_groups: dict[int, tuple[list[int], list[str], list[str], list[str], list[str]]] = {}
        for (qv,), grp in cands.group_by("qid", maintain_order=False):
            qid = int(qv)
            if qid not in q_scans_map:
                raise RuntimeError(f"[{panel}] qid={qid} missing from query spectra map!")
            mrows = [smi_to_mc.get(str(s or ""), -1) for s in grp["smiles"].to_list()]
            iks = [str(x) for x in grp["ik14"].to_list()]
            mkeys = [str(x)[:14] for x in grp["metric_key"].to_list()]
            forms = [str(x or "") for x in grp["formula"].to_list()]
            bucks = [str(x) for x in grp["bucket"].to_list()]
            cand_groups[qid] = (mrows, iks, mkeys, forms, bucks)

        active_qids = sorted(cand_groups.keys())
        scan_lists = [q_scans_map[q] for q in active_qids]

        z_q_t, q_is_neg = encode_packed_spectra_specembed(
            se_model, scan_lists, spectra, torch.device("cpu"), batch_size=2048, use_fp16=False
        )
        top_v, top_i = _topk_cpu(z_q_t.numpy(), bank.emb, bank.blocked, top_n=max(24, top_m * 3))

        q_analogs: list[list[tuple[int, float, str]]] = []
        uniq_analogs: set[tuple[int, bool]] = set()
        for qi in range(len(active_qids)):
            is_neg = bool(q_is_neg[qi])
            sel_a: list[tuple[int, float, str]] = []
            seen_k: set[str] = set()
            for j in range(top_i.shape[1]):
                li = int(top_i[qi, j])
                sim = float(top_v[qi, j])
                if sim < -1e5:
                    continue
                ak = bank.keys[li]
                if ak in seen_k:
                    continue
                r_pol = int(bank.neg_row[li] if is_neg else bank.pos_row[li])
                if r_pol < 0:
                    continue
                seen_k.add(ak)
                sel_a.append((li, sim, ak))
                uniq_analogs.add((li, is_neg))
                if len(sel_a) >= top_m:
                    break
            q_analogs.append(sel_a)

        for li, is_neg in uniq_analogs:
            bank.get_wl(li)
            bank.get_peaks(li, is_neg)

        total_rows = sum(len(cand_groups[q][0]) for q in active_qids)
        p_dir = packed_root / panel
        p_dir.mkdir(parents=True, exist_ok=True)
        x_all = np.lib.format.open_memmap(
            p_dir / "x.npy", mode="w+", dtype=np.float16, shape=(total_rows, top_m, N_PAIR_FEATURES_V2)
        )
        v_all = np.lib.format.open_memmap(p_dir / "valid.npy", mode="w+", dtype=np.bool_, shape=(total_rows, top_m))
        x_all[:] = 0
        v_all[:] = False

        q_offsets = np.zeros(len(active_qids) + 1, dtype=np.int64)
        for qi, qid in enumerate(active_qids):
            q_offsets[qi + 1] = q_offsets[qi] + len(cand_groups[qid][0])

        meta_bid = np.empty(total_rows, dtype=np.int64)
        meta_qid = np.empty(total_rows, dtype=np.int64)
        meta_ik: list[str] = [""] * total_rows
        meta_form: list[str] = [""] * total_rows
        meta_buck: list[str] = [""] * total_rows

        def _work(
            qi: int,
            *,
            _active_qids=active_qids,
            _cand_groups=cand_groups,
            _spectra=spectra,
            _scan_lists=scan_lists,
            _q_is_neg=q_is_neg,
            _q_analogs=q_analogs,
            _q_offsets=q_offsets,
            _meta_bid=meta_bid,
            _meta_qid=meta_qid,
            _meta_ik=meta_ik,
            _meta_form=meta_form,
            _meta_buck=meta_buck,
            _x_all=x_all,
            _v_all=v_all,
        ) -> None:
            qid = _active_qids[qi]
            mrows, iks, mkeys, forms, bucks = _cand_groups[qid]
            mz_q, w_q, pmz_q, c_mass, _ = build_consensus_from_packed(_spectra, _scan_lists[qi], max_peaks=64)
            is_neg = bool(_q_is_neg[qi])
            analogs = _q_analogs[qi]
            m_cnt = len(analogs)

            ana_sim = np.zeros(m_cnt, dtype=np.float32)
            ana_mass = np.zeros(m_cnt, dtype=np.float64)
            ana_pmz = np.zeros(m_cnt, dtype=np.float64)
            ana_keys: list[str] = []
            p_mzs, p_ws, a_hs = [], [], []
            p_off = np.zeros(m_cnt + 1, dtype=np.int32)
            a_off = np.zeros(m_cnt + 1, dtype=np.int32)
            for m, (li, sim, ak) in enumerate(analogs):
                ana_sim[m] = np.float32(sim)
                ana_keys.append(ak)
                wl = bank.get_wl(li)
                pmz_a_arr, pw_a = bank.get_peaks(li, is_neg)
                ana_pmz[m] = _bank_analog_pmz(bank, li, is_neg)
                if wl is not None:
                    h_a, mass_a = wl
                    ana_mass[m] = mass_a
                    a_hs.append(h_a)
                    a_off[m + 1] = a_off[m] + h_a.shape[0]
                else:
                    ana_mass[m] = bank.masses[li]
                    a_off[m + 1] = a_off[m]
                p_mzs.append(pmz_a_arr)
                p_ws.append(pw_a)
                p_off[m + 1] = p_off[m] + pmz_a_arr.shape[0]

            ana_mz_cat = np.concatenate(p_mzs) if (p_mzs and p_off[-1] > 0) else np.empty(0, dtype=np.float64)
            ana_w_cat = np.concatenate(p_ws) if (p_ws and p_off[-1] > 0) else np.empty(0, dtype=np.float32)
            ana_h_cat = np.concatenate(a_hs, axis=0) if (a_hs and a_off[-1] > 0) else np.empty((0, 4), dtype=np.uint64)

            o0 = int(_q_offsets[qi])
            for ci in range(len(mrows)):
                idx = o0 + ci
                _meta_bid[idx] = qid
                _meta_qid[idx] = qid
                _meta_ik[idx] = iks[ci]
                _meta_form[idx] = forms[ci]
                _meta_buck[idx] = bucks[ci]
                mr = mrows[ci]
                ckey = mkeys[ci]
                if mr < 0 or mr >= len(mc_status) or mc_status[mr] == 2 or m_cnt == 0:
                    continue
                ana_valid = np.array([0 if ana_keys[m] == ckey else 1 for m in range(m_cnt)], dtype=np.uint8)
                a0, a1 = int(mc_atom_off[mr]), int(mc_atom_off[mr + 1])
                b0, b1 = int(mc_bond_off[mr]), int(mc_bond_off[mr + 1])
                f0, f1 = int(mc_frag_off[mr]), int(mc_frag_off[mr + 1])
                u0, u1 = int(mc_formula_off[mr]), int(mc_formula_off[mr + 1])
                f_form, f_mass, cand_mass = prepare_sorted_cand_formulas(
                    mc_frag_formula[f0:f1], mc_formula_mass[u0:u1]
                )
                if f_mass.shape[0] == 0:
                    continue
                hashes_c = wl_atom_hashes(mc_atom_feat[a0:a1], mc_bonds[b0:b1], mc_bond_feat[b0:b1])
                feats = score_candidate_against_analogs_v2(
                    mz_q,
                    w_q,
                    pmz_q,
                    c_mass,
                    cand_mass,
                    hashes_c,
                    mc_frag_lo[f0:f1],
                    mc_frag_hi[f0:f1],
                    mc_frag_cuts[f0:f1],
                    f_form,
                    f_mass,
                    ana_valid,
                    ana_sim,
                    ana_mass,
                    ana_pmz,
                    ana_mz_cat,
                    ana_w_cat,
                    p_off,
                    ana_h_cat,
                    a_off,
                    False,
                    0,
                )
                _x_all[idx, :m_cnt] = feats.astype(np.float16)
                _v_all[idx, :m_cnt] = ana_valid.astype(np.bool_)

        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(_work, range(len(active_qids))))

        x_all.flush()
        v_all.flush()
        pl.DataFrame(
            {
                "bag_id": meta_bid,
                "qid": meta_qid,
                "ik14": meta_ik,
                "formula": meta_form,
                "bucket": meta_buck,
                "is_true": np.zeros(total_rows, dtype=np.bool_),
            }
        ).write_parquet(p_dir / "meta.parquet")
        if panel == "sg_perm":
            _write_sdelta_packed_provenance(p_dir, check_unsealed(SG_PERM_QUERIES_PATH))
        wall_p = round(time.monotonic() - tp, 2)
        stats[panel] = {"n_qids": len(active_qids), "n_rows": total_rows, "wall_s": wall_p}
        print(f"[prep_sdelta] {panel}: qids={len(active_qids)}, rows={total_rows:,}, wall={wall_p:.2f}s", flush=True)

    rep = {"n_added_mol_cache": n_added, "panels": stats, "total_wall_s": round(time.monotonic() - t0, 2)}
    (out_dir / "prep_sdelta_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    return rep


def run_score_sdelta(out_dir: Path, ckpt_path: Path = SDELTA_V2_CKPT) -> dict:
    """GPU stage: score all 5 prepacked Stage-A slates in FP16 with SpecDelta v2 (~0.6 GiB VRAM)."""
    t0 = time.monotonic()
    sg_perm_packed_prov = _verify_sdelta_packed_provenance(
        out_dir / "sdelta_packed" / "sg_perm",
        check_unsealed(SG_PERM_QUERIES_PATH),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(check_unsealed(ckpt_path), map_location="cpu", weights_only=False)
    cfg = SpecDeltaV2Config(**ck["config"])
    model = SpecDeltaNetV2(cfg).to(device).eval()
    model.load_state_dict(ck["model"])

    sd_out = out_dir / "sdelta_scores"
    sd_out.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict] = {}

    for panel in PANELS:
        p_dir = out_dir / "sdelta_packed" / panel
        df, st = score_prepacked_eval_v2(model, p_dir, device)
        assert st["n_nan"] == 0, f"[score_sdelta] {panel} had {st['n_nan']} non-finite scores!"
        df.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("sdelta_score").cast(pl.Float32),
        ).write_parquet(sd_out / f"{panel}.parquet")
        stats[panel] = st
        print(f"[score_sdelta] {panel}: {json.dumps(st)}", flush=True)

    rep = {"ckpt": str(ckpt_path.resolve()), "panels": stats, "total_wall_s": round(time.monotonic() - t0, 2)}
    (out_dir / "score_sdelta_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    sdelta_prov = {
        "ckpt": str(ckpt_path.resolve()),
        "ckpt_sha256": _sha256_file(ckpt_path),
        "sg_perm_donor_sha256": sg_perm_packed_prov["sg_perm_donor_sha256"],
        "sg_perm_packed_provenance": sg_perm_packed_prov,
        "sg_perm_parquet_sha256": _sha256_file(sd_out / "sg_perm.parquet"),
        "sg_right_parquet_sha256": _sha256_file(sd_out / "sg_right.parquet"),
    }
    (sd_out / "sdelta_provenance.json").write_text(json.dumps(sdelta_prov, indent=2) + "\n")
    return rep


def _split_heavy_by_frags_store(
    cdf: pl.DataFrame,
    frag_off: np.ndarray,
    max_frags_per_unit: int = 120_000,
) -> tuple[pl.DataFrame, list[pl.DataFrame]]:
    """Split queries whose total candidate fragments exceed `max_frags_per_unit` into chunks."""
    rows_np = cdf["row"].to_numpy().astype(np.int64)
    n_frags = (frag_off[rows_np + 1] - frag_off[rows_np]).astype(np.int64)
    df_f = cdf.with_columns(pl.Series("_nf", n_frags))
    q_totals = df_f.group_by("qid").agg(pl.col("_nf").sum().alias("_q_nf"))
    heavy_qids = set(q_totals.filter(pl.col("_q_nf") > max_frags_per_unit)["qid"].to_list())
    if not heavy_qids:
        return cdf, []
    norm_df = cdf.filter(~pl.col("qid").is_in(list(heavy_qids)))
    heavy_chunks: list[pl.DataFrame] = []
    for qid in sorted(heavy_qids):
        sub = df_f.filter(pl.col("qid") == qid)
        nfs = sub["_nf"].to_list()
        cur_idx: list[int] = []
        cur_sum = 0
        for i, nf in enumerate(nfs):
            if cur_idx and cur_sum + nf > max_frags_per_unit:
                heavy_chunks.append(sub[cur_idx].drop("_nf"))
                cur_idx = []
                cur_sum = 0
            cur_idx.append(i)
            cur_sum += nf
        if cur_idx:
            heavy_chunks.append(sub[cur_idx].drop("_nf"))
    return norm_df, heavy_chunks


def run_score_su31(
    out_dir: Path,
    ckpt_path: Path = SU31_S1_CKPT,
    *,
    prefix: str = "su31_",
    chunk_k: int = 24,
    max_frags_per_unit: int = 120_000,
    batch_queries: int = 2,
) -> dict:
    """GPU stage: score all 5 Stage-A slates in FP16 (`cap120k, chunk_k=24`) with SpecUni."""
    t0 = time.monotonic()
    pfx = prefix if prefix.endswith("_") else f"{prefix}_"
    pfx_tag = pfx.rstrip("_")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(check_unsealed(ckpt_path), map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    dmode = str(getattr(cfg, "denoise_mode", "ABC"))

    mc = mol_cache(DATA / "cache")
    ms = MolStore(mc)
    su_out = out_dir / f"{pfx_tag}_scores"
    su_out.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict] = {}

    for panel in PANELS:
        tp = time.monotonic()
        cands = _load_stagea_candidates(panel)
        qdf, spec_dir = _load_panel_queries_and_spectra(panel)

        uniq_smis = cands["smiles"].drop_nulls().unique().to_list()
        found = mc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
        if found.height != len(uniq_smis):
            raise RuntimeError(f"[{panel}] {len(uniq_smis) - found.height} SMILES missing from mol_cache! Run prep_sdelta first.")
        uniq_mc = np.sort(found["row"].unique().to_numpy().astype(np.int64))
        mc_to_local = {int(r): i for i, r in enumerate(uniq_mc)}
        found_loc = found.with_columns(
            pl.col("row").cast(pl.Int64).replace_strict(mc_to_local).alias("local_row")
        )
        cdf = (
            cands.select("qid", "ik14", "smiles")
            .join(found_loc.select("smiles", pl.col("local_row").alias("row")), on="smiles", how="inner")
            .with_columns(pl.lit(False).alias("is_true"))
        )
        assert cdf.height == cands.height, f"[{panel}] cdf row mismatch: {cdf.height} != {cands.height}"

        gs = GatheredStore(ms, uniq_mc)
        norm_df, heavy_chunks = _split_heavy_by_frags_store(cdf, gs.frag_off, max_frags_per_unit=max_frags_per_unit)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        ov: dict[str, int] = {}
        parts: list[pl.DataFrame] = []
        if not norm_df.is_empty():
            parts.append(
                score_specuni_panel(
                    model,
                    qdf,
                    norm_df,
                    spec_dir,
                    spec_dir,  # unused because store=gs is passed
                    device,
                    id_col="qid",
                    batch_queries=batch_queries,
                    chunk_k=chunk_k,
                    denoise_mode=dmode,
                    store=gs,
                    overflow_stats=ov,
                )
            )
        for ch in heavy_chunks:
            parts.append(
                score_specuni_panel(
                    model,
                    qdf,
                    ch,
                    spec_dir,
                    spec_dir,
                    device,
                    id_col="qid",
                    batch_queries=1,
                    chunk_k=chunk_k,
                    denoise_mode=dmode,
                    store=gs,
                    overflow_stats=ov,
                )
            )
        scored = pl.concat(parts, how="vertical_relaxed") if len(parts) > 1 else parts[0]
        heavy_qids: list[int] = []
        if heavy_chunks:
            heavy_qids = sorted(set(int(q) for ch in heavy_chunks for q in ch["qid"].unique().to_list()))
            scored = _apply_intact_top32_duel(
                model,
                scored,
                cdf,
                qdf,
                spec_dir,
                gs,
                device,
                heavy_qids=heavy_qids,
                dmode=dmode,
                top_k=32,
                overflow_stats=ov,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_p = round(time.monotonic() - tp, 2)
        peak_alloc = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
        peak_res = round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3) if device.type == "cuda" else 0.0

        c_score = f"{pfx}score"
        c_fwd = f"{pfx}ll_fwd"
        c_cross = f"{pfx}r_cross"
        c_duel = f"{pfx}s_duel"
        out_df = scored.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("specuni_score").cast(pl.Float64).alias(c_score),
            pl.col("specuni_ll_fwd").cast(pl.Float64).alias(c_fwd),
            pl.col("specuni_r_cross").cast(pl.Float64).alias(c_cross),
            pl.col("specuni_s_duel").cast(pl.Float64).alias(c_duel),
        )
        n_bad = sum(
            int(out_df.select((~pl.col(c).is_finite()).sum()).item())
            for c in (c_score, c_fwd, c_cross)
        )
        assert n_bad == 0, f"[score_{pfx_tag}] {panel} had {n_bad} non-finite core values!"
        assert out_df.height == cands.height, f"[score_{pfx_tag}] {panel} row count mismatch: {out_df.height} != {cands.height}"
        n_duel_nan = int(out_df.select((~pl.col(c_duel).is_finite()).sum()).item())
        out_df.write_parquet(su_out / f"{panel}.parquet")

        stats[panel] = {
            "n_qids": int(cands["qid"].n_unique()),
            "n_rows": int(out_df.height),
            "n_heavy_qids": len(heavy_qids),
            "n_heavy_chunks": len(heavy_chunks),
            "n_non_finalist_duel_nan": n_duel_nan,
            "wall_s": wall_p,
            "ms_per_q": round(1000.0 * wall_p / max(1, int(cands["qid"].n_unique())), 1),
            "peak_alloc_gib": peak_alloc,
            "peak_reserved_gib": peak_res,
            "overflow_stats": ov,
        }
        print(f"[score_{pfx_tag}] {panel}: {json.dumps(stats[panel])}", flush=True)
        del gs, scored, out_df

    ckpt_sha256 = _sha256_file(check_unsealed(ckpt_path))
    rep = {
        "ckpt": str(ckpt_path.resolve()),
        "specuni_ckpt_sha256": ckpt_sha256,
        "prefix": pfx,
        "panels": stats,
        "total_wall_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / f"score_{pfx_tag}_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    _write_specuni_provenance(out_dir, pfx_tag, ckpt_path, ckpt_sha256)
    return rep


def _compute_score_no_duel(
    df: pl.DataFrame,
    *,
    beta_duel: float = 1.0,
    beta_duel_by_qid: dict[int, float] | None = None,
) -> pl.Series:
    """Recover exact chunk-independent non-duel score `specuni_score - beta_duel[regime] * specuni_s_duel`."""
    if beta_duel_by_qid is not None and "qid" in df.columns:
        bd_expr = (
            pl.col("qid")
            .cast(pl.Int64)
            .replace_strict(beta_duel_by_qid, default=float(beta_duel), return_dtype=pl.Float64)
        )
    else:
        bd_expr = pl.lit(float(beta_duel))
    return (
        df.select(
            (
                pl.col("specuni_score").cast(pl.Float64)
                - bd_expr * pl.col("specuni_s_duel").cast(pl.Float64)
            ).alias("_no_duel")
        )["_no_duel"]
    )


def _compute_heavy_qid_beta_duel(
    model: SpecUni,
    qdf: pl.DataFrame,
    spec_dir: Path,
    hq_set: set[int],
    *,
    scored_df: pl.DataFrame | None = None,
    dmode: str = "none",
    s_max: int | None = None,
) -> tuple[float, dict[int, float] | None]:
    """Return `(default_beta_duel, optional_per_qid_beta_duel)` supporting both scalar and 4-regime `beta_regime`.

    Prefers the exact `specuni_regime_id` emitted by `score_specuni_panel` (computed from the exact
    post-denoise, capped-`s_max` kept scans packed into `SpecUni.forward`), falling back to
    `denoise_packed_spectra` + `select_diverse_scans` when `specuni_regime_id` is absent.
    """
    beta_duel = float(model.beta_duel.detach().cpu().item()) if hasattr(model, "beta_duel") else 1.0
    beta_regime = getattr(model, "beta_regime", None)
    if beta_regime is None:
        return beta_duel, None
    bd_vec = torch.nn.functional.softplus(beta_regime.beta_duel_raw).detach().cpu().numpy().astype(np.float64)
    if scored_df is not None and "specuni_regime_id" in scored_df.columns and "qid" in scored_df.columns:
        sub = (
            scored_df.filter(pl.col("qid").is_in(list(hq_set)))
            .group_by("qid")
            .agg(pl.col("specuni_regime_id").first().alias("_rid"))
        )
        by_qid: dict[int, float] = {
            int(row["qid"]): float(bd_vec[max(0, min(3, int(row["_rid"])))])
            for row in sub.iter_rows(named=True)
            if row["_rid"] is not None
        }
        return beta_duel, by_qid

    from casmi.specuni.denoise import DenoiseConfig, denoise_packed_spectra
    from casmi.specuni.eval import select_diverse_scans

    sp_raw = PackedSpectra.load(spec_dir)
    sp_den, _, _ = denoise_packed_spectra(sp_raw, DenoiseConfig.from_mode(str(dmode)))
    ce_all = np.asarray(sp_den.ce, dtype=np.float32)
    eff_s_max = int(s_max) if s_max is not None else int(getattr(getattr(model, "cfg", None), "s_max", 12))
    q_sub = qdf.filter(pl.col("qid").is_in(list(hq_set))).select("qid", "spectra")
    by_qid = {}
    for row in q_sub.iter_rows(named=True):
        sids = select_diverse_scans(list(row["spectra"]), sp_den, eff_s_max)
        is_multi = len(sids) > 1
        has_ce = bool(np.any(np.isfinite(ce_all[sids]) & (ce_all[sids] > 0.0))) if sids else False
        rid = (0 if has_ce else 2) + (0 if is_multi else 1)
        by_qid[int(row["qid"])] = float(bd_vec[rid])
    return beta_duel, by_qid


def _apply_intact_top32_duel(
    model: SpecUni,
    scored_df: pl.DataFrame,
    cdf: pl.DataFrame,
    qdf: pl.DataFrame,
    spec_dir: Path,
    gs: GatheredStore,
    device: torch.device,
    *,
    heavy_qids: list[int],
    dmode: str = "ABC",
    top_k: int = 32,
    overflow_stats: dict[str, int] | None = None,
) -> pl.DataFrame:
    """Replace chunk-dependent `s_duel` on `heavy_qids` with a single intact Top-`top_k` finalist duel pass.

    Selects Top-`top_k` candidates per heavy query strictly by exact chunk-independent
    `(specuni_score - beta_duel[regime] * specuni_s_duel)` (deterministic tie-break by `ik14` ascending),
    runs ONE intact forward pass per heavy query (`<= 32` candidates, zero chunk splitting!), and sets
    non-finalists outside Top-`top_k` to `specuni_s_duel = NaN` and `specuni_score = score_no_duel`
    so ZERO rows ever carry chunk-dependent duel scores.
    """
    if not heavy_qids:
        return scored_df
    hq_set = set(int(q) for q in heavy_qids)
    unsplit = scored_df.filter(~pl.col("qid").is_in(list(hq_set)))
    heavy_base = scored_df.filter(pl.col("qid").is_in(list(hq_set)))

    # Select deterministic Top-32 finalists strictly by exact chunk-independent non-duel model score:
    # `score_no_duel = specuni_score - beta_duel[regime] * specuni_s_duel`
    # (exact match to `SpecUni.combine_scores(..., s_duel=0, regime_id=r)` -> ZERO scale jump at Top-32 cutoff!).
    beta_duel, beta_duel_by_qid = _compute_heavy_qid_beta_duel(
        model, qdf, spec_dir, hq_set, scored_df=heavy_base, dmode=dmode
    )
    ranked = (
        heavy_base.with_columns(
            _compute_score_no_duel(heavy_base, beta_duel=beta_duel, beta_duel_by_qid=beta_duel_by_qid).alias("_no_duel")
        )
        .sort(["qid", "_no_duel", "ik14"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("_rk"))
    )
    fin_keys = ranked.filter(pl.col("_rk") <= top_k).select("qid", "ik14")
    non_fin = (
        ranked.filter(pl.col("_rk") > top_k)
        .with_columns(
            pl.col("_no_duel").alias("specuni_score"),
            pl.lit(float("nan")).cast(pl.Float64).alias("specuni_s_duel"),
        )
        .drop("_no_duel", "_rk")
    )

    fin_cdf = cdf.join(fin_keys, on=["qid", "ik14"], how="inner")
    fin_qdf = qdf.filter(pl.col("qid").is_in(list(hq_set)))
    fin_scored = score_specuni_panel(
        model,
        fin_qdf,
        fin_cdf,
        spec_dir,
        spec_dir,
        device,
        id_col="qid",
        batch_queries=4,
        chunk_k=top_k,
        denoise_mode=dmode,
        store=gs,
        overflow_stats=overflow_stats,
    )
    # Align columns cleanly with unsplit / non_fin
    common_cols = [c for c in scored_df.columns if c in fin_scored.columns]
    return pl.concat(
        [unsplit.select(common_cols), fin_scored.select(common_cols), non_fin.select(common_cols)],
        how="vertical_relaxed",
    )


def run_rescore_heavy_duel(
    out_dir: Path,
    ckpt_path: Path = SU31_S1_CKPT,
    *,
    prefix: str = "su31_",
    max_frags_per_unit: int = 120_000,
    top_k: int = 32,
) -> dict:
    """Fast GPU pass: replace chunk-dependent `s_duel` on the 890 split heavy queries
    with a single intact Top-32 finalist duel pass, leaving unsplit queries 0.0 ULP untouched."""
    t0 = time.monotonic()
    pfx = prefix if prefix.endswith("_") else f"{prefix}_"
    pfx_tag = pfx.rstrip("_")
    ckpt_sha256 = _verify_specuni_ckpt_provenance(out_dir, pfx_tag, check_unsealed(ckpt_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(check_unsealed(ckpt_path), map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    dmode = str(getattr(cfg, "denoise_mode", "ABC"))

    mc = mol_cache(DATA / "cache")
    ms = MolStore(mc)
    su_dir = out_dir / f"{pfx_tag}_scores"
    stats: dict[str, dict] = {}

    c_score = f"{pfx}score"
    c_fwd = f"{pfx}ll_fwd"
    c_cross = f"{pfx}r_cross"
    c_duel = f"{pfx}s_duel"

    for panel in PANELS:
        tp = time.monotonic()
        cands = _load_stagea_candidates(panel)
        qdf, spec_dir = _load_panel_queries_and_spectra(panel)
        prev = pl.read_parquet(su_dir / f"{panel}.parquet").rename(
            {
                c_score: "specuni_score",
                c_fwd: "specuni_ll_fwd",
                c_cross: "specuni_r_cross",
                c_duel: "specuni_s_duel",
            }
        )

        uniq_smis = cands["smiles"].drop_nulls().unique().to_list()
        found = mc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
        uniq_mc = np.sort(found["row"].unique().to_numpy().astype(np.int64))
        mc_to_local = {int(r): i for i, r in enumerate(uniq_mc)}
        found_loc = found.with_columns(
            pl.col("row").cast(pl.Int64).replace_strict(mc_to_local).alias("local_row")
        )
        cdf = (
            cands.select("qid", "ik14", "smiles")
            .join(found_loc.select("smiles", pl.col("local_row").alias("row")), on="smiles", how="inner")
            .with_columns(pl.lit(False).alias("is_true"))
        )
        gs = GatheredStore(ms, uniq_mc)
        norm_df, heavy_chunks = _split_heavy_by_frags_store(cdf, gs.frag_off, max_frags_per_unit=max_frags_per_unit)
        heavy_qids = sorted(set(int(q) for ch in heavy_chunks for q in ch["qid"].unique().to_list()))

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        ov: dict[str, int] = {}
        # Re-score the split heavy chunks directly to recover exact `score_no_duel = specuni_score - specuni_s_duel`
        # (including `beta_fwd`, `beta_ion * ll_ion`, `r_cross`, and `s_bilat`) on every heavy-query row!
        hq_set = set(heavy_qids)
        unsplit_prev = prev.filter(~pl.col("qid").is_in(list(hq_set)))
        chunk_parts: list[pl.DataFrame] = []
        for ch in heavy_chunks:
            chunk_parts.append(
                score_specuni_panel(
                    model,
                    qdf,
                    ch,
                    spec_dir,
                    spec_dir,
                    device,
                    id_col="qid",
                    batch_queries=1,
                    chunk_k=24,
                    denoise_mode=dmode,
                    store=gs,
                    overflow_stats=ov,
                )
            )
        common_cols = [c for c in prev.columns if c in chunk_parts[0].columns] if chunk_parts else prev.columns
        heavy_chunked = pl.concat([p.select(common_cols) for p in chunk_parts], how="vertical_relaxed") if chunk_parts else prev.head(0)
        combined_in = pl.concat([unsplit_prev.select(common_cols), heavy_chunked], how="vertical_relaxed")
        updated = _apply_intact_top32_duel(
            model,
            combined_in,
            cdf,
            qdf,
            spec_dir,
            gs,
            device,
            heavy_qids=heavy_qids,
            dmode=dmode,
            top_k=top_k,
            overflow_stats=ov,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_p = round(time.monotonic() - tp, 2)
        peak_alloc = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0

        out_df = updated.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("specuni_score").cast(pl.Float64).alias(c_score),
            pl.col("specuni_ll_fwd").cast(pl.Float64).alias(c_fwd),
            pl.col("specuni_r_cross").cast(pl.Float64).alias(c_cross),
            pl.col("specuni_s_duel").cast(pl.Float64).alias(c_duel),
        )
        assert out_df.height == cands.height, f"[rescore_heavy_duel] {panel} height mismatch!"
        n_bad_core = sum(
            int(out_df.select((~pl.col(c).is_finite()).sum()).item())
            for c in (c_score, c_fwd, c_cross)
        )
        assert n_bad_core == 0, f"[rescore_heavy_duel] {panel} had {n_bad_core} non-finite core scores!"
        n_duel_nan = int(out_df.select((~pl.col(c_duel).is_finite()).sum()).item())
        out_df.write_parquet(su_dir / f"{panel}.parquet")
        stats[panel] = {
            "n_heavy_qids": len(heavy_qids),
            "n_rows": int(out_df.height),
            "n_non_finalist_duel_nan": n_duel_nan,
            "wall_s": wall_p,
            "peak_alloc_gib": peak_alloc,
            "overflow_stats": ov,
        }
        print(f"[rescore_heavy_duel] {panel}: {json.dumps(stats[panel])}", flush=True)
        del gs, updated, out_df

    rep = {
        "ckpt": str(ckpt_path.resolve()),
        "specuni_ckpt_sha256": ckpt_sha256,
        "prefix": pfx,
        "top_k": top_k,
        "panels": stats,
        "total_wall_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "rescore_heavy_duel_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    _write_specuni_provenance(out_dir, pfx_tag, ckpt_path, ckpt_sha256)
    return rep


def run_merge_and_verify(
    out_dir: Path,
    *,
    prefix: str = "su31_",
    sdelta_scores_dir: Path | None = None,
    specuni_ckpt: Path | None = None,
) -> dict:
    """Merge `<prefix>_scores` + `sdelta_scores` into `export/` and fail-closed assert 100% finite Stage-A coverage."""
    pfx = prefix if prefix.endswith("_") else f"{prefix}_"
    pfx_tag = pfx.rstrip("_")
    exp_dir = out_dir / "export"
    exp_dir.mkdir(parents=True, exist_ok=True)
    sd_dir = sdelta_scores_dir if sdelta_scores_dir is not None else (out_dir / "sdelta_scores")
    su_dir = out_dir / f"{pfx_tag}_scores"
    _verify_specuni_ckpt_provenance(
        out_dir,
        pfx_tag,
        ckpt_path=check_unsealed(specuni_ckpt) if specuni_ckpt is not None else None,
    )
    sdelta_prov = _verify_sdelta_sg_perm_provenance(sd_dir, check_unsealed(SG_PERM_QUERIES_PATH))
    summary: dict[str, dict] = {}
    c_score = f"{pfx}score"
    c_fwd = f"{pfx}ll_fwd"
    c_cross = f"{pfx}r_cross"
    c_duel = f"{pfx}s_duel"

    for panel in PANELS:
        cands = _load_stagea_candidates(panel)
        su = pl.read_parquet(su_dir / f"{panel}.parquet").unique(["qid", "ik14"], keep="first")
        sd = (
            pl.read_parquet(sd_dir / f"{panel}.parquet")
            .select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.col("sdelta_score").cast(pl.Float32))
            .unique(["qid", "ik14"], keep="first")
        )
        merged = su.join(sd, on=["qid", "ik14"], how="inner")

        # Verify 100.00% finite coverage on all core scores across every bucket (DB, SA_edit, SA_wri)
        # (`<pfx>s_duel` is intentionally NaN on non-finalists outside Top-32 of split heavy queries).
        chk = cands.select("qid", "ik14", "bucket").join(merged, on=["qid", "ik14"], how="left")
        core_cols = (c_score, c_fwd, c_cross, "sdelta_score")
        bucket_stats: dict[str, dict] = {}
        for b in ("DB", "SA_edit", "SA_wri"):
            sub = chk.filter(pl.col("bucket") == b)
            if sub.height == 0:
                continue
            n_fin = int(
                sub.select(
                    pl.all_horizontal([pl.col(c).is_not_null() & pl.col(c).is_finite() for c in core_cols]).sum()
                ).item()
            )
            if n_fin != sub.height:
                raise RuntimeError(
                    f"[merge] FAIL-CLOSED: {panel}/{b} coverage {n_fin}/{sub.height} < 100%!"
                )
            n_duel_fin = int(sub.select((pl.col(c_duel).is_not_null() & pl.col(c_duel).is_finite()).sum()).item())
            bucket_stats[b] = {"n_rows": int(sub.height), "n_finite": n_fin, "n_duel_finite": n_duel_fin, "pct": 100.0}

        if panel == "sg_perm":
            reg_qids = set(
                pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"))["qid"]
                .cast(pl.Int64)
                .to_list()
            )
            got_qids = set(merged["qid"].cast(pl.Int64).unique().to_list())
            if got_qids != reg_qids:
                raise RuntimeError(
                    f"[merge] FAIL-CLOSED: sg_perm qid mismatch ({len(got_qids & reg_qids)}/{len(reg_qids)} registered)!"
                )

        merged.write_parquet(exp_dir / f"{panel}.parquet")
        summary[panel] = {"n_export_rows": int(merged.height), "n_qids": int(merged["qid"].n_unique()), "buckets": bucket_stats}
        print(f"[merge] {panel}: export_rows={merged.height:,} PASS 100.0% {json.dumps(bucket_stats)}", flush=True)

    (out_dir / "export_verify_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    prov_out: dict[str, object] = {
        "prefix": pfx,
        "sdelta_sg_perm_provenance": sdelta_prov,
        "specuni_provenance": json.loads((out_dir / f"{pfx_tag}_provenance.json").read_text()),
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov_out, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=("prep_sdelta", "score_sdelta", "score_su31", "rescore_heavy_duel", "merge"),
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--specuni-ckpt", type=Path, default=SU31_S1_CKPT)
    ap.add_argument("--specuni-prefix", type=str, default="su31_")
    ap.add_argument("--sdelta-scores-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--chunk-k", type=int, default=24)
    ap.add_argument("--max-frags", type=int, default=120_000)
    ap.add_argument("--batch-queries", type=int, default=2)
    args = ap.parse_args()

    workers = int(args.workers) if args.workers > 0 else max(1, int(compile_cache.grant()))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sd_dir = args.sdelta_scores_dir if args.sdelta_scores_dir is not None else (args.out_dir / "sdelta_scores")

    with usage.Scope() as scope:
        if args.stage == "prep_sdelta":
            run_prep_sdelta(args.out_dir, n_threads=workers)
        elif args.stage == "score_sdelta":
            run_score_sdelta(args.out_dir)
        elif args.stage == "score_su31":
            run_score_su31(
                args.out_dir,
                ckpt_path=args.specuni_ckpt,
                prefix=args.specuni_prefix,
                chunk_k=args.chunk_k,
                max_frags_per_unit=args.max_frags,
                batch_queries=args.batch_queries,
            )
            if all((sd_dir / f"{p}.parquet").is_file() for p in PANELS):
                run_merge_and_verify(
                    args.out_dir,
                    prefix=args.specuni_prefix,
                    sdelta_scores_dir=sd_dir,
                    specuni_ckpt=args.specuni_ckpt,
                )
        elif args.stage == "rescore_heavy_duel":
            run_rescore_heavy_duel(
                args.out_dir,
                ckpt_path=args.specuni_ckpt,
                prefix=args.specuni_prefix,
                max_frags_per_unit=args.max_frags,
            )
            if all((sd_dir / f"{p}.parquet").is_file() for p in PANELS):
                run_merge_and_verify(
                    args.out_dir,
                    prefix=args.specuni_prefix,
                    sdelta_scores_dir=sd_dir,
                    specuni_ckpt=args.specuni_ckpt,
                )
        elif args.stage == "merge":
            run_merge_and_verify(
                args.out_dir,
                prefix=args.specuni_prefix,
                sdelta_scores_dir=sd_dir,
                specuni_ckpt=args.specuni_ckpt,
            )
    print(f"[usage] {scope.report()}", flush=True)


if __name__ == "__main__":
    main()
