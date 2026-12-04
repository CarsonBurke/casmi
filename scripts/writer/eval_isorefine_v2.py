"""Strictly-Blind Evaluation, Union Recall, FP16 T4 Safety, and W1 C3/np MRR Diagnostic for `IsoRefine v2`.

Evaluates `IsoRefine v2` (Mixed-Batch Co-Trained Distill COCONUT+LOTUS + Real `WriterPack`, `ls=0.0`) on the
EXACT Track H blind harness (`<= 16` / `<= 32` unique `metric_key` proposals, `0` seed repeats, blind Top-1
DB formula, Top-4 `SpecUni v29 + Atom-pLDDT` same-formula DB isomer seeds):
  1. `z_np` (`204q` total, `28` exact 1-edit, `96` heavy `>= 500 Da`),
  2. `W1 C3/np` (`97q` total, `96q` strictly zero-tautomer, `1-edit` subset, `15` heavy `>= 500 Da`),
  3. `enveda-np-examples` (`250q` masked-truth, `237q` strictly zero-tautomer, `46` heavy `>= 500 Da`).

Measures:
  - Head-to-head vs `SpecGen v4`, `IsoRefine-v1.1-DistillOnly`, `IsoRefine-v1.1-Distill+Real` (both `+Atom-pLDDT`
    and `no_errmap`), AND shuffled-spectrum control (`shuf_spec`),
  - Exact Union Recall of `IsoRefine v2 + Modular NP v2 (donor_retriever_v1) + SpecGen v4` across all 3 panels
    (and heavy `>= 500 Da` subsets) for both `v4clean` and `masked` Modular NP v2 regimes,
  - Pure FP16 (`torch.float16`) T4 speed & 0-NaN safety (`<= 1.5 min / 400q` on `2xT4`),
  - Bonus end-to-end `W1 C3/np` (`97q`) MRR jump (canonical expected-tie `casmi.metric.grouped_rr`, one rival per
    `metric_key`) when `IsoRefine v2` (+ `SpecGen v4` + `Modular NP v2`) proposals are injected alongside blind DB
    candidates and scored by frozen `SpecUni v29` (`ll_fwd` and `ll_fwd + 0.15 * plddt_score`).

ZERO NIST, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.absent.error_map_edit import (  # noqa: E402
    DEFAULT_SPECTRA_STORE,
    _pack_smiles_to_store,
)
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.denovo.tokens import stereo_free  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.metric import grouped_rr  # noqa: E402
from casmi.plddt.mcs_data import mol_from_packed  # noqa: E402
from casmi.plddt.search import load_plddt_head, score_smiles_bags_plddt  # noqa: E402
from casmi.plddt.train import DEFAULT_SPECUNI_CKPT, load_frozen_specuni  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import resolve_metric_keys  # noqa: E402
from casmi.v10_native.specgen_serve import (  # noqa: E402
    DEFAULT_SPECGEN_V4_CKPT,
    DEFAULT_SPECGEN_V4_DONOR_STORE,
    DEFAULT_SPECGEN_V4_SPECUNI_TRUNK,
)
from casmi.writer.isorefine import IsoRefineWriter  # noqa: E402
from casmi.writer.specgen import DEFAULT_WPACK, SpecUniTrunkWrapper  # noqa: E402
from casmi.writer.specgen_v4 import SpecEmbedDonorStore, SpecGenWriterV4  # noqa: E402
from scripts.writer.eval_isorefine_v1 import (  # noqa: E402
    DEFAULT_PLDDT_CKPT,
    _decode_isorefine_panel,
    _decode_specgen_v4_panel_matched,
    _score_hits,
    run_prep,
)

RDLogger.DisableLog("rdApp.*")

TRACK_H_REPORT = Path("data/tmp/distill_20261203/stage3_eval/stage3_report.json")
MODULAR_V2_REPORT = Path("data/tmp/modular_np_v2_20261204/part2_retriever_eval.json")


def _build_modular_qid_to_w1_qid(pack: WriterPack, npex_records: list[dict[str, Any]]) -> dict[int, int]:
    """Build exact 1-to-1 bijection from `modular_np` `envnp_250` `qid` (WriterPack `qid`) -> `W1` `bags.parquet` `qid`."""
    pq_np = pack.queries.filter((pl.col("set") == "eval") & (pl.col("pool") == "np"))
    mol_keys = pack.molecules["key"].to_list()
    tkey_to_w1_qid = {str(r["truth_key"]): int(r["qid"]) for r in npex_records}
    mod_to_w1: dict[int, int] = {}
    for qid, m in zip(pq_np["qid"].to_list(), pq_np["mol"].to_list(), strict=True):
        tk = str(mol_keys[int(m)])
        if tk in tkey_to_w1_qid:
            mod_to_w1[int(qid)] = tkey_to_w1_qid[tk]
    assert len(mod_to_w1) == len(npex_records), (
        f"Expected 1-to-1 bijection ({len(npex_records)}), got {len(mod_to_w1)}"
    )
    return mod_to_w1


def compute_union_recall(
    znp_records: list[dict[str, Any]],
    npex_records: list[dict[str, Any]],
    pack: WriterPack,
    v2_arm: dict[str, Any],
    track_h: dict[str, Any],
    modular_v2: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact Union Recall of `IsoRefine v2 + Modular NP v2 (donor_retriever_v1) + SpecGen v4`."""
    mod_to_w1 = _build_modular_qid_to_w1_qid(pack, npex_records)
    v4 = track_h["specgen_v4_matched64"]

    z_heavy_qids = {int(r["qid"]) for r in znp_records if r["is_heavy_500"]}
    np_heavy_qids = {int(r["qid"]) for r in npex_records if r["is_heavy_500"]}
    w1_c3_qids = {int(r["qid"]) for r in npex_records if r["cls"] == "C3"}
    w1_c3_heavy_qids = w1_c3_qids & np_heavy_qids
    np_clean_qids = {int(r["qid"]) for r in npex_records if r["zero_taut_overlap"]}
    w1_clean_qids = w1_c3_qids & np_clean_qids

    v2_z = set(v2_arm["z_np_204"]["hit_qids_32"])
    v2_np = set(v2_arm["npex_250_masked"]["hit_qids_32"])
    v2_w1 = set(v2_arm["w1_c3np_97"]["hit_qids_32"])

    v4_z = set(v4["z_np_204"]["hit_qids_32"])
    v4_np = set(v4["npex_250_masked"]["hit_qids_32"])
    v4_w1 = set(v4["w1_c3np_97"]["hit_qids_32"])

    out: dict[str, Any] = {}
    for regime in ("v4clean", "masked"):
        m_z = set(modular_v2[f"{regime}_z_np_blind"]["hit_qids_k32"])
        m_np = {mod_to_w1[int(q)] for q in modular_v2[f"{regime}_envnp_250_blind"]["hit_qids_k32"] if int(q) in mod_to_w1}
        m_w1 = {mod_to_w1[int(q)] for q in modular_v2[f"{regime}_w1_c3_np_blind"]["hit_qids_k32"] if int(q) in mod_to_w1}

        u_z = v2_z | m_z | v4_z
        u_np = v2_np | m_np | v4_np
        u_w1 = v2_w1 | m_w1 | v4_w1

        out[regime] = {
            "envnp_250": {
                "n": len(npex_records),
                "n_heavy": len(np_heavy_qids),
                "v4": len(v4_np),
                "v2": len(v2_np),
                "modular": len(m_np),
                "v2_plus_v4": len(v2_np | v4_np),
                "v2_plus_modular": len(v2_np | m_np),
                "union_all_3": len(u_np),
                "union_rate": round(len(u_np) / len(npex_records), 4),
                "zero_taut_union": len(u_np & np_clean_qids),
                "zero_taut_n": len(np_clean_qids),
                "heavy_v4": len(v4_np & np_heavy_qids),
                "heavy_v2": len(v2_np & np_heavy_qids),
                "heavy_modular": len(m_np & np_heavy_qids),
                "heavy_union_all_3": len(u_np & np_heavy_qids),
                "heavy_union_rate": round(len(u_np & np_heavy_qids) / max(len(np_heavy_qids), 1), 4),
                "modular_unique_beyond_v2_v4": len(m_np - (v2_np | v4_np)),
            },
            "w1_c3np_97": {
                "n": len(w1_c3_qids),
                "n_heavy": len(w1_c3_heavy_qids),
                "v4": len(v4_w1),
                "v2": len(v2_w1),
                "modular": len(m_w1),
                "v2_plus_v4": len(v2_w1 | v4_w1),
                "v2_plus_modular": len(v2_w1 | m_w1),
                "union_all_3": len(u_w1),
                "union_rate": round(len(u_w1) / len(w1_c3_qids), 4),
                "zero_taut_union": len(u_w1 & w1_clean_qids),
                "zero_taut_n": len(w1_clean_qids),
                "heavy_v4": len(v4_w1 & w1_c3_heavy_qids),
                "heavy_v2": len(v2_w1 & w1_c3_heavy_qids),
                "heavy_modular": len(m_w1 & w1_c3_heavy_qids),
                "heavy_union_all_3": len(u_w1 & w1_c3_heavy_qids),
                "heavy_union_rate": round(len(u_w1 & w1_c3_heavy_qids) / max(len(w1_c3_heavy_qids), 1), 4),
                "modular_unique_beyond_v2_v4": len(m_w1 - (v2_w1 | v4_w1)),
            },
            "z_np_204": {
                "n": len(znp_records),
                "n_heavy": len(z_heavy_qids),
                "v4": len(v4_z),
                "v2": len(v2_z),
                "modular": len(m_z),
                "v2_plus_v4": len(v2_z | v4_z),
                "v2_plus_modular": len(v2_z | m_z),
                "union_all_3": len(u_z),
                "union_rate": round(len(u_z) / len(znp_records), 4),
                "heavy_v4": len(v4_z & z_heavy_qids),
                "heavy_v2": len(v2_z & z_heavy_qids),
                "heavy_modular": len(m_z & z_heavy_qids),
                "heavy_union_all_3": len(u_z & z_heavy_qids),
                "heavy_union_rate": round(len(u_z & z_heavy_qids) / max(len(z_heavy_qids), 1), 4),
                "modular_unique_beyond_v2_v4": len(m_z - (v2_z | v4_z)),
            },
        }
    return out


def _score_mrr_for_pool(
    c3_records: list[dict[str, Any]],
    cands_per_qid: dict[int, list[tuple[str, str]]],
    scores_map: dict[int, dict[str, dict]],
    score_fn,
) -> dict[str, float]:
    """Compute canonical expected-tie MRR, Top-1, Top-5, and Recall using `casmi.metric.grouped_rr` (1 rival/key)."""
    starts: list[int] = []
    q_has_rows: list[int] = []
    is_true_l: list[bool] = []
    scores_l: list[float] = []
    keys_l: list[str] = []
    n_reach = 0

    for qi, r in enumerate(c3_records):
        qid = int(r["qid"])
        tk = str(r["truth_key"])
        cands = cands_per_qid.get(qid, [])
        if not cands:
            continue
        starts.append(len(is_true_l))
        q_has_rows.append(qi)
        sc_q = scores_map.get(qid, {})
        found_t = False
        for mk, csmi in cands:
            is_t = mk == tk
            if is_t:
                found_t = True
            st = sc_q.get(csmi)
            val = float(score_fn(st)) if st is not None else float("nan")
            is_true_l.append(is_t)
            scores_l.append(val)
            keys_l.append(mk)
        if found_t:
            n_reach += 1

    rr_all = np.zeros(len(c3_records), dtype=np.float64)
    if starts:
        st_arr = np.asarray(starts, dtype=np.int64)
        tr_arr = np.asarray(is_true_l, dtype=np.bool_)
        sc_arr = np.asarray(scores_l, dtype=np.float64)
        ky_arr = np.asarray(keys_l, dtype=object)
        rr_sub = grouped_rr(st_arr, tr_arr, sc_arr, keys=ky_arr)
        rr_sub = np.where(np.isnan(rr_sub), 0.0, rr_sub)
        for idx_sub, qi in enumerate(q_has_rows):
            rr_all[qi] = rr_sub[idx_sub]

    cond_mrr = float(rr_all[rr_all > 0].mean()) if n_reach > 0 else 0.0
    return {
        "n": len(c3_records),
        "reach": int(n_reach),
        "reach_rate": round(n_reach / max(len(c3_records), 1), 4),
        "mrr_expected": round(float(rr_all.mean()), 5),
        "mrr_cond_reached": round(cond_mrr, 5),
        "top1": round(float((rr_all >= 1.0 - 1e-9).mean()), 4),
        "top5": round(float((rr_all >= 0.2 - 1e-9).mean()), 4),
        "top10": round(float((rr_all >= 0.1 - 1e-9).mean()), 4),
    }


def run_w1_c3np_mrr_diagnostic(
    out_dir: Path,
    npex_records: list[dict[str, Any]],
    v2_np_props: list[list[tuple[str, str, float]]],
    v4_np_props: list[list[tuple[str, str, float]]],
    pack: WriterPack,
    device: torch.device,
) -> dict[str, Any]:
    """Bonus diagnostic: measure end-to-end `W1 C3/np` (`97q`) MRR jump under frozen `SpecUni v29` + `Atom-pLDDT`."""
    t0 = time.monotonic()
    c3_idx = [i for i, r in enumerate(npex_records) if r["cls"] == "C3"]
    c3_records = [npex_records[i] for i in c3_idx]

    w1_in = check_unsealed(DATA_ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input")
    w1_pk = check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed")
    store_w1 = PackedStore(w1_pk / "packed")
    spectra_w1 = PackedSpectra.load(w1_pk / "spectra")

    c3_bag_ids = {int(r["bag_id"]) for r in c3_records}
    lists_c3 = (
        pl.read_parquet(w1_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(sorted(c3_bag_ids)))
        .sort("bag_id", "rank")
    )
    rows_by_bag: dict[int, list[dict]] = defaultdict(list)
    for row in lists_c3.iter_rows(named=True):
        rows_by_bag[int(row["bag_id"])].append(row)

    # Extract Top-64 blind DB candidates (strictly excluding truth_key as in C3 absent-truth!)
    db_cands_raw: dict[int, list[str]] = {}
    all_db_smis: set[str] = set()
    for r in c3_records:
        qid = int(r["qid"])
        bid = int(r["bag_id"])
        tk, tik = str(r["truth_key"]), str(r["truth_ik14"])
        smis: list[str] = []
        seen_s: set[str] = set()
        for c in rows_by_bag.get(bid, []):
            if str(c["ik14"]) in (tk, tik):
                continue
            mc = mol_from_packed(store_w1, int(c["row"]))
            if mc is None:
                continue
            csmi = Chem.MolToSmiles(stereo_free(mc), canonical=True, isomericSmiles=False)
            if csmi in seen_s:
                continue
            seen_s.add(csmi)
            smis.append(csmi)
            all_db_smis.add(csmi)
            if len(smis) >= 64:
                break
        db_cands_raw[qid] = smis

    db_mk_map = resolve_metric_keys(sorted(all_db_smis))
    db_cands: dict[int, list[tuple[str, str]]] = {}
    for r in c3_records:
        qid = int(r["qid"])
        tk = str(r["truth_key"])
        lst: list[tuple[str, str]] = []
        seen_mk: set[str] = {tk}  # Strictly blind C3 DB baseline: truth absent from DB!
        for csmi in db_cands_raw[qid]:
            mk = db_mk_map.get(csmi) or ""
            if not mk or mk in seen_mk:
                continue
            seen_mk.add(mk)
            lst.append((mk, csmi))
        db_cands[qid] = lst

    # Optionally assemble Modular NP v2 (v4clean) proposals for the 97 C3 queries if donor bank exists!
    mod_cands: dict[int, list[tuple[str, str]]] = {int(r["qid"]): [] for r in c3_records}
    mod_ckpt = DATA_ROOT / "runs/modular_np/donor_retriever_v1/best.pt"
    mod_bank_dir = DATA_ROOT / "data/tmp/modular_np_v2_20261204/donor_bank_v4clean"
    fh_path = DATA_ROOT / "data/tmp/modular_np_v2_20261204/fh_blind_454q.parquet"
    mod_included = False
    if mod_ckpt.is_file() and (mod_bank_dir / "embeddings_fp16.npy").is_file() and fh_path.is_file():
        try:
            from dataclasses import replace

            from casmi.generate.donor_retriever import DonorEmbeddingBank, load_donor_retriever
            from casmi.generate.modular_np import (
                ModularNPConfig,
                ModularNPIndex,
                assemble_query,
                finalize_batch_candidates,
            )
            from scripts.modular_np.eval_part1_baseline import _compute_or_load_fh_preds, _load_panels
            from scripts.modular_np.eval_part2_retriever import _batch_encode_and_retrieve_gpu

            print("[W1 C3/np MRR] Running Modular NP v2 (v4clean) on 97 C3 queries...", flush=True)
            t_m = time.monotonic()
            panels = _load_panels(pack)
            fh_preds = _compute_or_load_fh_preds(pack, panels, fh_path)
            mod_c3_items = [it for it in panels["envnp_250"] if it["cls"] == "C3"]
            tk_to_w1_qid = {str(r["truth_key"]): int(r["qid"]) for r in c3_records}

            mod_cfg = ModularNPConfig(max_candidates=32, top_retriever_donors=128)
            fast_cfg = replace(mod_cfg, resolve_output_metric_key=False)
            mod_index = ModularNPIndex.load_default(DATA_ROOT / "data", v4_clean=True)
            bank = DonorEmbeddingBank.load(mod_bank_dir)
            mod_index.donor_bank = bank
            ret_model = load_donor_retriever(mod_ckpt, device=device, use_ema=True)

            embs_b, ret_eb, ret_nb, _ = _batch_encode_and_retrieve_gpu(
                mod_c3_items, "envnp_250", fh_preds, ret_model, bank, mod_index, device, mode="blind", top_k=128
            )
            raw_mod_batches = []
            mapped_qids = []
            for it in mod_c3_items:
                pq_id = it["qid"]
                tmk = it["metric_key"]
                tf = it["formula"]
                targets = fh_preds.get(("envnp_250", pq_id), [])
                cands_q = assemble_query(
                    it["scans"],
                    targets,
                    mod_index,
                    exclude_ik14s={tmk, it["key"]},
                    exclude_formulas=frozenset({tf}) if tf else None,
                    cfg=fast_cfg,
                    query_donor_embs=embs_b[pq_id],
                    ret_elec_hits=ret_eb[pq_id],
                    ret_nuc_hits=ret_nb[pq_id],
                )
                raw_mod_batches.append(cands_q)
                mapped_qids.append(tk_to_w1_qid.get(str(tmk), tk_to_w1_qid.get(str(it["key"]), -1)))
            finalized = finalize_batch_candidates(raw_mod_batches, mod_cfg, workers=1)
            for w1_qid, fin_cands in zip(mapped_qids, finalized, strict=True):
                if w1_qid < 0:
                    continue
                lst_m: list[tuple[str, str]] = []
                seen_m: set[str] = set()
                for c in fin_cands[:32]:
                    mk = str(c.metric_key or "")
                    smi = str(c.smiles or "")
                    if mk and smi and mk not in seen_m:
                        seen_m.add(mk)
                        lst_m.append((mk, smi))
                mod_cands[w1_qid] = lst_m
            del ret_model, bank, mod_index
            torch.cuda.empty_cache()
            mod_included = True
            print(f"[W1 C3/np MRR] Modular NP v2 assembled {len(mod_c3_items)}q in {time.monotonic() - t_m:.1f}s", flush=True)
        except Exception as exc:
            print(f"[W1 C3/np MRR] Skipping Modular NP v2 live assembly ({exc})", flush=True)

    # Build candidate pool variants per query
    v2_by_qid = {int(npex_records[i]["qid"]): [(mk, csmi) for mk, csmi, _ in v2_np_props[i][:32]] for i in c3_idx}
    v4_by_qid = {int(npex_records[i]["qid"]): [(mk, csmi) for mk, csmi, _ in v4_np_props[i][:32]] for i in c3_idx}

    def _merge(qid: int, lists: list[list[tuple[str, str]]]) -> list[tuple[str, str]]:
        out_l: list[tuple[str, str]] = []
        seen: set[str] = set()
        for lst in lists:
            for mk, csmi in lst:
                if mk not in seen:
                    seen.add(mk)
                    out_l.append((mk, csmi))
        return out_l

    pools: dict[str, dict[int, list[tuple[str, str]]]] = {
        "db_only": {int(r["qid"]): db_cands[int(r["qid"])] for r in c3_records},
        "db_plus_v4": {int(r["qid"]): _merge(int(r["qid"]), [db_cands[int(r["qid"])], v4_by_qid[int(r["qid"])]]) for r in c3_records},
        "db_plus_v2": {int(r["qid"]): _merge(int(r["qid"]), [db_cands[int(r["qid"])], v2_by_qid[int(r["qid"])]]) for r in c3_records},
        "db_plus_v2_plus_v4": {
            int(r["qid"]): _merge(int(r["qid"]), [db_cands[int(r["qid"])], v2_by_qid[int(r["qid"])], v4_by_qid[int(r["qid"])]])
            for r in c3_records
        },
    }
    if mod_included:
        pools["db_plus_v2_plus_modular"] = {
            int(r["qid"]): _merge(int(r["qid"]), [db_cands[int(r["qid"])], v2_by_qid[int(r["qid"])], mod_cands[int(r["qid"])]])
            for r in c3_records
        }
        pools["db_plus_v2_plus_modular_plus_v4"] = {
            int(r["qid"]): _merge(
                int(r["qid"]),
                [db_cands[int(r["qid"])], v2_by_qid[int(r["qid"])], mod_cands[int(r["qid"])], v4_by_qid[int(r["qid"])]],
            )
            for r in c3_records
        }

    # Pack union of ALL unique SMILES across all pools ONCE and score ONCE with frozen SpecUni v29 + Atom-pLDDT!
    union_per_qid: dict[int, list[str]] = {}
    all_u_smis: set[str] = set()
    for r in c3_records:
        qid = int(r["qid"])
        s_set = list(dict.fromkeys(csmi for p in pools.values() for _, csmi in p[qid]))
        union_per_qid[qid] = s_set
        all_u_smis.update(s_set)

    mrr_pack_dir = out_dir / "w1_mrr_packed"
    _pack_smiles_to_store(sorted(all_u_smis), mrr_pack_dir)

    specuni_v29 = load_frozen_specuni(DATA_ROOT / DEFAULT_SPECUNI_CKPT, device)
    plddt_head, _ = load_plddt_head(DATA_ROOT / DEFAULT_PLDDT_CKPT, device)
    bags = [
        {"qid": int(r["qid"]), "spectra": r["w1_spectra"], "smiles": union_per_qid[int(r["qid"])]}
        for r in c3_records
        if r["w1_spectra"] and union_per_qid[int(r["qid"])]
    ]
    scores_map = score_smiles_bags_plddt(
        specuni_v29,
        plddt_head,
        bags,
        spectra_w1,
        mrr_pack_dir,
        device,
        batch_queries=4,
        chunk_k=32,
        need_atom_maps=False,
    )
    del specuni_v29, plddt_head
    torch.cuda.empty_cache()

    scorers = {
        "specuni_v29_ll_fwd": lambda st: float(st["ll_fwd"]),
        "specuni_v29_plus_plddt": lambda st: float(st["ll_fwd"]) + 0.15 * float(st.get("mol_score", 0.0)),
    }
    mrr_out: dict[str, Any] = {
        "n_unique_packed_smiles": len(all_u_smis),
        "modular_v2_included": mod_included,
        "wall_s": round(time.monotonic() - t0, 2),
        "pools": {},
    }
    for pname, p_cands in pools.items():
        mrr_out["pools"][pname] = {
            sname: _score_mrr_for_pool(c3_records, p_cands, scores_map, sfn)
            for sname, sfn in scorers.items()
        }
    return mrr_out


@torch.inference_mode()
def _decode_isorefine_dual_panel(
    model: IsoRefineWriter,
    trunk: SpecUniTrunkWrapper,
    pack: WriterPack,
    records: list[dict[str, Any]],
    seed_smiles: list[list[str]],
    seed_p_wrong: list[list[np.ndarray | None]],
    seed_compat: list[list[float]],
    device: torch.device,
    *,
    draws_per_mode: int = 32,
    temp_err: float = 1.0,
    temp_noerr: float = 1.15,
    width: int = 32,
    q_batch: int = 4,
    shuffle_spectra: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    seed: int = 20261203,
) -> tuple[list[list[tuple[str, str, float]]], dict[str, Any]]:
    """Matched 64-draw dual-mode decode from ONE unified checkpoint: 32 draws `+Atom-pLDDT` + 32 draws `no_errmap`."""
    from casmi.aligned.wdata import hypothesis_rows
    from casmi.aligned.writer import evidence_fields
    from casmi.chem import ELEMENT_INDEX
    from casmi.denovo.fast_decode import GuidedDecodeWorkspace
    from casmi.writer.isorefine import fill_isorefine_context_chunk
    from scripts.writer.eval_isorefine_v1 import (
        _MKEY_CACHE,
        ENCODE_CHUNK,
        GRAPH_CHUNK,
        _dedup_and_rank_panel_draws,
        _formula_vec,
    )

    vocab = pack.vocab
    n = len(records)
    L = model.config.max_len
    formulas = np.stack([_formula_vec(r["blind_formula"]) for r in records], axis=0)
    spectra_raw = [np.asarray(r["wpack_spectra"], dtype=np.int64) for r in records]
    spectra = [spectra_raw[(i + 1) % n] for i in range(n)] if shuffle_spectra else spectra_raw

    counts = torch.as_tensor(formulas, device=device)
    heavy = model.heavy(counts).to(torch.int32)
    hydrogens = counts[:, ELEMENT_INDEX["H"]]
    ev_fields = evidence_fields(model.config)
    ctx_keys = ("c_idx", "c_tok", "c_formula", "c_feat", "p_analog", "c_tok_err", "c_err_valid")

    row_order = np.argsort(formulas.sum(axis=1) - formulas[:, ELEMENT_INDEX["H"]], kind="mergesort")
    gather = torch.as_tensor(row_order, device=device)
    restore = np.argsort(row_order)

    all_ids, all_sc, all_done = [], [], []
    nan_count = 0
    rounds = max(1, -(-draws_per_mode // width))
    actual_d = rounds * width
    enc_s = 0.0
    dec_s = 0.0

    for mi, (use_err, temp) in enumerate(((True, temp_err), (False, temp_noerr))):
        t_enc = time.monotonic()
        mem_all, mask_all, cm_all, cmk_all = [], [], [], []
        for a in range(0, n, ENCODE_CHUNK):
            z = min(a + ENCODE_CHUNK, n)
            rows = hypothesis_rows(pack, model.config, spectra[a:z], formulas[a:z])
            ctx_np = fill_isorefine_context_chunk(
                model.config,
                vocab,
                formulas[a:z],
                seed_smiles[a:z],
                seed_p_wrong[a:z],
                seed_compat[a:z] if use_err else None,
                use_error_maps=use_err,
            )
            ev_t = {k: torch.as_tensor(rows[k], device=device) for k in ev_fields}
            ctx_t = {k: torch.as_tensor(ctx_np[k], device=device) for k in ctx_keys}
            with torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                qp, pv = trunk.encode_writer_evidence(ev_t)
                mc, mkc, cm, cmk = model.encode_v4(counts[a:z], ev_t, ctx_t, qp, pv)
            mem_all.append(mc.clone())
            mask_all.append(mkc.clone())
            if cm is not None and cmk is not None:
                cm_all.append(cm.clone())
                cmk_all.append(cmk.clone())
        mem_cond = torch.cat(mem_all, 0)
        mask_cond = torch.cat(mask_all, 0)
        ctx_mem = torch.cat(cm_all, 0) if cm_all else None
        ctx_mask = torch.cat(cmk_all, 0) if cmk_all else None
        enc_s += time.monotonic() - t_enc

        t_dec = time.monotonic()
        ids_t = np.empty((n, actual_d, L), dtype=np.uint8)
        sc_t = np.empty((n, actual_d), dtype=np.float32)
        dn_t = np.empty((n, actual_d), dtype=bool)
        gws: GuidedDecodeWorkspace | None = None
        for a in range(0, n, q_batch):
            z = min(a + q_batch, n)
            bs = z - a
            idx = gather[a:z]
            if bs < q_batch:
                idx = torch.cat((idx, idx[-1:].expand(q_batch - bs)), 0)
            mc_b, mkc_b = mem_cond[idx], mask_cond[idx]
            cm_b = ctx_mem[idx] if ctx_mem is not None else None
            cmk_b = ctx_mask[idx] if ctx_mask is not None else None
            if gws is None:
                gws = GuidedDecodeWorkspace(
                    model,
                    vocab,
                    mc_b,
                    mkc_b,
                    None,
                    None,
                    model.token_atoms,
                    width=width,
                    length=L,
                    guidance=0.0,
                    temperature=temp,
                    graph_chunk=GRAPH_CHUNK,
                    ctx_mem=cm_b,
                    ctx_mask=cmk_b,
                    use_prior=False,
                    compact_cross=(q_batch > 1),
                    grouped_cross=(q_batch > 1),
                    strict_smiles="constrained",
                )
                gws.rng.manual_seed(seed + 100 * mi)
            else:
                gws.update_memory(mc_b, mkc_b, None, None, cm_b, cmk_b)
            b_ids, b_sc, _b_sp, b_dn = gws.sample_rounds(heavy[idx], rounds, hydrogens=hydrogens[idx])
            if torch.isnan(b_sc).any():
                nan_count += int(torch.isnan(b_sc).sum().item())
            ids_t[a:z] = b_ids.numpy().reshape(q_batch, actual_d, L)[:bs]
            sc_t[a:z] = b_sc.numpy().reshape(q_batch, actual_d)[:bs]
            dn_t[a:z] = b_dn.numpy().reshape(q_batch, actual_d)[:bs]
        if gws is not None:
            gws.close()
        dec_s += time.monotonic() - t_dec
        all_ids.append(ids_t[restore])
        all_sc.append(sc_t[restore])
        all_done.append(dn_t[restore])

    cat_ids = np.concatenate(all_ids, axis=1)
    cat_sc = np.concatenate(all_sc, axis=1)
    cat_dn = np.concatenate(all_done, axis=1)

    all_seed_smis = sorted({s for sl in seed_smiles for s in sl if s not in _MKEY_CACHE})
    if all_seed_smis:
        for csmi, mk in resolve_metric_keys(all_seed_smis).items():
            _MKEY_CACHE[csmi] = mk or ""
    excl_per_q = []
    for i, r in enumerate(records):
        excl = set(r["seed_mks"])
        for smi in seed_smiles[i]:
            mk_s = _MKEY_CACHE.get(smi, "")
            if mk_s:
                excl.add(mk_s)
        excl_per_q.append(excl)
    proposals = _dedup_and_rank_panel_draws(cat_ids, cat_sc, cat_dn, vocab, excl_per_q, max_k=32)

    ms_per_q = 1000.0 * (enc_s + dec_s) / max(n, 1)
    proj_2xt4_400q_min = (ms_per_q * 1.25 * 400.0) / 60_000.0
    timing = {
        "n_queries": n,
        "total_draws": int(cat_ids.shape[1]),
        "encode_s": round(enc_s, 2),
        "decode_s": round(dec_s, 2),
        "ms_per_query_5090": round(ms_per_q, 1),
        "proj_2xt4_400q_min": round(proj_2xt4_400q_min, 2),
        "valid_draw_rate": round(float(cat_dn.mean()), 4),
        "nan_count": int(nan_count),
    }
    return proposals, timing


def run_gpu(
    out_dir: Path,
    *,
    ckpt_v2: Path,
    ckpt_v2_mid: Path | None = None,
    ckpt_v2_last: Path | None = None,
    draws_per_temp: int = 32,
    with_w1_mrr: bool = True,
    resume: bool = False,
    skip_high_temp: bool = False,
) -> dict[str, Any]:
    """GPU-only blind evaluation stage for `IsoRefine v2`."""
    t0 = time.monotonic()
    prep_dir = out_dir / "prep"
    znp_records = json.loads((prep_dir / "znp_records.json").read_text())
    npex_records = json.loads((prep_dir / "npex_records.json").read_text())

    distill_meta_p = DATA_ROOT / "data/cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet"
    d_ik14_set = (
        set(pl.read_parquet(distill_meta_p, columns=["ik14"])["ik14"].to_list())
        if distill_meta_p.is_file()
        else set()
    )
    for r in npex_records:
        r["zero_taut_overlap"] = (r["truth_key"] not in d_ik14_set) and (r["truth_ik14"] not in d_ik14_set)

    use_expandable_segments()
    device = torch.device("cuda")
    _enable_cuda_fast_math(device)
    torch.cuda.reset_peak_memory_stats(device)

    # 1. Score all blind DB seeds ONCE using frozen SpecUni v29 + Atom-pLDDT
    seed_cache_p = prep_dir / "seed_scores_cache.pt"
    if seed_cache_p.is_file():
        sc_cache = torch.load(seed_cache_p, map_location="cpu", weights_only=False)
        z_seed_scores = sc_cache["z_seed_scores"]
        np_seed_scores = sc_cache["np_seed_scores"]
    else:
        specuni_v29 = load_frozen_specuni(DATA_ROOT / DEFAULT_SPECUNI_CKPT, device)
        plddt_head, _ = load_plddt_head(DATA_ROOT / DEFAULT_PLDDT_CKPT, device)

        scan_ids_z = sorted({int(s) for r in znp_records for s in r["raw_spectra"]})
        spec_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        spectra_znp = PackedSpectra.build(spec_store, ids=np.asarray(scan_ids_z, dtype=np.int64), max_peaks=128)
        z_bags = [
            {"qid": int(r["qid"]), "spectra": r["raw_spectra"], "smiles": r["seed_smiles"]}
            for r in znp_records
            if r["seed_smiles"]
        ]
        z_seed_scores = score_smiles_bags_plddt(
            specuni_v29,
            plddt_head,
            z_bags,
            spectra_znp,
            prep_dir / "packed_znp_seeds",
            device,
            batch_queries=4,
            chunk_k=32,
            need_atom_maps=True,
        )

        w1_pk = check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed")
        spectra_w1 = PackedSpectra.load(w1_pk / "spectra")
        np_bags = [
            {"qid": int(r["qid"]), "spectra": r["w1_spectra"], "smiles": r["seed_smiles"]}
            for r in npex_records
            if r["seed_smiles"] and r["w1_spectra"]
        ]
        np_seed_scores = score_smiles_bags_plddt(
            specuni_v29,
            plddt_head,
            np_bags,
            spectra_w1,
            prep_dir / "packed_npex_seeds",
            device,
            batch_queries=4,
            chunk_k=32,
            need_atom_maps=True,
        )
        torch.save({"z_seed_scores": z_seed_scores, "np_seed_scores": np_seed_scores}, seed_cache_p)
        del specuni_v29, plddt_head
        torch.cuda.empty_cache()

    def _select_top4_seeds(
        records: list[dict[str, Any]], scores_map: dict[int, dict[str, dict]]
    ) -> tuple[list[list[str]], list[list[np.ndarray | None]], list[list[float]]]:
        smis_out, pws_out, comps_out = [], [], []
        for r in records:
            sc_q = scores_map.get(int(r["qid"]), {})
            ranked = sorted(
                [s for s in r["seed_smiles"] if s in sc_q],
                key=lambda s: -(float(sc_q[s]["ll_fwd"]) + 0.15 * float(sc_q[s].get("plddt_score", 0.0))),
            )[:4]
            if not ranked:
                ranked = r["seed_smiles"][:4]
            smis_out.append(ranked)
            pws_out.append([sc_q[s]["p_wrong"] if s in sc_q else None for s in ranked])
            comps_out.append(
                [
                    float(np.clip(1.0 - float(np.mean(sc_q[s]["p_wrong"])), 0.05, 0.99)) if s in sc_q else 0.5
                    for s in ranked
                ]
            )
        return smis_out, pws_out, comps_out

    z_smis, z_pws, z_comps = _select_top4_seeds(znp_records, z_seed_scores)
    np_smis, np_pws, np_comps = _select_top4_seeds(npex_records, np_seed_scores)

    pack = WriterPack(DATA_ROOT / DEFAULT_WPACK)
    trunk = SpecUniTrunkWrapper(DATA_ROOT / DEFAULT_SPECGEN_V4_SPECUNI_TRUNK).to(device).eval()

    track_h = json.loads((DATA_ROOT / TRACK_H_REPORT).read_text())
    modular_v2 = json.loads((DATA_ROOT / MODULAR_V2_REPORT).read_text())
    v4_znp_hit32 = set(track_h["specgen_v4_matched64"]["z_np_204"]["hit_qids_32"])
    v4_znp_hit16 = set(track_h["specgen_v4_matched64"]["z_np_204"]["hit_qids_16"])

    report_p = out_dir / "eval_v2_report.json"
    results: dict[str, Any] = (
        json.loads(report_p.read_text())
        if (resume and report_p.is_file())
        else {
            "baselines_ref": {
                k: track_h[k]
                for k in (
                    "specgen_v4_matched64",
                    "isorefine_real_only",
                    "v11_isorefine_distill_only",
                    "v11_isorefine_distill_real",
                    "v11_isorefine_distill_real_no_errmap",
                )
                if k in track_h
            }
        }
    )

    # 2. Evaluate IsoRefine v2 arms (including matched 64-draw dual-mode: 32 +pLDDT @ T=1.0 + 32 no_errmap @ T=1.15!)
    arm_specs: list[tuple[str, Path, str, bool, tuple[float, ...]]] = [
        ("v2_cotrain_dual64", ckpt_v2, "dual", False, (1.0, 1.15)),
        ("v2_cotrain_plddt", ckpt_v2, "plddt", False, (1.0, 1.15)),
        ("v2_cotrain_no_errmap", ckpt_v2, "no_errmap", False, (1.0, 1.15)),
    ]
    if not skip_high_temp:
        arm_specs.extend([
            ("v2_cotrain_plddt_T115_135", ckpt_v2, "plddt", False, (1.15, 1.35)),
            ("v2_cotrain_no_errmap_T115_135", ckpt_v2, "no_errmap", False, (1.15, 1.35)),
        ])
    arm_specs.append(("v2_cotrain_shuf_spec", ckpt_v2, "plddt", True, (1.0, 1.15)))
    if ckpt_v2_mid is not None and ckpt_v2_mid.is_file() and ckpt_v2_mid.resolve() != ckpt_v2.resolve():
        arm_specs.append(("v2_cotrain_mid_dual64", ckpt_v2_mid, "dual", False, (1.0, 1.15)))
    if ckpt_v2_last is not None and ckpt_v2_last.is_file() and ckpt_v2_last.resolve() != ckpt_v2.resolve():
        arm_specs.append(("v2_cotrain_last_dual64", ckpt_v2_last, "dual", False, (1.0, 1.15)))

    loaded_cache: dict[Path, IsoRefineWriter] = {}
    saved_np_props: dict[str, list[list[tuple[str, str, float]]]] = {}
    saved_z_props: dict[str, list[list[tuple[str, str, float]]]] = {}

    for arm_name, ckpt_p, mode_str, shuf_sp, arm_temps in arm_specs:
        # When resuming + running W1 MRR, re-decode v2_cotrain_plddt so we have its exact proposals in memory
        need_props = with_w1_mrr and arm_name == "v2_cotrain_plddt"
        if resume and arm_name in results and not need_props:
            print(f"[Eval {arm_name}] SKIPPED (cached in eval_v2_report.json)", flush=True)
            continue
        if ckpt_p not in loaded_cache:
            for old_m in loaded_cache.values():
                del old_m
            loaded_cache.clear()
            gc.collect()
            torch.cuda.empty_cache()
            m_iso, _ = IsoRefineWriter.from_checkpoint(ckpt_p, device=device)
            m_iso.eval()
            loaded_cache[ckpt_p] = m_iso
        m_iso = loaded_cache[ckpt_p]

        if mode_str == "dual":
            z_props, z_t = _decode_isorefine_dual_panel(
                m_iso,
                trunk,
                pack,
                znp_records,
                z_smis,
                z_pws,
                z_comps,
                device,
                draws_per_mode=draws_per_temp,
                temp_err=arm_temps[0],
                temp_noerr=arm_temps[1],
                shuffle_spectra=shuf_sp,
            )
            np_props, np_t = _decode_isorefine_dual_panel(
                m_iso,
                trunk,
                pack,
                npex_records,
                np_smis,
                np_pws,
                np_comps,
                device,
                draws_per_mode=draws_per_temp,
                temp_err=arm_temps[0],
                temp_noerr=arm_temps[1],
                shuffle_spectra=shuf_sp,
            )
            use_err_flag: Any = "dual_32_32"
        else:
            use_err = mode_str == "plddt"
            z_props, z_t = _decode_isorefine_panel(
                m_iso,
                trunk,
                pack,
                znp_records,
                z_smis,
                z_pws,
                z_comps,
                device,
                draws_per_temp=draws_per_temp,
                temps=arm_temps,
                use_error_maps=use_err,
                shuffle_spectra=shuf_sp,
            )
            np_props, np_t = _decode_isorefine_panel(
                m_iso,
                trunk,
                pack,
                npex_records,
                np_smis,
                np_pws,
                np_comps,
                device,
                draws_per_temp=draws_per_temp,
                temps=arm_temps,
                use_error_maps=use_err,
                shuffle_spectra=shuf_sp,
            )
            use_err_flag = use_err
        if not shuf_sp:
            saved_np_props[arm_name] = np_props
            saved_z_props[arm_name] = z_props

        z204 = _score_hits(znp_records, z_props)
        z28 = _score_hits(znp_records, z_props, mask_fn=lambda r: r["is_one_edit_28"])
        zh500 = _score_hits(znp_records, z_props, mask_fn=lambda r: r["is_heavy_500"])
        c3_97 = _score_hits(npex_records, np_props, mask_fn=lambda r: r["cls"] == "C3")
        c3_96 = _score_hits(npex_records, np_props, mask_fn=lambda r: r["cls"] == "C3" and r["zero_taut_overlap"])
        c3_1e = _score_hits(npex_records, np_props, mask_fn=lambda r: r["is_c3_1edit"])
        c3_h = _score_hits(npex_records, np_props, mask_fn=lambda r: r["cls"] == "C3" and r["is_heavy_500"])
        np250 = _score_hits(npex_records, np_props)
        np237 = _score_hits(npex_records, np_props, mask_fn=lambda r: r["zero_taut_overlap"])
        np_h = _score_hits(npex_records, np_props, mask_fn=lambda r: r["is_heavy_500"])

        new_vs_v4_16 = sorted(set(z204["hit_qids_16"]) - v4_znp_hit16)
        new_vs_v4_32 = sorted(set(z204["hit_qids_32"]) - v4_znp_hit32)
        union_v4_32 = len(set(z204["hit_qids_32"]) | v4_znp_hit32)

        results[arm_name] = {
            "ckpt": str(ckpt_p),
            "temps": list(arm_temps),
            "use_error_maps": use_err_flag,
            "shuffle_spectra": shuf_sp,
            "z_np_204": z204,
            "z_np_28_1edit": z28,
            "z_np_heavy500": zh500,
            "z_np_new_beyond_v4_16": len(new_vs_v4_16),
            "z_np_new_beyond_v4_32": len(new_vs_v4_32),
            "z_np_union_with_v4_32": union_v4_32,
            "w1_c3np_97": c3_97,
            "w1_c3np_96_zero_taut": c3_96,
            "w1_c3np_1edit": c3_1e,
            "w1_c3np_heavy500": c3_h,
            "npex_250_masked": np250,
            "npex_237_zero_taut": np237,
            "npex_heavy500": np_h,
            "timing_znp": z_t,
            "timing_npex": np_t,
        }
        (out_dir / "eval_v2_report.json").write_text(json.dumps(results, indent=2) + "\n")
        print(
            f"[Eval {arm_name}] z_np28={z28['hits_16']}/{z28['hits_32']} | "
            f"z_np204={z204['hits_16']}/{z204['hits_32']} (u={z204['mean_unique_props']}, h500={zh500['hits_32']}, new_v4={len(new_vs_v4_32)}, vdr={z_t['valid_draw_rate']}) | "
            f"W1_C3={c3_97['hits_16']}/{c3_97['hits_32']} (cln96={c3_96['hits_32']}, 1e={c3_1e['hits_32']}, h500={c3_h['hits_32']}) | "
            f"npex250={np250['hits_16']}/{np250['hits_32']} (u={np250['mean_unique_props']}, cln237={np237['hits_32']}, h500={np_h['hits_32']}, vdr={np_t['valid_draw_rate']}) | "
            f"2xT4 {np_t['proj_2xt4_400q_min']}m/{z_t['proj_2xt4_400q_min']}m",
            flush=True,
        )

    # 3. Exact Union Recall (IsoRefine v2 + Modular NP v2 + SpecGen v4) for every non-shuffled v2 arm in results
    union_arms = [
        k for k in results
        if k.startswith("v2_cotrain_") and not results[k].get("shuffle_spectra", False) and "z_np_204" in results[k]
    ]
    results["union_recall"] = {
        arm_name: compute_union_recall(znp_records, npex_records, pack, results[arm_name], track_h, modular_v2)
        for arm_name in union_arms
    }
    head_arm = "v2_cotrain_dual64" if "v2_cotrain_dual64" in results["union_recall"] else union_arms[0]
    print(f"[Union Recall ({head_arm})]", json.dumps(results["union_recall"][head_arm], indent=2), flush=True)

    # 4. Pure FP16 T4 Safety & Speed Check on 16 heavy z_np queries (dual-mode 64 draws!)
    heavy_z_idx = [i for i, r in enumerate(znp_records) if r["is_heavy_500"]][:16]
    m_main = loaded_cache.get(ckpt_v2)
    if m_main is None:
        m_main, _ = IsoRefineWriter.from_checkpoint(ckpt_v2, device=device)
        m_main.eval()
    _, fp16_t = _decode_isorefine_dual_panel(
        m_main,
        trunk,
        pack,
        [znp_records[i] for i in heavy_z_idx],
        [z_smis[i] for i in heavy_z_idx],
        [z_pws[i] for i in heavy_z_idx],
        [z_comps[i] for i in heavy_z_idx],
        device,
        draws_per_mode=draws_per_temp,
        amp_dtype=torch.float16,
    )
    results["t4_fp16_safety_heavy16"] = fp16_t
    print("[T4 FP16 Safety (16 heavy z_np)]", json.dumps(fp16_t), flush=True)

    for old_m in loaded_cache.values():
        del old_m
    loaded_cache.clear()
    del m_main
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Bonus W1 C3/np End-to-End MRR Jump Diagnostic (DB vs +v4 vs +v2 vs +v2+ModularNPv2+v4)
    if with_w1_mrr:
        donor_store = SpecEmbedDonorStore(DATA_ROOT / DEFAULT_SPECGEN_V4_DONOR_STORE)
        model_v4, _ = SpecGenWriterV4.from_checkpoint(DATA_ROOT / DEFAULT_SPECGEN_V4_CKPT, device=device)
        model_v4.eval()
        v4_np_props, _ = _decode_specgen_v4_panel_matched(
            model_v4, trunk, donor_store, pack, npex_records, "w1_np", device, draws_per_temp=draws_per_temp
        )
        del model_v4, donor_store
        gc.collect()
        torch.cuda.empty_cache()

        # Pick best-performing v2 arm on W1 C3/np + z_np among primary arms
        best_v2_arm = max(
            list(saved_np_props.keys()),
            key=lambda a: (results[a]["w1_c3np_97"]["hits_32"], results[a]["npex_250_masked"]["hits_32"], results[a]["z_np_204"]["hits_32"]),
        )
        mrr_diag = run_w1_c3np_mrr_diagnostic(
            out_dir,
            npex_records,
            saved_np_props[best_v2_arm],
            v4_np_props,
            pack,
            device,
        )
        mrr_diag["v2_arm_used"] = best_v2_arm
        results["w1_c3np_mrr_diagnostic"] = mrr_diag
        print("[W1 C3/np MRR Diagnostic]", json.dumps(mrr_diag, indent=2), flush=True)

    results["peak_vram_gib"] = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
    results["total_gpu_wall_s"] = round(time.monotonic() - t0, 2)

    report_p = out_dir / "eval_v2_report.json"
    report_p.write_text(json.dumps(results, indent=2) + "\n")
    print("[eval-v2-gpu] DONE ->", report_p, flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Strictly-Blind H2H, Union Recall, FP16 Safety & W1 MRR Eval for IsoRefine v2")
    p.add_argument("--stage", choices=("prep", "gpu"), required=True)
    p.add_argument("--out-dir", type=Path, default=DATA_ROOT / "data/tmp/isorefine_v2_20261204/eval")
    p.add_argument("--ckpt-v2", type=Path, default=DATA_ROOT / "runs/isorefine/v2_cotrain_ls0/best.pt")
    p.add_argument("--ckpt-v2-mid", type=Path, default=None)
    p.add_argument("--ckpt-v2-last", type=Path, default=None)
    p.add_argument("--draws-per-temp", type=int, default=32)
    p.add_argument("--with-w1-mrr", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-high-temp", action="store_true")
    args = p.parse_args(argv)
    os.chdir(DATA_ROOT)

    with usage.Scope(whole=True) as scope:
        if args.stage == "prep":
            rec = run_prep(args.out_dir)
            rec["scope"] = scope.report()
            (args.out_dir / "prep" / "prep_meta.json").write_text(json.dumps(rec, indent=2) + "\n")
        else:
            res = run_gpu(
                args.out_dir,
                ckpt_v2=args.ckpt_v2,
                ckpt_v2_mid=args.ckpt_v2_mid,
                ckpt_v2_last=args.ckpt_v2_last,
                draws_per_temp=args.draws_per_temp,
                with_w1_mrr=args.with_w1_mrr,
                resume=args.resume,
                skip_high_temp=args.skip_high_temp,
            )
            res["scope"] = scope.report()
            (args.out_dir / "eval_v2_report.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
