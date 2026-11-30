"""Run strictly blind FormulaHead (±20 ppm) on NP500-right, NP500-perm, H1, enveda-input
and pure-spectral inv_v3_frag wide-pool audit on H1 (top-6000 per query).

Strict zero-leak, zero-pc_sids, zero-H2 contract.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.aligned.pack import PEAKS_LOSSLESS, FormulaIndex  # noqa: E402
from casmi.aligned.writer import Writer, config_of  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402
from casmi.inverse.score import load_inverse, score_candidates  # noqa: E402
from casmi.queries import read_queries  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.v8_unify.formula_recall import score_formula_head_blind  # noqa: E402
from scripts.aligned.stage1_guided_decode import _external_acquired  # noqa: E402

CKPT_V5 = ROOT / "data/tmp/writer_analog_20261124/runs/analog_v5_24k/best.pt"
WPACK_DIR = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
H1_INV_CKPT = ROOT / "data/tmp/lead/h1e2e/run/tree/data/models/inverse.pt"
H1_RANKED = ROOT / "data/tmp/lead/h1e2e/run/tree/writer/work/ranked.parquet"
H1_QUERIES = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/input/test/queries.parquet"
H1_STORE = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/input/test/spectra_store"
NP500_BLIND = ROOT / "data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-blind"
ENVEDA_Q = ROOT / "data/bench/fresh/v1/enveda-input/input/queries.parquet"
ENVEDA_STORE = ROOT / "data/bench/fresh/v1/enveda-input/input/spectra_store"
OUT_DIR = ROOT / "data/tmp/formula_recall_20261129"


def _load_external_panel(queries_path: Path, store_path: Path, vocab: Vocab, peaks_cap: int, max_spectra: int):
    qdf = read_queries(queries_path).sort("qid")
    sp_store = SpectrumStore(store_path)
    raw = [np.asarray(x, np.int64)[:max_spectra] for x in qdf["spectra"].to_list()]
    acq, spectra = _external_acquired(sp_store, raw, vocab, peaks=peaks_cap)
    qids = qdf["qid"].to_numpy().astype(np.int64)
    return acq, qids, spectra


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    with usage.Scope() as scope:
        # --- PART 1: FormulaHead (±20 ppm, strictly blind) ---
        print("[1/2] Loading analog_v5_24k + FormulaIndex...", flush=True)
        state = torch.load(CKPT_V5, map_location=device, weights_only=False)
        vocab = Vocab(tuple(state["vocab"]))
        model = Writer(config_of(state["config"]), vocab).to(device).eval()
        model.load_state_dict(state["model"])
        fidx = FormulaIndex(WPACK_DIR)
        peaks_cap = PEAKS_LOSSLESS if model.config.lossless else 118
        max_sp = model.config.spectra

        panels = [
            ("np500_right", NP500_BLIND / "right/queries.parquet", NP500_BLIND / "right/spectra_store"),
            ("np500_perm", NP500_BLIND / "perm/queries.parquet", NP500_BLIND / "perm/spectra_store"),
            ("h1", H1_QUERIES, H1_STORE),
            ("enveda_input", ENVEDA_Q, ENVEDA_STORE),
        ]
        fh_stats = {}
        for name, qp, sp in panels:
            tp = time.perf_counter()
            acq, qids, spectra = _load_external_panel(qp, sp, vocab, peaks_cap, max_sp)
            fh_df = score_formula_head_blind(
                model, acq, fidx, qids, spectra,
                tol_ppm=20.0, tol_min_da=0.005, max_cands=512, top_k=10, device=device,
            )
            out_p = OUT_DIR / f"fh_{name}.parquet"
            fh_df.write_parquet(out_p)
            dt = time.perf_counter() - tp
            fh_stats[name] = {"queries": int(len(qids)), "rows": int(fh_df.height), "sec": round(dt, 2)}
            print(f"  FormulaHead {name}: {len(qids)}q -> {fh_df.height} rows in {dt:.2f}s", flush=True)

        del model, state
        torch.cuda.empty_cache()

        # --- PART 2: H1 Wide-Pool Pure-Spectral inv_v3_frag Audit (top-6000 per qid) ---
        print("[2/2] Running pure-spectral inv_v3_frag on H1 top-6000 wide pool...", flush=True)
        t_h1 = time.perf_counter()
        h1_ranked = pl.read_parquet(H1_RANKED)
        h1_top6k = (
            h1_ranked.sort(["qid", "score", "ik14"], descending=[False, True, False])
            .group_by("qid", maintain_order=True)
            .head(6000)
        )
        h1_q = read_queries(H1_QUERIES).sort("qid").cast({"qid": h1_top6k.schema["qid"]})
        h1_sp = SpectrumStore(H1_STORE)
        inv_model, inv_cfg = load_inverse(H1_INV_CKPT, device, unseen_lib="unknown")
        inv_scores = score_candidates(
            inv_model, inv_cfg,
            h1_top6k.select("qid", "ik14", "smiles", "formula"),
            h1_q, h1_sp, device, workers=4,
        )
        inv_out = OUT_DIR / "h1_top6k_inv_v3.parquet"
        h1_top6k.join(inv_scores, on=["qid", "ik14"], how="left", validate="1:1").write_parquet(inv_out)
        dt_h1 = time.perf_counter() - t_h1
        print(f"  H1 top6k inv_v3_frag: {h1_top6k.height} rows in {dt_h1:.2f}s -> {inv_out}", flush=True)

    summary = {
        "total_sec": round(time.perf_counter() - t0, 2),
        "scope": scope.as_dict(),
        "fh_stats": fh_stats,
        "h1_top6k_rows": int(h1_top6k.height),
        "h1_top6k_sec": round(dt_h1, 2),
    }
    (OUT_DIR / "eval_gpu_receipt.json").write_text(json.dumps(summary, indent=2))
    print("DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
