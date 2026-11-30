"""Teacher-forced `truth log q` collapse audit: baseline `analog_v5_24k` vs DPO checkpoint on `z_np` misses.

Evaluates exact EOS-inclusive `log q(y | S, f)` on the `z_np` miss bags (`1 truth + top-16
FormulaConstrainedGrammar decoys`) for both the reference `analog_v5_24k` and a DPO checkpoint,
measuring median `truth log q`, median `truth - max(decoy)` gap, truth Top-1, and MRR@17.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.preference import CanonicalReader, QueryEncoder  # noqa: E402
from casmi.aligned.score import _cuda  # noqa: E402
from casmi.aligned.wdata import hypothesis_rows  # noqa: E402
from casmi.aligned.writer import evidence_fields  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.writer.dpo import pad_canonical_sequences  # noqa: E402
from scripts.aligned.stage1_guided_decode import (  # noqa: E402
    _fill_context_chunk,
    _load_analog_list,
    _load_clean_z,
)

DEFAULT_PACK = DATA_ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_ANALOG_STORE = DATA_ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"
DEFAULT_BASE = DATA_ROOT / "data/tmp/writer_analog_20261124/runs/analog_v5_24k"
DEFAULT_GH16 = DATA_ROOT / "data/tmp/c3_writer_dpo_20261130/gate1/z_np_constrained_v2_goodhart16.parquet"


@torch.no_grad()
def _score_model(
    run_dir: Path,
    pack: WriterPack,
    an_store: AnalogStore,
    an_store_dir: Path,
    gh_df: pl.DataFrame,
) -> dict:
    RDLogger.DisableLog("rdApp.*")
    model, state, _ = _cuda(run_dir)
    device = next(model.parameters()).device
    cfg = model.config
    vocab = pack.vocab

    qids_all, form_all, spec_all, meta_all = _load_clean_z(pack, cfg.spectra)
    z_mask = (meta_all["pool"] == "z_np").to_numpy()
    z_idx = np.flatnonzero(z_mask)
    z_qids = qids_all[z_idx]
    z_form = form_all[z_idx]
    z_spec = [spec_all[int(i)] for i in z_idx]
    z_an = _load_analog_list(an_store_dir, "clean_z", "mixed", z_qids)
    qid_to_pos = {int(q): i for i, q in enumerate(z_qids.tolist())}

    # Encode all z_np queries once
    fields = evidence_fields(cfg)
    rows = hypothesis_rows(pack, cfg, z_spec, z_form)
    ctx_np = _fill_context_chunk(rows, cfg, z_form, an_store, z_an, pack)
    ev_t = {k: torch.from_numpy(rows[k]).to(device) for k in fields}
    for k in ("p_analog", "c_tok", "c_formula", "c_feat"):
        ev_t[k] = torch.from_numpy(ctx_np[k]).to(device)
    form_t = torch.from_numpy(z_form).to(device)

    encoder = QueryEncoder(model)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        cached = encoder(form_t, ev_t)
    reader = CanonicalReader(model, encoded=True)

    # Canonicalize & encode all rows in gh_df
    valid_rows = []
    seqs = []
    owners = []
    is_truth = []
    qids_row = []

    for r in gh_df.iter_rows(named=True):
        qid = int(r["qid"])
        pos = qid_to_pos.get(qid)
        if pos is None:
            continue
        mol = Chem.MolFromSmiles(r["smiles"])
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        enc = vocab.encode(can)
        if enc is None or len(enc) > cfg.max_len:
            continue
        valid_rows.append(r)
        seqs.append(np.asarray(enc, dtype=np.int64))
        owners.append(pos)
        is_truth.append(bool(r["is_true"]))
        qids_row.append(qid)

    tok_arr = pad_canonical_sequences(seqs, vocab, cfg.max_len)
    tok_t = torch.from_numpy(tok_arr).to(device)
    own_t = torch.tensor(owners, dtype=torch.int64, device=device)

    scores = np.empty(len(seqs), dtype=np.float64)
    bs = 128
    for a in range(0, len(seqs), bs):
        z = min(a + bs, len(seqs))
        q_u, inv = torch.unique(own_t[a:z], return_inverse=True)
        ev_b = tuple(m[q_u] for m in cached)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            terms = reader(tok_t[a:z], inv, form_t[q_u], ev_b)
        scores[a:z] = terms[:, 0].float().cpu().numpy()

    del model, cached
    torch.cuda.empty_cache()

    res_df = pl.DataFrame({"qid": qids_row, "is_true": is_truth, "log_q": scores})
    truth_lqs, best_d_lqs, gaps, ranks = [], [], [], []
    for _qid, g in res_df.group_by("qid", maintain_order=True):
        t_vals = g.filter(pl.col("is_true"))["log_q"].to_numpy()
        d_vals = g.filter(~pl.col("is_true"))["log_q"].to_numpy()
        if len(t_vals) == 0 or len(d_vals) == 0:
            continue
        t_v = float(t_vals[0])
        b_d = float(d_vals.max())
        truth_lqs.append(t_v)
        best_d_lqs.append(b_d)
        gaps.append(t_v - b_d)
        ranks.append(1 + int((d_vals > t_v).sum()))

    ranks_np = np.asarray(ranks, dtype=np.float64)
    return {
        "run": str(run_dir),
        "step": int(state.get("step", -1)),
        "n_misses": len(ranks),
        "med_truth_logq": round(float(np.median(truth_lqs)), 3),
        "med_best_decoy_logq": round(float(np.median(best_d_lqs)), 3),
        "med_gap_nats": round(float(np.median(gaps)), 3),
        "mean_gap_nats": round(float(np.mean(gaps)), 3),
        "truth_top1": round(float((ranks_np == 1).mean()), 4),
        "truth_top3": round(float((ranks_np <= 3).mean()), 4),
        "truth_mrr17": round(float(np.mean(1.0 / ranks_np)), 5),
        "med_truth_rank": round(float(np.median(ranks_np)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--dpo", type=Path, required=True)
    ap.add_argument("--gh16", type=Path, default=DEFAULT_GH16)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--analog-store", type=Path, default=DEFAULT_ANALOG_STORE)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store)
    gh_df = pl.read_parquet(args.gh16)

    with usage.Scope() as scope:
        base_res = _score_model(args.base, pack, an_store, args.analog_store, gh_df)
        dpo_res = _score_model(args.dpo, pack, an_store, args.analog_store, gh_df)

    report = {
        "base": base_res,
        "dpo": dpo_res,
        "delta_med_gap_nats": round(dpo_res["med_gap_nats"] - base_res["med_gap_nats"], 3),
        "delta_med_truth_logq": round(dpo_res["med_truth_logq"] - base_res["med_truth_logq"], 3),
        "delta_truth_mrr17": round(dpo_res["truth_mrr17"] - base_res["truth_mrr17"], 5),
        "seconds": round(time.monotonic() - t0, 2),
        "scope": scope.report(),
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
