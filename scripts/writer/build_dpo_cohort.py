"""Build strictly V4-zero-exposure on-policy `FormulaConstrainedGrammar` DPO cohort for `analog_v5_24k`.

Selects NP-enriched V4-train molecules (asserting 0 key overlap with forbidden_keys, non-train pack
molecules, z_np, and NP500; never touching H2), samples 32 on-policy constrained rollouts per query
with frozen `analog_v5_24k`, extracts up to K_neg=6 hardest valid right-formula wrong-structure
rollouts (highest `writer_cond` log q), and saves a self-contained `cohort.npz` ready for fast
truth-anchored DPO + NLL fine-tuning.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.score import _cuda  # noqa: E402
from casmi.aligned.wdata import hypothesis_rows  # noqa: E402
from casmi.aligned.writer import evidence_fields  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.writer.dpo import (  # noqa: E402
    collect_v4_forbidden_keys,
    pad_canonical_sequences,
    select_v4_train_cohort,
)
from scripts.aligned.stage1_guided_decode import _fill_context_chunk, decode_panel  # noqa: E402

DEFAULT_RUN = DATA_ROOT / "data/tmp/writer_analog_20261124/runs/analog_v5_24k"
DEFAULT_PACK = DATA_ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_ANALOG_STORE = DATA_ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"


def _extract_hard_negatives(
    npz_path: Path,
    cohort: dict,
    vocab,
    max_len: int,
    *,
    k_neg: int = 6,
) -> tuple[list[int], list[np.ndarray], list[int], list[bool], dict]:
    """Extract canonical truth + up to `k_neg` hardest valid right-formula wrong-structure rollouts per query."""
    RDLogger.DisableLog("rdApp.*")
    tokens_voc = vocab.tokens
    eos_id, pad_id, bos_id = vocab.eos, vocab.pad, vocab.bos
    specials = {pad_id, bos_id, eos_id}

    def decode_row(row: np.ndarray) -> str:
        out = []
        for idx in row:
            iv = int(idx)
            if iv == eos_id:
                break
            if iv not in specials:
                out.append(tokens_voc[iv])
        return "".join(out)

    npz = np.load(npz_path)
    ids_all = npz["ids"]
    sc_all = npz["score_cond"]
    done_all = npz["done"]

    kept_q_idx: list[int] = []
    all_seqs: list[np.ndarray] = []
    all_owner: list[int] = []
    all_is_truth: list[bool] = []

    n_total_draws = 0
    n_valid_draws = 0
    n_truth_hits = 0
    neg_counts: list[int] = []

    for qi in range(len(cohort["qid"])):
        t_key = cohort["key"][qi]
        t_form = cohort["formula_str"][qi]
        t_tok = cohort["truth_tokens"][qi]
        if len(t_tok) == 0 or len(t_tok) > max_len - 2:
            continue

        ids_q = ids_all[qi]
        sc_q = sc_all[qi]
        done_q = done_all[qi]
        best_neg: dict[str, tuple[float, np.ndarray]] = {}
        smi_cache: dict[str, tuple[str | None, np.ndarray | None]] = {}
        hit_truth = False

        for di in range(len(done_q)):
            n_total_draws += 1
            if not done_q[di]:
                continue
            smi = decode_row(ids_q[di])
            cached = smi_cache.get(smi)
            if cached is None:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None and CalcMolFormula(mol) == t_form:
                    try:
                        ik = Chem.MolToInchiKey(mol)
                        key = ik[:14] if ik else None
                        can_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False) if key else None
                        enc = vocab.encode(can_smi) if can_smi else None
                        if enc is not None and 3 <= len(enc) <= max_len:
                            cached = (key, np.asarray(enc, dtype=np.int64))
                        else:
                            cached = (None, None)
                    except Exception:
                        cached = (None, None)
                else:
                    cached = (None, None)
                smi_cache[smi] = cached
            key, enc = cached
            if key is None or enc is None:
                continue
            n_valid_draws += 1
            if key == t_key:
                hit_truth = True
                continue
            sc = float(sc_q[di])
            prev = best_neg.get(key)
            if prev is None or sc > prev[0]:
                best_neg[key] = (sc, enc)

        if hit_truth:
            n_truth_hits += 1
        if not best_neg:
            continue
        ranked_neg = sorted(best_neg.values(), key=lambda x: x[0], reverse=True)[:k_neg]
        local_q = len(kept_q_idx)
        kept_q_idx.append(qi)
        all_seqs.append(t_tok)
        all_owner.append(local_q)
        all_is_truth.append(True)
        for _sc, neg_enc in ranked_neg:
            all_seqs.append(neg_enc)
            all_owner.append(local_q)
            all_is_truth.append(False)
        neg_counts.append(len(ranked_neg))

    stats = {
        "queries_sampled": len(cohort["qid"]),
        "queries_kept": len(kept_q_idx),
        "total_draws": n_total_draws,
        "valid_draws": n_valid_draws,
        "valid_rate": round(n_valid_draws / max(n_total_draws, 1), 4),
        "truth_hit_queries": n_truth_hits,
        "mean_negs_per_query": round(float(np.mean(neg_counts)), 2) if neg_counts else 0.0,
        "total_candidates": len(all_seqs),
    }
    return kept_q_idx, all_seqs, all_owner, all_is_truth, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--analog-store", type=Path, default=DEFAULT_ANALOG_STORE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-heavy", type=int, default=1800)
    ap.add_argument("--n-medium", type=int, default=600)
    ap.add_argument("--draws", type=int, default=32)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--q-batch", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.05)
    ap.add_argument("--k-neg", type=int, default=6)
    ap.add_argument("--single-scan-prob", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store)
    forbidden = collect_v4_forbidden_keys(DATA_ROOT, pack, args.analog_store)
    model, state, _ = _cuda(args.run)

    with usage.Scope() as scope:
        cohort = select_v4_train_cohort(
            pack,
            an_store,
            forbidden,
            n_heavy=args.n_heavy,
            n_medium=args.n_medium,
            max_canon_len=model.config.max_len - 2,
            max_spectra=model.config.spectra,
            single_scan_prob=args.single_scan_prob,
            seed=args.seed,
        )
        print(
            f"[COHORT] selected {len(cohort['qid'])} V4-clean train mols "
            f"(heavy={cohort['n_heavy']}, med={cohort['n_medium']}), overlaps={cohort['overlap_report']}",
            flush=True,
        )

        # Sample on-policy FormulaConstrainedGrammar rollouts from frozen analog_v5_24k
        rollout_dir = args.out / "rollouts"
        rollout_dir.mkdir(parents=True, exist_ok=True)
        ws_cache: dict = {}
        with torch.inference_mode():
            dec_stats = decode_panel(
                model,
                pack.vocab,
                pack,
                pack,
                cohort["qid"],
                cohort["formula"],
                cohort["spectra"],
                [0.0],
                args.draws,
                args.width,
                args.q_batch,
                rollout_dir,
                "v4train",
                ws_cache,
                an_store=an_store,
                an_list=cohort["an_list"],
                prior_on_w0=False,
                seed=args.seed,
                grouped_cross=True,
                strict_smiles="constrained",
                temperature=args.temperature,
                group_formula_size=True,
            )
            for k in list(ws_cache):
                if isinstance(k, tuple) and k[0] == "gws":
                    ws_cache.pop(k).close()
        del model
        torch.cuda.empty_cache()

        npz_path = rollout_dir / "v4train_w0p00.npz"
        kept_q_idx, all_seqs, all_owner, all_is_truth, ext_stats = _extract_hard_negatives(
            npz_path, cohort, pack.vocab, state["config"]["max_len"], k_neg=args.k_neg
        )
        print(f"[EXTRACT] {ext_stats}", flush=True)

        # Pack exact evidence & analog context for kept queries
        from casmi.aligned import writer as wmod

        cfg = wmod.config_of(state["config"])
        fields = evidence_fields(cfg)
        kept_formula = cohort["formula"][kept_q_idx]
        kept_spectra = [cohort["spectra"][i] for i in kept_q_idx]
        kept_an = [cohort["an_list"][i] for i in kept_q_idx]
        kept_qid = cohort["qid"][kept_q_idx]
        kept_dev = cohort["fit_dev"][kept_q_idx]

        rows = hypothesis_rows(pack, cfg, kept_spectra, kept_formula)
        ctx_np = _fill_context_chunk(rows, cfg, kept_formula, an_store, kept_an, pack)

        tokens = pad_canonical_sequences(all_seqs, pack.vocab, cfg.max_len)
        payload: dict[str, np.ndarray] = {
            "qid": kept_qid.astype(np.int64),
            "formula": kept_formula.astype(np.int64),
            "fit_dev": kept_dev.astype(bool),
            "tokens": tokens,
            "owner": np.asarray(all_owner, dtype=np.int32),
            "is_truth": np.asarray(all_is_truth, dtype=bool),
        }
        for k in fields:
            payload[k] = rows[k]
        for k in ("p_analog", "c_tok", "c_formula", "c_feat"):
            payload[k] = ctx_np[k]

        cohort_path = args.out / "cohort.npz"
        np.savez(cohort_path, **payload)
        # Clean up raw rollout archive once extracted to save disk
        npz_path.unlink(missing_ok=True)

    summary = {
        "run": str(args.run),
        "cohort_path": str(args.out / "cohort.npz"),
        "overlap_report": cohort["overlap_report"],
        "n_heavy": cohort["n_heavy"],
        "n_medium": cohort["n_medium"],
        "decode_stats": dec_stats,
        "extract_stats": ext_stats,
        "dev_queries": int(kept_dev.sum()),
        "train_queries": int((~kept_dev).sum()),
        "seconds": round(time.monotonic() - t0, 2),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "scope": scope.report(),
    }
    (args.out / "cohort_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
