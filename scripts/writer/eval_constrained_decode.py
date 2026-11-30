"""CPU evaluation of Phase 1 constrained-decoding `.npz` archives.

Computes per-mode, per-panel:
  - Exact failure taxonomy (valid exact-formula, wrong H hi/lo, kekulize, unclosed ring, bad paren,
    valence, dead-end / -inf, incomplete)
  - Valid-formula yield (%) at @64, @128, @512
  - Unique right-formula structure (IK14) yield per query at @64, @128, @512
  - Exact ground-truth recall at @64, @128, @512 (by draw prefix AND ranked by writer_cond)
  - Gen MRR@25 (under writer_cond)
  - Speed (ms/query) from `bench_summary.json`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.chem import metric_key_mol, parse_formula  # noqa: E402
from casmi.compile_cache import grant  # noqa: E402
from casmi.structure.skeleton import skeleton_digest  # noqa: E402

DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"


def _eval_chunk(args: tuple) -> list[dict]:
    RDLogger.DisableLog("rdApp.*")
    tokens, eos_id, pad_id, bos_id, chunk_rows = args
    specials = {pad_id, bos_id, eos_id}

    def decode_row(row: np.ndarray) -> str:
        out = []
        for idx in row:
            iv = int(idx)
            if iv == eos_id:
                break
            if iv not in specials:
                out.append(tokens[iv])
        return "".join(out)

    results = []
    for qid, truth_smiles, truth_key, target_formula, ids_q, sc_q, done_q in chunk_rows:
        target_h = parse_formula(target_formula).get("H", 0)
        t_skel = skeleton_digest(truth_smiles)
        n_draws = len(done_q)
        counts = {
            "ok": 0, "wrong_h_hi": 0, "wrong_h_lo": 0, "wrong_heavy": 0,
            "kekulize": 0, "unclosed_ring": 0, "bad_paren": 0, "valence": 0,
            "dead_end": 0, "incomplete": 0, "other_parse": 0,
        }
        # Deduplicate strings within query to avoid repeated RDKit calls!
        smi_cache: dict[str, tuple[str, str | None]] = {}
        draw_keys: list[str | None] = [None] * n_draws
        for di in range(n_draws):
            if not done_q[di]:
                if not np.isfinite(sc_q[di]):
                    counts["dead_end"] += 1
                else:
                    counts["incomplete"] += 1
                continue
            smi = decode_row(ids_q[di])
            cached = smi_cache.get(smi)
            if cached is None:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    mf = CalcMolFormula(mol)
                    if mf == target_formula:
                        try:
                            if skeleton_digest(smi) == t_skel:
                                key = metric_key_mol(mol)
                            else:
                                ik = Chem.MolToInchiKey(mol)
                                key = ik[:14] if ik else None
                        except Exception:
                            key = None
                        cached = ("ok", key) if key else ("kekulize", None)
                    else:
                        pf = parse_formula(mf)
                        tf = parse_formula(target_formula)
                        if {k: v for k, v in pf.items() if k != "H"} != {k: v for k, v in tf.items() if k != "H"}:
                            cached = ("wrong_heavy", None)
                        elif pf.get("H", 0) > target_h:
                            cached = ("wrong_h_hi", None)
                        else:
                            cached = ("wrong_h_lo", None)
                else:
                    if smi.count("(") != smi.count(")"):
                        cached = ("bad_paren", None)
                    else:
                        m2 = Chem.MolFromSmiles(smi, sanitize=False)
                        if m2 is None:
                            cached = ("unclosed_ring", None)
                        else:
                            try:
                                Chem.SanitizeMol(m2)
                                cached = ("other_parse", None)
                            except Exception as e:
                                msg = str(e).lower()
                                if "kekul" in msg or "aromatic" in msg:
                                    cached = ("kekulize", None)
                                elif "valence" in msg:
                                    cached = ("valence", None)
                                else:
                                    cached = ("other_parse", None)
                smi_cache[smi] = cached
            status, key = cached
            counts[status] += 1
            draw_keys[di] = key

        # Prefix metrics at @64, @128, @512
        prefix_metrics = {}
        for k in (64, 128, 512):
            kk = min(k, n_draws)
            sub_keys = [x for x in draw_keys[:kk] if x is not None]
            uniq = set(sub_keys)
            prefix_metrics[f"valid@{k}"] = len(sub_keys) / max(kk, 1)
            prefix_metrics[f"uniq@{k}"] = len(uniq)
            prefix_metrics[f"hit@{k}"] = int(truth_key in uniq)

        # Ranked MRR@25 by best writer_cond score per unique right-formula key
        best_score: dict[str, float] = {}
        for di in range(n_draws):
            key = draw_keys[di]
            if key is None:
                continue
            s = float(sc_q[di])
            prev = best_score.get(key)
            if prev is None or s > prev:
                best_score[key] = s
        ranked = sorted(best_score.items(), key=lambda kv: kv[1], reverse=True)
        rr25 = 0.0
        for rank, (k, _) in enumerate(ranked[:25], start=1):
            if k == truth_key:
                rr25 = 1.0 / rank
                break
        results.append({
            "qid": int(qid),
            "truth_key": truth_key,
            "formula": target_formula,
            "counts": counts,
            "rr25": rr25,
            **prefix_metrics,
        })
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--panels", default="z_np,np500")
    ap.add_argument("--modes", default="none,grammar,constrained")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    t0 = time.monotonic()
    pack = WriterPack(args.pack)
    vocab = pack.vocab
    workers = args.workers if args.workers > 0 else min(grant(), 8)
    bench_summary = json.loads((args.dir / "bench_summary.json").read_text()) if (args.dir / "bench_summary.json").exists() else {}

    panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    summary: dict = {"dir": str(args.dir), "workers": workers, "results": {}}

    with usage.Scope() as scope, ProcessPoolExecutor(max_workers=workers) as pool:
        for pname in panels:
            meta = pl.read_parquet(args.dir / f"{pname}_meta.parquet")
            qids = meta["qid"].to_list()
            truth_smiles = meta["smiles"].to_list()
            truth_keys = meta["key"].to_list()
            formulas = meta["formula"].to_list()
            summary["results"][pname] = {}

            for mode in modes:
                npz_path = args.dir / mode / f"{pname}_w0p00.npz"
                if not npz_path.exists():
                    continue
                npz = np.load(npz_path)
                ids = npz["ids"]
                sc = npz["score_cond"]
                done = npz["done"]
                n_q = len(qids)
                chunk_size = max(1, (n_q + workers * 4 - 1) // (workers * 4))
                tasks = []
                for a in range(0, n_q, chunk_size):
                    z = min(a + chunk_size, n_q)
                    rows = [
                        (qids[i], truth_smiles[i], truth_keys[i], formulas[i], ids[i], sc[i], done[i])
                        for i in range(a, z)
                    ]
                    tasks.append((vocab.tokens, vocab.eos, vocab.pad, vocab.bos, rows))
                per_q = [item for part in pool.map(_eval_chunk, tasks) for item in part]

                tot_counts: dict[str, int] = {}
                for r in per_q:
                    for k, v in r["counts"].items():
                        tot_counts[k] = tot_counts.get(k, 0) + v
                tot_draws = sum(tot_counts.values())
                taxonomy = {k: round(100.0 * v / max(tot_draws, 1), 2) for k, v in tot_counts.items()}

                ms_per_q = (
                    bench_summary.get("modes", {})
                    .get(mode, {})
                    .get(pname, {})
                    .get("arms", {})
                    .get(f"{pname}_w0p00", {})
                    .get("ms_per_query")
                )
                row_sum = {
                    "n": n_q,
                    "ms_per_query": round(ms_per_q, 2) if ms_per_q is not None else None,
                    "valid@64": round(100.0 * float(np.mean([r["valid@64"] for r in per_q])), 2),
                    "valid@128": round(100.0 * float(np.mean([r["valid@128"] for r in per_q])), 2),
                    "valid@512": round(100.0 * float(np.mean([r["valid@512"] for r in per_q])), 2),
                    "uniq@64": round(float(np.mean([r["uniq@64"] for r in per_q])), 2),
                    "uniq@128": round(float(np.mean([r["uniq@128"] for r in per_q])), 2),
                    "uniq@512": round(float(np.mean([r["uniq@512"] for r in per_q])), 2),
                    "hits@64": int(sum(r["hit@64"] for r in per_q)),
                    "hits@128": int(sum(r["hit@128"] for r in per_q)),
                    "hits@512": int(sum(r["hit@512"] for r in per_q)),
                    "recall@64": round(100.0 * float(np.mean([r["hit@64"] for r in per_q])), 2),
                    "recall@128": round(100.0 * float(np.mean([r["hit@128"] for r in per_q])), 2),
                    "recall@512": round(100.0 * float(np.mean([r["hit@512"] for r in per_q])), 2),
                    "gen_mrr25": round(float(np.mean([r["rr25"] for r in per_q])), 5),
                    "taxonomy_pct": taxonomy,
                }
                summary["results"][pname][mode] = row_sum
                # Save per-query parquet for paired rescue/loss analysis
                pl.DataFrame([
                    {k: v for k, v in r.items() if k != "counts"}
                    for r in per_q
                ]).write_parquet(args.dir / mode / f"{pname}_eval.parquet")

    summary["seconds"] = time.monotonic() - t0
    summary["scope"] = scope.report()
    (args.dir / "eval_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
