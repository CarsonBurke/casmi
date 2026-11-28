"""Test a same-formula re-edit on W1 at 16 first-pass plus 32 second-pass draws."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt, usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.score import Candidates, _cuda  # noqa: E402
from casmi.aligned.specrefine.admission import ANALOG, CHECKPOINT, PACK  # noqa: E402
from casmi.aligned.specrefine.eval import paired_difference, resolve_draws  # noqa: E402
from casmi.chem import morgan_cache, pack_morgan  # noqa: E402
from casmi.compile_cache import pool_size  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402
from casmi.device import inference_autocast_dtype  # noqa: E402
from casmi.e2s.evaluate import SPLIT_QUERIES  # noqa: E402
from casmi.inverse.annotate import formula_counts  # noqa: E402
from casmi.queries import read_queries  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.structure.graph import graph_cache  # noqa: E402
from scripts.aligned import w1_c3_rescue as w1  # noqa: E402
from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16, _simulate_db_seed_bank  # noqa: E402
from scripts.aligned.stage1_guided_decode import _load_analog_list  # noqa: E402

FIRST = 16
SECOND = 32
CUT = 0.60


def prepare(base, out, workers):
    drafts = base / str(FIRST) / "blind_top3_canon.parquet"
    roster = base / "w1_rescue_meta.parquet"
    qids = pl.read_parquet(roster, columns=["qid", "cohort"]).filter(cohort="parent_absent").select("qid")
    # Freeze the seed and all eligibility using round-1 scores alone.
    top = (pl.scan_parquet(drafts).select("qid", "ik14", "smiles", "formula", "writer_canon")
           .join(qids.lazy(), on="qid", how="semi").filter(pl.col("writer_canon").is_finite())
           .sort(["qid", "writer_canon", "ik14"], descending=[False, True, False])
           .unique("qid", maintain_order=True).collect())
    cand = Candidates(base / str(FIRST) / "rescore_cands/blind_top3")
    locations = cand.rows(top["ik14"])
    sp = cand.sp[locations]
    length = cand.off[sp + 1] - cand.off[sp]
    top = top.filter(pl.Series(cand.canonical[locations] & (length <= 128)))
    vocab = Vocab(cand.vocab)
    records = cand.rows(top["ik14"])
    first_sp = cand.sp[records]
    spellings = [vocab.decode(cand.tok[cand.off[i]:cand.off[i + 1]]) for i in first_sp]
    unique = pl.Series("smiles", spellings).unique(maintain_order=True)
    rows = graph_cache().rows(unique, workers=pool_size(workers))
    mapped = unique.to_frame().with_columns(graph_row=pl.Series(rows))
    top = top.with_columns(packed_smiles=pl.Series(spellings)).join(
        mapped, left_on="packed_smiles", right_on="smiles", how="left", validate="m:1", maintain_order="left",
    )
    out.mkdir(parents=True, exist_ok=True)
    top.write_parquet(out / "drafts.parquet")
    receipt.write(out / "drafts.json", receipt.receipt(
        {"round1_scores": drafts, "roster": roster}, {"drafts": len(top), "truth_filters": 0, "prefix": FIRST},
    ) | {"output": receipt.file_digest(out / "drafts.parquet")})


def draw(base, out, q_batch):
    use_expandable_segments()
    meta = json.loads((out / "drafts.json").read_text())
    path = out / "drafts.parquet"
    if receipt.file_digest(path) != meta["output"]:
        raise ValueError("the frozen round-1 draft roster changed")
    top = pl.read_parquet(path)
    pack, bank = WriterPack(PACK), AnalogStore(ANALOG)
    cand = Candidates(base / str(FIRST) / "rescore_cands/blind_top3")
    qids = top["qid"].to_numpy()
    unique = top.unique("ik14", maintain_order=True)
    keys = unique["ik14"].to_list()
    cand_rows = cand.rows(unique["ik14"])
    formula = cand.formula[cand_rows]
    idx = {key: i for i, key in enumerate(keys)}
    route = np.array([idx[k] for k in top["ik14"]])
    mols = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    bags = {int(m): (int(q), np.asarray(s, dtype=np.int64)[:9])
            for m, q, s in pack.queries.filter(set="eval").select("mol_id", "qid", "spectra").iter_rows()}
    scans = [bags[mols[q]][1] for q in qids]
    aq = np.array([bags[mols[q]][0] for q in qids], dtype=np.int64)
    neighbors = _load_analog_list(ANALOG, "eval", "mixed", aq)
    model, _, device = _cuda(CHECKPOINT.parent)
    dtype = inference_autocast_dtype(device, fp32=False)
    if dtype is not None:
        _cast_decoder_bf16(model, dtype)
    with usage.Scope() as scope, torch.inference_mode():
        seed_bank = _simulate_db_seed_bank(keys, {}, cand, w1.DEFAULT_TEACHER_CKPT, device,
                                          inputs=(cand_rows, formula, unique["graph_row"].to_numpy(),
                                                  SpectrumStore().adducts))
        ids, _, complete, _ = w1._decode_slices(
            model, pack.vocab, pack, qids, scans, bank, neighbors, [formula[route]],
            ["db1"], [[[int(i)] for i in route]], seed_bank, cand, SECOND, q_batch, "reedit",
        )
    np.savez(out / "reedit.npz", qids=qids, ids=ids, done=complete, formula=formula[route])
    receipt.write(out / "reedit.json", receipt.receipt(
        {"drafts": path, "writer": CHECKPOINT, "teacher": w1.DEFAULT_TEACHER_CKPT},
        {"second_draws": SECOND, "scope": scope.report()},
    ) | {"output": receipt.file_digest(out / "reedit.npz")})


def read(base, out, workers):
    pack = WriterPack(PACK)
    labels = pl.read_parquet(base / "w1_rescue_meta.parquet", columns=["qid", "truth_smiles", "truth_key"])
    drafts = pl.read_parquet(out / "drafts.parquet")
    first = pl.read_parquet(base / "blind_top3_prefix.parquet")
    path = out / "reedit.npz"
    stamp = json.loads((out / "reedit.json").read_text())
    if receipt.file_digest(path) != stamp["output"]:
        raise ValueError("the re-edit tape changed")
    with np.load(path, allow_pickle=False) as tape:
        qids, ids, done, formula = tape["qids"], tape["ids"], tape["done"], tape["formula"]
    ids[~done] = pack.vocab.pad
    inv, table = resolve_draws(pack.vocab, ids, pool_size(workers))
    ledger = (
        pl.DataFrame({"qid": qids}).join(drafts.select("qid", "smiles"), on="qid", validate="1:1")
        .join(labels, on="qid", validate="1:1").join(first, on="qid", validate="1:1", maintain_order="left")
    )
    if ledger["qid"].to_list() != qids.tolist():
        raise ValueError("draft tape and round-1 ledger disagree")
    fp = morgan_cache()
    physical = pl.Series(ledger["smiles"].to_list() + ledger["truth_smiles"].to_list())
    found = fp.rows(physical, workers=pool_size(workers))
    on, _, off = fp.arrays()
    bits = pack_morgan(on, off, found)
    lhs, rhs = bits[:len(ledger)], bits[len(ledger):]
    similarity = (np.bitwise_count(lhs & rhs).sum(1) /
                  np.maximum(np.bitwise_count(lhs | rhs).sum(1), 1))
    key = np.asarray([item[0] for item in table])[inv]
    same_formula = (formula_counts([item[2] for item in table])[inv] == formula[:, None, :]).all(-1)
    exact = ((key == ledger["truth_key"].str.slice(0, 14).to_numpy()[:, None]) & same_formula).any(1)
    report = {}
    ledger = ledger.with_columns(tanimoto=pl.Series(similarity), reedit_hit=pl.Series(exact))
    near = ledger.filter(~pl.col(f"recall_{FIRST}") & (pl.col("tanimoto") >= CUT))
    for name, subset in (("strict", near), ("disjoint", near.filter("disjoint"))):
        if subset.height:
            control = subset[f"recall_{FIRST + SECOND}"].to_numpy()
            edited = subset["reedit_hit"].to_numpy()
            report[name] = {"n": len(subset), "one_shot_hits": int(control.sum()), "reedit_hits": int(edited.sum()),
                            **paired_difference(control, edited, np.random.default_rng(0))}
    ledger.select("qid", "disjoint", "tanimoto", f"recall_{FIRST}", f"recall_{FIRST + SECOND}", "reedit_hit").write_parquet(
        out / "per_query.parquet",
    )
    receipt.write(out / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "draw", "read"))
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--q-batch", type=int, default=16)
    args = ap.parse_args()
    if args.stage == "draw":
        draw(args.base, args.out, args.q_batch)
    elif args.stage == "prepare":
        prepare(args.base, args.out, args.workers)
    else:
        read(args.base, args.out, args.workers)


if __name__ == "__main__":
    main()
