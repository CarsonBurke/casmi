"""Run the fixed-budget W1 writer formula experiment on the signed ABSENT prefix."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt

DATA = Path("data")
TMP = DATA / "tmp"
OUT = TMP / "c3_open_20261126/w1"
GATE = TMP / "c3_w1_absent_replay_20261125/gate"
PAIR = TMP / "iso_unified_20261124/w1-pair"
WRITER = TMP / "writer_analog_20261124"
PACK = WRITER / "wpack2_p128_guarded"
ANALOG = WRITER / "analog_store_v4_clean"
RUN = WRITER / "runs/analog_v4_24k"
SPECTRA = DATA / "corpus/spectra_store"
FIT = TMP / "c3_formula_fit_20261125"
WIDTH = 16
FIVE = 5
Q_BATCH = 32
N_ROUTE = 550


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def signed(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"signed input changed: {path}")
    return path


def seal(dest: Path, inputs: dict[str, Path], config: dict, name: str) -> None:
    meta = receipt.receipt(inputs, config)
    meta["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(dest.iterdir()) if p.is_file()}
    receipt.write(dest / name, meta)


def route() -> None:
    dest = OUT / "route"
    dest.mkdir(parents=True)
    gate = GATE / "gate.json"
    built = PAIR / "shared/build.json"
    scores = signed(GATE / "queries.parquet", read(gate)["outputs"]["queries.parquet"])
    physical = signed(built.with_name("queries.parquet"), read(built)["outputs"]["queries.parquet"])
    q = pl.read_parquet(physical)
    ranked = (pl.read_parquet(scores).filter(pl.col("p_absent").is_finite())
              .sort(["p_absent", "qid"], descending=[True, False]).head(N_ROUTE))
    q = ranked.join(q, on="qid", validate="1:1", maintain_order="left")
    if len(q) != N_ROUTE or q["spectra"].null_count():
        raise ValueError("incomplete ABSENT prefix or acquisition binding")
    q.select("qid", "spectra").write_parquet(dest / "queries.parquet")
    seal(dest, {"gate": gate, "gate_scores": scores, "physical_build": built, "physical": physical},
         {"quota": N_ROUTE, "route": "p_absent descending, qid ascending"}, "route.json")
    print(q.select(pl.len().alias("gated"), pl.col("spectra").list.len().sum().alias("scans")), flush=True)


def plans() -> None:
    dest = OUT / "plans"
    dest.mkdir()
    gate = OUT / "route/route.json"
    qpath = signed(gate.with_name("queries.parquet"), read(gate)["outputs"]["queries.parquet"])
    prediction = OUT / "formula/prediction.json"
    ranks = signed(prediction.with_name("ranks.parquet"), read(prediction)["outputs"]["ranks.parquet"])
    q = pl.read_parquet(qpath)
    blind = (pl.read_parquet(ranks).filter(pl.col("rank") <= FIVE)
             .select(pl.col("qid").cast(q.schema["qid"]), "formula", pl.col("rank").alias("formula_order"))
             .join(q, on="qid", validate="m:1").sort("qid", "formula_order"))
    if blind.select("qid", "formula_order").is_duplicated().any() or blind["formula_order"].min() != 1:
        raise ValueError("formula posterior did not yield one-based distinct ranks")
    blind.write_parquet(dest / "blind.parquet")
    seal(dest, {"route": gate, "formula_prediction": prediction, "formula_ranks": ranks},
         {"attempts_per_formula": WIDTH, "cap_per_query": WIDTH * FIVE}, "blind.json")

    # Only the explicitly labeled oracle arm opens the supplied formulas.
    evaluation = PAIR / "eval/four/eval.json"
    roster = signed(evaluation.with_name("bags.parquet"), read(evaluation)["outputs"]["bags.parquet"])
    supplied = (pl.read_parquet(roster, columns=["qid", "variant", "truth_formula", "spectra"])
                .filter(variant="primary").drop("variant").rename({"truth_formula": "formula"}))
    oracle = q.join(supplied, on=["qid", "spectra"], validate="1:1")
    if len(oracle) != len(q) or oracle["formula"].null_count():
        raise ValueError("oracle must share the exact gated scans and supply one formula")
    oracle = oracle.with_columns(formula_order=pl.lit(1, pl.UInt32)).select(blind.columns).sort("qid")
    oracle.write_parquet(dest / "oracle.parquet")
    receipt.write(dest / "oracle.json", receipt.receipt(
        {"blind_seal": dest / "blind.json", "signed_eval": evaluation, "supplied": roster,
         "oracle": dest / "oracle.parquet"}, {"attempts_per_formula": WIDTH * FIVE, "diagnostic": True},
    ))
    print({"routed": len(q), "blind_branches": len(blind), "blind_bags_with_menu": blind["qid"].n_unique(),
           "oracle_branches": len(oracle)}, flush=True)


def analogs(pack, scans: dict[int, list[int]], known_adduct: np.ndarray):
    """Reuse clean-library neighbors when their measured retrieval prefix matches."""
    from casmi.aligned.analog_store import AnalogStore
    from scripts.aligned.score_analog_panels import _load_analog_map

    store = AnalogStore(ANALOG)
    pack_to_scan = pl.read_parquet(PACK / "spectra.parquet", columns=["spec_id"]).to_series().to_numpy()
    eval_queries = pack.queries.filter(set="eval").select("qid", "spectra")
    by_scan = {}
    for qid, rows in eval_queries.iter_rows():
        physical = tuple(int(s) for s in pack_to_scan[np.asarray(rows[:9], np.int64)])
        if physical and physical in by_scan:
            raise ValueError("ambiguous analog input scan order")
        if physical:
            by_scan[physical] = qid
    archive = _load_analog_map(ANALOG, "eval")
    empty = (np.empty(0, np.int32), np.empty((0, 2), np.float32))
    lib = np.load(ANALOG / "clean_lib.npy", mmap_mode="r", allow_pickle=False)
    result = {}
    for qid, rows in scans.items():
        prefix = tuple(s for s in rows if known_adduct[s])[:9]
        neighbors = archive.get(by_scan.get(prefix), empty)
        ids = neighbors[0][neighbors[0] >= 0]
        if len(ids) and not lib[ids].all():
            raise ValueError("non-admitted analog in cached list")
        result[qid] = neighbors
    return store, result


def decode() -> None:
    import torch

    from casmi import usage
    from casmi.aligned.pack import PEAKS_LOSSLESS, Acquired, WriterPack
    from casmi.aligned.score import _cuda
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore
    from scripts.aligned.stage1_guided_decode import decode_panel

    dest = OUT / "decode"
    dest.mkdir()
    plan_dir = OUT / "plans"
    blind_meta = plan_dir / "blind.json"
    blind = signed(plan_dir / "blind.parquet", read(blind_meta)["outputs"]["blind.parquet"])
    oracle_meta = plan_dir / "oracle.json"
    oracle = signed(plan_dir / "oracle.parquet", read(oracle_meta)["inputs"]["oracle"])
    p = {"blind": pl.read_parquet(blind), "oracle": pl.read_parquet(oracle)}
    pack = WriterPack(PACK)
    model, state, _ = _cuda(RUN)
    if (not model.config.context_v2 or not model.config.lossless or state["holdout"] != pack.guard["cohort_sha256"]
            or pack.vocab.tokens != tuple(state["vocab"])):
        raise ValueError("checkpoint is outside the guarded v4 writer cohort")
    if read(ANALOG / "meta.json")["pack_cohort_sha256"] != state["holdout"]:
        raise ValueError("analog bank is outside the guarded writer cohort")
    sp = SpectrumStore(SPECTRA)
    known_adduct = sp.adduct_id >= 0
    scans = dict(p["oracle"].select("qid", "spectra").iter_rows())
    store, contexts = analogs(pack, scans, known_adduct)
    emitted_scans = {q: [s for s in rows if known_adduct[s]][:model.config.spectra] for q, rows in scans.items()}
    flat = np.unique([s for rows in emitted_scans.values() for s in rows])
    acq = Acquired.of(sp, flat, pack.vocab, peaks=PEAKS_LOSSLESS)
    mapped = {q: np.searchsorted(flat, rows) for q, rows in emitted_scans.items()}
    print({"analog_covered": sum((row[0] >= 0).any() for row in contexts.values()),
           "measured_scans": len(flat), "max_len": model.config.max_len, "step": state["step"]}, flush=True)
    report = {}
    workspace = {}
    start = time.monotonic()
    with usage.Scope() as scope, torch.inference_mode():
        for arm, data in p.items():
            qids = data["qid"].to_numpy()
            report[arm] = decode_panel(
                model, pack.vocab, acq, pack, qids, formula_counts(data["formula"].to_list()),
                [mapped[q] for q in qids], [0.0], WIDTH if arm == "blind" else WIDTH * FIVE,
                WIDTH, Q_BATCH, dest, arm, workspace, an_store=store, an_list=[contexts[q] for q in qids],
            )
        for key in list(workspace):
            if isinstance(key, tuple) and key[0] == "gws":
                workspace.pop(key).close()
    seal(dest, {"blind": blind, "oracle": oracle, "checkpoint": RUN / "best.pt",
                "pack": PACK / "fit_guard.json", "analogs": ANALOG / "eval_analogs/eval.parquet",
                "analog_meta": ANALOG / "meta.json", "code": Path(__file__)},
         {"step": int(state["step"]), "max_len": model.config.max_len, "arms": report,
          "analog_covered": int(sum((row[0] >= 0).any() for row in contexts.values())),
          "scope": scope.report(), "seconds": time.monotonic() - start,
          "vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}, "decode.json")
    print(report, flush=True)



def canonicalize() -> None:
    from rdkit import RDLogger

    from casmi import usage
    from casmi.chem import parse_formula
    from casmi.denovo.chemistry import formula_drawing
    from casmi.denovo.tokens import Vocab

    RDLogger.DisableLog("rdApp.*")
    dest = OUT / "proposals"
    dest.mkdir()
    manifest = OUT / "decode/decode.json"
    meta = read(manifest)
    vocab_path = PACK / "vocab.json"
    vocab = Vocab(tuple(read(vocab_path)["tokens"]))
    inputs = {"decode": manifest, "vocab": vocab_path, "code": Path(__file__)}
    audit = {}
    schema = {"qid": pl.UInt32, "smiles": pl.String, "draw_idx": pl.UInt32,
              "formula_order": pl.UInt32, "q": pl.Float32}
    with usage.Scope() as scope:
        for arm in ("blind", "oracle"):
            plan = signed(OUT / f"plans/{arm}.parquet", meta["inputs"][arm])
            plan_rows = pl.read_parquet(plan)
            tape_name = f"{arm}_w0p00.npz"
            tape = signed(manifest.with_name(tape_name), meta["outputs"][tape_name])
            inputs[arm] = tape
            output = []
            token_count = 0
            with np.load(tape, allow_pickle=False) as runs:
                ids, done, score = (runs[k] for k in ("ids", "done", "score_cond"))
                if (not np.array_equal(runs["qids"], plan_rows["qid"].to_numpy())
                        or done.shape != ids.shape[:2] or score.shape != done.shape):
                    raise ValueError("token tape does not match its signed prompt order")
                for i, (qid, formula, order) in enumerate(
                    plan_rows.select("qid", "formula", "formula_order").iter_rows()
                ):
                    expected = tuple(sorted(parse_formula(formula).items()))
                    for j in np.flatnonzero(done[i] & np.isfinite(score[i])):
                        token_ids = ids[i, j]
                        eos = np.flatnonzero(token_ids == vocab.eos)
                        if len(eos) == 0:
                            raise ValueError("completed draw without an EOS")
                        token_count += int(eos[0])
                        status, smiles = formula_drawing(vocab.decode(token_ids[:eos[0] + 1]), expected)
                        if status == "valid":
                            draw = (order - 1) * WIDTH + int(j)
                            output.append((qid, smiles, draw, order, float(score[i, j])))
                audit[arm] = {"attempts": int(done.size), "complete": int(done.sum()),
                              "completed_tokens": token_count, "formula_valid_draws": len(output)}
            pl.DataFrame(output, schema=schema, orient="row").write_parquet(dest / f"{arm}.parquet")
    seal(dest, inputs, {"counts": audit, "scope": scope.report()}, "proposals.json")
    print(audit, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("route", "plans", "decode", "canonicalize"))
    args = parser.parse_args()
    {"route": route, "plans": plans, "decode": decode, "canonicalize": canonicalize}[args.phase]()


if __name__ == "__main__":
    main()
