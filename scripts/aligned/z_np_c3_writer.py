"""Run the fitted blind five-formula v4 writer qualification on signed z_np scans."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage

TMP = Path("data/tmp")
OUT = TMP / "c3_open_20261126/z_np/blind_v4"
PANEL = TMP / "c3_search_20261124/inputs"
FORMULA = TMP / "c3_neural_portfolio_20261125/portfolio"
WRITER = TMP / "writer_analog_20261124"
PACK = WRITER / "wpack2_p128_guarded"
ANALOG = WRITER / "analog_store_v4_clean"
RUN = WRITER / "runs/analog_v4_24k"
QUOTA = (112, 112, 96, 96, 96)
WIDTH = 16
BATCH = 32


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def require(path: Path, digest: dict) -> Path:
    if receipt.file_digest(path) != {k: digest[k] for k in ("sha256", "bytes")}:
        raise ValueError(f"bound input changed: {path}")
    return path


def seal(name: str, inputs: dict[str, Path], outputs: list[Path], payload: dict) -> None:
    meta = receipt.receipt(inputs, payload)
    meta["outputs"] = {file.name: receipt.file_digest(file) for file in outputs}
    receipt.write(OUT / name, meta)


def plan() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = PANEL / "panels.json"
    portfolio = FORMULA / "portfolio.json"
    query = require(PANEL / "queries.parquet", load_json(panel)["outputs"]["queries.parquet"])
    menus = require(FORMULA / "formulas.parquet", load_json(portfolio)["outputs"]["formulas.parquet"])
    require(query, load_json(portfolio)["inputs"]["queries"])
    roster = pl.read_parquet(query, columns=["panel", "pool", "qid", "spectra"]).filter(
        panel="clean_z", pool="z_np"
    ).select("qid", "spectra").sort("qid")
    active = roster.filter(pl.col("spectra").list.len() > 0)
    fitted = pl.read_parquet(menus).filter(menu="fitted").drop("menu")
    prompts = active.join(fitted, on="qid", validate="1:m").sort("qid", "formula_rank")
    if (roster.height != 204 or active.height != 203 or len(prompts) != 1015
            or prompts.select("qid", "formula_rank").is_duplicated().any()
            or not prompts["posterior"].is_finite().all() or (prompts["posterior"] <= 0).any()):
        raise ValueError("invalid signed z_np formula allocation")
    p, r = OUT / "plan.parquet", OUT / "roster.parquet"
    prompts.write_parquet(p)
    roster.select("qid").write_parquet(r)
    seal("plan.json", {
        "panel": panel, "queries": query, "portfolio": portfolio, "menu": menus, "code": Path(__file__),
        "checkpoint": RUN / "best.pt", "fit_guard": PACK / "fit_guard.json",
        "analog_guard": ANALOG / "meta.json", "neighbors": ANALOG / "eval_analogs/clean_z.parquet",
    }, [p, r], {"queries": 204, "active": 203, "quota": QUOTA, "width": WIDTH, "batch": BATCH})
    print({"queries": len(roster), "active": len(active), "prompts": len(prompts)}, flush=True)


def measured_inputs(pack, q: pl.DataFrame):
    """Map the exact signed physical rows to their matching archived prompt queries."""
    from casmi.aligned.analog_store import AnalogStore
    from casmi.aligned.holdout import NOVEL_Z, queries
    from scripts.aligned.stage1_guided_decode import _load_analog_list

    packed = queries(pack, NOVEL_Z).select("qid", pl.col("spectra").alias("packed"))
    physical_ids = pl.read_parquet(PACK / "spectra.parquet", columns=["spec_id"]).to_series().to_numpy()
    mapped = q.join(packed, on="qid", validate="1:1", maintain_order="left")
    scan_map = {}
    for qid, physical, rows in mapped.iter_rows():
        idx = np.asarray(rows, dtype=np.int64)
        if physical_ids[idx].tolist() != physical:
            raise ValueError(f"archive acquisition differs for query {qid}")
        scan_map[qid] = idx
    qids = mapped["qid"].to_numpy()
    lists = _load_analog_list(ANALOG, "clean_z", "mixed", qids)
    clean = np.load(ANALOG / "clean_lib.npy", mmap_mode="r", allow_pickle=False)
    if not all(clean[ids[ids >= 0]].all() for ids, _ in lists):
        raise ValueError("unadmitted measured neighbor")
    return scan_map, AnalogStore(ANALOG), dict(zip(qids.tolist(), lists, strict=True))


def grouped(prompts: pl.DataFrame):
    front = pl.col("formula_rank") <= 2
    return (("front", QUOTA[0], prompts.filter(front)), ("tail", QUOTA[2], prompts.filter(~front)))


def decode() -> None:
    import torch

    from casmi.aligned.pack import WriterPack
    from casmi.aligned.score import _cuda
    from casmi.inverse.annotate import formula_counts
    from scripts.aligned.stage1_guided_decode import decode_panel

    spec = OUT / "plan.json"
    meta = load_json(spec)
    prompts = pl.read_parquet(require(OUT / "plan.parquet", meta["outputs"]["plan.parquet"]))
    for name, path in (
        ("checkpoint", RUN / "best.pt"), ("fit_guard", PACK / "fit_guard.json"),
        ("analog_guard", ANALOG / "meta.json"), ("neighbors", ANALOG / "eval_analogs/clean_z.parquet"),
    ):
        require(path, meta["inputs"][name])
    pack = WriterPack(PACK)
    model, state, _ = _cuda(RUN)
    cfg, guard, bank = model.config, pack.guard, load_json(ANALOG / "meta.json")
    copy = guard["inputs"]["v3_copy_closure"]
    if (state["step"] != 24000 or not cfg.context_v2 or not cfg.lossless
            or pack.vocab.tokens != tuple(state["vocab"])
            or state["holdout"] != guard["cohort_sha256"]
            or state["holdout"] != bank["pack_cohort_sha256"]
            or bank["v3_copy_closure_sha256"] != copy["v3_proof"]["sha256"]
            or copy["c3_queries"] != meta["inputs"]["queries"]
            or any(bank["audit"][key] != 0 for key in ("guarded_train_scans_in_cc", "v3_copy_closed_scans_in_cc",
                                                       "forbidden_keys_in_clean_lib", "eval_analogs_embargo_hits"))):
        raise ValueError("checkpoint/pack/analog cohort mismatch")
    scans, store, neighbors = measured_inputs(pack, prompts.select("qid", "spectra").unique().sort("qid"))
    workspace, results = {}, {}
    start = time.monotonic()
    with usage.Scope() as scope, torch.inference_mode():
        for name, quota, rows in grouped(prompts):
            qids = rows["qid"].to_numpy()
            results[name] = decode_panel(
                model, pack.vocab, pack, pack, qids, formula_counts(rows["formula"].to_list()),
                [scans[q][:cfg.spectra] for q in qids], [0.0], quota, WIDTH, BATCH, OUT, name,
                workspace, an_store=store, an_list=[neighbors[q] for q in qids],
            )
        for key, workspace_item in workspace.items():
            if isinstance(key, tuple) and key[0] == "gws":
                workspace_item.close()
    seal("decode.json", {"plan": spec}, [OUT / f"{name}_w0p00.npz" for name in results], {
        "arms": results, "max_len": cfg.max_len, "seconds": time.monotonic() - start,
        "matched_physical_queries": len(scans), "scope": scope.report(),
        "vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    })
    print(results, flush=True)


def proposals(*, audit_full_keys: bool = False) -> None:
    from rdkit import RDLogger

    from casmi.chem import parse_formula
    from casmi.denovo.chemistry import formula_drawing
    from casmi.denovo.tokens import Vocab

    RDLogger.DisableLog("rdApp.*")
    vocab_path = PACK / "vocab.json"
    vocab = Vocab(tuple(load_json(vocab_path)["tokens"]))
    spec = OUT / "decode.json"
    meta = load_json(spec)
    plan_path = require(OUT / "plan.json", meta["inputs"]["plan"])
    prompts = pl.read_parquet(require(OUT / "plan.parquet", load_json(plan_path)["outputs"]["plan.parquet"]))
    rows = []
    attempts = completed = complete_positions = incomplete_positions = 0
    max_len = meta["config"]["max_len"]
    with usage.Scope() as scope, TemporaryDirectory(prefix=".proposal-keys-", dir=OUT) as temporary:
        for name, quota, data in grouped(prompts):
            tape = f"{name}_w0p00.npz"
            with np.load(require(OUT / tape, meta["outputs"][tape]), allow_pickle=False) as draw:
                ids, done, score = (draw[field] for field in ("ids", "done", "score_cond"))
                if not np.array_equal(draw["qids"], data["qid"].to_numpy()) or ids.shape != (len(data), quota, max_len):
                    raise ValueError("tape differs from sealed allocation")
            eos = ids == vocab.eos
            if not np.array_equal(eos.any(axis=2), done):
                raise ValueError("EOS/completed mismatch")
            positions = eos.argmax(axis=2)
            attempts += done.size
            completed += int(done.sum())
            complete_positions += int(positions[done].sum())
            incomplete_positions += int((~done).sum()) * (max_len - 1)
            for i, (qid, formula, rank, posterior) in enumerate(
                data.select("qid", "formula", "formula_rank", "posterior").iter_rows()
            ):
                expected = tuple(sorted(parse_formula(formula).items()))
                unique = {}
                for j in np.flatnonzero(done[i] & np.isfinite(score[i])):
                    raw = ids[i, j, :positions[i, j] + 1].tobytes()
                    unique.setdefault(raw, float(score[i, j]))
                by_drawing = {}
                for raw, logp in unique.items():
                    status, drawing = formula_drawing(vocab.decode(np.frombuffer(raw, np.uint8)), expected)
                    if status == "valid":
                        by_drawing.setdefault(drawing, []).append(logp)
                for drawing, scores in by_drawing.items():
                    logp = float(np.logaddexp.reduce(scores))
                    rows.append((qid, rank, formula, drawing, logp, logp + math.log(posterior)))
        if attempts != 203 * sum(QUOTA):
            raise ValueError(f"mismatched draw budget: {attempts}")
        table = pl.DataFrame(rows, schema={
            "qid": pl.Int64, "formula_rank": pl.UInt32, "formula": pl.String, "smiles": pl.String,
            "logp": pl.Float64, "log_joint": pl.Float64,
        }, orient="row")
        paths = []
        keys_by_tape = {}
        for field in ("logp", "log_joint"):
            ordered = table.sort(["qid", field, "formula_rank", "smiles"],
                                 descending=[False, True, False, False]).with_columns(
                drawing_rank=pl.int_range(1, pl.len() + 1).over("qid"))
            path = Path(temporary) / f"{field}.parquet"
            ordered.write_parquet(path)
            if audit_full_keys:
                from casmi.compile_cache import pool_size
                from casmi.eval.pool_keys import prepare as prepare_keys

                # Both orders contain the same drawings. Only the first may compute keys.
                keys_by_tape[path.name] = prepare_keys(path, pool_size(4, 4), require_cached=bool(paths))
            paths.append(path)
        paths = [path.replace(OUT / path.name) for path in paths]
    stats = {"attempts": attempts, "completed": completed, "completed_tokens": complete_positions,
             "active_positions_upper": complete_positions + incomplete_positions,
             "max_positions": attempts * (max_len - 1), "drawings": len(table), "scope": scope.report()}
    if audit_full_keys:
        stats["metric_keys"] = keys_by_tape
    seal("proposals.json", {"decode": spec, "vocab": vocab_path}, paths, stats)
    print(stats, flush=True)


def first_hit_ranks(visible: pl.DataFrame, keys: np.ndarray, qids: pl.Series) -> np.ndarray:
    rank = {}
    for (qid, place, truth_key), key in zip(visible.select("qid", "drawing_rank", "key").iter_rows(), keys, strict=True):
        if key and key.decode("ascii") == truth_key:
            rank.setdefault(qid, place)
    return np.array([rank.get(q, 0) for q in qids])


def read(*, audit_full_keys: bool = False) -> None:
    from casmi.chem import keys_sharing
    from casmi.compile_cache import pool_size

    spec = OUT / "proposals.json"
    meta = load_json(spec)
    plan_meta = load_json(OUT / "plan.json")
    roster = pl.read_parquet(require(OUT / "roster.parquet", plan_meta["outputs"]["roster.parquet"]))
    panel = PANEL / "panels.json"
    require(panel, plan_meta["inputs"]["panel"])
    labels = require(PANEL / "truths.parquet", load_json(panel)["outputs"]["truths.parquet"])
    reference = WRITER / "c3_portfolio_v4_24k/portfolio/clean_z_w0p00_reach.parquet"
    truth = pl.read_parquet(labels, columns=["qid", "panel", "pool", "smiles", "mkey"]).filter(
        panel="clean_z", pool="z_np").drop("panel", "pool").join(
        roster, on="qid", validate="1:1").rename({"smiles": "truth_smiles", "mkey": "key"})
    if truth.height != 204:
        raise ValueError("changed label denominator")
    comparator = pl.read_parquet(reference, columns=["qid", "rank_cond"]).join(
        roster, on="qid", validate="1:1").sort("qid")
    live = pl.read_parquet(require(OUT / "plan.parquet", plan_meta["outputs"]["plan.parquet"]))["qid"].unique().implode()
    base = (comparator["rank_cond"].is_not_null() & comparator["qid"].is_in(live)).to_numpy()
    assert base.sum() == 25
    boot = np.random.default_rng(20261126).integers(204, size=(5000, 204))
    results = {}
    workers = pool_size(4, 4)
    for field in ("logp", "log_joint"):
        name = f"{field}.parquet"
        path = require(OUT / name, meta["outputs"][name])
        if audit_full_keys:
            from casmi.eval.pool_keys import verify as verify_keys

            proof = meta["config"].get("metric_keys", {}).get(name)
            if proof is None:
                raise ValueError(f"no full metric-key audit receipt for {name}")
            verify_keys(path, proof, workers)
        visible = pl.read_parquet(path).join(truth, on="qid", maintain_order="left").select(
            "qid", "drawing_rank", "smiles", "key")
        keys = keys_sharing(visible["smiles"], truth["truth_smiles"], workers,
                            groups=visible["qid"], target_groups=truth["qid"])
        ranks = first_hit_ranks(visible, keys, comparator["qid"])
        raw, issued = ranks > 0, (ranks > 0) & (ranks <= 25)
        rr = np.divide(1, ranks, out=np.zeros_like(ranks, dtype=float), where=issued)
        delta = raw.astype(np.int8) - base
        results[field] = {"raw": int(raw.sum()), "top25": int(issued.sum()), "mrr25": float(rr.mean()),
                          "gains": int((delta == 1).sum()), "drops": int((delta == -1).sum()),
                          "delta_ci95": np.quantile(delta[boot].mean(1), [0.025, 0.975]).tolist()}
    seal("read.json", {"proposals": spec, "labels": labels, "comparator": reference}, [], results)
    print(results, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"plan": plan, "decode": decode, "proposals": proposals, "read": read}
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--audit-full-keys", action="store_true", help="prepare or verify complete key receipts offline")
    args = parser.parse_args()
    if args.stage == "proposals":
        proposals(audit_full_keys=args.audit_full_keys)
    elif args.stage == "read":
        read(audit_full_keys=args.audit_full_keys)
    elif args.audit_full_keys:
        parser.error("--audit-full-keys applies to proposals and read")
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
