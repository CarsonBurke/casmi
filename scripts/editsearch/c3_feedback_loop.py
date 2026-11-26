"""Decode matched writer tapes, freeze drawing ledgers, and select verified second-round parents.

Only the final evaluator opens labels. Graph and verifier packs have separate CPU stages.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback import BAG, IDENTITY, parents
from casmi.aligned.feedback_contract import (
    WRITER_FORMAT,
    read_json,
    require_digest,
    verify_preference_pack,
    verify_writer_release,
)
from casmi.compile_cache import grant
from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import formula_counts
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_inputs import load_seed_pools
from scripts.editsearch.c3_feedback_context import FIELDS, context_for_lane

ROUND2 = ("empty", "writer", "verifier")
TAPES = ("round1", *ROUND2)
DRAWING = (*IDENTITY, "smiles")
CANDIDATE = (*DRAWING, "formula", "ik14")
ATTEMPTS = {
    "panel": pl.String, "qid": pl.Int64, "lane": pl.String, "draw": pl.Int64, "mkey": pl.String,
    "smiles": pl.String, "formula": pl.String, "ik14": pl.String, "writer": pl.Float64,
}
DECODE_FORMAT = "c3-draw-tape-v1"


def draw_id(smiles: str) -> str:
    """Opaque serving ID for an exact drawing, independent of its metric-equivalence class."""
    return hashlib.blake2b(smiles.encode(), digest_size=16).hexdigest()


def _spectrum_roster(context: dict, queries: pl.DataFrame) -> np.ndarray:
    qids = queries["qid"].to_numpy()
    offset = np.searchsorted(context["qids"], qids)
    if (offset >= len(context["qids"])).any() or not np.array_equal(context["qids"][offset], qids):
        raise ValueError("Writer context does not hold the requested query roster")
    if not np.array_equal(context["formula"][offset], formula_counts(queries["formula"].to_list())):
        raise ValueError("Writer context formula differs from the declared C3 formula")
    for index, scans in zip(offset, queries["spectra"], strict=True):
        # The CPU writer stage binds its own ordered, top-nine readable scan rows.
        actual = context["spectra"][index]
        actual = actual[actual >= 0]
        if not np.array_equal(actual, np.asarray([s for s in scans[:9] if s in actual], dtype=np.int64)):
            raise ValueError("Writer context uses other physical acquisitions")
    return offset[np.any(context["spectra"][offset] >= 0, axis=1)]


def sample(model, vocab, context, indices, draws: int, *, pass_number: int):
    """Decode the official sample-only CUDA graph with a reproducible RNG per query and pass."""
    import torch

    from casmi.aligned.preference import QueryEncoder
    from casmi.denovo.fast_decode import GuidedDecodeWorkspace
    from casmi.device import cuda_autocast, inference_autocast_dtype

    dev = next(model.parameters()).device
    shape = (len(indices), draws, model.config.max_len)
    ids = np.empty(shape, dtype=np.uint8)
    done = np.empty(shape[:-1], dtype=bool)
    logp = np.empty(shape[:-1], dtype=np.float32)
    if not len(indices):
        return ids, logp, done

    amp = inference_autocast_dtype(dev, fp32=False)
    encode = QueryEncoder(model, measured_slots=model.config.context - 1)
    fields = (*encode.fields, *FIELDS)
    workspace = None
    with torch.inference_mode():
        for start in range(0, len(indices), 32):
            take = indices[start:start + 32]
            ev = {name: torch.as_tensor(context[name][take], device=dev) for name in fields}
            formula = torch.as_tensor(context["formula"][take], device=dev)
            heavy = model.heavy(formula)
            with cuda_autocast(dev, amp):
                mem, mask, cmem, cmask = encode(formula, ev)
            for local, row in enumerate(take):
                b = slice(local, local + 1)
                if workspace is None:
                    workspace = GuidedDecodeWorkspace(
                        model, vocab, mem[b], mask[b], None, None, model.token_atoms,
                        width=draws, length=model.config.max_len, guidance=0.0, temperature=1.0,
                        graph_chunk=23, ctx_mem=cmem[b], ctx_mask=cmask[b], use_prior=False,
                    )
                else:
                    workspace.update_memory(mem[b], mask[b], None, None, cmem[b], cmask[b])
                qid = int(context["qids"][row])
                seed = int.from_bytes(hashlib.blake2b(f"c3-feedback:{pass_number}:{qid}".encode(),
                                                      digest_size=8).digest(), "little")
                workspace.rng.manual_seed(seed)
                seq, score, _, completed = workspace.sample_rounds(heavy[b], 1)
                at = start + local
                ids[at], logp[at], done[at] = seq.numpy(), score.numpy(), completed.numpy()
    workspace.close()
    return ids, logp, done


def _check_context_closure(stamp: dict, live: dict, release: Path) -> None:
    closure = read_json(live["fit_guard"])["inputs"].get("v3_copy_closure")
    prompt_release = live.get("initializer", release)
    if closure is not None and (stamp["config"].get("v3_copy_closure") != closure
                                or stamp["inputs"].get("writer_release") != receipt.file_digest(prompt_release)):
        raise ValueError("The measured donor tape must bind the released V3 copy closure")


def check(a) -> None:
    """Resolve both signed releases before the dispatcher acquires a GPU."""
    from casmi.aligned.writer import WriterConfig
    from scripts.editsearch.c3_feedback_verify import admitted_models

    if "context" not in WriterConfig.__dataclass_fields__:
        raise ValueError("The native four-slot writer runtime is unavailable")
    live = verify_writer_release(a.release)
    context_path = a.context / "context.json"
    stamp = read_json(context_path)
    _check_context_closure(stamp, live, a.release)
    require_digest(a.inputs / "manifest.json", receipt.file_digest(live["c3"]))
    require_digest(a.inputs / "queries.parquet", stamp["inputs"]["queries"])
    require_digest(a.context / "context.npz", stamp["config"]["output"])
    if stamp["inputs"]["c3"] != receipt.file_digest(live["c3"]):
        raise ValueError("Writer release and acquisition bundle use different C3 manifests")
    _, _, judge = admitted_models(a.data.resolve(), a.runs.resolve())
    inputs = {"writer_release": a.release, "context": context_path, "c3": live["c3"], **judge}
    if a.tape is not None:
        tape_path = a.tape / "draws.json"
        tape, _ = open_tape(a.tape, "round1")
        if (tape["inputs"]["writer_release"] != receipt.file_digest(a.release)
                or tape["inputs"]["context"] != receipt.file_digest(context_path)
                or tape["config"]["draws"] != 256 or tape["config"]["pool"] != "z_np"):
            raise ValueError("Imported round one lacks the registered writer, measurements or attempt budget")
        inputs["round1"] = tape_path
    receipt.write(a.out, receipt.receipt(inputs, {"scope": "z_np", "draw_budget": 256}))


def decode(a) -> None:
    import torch

    from casmi.aligned.writer import Writer, WriterConfig, config_of
    from casmi.cuda_graph import use_expandable_segments

    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("GPU decoding requires the project queue and gpuscope")
    live = verify_writer_release(a.release)
    context_path = a.context / "context.json"
    context_meta = read_json(context_path)
    _check_context_closure(context_meta, live, a.release)
    if receipt.file_digest(live["c3"]) != context_meta["inputs"]["c3"]:
        raise ValueError("Writer fit admission does not bind the scoring roster")
    require_digest(a.inputs / "queries.parquet", context_meta["inputs"]["queries"])
    if ("context" not in WriterConfig.__dataclass_fields__
            or live["manifest"]["config"]["context"] != 4):
        raise ValueError("Install the admitted four-slot writer runtime to decode graph feedback")
    if a.lane in ("writer", "verifier") and a.parents is None:
        raise ValueError("A feedback lane requires the frozen round-one parents")
    if a.draws <= 0:
        raise ValueError("Positive attempt count required")
    parent_receipt = a.parents / "parents.json" if a.lane in ("writer", "verifier") else None
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    state = torch.load(live["checkpoint"], map_location="cpu", weights_only=False, mmap=True)
    config = config_of(state["config"])
    vocab = Vocab(tuple(state["vocab"]))
    if state.get("holdout") != live["manifest"]["config"]["cohort_sha256"]:
        raise ValueError("Writer checkpoint does not bind the released fit cohort")
    pack_cfg = context_meta["config"]["config"]
    # Bind the packed evidence fields and autoregressive shape, independent of model width.
    fields = ("lossless", "spectra", "peaks", "energies", "alts", "max_len")
    if any(getattr(config, field) != pack_cfg[field] for field in fields) or config.context != 4:
        raise ValueError("Checkpoint cannot decode the signed lossless prompt shape")
    ctx = context_for_lane(a.context, a.parents or a.out, vocab,
                           "empty" if a.lane == "round1" else a.lane, fit_admission=a.release)
    if config.sources not in (1, 2) or np.any(ctx["source"] != 0):
        raise ValueError("Writer source encoding does not fit the exclusively measured prompt")
    queries = pl.read_parquet(a.inputs / "queries.parquet").filter(panel="clean_z", pool=a.pool).sort("qid")
    active = _spectrum_roster(ctx, queries)
    model = Writer(config, vocab).eval()
    model.load_state_dict(state["model"])
    model = model.cuda()
    del state
    ids, scores, done = sample(model, vocab, ctx, active, a.draws, pass_number=1 if a.lane == "round1" else 2)
    bindings = {"writer_release": a.release, "c3": live["c3"], "queries": a.inputs / "queries.parquet",
                "context": context_path}
    if parent_receipt is not None:
        bindings["parents"] = parent_receipt
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(a.out) as out:
        payload = out / "draws.npz"
        np.savez(payload, qids=ctx["qids"][active], ids=ids, score_cond=scores, done=done,
                 parent_present=(ctx["c_tok"][active, -1] != vocab.pad).any(-1),
                 n_measured=(ctx["lib_rows"][active] >= 0).sum(-1))
        metadata = receipt.receipt(bindings, {
            "lane": a.lane, "pool": a.pool, "draws": a.draws, "vocab": vocab.tokens,
            "seed_policy": "per-qid-and-pass-v1", "active": len(active), "queries": len(queries),
            "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        })
        metadata.update(format=DECODE_FORMAT, outputs={payload.name: receipt.file_digest(payload)})
        receipt.write(out / "draws.json", metadata)


def _init_decoder(tokens: tuple[str, ...]) -> None:
    from rdkit import RDLogger

    global _VOCAB
    RDLogger.DisableLog("rdApp.*")
    _VOCAB = Vocab(tokens)


def _drawing_attempts(task, *, keyed: bool):
    from casmi.chem import parse_formula
    from casmi.denovo.chemistry import _canonical_key, formula_drawing

    qid, lane, formula, ids, scores, done = task
    counts = tuple(sorted(parse_formula(formula).items()))
    values = {}
    out = []
    for i, (seq, logp, ok) in enumerate(zip(ids, scores, done, strict=True)):
        smiles = mkey = draw = expected = prob = None
        if ok and np.isfinite(logp):
            end = np.flatnonzero(seq == _VOCAB.eos)
            if (len(end) and seq[0] == _VOCAB.bos and np.all(seq[:end[0] + 1] < len(_VOCAB.tokens))
                    and not np.isin(seq[1:end[0]], (_VOCAB.pad, _VOCAB.bos)).any()):
                spelling = seq[:end[0] + 1].tobytes()
                if spelling not in values:
                    text = _VOCAB.decode(np.frombuffer(spelling, np.uint8))
                    _, canonical = formula_drawing(text, counts)
                    key = _canonical_key(canonical) if keyed and canonical is not None else None
                    valid = canonical is not None and (not keyed or key is not None)
                    values[spelling] = (canonical, key, draw_id(canonical)) if valid else (None, None, None)
                smiles, mkey, draw = values[spelling]
                if smiles is not None:
                    expected, prob = formula, float(logp)
        out.append(("clean_z", qid, lane, i, mkey, smiles, expected, draw, prob))
    return out


def _attempts(task):
    return _drawing_attempts(task, keyed=True)


def _query_drawings(tasks):
    return [row for task in tasks for row in _drawing_attempts(task, keyed=False)]


def _key_drawings(drawings: pl.DataFrame, previous: pl.DataFrame) -> pl.DataFrame:
    from casmi.chem import MetricKeys

    inherited = previous.select("smiles", "mkey").drop_nulls().unique()
    if inherited["smiles"].is_duplicated().any():
        raise ValueError("Signed prior ledger assigns different keys to the same canonical drawing")
    fresh = (drawings.select("smiles").drop_nulls().unique()
             .join(inherited, on="smiles", how="anti").sort("smiles"))
    print({"exact_drawings_to_resolve": len(fresh), "frozen_prior_drawings": len(inherited)}, flush=True)
    store = MetricKeys()
    # Leave bounded key checkpoints in the shared store if this long CPU read is interrupted.
    store.COMMIT_ROWS = 1 << 15
    computed = store.keys(fresh["smiles"].to_list(), workers=grant())
    fresh = fresh.with_columns(pl.Series("mkey", [k.decode("ascii") or None for k in computed], dtype=pl.String))
    keys = pl.concat([inherited, fresh])
    valid = pl.col("mkey").is_not_null()
    return (drawings.drop("mkey").join(keys, on="smiles", how="left", validate="m:1", maintain_order="left")
            .with_columns(pl.when(valid).then(pl.col(k)).otherwise(None).alias(k)
                          for k in ("smiles", "formula", "ik14", "writer")).select(*ATTEMPTS))


def open_tape(path: Path, lane: str) -> tuple[dict, dict]:
    stamp = read_json(path / "draws.json")
    if stamp.get("format") != DECODE_FORMAT or stamp["config"]["lane"] != lane:
        raise ValueError(f"Expected the signed {lane} tape: {path}")
    payload = require_digest(path / "draws.npz", stamp["outputs"]["draws.npz"])
    with np.load(payload, allow_pickle=False) as source:
        tape = dict(source)
    n, draws = stamp["config"]["active"], stamp["config"]["draws"]
    if (tape["qids"].shape != (n,) or np.any(tape["qids"][1:] <= tape["qids"][:-1])
            or tape["ids"].shape[:2] != (n, draws) or tape["done"].shape != (n, draws)
            or tape["score_cond"].shape != (n, draws) or tape["parent_present"].shape != (n,)
            or tape["n_measured"].shape != (n,)):
        raise ValueError(f"Unmatched or incomplete raw attempt budget: {path}")
    return stamp, tape


def certify_tapes(tapes: dict, formulas: dict, tokens: tuple[str, ...],
                  previous: pl.DataFrame | None = None) -> pl.DataFrame:
    if previous is None:
        previous = pl.DataFrame(schema=ATTEMPTS)
    if not tapes:
        return previous
    actual = next(iter(tapes.values()))["qids"]
    jobs = ([(int(qid), lane, formulas[qid], tape["ids"][i], tape["score_cond"][i], tape["done"][i])
             for lane, tape in tapes.items()] for i, qid in enumerate(actual))
    if grant() == 1:
        _init_decoder(tokens)
        parsed = [row for items in map(_query_drawings, jobs) for row in items]
    else:
        with mp.get_context("forkserver").Pool(grant(), _init_decoder, (tokens,)) as pool:
            parsed = [row for items in pool.imap(_query_drawings, jobs, chunksize=1) for row in items]
    staged = pl.DataFrame(parsed, schema=ATTEMPTS, orient="row")
    del parsed
    certified = _key_drawings(staged, previous)
    return pl.concat([previous, *(certified.filter(lane=lane) for lane in tapes)])


def ledger(a) -> None:
    """Build an issuance/score ledger from signed first or all four passes."""
    paths = dict(zip(TAPES, a.tapes, strict=False))
    if len(a.tapes) not in (1, 4):
        raise ValueError("Provide round1 alone, or round1/empty/writer/verifier tapes in order")
    pools = load_seed_pools(a.inputs)
    context_path = a.context / "context.json"
    context_meta = read_json(context_path)
    context_file = require_digest(a.context / "context.npz", context_meta["config"]["output"])
    with np.load(context_file, allow_pickle=False) as packed:
        context = {key: packed[key] for key in ("formula", "qids", "spectra", "lib_rows")}
    stamps = {}
    attempts = []
    pending = {}
    tails = {}
    actual = None
    signed = None
    for lane, path in paths.items():
        meta, tape = open_tape(path, lane)
        config = meta["config"]
        stable = {key: meta["inputs"][key] for key in ("queries", "c3", "context", "writer_release")}
        if stable["context"] != receipt.file_digest(context_path):
            raise ValueError("Tape uses a different compiled writer prompt")
        if signed is None:
            signed = stable
            settings = config
            actual = tape["qids"]
            measured = tape["n_measured"]
            if tape["parent_present"].any():
                raise ValueError("Round-one tape must preserve the empty feedback slot")
        elif (stable != signed or not np.array_equal(actual, tape["qids"])
              or not np.array_equal(measured, tape["n_measured"])
              or any(config[key] != settings[key] for key in ("pool", "draws", "vocab", "seed_policy"))):
            raise ValueError("Tapes must share the same qids, budgets, seed policy and shared evidence")
        stamps[lane] = path / "draws.json"
        if lane != "round1":
            tails[lane] = tape
        queries = pools.queries.filter(panel="clean_z", pool=config["pool"]).sort("qid")
        active = _spectrum_roster(context, queries)
        if (not np.array_equal(tape["qids"], context["qids"][active])
                or not np.array_equal(tape["n_measured"], (context["lib_rows"][active] >= 0).sum(-1))):
            raise ValueError("Tape does not cover the full readable roster and measured context")
        if lane == "round1" and a.round1_ledger is not None:
            previous = read_json(a.round1_ledger / "draws.json")
            if (previous["config"]["round2_draws"] or previous["inputs"]["round1"] !=
                    receipt.file_digest(stamps["round1"])):
                raise ValueError("Reused ledger does not bind the exact round-one tape")
            path = require_digest(a.round1_ledger / "attempts.parquet", previous["outputs"]["attempts.parquet"])
            attempts.append(pl.read_parquet(path).select(*ATTEMPTS))
            continue
        pending[lane] = tape
    require_digest(a.inputs / "queries.parquet", signed["queries"])
    require_digest(a.inputs / "manifest.json", signed["c3"])
    inactive = queries.filter(~pl.col("qid").is_in(pl.Series(actual).implode())).select(
        *BAG, reason=pl.lit("no_readable_acquisitions")
    )
    bindings = {"queries": a.inputs / "queries.parquet", "c3": a.inputs / "manifest.json", **stamps}
    present = None
    if len(paths) == 4:
        empty, writer, verifier = (tails[lane] for lane in ROUND2)
        supported = writer["parent_present"]
        if (a.parents is None or empty["parent_present"].any()
                or not np.array_equal(supported, verifier["parent_present"])):
            raise ValueError("Round two must match spellable feedback support and keep its control slot empty")
        parent_meta = a.parents / "parents.json"
        parent_digest = receipt.file_digest(parent_meta)
        if any(read_json(stamps[lane])["inputs"]["parents"] != parent_digest for lane in ("writer", "verifier")):
            raise ValueError("Round two used a different parent ledger")
        parent_file = a.parents / "parents.parquet"
        choices = require_digest(parent_file, read_json(parent_meta)["config"]["outputs"][parent_file.name])
        support = pl.DataFrame({"qid": actual[supported], "n_measured": measured[supported]})
        present = pl.read_parquet(choices).join(support, on="qid", validate="m:1")
        if len(present) != 2 * len(support) or present.select("qid", "lane").is_duplicated().any():
            raise ValueError("Feedback tape declares parents outside the frozen support")
        identical = present.group_by("qid").agg(pl.col("smiles").n_unique().alias("drawings")).filter(
            drawings=1
        )["qid"].to_numpy()
        equal_passes = [(empty, writer, ~supported), (empty, verifier, ~supported),
                        (writer, verifier, np.isin(actual, identical))]
        for left, right, mask in equal_passes:
            if any(not np.array_equal(left[field][mask], right[field][mask], equal_nan=True)
                   for field in ("ids", "done", "score_cond")):
                raise ValueError("Identical prompts and per-query seeds produced different tapes")
        bindings["parents"] = parent_meta
        if a.round1_ledger is not None:
            bindings["round1_ledger"] = a.round1_ledger / "draws.json"
    formulas = dict(queries.select("qid", "formula").iter_rows())
    previous = attempts[0] if attempts else None
    rows = certify_tapes(pending, formulas, tuple(settings["vocab"]), previous)
    candidates = rows.filter(pl.col("mkey").is_not_null()).select(*CANDIDATE).unique().sort(*DRAWING)
    if candidates.select("panel", "qid", "ik14").is_duplicated().any():
        raise ValueError("Exact drawing identifiers collided")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(a.out) as out:
        tables = {"attempts.parquet": rows, "candidates.parquet": candidates, "inactive.parquet": inactive}
        if present is not None:
            tables["parents.parquet"] = present
        for name, frame in tables.items():
            frame.write_parquet(out / name)
        info = receipt.receipt(bindings, {
            "pools": [settings["pool"]], "round1_draws": settings["draws"],
            "round2_draws": settings["draws"] if len(paths) == 4 else 0,
            "candidate_count": len(candidates),
        })
        info["outputs"] = {name: receipt.file_digest(out / name) for name in tables}
        receipt.write(out / "draws.json", info)


def choose(a) -> None:
    """Export common-support writer/verifier parents with the actual writer fit hash."""
    pools = load_seed_pools(a.inputs)
    live = verify_writer_release(a.release)
    ledger_path = a.ledger / "draws.json"
    ledger_meta = read_json(ledger_path)
    clear = ledger_meta["inputs"]
    require_digest(live["c3"], clear["c3"])
    require_digest(a.inputs / "queries.parquet", clear["queries"])
    tape = read_json(require_digest(a.round1 / "draws.json", clear["round1"]))
    require_digest(a.release, tape["inputs"]["writer_release"])
    score_path = a.scores / "scores.json"
    scored = read_json(score_path)
    if (ledger_meta["config"]["round2_draws"] or scored["inputs"]["draws"] != receipt.file_digest(ledger_path)
            or scored["config"].get("independent") is not True):
        raise ValueError("Feedback requires an independent verifier on the actual round-one slate")
    for name in ("candidates.parquet", "scores.parquet"):
        require_digest(a.scores / name, scored["outputs"][name])
    if scored["outputs"]["candidates.parquet"] != ledger_meta["outputs"]["candidates.parquet"]:
        raise ValueError("Verifier scored different exact round-one drawings")
    attempts = require_digest(a.ledger / "attempts.parquet", ledger_meta["outputs"]["attempts.parquet"])
    # Retain the best sampled spelling score for each distinct physical drawing.
    unique = (
        pl.read_parquet(attempts).filter(pl.col("mkey").is_not_null()).select(*DRAWING, "formula", "writer")
        .sort("writer", "smiles", descending=[True, False]).unique(DRAWING, keep="first", maintain_order=True)
    )
    pointwise = pl.read_parquet(a.scores / "scores.parquet").select(*DRAWING, "spectral", "explained")
    rows = unique.join(pointwise, on=DRAWING, how="left", validate="1:1")
    selected = parents(pools.queries, rows, pools.guard_keys["mkey"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(a.out) as out:
        path = out / "parents.parquet"
        selected.write_parquet(path)
        info = receipt.receipt({
            "writer_fit": a.release, "c3": live["c3"], "queries": a.inputs / "queries.parquet",
            "draws": ledger_path, "scores": score_path,
        }, {"outputs": {path.name: receipt.file_digest(path)}, "parents": len(selected)})
        receipt.write(out / "parents.json", info)


def seal_preference(a) -> None:
    """Bind a completed offline fit for a fresh held comparison against its base writer."""
    import torch

    base = verify_writer_release(a.release)
    verify_preference_pack(a.pack, a.release)
    fit_path = a.fit / "fit.json"
    fit = read_json(fit_path)
    outcome = read_json(a.fit / "run.json")
    checkpoint = require_digest(a.fit / "last.pt", outcome["checkpoint"])
    metadata = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    initializer = torch.load(base["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
    steps = fit["steps"]
    reader = fit["reader"]["inputs"]
    if (metadata["step"] != steps or outcome["step"] != steps or outcome["objective"] != fit["objective"]
            or metadata["preference"] != fit
            or any(metadata[field] != initializer[field] for field in ("config", "vocab"))
            or metadata["holdout"] != base["manifest"]["config"]["cohort_sha256"]
            or reader["writer_release"] != receipt.file_digest(a.release)
            or reader["fit_pack"] != receipt.file_digest(a.pack / "pack.json")
            or reader["initializer"] != receipt.file_digest(base["checkpoint"])):
        raise ValueError("The preference checkpoint does not match its completed fit and frozen initializer")
    paths = {role: Path(path).resolve() for role, path in base.items() if role != "manifest"}
    paths.update(checkpoint=checkpoint.resolve(), training_receipt=fit_path.resolve(),
                 initializer=a.release.resolve(), preference_pack=(a.pack / "pack.json").resolve())
    manifest = receipt.receipt(paths, base["manifest"]["config"] | {
        "preference_objective": fit["objective"], "preference_steps": steps,
    })
    manifest.update(format=WRITER_FORMAT, paths={role: str(path) for role, path in paths.items()})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.require(a.out, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    phases = (("check", check), ("decode", decode), ("ledger", ledger), ("parents", choose),
              ("seal-preference", seal_preference))
    for name, handler in phases:
        stage = sub.add_parser(name)
        stage.set_defaults(handler=handler)
        if name != "seal-preference":
            stage.add_argument("--inputs", type=Path, required=True)
        else:
            stage.add_argument("--fit", type=Path, required=True)
            stage.add_argument("--pack", type=Path, required=True)
        stage.add_argument("--out", type=Path, required=True)
        if name != "ledger":
            stage.add_argument("--release", type=Path, required=True)
        if name in ("decode", "ledger"):
            stage.add_argument("--parents", type=Path)
        if name in ("check", "decode", "ledger"):
            stage.add_argument("--context", type=Path, required=True)
        if name == "check":
            stage.add_argument("--data", type=Path, default=Path("data"))
            stage.add_argument("--runs", type=Path, default=Path("runs"))
            stage.add_argument("--tape", type=Path)
        if name == "decode":
            stage.add_argument("--lane", choices=TAPES, required=True)
            stage.add_argument("--pool", choices=("z_np", "z_other"), default="z_np")
            stage.add_argument("--draws", type=int, default=256)
        if name == "ledger":
            stage.add_argument("--tapes", nargs="+", type=Path, required=True)
            stage.add_argument("--round1-ledger", type=Path)
        if name == "parents":
            for arg in ("ledger", "scores", "round1"):
                stage.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
