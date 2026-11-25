"""Evaluate the three native clean-PMI parent writers on the signed clean-z roster."""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.aligned.parent_context import ARMS, DATABASE, MEASURED, SLOTS
from casmi.compile_cache import grant
from casmi.denovo.tokens import Vocab
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_inputs import _verified_output
from scripts.editsearch.c3_feedback_context import FIELDS
from scripts.editsearch.c3_feedback_loop import ATTEMPTS, _attempts, _init_decoder, _spectrum_roster
from scripts.editsearch.c3_inputs import SIZES
from scripts.editsearch.c3_mixed_held import FORMAT as HELD_FORMAT
from scripts.editsearch.c3_mixed_held import open_context
from scripts.editsearch.c3_mixed_pack import FORMAT as FIT_FORMAT

CHECK_FORMAT = "c3-parent-writer-check-v1"
TAPE_FORMAT = "c3-parent-writer-tape-v1"
STAGE_FORMAT = "c3-parent-writer-stage-v1"
READ_FORMAT = "c3-parent-writer-read-v1"
FIT_DB_SOURCE = "pmi"
HELD_DB_SOURCE = "clean-pmi"
POOLS = ("z_np", "z_other")
ATTEMPT_CUTOFFS = (25, 96)
DRAWS = max(ATTEMPT_CUTOFFS)
SEED_POLICY = "shared-qid-v1"
GEOMETRY = ("lossless", "spectra", "peaks", "energies", "alts", "max_len", "pad", "vocab", "adducts")
QUERY = ["qid", "pool", "formula", "spectra"]


def _bind(meta: dict, role: str) -> Path:
    return require_digest(Path(meta["paths"][role]), meta["inputs"][role])


def _artifact(meta: dict, root: Path, name: str) -> Path:
    return require_digest(root / name, meta["outputs"][name])


def _arm_paths(arguments: list[str]) -> dict[str, Path]:
    rows = dict((arm, Path(path)) for arm, path in (item.split("=", 1) for item in arguments))
    if len(arguments) != len(ARMS) or set(rows) != set(ARMS) or len({p.resolve() for p in rows.values()}) != len(ARMS):
        raise ValueError("Specify one distinct path for each of measured, db and mixed")
    return rows


def _queries(root: Path) -> tuple[Path, pl.DataFrame]:
    root = root.resolve()
    panels = root / "panels.json"
    outer = read_json(root / "manifest.json")
    source = _verified_output(root, read_json(require_digest(panels, outer["inputs"][str(panels)])), "queries.parquet")
    schema = pl.scan_parquet(source).collect_schema()
    if not schema["qid"].is_integer() or set(schema) & {"is_true", "truth", "truth_key", "mkey", "smiles"}:
        raise ValueError("The native query source is not label-free")
    q = (pl.scan_parquet(source).filter(panel="clean_z").select(*QUERY)
         .cast({"qid": pl.Int64}).sort("qid").collect())
    if (dict(q.group_by("pool").len().iter_rows()) != {pool: SIZES[pool] for pool in POOLS}
            or q["qid"].n_unique() != len(q) or any(q.null_count().row(0))):
        raise ValueError("Held prompt is missing a signed genuine clean-z query")
    return source, q


def match_provenance(fit: dict, held: dict, c3: dict, p: dict, admitted: dict) -> dict:
    """Use one independently admitted release for ranking, fit initialization and held parents."""
    if (fit["format"] != FIT_FORMAT or fit["config"]["db_source"] != FIT_DB_SOURCE
            or held["config"]["format"] != HELD_FORMAT or held["config"]["db_source"] != HELD_DB_SOURCE):
        raise ValueError("Every strict parent writer arm requires native clean-PMI fit and held banks")
    fit_rank = fit["inputs"]["db"].get("pmi")
    held_rank = held["config"]["db_proof"].get("pmi")
    release = admitted["stamp"]
    frozen = admitted["manifest"]
    if (not fit_rank or fit_rank != held_rank or fit_rank["release"] != release
            or fit_rank["checkpoint"] != frozen["inputs"]["checkpoint"]
            or fit["inputs"]["c3"] != p or held["inputs"]["c3"] != c3):
        raise ValueError("Fit and held parent banks do not bind the same verified PMI archive and C3 sources")
    copy = fit["inputs"]["copy_closure"]
    if copy != held["config"]["copy_closure"] or copy["v3_proof"]["sha256"] != admitted["binding"]["copy_closure_sha256"]:
        raise ValueError("The native banks and the PMI retriever have different physical copy closures")
    return {"release_sha256": release["sha256"], "checkpoint_sha256": frozen["inputs"]["checkpoint"]["sha256"],
            "cohort_sha256": frozen["config"]["cohort_sha256"]}


def verify_checkpoints(last: dict, final: dict, status: dict, *, arm: str, fit: Path, fit_hash: str, cohort: str,
                       copy_sha: str, initializer: dict, release: Path, steps: int, context: dict) -> tuple[dict, dict, tuple]:
    """Verify fixed-update final EMA and the common measured-only warm-start recipe."""
    import torch

    binding = {
        "sha256": fit_hash, "arm": arm, "db_source": FIT_DB_SOURCE,
        "copy_closure_sha256": copy_sha, "selection": "fixed-final-update",
    }
    r = last["recipe"]
    if (type(steps) is not int or steps < 1 or status["done"] is not True or status["culled"] is not False
            or any(x != steps for x in (status["step"], status["steps"], r["steps"], last["step"], final["step"],
                                         last["cursor"], final["cursor"]))):
        raise ValueError(f"{arm} does not have the registered fixed final update")
    if (r.get("parent_arm") != arm or r.get("parent_store_sha256") != fit_hash
            or Path(r.get("parent_store", "")).resolve() != fit.resolve()
            or Path(r.get("parent_initializer", "")).resolve() != release.resolve()
            or not r.get("analog_store")
            or r.get("lossless") is not True or r.get("context") != SLOTS
            or any(r.get(k) for k in ("synth", "np_share", "lists", "init", "branch", "holdout",
                                      "synth_focus", "synth_focus_share"))):
        raise ValueError(f"{arm} uses an unadmitted parent training recipe or initializer")
    for state in (last, final):
        if (state["parent_fit"] != binding or state.get("parent_initializer") != initializer
                or state["holdout"] != cohort or state["seed"] != r["seed"]):
            raise ValueError(f"{arm} checkpoint does not bind the exact parent tape, arm and initializer")
    config, vocab = last["config"], tuple(last["vocab"])
    if (config != final["config"] or vocab != tuple(final["vocab"]) or vocab != tuple(context["vocab"])
            or config.get("lossless") is not True or config.get("parent_context") is not True
            or config.get("sources") != 1 or config.get("context") != SLOTS or config.get("board")
            or any(config[k] != context["config"][k] for k in GEOMETRY)):
        raise ValueError(f"{arm} checkpoint cannot decode the common measured four-slot geometry")
    # Writer.output.weight is tied to Writer.token.weight and has no separate EMA entry.
    # Every native Writer buffer is nonpersistent, so the remaining state rows are exactly the EMA parameters.
    model = final["model"]
    weights = [v for name, v in model.items() if name != "output.weight"]
    avg = last["ema"]["avg"]
    if (list(model) != list(last["model"]) or len(weights) != len(avg)
            or float(last["ema"]["n"]) != steps or not torch.equal(model["token.weight"], model["output.weight"])
            or any(a.dtype != b.dtype or not torch.equal(a, b) for a, b in zip(weights, avg, strict=True))):
        raise ValueError(f"{arm} is not the exact final native EMA")
    return {k: v for k, v in r.items() if k != "parent_arm"}, config, vocab


def _prompt_roster(ctx: dict, queries: pl.DataFrame) -> None:
    if not np.array_equal(ctx["qids"], queries["qid"].to_numpy()) or ctx["source"].any():
        raise ValueError("Prompt must address the fixed complete roster and measured source")
    _spectrum_roster(ctx, queries)


def check(a) -> None:
    import torch

    from casmi.aligned.retriever_fit import verify_release

    root = a.inputs.resolve()
    query_file, q = _queries(root)
    p, c3 = root / "panels.json", root / "manifest.json"
    fit_path, held_path, context_path = a.fit / "meta.json", a.held / "meta.json", a.context / "context.json"
    fit, held, context = (read_json(path) for path in (fit_path, held_path, context_path))
    verified = verify_release(a.retriever_release)
    init = match_provenance(fit, held, receipt.file_digest(c3), receipt.file_digest(p), verified)
    if (held["inputs"]["base"] != receipt.file_digest(context_path)
            or context["inputs"]["c3"] != receipt.file_digest(c3)
            or context["inputs"]["queries"] != receipt.file_digest(query_file)
            or held["inputs"]["evidence"] != context["config"]["output"]
            or fit["config"]["arms"] != list(ARMS) or fit["config"]["width"] != SLOTS
            or held["config"]["arms"] != list(ARMS)):
        raise ValueError("The measured context and native parent banks do not share the signed contract")
    evidence = require_digest(a.context / "context.npz", held["inputs"]["evidence"])
    with np.load(evidence, allow_pickle=False) as arrays:
        _prompt_roster({k: arrays[k] for k in ("qids", "formula", "spectra", "source")}, q)
        readable = int((arrays["spectra"] >= 0).any(1).sum())
    fit_hash = receipt.file_digest(fit_path)["sha256"]
    paths = {"fit": fit_path, "held": held_path, "context": context_path, "c3": c3, "panels": p,
             "queries": query_file, "evidence": evidence, "retriever": a.retriever_release,
             "parents": _artifact(held, a.held, "parents.npz"), "slots": _artifact(held, a.held, "slots.parquet")}
    matched = None
    checkpoints = {}
    for arm, folder in _arm_paths(a.run).items():
        last, final, status = (folder / name for name in ("last.pt", "final.pt", "status.json"))
        last_state = torch.load(last, map_location="cpu", mmap=True, weights_only=False)
        final_state = torch.load(final, map_location="cpu", mmap=True, weights_only=False)
        current = verify_checkpoints(last_state, final_state, read_json(status), arm=arm, fit=a.fit,
                                     fit_hash=fit_hash, cohort=fit["config"]["writer_pack_cohort_sha256"],
                                     copy_sha=fit["inputs"]["copy_closure"]["v3_proof"]["sha256"],
                                     initializer=init, release=a.retriever_release, steps=a.steps,
                                     context=context["config"])
        del last_state, final_state
        if matched is None:
            matched = current
        elif matched != current:
            raise ValueError("The three parent arms changed the recipe, vocabulary or native model shape")
        paths.update({f"{arm}_last": last, f"{arm}_final": final, f"{arm}_status": status})
        checkpoints[arm] = receipt.file_digest(final)
    recipe, config, vocab = matched
    stamp = receipt.receipt(paths, {"arms": ARMS, "query_n": len(q), "readable_n": readable, "draws": DRAWS,
                                    "seed_policy": SEED_POLICY, "steps": a.steps, "config": config,
                                    "vocab": vocab, "initializer": init, "recipe": recipe})
    if any(stamp["inputs"][f"{arm}_final"] != checkpoints[arm] for arm in ARMS):
        raise ValueError("A final parent checkpoint changed while validating the matched recipe")
    stamp.update(format=CHECK_FORMAT, paths={role: str(path.resolve(strict=True)) for role, path in paths.items()})
    receipt.require(a.out, stamp)
    print(f"Admitted {len(q)} clean-z queries with {DRAWS} raw attempts per arm", flush=True)


def _check_document(path: Path) -> dict:
    meta = read_json(path)
    config = meta["config"]
    if (meta["format"] != CHECK_FORMAT or config["arms"] != list(ARMS) or config["draws"] != DRAWS
            or config["query_n"] != sum(SIZES[pool] for pool in POOLS) or config["seed_policy"] != SEED_POLICY):
        raise ValueError("Expected the matched 96-attempt full clean-z admission")
    return meta


def query_seed(qid: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"c3-parent-writer:{qid}".encode(), digest_size=8).digest(), "little")


def sample_all_slots(model, vocab: Vocab, context: dict):
    """Use the native sample-only graph and keep every measured parent slot active."""
    import torch

    from casmi.aligned.preference import QueryEncoder
    from casmi.denovo.fast_decode import GuidedDecodeWorkspace
    from casmi.device import cuda_autocast, inference_autocast_dtype

    dev = next(model.parameters()).device
    n = len(context["qids"])
    ids = np.empty((n, DRAWS, model.config.max_len), dtype=np.uint8)
    logp = np.empty((n, DRAWS), dtype=np.float32)
    done = np.empty((n, DRAWS), dtype=bool)
    amp = inference_autocast_dtype(dev, fp32=False)
    encode = QueryEncoder(model)
    fields = (*encode.fields, *FIELDS)
    workspace = None
    try:
        with torch.inference_mode():
            for start in range(0, n, 32):
                end = min(start + 32, n)
                ev = {name: torch.as_tensor(context[name][start:end], device=dev) for name in fields}
                formula = torch.as_tensor(context["formula"][start:end], device=dev)
                heavy = model.heavy(formula)
                with cuda_autocast(dev, amp):
                    mem, mask, cmem, cmask = encode(formula, ev)
                for i, qid in enumerate(context["qids"][start:end]):
                    b = slice(i, i + 1)
                    if workspace is None:
                        workspace = GuidedDecodeWorkspace(model, vocab, mem[b], mask[b], None, None, model.token_atoms,
                                                           width=DRAWS, length=model.config.max_len, graph_chunk=23,
                                                           ctx_mem=cmem[b], ctx_mask=cmask[b], use_prior=False)
                    else:
                        workspace.update_memory(mem[b], mask[b], None, None, cmem[b], cmask[b])
                    workspace.rng.manual_seed(query_seed(int(qid)))
                    seq, scores, _, completed = workspace.sample_rounds(heavy[b], 1)
                    ids[start + i], logp[start + i], done[start + i] = seq.numpy(), scores.numpy(), completed.numpy()
    finally:
        if workspace is not None:
            workspace.close()
    return ids, logp, done


def decode(a) -> None:
    import torch

    from casmi.aligned.writer import Writer, config_of
    from casmi.cuda_graph import use_expandable_segments

    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Native parent decode requires a queued CUDA lease")
    stamp = _check_document(a.check)
    roles = ("fit", "held", "context", "c3", "panels", "queries", "evidence", "parents", "slots", "retriever")
    paths = {role: _bind(stamp, role) for role in roles}
    final = _bind(stamp, f"{a.arm}_final")
    context = open_context(paths["held"].parent, paths["context"].parent, a.arm)
    query_file, q = _queries(paths["c3"].parent)
    if query_file != paths["queries"]:
        raise ValueError("Held roster points to another signed query file")
    _prompt_roster(context, q)
    state = torch.load(final, map_location="cpu", mmap=True, weights_only=False)
    approved = stamp["config"]
    if (state["config"] != approved["config"] or tuple(state["vocab"]) != tuple(approved["vocab"])
            or state["parent_fit"]["arm"] != a.arm or state["step"] != approved["steps"]
            or state["parent_initializer"] != approved["initializer"]):
        raise ValueError("This final checkpoint is not the checked native arm")
    config = config_of(state["config"])
    vocab = Vocab(tuple(state["vocab"]))
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    model = Writer(config, vocab).eval()
    model.load_state_dict(state["model"])
    model = model.cuda()
    del state

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, _sealed_directory(a.out) as out:
        ids, scores, done = sample_all_slots(model, vocab, context)
        payload = out / "draws.npz"
        np.savez(payload, qids=context["qids"], ids=ids, score_cond=scores, done=done)
        meta = receipt.receipt({"check": a.check, "final": final}, {
            "arm": a.arm, "draws": DRAWS, "seed_policy": SEED_POLICY, "query_n": len(q), "seq_len": config.max_len,
            "gpu_peak_bytes": torch.cuda.max_memory_allocated(), "scope": scope.report(),
        })
        meta.update(format=TAPE_FORMAT, outputs={payload.name: receipt.file_digest(payload)})
        receipt.write(out / "draws.json", meta)


def load_tape(path: Path, check_digest: dict, check_meta: dict, arm: str, qids: np.ndarray) -> tuple[Path, dict]:
    source = path / "draws.json"
    stamp = read_json(source)
    cfg = stamp["config"]
    shape = (len(qids), DRAWS)
    seq_len = check_meta["config"]["config"]["max_len"]
    if (stamp["format"] != TAPE_FORMAT or cfg["arm"] != arm or cfg["draws"] != DRAWS or cfg["query_n"] != len(qids)
            or cfg["seed_policy"] != SEED_POLICY or cfg["seq_len"] != seq_len
            or stamp["inputs"]["check"] != check_digest or stamp["inputs"]["final"] != check_meta["inputs"][f"{arm}_final"]):
        raise ValueError(f"{arm} tape was not produced from the approved native weights and budget")
    with np.load(_artifact(stamp, path, "draws.npz"), allow_pickle=False) as bank:
        tape = dict(bank)
    if (not np.array_equal(tape["qids"], qids) or tape["ids"].shape != (*shape, seq_len)
            or tape["ids"].dtype != np.uint8 or tape["done"].shape != shape or tape["done"].dtype != bool
            or tape["score_cond"].shape != shape or tape["score_cond"].dtype != np.float32):
        raise ValueError(f"{arm} tape did not emit exactly 96 raw attempts per registered query")
    return source, tape


def active_parents(path: Path, table: Path, qids: np.ndarray, vocab: Vocab) -> pl.DataFrame:
    """Resolve the actually exposed occupied slots, including masked rank holes."""
    rows = pl.read_parquet(table, columns=["parent", "qid", "metric_key", "archive"]).sort("parent")
    if (not np.array_equal(rows["parent"], np.arange(len(rows))) or any(rows.null_count().row(0))
            or not rows["metric_key"].str.contains(r"^[A-Z]{14}$").all()):
        raise ValueError("Malformed native held parent ledger")
    with np.load(path, allow_pickle=False) as bank:
        ids, kinds, tokens = bank["slots"], bank["slot_kind"], bank["tokens"]
    shape = (len(qids), len(ARMS), SLOTS)
    if (ids.shape != shape or kinds.shape != shape or len(tokens) != len(rows) or tokens.ndim != 2
            or not ((kinds == 0) == (ids == -1)).all()
            or np.any(ids[kinds != 0] < 0) or np.any(ids[kinds != 0] >= len(rows))):
        raise ValueError("Held parent ledger does not address the four native lanes")
    qpos, apos, slot = np.nonzero(kinds > 0)
    at = ids[qpos, apos, slot]
    kind = kinds[qpos, apos, slot]
    layout = np.asarray(((MEASURED,) * SLOTS, (DATABASE,) * SLOTS, (MEASURED, MEASURED, DATABASE, DATABASE)))
    archive = np.where(kind == MEASURED, "spectral", HELD_DB_SOURCE)
    if (not np.array_equal(kind, layout[apos, slot]) or not np.array_equal(rows["qid"].to_numpy()[at], qids[qpos])
            or not np.array_equal(rows["archive"].to_numpy()[at], archive) or (tokens[at] == vocab.pad).all(1).any()):
        raise ValueError("An occupied slot does not match its observed query, source lane or usable parent tokens")
    parents = pl.DataFrame({"qid": qids[qpos], "arm": np.asarray(ARMS)[apos], "slot": slot.astype(np.uint8),
                            "mkey": rows["metric_key"].to_numpy()[at], "source": archive})
    if parents.select("qid", "arm", "mkey").is_duplicated().any():
        raise ValueError("A native arm repeats a metric key across exposed parent slots")
    return parents


def _parse_query(tasks):
    return [row for task in tasks for row in _attempts(task)]


def count_draws(attempts: pl.DataFrame, parents: pl.DataFrame, coverage: pl.DataFrame) -> pl.DataFrame:
    group = ["qid", "arm"]
    if (len(attempts) != len(coverage) * DRAWS or attempts.select(*group, "draw").is_duplicated().any()
            or attempts.join(coverage.select(*group), on=group, how="anti").height):
        raise ValueError("Native attempt ledger has duplicate or unregistered issuance")
    raw = (attempts.join(coverage.select(*group), on=group, how="inner", validate="m:1").group_by(*group)
           .agg(attempts=pl.len(), first=pl.col("draw").min(), last=pl.col("draw").max()))
    if len(raw) != len(coverage) or raw.filter((pl.col("attempts") != DRAWS) | (pl.col("first") != 0)
                                               | (pl.col("last") != DRAWS - 1)).height:
        raise ValueError("Native attempts must preserve every signed draw ordinal")
    valid = attempts.filter(pl.col("mkey").is_not_null())
    valid_counts = valid.group_by(*group).agg(valid_attempts=pl.len(), distinct_keys=pl.col("mkey").n_unique())
    numeric = (coverage.join(valid_counts, on=group, how="left", validate="1:1")
               .join(raw.select(*group, "attempts"), on=group, validate="1:1"))
    returned = (valid.join(parents.select(*group, "mkey"), on=[*group, "mkey"], how="inner", validate="m:1")
                .group_by(*group).agg(parent_reemissions=pl.len(), distinct_parent_keys=pl.col("mkey").n_unique()))
    offered = parents.group_by(*group).agg(parent_count=pl.len())
    columns = ("valid_attempts", "distinct_keys", "parent_count", "parent_reemissions", "distinct_parent_keys")
    return (numeric.join(returned, on=group, how="left", validate="1:1")
            .join(offered, on=group, how="left", validate="1:1")
            .with_columns(pl.col(*columns).fill_null(0)).sort(*group))


def stage(a) -> None:
    stamp = _check_document(a.check)
    c3 = _bind(stamp, "c3")
    query_file, queries = _queries(c3.parent)
    require_digest(query_file, stamp["inputs"]["queries"])
    with np.load(_bind(stamp, "evidence"), allow_pickle=False) as rows:
        context = {k: rows[k] for k in ("qids", "formula", "spectra", "source")}
    _prompt_roster(context, queries)
    qids = context["qids"]
    paths, tapes = {}, {}
    checked = receipt.file_digest(a.check)
    for arm, path in _arm_paths(a.tape).items():
        paths[arm], tapes[arm] = load_tape(path, checked, stamp, arm, qids)
    vocab = Vocab(tuple(stamp["config"]["vocab"]))
    parents = active_parents(_bind(stamp, "parents"), _bind(stamp, "slots"), qids, vocab)
    jobs = (
        tuple((int(qid), arm, formula, tape["ids"][i], tape["score_cond"][i], tape["done"][i])
              for arm, tape in tapes.items())
        for i, (qid, formula) in enumerate(queries.select("qid", "formula").iter_rows())
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, _sealed_directory(a.out) as out:
        if grant() == 1:
            _init_decoder(vocab.tokens)
            parsed = [row for part in map(_parse_query, jobs) for row in part]
        else:
            with mp.get_context("forkserver").Pool(grant(), _init_decoder, (vocab.tokens,)) as pool:
                parsed = [row for part in pool.imap(_parse_query, jobs, chunksize=1) for row in part]
        attempts = pl.DataFrame(parsed, schema=ATTEMPTS, orient="row").rename({"lane": "arm"}).sort("qid", "arm", "draw")
        coverage = (queries.select("qid", "pool").with_columns(pl.Series("readable", (context["spectra"] >= 0).any(1)))
                    .join(pl.DataFrame({"arm": ARMS}), how="cross"))
        counts = count_draws(attempts, parents, coverage)
        files = {"attempts.parquet": attempts, "counts.parquet": counts, "parents.parquet": parents}
        for name, table in files.items():
            table.write_parquet(out / name)
        bindings = {"check": a.check, "c3": c3, "queries": query_file, **paths}
        meta = receipt.receipt(bindings, {"draws": DRAWS, "queries": len(queries), "attempts": len(attempts),
                                           "scope": scope.report(), "independent_rescoring": False})
        meta.update(format=STAGE_FORMAT, paths={k: str(p.resolve(strict=True)) for k, p in bindings.items()},
                    outputs={name: receipt.file_digest(out / name) for name in files})
        receipt.write(out / "meta.json", meta)


def with_reach(counts: pl.DataFrame, attempts: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    group = ["qid", "arm"]
    hits = (attempts.filter(pl.col("mkey").is_not_null()).join(truth, on=["qid", "mkey"], how="semi")
            .group_by(*group).agg(first_hit=pl.col("draw").min()))
    return (counts.join(hits, on=group, how="left", validate="1:1")
            .with_columns((pl.col("first_hit") < k).fill_null(False).alias(f"reach{k}") for k in ATTEMPT_CUTOFFS)
            .sort(*group))


def summarize(per_query: pl.DataFrame, bootstrap: int) -> dict:
    from casmi.bench.__main__ import paired_intervals

    arms, contrasts = [], []
    metrics = [f"reach{k}" for k in ATTEMPT_CUTOFFS]
    panels = [("all", per_query), *[(pool, per_query.filter(pool=pool)) for pool in POOLS]]
    for pool, rows in panels:
        if rows.is_empty():
            continue
        for arm, group in rows.group_by("arm", maintain_order=True):
            for scope, g in (("all", group), ("readable", group.filter("readable")), ("no_acquisitions", group.filter(~pl.col("readable")))):
                if g.is_empty():
                    continue
                counts = g.select(pl.sum("attempts", "valid_attempts", "distinct_keys", "parent_count", "parent_reemissions",
                                        "distinct_parent_keys", *metrics)).row(0, named=True)
                arms.append({"pool": pool, "arm": arm[0], "scope": scope, "n": len(g), **counts,
                             "parent_reemission_rate": counts["parent_reemissions"] / counts["attempts"],
                             "rates": {name: counts[name] / len(g) for name in metrics}})
        mixed = rows.filter(arm="mixed").sort("qid")
        for base in ("measured", "db"):
            control = rows.filter(arm=base).sort("qid")
            if not mixed["qid"].equals(control["qid"]):
                raise ValueError("A native arm has a different held denominator")
            new, old = mixed.select(*metrics).to_numpy(), control.select(*metrics).to_numpy()
            delta = new.astype(np.float64) - old
            bounds = paired_intervals(delta, mixed["pool"].to_numpy(), bootstrap)
            for i, name in enumerate(metrics):
                wins, losses = int((delta[:, i] > 0).sum()), int((delta[:, i] < 0).sum())
                contrasts.append({"pool": pool, "arm": "mixed", "base": base, "metric": name, "n": len(mixed),
                                  "rescues": wins, "losses": losses, "net_new": wins - losses,
                                  "delta": float(delta[:, i].mean()), "interval95": bounds[i].tolist()})
    return {"arms": arms, "contrasts": contrasts}


def read(a) -> None:
    source = a.stage / "meta.json"
    stamp = read_json(source)
    if stamp["format"] != STAGE_FORMAT or stamp["config"]["independent_rescoring"] is not False or a.bootstrap <= 0:
        raise ValueError("Read requires one sealed label-free native stage and a positive paired-bootstrap count")
    checked = _bind(stamp, "check")
    check_meta = _check_document(checked)
    c3 = _bind(stamp, "c3")
    query_file, queries = _queries(c3.parent)
    query_digest = receipt.file_digest(query_file)
    if (query_digest != stamp["inputs"]["queries"] or query_digest != check_meta["inputs"]["queries"]
            or stamp["inputs"]["c3"] != check_meta["inputs"]["c3"]):
        raise ValueError("The native read has a different signed query universe")
    ready = (pl.read_parquet(_artifact(stamp, a.stage, name)) for name in
             ("counts.parquet", "attempts.parquet", "parents.parquet"))
    counts, attempts, _ = ready
    scopes = queries.select("qid", "pool").join(pl.DataFrame({"arm": ARMS}), how="cross")
    if (not scopes.sort("qid", "arm").equals(counts.select("qid", "pool", "arm").sort("qid", "arm"))
            or len(attempts) != len(scopes) * DRAWS or (counts["attempts"] != DRAWS).any()):
        raise ValueError("Label-free stage lost a registered C3 query or matched attempt ordinal")
    for arm in ARMS:
        _bind(stamp, arm)
    # No label file is opened before all three matched draw tape and stage receipts are verified.
    panels = _bind(check_meta, "panels")
    truth_path = _verified_output(c3.parent, read_json(panels), "truths.parquet")
    truth = (pl.scan_parquet(truth_path).filter(panel="clean_z")
             .select("qid", "pool", "formula", "mkey").sort("qid").collect())
    if (not truth.select("qid", "pool", "formula").equals(queries.select("qid", "pool", "formula"))
            or not truth["mkey"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()):
        raise ValueError("Expected exact metric keys for the entire sealed held roster")
    per_query = with_reach(counts, attempts, truth.select("qid", "mkey"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(a.out) as out:
        p = out / "per_query.parquet"
        per_query.write_parquet(p)
        meta = receipt.receipt({"stage": source, "truths": truth_path}, {
            "bootstrap": a.bootstrap, "cutoffs": ATTEMPT_CUTOFFS, "order": "raw attempt ordinal",
            "independent_rescoring": False, "queries": len(queries),
        })
        meta.update(format=READ_FORMAT, outputs={p.name: receipt.file_digest(p)}, **summarize(per_query, a.bootstrap))
        receipt.write(out / "read.json", meta)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("check")
    for name in ("fit", "context", "held", "inputs", "retriever-release"):
        preflight.add_argument(f"--{name}", type=Path, required=True)
    preflight.add_argument("--steps", type=int, required=True)
    preflight.add_argument("--run", action="append", required=True)
    gen = commands.add_parser("decode")
    gen.add_argument("--check", type=Path, required=True)
    gen.add_argument("--arm", choices=ARMS, required=True)
    ledger = commands.add_parser("stage")
    ledger.add_argument("--check", type=Path, required=True)
    ledger.add_argument("--tape", action="append", required=True)
    report = commands.add_parser("read")
    report.add_argument("--stage", type=Path, required=True)
    report.add_argument("--bootstrap", type=int, default=2000)
    for command, handler in ((preflight, check), (gen, decode), (ledger, stage), (report, read)):
        command.add_argument("--out", type=Path, required=True)
        command.set_defaults(handler=handler)
    a = p.parse_args()
    a.handler(a)


if __name__ == "__main__":
    main()
