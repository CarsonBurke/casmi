"""Blind issuance and paired exact-key reports for the V4 natural-product writer."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.aligned.analog_store import AnalogStore
from casmi.aligned.np_writer import NaturalProductWriter
from casmi.aligned.pack import WriterPack, adduct_deltas
from casmi.aligned.writer import Writer, config_of
from casmi.compile_cache import grant
from casmi.device import cuda_autocast, inference_autocast_dtype
from casmi.inverse.annotate import formula_counts
from casmi.spectra import AdductVocab, SpectrumStore
from casmi.specworld.contracts import SpecAnalogBatch
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import paired_report
from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16
from scripts.aligned.stage1_guided_decode import decode_panel
from scripts.aligned.writer_v5_v4_analogs import EVAL_SLOTS, load_analog_index
from scripts.frag_physics.roster import Inputs
from scripts.specworld.evaluate_clean_writer import (
    BUDGETS, ROLES, ROUTE_DRAWS, ROUTE_NAMES, SCORE_SHA, TOTAL_DRAWS,
    _acquire, _formulas, _open_fit, _open_json, _prompt_routes, _rank_queries, _read_frame,
)
from scripts.specworld import np_denovo_chemistry
from scripts.specworld.formula_picker_panels import (
    W1_LEDGER, W1_SHA256, archived_roles, clean_z_roles, open_score_panel,
)
from scripts.specworld.train_np_denovo import CLEAN, FORMAT, open_posterior
from scripts.specworld.train_stage1 import spectrum_arrays, to_cuda

PANELS = {"w1": 1713, "z_np": 204}
ATTEMPTS = (64, 128, 256, 512)
ISSUED = "casmi-np-denovo-offers-v1"
DRAWN = "casmi-np-denovo-tokens-v2"
COHORT = "casmi-np-denovo-w1-donor-cohort-v1"
BASELINE_DECODE_SHA = "29ee723031b894276eb9835b7322217c56ea5be0a44d1099950d255a6b3172fb"
GROUPED_BASELINE_DECODE_SHA = "b67837882958fc3ee21055d3b6d4ba114e351973d0e8f1bfcbcfcbcbf7446166"
BASELINE_ISSUE_SHA = "d64d34c5a3118b063f275876b3d86463043a5b112d1a2e71901446a6a0eadf4a"
BASELINE_ISSUE_SOURCE = {"bytes": 31557, "sha256": "ca22c7d85b06ba328652b465da55f9fa2718468bf9fd4683b2d02fe806f0f249"}
COHORT_BUILDER = {"bytes": 26370, "sha256": "2b7064fcfc2cbbf5a6756db03907dccac173191cb1f22ea8ab54f4da441d3fc7"}


def _freeze(inputs, root, fmt, outputs, **fields):
    return {"format": fmt, "source": receipt.file_digest(Path(__file__)), "inputs": inputs.digests,
            "outputs": {str(path.relative_to(root)): receipt.file_digest(path) for path in outputs}, **fields}


def _stage(inputs, root, name, fmt):
    path = root / name
    stamp = _open_json(inputs, path)
    sources = [receipt.file_digest(Path(__file__))]
    if fmt == COHORT:
        sources.append(COHORT_BUILDER)
    elif inputs.digests[str(path.resolve())]["sha256"] == {
        ISSUED: BASELINE_ISSUE_SHA, DRAWN: GROUPED_BASELINE_DECODE_SHA,
    }.get(fmt):
        sources.append(BASELINE_ISSUE_SOURCE)
    if stamp["format"] != fmt or stamp["source"] not in sources:
        raise ValueError(f"{name} belongs to another natural-product evaluator")
    return stamp


def _panel(inputs, panel):
    score = ROLES / "score"
    signed = _open_json(inputs, score / "manifest.json", SCORE_SHA)["panels"][panel]
    path, raw = open_score_panel(score, panel)
    queries = pl.read_parquet(inputs.bind(path, signed["outputs"]["queries.parquet"]),
                              columns=["qid", "bag_id"]).sort("qid")
    scans = pl.read_parquet(inputs.bind(path.with_name("scans.parquet"), signed["outputs"]["scans.parquet"]),
                            columns=["qid", "bag_id", "spectrum_row"])
    grouped = dict(scans.sort("spectrum_row").group_by("qid").agg("spectrum_row").iter_rows())
    physical = [np.asarray(grouped.get(q, []), dtype=np.int64) for q in queries["qid"]]
    if (len(queries) != PANELS[panel] or queries["qid"].n_unique() != len(queries)
            or len(scans) != signed["counts"]["scans"] or scans["spectrum_row"].n_unique() != len(scans)
            or scans.join(queries, on=("qid", "bag_id"), how="anti").height
            or sum(not len(rows) for rows in physical) != signed["counts"]["empty_queries"]):
        raise ValueError("registered panel or its physical acquisitions changed")
    return queries, physical, check_unsealed(raw)


def _weights(inputs, pack, run, shared_dose):
    fit, clean, _ = _open_fit(inputs, CLEAN / "fit")
    cls, checkpoint, binding = Writer, clean, receipt.file_digest(fit)
    if run is not None:
        dev = _open_json(inputs, run / "fit.json")
        if (dev["format"] != FORMAT or not dev.get("plateau") or not dev.get("checkpoint")
                or dev["roles"]["clean_writer"] != receipt.file_digest(clean)):
            raise ValueError("outer decoding requires a plateau-qualified matching model")
        if shared_dose:
            checkpoint = inputs.bind(run / "shared-dose.pt", dev["shared_dose_checkpoint"])
        else:
            checkpoint = inputs.bind(run / "best.pt", dev["checkpoint"])
        cls, binding = NaturalProductWriter, receipt.file_digest(run / "fit.json")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if tuple(state["vocab"]) != pack.vocab.tokens:
        raise ValueError("weights and signed Writer vocabulary disagree")
    model = cls(config_of(state["config"]), pack.vocab)
    model.load_state_dict(state["model"])
    return model.cuda().eval(), binding


def _cohort(inputs, root):
    stamp = _stage(inputs, root, "cohort.json", COHORT)
    qids = _read_frame(inputs, root, stamp, "w1.parquet").sort("qid")
    donors = _read_frame(inputs, root, stamp, "donors.parquet").sort("qid")
    if qids["qid"].n_unique() != len(qids) or not qids["qid"].equals(donors["qid"]):
        raise ValueError("W1 frozen cohort and donor prefix disagree")
    return stamp, qids, donors


def _posterior_context(model, store, physical, vocab, names):
    adducts = stores_adduct_lookup(store, names)
    usable = (adducts >= 0) & np.isfinite(store.precursor_mz) & (store.precursor_mz > 0)
    selections = [q[usable[q]][:3] for q in physical]
    states = []
    with cuda_autocast(next(model.parameters()).device, inference_autocast_dtype(torch.device("cuda"), fp32=False)):
        for start in range(0, len(physical), 64):
            arrays = spectrum_arrays(store, selections[start:start + 64], vocab, max_scans=3, max_peaks=48)
            state, _ = model.encode(SpecAnalogBatch(*to_cuda(arrays)))
            states.append(state.h_query)
    return torch.cat(states)


def stores_adduct_lookup(store, names):
    remap = np.array([name in names for name in store.adducts.names], dtype=bool)
    return np.where((store.adduct_id >= 0) & remap[store.adduct_id.clip(min=0)], 0, -1)


def _probabilities(posterior, state, counts):
    prior = posterior.bit_predictor(state + posterior.formula(torch.log1p(counts.float()))).float()
    return (prior * posterior.calibration[0] + posterior.calibration[1]).sigmoid()


def _attempt_draws(n):
    return (5 * n // 8, 2 * n // 8, n // 8)


def _sample_profile_rows(part, count):
    return part[np.linspace(0, len(part) - 1, count, dtype=np.intp).tolist()]


def _permute_spectra(spectra, physical, contexts):
    """Keep the target formula routes and shuffle the whole measured evidence package."""
    active = np.flatnonzero([len(q) > 0 for q in spectra])
    shifted = np.random.default_rng(648).permutation(active)
    order = np.arange(len(spectra))
    order[shifted] = np.roll(shifted, 1)
    return ([column[i] for i in order] for column in (spectra, physical, contexts))


@torch.inference_mode()
def decode(args, scope, *, issuer=None):
    inputs = Inputs()
    cohort, w1, frozen_donors = _cohort(inputs, args.cohort)
    guard = CLEAN / "roles-fit"
    pack = WriterPack(guard / "pack")
    model, checkpoint = _weights(inputs, pack, args.run, args.shared_dose)
    index, bank = load_analog_index(guard), AnalogStore(guard / "analog")
    inputs.bind(guard / "analog/meta.json")
    dtype = inference_autocast_dtype(torch.device("cuda"), fp32=False)
    _cast_decoder_bf16(model, dtype)
    post, vocab = None, None
    if args.run is not None:
        post, stamp, flow = open_posterior()
        post.to("cuda")
        vocab = stamp["adduct_vocab"]
        del flow
    names = inputs.bind(Path("data/corpus/spectra_store/adducts.txt")).read_text().split("\n")
    if len(names) != model.config.adducts or not np.array_equal(
        pack.adduct_deltas, adduct_deltas(AdductVocab(names)), equal_nan=True,
    ):
        raise ValueError("signed physical adducts differ from the native Writer training ABI")
    masses, counts_table = (np.load(inputs.bind(guard / "pack" / f"{k}.npy"), mmap_mode="r", allow_pickle=False)
                            for k in ("f_mass", "f_formula"))
    panels, outputs, workspace = {}, [], {}
    verified_grouping = False
    try:
        for p, panel in enumerate(PANELS):
            start = perf_counter()
            queries, physical, raw = _panel(inputs, panel)
            if panel == "w1":
                keep = queries["qid"].is_in(w1["qid"].implode())
                physical = [rows for rows, use in zip(physical, keep, strict=True) if use]
                queries = queries.filter(keep)
                if not queries.equals(w1):
                    raise ValueError("frozen W1 stratum does not match signed scans")
            source, spectra, scans = _acquire(raw, physical, names, pack.adduct_deltas, pack.vocab, model.config)
            donors, similarity = index.retrieve(scans)
            donor_tape = pl.DataFrame({"qid": queries["qid"], "donor_owner": donors.tolist()})
            if panel == "w1" and not donor_tape.equals(frozen_donors):
                raise ValueError("new W1 retrieval differs from the distance-certified prefix")
            contexts = list(zip(donors, similarity, strict=True))
            forms, fallback = _formulas(model, source, pack, spectra, masses, counts_table, bank, contexts)
            plans = _prompt_routes(queries, forms, fallback)
            if args.permute:
                spectra, physical, contexts = _permute_spectra(spectra, physical, contexts)
            posterior_state = (
                _posterior_context(post, SpectrumStore(raw), physical, vocab, names)
                if post is not None else None
            )
            torch.cuda.synchronize()
            common = perf_counter() - start
            folder = args.out / panel
            folder.mkdir()
            queries.write_parquet(folder / "queries.parquet")
            plans.write_parquet(folder / "prompts.parquet")
            donor_tape.write_parquet(folder / "donors.parquet")
            positions = {q: i for i, q in enumerate(queries["qid"])}
            def generate(part, draws, destination, route, i, prefixes=(), width=args.draw_width,
                         sort_by_size=not args.native_draw_order, on_draw_batch=None):
                start = perf_counter()
                loc = [positions[q] for q in part["qid"]]
                formula = formula_counts(part["formula"].to_list())
                prob = None
                if post is not None:
                    with cuda_autocast(torch.device("cuda"), dtype):
                        prob = _probabilities(post, posterior_state[loc], torch.as_tensor(formula, device="cuda"))
                if prefixes:
                    torch.cuda.synchronize()
                setup = perf_counter() - start
                logs = decode_panel(
                    model, pack.vocab, source, pack, part["qid"].to_numpy(), formula,
                    [spectra[j] for j in loc], [0.0], draws, width, args.query_batch,
                    destination, route, workspace, an_store=bank, an_list=[contexts[j] for j in loc],
                    seed=173 + 3 * p + i, grouped_cross=True,
                    strict_smiles=args.run is not None or args.strict_control, posterior=prob, prefix_draws=prefixes,
                    group_formula_size=sort_by_size, on_draw_batch=on_draw_batch,
                )
                if prefixes:
                    return setup + logs["encode_s"], next(iter(logs["arms"].values()))

            if (args.profile_widths or args.profile_grouping) and not verified_grouping:
                from tempfile import TemporaryDirectory

                first_route = plans.filter(pl.col("route") == 0)
                prompts = _sample_profile_rows(first_route, min(len(first_route), 4 * args.query_batch))
                trials = []
                if args.profile_grouping:
                    legs = ((args.draw_width, False), (args.draw_width, True))
                else:
                    legs = tuple((width, not args.native_draw_order) for width in args.profile_widths)
                for rep, (width, grouping) in enumerate((*legs, *reversed(legs))):
                    with TemporaryDirectory(dir=args.out) as scratch:
                        warm = perf_counter()
                        generate(prompts.head(args.query_batch), 64, Path(scratch), "warm", 0,
                                 width=width, sort_by_size=grouping)
                        torch.cuda.synchronize()
                        warm = perf_counter() - warm
                        start = perf_counter()
                        setup, arm = generate(prompts, 64, Path(scratch), "timed", 0, (64,),
                                              width=width, sort_by_size=grouping)
                        row = {"trial": rep, "width": width, "group_formula_size": grouping,
                               "queries": len(prompts), "draws": 64,
                               "warmup_s": warm, "prepare_s": setup, "sample_s": arm["prefix_s"][64],
                               "wall_s": perf_counter() - start, "complete_share": arm["complete_share"],
                               "reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30}
                        print(json.dumps(row), flush=True)
                        trials.append(row)
                profile_path = args.out / "profile.json"
                receipt.write(profile_path, {"trials": trials, "common_s": common,
                                             "scope": scope.report(), "inputs": inputs.digests})
                if not args.continue_after_profile:
                    return
                outputs.append(profile_path)
                verified_grouping = True

            # Exclude first CUDA graph capture from the warm serving budget on both arms.
            if plans.height:
                from tempfile import TemporaryDirectory

                with TemporaryDirectory(dir=args.out) as scratch:
                    generate(plans.filter(pl.col("route") == 0).head(args.query_batch),
                             args.draw_width, Path(scratch), "warm", 0)
                torch.cuda.synchronize()
            stats = dict.fromkeys(map(str, ATTEMPTS), 0.)
            timed_attempts = dict.fromkeys(map(str, ATTEMPTS), 0)
            qids, predicted, prompts = _prompts(plans)
            routes = [None] * len(ROUTE_NAMES)
            route_order = (1, 2, 0) if issuer is not None else range(len(ROUTE_NAMES))
            if issuer is not None:
                issuer.start_panel(panel, queries, donor_tape)

            def batch_ready(rows, values):
                ids, scores, _, done = values
                batch_routes = [(ids, done, scores)]
                batch_routes.extend(tuple(column[rows] for column in route) for route in routes[1:])
                issuer.submit(qids[rows], [predicted[row] for row in rows], batch_routes)

            for i in route_order:
                route, part = ROUTE_NAMES[i], prompts[i]
                if part.height:
                    prefixes = tuple(_attempt_draws(n)[i] for n in ATTEMPTS)
                    callback = batch_ready if issuer is not None and i == 0 else None
                    setup, arm = generate(part, prefixes[-1], folder, route, i, prefixes, on_draw_batch=callback)
                    if issuer is not None and i != 0:
                        routes[i] = _route_tape(folder / f"{route}_w0p00.npz", qids, ROUTE_DRAWS[i])
                    for n, stop in zip(ATTEMPTS, prefixes, strict=True):
                        stats[str(n)] += setup + arm["prefix_s"][stop]
                        timed_attempts[str(n)] += arm["prefix_attempts"][stop]
            panels[panel] = {"common_s": common, "decode_s": stats, "timed_attempts": timed_attempts, "queries": len(queries),
                             "active": plans["qid"].n_unique()}
            if issuer is not None and not len(qids):
                issuer.submit(qids, predicted, None)
            outputs.extend(sorted(path for path in folder.rglob("*") if path.is_file()))
            print(json.dumps({panel: panels[panel]}), flush=True)
    finally:
        for key in list(workspace):
            if isinstance(key, tuple) and key[0] == "gws":
                workspace.pop(key).close()
    report = _freeze(inputs, args.out, DRAWN, outputs, panels=panels, checkpoint=checkpoint,
                     cohort=receipt.file_digest(args.cohort / "cohort.json"),
                     draw_width=args.draw_width,
                     group_formula_size=not args.native_draw_order,
                     run=None if args.run is None else str(args.run), strict=args.run is not None or args.strict_control,
                     permuted_spectra=args.permute, shared_dose=args.shared_dose,
                     peak_vram_gib=torch.cuda.max_memory_reserved() / 2 ** 30, scope=scope.report())
    receipt.write(args.out / "decode.json", report)
    return report


def _route_tape(path, qids, draws):
    with np.load(path, allow_pickle=False) as tape:
        if not np.array_equal(tape["qids"], qids) or tape["done"].shape != (len(qids), draws):
            raise ValueError("token tape changed its registered query ordering or budget")
        return tape["ids"], tape["done"], tape["score_cond"]


def _raw_routes(inputs, root, meta, panel, qids):
    if not len(qids):
        return None
    routes = []
    for name, draws in zip(ROUTE_NAMES, ROUTE_DRAWS, strict=True):
        branch = f"{panel}/{name}_w0p00.npz"
        routes.append(_route_tape(inputs.bind(root / branch, meta["outputs"][branch]), qids, draws))
    return routes


def _draw_prefix(routes, n):
    slices = (tuple(values[:, :stop] for values in route)
              for route, stop in zip(routes, _attempt_draws(n), strict=True))
    return tuple(np.concatenate(columns, axis=1) for columns in zip(*slices, strict=True))


class _RouteTokenView:
    """Index packed draws using their position within the native 512-attempt layout."""

    def __init__(self, ids, indices):
        self.ids = ids
        self.indices = np.full(TOTAL_DRAWS, -1, dtype=np.intp)
        self.indices[indices] = np.arange(len(indices))

    def __getitem__(self, picked):
        rows, columns = picked
        local = self.indices[columns]
        if (local < 0).any():
            raise ValueError("chemistry requested an unsampled route position")
        return self.ids[rows, local]


def _rank_budget(qids, ids, done, scores, predicted, resolve, n):
    if n == TOTAL_DRAWS:
        return _rank_queries(qids, ids, done, scores, predicted, resolve)
    native_offsets = np.r_[0, np.cumsum(ROUTE_DRAWS)[:-1]]
    indices = np.concatenate([a + np.arange(m) for a, m in zip(native_offsets, _attempt_draws(n), strict=True)])
    shape = (len(qids), TOTAL_DRAWS)
    native_done, native_scores = np.zeros(shape, bool), np.full(shape, -np.inf, np.float32)
    native_done[:, indices] = done
    native_scores[:, indices] = scores
    return _rank_queries(qids, _RouteTokenView(ids, indices), native_done, native_scores, predicted, resolve)


def _prompts(plans):
    prompts = [plans.filter(pl.col("route") == i) for i in range(len(ROUTE_NAMES))]
    qids = prompts[0]["qid"].to_numpy()
    if any(not np.array_equal(table["qid"].to_numpy(), qids) for table in prompts[1:]):
        raise ValueError("formula route query sets differ")
    return qids, list(zip(*(table["formula"] for table in prompts), strict=True)), prompts


def _issue_batch(qids, predicted, routes, resolver):
    if routes is None:
        routes = [(np.empty((0, n, 0), np.uint8), np.empty((0, n), bool), np.empty((0, n), np.float32))
                  for n in ROUTE_DRAWS]
    batches = []
    for n in ATTEMPTS:
        start = perf_counter()
        offers, counts, _ = _rank_budget(qids, *_draw_prefix(routes, n), predicted, resolver, n)
        batches.append((offers, counts, perf_counter() - start))
    return batches


def _write_issued_panel(root, roster, donors, batches, timing, archive_s):
    root.mkdir()
    donors.write_parquet(root / "donors.parquet")
    roster.write_parquet(root / "queries.parquet")
    chemistry, budgets = 0., {}
    for n, rows in zip(ATTEMPTS, zip(*batches, strict=True), strict=True):
        offered, counted, seconds = zip(*rows, strict=True)
        offers = pl.concat(offered).sort("qid", "source_rank")
        counts = pl.concat(counted).sort("qid")
        if counts["qid"].n_unique() != timing["active"] or len(counts) != timing["active"]:
            raise ValueError("issuance batches did not cover each active query exactly once")
        chemistry += sum(seconds)
        key = str(n)
        budgets[key] = {
            "ms": 1000 * (timing["common_s"] + timing["decode_s"][key] + chemistry) / len(roster),
            "prepare_s": timing["common_s"], "decode_s": timing["decode_s"][key],
            "chemistry_cumulative_s": chemistry, "archive_read_s": archive_s,
            "timed_attempts": timing["timed_attempts"][key],
            "coverage": {str(k): int((counts["offered"] >= k).sum()) for k in BUDGETS},
            "completed": int(counts["complete"].sum()), "certified": int(counts["formula_valid_checked"].sum()),
        }
        offers.write_parquet(root / f"offers-{n}.parquet")
        counts.write_parquet(root / f"counts-{n}.parquet")
    return budgets


def _seal_issuance(inputs, out, raw, stamp, scope, summary, resolver, pipeline):
    inputs.bind(raw / "decode.json")
    inputs.bind(Path(np_denovo_chemistry.__file__))
    outputs = sorted(path for panel in PANELS for path in (out / panel).iterdir())
    carried = {key: stamp[key] for key in (
        "checkpoint", "cohort", "draw_width", "group_formula_size", "strict",
        "run", "permuted_spectra", "shared_dose",
    )}
    report = _freeze(inputs, out, ISSUED, outputs, panels=summary, **carried,
                     chemistry_timing="successive-prefix-frontiers-v1", pipeline=pipeline,
                     chemistry_cache=resolver.cache_report(), scope=scope.report())
    receipt.write(out / "issue.json", report)


class _StreamingIssue:
    """Run one exact chemistry coordinator over the bounded, frozen query roster."""

    def __init__(self, resolver, coordinator):
        self.resolver = resolver
        self.coordinator = coordinator
        self.panels = {}

    def start_panel(self, name, roster, donors):
        self.pending = []
        reset = self.coordinator.submit(self.resolver.reset_panel)
        self.panels[name] = (roster, donors, self.pending, reset)

    def submit(self, qids, predicted, routes):
        self.pending.append(self.coordinator.submit(_issue_batch, qids, predicted, routes, self.resolver))

    def write(self, out, timings):
        summary = {}
        for name, (roster, donors, pending, reset) in self.panels.items():
            reset.result()
            summary[name] = _write_issued_panel(
                out / name, roster, donors, [job.result() for job in pending], timings[name], 0.,
            )
            print(json.dumps({name: summary[name]}), flush=True)
        return summary


def decode_and_issue(args, scope):
    if grant() < 2:
        raise ValueError("streaming issuance requires CPUs for both decoding and chemistry")
    ctx = mp.get_context("forkserver")
    pack = WriterPack(CLEAN / "roles-fit/pack")
    inputs = Inputs()
    wall = perf_counter()
    with ProcessPoolExecutor(max_workers=grant(), mp_context=ctx) as pool, ThreadPoolExecutor(1) as thread:
        resolver = np_denovo_chemistry.DrawResolver(pack.vocab, pool)
        stream = _StreamingIssue(resolver, thread)
        stamp = decode(args, scope, issuer=stream)
        decode_wall = perf_counter() - wall
        torch.cuda.empty_cache()
        reserved_gib = torch.cuda.memory_reserved() / 2 ** 30
        released = False
        if os.getenv("MLQ_ADMISSION") == "controlled" and reserved_gib == 0:
            # This one-shot attempt has no more CUDA work. Any retry needs its GPU declaration restored.
            update = subprocess.run(
                ["mlq", "set-resources", "--vram", "0", os.environ["MLQ_JOB_ID"]],
                capture_output=True, text=True, check=False,
            )
            released = update.returncode == 0
            if not released:
                print(f"mlq VRAM release failed: {update.stderr.strip()}", flush=True)
        print(json.dumps({"decode_wall_s": decode_wall, "peak_vram_gib": stamp["peak_vram_gib"],
                          "drain_reserved_gib": reserved_gib, "vram_declaration_released": released}), flush=True)
        summary = stream.write(args.issue_out, stamp["panels"])
        issue_wall = perf_counter() - wall
        resolver.publish_cache()
        pipeline = {"kind": "parallel", "decode_wall_s": decode_wall, "offers_ready_wall_s": issue_wall,
                    "chemistry_drain_and_write_s": issue_wall - decode_wall,
                    "preseal_wall_s": perf_counter() - wall, "vram_declaration_released": released}
        print(json.dumps({"pipeline": pipeline}), flush=True)
        _seal_issuance(inputs, args.issue_out, args.out, stamp, scope, summary, resolver, pipeline)


def issue(args, scope):
    ctx = mp.get_context("forkserver")
    inputs = Inputs()
    decode_stamp = _stage(inputs, args.decode, "decode.json", DRAWN)
    pack = WriterPack(CLEAN / "roles-fit/pack")
    summary = {}
    wall = perf_counter()
    with ProcessPoolExecutor(max_workers=grant(), mp_context=ctx) as pool:
        resolver = np_denovo_chemistry.DrawResolver(pack.vocab, pool)
        for panel in PANELS:
            def frame(name):
                return _read_frame(inputs, args.decode, decode_stamp, f"{panel}/{name}.parquet")

            roster, plans, donors = (frame(name) for name in ("queries", "prompts", "donors"))
            qids, predicted, _ = _prompts(plans)
            start = perf_counter()
            routes = _raw_routes(inputs, args.decode, decode_stamp, panel, qids)
            archive_s = perf_counter() - start
            resolver.reset_panel()
            batches = [_issue_batch(qids, predicted, routes, resolver)]
            summary[panel] = _write_issued_panel(
                args.out / panel, roster, donors, batches, decode_stamp["panels"][panel], archive_s,
            )
            print(json.dumps({panel: summary[panel]}), flush=True)
        resolver.publish_cache()
        pipeline = {"kind": "serial", "issue_wall_s": perf_counter() - wall}
        _seal_issuance(inputs, args.out, args.decode, decode_stamp, scope, summary, resolver, pipeline)


def _far_w1(inputs, labels, don):
    from casmi.structure.graph import graph_cache
    from scripts.specworld.np_denovo_donors import classify_pairs

    pack = WriterPack(CLEAN / "roles-fit/pack")
    truth = inputs.bind(Path("data") / W1_LEDGER, W1_SHA256)
    drawings = pl.read_parquet(truth, columns=["qid", "truth_smiles"]).unique()
    roles = labels.filter(cls="C3").join(drawings, on="qid", validate="1:1").join(don, on="qid", validate="1:1")
    slots = np.asarray(roles["donor_owner"].to_list(), dtype=np.int32)
    if slots.shape != (len(roles), EVAL_SLOTS) or len(roles) != labels.filter(cls="C3").height:
        raise ValueError("the signed W1 C3 roster and donor prefix disagree")
    row, slot = np.nonzero(slots >= 0)
    mol = slots[row, slot]
    unique, inverse = np.unique(mol, return_inverse=True)
    start = pack.m_sp[unique]
    spellings = [pack.vocab.decode(pack.sp_tok[pack.sp_off[s]:pack.sp_off[s + 1]]) for s in start]
    graph = graph_cache()
    smiles = pl.Series("smiles", roles["truth_smiles"].to_list() + spellings)
    graphs = np.asarray(graph.rows(smiles, workers=min(4, grant())))
    tag = classify_pairs(graphs[row], graphs[len(roles):][inverse], graph.columns())
    near = np.zeros(len(roles), dtype=bool)
    unknown = np.zeros_like(near)
    np.logical_or.at(near, row, np.asarray(tag) == "near")
    np.logical_or.at(unknown, row, np.asarray(tag) == "unresolved")
    eligible = ~near & ~unknown
    return (labels.join(roles.filter(pl.Series(eligible)).select("qid"), on="qid", how="semi"),
            {"c3": len(roles), "near": int(near.sum()), "unresolved_without_near": int((unknown & ~near).sum()),
             "empty_donor_prefix": int((slots < 0).all(axis=1).sum()), "slots": EVAL_SLOTS})


def freeze_cohort(args, scope):
    """Classify the historical blind prefix without reading any candidate hits."""
    from scripts.specworld.evaluate_clean_writer import DECODE_FORMAT

    inputs = Inputs()
    labels, _, _ = archived_roles(Path("data").resolve(), "w1", inputs)
    root = CLEAN / "outer-decode"
    old = _open_json(inputs, root / "decode.json", BASELINE_DECODE_SHA)
    if old["format"] != DECODE_FORMAT:
        raise ValueError("archived donor tape has the wrong decoding format")
    donors = _read_frame(inputs, root, old, "w1/donors.parquet").select("qid", "donor_owner")
    selected, counts = _far_w1(inputs, labels, donors)
    if selected.is_empty():
        raise ValueError("no certified W1 far-only C3 queries")
    w1 = selected.select(pl.col("qid", "bag_id").cast(pl.Int64)).sort("qid")
    w1.write_parquet(args.out / "w1.parquet")
    donors.join(w1.select("qid"), on="qid", how="semi").sort("qid").write_parquet(args.out / "donors.parquet")
    files = [args.out / name for name in ("w1.parquet", "donors.parquet")]
    stamp = _freeze(inputs, args.out, COHORT, files, counts=counts | {"eligible": len(w1)}, scope=scope.report())
    receipt.write(args.out / "cohort.json", stamp)
    print(json.dumps(stamp["counts"]), flush=True)


def read(args, scope):
    inputs = Inputs()
    cohort, w1, _ = _cohort(inputs, args.cohort)
    baseline, treatment = (_stage(inputs, root, "issue.json", ISSUED)
                           for root in (args.baseline, args.treatment))
    if treatment["run"] is None:
        raise ValueError("treatment requires an independently qualified spectral fit")
    stamp = receipt.file_digest(args.cohort / "cohort.json")
    if not (baseline["cohort"] == treatment["cohort"] == stamp):
        raise ValueError("the compared runs do not share the frozen far-only cohort")
    if (baseline.get("chemistry_timing") != "successive-prefix-frontiers-v1"
            or baseline["chemistry_timing"] != treatment.get("chemistry_timing")
            or baseline["draw_width"] != treatment["draw_width"]
            or baseline["group_formula_size"] != treatment["group_formula_size"]):
        raise ValueError("the compared runs do not use the same serving-time accounting")
    same_pipeline = baseline.get("pipeline", {}).get("kind", "serial") == treatment.get("pipeline", {}).get(
        "kind", "serial",
    )
    report = {}
    for panel in PANELS:
        path = Path("data").resolve()
        labels, _, _ = (archived_roles(path, panel, inputs) if panel == "w1" else clean_z_roles(path, inputs))
        labels = labels.select(pl.col("qid", "bag_id").cast(pl.Int64), "truth_key", "family", "cls").sort("qid")
        if panel == "w1":
            labels = labels.join(w1, on=["qid", "bag_id"], how="semi")

        def matches(root, stamp):
            roster, donors = (_read_frame(inputs, root, stamp, f"{panel}/{table}.parquet")
                              for table in ("queries", "donors"))
            if not roster.sort("qid").equals(labels.select("qid", "bag_id")):
                raise ValueError("blind roster did not retain every paired query")
            return donors.sort("qid")

        donors = matches(args.baseline, baseline)
        if not donors.equals(matches(args.treatment, treatment)):
            raise ValueError("paired arms used different donor prefixes")
        slice_report = cohort["counts"] if panel == "w1" else None
        if labels.is_empty():
            raise ValueError("the certified no-near panel is empty")
        truth = labels.select("qid", metric_key=pl.col("truth_key"))

        def exact(root, stamp, n, k):
            offers = _read_frame(inputs, root, stamp, f"{panel}/offers-{n}.parquet")
            return (offers.filter(pl.col("source_rank") <= k)
                    .select("qid", "metric_key", rank=pl.col("source_rank").cast(pl.UInt32))
                    .join(truth, on=["qid", "metric_key"], how="semi"))

        result = {}
        for k, control_n in zip(BUDGETS, (128, 512), strict=True):
            control = exact(args.baseline, baseline, control_n, k)
            ms = baseline["panels"][panel][str(control_n)]["ms"]
            same = exact(args.treatment, treatment, control_n, k)
            eligible = [n for n in ATTEMPTS if same_pipeline and treatment["panels"][panel][str(n)]["ms"] <= ms]
            reads = {"matched_draws": (same, control_n)}
            if eligible:
                n = max(eligible)
                reads["matched_ms"] = (exact(args.treatment, treatment, n, k), n)
            for label, (variant, n) in reads.items():
                metrics = paired_report(labels, variant, {"baseline": control},
                                        rank_columns={"candidate": "rank", "baseline": "rank"},
                                        draws=5000)["plain"]["metrics"]
                result[f"{label}_k{k}"] = {
                    "queries": len(labels), "baseline_hits": len(control), "variant_hits": len(variant),
                    "baseline_attempts": control_n, "variant_attempts": n, "baseline_ms": ms,
                    "variant_ms": treatment["panels"][panel][str(n)]["ms"], "metrics": metrics,
                }
            if not eligible:
                result[f"matched_ms_k{k}"] = {"baseline_ms": ms, "matched": False}
                if not same_pipeline:
                    result[f"matched_ms_k{k}"]["reason"] = "issuance pipelines differ"
        report[panel] = {"cohort": slice_report, "exact_key_reach": result}
    payload = {"report": report, "inputs": inputs.digests, "scope": scope.report()}
    receipt.write(args.out / "report.json", payload)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cohort", "decode", "issue", "read"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--issue-out", type=Path, help="stream exact blind issuance during decode")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--decode", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--treatment", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--query-batch", type=int, default=32)
    parser.add_argument("--draw-width", type=int, choices=(8, 16, 32, 64), default=32)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--profile-widths", type=int, nargs=2, choices=(8, 16, 32, 64))
    profiles.add_argument("--profile-grouping", action="store_true")
    parser.add_argument("--continue-after-profile", action="store_true")
    parser.add_argument("--native-draw-order", action="store_true")
    parser.add_argument("--strict-control", action="store_true")
    parser.add_argument("--permute", action="store_true")
    parser.add_argument("--shared-dose", action="store_true")
    args = parser.parse_args()
    if not os.getenv("MLQ_JOB_ID") or args.query_batch < 1:
        parser.error("requires an admitted mlq job and a positive query batch size")
    if (args.profile_widths or args.profile_grouping) and args.mode != "decode":
        parser.error("width profiling requires the decode path")
    if args.continue_after_profile and not args.profile_grouping:
        parser.error("continue-after-profile requires grouping validation")
    if args.issue_out and (args.mode != "decode" or args.profile_widths or args.profile_grouping):
        parser.error("streamed issuance requires a full decode")
    for name in ("out", "issue_out", "run", "decode", "baseline", "treatment", "cohort"):
        if (value := getattr(args, name)) is not None:
            setattr(args, name, check_unsealed(value))
    if (args.permute or args.shared_dose) and args.run is None:
        parser.error("permutation and shared-dose reads require a fitted natural-product Writer")
    if (args.mode in {"decode", "read"} and args.cohort is None
            or args.mode == "issue" and args.decode is None
            or args.mode == "read" and (args.baseline is None or args.treatment is None)):
        parser.error("decode and read need the signed cohort, issue needs a signed decode, and read needs both issued arms")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.issue_out:
        args.issue_out.mkdir(parents=True, exist_ok=False)
    with usage.Scope(whole=True) as scope:
        {"cohort": freeze_cohort, "decode": decode_and_issue if args.issue_out else decode,
         "issue": issue, "read": read}[args.mode](args, scope)


if __name__ == "__main__":
    main()
