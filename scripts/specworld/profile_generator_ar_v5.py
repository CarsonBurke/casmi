"""Measure the archived blind V5 prompt recipes at fixed 16- and 48-draw budgets."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.aligned.analog_store import AnalogStore
from casmi.aligned.pack import WriterPack
from casmi.aligned.score import Candidates, _cuda
from casmi.aligned.specrefine.admission import ANALOG, CHECKPOINT, PACK
from casmi.aligned.specrefine.eval import resolve_draws, round_robin
from casmi.compile_cache import grant
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.device import inference_autocast_dtype
from casmi.forward.refit import signed
from casmi.inverse.annotate import formula_counts
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from scripts.aligned import w1_c3_rescue as w1
from scripts.aligned import z_np_c3_writer as z_np
from scripts.aligned.stage1_guided_decode import (
    NP500_SPECTRA,
    _external_acquired,
    _load_analog_list,
    decode_panel,
)
from scripts.specrefine.eval_blind import ROUTING, signed_panel
from scripts.specworld.evaluate_generator_ar import (
    ARMS,
    DEV_FORMAT,
    DEV_STAMP,
    V5_TIMING_FORMAT,
    _query_archive_ids,
)
from scripts.specworld.rollouts_ar import read_run
from scripts.specworld.train_editor import PANELS, PREFIXES, blind_panel


def _exact_keys(vocab, ids, complete, formula):
    ids[~complete] = vocab.pad
    indices, records = resolve_draws(vocab, ids, grant())
    output = np.asarray([value[0] for value in records], dtype="U14")[indices]
    observed = formula_counts([value[2] for value in records])[indices]
    expected = formula_counts(formula.ravel().tolist()).reshape(observed.shape)
    output[~(complete & (observed == expected).all(-1))] = ""
    return output


def _w1_prompt(pack, queries, bound):
    """Build the frozen eight-route schedule and its shared simulated seed bank."""
    before = time.perf_counter()
    crosswalk = _query_archive_ids("w1", queries, bound)
    qids = np.array([q.qid for q in queries], dtype=np.int64)
    writer_ids = np.array([crosswalk[q] for q in qids], dtype=np.int64)
    scans_by_id = dict(pack.queries.filter(set="eval").select("qid", "spectra").iter_rows())
    scans = [np.asarray(scans_by_id[i][:9], dtype=np.int64) for i in writer_ids]
    analogs = _load_analog_list(ANALOG, "eval", "mixed", writer_ids)

    # The original blind cohort loader derives DB seed ranks from Stage 2 scores.
    # Its reference fields do not enter any prompt, formula choice or draw selection.
    _, routing = w1._select_w1_cohort(w1.DEFAULT_EB_W1, w1.DEFAULT_FR_W1, n_ctrl=250, seed=0)
    by_formula = routing["seeds_by_qf"]
    for (qid, formula), ids in list(by_formula.items()):
        neutral = w1._norm_hill(formula)
        if neutral:
            by_formula.setdefault((qid, neutral), ids)
    with np.load(check_unsealed(bound["sft_draws"]), allow_pickle=True) as archive:
        where = {int(q): i for i, q in enumerate(archive["qids"])}
        formula = archive["slice_formula_strs"].astype(str)[:, [where[q] for q in qids]]
    called = set(w1.TOP3_SLICES)
    seed = [[by_formula.get((q, f), [])[:4] if i in called else [] for q, f in zip(qids, row, strict=True)]
            for i, row in enumerate(formula)]
    keys = sorted({key for route in seed for row in route for key in row})
    indexes = {key: i for i, key in enumerate(keys)}
    prompt = [[[indexes[key] for key in row] for row in route] for route in seed]
    native = Candidates(w1.CANDS["w1_all"])
    seed_bank = w1._simulate_db_seed_bank(keys, {}, native, w1.DEFAULT_TEACHER_CKPT, torch.device("cuda"))

    counts = [formula_counts(row.tolist()) for row in formula]
    return (qids, scans, analogs, formula, counts, prompt, seed_bank, native), time.perf_counter() - before


def _w1_timing(model, pack, bank, inputs, draws, q_batch):
    prompt, setup_s = inputs
    qids, scans, analogs, formula, counts, seeds, seed_bank, native = prompt
    before = time.perf_counter()
    width = draws // len(w1.TOP3_SLICES)
    ids, _, done, details = w1._decode_slices(
        model, pack.vocab, pack, qids, scans, bank, analogs, counts,
        [spec[2] for spec in w1.SLICE_SPEC], seeds, seed_bank, native, width, q_batch,
        f"w1-v5-{draws}", slice_indices=w1.TOP3_SLICES,
    )
    order = round_robin(range(len(w1.TOP3_SLICES)), width, draws)
    slots = np.asarray(w1.TOP3_SLICES)[order // width]
    tape = dict(qids=qids, ids=ids[:, order], done=done[:, order], formula=formula[slots].T)
    return tape, {"queries": len(qids), "wall_mean_ms": 1000 * (setup_s + time.perf_counter() - before) / len(qids),
                  "setup_s": setup_s, "stage_times_s": details}


def _np_timing(model, pack, bank, name, queries, bound, draws, q_batch, out):
    before = time.perf_counter()
    qids = np.array([q.qid for q in queries], dtype=np.int64)
    raw = [np.asarray(q.scans, dtype=np.int64) for q in queries]
    if name == "np500":
        source, scans = _external_acquired(SpectrumStore(check_unsealed(NP500_SPECTRA)), raw, pack.vocab, peaks=182)
        analogs = _load_analog_list(ANALOG, "np500", "mixed", qids)
    elif name == "z_np":
        roster = signed_panel(name).filter(pl.col("qid").is_in(qids.tolist()) & (pl.col("spectra").list.len() > 0))
        mapped, _, nominations = z_np.measured_inputs(pack, roster)
        source = pack
        scans = [mapped.get(q, np.empty(0, dtype=np.int64))[:9] for q in qids]
        empty = (np.empty(0, dtype=np.int32), np.empty((0, 2), dtype=np.float32))
        analogs = [nominations.get(q, empty) for q in qids]
    else:
        raise ValueError(f"unsupported fixed V5 panel {name}")
    active = np.asarray([i for i, (q, spectrum) in enumerate(zip(queries, scans, strict=True))
                         if q.formulas and len(spectrum)], dtype=np.int64)
    with np.load(check_unsealed(bound["sft_draws"]), allow_pickle=False) as archive:
        where = {int(q): i for i, q in enumerate(archive["qids"])}
        formulas = archive["formulas"][:, [where[q] for q in qids[active]]]
        routes = archive["routes"][:draws]
        allocation = np.bincount(routes, minlength=len(formulas))

    stage, workspace = [], {}
    ids = np.full((len(qids), draws, model.config.max_len), pack.vocab.pad, dtype=np.uint8)
    done = np.zeros((len(qids), draws), dtype=np.bool_)
    prompts = np.full((len(qids), draws), "", dtype=formulas.dtype)
    try:
        for rank, width in enumerate(allocation):
            width = int(width)
            if not width:
                continue
            label = f"{name}-{draws}-f{rank + 1}"
            row = formulas[rank]
            stage.append(decode_panel(
                model, pack.vocab, source, pack, qids[active], formula_counts(row.tolist()),
                [scans[i] for i in active], [0.0], width, width, q_batch, out, label, workspace,
                an_store=bank, an_list=[analogs[i] for i in active], seed=rank * 10007, grouped_cross=True,
            ))
            path = out / f"{label}_w0p00.npz"
            columns = np.flatnonzero(routes == rank)
            cell = np.ix_(active, columns)
            with np.load(path, allow_pickle=False) as tape:
                ids[cell], done[cell] = tape["ids"], tape["done"]
            prompts[cell] = row[:, None]
            path.unlink()
    finally:
        for key, instance in workspace.items():
            if isinstance(key, tuple) and key[0] == "gws":
                instance.close()
    return dict(qids=qids, ids=ids, done=done, formula=prompts), {
        "queries": len(queries), "wall_mean_ms": 1000 * (time.perf_counter() - before) / len(queries),
        "stage_times_s": stage,
    }


V5_DECODE_FORMAT = "casmi-specworld-gen-ar-v5-decode-v1"
V5_DECODE_STAMP = "v5-decode.json"


@torch.inference_mode()
def decode(args, out, scope):
    stamp, ledger, locked = read_run(args.dev_run, DEV_STAMP, "locked_draws")
    if locked["config"]["format"] != DEV_FORMAT or tuple(locked["config"]["arms"]) != ARMS:
        raise ValueError("V5 serving profile requires a completed locked development ladder")
    gpu = torch.cuda.get_device_name()
    inputs = {"ar_locked_receipt": stamp, "ar_locked_tape": ledger, "checkpoint": CHECKPOINT,
              "w1_db_teacher": w1.DEFAULT_TEACHER_CKPT, "w1_stage2_frontier": w1.DEFAULT_FR_W1, "w1_router": ROUTING}
    model, _, device = _cuda(CHECKPOINT.parent)
    dtype = inference_autocast_dtype(device, fp32=False)
    if dtype is not None:
        w1._cast_decoder_bf16(model, dtype)
    bank, pack = AnalogStore(ANALOG), WriterPack(PACK)
    reports, outputs = {}, {}
    for name in PANELS:
        queries, _, _, bound = blind_panel(name)
        inputs |= {f"{name}_{role}": path for role, path in bound.items()}
        checkpoint = json.loads(check_unsealed(bound["sft_bindings"]).read_text())["inputs"]["checkpoint"]
        signed(check_unsealed(CHECKPOINT), checkpoint)
        reports[name] = {}
        prompt = _w1_prompt(pack, queries, bound) if name == "w1" else None
        for cap in PREFIXES:
            tape, details = (
                _w1_timing(model, pack, bank, prompt, cap, args.batch_size) if name == "w1"
                else _np_timing(model, pack, bank, name, queries, bound, cap, args.batch_size, out)
            )
            reports[name][str(cap)] = details
            path = out / f"{name}-{cap}.npz"
            np.savez(path, **tape)
            outputs[path.name] = receipt.file_digest(path)
            print(json.dumps({name: {str(cap): details}}), flush=True)
    proof = receipt.receipt(inputs, {"format": V5_DECODE_FORMAT, "draws": PREFIXES, "batch_size": args.batch_size})
    proof.update(gpu=gpu, details=reports, outputs=outputs, peak_vram_bytes=torch.cuda.max_memory_reserved(),
                 scope=scope.report())
    receipt.write(out / V5_DECODE_STAMP, proof)


def certify(args, out, scope):
    root = check_unsealed(args.gpu_run)
    stamp = check_unsealed(root / V5_DECODE_STAMP)
    timing = json.loads(stamp.read_text())
    if timing["config"]["format"] != V5_DECODE_FORMAT or tuple(timing["config"]["draws"]) != PREFIXES:
        raise ValueError("expected a complete fixed-budget V5 neural receipt")
    vocab = WriterPack(PACK).vocab
    details, ledgers = timing["details"], []
    for name, size in PANELS.items():
        for cap in PREFIXES:
            path = check_unsealed(root / f"{name}-{cap}.npz")
            signed(path, timing["outputs"][path.name])
            with np.load(path, allow_pickle=False) as tape:
                qids, ids, done, formulas = (tape[field] for field in ("qids", "ids", "done", "formula"))
            if (qids.shape != (size,) or len(np.unique(qids)) != size or ids.shape[:2] != (size, cap)
                    or done.shape != ids.shape[:2] or formulas.shape != done.shape):
                raise ValueError("V5 raw fixed-budget tape lacks the complete query and draw roster")
            before = time.perf_counter()
            keys = _exact_keys(vocab, ids, done, formulas)
            chemistry = 1000 * (time.perf_counter() - before) / size
            phase = details[name][str(cap)]
            phase["chemistry_wall_mean_ms"] = chemistry
            phase["full_wall_mean_ms"] = phase["wall_mean_ms"] + chemistry
            ledgers.append(pl.DataFrame({
                "split": name, "budget": cap, "qid": qids, "keys": keys.tolist(),
            }))
            print(json.dumps({name: {str(cap): phase["full_wall_mean_ms"]}}), flush=True)
    timed_keys = out / "v5-timing-keys.parquet"
    pl.concat(ledgers).write_parquet(timed_keys)
    proof = receipt.receipt({"v5_decode_receipt": stamp}, {
        "format": V5_TIMING_FORMAT, "draws": PREFIXES, "batch_size": timing["config"]["batch_size"],
        "timing_scope": "same-roster sum of acquisition setup, GPU decode, and CPU chemistry",
    })
    proof["inputs"].update(timing["inputs"])
    proof.update(
        gpu=timing["gpu"], details=details, outputs={"timed_keys": receipt.file_digest(timed_keys)},
        peak_vram_bytes=timing["peak_vram_bytes"], gpu_scope=timing["scope"], scope=scope.report(),
        full_query_mean_ms={name: {k: phase["full_wall_mean_ms"] for k, phase in panel.items()}
                            for name, panel in details.items()},
    )
    receipt.write(out / "v5-timing.json", proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--dev-run", type=Path, help="decode fixed budgets after locked development")
    stage.add_argument("--gpu-run", type=Path, help="certify a digest-bound decode on admitted CPU workers")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if "MLQ_JOB_ID" not in os.environ or args.batch_size <= 0:
        parser.error("fixed-budget V5 timing requires mlq and positive batch width")
    if args.dev_run is not None:
        use_expandable_segments()
        if not torch.cuda.is_available():
            parser.error("V5 decode requires an admitted CUDA device")
        use_blocking_sync()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir()
        stage = decode if args.dev_run is not None else certify
        stage(args, result, scope)
        result.rename(out)


if __name__ == "__main__":
    main()
