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
from casmi.aligned.pack import Candidates, WriterPack
from casmi.aligned.score import _cuda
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
from scripts.specworld.evaluate_generator import LEDGER
from scripts.specworld.evaluate_generator_ar import (
    BLIND_FORMAT,
    BLIND_STAMP,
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


def _w1_timing(model, pack, bank, queries, bound, draws, q_batch):
    """Decode only the frozen eight routes, skipping unused oracle and top-one work."""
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

    ids, _, complete, details = w1._decode_slices(
        model, pack.vocab, pack, qids, scans, bank, analogs,
        [formula_counts(row.tolist()) for row in formula],
        [spec[2] for spec in w1.SLICE_SPEC], prompt, seed_bank, native,
        draws // len(called), q_batch, f"w1-v5-{draws}", slice_indices=w1.TOP3_SLICES,
    )
    width = draws // len(called)
    order = round_robin(range(len(called)), width, draws)
    slots = np.asarray(w1.TOP3_SLICES)[order // width]
    keys = _exact_keys(pack.vocab, ids[:, order], complete[:, order], formula[slots].T)
    return keys, {
        "queries": len(queries), "wall_mean_ms": 1000 * (time.perf_counter() - before) / len(queries),
        "stage_times_s": details,
    }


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
    active = np.asarray([i for i, (q, spectrum) in enumerate(zip(queries, scans, strict=True)) if q.formulas and len(spectrum)])
    with np.load(check_unsealed(bound["sft_draws"]), allow_pickle=False) as archive:
        where = {int(q): i for i, q in enumerate(archive["qids"])}
        formulas = archive["formulas"][:, [where[q] for q in qids[active]]]
        routes = archive["routes"][:draws]
        allocation = np.bincount(routes, minlength=len(formulas))

    stage, workspace = [], {}
    keys = np.full((len(qids), draws), "", dtype="U14")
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
            with np.load(path, allow_pickle=False) as tape:
                ids, done = tape["ids"], tape["done"]
            columns = np.flatnonzero(routes == rank)
            keys[np.ix_(active, columns)] = _exact_keys(
                pack.vocab, ids, done, np.broadcast_to(row[:, None], done.shape),
            )
            path.unlink()
    finally:
        for key, instance in workspace.items():
            if isinstance(key, tuple) and key[0] == "gws":
                instance.close()
    return keys, {"queries": len(queries), "wall_mean_ms": 1000 * (time.perf_counter() - before) / len(queries),
                  "stage_times_s": stage}


@torch.inference_mode()
def run(args, out, scope):
    stamp, _, blind = read_run(args.blind_run, BLIND_STAMP, "blind_draws")
    if blind["config"]["format"] != BLIND_FORMAT:
        raise ValueError("V5 serving profile requires the AR blind run following locked development")
    gpu = torch.cuda.get_device_name()
    if gpu != blind["gpu"]:
        raise ValueError("V5 timing requires the same GPU model as the AR blind run")
    inputs = {"ar_blind_receipt": stamp, "ar_blind_tape": stamp.with_name(LEDGER), "checkpoint": CHECKPOINT,
              "w1_db_teacher": w1.DEFAULT_TEACHER_CKPT, "w1_stage2_frontier": w1.DEFAULT_FR_W1, "w1_router": ROUTING}
    model, _, device = _cuda(CHECKPOINT.parent)
    dtype = inference_autocast_dtype(device, fp32=False)
    if dtype is not None:
        w1._cast_decoder_bf16(model, dtype)
    bank, pack = AnalogStore(ANALOG), WriterPack(PACK)
    reports = {}
    ledgers = []
    for name in PANELS:
        queries, _, _, bound = blind_panel(name)
        inputs |= {f"{name}_{role}": path for role, path in bound.items()}
        checkpoint = json.loads(check_unsealed(bound["sft_bindings"]).read_text())["inputs"]["checkpoint"]
        signed(check_unsealed(CHECKPOINT), checkpoint)
        reports[name] = {}
        for cap in PREFIXES:
            keys, reports[name][str(cap)] = (
                _w1_timing(model, pack, bank, queries, bound, cap, args.batch_size) if name == "w1"
                else _np_timing(model, pack, bank, name, queries, bound, cap, args.batch_size, out)
            )
            ledgers.append(pl.DataFrame({
                "split": name, "budget": cap, "qid": [q.qid for q in queries], "keys": keys.tolist(),
            }))
            print(json.dumps({name: {str(cap): reports[name][str(cap)]}}), flush=True)
    timed_keys = out / "v5-timing-keys.parquet"
    pl.concat(ledgers).write_parquet(timed_keys)
    proof = receipt.receipt(inputs, {"format": V5_TIMING_FORMAT, "draws": PREFIXES, "batch_size": args.batch_size,
                                     "timing_scope": "panel wall, including acquisition prep, generation, and chemistry"})
    proof.update(
        gpu=gpu, details=reports, outputs={"timed_keys": receipt.file_digest(timed_keys)}, peak_vram_bytes=torch.cuda.max_memory_reserved(), scope=scope.report(),
        full_query_mean_ms={name: {k: item["wall_mean_ms"] for k, item in panel.items()}
                            for name, panel in reports.items()},
    )
    receipt.write(out / "v5-timing.json", proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    use_expandable_segments()
    if "MLQ_JOB_ID" not in os.environ or not torch.cuda.is_available() or args.batch_size <= 0:
        parser.error("fixed-budget V5 timing requires an admitted GPU job and positive batch width")
    use_blocking_sync()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir()
        run(args, result, scope)
        result.rename(out)


if __name__ == "__main__":
    main()
