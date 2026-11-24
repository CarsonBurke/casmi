"""Qualify resident collation against full-size native guarded forward batches."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from math import ceil
from pathlib import Path
import statistics
import tempfile
from time import perf_counter

import numpy as np
from numba import njit
import torch

from casmi import receipt, usage
from casmi.cuda_graph import GraphedForward, StaticBatch, use_expandable_segments
from casmi.e2s.gpumatch import SCALE, _search, columns, expand
from casmi.forward import train as native
from casmi.forward.data import ELECTRON, MATCH_ABS, MATCH_PPM, M_H, M_H2O, BatchShape
from casmi.forward.graph import TrainStep
from casmi.forward.refit import PreparedFit, apply_overrides, resident_source, trainer_source
from casmi.forward.resident import ResidentCollator, ResidentLoader
from casmi.forward.resident_data import ResidentInputs


def source(fit_dir: Path):
    fit = PreparedFit.open(fit_dir)
    fit.require_whole_source()
    spectra = native.SpectrumStore(fit.data / "corpus/spectra_store")
    store = native.MolStore(fit.data / "molstore/corpus")
    cfg = native.TrainConfig()
    apply_overrides(cfg, fit.manifest["recipe"])
    cfg.model.n_adducts = len(spectra.adducts)
    return fit, spectra, store, cfg


@njit(cache=True)
def _sorted_mass(values, offsets):
    result = np.empty_like(values)
    for first, end in zip(offsets[:-1], offsets[1:]):
        result[first:end] = np.sort(values[first:end])
    return result


@njit(cache=True)
def _raw_windows(owners, acquisitions, mass, formula_off, mz, peak_off, charge, carrier, shifts, losses, kinds):
    """Count the widened GPU window before ion-validity filtering, using monotone mass merges."""
    total = widest = wide = tail = 0
    for instance, (owner, scan) in enumerate(zip(owners, acquisitions)):
        first, end = formula_off[owner], formula_off[owner + 1]
        begin, stop = peak_off[scan], peak_off[scan + 1]
        if end == first or stop == begin:
            continue
        if mass[end - 1] >= SCALE / 2 or mz[stop - 1] >= SCALE / 2:
            raise ValueError("the spectrum stride no longer isolates each neutral-mass window")
        anchor = instance * SCALE
        for shift, loss, kind in zip(shifts, losses, kinds):
            value = carrier[scan]
            delta = np.sign(charge[scan]) * M_H if kind == 0 else (0.0 if np.isnan(value) else value)
            offset = shift * M_H - loss * M_H2O + delta - charge[scan] * ELECTRON
            left = right = first
            for i in range(begin, stop):
                peak = mz[i]
                if i > begin and peak < mz[i - 1]:
                    raise ValueError("resident acquisition peaks must retain ascending m/z")
                base = (anchor + peak) - offset
                spread = max(MATCH_PPM * 1e-6 * peak, MATCH_ABS) + 1e-6
                while left < end and anchor + mass[left] < base - spread:
                    left += 1
                while right < end and anchor + mass[right] <= base + spread:
                    right += 1
                width = right - left
                total += width
                widest = max(widest, width)
                if width > 4:
                    wide += 1
                    tail += width - 4
    return total, widest, wide, tail


def _io(scope):
    path = scope.path / "io.stat" if scope.path is not None else None
    return path.read_text().splitlines() if path is not None and path.is_file() else []


def census(a) -> None:
    with usage.Scope(whole=True) as scope:
        fit, spectra, store, cfg = source(a.fit)
        train, val = fit.rows(spectra)
        lengths = np.diff(spectra.peak_off)
        train_sampler = native.MoleculeBatchSampler(native.group_by_mol(train, spectra.mol_id), store, lengths, cfg, cfg.seed)
        val_sampler = native.MoleculeBatchSampler(native.group_by_mol(val, spectra.mol_id), store, lengths, cfg, 0,
                                                   shuffle=False, all_spectra=True)
        shape = native.fit_shape(train_sampler, cfg)
        train_sampler.limits = val_sampler.limits = shape.limits()
        inputs = ResidentInputs.open(a.resident, a.fit)
        packed = inputs.spectra
        offsets = inputs.store.formula_off
        mass = _sorted_mass(inputs.store.formula_mass, offsets)
        shifts, losses, kinds = (value.numpy() for value in columns("cpu"))
        result = []
        epochs = sorted({0, min(1, ceil(cfg.epochs) - 1), ceil(cfg.epochs) - 1})
        for split, sampler, chosen in (("fit", train_sampler, epochs), ("selection", val_sampler, [0])):
            for epoch in chosen:
                sampler.epoch = epoch
                for index, items in enumerate(sampler.batches()):
                    owners = ResidentLoader._rows(inputs.owners, [owner for owner, _ in items])
                    scans = ResidentLoader._rows(inputs.scans, [s for _, ids in items for s in ids])
                    owners = np.repeat(owners, [len(ids) for _, ids in items])
                    raw, width, wide, tail = _raw_windows(owners, scans, mass, offsets, packed.mz, packed.off,
                                                         packed.charge, packed.carrier_mass, shifts, losses, kinds)
                    result.append({"split": split, "epoch": epoch, "index": index,
                                   "raw": raw, "width": width, "wide": wide, "tail": tail})
        receipt.write(a.output, {"fit": receipt.file_digest(a.fit / "manifest.json"),
                      "resident": receipt.file_digest(a.resident / "manifest.json"), "shape": asdict(shape),
                      "windows": result, "scope": scope.report(), "io": _io(scope)})


def prepare(fit_dir: Path, output: Path, window_census: Path | None, replay_steps: int | None) -> None:
    with usage.Scope(whole=True) as scope:
        fit, spectra, store, cfg = source(fit_dir)
        train, val = fit.rows(spectra)
        lengths = np.diff(spectra.peak_off)
        groups = (native.group_by_mol(rows, spectra.mol_id) for rows in (train, val))
        train_sampler = native.MoleculeBatchSampler(next(groups), store, lengths, cfg, cfg.seed)
        val_sampler = native.MoleculeBatchSampler(next(groups), store, lengths, cfg, 0, shuffle=False, all_spectra=True)
        shape = native.fit_shape(train_sampler, cfg)
        train_sampler.limits = val_sampler.limits = shape.limits()
        collator = native.make_collator(spectra, shape, cfg)
        schedule = train_sampler.batches()
        epoch_batches = len(schedule)
        spectra_per_batch = sum(len(ids) for members in schedule for _, ids in members) / epoch_batches
        fit_id = receipt.file_digest(fit_dir / "manifest.json")
        chosen = {("fit", 0, 0), ("fit", 0, min(31, epoch_batches - 1)),
                  ("selection", 0, 0), ("selection", 0, len(val_sampler.batches()) - 1)}
        bounds = {}
        rows = []
        if window_census is not None:
            counted = json.loads(window_census.read_text())
            if counted["fit"] != fit_id or counted["shape"] != asdict(shape):
                raise ValueError("the raw-window census uses a different fit or placement")
            rows = counted["windows"]
            wide = [r for r in rows if r["wide"] and r["split"] == "fit"]
            if not wide:
                raise ValueError("admission requires measured wide-window training cases")
            widest = max(wide, key=lambda r: (r["width"], r["tail"]))
            other = [r for r in wide if r["epoch"] != widest["epoch"]]
            extreme = [max(rows, key=lambda r: r["raw"]), widest,
                       max(other, key=lambda r: (r["tail"], r["raw"]))]
            chosen.update((r["split"], r["epoch"], r["index"]) for r in extreme)
            raw_max = extreme[0]["raw"]
            capacity = (max(raw_max + 65_536, raw_max * 5 // 4) + 65_535) // 65_536 * 65_536
            bounds = {"census": receipt.file_digest(window_census), "resident": counted["resident"],
                      "raw_max": raw_max, "window_capacity": capacity, "extreme": extreme}
        prepared, measured = [], []
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(output)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
            stage = Path(tmp)
            def native_batch(name, epoch, index, save):
                sampler = train_sampler if name == "fit" else val_sampler
                sampler.epoch = epoch
                items = [(native.MoleculeSource(store, m), ids) for m, ids in sampler.batches()[index]]
                before, start = _io(scope), perf_counter()
                matched = native.collate_fitting(collator, items)
                measured.append({"split": name, "epoch": epoch, "index": index, "parts": len(matched),
                                 "wall_s": perf_counter() - start, "before": before, "after": _io(scope)})
                if save:
                    for part, (members, batch) in enumerate(matched):
                        path = stage / f"{name}-{epoch:02d}-{index:04d}-{part}.pt"
                        torch.save(batch, path)
                        prepared.append({"file": path.name, "digest": receipt.file_digest(path),
                                         "items": [(source.index, ids) for source, ids in members]})

            def capture(row):
                key = (row["split"], row["epoch"], row["index"])
                native_batch(*key, key in chosen)
                chosen.discard(key)

            if replay_steps is not None:
                if not rows or replay_steps < 1:
                    raise ValueError("I/O replay requires the measured windows and a positive fit prefix")
                selection = [r for r in rows if r["split"] == "selection" and r["wide"]]
                fit_wide = [r for r in rows if r["split"] == "fit" and r["wide"] and
                            r["epoch"] * epoch_batches + r["index"] < replay_steps]
                cadence = round(cfg.eval_every_epochs * epoch_batches)
                attempts = sorted([(r["epoch"] * epoch_batches + r["index"], r) for r in fit_wide] +
                                  [(step - 0.5, r) for step in range(cadence, replay_steps + 1, cadence)
                                   for r in selection for _ in range(2)], key=lambda item: item[0])
                for _, row in attempts:
                    capture(row)
                receipt.write(stage / "native-io-replay.json", {"steps": replay_steps, "fit_wide": len(fit_wide),
                              "selection_wide_per_pass": len(selection), "calls": measured, "scope": scope.report()})
            for name, epoch, index in sorted(chosen):
                native_batch(name, epoch, index, True)
            receipt.write(stage / "manifest.json", {"fit": fit_id, "shape": asdict(shape), "batches": prepared,
                         "scope": scope.report(), "recipe": fit.manifest["recipe"], "n_adducts": len(spectra.adducts),
                         "epoch_batches": epoch_batches, "spectra_per_batch": spectra_per_batch,
                         "preparation_io": measured, **bounds})
            stage.rename(output)


def parity(reference: torch.Tensor, actual: torch.Tensor, shape: BatchShape) -> dict:
    differences = {}
    for name, expected in shape.views(reference).items():
        got = shape.views(actual)[name]
        passed = (torch.allclose(got, expected, rtol=0, atol=1e-7, equal_nan=True)
                  if expected.is_floating_point() else torch.equal(got, expected))
        if not passed:
            differences[name] = int((~torch.isclose(got, expected, rtol=0, atol=1e-7, equal_nan=True)).sum())
    return differences


def raw_witness(collator: ResidentCollator, descriptor: torch.Tensor) -> dict:
    batch, matching = expand(collator.compact(descriptor), collator.shape, native_order=True)
    _, _, lo, hi, _, _, real = _search(batch | matching, MATCH_PPM, MATCH_ABS)
    widths = torch.where(real[None, :], hi - lo, 0)
    total, width, wide = torch.stack((widths.sum(), widths.max(), (widths > 4).sum())).tolist()
    return {"raw": total, "width": width, "old_overflow_windows": wide}


def profile(a) -> None:
    use_expandable_segments()
    device = torch.device("cuda")
    manifest = json.loads((a.reference / "manifest.json").read_text())
    fit_id = receipt.file_digest(a.fit / "manifest.json")
    if fit_id != manifest["fit"]:
        raise ValueError("native reference is for a different fit")
    shape = BatchShape(**manifest["shape"])
    resident_id = receipt.file_digest(a.resident / "manifest.json")
    if manifest.get("resident") != resident_id or manifest["window_capacity"] <= manifest["raw_max"]:
        raise ValueError("the native references lack a matching raw-window capacity census")
    inputs = ResidentInputs.open(a.resident, a.fit)
    with usage.Scope(whole=True) as scope:
        before, start = _io(scope), perf_counter()
        collator = ResidentCollator(inputs.store, inputs.spectra, shape, device,
                                    window_capacity=manifest["window_capacity"])
        torch.cuda.synchronize()
        result = {"fit": fit_id, "resident": resident_id, "window_capacity": manifest["window_capacity"],
                  "content_seal": receipt.file_digest(a.resident / "content-seal.json"),
                  "reference": receipt.file_digest(a.reference / "manifest.json"), "trainer": trainer_source(),
                  "resident_code": resident_source(), "resident_bytes": torch.cuda.memory_allocated(),
                  "upload_s": perf_counter() - start, "upload_io": {"before": before, "after": _io(scope)}, "batches": []}
        compiled = torch.compile(collator.expand, fullgraph=True, dynamic=False)
        fit_checks, selection_checks = [], []
        overflow = manifest["extreme"][1]
        witness_prefix = f"fit-{overflow['epoch']:02d}-{overflow['index']:04d}-"
        for row in manifest["batches"]:
            path = a.reference / row["file"]
            if receipt.file_digest(path) != row["digest"]:
                raise ValueError("native reference batch changed")
            items = [(int(owner), ResidentLoader._rows(inputs.scans, ids).tolist()) for owner, (_, ids) in
                     zip(ResidentLoader._rows(inputs.owners, [i for i, _ in row["items"]]), row["items"], strict=True)]
            plan, n = collator.descriptor(items)
            descriptor = torch.from_numpy(plan).to(device)
            fields, status = compiled(descriptor)
            buf = collator.flatten(fields)
            expected = torch.load(path, weights_only=True, mmap=True)
            found = parity(expected["buf"].to(device), buf, shape)
            report = {"file": row["file"], "edges_and_hits_overflow": status.tolist(), "different_fields": found,
                      "spectra_match": n == expected["n_spectra"]}
            if row["file"].startswith(witness_prefix):
                report["raw_witness"] = raw_witness(collator, descriptor)
            result["batches"].append(report)
            receipt.write(a.output, result | {"scope": scope.report()})
            if any(report["edges_and_hits_overflow"]) or found or not report["spectra_match"]:
                raise ValueError(f"resident collation differs from {path.name}: {report}")
            (fit_checks if row["file"].startswith("fit-") else selection_checks).append(items)
        if not any(row.get("raw_witness", {}).get("old_overflow_windows", 0) for row in result["batches"]):
            raise ValueError("the device proof did not exercise the former wide-window failure")

        cfg = native.TrainConfig()
        apply_overrides(cfg, manifest["recipe"])
        cfg.model.n_adducts = manifest["n_adducts"]
        fit = PreparedFit.open(a.fit)
        torch.manual_seed(cfg.seed)
        model = native.build_model(cfg).to(device)
        optim = native.make_optimizers(model, list(native.hidden_matrices(model)), cfg)
        ema = native.EMA(list(model.parameters()), native.ema_decay(cfg, manifest["epoch_batches"]))
        initial_binding = {"fresh_seed": cfg.seed}
        if a.initial is not None:
            initial = torch.load(a.initial, weights_only=False, mmap=True, map_location="cpu")
            if initial["step"] != 0 and initial.get("status") != "paused":
                raise ValueError("the timed update needs a preserved paused checkpoint")
            old_binding, new_binding = (dict(value) for value in (initial["split_binding"], fit.binding))
            for binding in (old_binding, new_binding):
                binding.pop("trainer_source")
                for name in [name for name in binding if name.startswith("resident_")]:
                    del binding[name]
            if old_binding != new_binding or initial["shape"] != manifest["shape"]:
                raise ValueError("initial checkpoint is from a different native input recipe")
            model.load_state_dict(initial["model"])
            for opt, state in zip(optim, initial["opt"], strict=True):
                opt.load_state_dict(state)
            native.device_lrs(optim)
            ema.load_state_dict(initial["ema"])
            initial_binding = receipt.file_digest(a.initial)
        fwd = native.compile_static(model, cfg.compile_mode)
        static = StaticBatch(shape, device)
        step = TrainStep(model, fwd, optim, ema, static, manifest["spectra_per_batch"])
        evaluation = GraphedForward(model, fwd, static, torch.bfloat16, pool=step.graph_pool)
        timings = []
        for i in range(20):
            start = perf_counter()
            a0, a1, a2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            plan, _ = collator.descriptor(fit_checks[i % len(fit_checks)])
            a0.record()
            fields, status = compiled(torch.from_numpy(plan).to(device))
            if any(status.tolist()):
                raise RuntimeError("resident overflow during measured updates")
            buf = collator.flatten(fields)
            a1.record()
            step(buf)
            a2.record()
            a2.synchronize()
            if i >= 5:
                timings.append((a0.elapsed_time(a1), a1.elapsed_time(a2), perf_counter() - start))
        plan, _ = collator.descriptor(selection_checks[-1])
        fields, _ = compiled(torch.from_numpy(plan).to(device))
        buf = collator.flatten(fields)
        for _ in range(4):
            evaluation(buf)
        torch.cuda.synchronize()
        result.update(passed=True, collation_ms=statistics.median(x[0] for x in timings),
                      update_ms=statistics.median(x[1] for x in timings),
                      full_step_ms=1000 * statistics.median(x[2] for x in timings),
                      gpu_peak_allocated=torch.cuda.max_memory_allocated(), gpu_peak_reserved=torch.cuda.max_memory_reserved(),
                      gpu_total=torch.cuda.get_device_properties(device).total_memory, initial=initial_binding)
    receipt.write(a.output, result | {"scope": scope.report(), "io": _io(scope)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "profile", "census"))
    for name in ("fit", "reference", "resident", "initial", "output"):
        parser.add_argument(f"--{name}", type=Path, required=name == "fit")
    parser.add_argument("--window-census", type=Path)
    parser.add_argument("--replay-steps", type=int, help="meter native fallback I/O over this fit prefix")
    a = parser.parse_args()
    torch.set_num_threads(1)
    if a.phase == "prepare":
        if a.reference is None:
            parser.error("prepare requires --reference")
        prepare(a.fit, a.reference, a.window_census, a.replay_steps)
    elif a.phase == "census":
        if a.resident is None or a.output is None:
            parser.error("census requires --resident and --output")
        census(a)
    else:
        if any(getattr(a, name) is None for name in ("reference", "resident", "output")):
            parser.error("profile requires --reference, --resident and --output")
        profile(a)


if __name__ == "__main__":
    main()
