"""Qualify resident collation against full-size native guarded forward batches."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import tempfile
from time import perf_counter

import numpy as np
import torch

from casmi import receipt, usage
from casmi.cuda_graph import GraphedForward, StaticBatch, use_expandable_segments
from casmi.forward import train as native
from casmi.forward.data import BatchShape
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


def prepare(fit_dir: Path, output: Path) -> None:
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
        prepared = []
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(output)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
            stage = Path(tmp)
            for name, sampler, indices in (("fit", train_sampler, (0, 31)), ("selection", val_sampler, (0, -1))):
                schedule = sampler.batches()
                for i in indices:
                    items = [(native.MoleculeSource(store, m), ids) for m, ids in schedule[i]]
                    for part, (members, batch) in enumerate(native.collate_fitting(collator, items)):
                        path = stage / f"{name}-{i % len(schedule):04d}-{part}.pt"
                        torch.save(batch, path)
                        prepared.append({"file": path.name, "digest": receipt.file_digest(path),
                                         "items": [(source.index, ids) for source, ids in members]})
            receipt.write(stage / "manifest.json", {"fit": receipt.file_digest(fit_dir / "manifest.json"),
                         "shape": asdict(shape), "batches": prepared, "scope": scope.report(),
                         "recipe": fit.manifest["recipe"], "n_adducts": len(spectra.adducts),
                         "epoch_batches": epoch_batches, "spectra_per_batch": spectra_per_batch})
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


def profile(a) -> None:
    use_expandable_segments()
    device = torch.device("cuda")
    manifest = json.loads((a.reference / "manifest.json").read_text())
    fit_id = receipt.file_digest(a.fit / "manifest.json")
    if fit_id != manifest["fit"]:
        raise ValueError("native reference is for a different fit")
    shape = BatchShape(**manifest["shape"])
    inputs = ResidentInputs.open(a.resident, a.fit)
    with usage.Scope(whole=True) as scope:
        start = perf_counter()
        collator = ResidentCollator(inputs.store, inputs.spectra, shape, device)
        torch.cuda.synchronize()
        result = {"fit": fit_id, "resident": receipt.file_digest(a.resident / "manifest.json"),
                  "content_seal": receipt.file_digest(a.resident / "content-seal.json"),
                  "reference": receipt.file_digest(a.reference / "manifest.json"), "trainer": trainer_source(),
                  "resident_code": resident_source(), "resident_bytes": torch.cuda.memory_allocated(),
                  "upload_s": perf_counter() - start, "batches": []}
        compiled = torch.compile(collator.expand, fullgraph=True, dynamic=False)
        checks = []
        for row in manifest["batches"]:
            path = a.reference / row["file"]
            if receipt.file_digest(path) != row["digest"]:
                raise ValueError("native reference batch changed")
            items = [(int(owner), ResidentLoader._rows(inputs.scans, ids).tolist()) for owner, (_, ids) in
                     zip(ResidentLoader._rows(inputs.owners, [i for i, _ in row["items"]]), row["items"], strict=True)]
            plan, n = collator.descriptor(items)
            fields, status = compiled(torch.from_numpy(plan).to(device))
            buf = collator.flatten(fields)
            expected = torch.load(path, weights_only=True, mmap=True)
            found = parity(expected["buf"].to(device), buf, shape)
            report = {"file": row["file"], "edges_and_hits_overflow": status.tolist(), "different_fields": found,
                      "spectra_match": n == expected["n_spectra"]}
            result["batches"].append(report)
            receipt.write(a.output, result | {"scope": scope.report()})
            if any(report["edges_and_hits_overflow"]) or found or not report["spectra_match"]:
                raise ValueError(f"resident collation differs from {path.name}: {report}")
            checks.append(items)

        cfg = native.TrainConfig()
        apply_overrides(cfg, manifest["recipe"])
        cfg.model.n_adducts = manifest["n_adducts"]
        initial = torch.load(a.initial, weights_only=False, mmap=True, map_location="cpu")
        if initial["step"] != 0 or initial["batches"] != 0:
            raise ValueError("the timed update needs the preserved initial checkpoint")
        fit = PreparedFit.open(a.fit)
        old_binding, new_binding = (dict(value) for value in (initial["split_binding"], fit.binding))
        for binding in (old_binding, new_binding):
            binding.pop("trainer_source")
        if old_binding != new_binding or initial["shape"] != manifest["shape"]:
            raise ValueError("initial checkpoint is from a different native input recipe")
        model = native.build_model(cfg).to(device)
        model.load_state_dict(initial["model"])
        optim = native.make_optimizers(model, list(native.hidden_matrices(model)), cfg)
        for opt, state in zip(optim, initial["opt"], strict=True):
            opt.load_state_dict(state)
        native.device_lrs(optim)
        ema = native.EMA(list(model.parameters()), native.ema_decay(cfg, manifest["epoch_batches"]))
        ema.load_state_dict(initial["ema"])
        fwd = native.compile_static(model, cfg.compile_mode)
        static = StaticBatch(shape, device)
        step = TrainStep(model, fwd, optim, ema, static, manifest["spectra_per_batch"])
        evaluation = GraphedForward(model, fwd, static, torch.bfloat16, pool=step.graph_pool)
        timings = []
        for i in range(20):
            start = perf_counter()
            a0, a1, a2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            plan, _ = collator.descriptor(checks[i % len(checks)])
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
        plan, _ = collator.descriptor(checks[-1])
        fields, _ = compiled(torch.from_numpy(plan).to(device))
        buf = collator.flatten(fields)
        for _ in range(4):
            evaluation(buf)
        torch.cuda.synchronize()
        result.update(passed=True, collation_ms=statistics.median(x[0] for x in timings),
                      update_ms=statistics.median(x[1] for x in timings),
                      full_step_ms=1000 * statistics.median(x[2] for x in timings),
                      gpu_peak_allocated=torch.cuda.max_memory_allocated(), gpu_peak_reserved=torch.cuda.max_memory_reserved(),
                      gpu_total=torch.cuda.get_device_properties(device).total_memory, initial=receipt.file_digest(a.initial))
    receipt.write(a.output, result | {"scope": scope.report()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "profile"))
    for name in ("fit", "reference", "resident", "initial", "output"):
        parser.add_argument(f"--{name}", type=Path, required=name in ("fit", "reference"))
    a = parser.parse_args()
    torch.set_num_threads(1)
    if a.phase == "prepare":
        prepare(a.fit, a.reference)
    else:
        if any(getattr(a, name) is None for name in ("resident", "initial", "output")):
            parser.error("profile requires --resident, --initial and --output")
        profile(a)


if __name__ == "__main__":
    main()
