"""Fit a small fixed-point head and read the signed synthetic copy gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import copy
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from rdkit import rdBase

from casmi import receipt, usage
from casmi.aligned.specrefine.eval import paired_difference
from casmi.checkpoint import save_atomic, to_cpu
from casmi.compile_cache import grant
from casmi.forward.refit import signed
from casmi.specworld import discrete_projection, fixed_point_bridge
from casmi.specworld.contracts import SpecAnalogBatch
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import training_device
from scripts.neuralms.train import batches_with_prefetch
from scripts.specworld import evaluate_seeded_bridge as prior
from scripts.specworld import seeded_bridge_data as seeds
from scripts.specworld.evaluate_discrete_scaffolds import _read_locked
from scripts.specworld.evaluate_latent_flow import _bind_roles
from scripts.specworld.train_seeded_bridge import (
    _CONDITION_FIELDS,
    CASE_NAMES,
    _model_arrays,
    _upload,
    open_evaluation,
)

FORMAT = "casmi-specworld-fixed-point-head-v1"
SEED = 29643
FIT_OWNERS = 8192
SELECTION_OWNERS = 967
PASSES = 3
IDENTITY_FRACTION = .40
RETENTION = .98
LR = .001
CACHE_LIMIT = int(1.35 * 2**30)
PREVIOUS = Path("data/tmp/specworld_gen_v4_c3_seeded_20261128/locked-read")
PREVIOUS_REPORT = "760a434f9522cf6509d1e0e8d31619ecbfda630c0364aeef981c90e19fda25f7"
_CATEGORY_CHARGE = np.eye(5, dtype=np.float32)
_CATEGORY_BOND = np.eye(4, dtype=np.float32)


class Cached(NamedTuple):
    features: tuple[torch.Tensor, ...]
    condition: tuple[torch.Tensor, ...]
    bonds: torch.Tensor
    charges: torch.Tensor

    @property
    def size(self):
        return len(self.charges)

    @property
    def nbytes(self):
        return sum(x.nbytes for x in (*self.features, *self.condition, self.bonds, self.charges))

    def to(self, device):
        from casmi.specworld.discrete_generator import BridgeCondition

        atoms, valid, bonds, charges = (p.to(device) for p in self.condition)
        return (tuple(p.to(device) for p in self.features), BridgeCondition(atoms, valid, bonds.long(), charges.long()),
                self.bonds.to(device), self.charges.to(device))


def _open(args):
    device = training_device()
    data, backbone, posterior, bindings = open_evaluation(args)
    recipe = Path(seeds.__file__)
    prior_train = check_unsealed(args.checkpoint.with_name("train.json"))
    signed(recipe, json.loads(prior_train.read_text())["source"]["data_driver"])
    model = fixed_point_bridge.FixedPointBridge(backbone).to(device)
    bindings |= {
        "seed_recipe": receipt.file_digest(recipe), "head_source": receipt.file_digest(Path(fixed_point_bridge.__file__)),
        "head_driver": receipt.file_digest(Path(__file__)),
        "graph_readout": receipt.file_digest(Path(discrete_projection.__file__)),
    }
    return data, model, posterior, bindings, device


def _identity(item, chosen, adduct):
    if not chosen.any():
        return item
    elements = item.elements[chosen]
    bonds, charges, hydrogens = (value[chosen] for value in
                                  (item.target_bonds, item.target_charges, item.target_hydrogens))
    active = elements > 0
    pairs = active[:, :, None] & active[:, None, :] & ~np.eye(elements.shape[1], dtype=bool)
    identity = seeds.CorruptedSeed(elements, bonds, charges, hydrogens, pairs, active,
                                   np.zeros(len(elements), dtype=np.int64), np.zeros(len(elements), dtype=np.int64))
    peak, atom, mass, residual_valid = seeds.seed_residuals(identity, tuple(x[chosen] for x in item.spectra), adduct, {})
    updates = {
        "seed_elements": elements, "seed_bonds": bonds, "seed_charges": charges, "seed_hydrogens": hydrogens,
        "observed_pairs": pairs, "observed_atoms": active, "peak_residual": peak, "seed_atom_residual": atom,
        "seed_missing_mass": mass, "residual_valid": residual_valid, "case": identity.case, "distance": identity.distance,
    }
    result = {}
    for field, values in updates.items():
        destination = getattr(item, field).copy()
        destination[chosen] = values
        result[field] = destination
    return item._replace(**result)


def _spectra(arrays, posterior):
    spectrum = SpecAnalogBatch(**{k.removeprefix("spec_"): v for k, v in arrays.items() if k.startswith("spec_")})
    return posterior(spectrum, arrays["formulas"], with_analog=True)


def _condition(model, arrays, spec, bits):
    extras = {name: arrays.get(name) for name in _CONDITION_FIELDS}
    for name in ("seed_bonds", "seed_charges", "seed_elements", "seed_hydrogens"):
        extras[name] = extras[name].long()
    return model.condition(arrays["elements"].long(), arrays["formulas"], spec=spec, posterior=bits, **extras)


def _cache(model, arrays, spec, bits):
    condition = _condition(model, arrays, spec, bits)
    features = tuple(value.to(dtype=torch.bfloat16, device="cpu") for value in model.features(condition))
    packed = (condition.atoms.to(dtype=torch.bfloat16, device="cpu"), condition.valid.cpu(),
              condition.bonds.to(dtype=torch.uint8, device="cpu"), condition.charges.to(dtype=torch.uint8, device="cpu"))
    return Cached(features, packed, arrays["target_bonds"].cpu(), arrays["target_charges"].cpu())


def _fp(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<i8").tobytes()).hexdigest()


@torch.no_grad()
def _extract(model, posterior, provider, batch_size, device):
    rng = np.random.default_rng(SEED)
    original = provider.flow
    chosen = np.sort(rng.choice(original.fit, FIT_OWNERS, replace=False))
    force_identity = np.zeros(len(original.owners), bool)
    force_identity[rng.choice(chosen, int(FIT_OWNERS * IDENTITY_FRACTION), replace=False)] = True
    subset = copy(provider)
    subset.flow = copy(original)
    subset.flow.fit = chosen

    caches = {"fit": [], "held": [], "identity": []}
    metadata = []
    cases = np.zeros(len(CASE_NAMES), np.int64)
    distances = np.zeros(9, np.int64)
    cache_bytes = 0
    visits = {"fit": [], "selection": []}
    identity_slots = 0
    for role, source in (("fit", subset), ("selection", provider)):
        stream = batches_with_prefetch(source.batches(batch_size, split=role, epoch=0))
        with closing(stream), torch.autocast("cuda", dtype=torch.bfloat16):
            for item in stream:
                visits[role].append(item.indices)
                if role == "fit":
                    extra = force_identity[item.indices] & (item.case < seeds.ANALOG) & (item.case != seeds.IDENTITY)
                    identity_slots += int(extra.sum())
                    item = _identity(item, extra, source.adduct)
                    cases += np.bincount(item.case, minlength=len(cases))
                    distances += np.bincount(item.distance, minlength=len(distances))
                tensors = _upload(_model_arrays(item), device)
                spec, bits = _spectra(tensors, posterior)
                cached = _cache(model, tensors, spec, bits)
                caches["fit" if role == "fit" else "held"].append(cached)
                cache_bytes += cached.nbytes
                if role == "selection":
                    identity = _identity(item, np.ones(len(item.indices), bool), source.adduct)
                    identity_array = {k: a for k, a in _model_arrays(identity).items() if not k.startswith("spec_")}
                    cached_identity = _cache(model, _upload(identity_array, device), spec, bits)
                    caches["identity"].append(cached_identity)
                    cache_bytes += cached_identity.nbytes
                    metadata.append((original.owners[item.indices].copy(), item.elements, item.formulas))
                if cache_bytes > CACHE_LIMIT:
                    raise RuntimeError("fixed-point probe exceeded the registered transient feature-cache ceiling")
    if (not np.array_equal(np.sort(np.concatenate(visits["fit"])), chosen)
            or not np.array_equal(np.sort(np.concatenate(visits["selection"])), np.sort(original.selection))):
        raise ValueError("fixed-point feature tape differs from its signed sampled or selection roster")
    return caches, metadata, {
        "fit_owners_sha256": _fp(original.owners[chosen]),
        "selection_owners_sha256": _fp(original.owners[original.selection]),
        "fit_owners": len(chosen), "selection_owners": len(original.selection),
        "extra_identity_visits": identity_slots,
        "case_visits": dict(zip(CASE_NAMES, cases.tolist(), strict=True)), "distance_visits": distances.tolist(),
        "transient_feature_bytes": cache_bytes,
        "fit_batches": len(caches["fit"]), "held_batches": len(caches["held"]),
    }


def _loss_pass(model, cache, device, optimizer=None):
    model.head.train(optimizer is not None)
    total = torch.zeros((), device=device)
    with torch.set_grad_enabled(optimizer is not None), torch.autocast("cuda", dtype=torch.bfloat16):
        for item in cache:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            value = model.loss(*item.to(device))
            torch._assert_async(value.isfinite(), "nonfinite fixed-point head loss")
            if optimizer is not None:
                value.backward()
                optimizer.step()
            total += value.detach() * item.size
    return float(total) / sum(item.size for item in cache)


def _raw(elements, formula, charge, bonds):
    return discrete_projection.discrete_graph_readout(tuple(elements), tuple(formula), charge, bonds, project=False)


@torch.no_grad()
def _calibrate(model, cache, metadata, keys, device):
    maxima = []
    model.head.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for item in cache:
            features, condition, _, _ = item.to(device)
            charge, bonds = model.change_scores(features, condition)
            maxima.append(torch.maximum(charge.amax(1), bonds.amax((1, 2))).float().cpu().numpy())
    scores = np.concatenate(maxima)
    if len(scores) != SELECTION_OWNERS or not np.isfinite(scores).all():
        raise ValueError("selection identity max-change scores must be finite and complete")
    bound = np.sort(scores)[math.ceil(RETENTION * len(scores)) - 1]
    threshold = float(np.nextafter(bound, np.float32(np.inf)))
    held, exact, valid = 0, 0, 0
    with rdBase.BlockLogs(), torch.autocast("cuda", dtype=torch.bfloat16):
        for item, (owners, elements, formulas) in zip(cache, metadata, strict=True):
            features, condition, target_bonds, target_charges = item.to(device)
            charge, bonds = model.predict(features, condition, thresholds=threshold)
            copied = (charge.argmax(-1).eq(target_charges) | ~condition.valid).all(1)
            active = condition.valid[:, :, None] & condition.valid[:, None, :]
            off_diag = ~torch.eye(active.shape[1], device=device, dtype=torch.bool)
            copied &= (bonds.argmax(-1).eq(target_bonds) | ~(active & off_diag)).all((1, 2))
            held += int(copied.sum())
            cs, bs = charge.float().cpu().numpy(), bonds.float().cpu().numpy()
            for i, owner in enumerate(owners):
                n = np.count_nonzero(elements[i])
                key = _raw(elements[i, :n], formulas[i], cs[i, :n], bs[i, :n, :n]).raw[2]
                valid += bool(key)
                exact += key == keys[int(owner)]
    if held != int(np.count_nonzero(scores <= threshold)) or held < math.ceil(RETENTION * len(scores)):
        raise ValueError("common threshold failed its exact observed-label retention condition")
    return {"threshold": threshold, "owners": len(scores), "target_retention": RETENTION,
            "label_retained": held, "raw_valid": valid, "raw_exact": exact,
            "max_scores_sha256": hashlib.sha256(scores.astype("<f4").tobytes()).hexdigest()}


def fit(args, scope):
    started = time.perf_counter()
    torch.manual_seed(SEED)
    data, model, posterior, bindings, device = _open(args)
    source = seeds.open_data(args.data_plan)
    signed_training = json.loads(args.checkpoint.with_name("train.json").read_text())
    if source.binding != signed_training["data"] or source.flow.binding != data.flow.binding:
        raise ValueError("head adaptation differs from the selected bridge's signed training data")
    data = source.base
    caches, identity_rows, identity = _extract(model, posterior, source, args.batch_size, device)
    head = model.head
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, fused=True)
    order = np.random.default_rng(SEED + 1)
    held = [{"pass": 0, "held_loss": _loss_pass(model, caches["held"], device)}]
    best, chosen = float("inf"), None
    for step in range(1, PASSES + 1):
        train_loss = _loss_pass(model, [caches["fit"][i] for i in order.permutation(len(caches["fit"]))], device, optimizer)
        val_loss = _loss_pass(model, caches["held"], device)
        row = {"pass": step, "fit_loss": train_loss, "held_loss": val_loss}
        held.append(row)
        print(json.dumps(row), flush=True)
        if val_loss < best:
            best, chosen, weights = val_loss, step, to_cpu(head.state_dict())

    head.load_state_dict(weights)
    del caches["fit"], caches["held"]
    keys = [key.decode() if isinstance(key, bytes) else str(key) for key in data.keys]
    owners = dict(zip(map(int, data.owners), keys, strict=True))
    calibration = _calibrate(model, caches["identity"], identity_rows, owners, device)
    header = {"format": FORMAT, "inputs": bindings, "seed": SEED, "probe": identity, "passes": PASSES,
              "learning_rate": LR, "selection": held, "selected_pass": chosen, "calibration": calibration}
    checkpoint = args.out / "head.pt"
    save_atomic({**header, "head": weights}, checkpoint)
    report = {
        **header, "outputs": {"head_checkpoint": receipt.file_digest(checkpoint)},
        "head_parameters": sum(p.numel() for p in head.parameters()), "wall_s": time.perf_counter() - started,
        "torch_reserved_bytes": torch.cuda.max_memory_reserved(), "scope": scope.report(),
    }
    receipt.write(args.out / "head-fit.json", report)
    print(json.dumps({k: report[k] for k in ("probe", "selected_pass", "calibration", "wall_s")}), flush=True)


def _edit_counts(predicted, target, seed, observed, *, missing_positive):
    wrong = observed & (seed != target)
    correct = observed & ~wrong
    unknown = ~observed
    if missing_positive:
        unknown &= target != 0
    change = predicted != seed
    exact = predicted == target
    return {
        "observed_wrong": int(wrong.sum()),
        "observed_repaired": int((wrong & exact).sum()),
        "observed_correct": int(correct.sum()),
        "observed_collateral_changes": int((correct & change).sum()),
        "unknown": int(unknown.sum()),
        "unknown_filled": int((unknown & exact).sum()),
    }


def _pack_row(owner, dose, seed, item, index, charge, bonds, truth, ms, residual_valid):
    n = np.count_nonzero(item.elements[index])
    shapes = {
        "prediction_charge": charge[index, :n], "prediction_bond": bonds[index, :n, :n],
        "seed_charge": seed.charges[index, :n], "seed_bond": seed.bonds[index, :n, :n],
        "target_charge": item.charges[index, :n], "target_bond": item.bonds[index, :n, :n],
        "observed_charge": seed.observed_atoms[index, :n], "observed_bond": seed.observed_pairs[index, :n, :n],
    }
    return {
        "owner": int(owner), "dose": dose, "case": CASE_NAMES[seed.case[index]], "truth_key": truth,
        "atoms": item.elements[index, :n].tolist(), "formula": item.formulas[index].tolist(),
        "neural_ms": ms, "residual_valid": bool(residual_valid[index]),
        **{name: np.ascontiguousarray(values, dtype=np.uint8).tobytes() for name, values in shapes.items()},
    }


def _read_row(row):
    atoms, formula = row["atoms"], row["formula"]
    n = len(atoms)
    charges = [np.frombuffer(row[name], dtype=np.uint8).reshape(n) for name in
               ("prediction_charge", "seed_charge", "target_charge", "observed_charge")]
    edges = [np.frombuffer(row[name], dtype=np.uint8).reshape(n, n) for name in
             ("prediction_bond", "seed_bond", "target_bond", "observed_bond")]
    selected_charge, old_charge, target_charge, observed_charge = charges
    selected_bond, old_bond, target_bond, observed_bond = edges
    i, j = np.triu_indices(n, 1)
    unchanged = np.array_equal(selected_charge, old_charge) and np.array_equal(selected_bond[i, j], old_bond[i, j])
    with rdBase.BlockLogs():
        new = _raw(atoms, formula, _CATEGORY_CHARGE[selected_charge], _CATEGORY_BOND[selected_bond])
        old = new if unchanged else _raw(atoms, formula, _CATEGORY_CHARGE[old_charge], _CATEGORY_BOND[old_bond])
    new_key, baseline = new.raw[2], old.raw[2]
    pc = _edit_counts(selected_charge, target_charge, old_charge, observed_charge.astype(bool), missing_positive=False)
    pb = _edit_counts(selected_bond[i, j], target_bond[i, j], old_bond[i, j], observed_bond[i, j].astype(bool),
                      missing_positive=True)
    truth = row["truth_key"]
    return {"owner": row["owner"], "dose": row["dose"], "case": row["case"],
            "raw_key": new_key, "seed_key": baseline, "raw_status": new.raw_status, "seed_status": old.raw_status,
            "raw_exact": new_key == truth, "seed_exact": baseline == truth, "label_unchanged": unchanged,
            "neural_ms": row["neural_ms"], "raw_ms": new.raw_ms, "residual_valid": row["residual_valid"],
            **{f"charge_{k}": v for k, v in pc.items()}, **{f"bond_{k}": v for k, v in pb.items()}}


def _summarize(rows):
    changes = tuple(k for k in rows[0] if k.startswith(("bond_", "charge_")))
    return {
        "owners": len(rows), "raw_valid": sum(bool(r["raw_key"]) for r in rows),
        "raw_exact": sum(r["raw_exact"] for r in rows), "seed_exact": sum(r["seed_exact"] for r in rows),
        "exact_additions": sum(r["raw_exact"] and not r["seed_exact"] for r in rows),
        "exact_losses": sum(r["seed_exact"] and not r["raw_exact"] for r in rows),
        "label_unchanged": sum(r["label_unchanged"] for r in rows),
        "raw_status": dict(Counter(r["raw_status"] for r in rows)),
        "neural_mean_ms": float(np.mean([r["neural_ms"] for r in rows])),
        "neural_plus_chemistry_mean_ms": float(np.mean([r["neural_ms"] + r["raw_ms"] for r in rows])),
        **{name: sum(r[name] for r in rows) for name in changes},
    }


@torch.no_grad()
def decode(args, scope):
    started = time.perf_counter()
    data, model, posterior, bindings, device = _open(args)
    head_path = check_unsealed(args.head)
    fit_path = check_unsealed(head_path.with_name("head-fit.json"))
    fit_report = json.loads(fit_path.read_text())
    signed(head_path, fit_report["outputs"]["head_checkpoint"])
    fitted = torch.load(head_path, weights_only=True, map_location="cpu")
    if (fitted["format"] != FORMAT or fitted["inputs"] != bindings or fit_report["inputs"] != bindings
            or fitted["calibration"] != fit_report["calibration"] or fitted["selected_pass"] != fit_report["selected_pass"]):
        raise ValueError("head or calibration differs from the frozen fit receipt")
    model.head.load_state_dict(fitted["head"])
    model.head.eval()
    threshold = fitted["calibration"]["threshold"]
    previous = check_unsealed(args.previous / "report.json")
    prior_digest = receipt.file_digest(previous)
    if prior_digest["sha256"] != PREVIOUS_REPORT:
        raise ValueError("locked fixed-point read requires the frozen Gen-v4 synthetic gate report")
    roles, _, files, panel = _read_locked(args, data)
    if panel != json.loads(previous.read_text())["panel_digest"]:
        raise ValueError("fixed-point gate changed the previous Gen-v4 locked panel")
    expected = {int(row["owner"]): row for row in roles.iter_rows(named=True)}
    positions = _bind_roles(roles, data.graph_data)
    adduct = seeds.adduct_masses(data.vocab)
    rows = []
    stream = data.batches(args.batch_size, split="locked", owner_indices=positions)
    with closing(stream), torch.autocast("cuda", dtype=torch.bfloat16):
        for item in stream:
            owners = data.owners[item.indices]
            prior._bound_batch(item, owners, expected)
            elements, formulas = _upload({"elements": item.elements, "formulas": item.formulas}, device).values()
            begin = time.perf_counter()
            spec, bits = posterior(item.spec_batch(), formulas, with_analog=True)
            torch.cuda.synchronize()
            shared = (time.perf_counter() - begin) * 1000 / len(owners)
            for dose in prior.DOSES:
                start = time.perf_counter()
                seed = prior._synthetic(item, owners, dose)
                tensors, residual_valid = prior._conditioning(seed, item, adduct, device, {})
                condition = model.condition(elements.long(), formulas, spec=spec, posterior=bits, **tensors)
                features = tuple(value.to(torch.bfloat16) for value in model.features(condition))
                charge, bonds = model.predict(features, condition, thresholds=threshold)
                torch._assert_async(charge.isfinite().all() & bonds.isfinite().all(), "nonfinite fixed-point readout")
                selected_charge = charge.argmax(-1)
                tied = charge.gather(-1, selected_charge[..., None]).squeeze(-1) == charge[..., 2]
                charges = selected_charge.masked_fill(tied, 2).to(torch.uint8).cpu().numpy()
                edges = bonds.argmax(-1).to(torch.uint8).cpu().numpy()
                latency = (time.perf_counter() - start) * 1000 / len(owners) + shared
                for index, owner in enumerate(owners):
                    rows.append(_pack_row(owner, dose, seed, item, index, charges, edges,
                                          expected[int(owner)]["key"], latency, residual_valid))

    slots = [(row["owner"], row["dose"]) for row in rows]
    if len(slots) != len(set(slots)) or set(slots) != {(owner, dose) for owner in expected for dose in prior.DOSES}:
        raise ValueError("fixed-point gate lost, repeated, or changed a locked dose row")
    tape = args.out / "locked-labels.parquet"
    pl.DataFrame(rows).sort("dose", "owner").write_parquet(tape)
    result = {
        "format": FORMAT + "-locked-labels", "panel_digest": panel, "threshold": threshold, "selection": fitted["calibration"],
        "owners": len(expected), "doses": list(prior.DOSES),
        "inputs": bindings | {key: receipt.file_digest(value) for key, value in files.items()} | {
            "head_checkpoint": receipt.file_digest(head_path), "head_fit": receipt.file_digest(fit_path),
            "previous_locked_report": prior_digest,
        },
        "outputs": {"locked_labels": receipt.file_digest(tape)},
        "wall_s": time.perf_counter() - started, "torch_reserved_bytes": torch.cuda.max_memory_reserved(), "scope": scope.report(),
    }
    receipt.write(args.out / "decode.json", result)
    print(json.dumps({k: result[k] for k in ("owners", "doses", "wall_s", "torch_reserved_bytes")}), flush=True)


def _raw_batch(tasks):
    return [_read_row(row) for row in tasks], usage.process()


def read(args, scope):
    started = time.perf_counter()
    decode_path = check_unsealed(args.labels / "decode.json")
    decoded = json.loads(decode_path.read_text())
    if (decoded["format"] != FORMAT + "-locked-labels" or decoded["doses"] != list(prior.DOSES)
            or decoded["owners"] != 768 or decoded["inputs"]["previous_locked_report"]["sha256"] != PREVIOUS_REPORT):
        raise ValueError("fixed-point raw read requires the complete registered locked label tape")
    for name, path in (
        ("generator_checkpoint", args.checkpoint), ("data_plan", args.data_plan),
        ("head_checkpoint", args.head), ("head_fit", args.head.with_name("head-fit.json")),
        ("head_source", Path(fixed_point_bridge.__file__)), ("head_driver", Path(__file__)),
        ("graph_readout", Path(discrete_projection.__file__)), ("previous_locked_report", args.previous / "report.json"),
    ):
        signed(check_unsealed(path), decoded["inputs"][name])
    tape = signed(check_unsealed(args.labels / "locked-labels.parquet"), decoded["outputs"]["locked_labels"])
    labels = pl.read_parquet(tape)
    if (labels.height != decoded["owners"] * len(prior.DOSES) or labels.select("owner", "dose").is_duplicated().any()
            or labels["owner"].n_unique() != decoded["owners"]
            or any(len(labels.filter(pl.col("dose") == dose)) != decoded["owners"] for dose in prior.DOSES)):
        raise ValueError("fixed-point gate changed the registered owner and dose counts")
    jobs = (chunk.to_dicts() for chunk in labels.iter_slices(32))
    rows, workers = [], usage.Workers()
    with ProcessPoolExecutor(max_workers=min(args.workers, grant()), mp_context=mp.get_context("forkserver")) as pool:
        for chunk, measured in pool.map(_raw_batch, jobs):
            rows.extend(chunk)
            workers.add(measured)

    readout = {dose: _summarize([row for row in rows if row["dose"] == dose]) for dose in prior.DOSES}
    readout[0]["raw_exact_wilson95"] = prior._wilson(readout[0]["raw_exact"], decoded["owners"])
    switched = [row for row in rows if row["dose"] == 4 and row["case"] == "switched" and row["bond_observed_wrong"]]
    switched_report = _summarize(switched) if switched else {"owners": 0}
    metrics = [readout[d]["raw_exact"] for d in prior.DOSES]
    gate_result = {
        "identity_pass": metrics[0] / decoded["owners"] >= .95,
        "nonincreasing": all(a >= b for a, b in zip(metrics, metrics[1:], strict=False)),
        "dose4_switched_adds_exact": switched_report.get("exact_additions", 0) > 0,
    }
    previous_path = check_unsealed(args.previous / "report.json")
    previous = json.loads(previous_path.read_text())
    previous_owners = signed(check_unsealed(args.previous / "owners.parquet"), previous["outputs"]["owners"])
    baseline = pl.read_parquet(previous_owners, columns=["owner", "dose", "lane", "raw_exact"]).filter(
        pl.col("lane") != prior.REAL
    ).select("owner", "dose", three_pass=pl.col("raw_exact"))
    readings = pl.DataFrame(rows).sort("dose", "owner")
    paired = readings.select("owner", "dose", "raw_exact").join(baseline, on=["owner", "dose"], validate="1:1")
    if paired.height != readings.height or baseline.height != readings.height:
        raise ValueError("folded one-pass and archived three-pass reads differ in locked owners or doses")
    rng = np.random.default_rng(SEED)
    comparison = {}
    for dose in prior.DOSES:
        matches = paired.filter(pl.col("dose") == dose).sort("owner")
        a, b = (matches[name].to_numpy() for name in ("three_pass", "raw_exact"))
        comparison[dose] = paired_difference(a, b, rng) | {
            "raw_gains": int(np.count_nonzero(b & ~a)), "raw_losses": int(np.count_nonzero(a & ~b)),
        }
    tape = args.out / "locked-owners.parquet"
    readings.write_parquet(tape)
    result = {
        "format": FORMAT + "-locked", "panel_digest": decoded["panel_digest"],
        "threshold": decoded["threshold"], "selection": decoded["selection"],
        "inputs": decoded["inputs"] | {"decode_receipt": receipt.file_digest(decode_path),
                                       "locked_labels": decoded["outputs"]["locked_labels"],
                                       "previous_locked_owners": receipt.file_digest(previous_owners)},
        "outputs": {"locked_owners": receipt.file_digest(tape)},
        "by_dose": readout, "dose4_observed_switched": switched_report, "gate": gate_result,
        "paired_vs_previous": comparison, "workers": workers.report(),
        "wall_s": time.perf_counter() - started, "scope": scope.report(),
    }
    receipt.write(args.out / "gate.json", result)
    print(json.dumps({"raw_exact_counts": metrics, "dose4_observed_switched": switched_report, "gate": gate_result}),
          flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "decode", "read"))
    for name in ("data-plan", "checkpoint", "posterior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, path in (
        ("gate", prior.GATE), ("tape", prior.LOCKED / "locked-sample"), ("development", prior.LOCKED / "locked-read"),
        ("kekule", prior.KEKULE), ("previous", PREVIOUS),
    ):
        parser.add_argument(f"--{name}", type=Path, default=path)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args(argv)
    if args.batch_size is None:
        args.batch_size = 64 if args.mode == "fit" else 8
    if (not os.getenv("MLQ_JOB_ID") or (args.mode != "fit" and args.head is None)
            or (args.mode == "read" and args.labels is None) or min(args.batch_size, args.workers) < 1):
        parser.error("run the registered probe or gate through its admitted job")
    for name, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, name, check_unsealed(path))
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope(whole=True) as scope:
        {"fit": fit, "decode": decode, "read": read}[args.mode](args, scope)


if __name__ == "__main__":
    main()
