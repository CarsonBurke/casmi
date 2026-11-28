"""Locked V4 oracle-copy, synthetic corruption, and signed near-donor gates."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.forward.refit import signed

FORMAT = "casmi-specworld-seeded-bridge-locked-v1"
LOCKED = Path("data/tmp/specworld_gen_v3_20261127")
GATE = Path("data/tmp/specworld_gen_v2_20261127/gate/gate.json")
DISTANCE = Path("data/tmp/specworld_gen_v3_oracle_20261128/real-donor-distance")
DISTANCE_REPORT = {
    "sha256": "23058ba0e376ec8c980a03b00efb78a0b538627702c87a50de2cac70b1f33e2e",
    "bytes": 86847,
}
KEKULE = Path("data/cache/specworld_v4_bond_order_v1")
DOSES = range(9)
REAL = "near"
LANES = {f"corrupt_{k}": 1 for k in DOSES} | {REAL: 16}
NEAR_OWNERS = 56
NEAR_POSTERIOR_HITS = 5
NEAR_MIN_HITS = 10
ORACLE_MIN = .95
BASELINE_ARM = "spectrum_substructure"
_WORKER = {}


def _role_frame(rows):
    return pl.DataFrame(rows, schema_overrides={
        "dose": pl.Int64, "near_donor_rank": pl.Int64, "near_donor_row": pl.Int64,
        "incumbent_keys": pl.List(pl.String),
    })


@dataclass(frozen=True)
class Locked:
    roles: pl.DataFrame
    near: pl.DataFrame
    baseline: pl.DataFrame
    donors: dict[int, list[int]]
    donor_keys: dict[int, list[str]]
    inputs: dict
    panel_digest: str


def _choose_near(pairs: pl.DataFrame) -> pl.DataFrame:
    """Closest witnessed donor per owner, ties resolved by signed spectral rank."""
    return (pairs.filter(pl.col("upper").is_between(1, 4)).sort("owner", "upper", "donor_rank")
            .unique("owner", keep="first", maintain_order=True))


def _as_keys(values):
    keys = [key.decode() if isinstance(key, bytes) else str(key) for key in values]
    if any(len(key) != 14 or not key.isascii() for key in keys):
        raise ValueError("an admitted donor graph lacks its signed metric key")
    return keys


def _locked(args, data) -> Locked:
    from casmi.specworld.data import check_unsealed
    from scripts.specworld.evaluate_discrete_donor_distance import _exact_hits, _owner_bounds
    from scripts.specworld.evaluate_discrete_scaffolds import _donor_rows, _read_locked
    from scripts.specworld.evaluate_latent_flow import _bind_roles

    roles, draws, inputs, panel = _read_locked(args, data)
    report = check_unsealed(args.distance / "report.json")
    if receipt.file_digest(report) != DISTANCE_REPORT:
        raise ValueError("near-donor gate requires the archived gen-v3 coupling report")
    meta = json.loads(report.read_text())
    if meta["config"]["panel_digest"] != panel:
        raise ValueError("coupling and baseline must address the same locked panel")
    for key in ("gate", "gate_held_ledger", "decode_receipt", "development_receipt", "roles", "draws"):
        if meta["inputs"][key] != receipt.file_digest(inputs[key]):
            raise ValueError(f"changed gen-v3 coupling witness: {key}")
    distances, bounds = [signed(check_unsealed(args.distance / f"{name}.parquet"), meta["outputs"][name])
                         for name in ("pairs", "owners")]
    pairs = pl.read_parquet(distances)
    donors = _donor_rows(data, roles)
    members = _bind_roles(roles, data.graph_data)
    physical = dict(zip(roles["owner"], data.graph_data.rows[members].tolist(), strict=True))
    expected = {(owner, rank, physical[owner], donor)
                for owner, slate in donors.items() for rank, donor in enumerate(slate, 1)}
    observed = pairs.select("owner", "donor_rank", "target_row", "donor_row")
    if (observed.height != len(expected) or set(observed.iter_rows()) != expected
            or pairs.filter((pl.col("lower") < 0) | (pl.col("lower") > pl.col("upper"))
                            | (pl.col("upper") != pl.sum_horizontal(
                                "unmatched_atoms", "bond_changes", "node_changes"))).height):
        raise ValueError("coupling tape differs from admitted signed physical pairs")
    archived = pl.read_parquet(bounds).sort("owner", "top_k")
    rebuilt = _owner_bounds(roles["owner"], pairs, data.flow.max_analogs).sort("owner", "top_k")
    if not rebuilt.equals(archived):
        raise ValueError("near-donor coverage bounds disagree with the physical pair witness")
    if pairs["upper"].min() == 0:
        raise ValueError("archived near-donor gate unexpectedly includes a zero-distance donor")
    near = _choose_near(pairs)
    baseline = (_exact_hits(roles, draws).filter(pl.col("arm") == BASELINE_ARM).drop("arm")
                .with_columns(pl.col("owner").cast(pl.Int64)))
    base_near = baseline.join(near.select("owner"), on="owner", how="semi")
    if (near.height != NEAR_OWNERS or base_near.height != NEAR_OWNERS
            or base_near["projected"].sum() != NEAR_POSTERIOR_HITS):
        raise ValueError("near-donor gate must replay the frozen 5/56 posterior-only comparison")
    donor_keys = {}
    for role in roles.filter(pl.col("owner").is_in(near["owner"].to_list())).iter_rows(named=True):
        scans = np.asarray(role["donor_scans"], dtype=np.int64)
        members = data.flow.scan_member[scans[scans >= 0]]
        members = members[(members >= 0) & data.kekule.member_supported[np.maximum(members, 0)]]
        keys = _as_keys(data.keys[members])
        if role["key"] in keys:
            raise ValueError("same-key donor escaped the signed leave-key-out nomination")
        donor_keys[role["owner"]] = keys
    paths = inputs | {"coupling": report, "coupling_pairs": distances, "coupling_owners": bounds}
    return Locked(roles, near, baseline, donors, donor_keys, {k: receipt.file_digest(v) for k, v in paths.items()},
                  panel)


def bond_edit_bounds(elements: np.ndarray, target: np.ndarray, witness: np.ndarray) -> tuple[int, int]:
    """Bounds on bond-only edit distance over all element-preserving bijections.

    A same-index alignment supplies the upper bound. Every element-pair group
    has an invariant histogram of bond classes, including absent pairs. The
    histogram discrepancy lower-bounds the edits under any valid alignment.
    Use the witnessed Kekulé gauge when comparing assignments.
    """
    n = len(elements)
    if target.shape != witness.shape or target.shape != (n, n):
        raise ValueError("bond witnesses need a common element gauge")
    left, right = np.triu_indices(n, 1)
    edge_target, edge_witness = target[left, right], witness[left, right]
    different = edge_target != edge_witness
    upper = int(different.sum())
    # Equal slot pairs cancel, so visit only the actual changes to bound distance.
    odd: Counter = Counter()
    for i, j, original, changed in zip(left[different], right[different], edge_target[different],
                                       edge_witness[different], strict=True):
        group = tuple(sorted((int(elements[i]), int(elements[j]))))
        odd[*group, int(original)] += 1
        odd[*group, int(changed)] -= 1
    lower = sum(abs(x) for x in odd.values()) // 2
    return lower, upper


def _near_seeds(item, data, ids, locked):
    """Map selected donor atoms without reading target atom order or bond labels."""
    from scripts.specworld.seed_analog_roles import packed_tensors
    from scripts.specworld.seeded_bridge_data import ANALOG, CorruptedSeed, align_seed_slots

    mappings = {int(row["owner"]): row for row in locked.near.iter_rows(named=True)}
    active = item.donor_elements[:, :, 0] > 0
    b, a = item.elements.shape
    seed = CorruptedSeed(
        np.zeros_like(item.elements), np.zeros((b, a, a), dtype=np.uint8),
        np.zeros((b, a), dtype=np.uint8), np.zeros((b, a), dtype=np.uint8),
        np.zeros((b, a, a), dtype=bool), np.zeros((b, a), dtype=bool),
        np.zeros(b, dtype=np.int64), np.full(b, ANALOG),
    )
    keys, native_rows = [], {}
    for q, owner in enumerate(ids):
        role = mappings[int(owner)]
        available = np.flatnonzero(active[q])
        members = data.flow.scan_member[item.donor_scans[q, available]]
        if data.graph_data.rows[members].tolist() != locked.donors[int(owner)]:
            raise ValueError("real seed graph order differs from the frozen donor nomination")
        if locked.donor_keys[int(owner)] != _as_keys(data.keys[members]):
            raise ValueError("real seed graph keys differ from the frozen donor nomination")
        keys.append(locked.donor_keys[int(owner)])
        member = int(members[role["donor_rank"] - 1])
        donor = packed_tensors(data, member)
        source, elements, bonds, charge, hydrogen, observed, present = align_seed_slots(item.elements[q], donor)
        seed.elements[q], seed.bonds[q], seed.charges[q], seed.hydrogens[q] = elements, bonds, charge, hydrogen
        seed.observed_pairs[q], seed.observed_atoms[q], seed.distance[q] = observed, present, role["upper"]
        native_rows[q] = (donor, source)
    return seed, keys, native_rows


def _near_training_distances(data, locked):
    """Audit the integral training gauge after sampling the fixed chemistry cohort."""
    from scripts.specworld.evaluate_latent_flow import _bind_roles
    from scripts.specworld.seed_analog_roles import near_alignment, packed_tensors
    from scripts.specworld.seeded_bridge_data import align_seed_slots, reorder_labels, witnessed_changes

    selected = {row["owner"]: row for row in locked.near.iter_rows(named=True)}
    roles = locked.roles.filter(pl.col("owner").is_in(list(selected)))
    targets = _bind_roles(roles, data.graph_data)
    rows = []
    for role, member in zip(roles.iter_rows(named=True), targets, strict=True):
        active = np.asarray(role["donor_scans"], dtype=np.int64)
        donor_members = data.flow.scan_member[active[active >= 0]]
        donor_members = donor_members[(donor_members >= 0) & data.kekule.member_supported[np.maximum(donor_members, 0)]]
        if data.graph_data.rows[donor_members].tolist() != locked.donors[role["owner"]]:
            raise ValueError("near distance audit changed the exact seed slate")
        donor_member = donor_members[selected[role["owner"]]["donor_rank"] - 1]
        target, donor = packed_tensors(data, int(member)), packed_tensors(data, int(donor_member))
        witness = near_alignment(target, donor)
        effective = None
        if witness is not None:
            atoms = np.asarray(role["atoms"])
            source, _, sb, sc, sh, _, _ = align_seed_slots(atoms, donor)
            order, tb, tc, th = reorder_labels(atoms, target, source, witness.target_to_donor)
            effective = witnessed_changes(donor, order, source, tb, tc, th, sb, sc, sh)
        rows.append({
            "owner": role["owner"], "same_seed_formula": np.array_equal(
                data.graph_data.counts[member], data.graph_data.counts[donor_member],
            ), "near_integral_witness": None if witness is None else witness.upper,
            "near_seed_slot_witness": effective,
        })
    return pl.DataFrame(rows, schema={"owner": pl.Int64, "same_seed_formula": pl.Boolean,
                                     "near_integral_witness": pl.Int64, "near_seed_slot_witness": pl.Int64})


def _lane_metrics(draws: pl.DataFrame) -> list[dict]:
    summaries = draws.group_by("lane").agg(
        owners=pl.len(), attempted=pl.col("draws").sum(),
        matched_witness_dose=pl.col("witness_upper").eq(pl.col("dose")).sum(),
        distance_proven=pl.col("witness_lower").eq(pl.col("witness_upper")).sum(),
        mean_witness_lower=pl.col("witness_lower").mean(),
        mean_witness_upper=pl.col("witness_upper").mean(),
        residual_qualified=pl.col("residual_valid").sum(),
        warm_timed_owners=pl.col("timed_warm").sum(),
        mean_raw_full_ms_including_cold=pl.col("raw_full_ms").mean(),
        mean_projected_full_ms_including_cold=pl.col("projected_full_ms").mean(),
        mean_warm_generation_ms=pl.col("neural_ms").filter(pl.col("timed_warm")).mean(),
        mean_warm_raw_full_ms=pl.col("raw_full_ms").filter(pl.col("timed_warm")).mean(),
        mean_warm_projected_full_ms=pl.col("projected_full_ms").filter(pl.col("timed_warm")).mean(),
        p95_warm_projected_full_ms=pl.col("projected_full_ms").filter(pl.col("timed_warm")).quantile(.95),
        raw_valid=pl.col("raw_valid").sum(), projected_valid=pl.col("projected_valid").sum(),
        raw_disconnected=pl.col("raw_disconnected").sum(),
        raw_exact=pl.col("raw_exact").sum(), projected_exact=pl.col("projected_exact").sum(),
        raw_unique=pl.col("raw_unique").mean(), projected_unique=pl.col("projected_unique").mean(),
    ).sort("lane").to_dicts()
    for row in summaries:
        for lane in ("raw", "projected"):
            for metric, population in (("exact", "owners"), ("valid", "attempted")):
                name = f"{lane}_{metric}"
                row[f"{name}_wilson_95"] = _wilson(row[name], row[population])
    return summaries


def _wilson(hits: int, total: int) -> list[float]:
    """Two-sided 95% Wilson score interval."""
    z = 1.959963984540054
    p = hits / total
    adjusted = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / adjusted
    radius = z * sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / adjusted
    return [max(0., centre - radius), min(1., centre + radius)]


def _synthetic_gate(summaries):
    levels = {row["lane"]: row for row in summaries}
    results = [levels[f"corrupt_{dose}"] for dose in DOSES]
    total = results[0]["owners"]
    if any(row["owners"] != total for row in results):
        raise ValueError("synthetic corruption levels must share the exact locked denominator")
    raw = [row["raw_exact"] for row in results]
    return {"owners_per_dose": total, "raw_exact_k1_by_dose": raw,
            "passed": all(left >= right for left, right in zip(raw[:-1], raw[1:], strict=True))}


def _paired_near(rows: pl.DataFrame, baseline: pl.DataFrame) -> dict:
    from casmi.aligned.specrefine.eval import paired_difference

    aligned = rows.filter(pl.col("lane") == REAL).join(
        baseline.rename({"raw": "baseline_raw", "projected": "baseline_projected"}),
        on="owner", how="inner", validate="1:1",
    ).sort("owner")
    if aligned.height != NEAR_OWNERS or aligned["baseline_projected"].sum() != NEAR_POSTERIOR_HITS:
        raise ValueError("missing near-donor or posterior-only comparison rows")
    result = {}
    incumbent = aligned["incumbent_exact"]
    rng = np.random.default_rng(2623)
    for lane in ("raw", "projected"):
        old = aligned[f"baseline_{lane}"]
        generated = aligned[f"{lane}_exact"]
        result[lane] = {
            "baseline": int(old.sum()), "generated": int(generated.sum()),
            "baseline_exact_wilson_95": _wilson(int(old.sum()), aligned.height),
            "generated_exact_wilson_95": _wilson(int(generated.sum()), aligned.height),
            "paired_generated_gained": int((generated & ~old).sum()),
            "paired_generated_lost": int((old & ~generated).sum()),
            "paired_generated_delta": paired_difference(old.to_numpy(), generated.to_numpy(), rng),
            "incumbent": int(incumbent.sum()), "baseline_seed_union": int((old | incumbent).sum()),
            "generated_seed_union": int((generated | incumbent).sum()),
            "baseline_generated_seed_union": int((old | generated | incumbent).sum()),
            "paired_seed_union_gained": int((generated & ~old & ~incumbent).sum()),
            "paired_seed_union_lost": int((old & ~generated & ~incumbent).sum()),
            "paired_seed_union_delta": paired_difference(
                (old | incumbent).to_numpy(), (generated | incumbent).to_numpy(), rng,
            ),
        }
    projected = result["projected"]
    return {
        "owners": aligned.height, "lanes": result, "min_generated_hits": NEAR_MIN_HITS,
        "passed": (projected["generated"] >= NEAR_MIN_HITS
                   and projected["paired_generated_gained"] > projected["paired_generated_lost"]),
    }


def _bound_batch(item, ids, expected):
    for q, owner in enumerate(ids):
        role = expected[int(owner)]
        n = role["heavy_atoms"]
        if (not item.valid[q] or role["atoms"] != item.elements[q, :n].tolist()
                or np.count_nonzero(item.elements[q]) != n or role["formula"] != item.formulas[q].tolist()
                or role["query_scans"] != item.query_scans[q].tolist()
                or role["donor_scans"] != item.donor_scans[q].tolist()):
            raise ValueError("seeded evaluation changed a signed formula, acquisition, or donor role")


def _synthetic(item, ids, dose):
    from scripts.specworld.seeded_bridge_data import SEED, CorruptedSeed, corrupt_seed

    # Use each owner's unpadded graph for RNG invariance to batch bucket width.
    b, a = item.elements.shape
    seed = CorruptedSeed(
        item.elements, np.zeros_like(item.bonds), item.charges, item.hydrogens,
        np.zeros((b, a, a), dtype=bool), item.elements > 0,
        np.zeros(b, dtype=np.int64), np.zeros(b, dtype=np.int64),
    )
    for q, owner in enumerate(ids):
        row = slice(q, q + 1)
        n = np.count_nonzero(item.elements[q])
        witness = corrupt_seed(
            item.elements[row, :n], np.ascontiguousarray(item.bonds[row, :n, :n]),
            item.charges[row, :n], item.hydrogens[row, :n], [dose], seed=[SEED, int(owner)],
        )
        seed.bonds[row, :n, :n] = witness.bonds
        seed.observed_pairs[row, :n, :n] = witness.observed_pairs
        seed.distance[row], seed.case[row] = witness.distance, witness.case
    return seed


def _conditioning(seed, item, adduct, device, native_rows):
    import torch

    from scripts.specworld.seeded_bridge_data import seed_residuals

    residual, atom, mass, qualified = seed_residuals(seed, item.spectra, adduct, native_rows)
    arrays = {
        "seed_bonds": (seed.bonds, torch.long), "seed_charges": (seed.charges, torch.long),
        "seed_hydrogens": (seed.hydrogens, torch.long), "observed_pairs": (seed.observed_pairs, torch.bool),
        "observed_atoms": (seed.observed_atoms, torch.bool), "seed_elements": (seed.elements, torch.long),
        "peak_residual": (residual, torch.float32), "seed_atom_residual": (atom, torch.float32),
        "seed_missing_mass": (mass, torch.float32), "residual_valid": (qualified, torch.bool),
    }
    tensors = {key: torch.from_numpy(np.ascontiguousarray(values)).pin_memory().to(
        device, dtype=dtype, non_blocking=True,
    ) for key, (values, dtype) in arrays.items()}
    return tensors, qualified


def _decode(args, scope):
    import torch

    from casmi.specworld import discrete_projection
    from casmi.specworld.data import check_unsealed
    from scripts.specworld import seeded_bridge_data
    from scripts.specworld.evaluate_latent_flow import _bind_roles
    from scripts.specworld.seeded_bridge_data import adduct_masses
    from scripts.specworld.train_discrete import STEPS, _compile_blocks, _tape_len, _timed_collation
    from scripts.specworld.train_seeded_bridge import SEED, open_evaluation

    data, model, posterior, bindings = open_evaluation(args)
    recipe = Path(seeded_bridge_data.__file__)
    train = check_unsealed(args.checkpoint.with_name("train.json"))
    signed(recipe, json.loads(train.read_text())["source"]["data_driver"])
    bindings |= {"seed_corruption_recipe": receipt.file_digest(recipe),
                 "projection": receipt.file_digest(Path(discrete_projection.__file__))}
    adduct = adduct_masses(data.vocab)
    locked = _locked(args, data)
    expected = {row["owner"]: row for row in locked.roles.iter_rows(named=True)}
    near = {row["owner"]: row for row in locked.near.iter_rows(named=True)}
    paths = {name: args.out / f"{name}.npy" for name in LANES}
    extents = {
        name: sum(_tape_len(row["heavy_atoms"]) for owner, row in expected.items() if name != REAL or owner in near)
        for name in LANES
    }
    tapes = {name: np.lib.format.open_memmap(paths[name], mode="w+", dtype=np.float32,
                                            shape=(extents[name] * draws,))
             for name, draws in LANES.items()}
    offsets = dict.fromkeys(LANES, 0)
    notes = []
    device = next(model.parameters()).device
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    _compile_blocks(model.eval())
    warm = set()
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        for is_real, names in ((False, tuple(n for n in LANES if n != REAL)), (True, (REAL,))):
            rows = locked.roles.filter(pl.col("owner").is_in(list(near))) if is_real else locked.roles
            positions = _bind_roles(rows, data.graph_data)
            stream = data.batches(args.batch_size, split="locked", owner_indices=positions, include_targets=not is_real)
            with closing(stream):
                for batch, (item, collate_ms) in enumerate(_timed_collation(stream)):
                    ids = data.owners[item.indices]
                    _bound_batch(item, ids, expected)
                    begin = time.perf_counter()
                    elements, formulas = (torch.from_numpy(values).pin_memory().to(device, non_blocking=True)
                                          for values in (item.elements, item.formulas))
                    spec, bits = posterior(item.spec_batch(), formulas, with_analog=True)
                    torch.cuda.synchronize()
                    common_ms = collate_ms + 1000 * (time.perf_counter() - begin)
                    for name in names:
                        begin = time.perf_counter()
                        dose = None if is_real else int(name.rsplit("_", 1)[1])
                        retained = [()] * len(ids)
                        native = {}
                        if is_real:
                            seed, retained, native = _near_seeds(item, data, ids, locked)
                        else:
                            seed = _synthetic(item, ids, dose)
                        tensors, residual_valid = _conditioning(seed, item, adduct, device, native)
                        condition = model.condition(elements, formulas, spec=spec, posterior=bits, **tensors)
                        draws = LANES[name]
                        draw_seed = SEED + batch

                        geometry = (elements.shape, spec.h_peak.shape, draws)
                        timed_warm = geometry in warm
                        warm.add(geometry)
                        logits = model.sample(condition, draws=draws, steps=STEPS,
                                              generator=torch.Generator(device=device).manual_seed(draw_seed))
                        scores = [values.float().cpu().numpy() for values in logits]
                        elapsed = 1000 * (time.perf_counter() - begin)
                        for q, owner in enumerate(ids):
                            owner = int(owner)
                            role = expected[owner]
                            n = role["heavy_atoms"]
                            offset = offsets[name]
                            for draw in range(draws):
                                for array in (scores[0][q, draw, :n], scores[1][q, draw, :n, :n]):
                                    tapes[name][offset:offset + array.size] = array.reshape(-1)
                                    offset += array.size
                            if is_real:
                                selected = near[owner]
                                lower, upper = selected["lower"], selected["upper"]
                            else:
                                mapped = np.where(seed.observed_pairs[q, :n, :n], seed.bonds[q, :n, :n], 0)
                                lower, upper = bond_edit_bounds(item.elements[q, :n], item.bonds[q, :n, :n], mapped)
                                if upper != seed.distance[q]:
                                    raise ValueError("witnessed bond-edit dose disagrees with actual corruption")
                                selected = {}
                            notes.append({
                                "owner": owner, "key": role["key"], "lane": name, "dose": dose,
                                "atoms": role["atoms"], "formula": role["formula"], "offset": offsets[name],
                                "witness_lower": lower, "witness_upper": upper,
                                "near_donor_rank": selected.get("donor_rank"),
                                "near_donor_row": selected.get("donor_row"),
                                "incumbent_keys": list(retained[q]),
                                "observed_atoms": int(seed.observed_atoms[q, :n].sum()),
                                "observed_pairs": int(np.triu(seed.observed_pairs[q, :n, :n], 1).sum()),
                                "seed_case": int(seed.case[q]), "residual_valid": bool(residual_valid[q]),
                                "heavy_atom_band": role["heavy_atom_band"], "ring_band": role["ring_band"],
                                "neural_ms": (common_ms + elapsed) / len(ids), "timed_warm": timed_warm,
                            })
                            offsets[name] = offset
    if offsets != {name: count * LANES[name] for name, count in extents.items()}:
        raise ValueError("one or more locked score tapes missed a registered owner")
    for tape in tapes.values():
        tape.flush()
    role_path = args.out / "roles.parquet"
    _role_frame(notes).write_parquet(role_path)
    receipt.write(args.out / "decode.json", {
        "format": FORMAT, "panel_digest": locked.panel_digest, "lanes": LANES, "steps": STEPS,
        "batch_size": args.batch_size, "dtype": str(dtype).removeprefix("torch."),
        "inputs": locked.inputs | bindings, "outputs": {name: receipt.file_digest(path) for name, path in paths.items()}
        | {"roles": receipt.file_digest(role_path)},
        "wall_s": time.perf_counter() - started, "scope": scope.report(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "source": receipt.source_digests(),
    })


def _init_worker(paths):
    from scripts.specworld.train_discrete import _WORKER as discrete_worker
    from scripts.specworld.train_discrete import _worker_init

    _worker_init(paths)
    _WORKER.update(discrete_worker)


def _project(row):
    from casmi.specworld.discrete_projection import discrete_graph_readout

    atoms, formula = tuple(row["atoms"]), tuple(row["formula"])
    n = len(atoms)
    size = 5 * n + 4 * n * n
    name, offset = row["lane"], row["offset"]
    draws = LANES[name]
    scores = _WORKER["tapes"][name][offset:offset + draws * size].reshape(draws, size)
    raw, projected = set(), set()
    raw_valid = projected_valid = raw_disconnected = 0
    raw_ms = projected_ms = 0.
    for one in scores:
        decoded = discrete_graph_readout(atoms, formula, one[:5 * n].reshape(n, 5), one[5 * n:].reshape(n, n, 4))
        a, b = decoded.raw[2], decoded.projected[2]
        raw_valid += bool(a)
        projected_valid += bool(b)
        raw_disconnected += decoded.raw_status == "disconnected"
        raw.add(a)
        projected.add(b)
        raw_ms += decoded.raw_ms
        projected_ms += decoded.raw_ms + decoded.projection_ms
    key = row["key"]
    return row | {
        "draws": draws, "raw_valid": raw_valid, "projected_valid": projected_valid,
        "raw_disconnected": raw_disconnected,
        "raw_unique": len(raw - {""}), "projected_unique": len(projected - {""}),
        "raw_exact": key in raw, "projected_exact": key in projected,
        "incumbent_exact": key in row["incumbent_keys"],
        "raw_full_ms": row["neural_ms"] + raw_ms, "projected_full_ms": row["neural_ms"] + projected_ms,
    }, usage.process()


def _validate_tapes(roles, locked, paths):
    from scripts.specworld.train_discrete import _tape_len

    reference = {row["owner"]: row for row in locked.roles.iter_rows(named=True)}
    near = {row["owner"]: row for row in locked.near.iter_rows(named=True)}
    if set(roles["lane"]) != set(LANES):
        raise ValueError("seeded gate has unregistered score lanes")
    for name, draws in LANES.items():
        cohort = near if name == REAL else reference
        rows = roles.filter(pl.col("lane") == name).sort("offset")
        if rows.height != len(cohort) or set(rows["owner"]) != set(cohort):
            raise ValueError(f"{name}: incomplete registered gate")
        end = 0
        for row in rows.iter_rows(named=True):
            signed_role = reference[row["owner"]]
            if (row["offset"] != end or any(row[key] != signed_role[key] for key in
                                            ("key", "atoms", "formula", "heavy_atom_band", "ring_band"))
                    or not 0 <= row["witness_lower"] <= row["witness_upper"]):
                raise ValueError(f"{name}: changed locked score role")
            if name == REAL:
                match = near[row["owner"]]
                if (row["dose"] is not None or
                        (row["near_donor_rank"], row["near_donor_row"], row["witness_lower"], row["witness_upper"])
                        != (match["donor_rank"], match["donor_row"], match["lower"], match["upper"])
                        or row["incumbent_keys"] != locked.donor_keys[row["owner"]]):
                    raise ValueError("real lane changed its signed nearest feasible donor")
            elif row["dose"] != int(name.rsplit("_", 1)[1]) or row["incumbent_keys"]:
                raise ValueError(f"{name}: changed synthetic intervention label")
            end += draws * _tape_len(len(row["atoms"]))
        tape = np.load(paths[name], mmap_mode="r", allow_pickle=False)
        if tape.shape != (end,) or tape.dtype != np.float32:
            raise ValueError(f"{name}: wrong score tape extent or dtype")


def _read(args, scope):
    from casmi.specworld import discrete_projection
    from casmi.specworld.data import check_unsealed
    from scripts.specworld import seeded_bridge_data
    from scripts.specworld.discrete_data import DiscreteData
    from scripts.specworld.train_discrete import STEPS
    from scripts.specworld.train_seeded_bridge import FIT_RECEIPT as POSTERIOR_RECEIPT
    from scripts.specworld.train_seeded_bridge import WEIGHTS as POSTERIOR_WEIGHTS

    data = DiscreteData(args.kekule)
    locked = _locked(args, data)
    manifest = check_unsealed(args.scores / "decode.json")
    binding = json.loads(manifest.read_text())
    if (binding.get("format") != FORMAT or binding["panel_digest"] != locked.panel_digest
            or binding["lanes"] != LANES or binding["steps"] != STEPS
            or any(binding["inputs"].get(k) != v for k, v in locked.inputs.items())):
        raise ValueError("seeded scores must bind the entire registered panel and K16 control")
    for role, path in {
        "generator_checkpoint": args.checkpoint, "generator_train_receipt": args.checkpoint.with_name("train.json"),
        "posterior_checkpoint": args.posterior / POSTERIOR_WEIGHTS,
        "posterior_receipt": args.posterior / POSTERIOR_RECEIPT, "data_plan": args.data_plan,
        "seed_corruption_recipe": Path(seeded_bridge_data.__file__),
        "projection": Path(discrete_projection.__file__),
    }.items():
        signed(check_unsealed(path), binding["inputs"][role])
    paths = {name: signed(check_unsealed(args.scores / f"{name}.npy"), binding["outputs"][name]) for name in LANES}
    roles = pl.read_parquet(signed(check_unsealed(args.scores / "roles.parquet"), binding["outputs"]["roles"]))
    _validate_tapes(roles, locked, paths)
    records = []
    workers = usage.Workers()
    with ProcessPoolExecutor(max_workers=min(args.workers, grant()), mp_context=mp.get_context("forkserver"),
                             initializer=_init_worker, initargs=(paths,)) as pool:
        for row, process in pool.map(_project, roles.iter_rows(named=True), chunksize=4):
            records.append(row)
            workers.add(process)
    owners = _role_frame(records).join(_near_training_distances(data, locked), on="owner", how="left")
    owners = owners.with_columns(pl.when(pl.col("lane") == REAL).then(pl.col(column)).otherwise(None).alias(column)
                               for column in ("same_seed_formula", "near_integral_witness", "near_seed_slot_witness"))
    table = args.out / "owners.parquet"
    owners.write_parquet(table)
    synthetic = owners.filter(pl.col("lane") != REAL)
    oracle = owners.filter(pl.col("lane") == "corrupt_0")
    exact, total = int(oracle["raw_exact"].sum()), oracle.height
    summaries = _lane_metrics(owners)
    summary = {
        "identity": {"exact": exact, "owners": total, "required_rate": ORACLE_MIN,
                     "wilson_95": _wilson(exact, total), "passed": exact / total >= ORACLE_MIN},
        "lanes": summaries,
        "synthetic_monotonicity": _synthetic_gate(summaries),
        "real_near_paired": _paired_near(owners, locked.baseline),
        "real_near_training_gauge": owners.filter(pl.col("lane") == REAL).group_by(
            "same_seed_formula", "near_integral_witness", "near_seed_slot_witness",
        ).agg(owners=pl.len(), raw_exact=pl.col("raw_exact").sum(), projected_exact=pl.col("projected_exact").sum(),
              ).sort("same_seed_formula", "near_integral_witness", "near_seed_slot_witness").to_dicts(),
        "synthetic_bounds_and_outcomes": synthetic.group_by("dose", "seed_case", "witness_lower",
                                                            "witness_upper").agg(
            owners=pl.len(), raw_exact=pl.col("raw_exact").sum(), projected_exact=pl.col("projected_exact").sum(),
        ).sort("dose", "seed_case", "witness_lower", "witness_upper").to_dicts(),
        "oracle_strata": oracle.group_by("heavy_atom_band", "ring_band").agg(
            owners=pl.len(), raw_exact=pl.col("raw_exact").sum(), projected_exact=pl.col("projected_exact").sum(),
        ).sort("heavy_atom_band", "ring_band").to_dicts(),
    }
    summary["passed"] = all(summary[gate]["passed"]
                            for gate in ("identity", "synthetic_monotonicity", "real_near_paired"))
    receipt.write(args.out / "report.json", {
        "format": FORMAT, "panel_digest": locked.panel_digest,
        "inputs": binding["inputs"] | {"decode": receipt.file_digest(manifest)},
        "outputs": {"owners": receipt.file_digest(table)}, "summary": summary,
        "synthetic_distance": "bond edits under element-preserving bijections in the witnessed Kekule gauge",
        "synthetic_unobserved_pairs": "absent in the explicit distance witness, unknown to the model",
        "real_distance": "retrospectively choose closest signed admitted donor with packed graph-edit upper in 1–4",
        "workers": workers.report(), "scope": scope.report(), "source": receipt.source_digests(),
    })
    print(json.dumps(summary), flush=True)


def main():
    from casmi.specworld.data import check_unsealed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("decode", "read"))
    for name, path in (
        ("gate", GATE), ("tape", LOCKED / "locked-sample"), ("development", LOCKED / "locked-read"),
        ("distance", DISTANCE), ("kekule", KEKULE),
    ):
        parser.add_argument(f"--{name}", type=Path, default=path)
    parser.add_argument("--out", type=Path, required=True)
    for name in ("posterior", "checkpoint", "scores", "data-plan"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    needed = ("posterior", "checkpoint", "data_plan") + (("scores",) if args.mode == "read" else ())
    if (not os.getenv("MLQ_JOB_ID") or any(getattr(args, name) is None for name in needed)
            or min(args.batch_size, args.workers) < 1):
        parser.error("run the registered gate through its admitted job with the required artifacts")
    for name, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, name, check_unsealed(path))
    args.out.mkdir(parents=True)
    with usage.Scope(whole=True) as scope:
        (_decode if args.mode == "decode" else _read)(args, scope)


if __name__ == "__main__":
    main()
