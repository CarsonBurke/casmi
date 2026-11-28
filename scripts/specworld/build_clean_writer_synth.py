"""Simulate Writer V5's admitted synthetic prior with the signed Forward cascade."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi import receipt, usage
from casmi.aligned import synth as native_synth
from casmi.aligned.pack import ROLE_TRAIN, WriterPack
from casmi.aligned.synth import (
    FAILURES,
    FORMULA,
    NO_ROW,
    OK,
    PENDING,
    TOP_ITEMS,
    TRUNCATED,
    UNUSABLE,
    Conditions,
    Gathered,
    GraphRecords,
    PackedRecords,
    Results,
    Simulation,
    adduct_lines,
    compact,
    draw_conditions,
    fit_shape,
    open_arrays,
    precursor_mz,
    prior_graph_rows,
    save_whole,
)
from casmi.chem import ELEMENT_MASSES
from casmi.compile_cache import grant
from casmi.cuda_graph import use_expandable_segments
from casmi.e2s.isomers import STORE as ISOMER_STORE
from casmi.forward import model as forward_model
from casmi.forward.data import I_O, ITEMS
from casmi.forward.likelihood import scatter_lse
from casmi.forward.model import INDEX_FIELDS, ForwardConfig, ForwardModel
from casmi.forward.refit import signed
from casmi.forward.train import TrainConfig, make_collator
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.structure.graph import HeapStrings, graph_cache
from scripts.aligned import build_synth_analog_index
from scripts.aligned.build_synth_v4_clean import select_target_rows
from scripts.aligned.build_synth_v5_clean import ADDUCT_MIX
from scripts.fwd_cascade.train import checked_endpoint
from scripts.path_ion_full.audit import open_audit

FORMAT = "casmi-writer-v5-v4-synthetic-v1"
DEFAULT_TEACHER = Path("runs/forward/v4-cascade-normuon")
DEFAULT_AUDIT = Path("data/tmp/path_ion_full_20261126/audit.json")
TEACHER_SHA = "f6bc19850481ab8b46c29cc65816e1f1a4742702b9f3343c1b8f93c66b15a7be"
AUDIT_SHA = "d8a259944a2681eb9e31eeb9c765c6a9b9378c0b899af7db8b6521b45db3f7ec"
PANELS = {"w1": 2750, "h1": 156, "np500": 500}
CONDITIONS, TOP, SEED = 3, 96, 20261126
OUTPUTS = frozenset({
    "rows.npy", "state.npy", "ok.npy", "present.npy", "eligible.npy",
    "cond_source.npy", "cond_adduct.npy", "cond_energies.npy", "cond_ce.npy",
    "cond_pmz.npy", "adduct_line.npy", "c_at.npy", "c_ion_mz.npy", "c_ion_logp.npy",
    "heavy_np_focus_rows.npy", "skeletons.npy",
})
ION_INPUTS = frozenset({
    "tok_feat", "tok_kind", "tok_mol", "pair_code", "mol_tok", "mol_atoms",
    "chunk_row", "frag_lo", "frag_hi", "frag_base", "frag_mol", "frag_cuts", "frag_cut_bonds",
    "frag_formula", "bond_tok", "bond_u", "bond_feat", "formula_vec",
    "adduct_id", "lib_id", "domain_id", "mode", "ce", "precursor_mz",
    "row_spec", "pair_frag", "pair_row",
})


def item_distribution(row_logits: torch.Tensor, item_valid: torch.Tensor,
                      row_spec: torch.Tensor, spectra: int) -> torch.Tensor:
    """The normalized, gate-free portion of the forward likelihood."""
    valid = ((item_valid[:, None] >> torch.arange(ITEMS, device=row_logits.device)) & 1) != 0
    logit = row_logits.float().masked_fill(~valid, -torch.inf)
    logz = scatter_lse(torch.logsumexp(logit, dim=-1), row_spec, spectra)
    return logit - logz.nan_to_num(neginf=0.0)[row_spec, None]


class PeakFreeEmission(nn.Module):
    """Run the signed item head with acquisition and fragment tensors only."""

    def __init__(self, model: ForwardModel, adduct_map: np.ndarray):
        super().__init__()
        self.model = model
        self.register_buffer("adduct_map", torch.as_tensor(adduct_map, dtype=torch.int64), persistent=False)

    def forward(self, packed: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = {k: packed[k].long() if k in INDEX_FIELDS else packed[k] for k in ION_INPUTS}
        batch["adduct_id"] = self.adduct_map[batch["adduct_id"]]
        logits, _, _, _ = self.model._ion_logits(batch)
        return {"log_item": item_distribution(logits, packed["item_valid"], batch["row_spec"],
                                              packed["spec_valid"].shape[0])}


def _record_rows(graph_rows: np.ndarray) -> np.ndarray:
    """Look up already enumerated fragments by the selected database drawing."""
    ids = np.full(len(graph_rows), -1, dtype=np.int64)
    # The database prefix in the graph store uses the isomer store's exact drawing order.
    heap = HeapStrings(np.load(ISOMER_STORE / "smiles_heap.npy", mmap_mode="r"),
                       np.load(ISOMER_STORE / "smiles_off.npy", mmap_mode="r"))
    keep = np.flatnonzero(graph_rows >= 0)
    if len(keep):
        smiles = pl.Series("smiles", [heap[int(row)] for row in graph_rows[keep]])
        found = smiles.to_frame().join(mol_cache().found(smiles), on="smiles", how="left", maintain_order="left")
        ids[keep] = found["row"].fill_null(-1).to_numpy()
    return ids


class CachedRecords:
    """Reuse exact drawn fragment records, computing uncached ones from packed atoms."""

    def __init__(self, drawn: GraphRecords, record_rows: np.ndarray):
        self.drawn, self.record_rows = drawn, record_rows
        self.store = None

    def __call__(self, units: np.ndarray):
        rows = self.record_rows[units]
        miss = np.flatnonzero(rows < 0)
        result = [None] * len(units)
        if len(miss):
            for i, record in zip(miss, self.drawn(units[miss]), strict=True):
                result[i] = record
        hits = np.flatnonzero(rows >= 0)
        if len(hits) and self.store is None:
            self.store = MolStore(mol_cache())
        for i in hits[np.argsort(rows[hits], kind="stable")]:
            record = self.store.record(int(rows[i]))
            if record.status == 2:
                result[i] = None, UNUSABLE
                continue
            # One zero-cut fragment is the full connected drawing's formula.
            full = record.frag_formula[record.frag_cuts == 0]
            expected = self.drawn.formula[self.drawn.formula_row[units[i]]]
            if len(full) != 1 or not np.array_equal(record.formulas[full[0]], expected):
                result[i] = None, FORMULA
            else:
                result[i] = record, OK if record.status == 0 else TRUNCATED
        return result


def _teacher_binding():
    saved, run = checked_endpoint(DEFAULT_TEACHER, DEFAULT_AUDIT)
    audit = open_audit(DEFAULT_AUDIT)
    if (run["checkpoint"]["sha256"] != TEACHER_SHA or run["guard"]["sha256"] != AUDIT_SHA
            or {p: row["owners"] for p, row in audit["held"]["panels"].items()} != PANELS
            or any(audit["overlap"].values())):
        raise ValueError("the Forward teacher lacks the required outer-label and acquisition-copy exclusion")
    return saved, {"checkpoint": run["checkpoint"], "audit": run["guard"], "step": saved["step"],
                   "held": audit["held"], "overlap": audit["overlap"], "monoisotopic": True,
                   "fit_scans": run["distinct_scans"], "peak_free": True}


def _roles(path: Path) -> dict:
    from scripts.aligned.writer_v5_v4_roles import open_roles

    return open_roles(path)


def _draws(pack: WriterPack, spectra: SpectrumStore, adduct_order: list[str],
           counts: np.ndarray) -> tuple[np.ndarray, dict[str, int], np.ndarray]:
    if any(name not in adduct_order for name, _ in ADDUCT_MIX):
        raise ValueError("the Forward teacher omits a Writer V5 synthesis adduct")
    train = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
    train = train[(np.asarray(pack.s_role) & ROLE_TRAIN) != 0]
    if (not len(train) or train.min() < 0 or train.max() >= len(spectra.adduct_id)
            or len(np.unique(train)) != len(train)):
        raise ValueError("the guarded Writer measurement roster does not address unique raw acquisitions")
    adducts = spectra.adducts
    adduct_map = np.asarray([adduct_order.index(a) if a in adduct_order else -1 for a in adducts.names])
    has_energy = np.isfinite(spectra.ce[train, 0])
    source_adduct = spectra.adduct_id[train]
    pools = [train[has_energy & (source_adduct == adducts.names.index(name))] for name, _ in ADDUCT_MIX]
    sizes = {name: len(pool) for (name, _), pool in zip(ADDUCT_MIX, pools, strict=True)}
    if min(sizes.values()) < 200:
        raise ValueError(f"the guarded condition recipe has too few acquisitions: {sizes}")
    chosen = draw_conditions(pools, [weight for _, weight in ADDUCT_MIX],
                             adducts.water[np.maximum(spectra.adduct_id, 0)], counts[:, I_O], CONDITIONS,
                             np.random.default_rng([SEED, 1]))
    if (adduct_map[spectra.adduct_id[chosen]] < 0).any():
        raise ValueError("an acquisition adduct is outside the Forward checkpoint vocabulary")
    return chosen, sizes, adduct_map


def open_synth(roles: Path, synth: Path) -> dict:
    """Reopen only a complete store bound to the Writer roles and signed Forward endpoint."""
    _roles(roles)
    proof = json.loads((synth / "build.json").read_text())
    teacher = proof["teacher"]
    if (proof["format"] != FORMAT or proof["profile"] or proof["pending"] != 0 or proof["present"] <= 0
            or proof["roles"] != receipt.file_digest(roles / "roles.json")
            or teacher["checkpoint"]["sha256"] != TEACHER_SHA or teacher["audit"]["sha256"] != AUDIT_SHA
            or not teacher["overlap"] or any(teacher["overlap"].values()) or not teacher["peak_free"]
            or set(proof["outputs"]) != OUTPUTS):
        raise ValueError("the Writer synthetic store is incomplete or uses unqualified roles or weights")
    signed(DEFAULT_TEACHER / "ema_fixed.pt", teacher["checkpoint"])
    signed(DEFAULT_AUDIT, teacher["audit"])
    signed(synth / "plan.json", proof["plan"])
    for name, digest in proof["outputs"].items():
        signed(synth / name, digest)
    return proof


def open_synth_analog(roles: Path, synth: Path, index: Path) -> dict:
    """Verify the index draws from the two qualified physical banks only."""
    from scripts.aligned.writer_v5_v4_analogs import open_analog_receipt

    source = open_synth(roles, synth)
    open_analog_receipt(roles)
    proof = json.loads((index / "meta.json").read_text())
    if (proof["format"] != build_synth_analog_index.V4_FORMAT
            or proof["roles"] != source["roles"] or proof["rows"] != source["rows"]
            or proof["pack_cohort_sha256"] != source["pack_cohort_sha256"]
            or proof["synth_build_digest"] != receipt.file_digest(synth / "build.json")
            or proof["analog_guard_digest"] != receipt.file_digest(roles / "analog" / "meta.json")
            or not proof["audit"] or any(proof["audit"].values())
            or set(proof["outputs"]) != set(build_synth_analog_index.INDEX_FILES)):
        raise ValueError("the synthetic analog index uses unqualified targets or donors")
    for name, digest in proof["outputs"].items():
        signed(index / name, digest)
    return proof


def build_analog(roles: Path, synth: Path, out: Path, workers: int) -> None:
    from scripts.aligned.writer_v5_v4_analogs import open_analog_receipt

    source = open_synth(roles, synth)
    open_analog_receipt(roles)
    out.mkdir(parents=True, exist_ok=False)
    args = SimpleNamespace(pack=roles / "pack", synth=synth, analog=roles / "analog",
                           guard_keys=roles / "forbidden_keys.npy", out=out,
                           workers=workers, non_np_lib_sample=100_000, selftest=False)
    build_synth_analog_index.build(args, v4_roles=source["roles"])


def _save_input(path: Path, data: np.ndarray) -> None:
    if path.exists():
        if not np.array_equal(np.load(path, mmap_mode="r"), data, equal_nan=True):
            raise ValueError(f"a resumed simulation has different input rows: {path.name}")
    else:
        save_whole(path, data)


def _finish(out: Path, rows: np.ndarray, arrays: dict, pack: WriterPack, masses: np.ndarray) -> dict:
    state = np.asarray(arrays["state"])
    ok = (state == OK) | (state == TRUNCATED)
    present = (arrays["ion_mz"][:, :, 0] > 0) & ok[:, None]
    eligible = np.zeros(len(pack.prior_held), dtype=np.bool_)
    eligible[rows[present.any(1)]] = True
    if (eligible & np.asarray(pack.prior_held)).any():
        raise ValueError("a prohibited prior drawing entered the completed synthetic store")
    focus = rows[present.any(1) & np.asarray(pack.prior_np)[rows] & (masses >= 450)]
    for name, value in (("ok", ok), ("present", present), ("eligible", eligible), ("heavy_np_focus_rows", focus)):
        save_whole(out / f"{name}.npy", value)
    compact(out, arrays, present)
    return {"rows": len(rows), "prior_rows": len(eligible), "eligible_count": int(eligible.sum()),
            "heavy_np_focus_count": len(focus), "present": int(present.sum()), "ok": int(ok.sum()),
            "pending": int((state == PENDING).sum()), "truncated_to_two_cuts": int((state == TRUNCATED).sum()),
            "not_simulated": {name: int((state == code).sum()) for code, name in FAILURES.items()}}


def build(args, scope) -> dict:
    _roles(args.roles)
    pack = WriterPack(args.roles / "pack")
    spectra = SpectrumStore()
    saved, teacher = _teacher_binding()
    colors = saved["config"]["adducts"]
    formula = pack.prior_formula
    rows = select_target_rows(pack, 140_000, 80_000, SEED)
    if args.profile_rows:
        rows = np.sort(np.random.default_rng([SEED, 3]).choice(rows, size=args.profile_rows, replace=False))
    if np.asarray(pack.prior_held)[rows].any():
        raise ValueError("the target registry contains a blocked Writer prior row")
    counts = np.asarray(formula[rows])
    chosen, pool_sizes, adduct_map = _draws(pack, spectra, colors, counts)
    cond_adduct = spectra.adduct_id[chosen].astype(np.int16)
    lines = adduct_lines(spectra.adducts)
    masses = counts.astype(np.float64) @ ELEMENT_MASSES
    cond_pmz = precursor_mz(lines, cond_adduct, masses[:, None])
    cond_energies = spectra.ce[chosen].astype(np.float32)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("rows", rows), ("cond_source", chosen), ("cond_adduct", cond_adduct),
        ("cond_pmz", cond_pmz), ("cond_ce", cond_energies[..., 0]),
        ("cond_energies", cond_energies), ("adduct_line", lines),
    ):
        _save_input(out / f"{name}.npy", data)
    cache = graph_cache()
    graph_row = prior_graph_rows(pack.path, rows)
    database = cache.root / "database.json"
    isomers = ISOMER_STORE / "meta.json"
    prefix, catalogue = (json.loads(path.read_text()) for path in (database, isomers))
    if (prefix["store_build"] != catalogue["build"] or prefix["rows"] != catalogue["rows"]
            or graph_row.max(initial=-1) >= prefix["rows"]):
        raise ValueError("the drawn graph cache does not bind the selected catalogue rows")
    allowed = graph_row >= 0
    source_skeletons = np.load(ISOMER_STORE / "skel.npy", mmap_mode="r")
    skeletons = np.zeros(len(graph_row), dtype=source_skeletons.dtype)
    skeletons[allowed] = source_skeletons[graph_row[allowed]]
    _save_input(out / "skeletons.npy", skeletons)
    plan = {"format": FORMAT, "roles": receipt.file_digest(args.roles / "roles.json"), "teacher": teacher,
            "drawn_cache": cache.generation(), "graph_rows": receipt.frame_digest(pl.DataFrame({"row": graph_row})),
            "catalogue": receipt.file_digest(isomers), "graph_catalogue_prefix": receipt.file_digest(database),
            "conditions": CONDITIONS, "top": TOP, "profile": bool(args.profile_rows),
            "pack_cohort_sha256": pack.guard["cohort_sha256"], "adduct_pool_sizes": pool_sizes,
            "adduct_mix": dict(ADDUCT_MIX),
            "source": {"producer": receipt.file_digest(Path(__file__)),
                       "native_simulation": receipt.file_digest(Path(native_synth.__file__)),
                       "forward": receipt.file_digest(Path(forward_model.__file__))}}
    plan_path = out / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("the existing simulation is bound to a different source, teacher or role plan")
    receipt.write(plan_path, plan)

    arrays = open_arrays(out, len(rows), CONDITIONS, TOP)
    state = arrays["state"]
    state[(state == PENDING) & (graph_row < 0)] = NO_ROW
    todo = np.flatnonzero(state == PENDING)
    sim = None
    loop_start = time.monotonic()
    shape_receipt = None
    cached_rows = None
    if len(todo):
        cfg = ForwardConfig(**saved["config"]["model"])
        model = ForwardModel(cfg)
        model.load_state_dict(saved["weights"])
        wrapper = PeakFreeEmission(model, adduct_map).to("cuda").eval()
        domains, sources = spectra.domain_id[chosen].reshape(-1), spectra.lib_id[chosen].reshape(-1)
        conditions = Conditions(spectra.adducts, cond_adduct.reshape(-1), cond_pmz.reshape(-1),
                                Gathered(spectra.ce, chosen.reshape(-1)), sources, domains)
        record_rows = _record_rows(graph_row[todo])
        cached_rows = int((record_rows >= 0).sum())
        physical = np.where(record_rows >= 0, record_rows, graph_row[todo])
        order = np.lexsort((physical, record_rows < 0))
        todo, record_rows = todo[order], record_rows[order]
        source = CachedRecords(GraphRecords(cache.root, graph_row[todo], formula, rows[todo]), record_rows)
        spectra_n = np.full(len(todo), CONDITIONS, np.int64)
        tcfg = TrainConfig(model=cfg, pair_budget=args.pair_budget, workers=args.workers)
        shape = replace(fit_shape(source, spectra_n, tcfg, args.pair_budget), peak_feats=0)
        shape_receipt = asdict(shape)
        dataset = PackedRecords(source, todo * CONDITIONS, spectra_n, make_collator(conditions, shape, tcfg))
        sim = Simulation(wrapper, tcfg, dataset, spectra.adducts, args.workers, TOP_ITEMS, TOP)
        results = Results(arrays, CONDITIONS)
        for owner, status, mz, logp, failures in sim:
            results.add(owner, status, mz, logp, failures)
            if results.held >= args.flush_conditions:
                results.flush()
            if sim.batches % 200 == 0:
                print(json.dumps({"steps": sim.batches, "conditions": sim.spectra, "elapsed_s": time.monotonic() - loop_start,
                                  "submitted_s": sim.gpu_s}), flush=True)
            if args.minutes and time.monotonic() - loop_start > 60 * args.minutes:
                break
        results.flush()
    loop_seconds = time.monotonic() - loop_start
    counts = _finish(out, rows, arrays, pack, masses)
    outputs = {name: receipt.file_digest(out / name) for name in sorted(OUTPUTS)}
    timing = np.asarray(sim.neural_readback_ms[2:]) if sim is not None else np.zeros(0)
    return plan | counts | {"outputs": outputs, "plan": receipt.file_digest(plan_path), "shape": shape_receipt,
                            "adduct_counts": dict(Counter(spectra.adducts.names[i] for i in cond_adduct.reshape(-1))),
                            "loop_seconds": loop_seconds, "cached_fragment_rows": cached_rows,
                            "gpu_seconds_with_sync": sim.gpu_s if sim is not None else 0.0,
                            "device_readback_warm_ms_p50": float(np.median(timing)) if len(timing) else None,
                            "device_readback_warm_ms_p95": float(np.quantile(timing, 0.95)) if len(timing) else None,
                            "batches": sim.batches if sim is not None else 0,
                            "occupied_shape": {key: int(value) for key, value in zip(sim.WORK, sim.work, strict=True)}
                            if sim is not None else {},
                            "simulated_conditions": sim.spectra if sim is not None else 0,
                            "gpu_reserved_gib": torch.cuda.max_memory_reserved() / usage.GIB,
                            "mass_at_rank": sim.mass_at_rank() if sim is not None else None,
                            "scope": scope.report()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile-rows", type=int, default=0)
    parser.add_argument("--pair-budget", type=int, default=240_000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--flush-conditions", type=int, default=160_000)
    parser.add_argument("--minutes", type=float, default=0)
    parser.add_argument("--synth-analog-for", type=Path, help="build the CPU analog index for this complete store")
    args = parser.parse_args()
    if (not os.getenv("MLQ_JOB_ID") or not 0 <= args.workers <= grant() or args.profile_rows < 0
            or args.pair_budget < 1 or args.flush_conditions < CONDITIONS or args.minutes < 0):
        parser.error("run simulation or indexing with its registered mlq allocation")
    args.roles, args.out = check_unsealed(args.roles), check_unsealed(args.out)
    if args.synth_analog_for:
        build_analog(args.roles, check_unsealed(args.synth_analog_for), args.out, max(1, args.workers))
        return
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Writer synthesis requires a native BF16 device")
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proof_path = args.out / "build.json"
        previous = json.loads(proof_path.read_text()) if proof_path.exists() else None
        if previous and not previous["pending"]:
            if previous["profile"]:
                parser.error("the requested simulation profile is already complete")
            report = open_synth(args.roles, args.out)
        else:
            with usage.Scope(whole=True) as scope:
                report = build(args, scope)
            receipt.write(proof_path, report)
        if not report["pending"]:
            for name in ("ion_mz.npy", "ion_logp.npy"):
                (args.out / name).unlink(missing_ok=True)
    print(json.dumps({k: report[k] for k in ("rows", "present", "pending", "gpu_seconds_with_sync", "gpu_reserved_gib",
                                            "mass_at_rank", "scope")}), flush=True)


if __name__ == "__main__":
    main()
