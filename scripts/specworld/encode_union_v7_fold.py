"""Encode signed formula lanes with a checked V7 complement checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import locked
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_feedback_verify import snapshot
from scripts.editsearch.c3_formula_predict import FORMAT as PREDICTION_FORMAT
from scripts.frag_physics.roster import Inputs
from scripts.path_ion_full.audit import V4_CORPUS
from scripts.specworld.formula_picker_fit import DOSE_FORMAT as FORMULA_RECIPE
from scripts.specworld.formula_picker_oof import FORMAT as RECIPIENT_FORMAT
from scripts.specworld.pack_substructure_v2 import SCANS
from scripts.specworld.substructure_families import BITS, CANDIDATE_L2_SCALE
from scripts.specworld.substructure_families import FORMAT as MODEL_FORMAT
from scripts.specworld.substructure_fold_roles import FORMAT as FOLD_FORMAT
from scripts.specworld.substructure_fold_roles import V7_PASSES, family_routes, read_fold
from scripts.specworld.train_substructure_v2 import resident_inputs

FORMAT = "casmi-specworld-v7-recipient-slopes-v1"
SCAN_FIELDS = ("mz", "weight", "adduct", "ce", "pmz", "polarity")
BATCH = 192
PART_QUERIES = 5 * BATCH
PREFIX = 5
WEIGHTS = "query-weights.npy"
WRONG_WEIGHTS = "query-weights-wrong.npy"
TRAINING_FORMULA_POLICY = "signed-v4-owner-formula-training-only"


def _load(path, inputs, expected=None):
    return json.loads(inputs.bind(check_unsealed(path), expected).read_text())


def _array(path, inputs, expected):
    return np.load(inputs.bind(check_unsealed(path), expected), mmap_mode="r", allow_pickle=False)


def issue_lanes(queries: pl.DataFrame, ranks: pl.DataFrame, *, formula_limit: int = PREFIX) -> pl.DataFrame:
    """Validate a complete measured roster and an optional blind prefix per query."""
    if not 1 <= formula_limit <= PREFIX:
        raise ValueError("formula limit is outside the signed top-five prefix")
    qids = queries["qid"]
    lanes = ranks.select("qid", "formula", "rank", "posterior")
    if (qids.dtype != pl.Int64 or qids.null_count() or qids.is_duplicated().any() or not qids.is_sorted()
            or lanes.schema != {"qid": pl.Int64, "formula": pl.String, "rank": pl.UInt32, "posterior": pl.Float64}
            or any(lanes.null_count().row(0)) or lanes.select("qid", "formula").is_duplicated().any()
            or lanes.join(queries.select("qid"), on="qid", how="anti").height):
        raise ValueError("formula lanes must be unique and address the signed physical recipients")
    lanes = lanes.sort("qid", "rank")
    if lanes.filter(
        ~pl.col("rank").is_between(1, PREFIX)
        | (pl.col("rank") != pl.col("formula").cum_count().over("qid"))
        | (pl.col("formula").str.len_chars() == 0)
        | ~pl.col("posterior").is_between(0., 1.)
        | ~pl.col("posterior").is_finite()
        | (pl.col("posterior").diff().over("qid") > 1e-12)
        | (pl.col("posterior").sum().over("qid") > 1 + 1e-12)
    ).height:
        raise ValueError("invalid frozen formula prefix")
    if formula_limit != PREFIX:
        lanes = lanes.filter(pl.col("rank") <= formula_limit)
    return lanes.rename({"rank": "formula_rank", "posterior": "formula_posterior"})


def training_lanes(queries, routes, fold, role_info, inputs):
    """Bind one measured formula per V4 training owner on its own complement."""
    route_path = check_unsealed(routes / "manifest.json")
    inputs.bind(route_path, role_info["inputs"][str(route_path)])
    _, keys = family_routes(route_path.parent, inputs)
    owners = keys.filter(fold=fold).select("qid").sort("qid")
    if not owners.equals(queries.select("qid")):
        raise ValueError("training formulas require every owner of exactly the signed V4 fold")
    corpus_dir = check_unsealed(V4_CORPUS)
    corpus = _load(corpus_dir / "manifest.json", inputs, role_info["binding"])
    formulas = pl.read_parquet(
        inputs.bind(corpus_dir / "members.parquet", corpus["outputs"]["members.parquet"]),
        columns=["mol_id", "formula"],
    ).rename({"mol_id": "qid"})
    ranks = owners.join(formulas, on="qid", how="left", validate="1:1", maintain_order="left").with_columns(
        rank=pl.lit(1, dtype=pl.UInt32),
        posterior=pl.lit(1.0, dtype=pl.Float64),
    )
    return issue_lanes(queries, ranks, formula_limit=1)


def recipient_views(queries, scan_ids, view, donors, active, owner):
    """Reconcile first-view scan ordinals and withhold donor owners from the recipient fold."""
    if (view.ndim != 2 or view.shape[1] != SCANS or donors.shape != (len(view), 8)
            or owner.shape != scan_ids.shape or active.ndim != 1
            or (active < 0).any() or (active >= len(view)).any() or (np.diff(active) <= 0).any()):
        raise ValueError("invalid checked V7 view or owner geometry")
    fit = np.zeros(len(view), dtype=bool)
    fit[active] = True
    held = np.flatnonzero(~fit)
    if len(held) != len(queries):
        raise ValueError("signed recipient roster does not cover the complete V7 held complement")
    selected, context = view[held], donors[held]
    if ((selected[:, 0] <= 0).any() or (selected < 0).any() or (selected >= len(scan_ids)).any()
            or (context < 0).any() or (context >= len(scan_ids)).any()):
        raise ValueError("recipient views address invalid resident acquisitions")
    row, col = np.nonzero(selected)
    selected_scans = selected[row, col]
    donor_owners = owner[context[context > 0]]
    if (not np.array_equal(owner[selected_scans], held[row]) or (donor_owners < 0).any()
            or (donor_owners >= len(view)).any() or not fit[donor_owners].all()):
        raise ValueError("recipient or donor exposures cross the checked owner roles")
    spectra = queries["spectra"]
    actual = spectra.explode(empty_as_null=False)
    if (spectra.null_count() or actual.null_count() or actual.is_duplicated().any()
            or not np.array_equal(spectra.list.len().to_numpy(), np.bincount(row, minlength=len(held)))
            or not np.array_equal(scan_ids[selected_scans], actual.to_numpy())):
        raise ValueError("recipient raw spectra disagree with the exact checked V7 first view")
    return selected, context


def partner_positions(queries, swaps):
    """Keep unavailable partners absent and verify the exact one-to-one paired subset."""
    qids = queries["qid"]
    if not swaps["qid"].equals(qids) or swaps.schema["swap_qid"] != qids.dtype or qids.min() < 0:
        raise ValueError("wrong-spectrum roster must cover the same physical recipients")
    partners = swaps["swap_qid"].fill_null(-1).to_numpy()
    matched = partners >= 0
    qid = qids.to_numpy()
    indices = np.searchsorted(qid, partners[matched])
    if ((partners < -1).any() or swaps.filter(pl.col("swap_qid") < 0).height
            or (indices >= len(qid)).any() or not np.array_equal(qid[indices], partners[matched])
            or not np.array_equal(partners[indices], qid[matched]) or (qid[matched] == partners[matched]).any()):
        raise ValueError("wrong-spectrum partners must be reciprocal, independent queries in the same fold")
    positions = np.full(len(qid), -1, dtype=np.int64)
    positions[matched] = indices
    return positions


def _checkpoint(teachers: Path, fold: int, scope: dict, pack: dict, extra: dict, inputs: Inputs):
    """Verify the fold-safe, scratch-initialized training chain and load its last EMA."""
    from scripts.specworld.pack_substructure_v5 import BATCH as FIT_BATCH

    previous = None
    for stage, limits in (("v3", {4}), ("v5", {4}), ("v6", {4, 6}), ("v7", {V7_PASSES})):
        folder = teachers / str(fold) / stage
        seal = _load(folder / "checked.json", inputs)
        fit = _load(folder / "fit.json", inputs, seal["fit"])
        model_path = inputs.bind(check_unsealed(folder / "ema.pt"), seal["checkpoint"])
        epochs = fit["epochs_completed"]
        steps = (scope["fit_owners"] + FIT_BATCH - 1) // FIT_BATCH * epochs
        if (seal["scope"] != scope or fit["fold_scope"] != scope or seal["parent"] != previous
                or fit.get("warmstart") != previous or epochs not in limits
                or fit["fit_binding"] != pack["binding"] or fit["extra_families"] != extra
                or fit.get("arm") != (None if stage == "v3" else f"listwise-{stage}")
                or fit["format"] != MODEL_FORMAT or fit["bits"] != BITS or fit["steps"] != steps
                or fit["owner_visits"] != scope["fit_owners"] * epochs):
            raise ValueError(f"V7 {stage} checkpoint ancestry crosses its held complement")
        previous = seal["checkpoint"]
    if (not fit.get("candidate_l2") or fit["role_receipt"] != scope["manifest"]
            or fit["treatment"]["l2_score_scale"] != CANDIDATE_L2_SCALE
            or fit["adduct_vocab"] != pack["vocab"]):
        raise ValueError("checkpoint is not the checked native V7 endpoint")
    return model_path, fit, previous


def admit(
    recipients, prediction, formula_teacher, resident, targets, roles, checked, teachers, fold,
    *, swap=False, formula_limit=PREFIX, training_routes=None,
):
    if training_routes is not None and (swap or prediction is not None or formula_teacher is not None
                                        or formula_limit != 1):
        raise ValueError("training formulas require one right-view lane with no blind formula inputs")
    if training_routes is None and (prediction is None or formula_teacher is None):
        raise ValueError("blind formulas require the signed prediction and its fit receipt")
    inputs = Inputs()
    roles_path = roles / "manifest.json"
    role_info = _load(roles_path, inputs)
    independent = _load(checked, inputs)
    role_stamp = inputs.digests[str(roles_path)]
    pack = _load(resident / "pack.json", inputs, role_info["pack"])
    extra = _load(targets / "extra.json", inputs)
    if (role_info["format"] != FOLD_FORMAT or independent["format"] != FOLD_FORMAT
            or pack["format"] != 1 or pack["binding"]["corpus"] != role_info["binding"]):
        raise ValueError("unsupported or mismatched resident and paired V7 roles")
    views_path = check_unsealed(Path(role_info["views"]["path"]))
    scope, active, views, read, _ = read_fold(roles, fold, resident, pack, extra)
    if any(independent["folds"][str(fold)].get(k) != value for k, value in scope.items()):
        raise ValueError("recipient teacher requires the independently checked V7 fold")
    donors = read(f"{fold}/donors.npy")
    if len(views) != V7_PASSES or donors.shape != (*views.shape[:2], 8):
        raise ValueError("invalid resident first-view geometry")
    inputs.bind(roles / str(fold) / "owner.npy", role_info["outputs"][f"{fold}/owner.npy"])
    inputs.bind(roles / str(fold) / "donors.npy", role_info["outputs"][f"{fold}/donors.npy"])
    inputs.bind(views_path, role_info["views"]["digest"])

    roster = _load(recipients / "manifest.json", inputs)
    fold_file = f"fold{fold}.parquet"
    expected = roster["outputs"][fold_file]
    if (roster["format"] != RECIPIENT_FORMAT or roster["inputs"][str(roles_path)] != role_stamp
            or snapshot(check_unsealed(Path(roster["raw"]))) != roster["physical"]):
        raise ValueError("formula recipients do not bind the exact V7 acquisition roster")
    queries = pl.read_parquet(inputs.bind(recipients / fold_file, expected["digest"]), columns=["qid", "spectra"])
    if len(queries) != expected["owners"] or queries["spectra"].list.len().sum() != expected["scans"]:
        raise ValueError("formula prefix changed the complete signed recipient denominator")
    if training_routes is None:
        lanes = blind_lanes(queries, prediction, formula_teacher, roster, expected, fold, formula_limit, inputs)
    else:
        lanes = training_lanes(queries, training_routes, fold, role_info, inputs)
    ids = _array(resident / "scan_ids.npy", inputs, pack["files"]["scan_ids"])
    owner = _array(resident / "owner.npy", inputs, pack["files"]["owner"])
    selected, context = recipient_views(queries, ids, views[0], donors[0], active, owner)
    partner = None
    roster_columns = queries.select("qid")
    if swap:
        seal = _load(recipients / "swap.json", inputs)
        expected_fold = next(part for part in seal["counts"] if part["fold"] == fold)
        swaps = pl.read_parquet(inputs.bind(check_unsealed(recipients / "swap.parquet"), seal["output"]))
        swaps = swaps.filter(pl.col("fold") == fold).select("qid", "swap_qid").sort("qid")
        partner = partner_positions(queries, swaps)
        paired = partner >= 0
        if (seal["inputs"][str(recipients / "manifest.json")] != inputs.digests[str(recipients / "manifest.json")]
                or seal["inputs"][str(recipients / fold_file)] != expected["digest"]
                or seal["physical"] != roster["physical"] or expected_fold["owners"] != len(queries)
                or expected_fold["matched"] != int(paired.sum())
                or not np.array_equal(selected[paired] > 0, selected[partner[paired]] > 0)):
            raise ValueError("wrong-spectrum partners changed the signed first-view acquisition positions")
        roster_columns = swaps
    target_files = {name: inputs.bind(check_unsealed(resident / f"{name}.npy"), pack["files"][name])
                    for name in (*SCAN_FIELDS, "target")}
    target_files["extra"] = inputs.bind(check_unsealed(targets / "extra-targets.npy"), extra["file"])
    path, fit, stamp = _checkpoint(teachers, fold, scope, pack, extra, inputs)
    from casmi.specworld import substructure, training, trunk
    from scripts.specworld import substructure_data, train_substructure_v2

    for code in (substructure, training, trunk, substructure_data, train_substructure_v2):
        inputs.bind(Path(code.__file__))
    source = inputs.digests | {str(Path(__file__).resolve()): receipt.file_digest(Path(__file__))}
    plan = {
        "format": FORMAT, "scope": scope, "checkpoint": stamp, "inputs": source, "bits": BITS, "view": "right",
        "queries": len(queries), "formula_lanes": len(lanes), "precision": "bf16-forward-float32-residual",
        "paired_queries": int((partner >= 0).sum()) if partner is not None else None,
        "wrong_policy": "partner peaks and donors; fixed recipient formula, precursor, adduct and CE"
        if swap else None,
    }
    if formula_limit != PREFIX:
        plan["formula_limit"] = formula_limit
    if training_routes is not None:
        plan["formula_policy"] = TRAINING_FORMULA_POLICY
    return roster_columns, lanes, (owner, selected, context, target_files), (path, fit), partner, plan


def blind_lanes(queries, prediction, formula_teacher, roster, expected, fold, formula_limit, inputs):
    prefix = _load(prediction / "prediction.json", inputs)
    teacher = _load(formula_teacher / "manifest.json", inputs, prefix["inputs"]["fit"])
    winner = teacher["config"]["winner"]
    inputs.bind(check_unsealed(formula_teacher / f"{winner}.txt"), prefix["inputs"]["coef"])
    if (prefix["config"]["format"] != PREDICTION_FORMAT or prefix["config"]["prefix"] != PREFIX
            or prefix["config"]["queries"] != expected["owners"] or prefix["inputs"]["query_roster"] != expected["digest"]
            or prefix["config"]["physical"] != roster["physical"]
            or teacher["config"]["recipe"] != FORMULA_RECIPE or teacher["config"]["held_fold"] != fold
            or teacher["config"]["initializer"] is not None
            or teacher["inputs"]["family_routes"] not in roster["inputs"].values()
            or prefix["inputs"]["coef"] != teacher["outputs"][f"{winner}.txt"]):
        raise ValueError("formula prefix does not bind a guarded teacher and its exact V7 recipients")
    issued = pl.read_parquet(inputs.bind(prediction / "queries.parquet", prefix["outputs"]["queries.parquet"]),
                             columns=["qid"])
    ranks = pl.read_parquet(inputs.bind(prediction / "ranks.parquet", prefix["outputs"]["ranks.parquet"]),
                            columns=["qid", "formula", "rank", "posterior"])
    if not queries.select("qid").equals(issued) or len(ranks) != prefix["config"]["rows"]:
        raise ValueError("formula prefix changed the complete signed recipient denominator")
    return issue_lanes(queries, ranks, formula_limit=formula_limit)


def _compact_bank(owner, views, donors, files, device):
    """Upload only recipient and donor acquisitions and donor structures used in this pass."""
    import torch

    scans = np.union1d(np.r_[0, views.ravel()], donors)
    donor_owners = np.unique(owner[donors[donors > 0]])
    local_owner = np.zeros(len(scans), dtype=np.int64)
    donor_scans = np.unique(donors[donors > 0])
    local_owner[np.searchsorted(scans, donor_scans)] = 1 + np.searchsorted(donor_owners, owner[donor_scans])
    bank = {"owner": torch.from_numpy(local_owner).to(device)}
    targets = np.zeros((1 + len(donor_owners), BITS // 8), dtype=np.uint8)
    populated = 0
    for name in ("target", "extra"):
        fp = np.load(files[name], mmap_mode="r", allow_pickle=False)
        targets[1:, populated:populated + fp.shape[1]] = fp[donor_owners]
        populated += fp.shape[1]
    if populated != BITS // 8:
        raise ValueError("wrong expanded donor fingerprint width")
    bank["target"] = torch.from_numpy(targets).to(device)
    for name in SCAN_FIELDS:
        array = np.load(files[name], mmap_mode="r", allow_pickle=False)
        out = torch.empty((len(scans), *array.shape[1:]), dtype=torch.from_numpy(array[:0].copy()).dtype, device=device)
        for start in range(0, len(scans), 8192):
            rows = scans[start:start + 8192]
            out[start:start + len(rows)].copy_(torch.from_numpy(array[rows]))
        bank[name] = out
    tensors = tuple(torch.from_numpy(np.searchsorted(scans, rows)).to(device) for rows in (views, donors))
    return bank, *tensors


def _observed_inputs(bank, recipient_view, peak_view, context_donors):
    """Keep recipient acquisition metadata and replace only peak and analog evidence."""
    spec, bits = resident_inputs(bank, peak_view, context_donors)
    return replace(spec, scan_adduct=bank["adduct"][recipient_view].long(), scan_ce=bank["ce"][recipient_view],
                   scan_pmz=bank["pmz"][recipient_view], scan_polarity=bank["polarity"][recipient_view].long()), bits


def _encode_parts(owner, views, donors, files, lanes, positions, query_ids, model_state, partner):
    import torch

    from casmi.specworld.contracts import SpecWorldConfig
    from casmi.specworld.substructure import SubstructureTrunk
    from casmi.specworld.training import compile_objective, training_device
    from scripts.specworld.substructure_data import formula_features

    device = training_device()
    model_path, fit = model_state
    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    if any(payload.get(name) != fit[name] for name in
           ("fit_binding", "extra_families", "adduct_vocab", "config", "candidate_l2", "fold_scope", "role_receipt")):
        raise ValueError("V7 checkpoint metadata differs from its fit receipt")
    model = SubstructureTrunk(SpecWorldConfig(**fit["config"]), n_adducts=len(fit["adduct_vocab"]),
                              bits=BITS, aligned_donors=True).eval().to(device)
    model.load_state_dict(payload["model"])
    del payload
    bank, views, donors = _compact_bank(owner, views, donors, files, device)
    formulas = lanes["formula"].unique(maintain_order=True)
    formula_bank = torch.from_numpy(formula_features(formulas)).to(device)
    ids = dict(zip(formulas, range(len(formulas)), strict=True))
    lane_formula = torch.from_numpy(np.asarray([ids[name] for name in lanes["formula"]], np.int32)).to(device)
    def read_context(recipient, peak_view, donor):
        spec, bits = _observed_inputs(bank, recipient, peak_view, donor)
        state = model(spec)
        return model.bit_context(state.h_query, state.analog_support, spec.analog_valid, bits)

    def read_lanes(context, row, formula):
        return model.bit_logits_from_context(tuple(part[row] for part in context), formula_bank[formula])[1]

    context_fn = compile_objective(read_context, buckets=1)
    lane_fn = compile_objective(read_lanes, buckets=1)
    axis = torch.arange(BATCH, device=device)
    lane_pos = torch.from_numpy(positions).to(device)

    @torch.inference_mode()
    def encode(first, end, wrong=False):
        lane_indices = np.arange(first, end)
        if wrong:
            lane_indices = lane_indices[partner[positions[lane_indices]] >= 0]
        values = torch.full((end - first, BITS), torch.nan, dtype=torch.float32, device=device)
        selected_pos = positions[lane_indices]
        owners = np.unique(selected_pos)
        rows = torch.from_numpy(np.searchsorted(query_ids, owners)).to(device)
        measured = (torch.from_numpy(np.searchsorted(query_ids, partner[owners])).to(device) if wrong else rows)
        issued_indices = torch.from_numpy(lane_indices).to(device)
        for a in range(0, len(rows), BATCH):
            b = min(a + BATCH, len(rows))
            lower = np.searchsorted(selected_pos, owners[a])
            upper = np.searchsorted(selected_pos, owners[b - 1], side="right")
            selected = (axis + a).clamp_max(b - 1)
            query_rows, peak_rows = rows[selected], measured[selected]
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                context = context_fn(views[query_rows], views[peak_rows], donors[peak_rows])
                local = torch.from_numpy(owners[a:b]).to(device)
                for left in range(lower, upper, BATCH):
                    right = min(left + BATCH, upper)
                    index = issued_indices[(axis + left).clamp_max(right - 1)]
                    location = torch.searchsorted(local, lane_pos[index])
                    logits = lane_fn(context, location, lane_formula[index])[:right - left]
                    if wrong:
                        values[index[:right - left] - first] = logits
                    else:
                        values[left:right].copy_(logits)
        return values.cpu().numpy()

    return encode


def part_plan(queries, lanes, rows_per_part=PART_QUERIES):
    positions = np.searchsorted(queries["qid"].to_numpy(), lanes["qid"].to_numpy()).astype(np.int64)
    parts = []
    for start in range(0, len(queries), rows_per_part):
        stop = min(start + rows_per_part, len(queries))
        first, end = np.searchsorted(positions, (start, stop))
        parts.append((start, stop, int(first), int(end)))
    return positions, parts


def _write_part(path, record, lanes, weights, wrong=None):
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as scratch:
        stage = Path(scratch)
        started = time.perf_counter()
        lanes.write_parquet(stage / "lanes.parquet")
        np.save(stage / WEIGHTS, weights, allow_pickle=False)
        names = ("lanes.parquet", WEIGHTS)
        if wrong is not None:
            np.save(stage / WRONG_WEIGHTS, wrong, allow_pickle=False)
            names += (WRONG_WEIGHTS,)
        result = record | {"outputs": {name: receipt.file_digest(stage / name) for name in names}}
        if "profile" in record:
            result["profile"] = record["profile"] | {"write_and_digest_s": time.perf_counter() - started}
        receipt.write(stage / "part.json", result)
        stage.rename(path)
    return result


def _read_part(path, expected, lanes, *, paired=False):
    record = json.loads((path / "part.json").read_text())
    if any(record.get(k) != value for k, value in expected.items()):
        raise ValueError(f"resume part has a different input binding: {path.name}")
    names = ("lanes.parquet", WEIGHTS, WRONG_WEIGHTS) if paired else ("lanes.parquet", WEIGHTS)
    if set(record["outputs"]) != set(names):
        raise ValueError(f"resume part has a different output schema: {path.name}")
    for name in names:
        if receipt.file_digest(path / name) != record["outputs"][name]:
            raise ValueError(f"resume part is corrupt: {path.name}/{name}")
    if (not pl.read_parquet(path / "lanes.parquet").equals(lanes)
            or any(not _is_weight_matrix(path / name, len(lanes)) for name in names[1:])):
        raise ValueError(f"resume part has different lane ordering or shape: {path.name}")
    return record


def _is_weight_matrix(path, count):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    return array.shape == (count, BITS) and array.dtype == np.float32


def _check_wrong_weights(weights, present):
    for start in range(0, len(weights), BATCH):
        block = weights[start:start + BATCH]
        live = present[start:start + BATCH]
        if not np.array_equal(np.isfinite(block), np.broadcast_to(live[:, None], block.shape)):
            raise ValueError("wrong V7 residuals differ from signed partner support")
        if np.isinf(block).any():
            raise ValueError("wrong V7 residuals cannot contain infinities")


def encode(
    recipients, prediction, formula_teacher, resident, targets, roles, checked, teachers, fold, out,
    *, swap=False, formula_limit=PREFIX, profile_parts=None, training_routes=None,
):
    import torch

    from casmi.cuda_graph import use_blocking_sync

    if not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("V7 recipient encoding needs mlq and gpuscope admission")
    paths = map(check_unsealed, (recipients, resident, targets, roles, checked, teachers, out))
    recipients, resident, targets, roles, checked, teachers, out = paths
    prediction, formula_teacher, training_routes = (
        check_unsealed(path) if path is not None else None for path in (prediction, formula_teacher, training_routes)
    )
    out.mkdir(exist_ok=True, parents=True)
    with locked(out / ".lock"), usage.Scope() as usage_scope:
        started = time.perf_counter()
        queries, lanes, bank, model, partner, plan = admit(
            recipients, prediction, formula_teacher, resident, targets, roles, checked, teachers, fold, swap=swap,
            formula_limit=formula_limit, training_routes=training_routes,
        )
        positions, parts = part_plan(queries, lanes)
        numbered = range(len(parts))
        profiling = profile_parts is not None
        if profiling:
            if not profile_parts or len(set(profile_parts)) != len(profile_parts) or any(
                number not in numbered for number in profile_parts
            ):
                raise ValueError("profile needs distinct existing query-part ordinals")
            numbered = sorted(profile_parts)
            if all(parts[number][2] == parts[number][3] for number in numbered):
                raise ValueError("profile needs a part with formula lanes to initialize the production bank")
            plan["profile_parts"] = numbered
        plan["queries_per_part"] = PART_QUERIES
        plan_path = out / "plan.json"
        if plan_path.is_file():
            if json.loads(plan_path.read_text()) != plan:
                raise ValueError("resume cannot substitute a checkpoint, formula tape or physical input")
        else:
            queries.write_parquet(out / "queries.parquet")
            receipt.write(plan_path, plan)
        if not pl.read_parquet(out / "queries.parquet").equals(queries):
            raise ValueError("the sealed output roster changed")
        plan_digest = receipt.file_digest(plan_path)
        parts_dir = out / "parts"
        parts_dir.mkdir(exist_ok=True)
        complete = []
        compute = None
        setup_s = time.perf_counter() - started
        bank_s = None
        for number in numbered:
            start, stop, first, end = parts[number]
            path = parts_dir / f"{number:06d}"
            record = {"plan": plan_digest, "number": number, "folder": str(path.relative_to(out)),
                      "query_start": start, "query_stop": stop, "lane_start": first, "lane_stop": end}
            part = lanes.slice(first, end - first)
            if path.exists():
                complete.append(_read_part(path, record, part, paired=swap))
                continue
            if first == end:
                empty = np.empty((0, BITS), dtype=np.float32)
                complete.append(_write_part(path, record, part, empty, empty if swap else None))
                continue
            if compute is None:
                use_blocking_sync()
                # Retain the rows which will be encoded on this attempt, including missing parts after a restart.
                need = np.zeros(len(queries), dtype=bool)
                for i, (_, _, f, e) in enumerate(parts):
                    # The profile includes the full production bank, even when only a few parts are scored.
                    if profiling or not (parts_dir / f"{i:06d}").exists():
                        need[positions[f:e]] = True
                if swap:
                    matches = partner[need]
                    need[matches[matches >= 0]] = True
                owner, views, donors, files = bank
                started = time.perf_counter()
                compute = _encode_parts(owner, views[need], donors[need], files, lanes, positions,
                                        np.flatnonzero(need), model, partner)
                bank_s = time.perf_counter() - started
            started = time.perf_counter()
            weights = compute(first, end)
            right_s = time.perf_counter() - started
            if weights.dtype != np.float32 or not np.isfinite(weights).all():
                raise ValueError("nonfinite V7 formula residuals")
            wrong = None
            wrong_s = None
            if swap:
                started = time.perf_counter()
                wrong = compute(first, end, wrong=True)
                wrong_s = time.perf_counter() - started
                _check_wrong_weights(wrong, partner[positions[first:end]] >= 0)
            if profiling:
                record["profile"] = {
                    "right_s": right_s, "wrong_s": wrong_s,
                    "wrong_lanes": int((partner[positions[first:end]] >= 0).sum()) if swap else None,
                }
            complete.append(_write_part(path, record, part, weights, wrong))
            del weights, wrong
        sealed = plan | {"parts": complete, "plan": plan_digest,
                         "outputs": {"queries.parquet": receipt.file_digest(out / "queries.parquet")}}
        manifest = out / ("profile.json" if profiling else "manifest.json")
        if manifest.is_file():
            result = json.loads(manifest.read_text())
            if any(result.get(key) != value for key, value in sealed.items()):
                raise ValueError("the completed V7 recipient seal differs from its parts")
        else:
            result = sealed | {"usage": usage_scope.report(),
                               "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30
                               if compute is not None else None}
            if profiling:
                result["profile"] = {"admit_and_plan_s": setup_s, "checkpoint_and_full_bank_s": bank_s}
            receipt.write(manifest, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recipients", "resident", "targets", "roles", "checked", "teachers", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, help="the signed blind formula prefix")
    parser.add_argument("--formula-teacher", type=Path, help="the prefix's guarded fit")
    parser.add_argument("--training-routes", type=Path,
                        help="condition on one signed owner formula on V4 training folds only")
    parser.add_argument("--fold", type=int, choices=range(4), required=True)
    parser.add_argument("--swap", action="store_true", help="also encode the signed wrong-spectrum control")
    parser.add_argument("--formula-limit", type=int, choices=range(1, PREFIX + 1),
                        help="keep the signed blind prefix or one lane under training routes")
    parser.add_argument("--part", type=int, action="append", dest="profile_parts",
                        help="profile a real query part in a separate output directory without sealing the fold")
    options = parser.parse_args()
    if options.formula_limit is None:
        options.formula_limit = 1 if options.training_routes is not None else PREFIX
    result = encode(**vars(options))
    print(json.dumps({key: result[key] for key in ("scope", "queries", "formula_lanes", "usage", "peak_vram_gib")}),
          flush=True)


if __name__ == "__main__":
    main()
