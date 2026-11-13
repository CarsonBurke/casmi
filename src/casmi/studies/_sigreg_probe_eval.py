"""Frozen-cohort readouts for projection-head adaptation; neural work is CUDA-only.

Validation retains complete owner candidate lists. Fixed-reference correction and
role-preserving shuffled correction are readouts, not new fitted parameters.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from casmi.metric import expected_rr


def reciprocal_ranks(score: np.ndarray, keys: np.ndarray, truth: int) -> tuple[float, float, float]:
    """Expected RR@25, untruncated expected RR and midrank RR after key collapse."""
    if not np.isfinite(score).all() or len(score) != len(keys):
        raise ValueError("invalid candidate scores")
    unique, inverse = np.unique(keys, return_inverse=True)
    best = np.full(len(unique), -np.inf)
    np.maximum.at(best, inverse, score)
    true = best[unique == truth]
    if len(true) != 1:
        return 0.0, 0.0, 0.0
    other = best[unique != truth]
    above, tied = int((other > true[0]).sum()), int((other == true[0]).sum())
    rr25 = float(expected_rr(np.array([above]), np.array([tied]))[0])
    rr = float((1 / np.arange(above + 1, above + tied + 2, dtype=np.float64)).mean())
    return rr25, rr, 1 / (1 + above + 0.5 * tied)


def role_permutation(kind: np.ndarray, owner: int, valid: np.ndarray | None = None) -> np.ndarray:
    """Shuffle biases within each source role of one same-formula owner list."""
    out = np.arange(len(kind))
    rng = np.random.default_rng((0, int(owner)))
    for role in np.unique(kind):
        rows = np.flatnonzero((kind == role) & (True if valid is None else valid))
        out[rows] = rng.permutation(rows)
    return out


def summarize_validation(scores: list[np.ndarray], plan: dict, mol_hash: np.ndarray) -> dict:
    candidates, kinds, offsets = (np.asarray(plan[k]) for k in ("val_candidates", "val_kind", "val_offsets"))
    owners = np.asarray(plan["val_owner_idx"])
    usable = np.asarray(plan.get("mol_usable", np.ones(len(mol_hash), bool)))
    result = {}
    for name, roles in (("val", [0, 1]), ("val_hard", [0, 1, 3])):
        rows = []
        for score, owner in zip(scores, owners, strict=True):
            a, b = offsets[owner : owner + 2]
            kind, ids = kinds[a:b], candidates[a:b]
            if len(score) != len(ids) or not len(ids) or kind[0] != 0:
                raise ValueError("validation owner list lacks its positive")
            if np.count_nonzero(kind == 0) != 1:
                raise ValueError("validation owner list must have exactly one positive")
            if not usable[ids[0]]:
                rows.append((0.0, 0.0, 0.0))
                continue
            keep = np.isin(kind, roles) & usable[ids]
            rows.append(reciprocal_ranks(score[keep], mol_hash[ids[keep]], int(mol_hash[ids[0]])))
        rr25, rr, mid = np.asarray(rows).T if rows else (np.array([]),) * 3
        result[f"{name}_mrr"] = float(rr.mean()) if len(rr) else None
        result[f"{name}_rr25"] = float(rr25.mean()) if len(rr25) else None
        result[f"{name}_midrank_mrr"] = float(mid.mean()) if len(mid) else None
        result[f"{name}_per_spectrum_rr25"] = rr25.tolist()
        result[f"{name}_per_owner_rr25"] = [
            float(rr25[owners == owner].mean()) for owner in np.unique(owners)
        ]
    return result


def mismatch_readout(pair_scores: np.ndarray, pairs: np.ndarray) -> dict:
    """Expected pair wins, with equal mass for each available negative-source role."""
    if pair_scores.shape != (len(pairs), 2) or not np.isfinite(pair_scores).all():
        raise ValueError("invalid mismatch scores")
    win = (pair_scores[:, 0] > pair_scores[:, 1]).astype(float) + 0.5 * (
        pair_scores[:, 0] == pair_scores[:, 1]
    )
    groups = {}
    for role in np.unique(pairs[:, 3]) if len(pairs) else []:
        select = pairs[:, 3] == role
        groups[str(int(role))] = {
            "n": int(select.sum()),
            "owner_win": float(win[select].mean()),
            "ties": float((pair_scores[select, 0] == pair_scores[select, 1]).mean()),
        }
    return {
        "n": len(pairs),
        "roles": groups,
        "role_balanced_owner_win": float(np.mean([x["owner_win"] for x in groups.values()]))
        if groups
        else None,
        "definition": "OWNER versus non-equivalent DECOY/HARD under matched unrelated spectra; ties=.5",
    }


def projection_inputs(features: np.ndarray, rows: np.ndarray, chunk: int) -> np.ndarray:
    """Retain exact BF16-rounded Float32 cache values, including their exponent range."""
    if len(rows) > chunk:
        raise ValueError("projection input exceeds its static chunk")
    x = np.zeros((chunk, features.shape[1]), np.float32)
    x[: len(rows)] = features[rows]
    if not np.isfinite(x).all():
        raise ValueError("nonfinite cached projection input")
    return x


@torch.inference_mode()
def _project(module, features: np.ndarray, rows: np.ndarray, device, chunk=2048):
    """Static BF16 compiled projections; padding never enters any statistic."""

    @torch.compile(dynamic=False, fullgraph=True)
    def project(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = module(x)
            return F.normalize(raw, dim=-1).float(), raw

    dim = module.out_features
    unit = torch.empty((len(rows), dim), device=device)
    raw = torch.empty((len(rows), dim), device=device, dtype=torch.bfloat16)
    for a in range(0, len(rows), chunk):
        b = min(a + chunk, len(rows))
        x = projection_inputs(features, rows[a:b], chunk)
        u, r = project(torch.from_numpy(x).to(device))
        unit[a:b], raw[a:b] = u[: b - a], r[: b - a]
    if not torch.isfinite(unit).all() or not torch.isfinite(raw).all():
        raise ValueError("nonfinite projected features")
    return unit, raw


@torch.inference_mode()
def _hub(mol, reference, mol_hash, ref_hash, topk=32, *, details=False):
    hub = torch.zeros(len(mol), device=mol.device)
    coverage = torch.zeros(len(mol), dtype=torch.bool, device=mol.device)
    if not len(reference):
        return (hub, coverage, None) if details else (hub, coverage)
    k = min(topk, len(reference))
    saved_values = (
        torch.empty((len(mol), min(k + 1, len(reference))), device=mol.device) if details and topk else None
    )
    saved_indices = torch.empty_like(saved_values, dtype=torch.int64) if details and topk else None
    totals = torch.empty(len(mol), device=mol.device) if details and not topk else None
    counts = torch.empty(len(mol), dtype=torch.int64, device=mol.device) if details and not topk else None
    rh = torch.as_tensor(ref_hash, device=mol.device)
    mh = torch.as_tensor(mol_hash, device=mol.device)
    for a in range(0, len(mol), 256):
        b = min(a + 256, len(mol))
        with torch.autocast(mol.device.type, enabled=False):
            score = reference.float() @ mol[a:b].float().T
        valid = rh[:, None] != mh[a:b][None]
        if topk:
            top = score.masked_fill(~valid, -torch.inf).topk(min(k + int(details), len(reference)), dim=0)
            if details:
                saved_values[a:b], saved_indices[a:b] = top.values.T, top.indices.T
            values = top.values[:k]
            finite = values.isfinite()
            count = finite.sum(0)
            value = values.masked_fill(~finite, 0).sum(0) / count.clamp(min=1)
        else:
            count = valid.sum(0)
            total = score.masked_fill(~valid, 0).sum(0)
            value = total / count.clamp(min=1)
            if details:
                totals[a:b], counts[a:b] = total, count
        hub[a:b], coverage[a:b] = value, count > 0
    if details:
        if not topk:
            return hub, coverage, {"kind": "mean", "sum": totals.cpu().numpy(), "count": counts.cpu().numpy()}
        return (
            hub,
            coverage,
            {"values": saved_values.cpu().numpy(), "indices": saved_indices.cpu().numpy(), "k": k},
        )
    return hub, coverage


def leave_query_out_hub(
    ids: np.ndarray,
    reference_row: int | None,
    hub: np.ndarray,
    covered: np.ndarray,
    details: dict | None,
    *,
    query_scores=None,
    query_eligible=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove a mismatched training query from its own fixed-reference cohort."""
    if reference_row is None or details is None:
        return hub[ids], covered[ids]
    if details.get("kind") == "mean":
        if query_scores is None or query_eligible is None:
            raise ValueError("mean leave-query-out requires the query's eligible cosine scores")
        total = details["sum"][ids] - np.where(query_eligible, query_scores, 0)
        count = details["count"][ids] - query_eligible
        return total / np.maximum(1, count), count > 0
    k = details["k"]
    values, indices = details["values"][ids], details["indices"][ids]
    finite = np.isfinite(values[:, :k])
    removed = (indices[:, :k] == reference_row) & finite
    total = np.where(finite, values[:, :k], 0).sum(1) - np.where(removed, values[:, :k], 0).sum(1)
    count = finite.sum(1) - removed.sum(1)
    if values.shape[1] > k:
        replace = removed.any(1) & np.isfinite(values[:, k])
        total += np.where(replace, values[:, k], 0)
        count += replace
    return total / np.maximum(1, count), count > 0


@torch.inference_mode()
def _participation(z, input_dim: int, *, normalized=False, group_sizes=None):
    n, d = z.shape
    if not n:
        return {"n": 0, "dimension": d, "participation": None}
    # Double precision here is mathematical covariance estimation, not neural inference.
    x = z.double() - z.double().mean(0)
    eigenvalues = torch.linalg.eigvalsh(x.T @ x).clamp(min=0)
    singular = eigenvalues.sqrt()
    value = singular.sum().square() / (d * eigenvalues.sum()).clamp(min=torch.finfo(torch.float64).tiny)
    group_bound = sum(max(0, int(c) - 1) for c in group_sizes) if group_sizes is not None else n - 1
    return {
        "n": n,
        "dimension": d,
        "participation": float(value),
        "sample_ceiling": min(d, n - 1) / d,
        "group_centering_ceiling": min(d, group_bound) / d,
        "affine_prequantization_reference_ceiling": min(d, input_dim + int(normalized), group_bound) / d,
        "note": "centered singular participation; BF16 rounding can inflate an affine rank tail",
    }


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def evaluate(
    heads, spec_features: np.ndarray, mol_features: np.ndarray, plan: dict, device, *, topk=32
) -> dict:
    """Score complete validation lists and controlled pairs with current head weights."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("projection-head evaluation requires native BF16 CUDA")
    candidates, offsets, kinds = (np.asarray(plan[k]) for k in ("val_candidates", "val_offsets", "val_kind"))
    pairs = np.asarray(plan.get("mismatch_pairs", np.empty((0, 4), np.int64))).reshape(-1, 4)
    ref_rows = np.asarray(plan["ref_spec_rows"])
    val_rows = np.asarray(plan["val_spec_rows"])
    train_candidates = np.asarray(plan.get("train_candidates", np.empty((0, 0), np.int64)))
    for name, rows, maximum in (
        ("validation spectra", val_rows, len(spec_features)),
        ("reference spectra", ref_rows, len(spec_features)),
        ("mismatch spectra", pairs[:, 0], len(spec_features)),
        ("mismatch molecules", pairs[:, 1:3].reshape(-1), len(mol_features)),
    ):
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or (rows < 0).any() or (rows >= maximum).any():
            raise ValueError(f"invalid {name} indices")
    if (
        train_candidates.ndim != 2
        or train_candidates.dtype.kind not in "iu"
        or (train_candidates < -1).any()
        or (train_candidates >= len(mol_features)).any()
    ):
        raise ValueError("invalid owned participation groups")
    if (
        offsets.ndim != 1
        or not len(offsets)
        or offsets[0] != 0
        or offsets[-1] != len(candidates)
        or (np.diff(offsets) <= 0).any()
        or len(kinds) != len(candidates)
        or (candidates < 0).any()
        or (candidates >= len(mol_features)).any()
        or not np.isin(kinds, [0, 1, 3]).all()
        or len(val_rows) != len(plan["val_owner_idx"])
        or (np.asarray(plan["val_owner_idx"]) < 0).any()
        or (np.asarray(plan["val_owner_idx"]) >= len(offsets) - 1).any()
        or len(np.unique(ref_rows)) != len(ref_rows)
    ):
        raise ValueError("malformed complete validation cohort")
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        if kinds[a] != 0 or np.count_nonzero(kinds[a:b] == 0) != 1:
            raise ValueError("validation owner list must begin with exactly one positive")
    mh, sh = np.asarray(plan["mol_hash"]), np.asarray(plan["spec_hash"])
    usable = np.asarray(plan.get("mol_usable", np.ones(len(mol_features), bool)))
    if len(mh) != len(mol_features) or len(sh) != len(spec_features) or usable.shape != (len(mol_features),):
        raise ValueError("feature/identity/support metadata lengths differ")
    if np.intersect1d(ref_rows, val_rows).size or np.intersect1d(sh[ref_rows], sh[val_rows]).size:
        raise ValueError("validation identities appear in their training-reference cohort")
    groups = (
        train_candidates[
            np.linspace(0, len(train_candidates) - 1, min(256, len(train_candidates)), dtype=int)
        ]
        if len(train_candidates)
        else train_candidates
    )
    groups_flat = groups[groups >= 0]
    spec_rows = np.unique(np.r_[ref_rows, val_rows, pairs[:, 0]])
    mol_rows = np.unique(np.r_[candidates, pairs[:, 1:3].reshape(-1), groups_flat])
    spec_unit, spec_raw = _project(heads.spec_out, spec_features, spec_rows, device)
    mol_unit, mol_raw = _project(heads.mol_out, mol_features, mol_rows, device)
    sr = {int(row): i for i, row in enumerate(spec_rows)}
    mr = {int(row): i for i, row in enumerate(mol_rows)}
    reference_indices = torch.as_tensor([sr[int(i)] for i in ref_rows], device=device, dtype=torch.long)
    reference = spec_unit[reference_indices]
    hub, covered, detail = _hub(mol_unit, reference, mh[mol_rows], sh[ref_rows], topk, details=True)
    covered &= torch.as_tensor(usable[mol_rows], device=device)
    hub_np, covered_np = hub.cpu().numpy(), covered.cpu().numpy()
    scale = float(heads.scale())
    raw_scores, corrected_scores, shuffled_scores = [], [], []
    fallback = 0
    assignments, moved, changed_bias = 0, 0, 0
    bias_cache = {}

    def owner_bias(owner, query_ref=None):
        key = (int(owner), query_ref)
        if key not in bias_cache:
            a, b = offsets[owner : owner + 2]
            candidate_ids = candidates[a:b]
            local = np.array([mr[int(i)] for i in candidate_ids])
            extra = {}
            if query_ref is not None and detail is not None and detail.get("kind") == "mean":
                extra = {
                    "query_scores": (mol_unit[torch.as_tensor(local, device=device)] @ reference[query_ref])
                    .cpu()
                    .numpy(),
                    "query_eligible": sh[ref_rows[query_ref]] != mh[candidate_ids],
                }
            bias, coverage = leave_query_out_hub(local, query_ref, hub_np, covered_np, detail, **extra)
            ok = (coverage | ~usable[candidate_ids]).all()
            if not ok:
                bias = np.zeros(len(local))
            permutation = role_permutation(kinds[a:b], int(owner), usable[candidate_ids])
            bias_cache[key] = bias, bias[permutation], ok, permutation
        return bias_cache[key]

    for row, owner in zip(val_rows, np.asarray(plan["val_owner_idx"]), strict=True):
        a, b = offsets[owner : owner + 2]
        ids = np.array([mr[int(i)] for i in candidates[a:b]])
        score = (
            scale * (mol_unit[torch.as_tensor(ids, device=device)] @ spec_unit[sr[int(row)]]).cpu().numpy()
        )
        bias, shuffled_bias, available, permutation = owner_bias(owner)
        raw_scores.append(score)
        corrected_scores.append(score - scale * bias)
        shuffled_scores.append(score - scale * shuffled_bias)
        fallback += int(not available)
        assignments += len(ids)
        moved += int((permutation != np.arange(len(ids))).sum())
        changed_bias += int((bias != shuffled_bias).sum())
    mismatch = {name: np.empty((len(pairs), 2)) for name in ("raw", "corrected", "role_shuffled")}
    owner_of = {int(candidates[a]): i for i, a in enumerate(offsets[:-1])}
    reference_position = {int(row): i for i, row in enumerate(ref_rows)}
    for i, (row, true, false, role) in enumerate(pairs):
        if (
            role not in (1, 3)
            or not usable[[true, false]].all()
            or mh[true] == mh[false]
            or sh[row] in (mh[true], mh[false])
        ):
            raise ValueError("mismatched-spectrum pair violates identity/source exclusions")
        ids = np.array([mr[int(true)], mr[int(false)]])
        score = (
            scale * (mol_unit[torch.as_tensor(ids, device=device)] @ spec_unit[sr[int(row)]]).cpu().numpy()
        )
        owner = owner_of.get(int(true))
        if owner is None:
            raise ValueError("mismatch pair is outside its declared validation-owner candidate list")
        a, b = offsets[owner : owner + 2]
        false_position = np.flatnonzero(candidates[a:b] == false)
        if len(false_position) != 1:
            raise ValueError("mismatch negative is outside its validation owner")
        if kinds[a + false_position[0]] != role:
            raise ValueError("mismatch negative role differs from its validation source")
        positions = np.array([0, false_position[0]])
        bias, shuffled, _, _ = owner_bias(owner, reference_position.get(int(row)))
        mismatch["raw"][i], mismatch["corrected"][i] = score, score - scale * bias[positions]
        mismatch["role_shuffled"][i] = score - scale * shuffled[positions]
    supported_rows = np.flatnonzero(usable[mol_rows])
    mi = supported_rows[np.linspace(0, len(supported_rows) - 1, min(16384, len(supported_rows)), dtype=int)]
    participation = {
        "spec_raw": _participation(spec_raw[reference_indices], spec_features.shape[1]),
        "spec_unit": _participation(reference, spec_features.shape[1], normalized=True),
        "mol_raw": _participation(mol_raw[mi], mol_features.shape[1]),
        "mol_unit": _participation(mol_unit[mi], mol_features.shape[1], normalized=True),
    }
    residual_raw, residual_unit, sizes = [], [], []
    for group in groups:
        if group[0] < 0 or not usable[group[0]]:
            continue
        valid = np.unique(group[(group >= 0) & usable[np.maximum(group, 0)]])
        valid = valid[np.unique(mh[valid], return_index=True)[1]]
        if "mol_formula" in plan and group[0] >= 0:
            formula = np.asarray(plan["mol_formula"])
            valid = valid[(formula[valid] == formula[group[0]]).all(axis=1)]
        if len(valid) < 2:
            continue
        idx = torch.as_tensor([mr[int(i)] for i in valid], device=device)
        r, u = mol_raw[idx].double(), mol_unit[idx].double()
        residual_raw.append(r - r.mean(0))
        residual_unit.append(u - u.mean(0))
        sizes.append(len(valid))
    if sizes:
        participation["mol_owned_residual_raw"] = _participation(
            torch.cat(residual_raw), mol_features.shape[1], group_sizes=sizes
        )
        participation["mol_owned_residual_unit"] = _participation(
            torch.cat(residual_unit), mol_features.shape[1], normalized=True, group_sizes=sizes
        )
    return {
        "n_spectra": len(val_rows),
        "n_owners": len(np.unique(plan["val_owner_idx"])),
        "owner_ids": np.unique(plan["val_owner_idx"]).tolist(),
        "definition": "metric-key collapsed expected ties; val_mrr untruncated; val_rr25 capped at25; spectrum mean",
        "raw": summarize_validation(raw_scores, plan, mh),
        "corrected": summarize_validation(corrected_scores, plan, mh),
        "role_shuffled": summarize_validation(shuffled_scores, plan, mh),
        "mismatch": {name: mismatch_readout(value, pairs) for name, value in mismatch.items()},
        "reference": {
            "n": len(ref_rows),
            "topk": topk,
            "covered_molecules": int(covered.sum()),
            "molecules": len(mol_rows),
            "validation_row_fallbacks": fallback,
            "exclusion": "candidate-equivalent identities; mismatched query itself also left out",
            "role_shuffle_assignment_fraction": moved / max(1, assignments),
            "role_shuffle_changed_bias_fraction": changed_bias / max(1, assignments),
        },
        "participation": participation,
        "participation_scope": {
            "spec": "fixed complete reference cohort",
            "molecule_sample": len(mi),
            "molecule_population": len(mol_rows),
            "owned_groups": len(sizes),
            "owned_group_sizes": sizes,
        },
    }
