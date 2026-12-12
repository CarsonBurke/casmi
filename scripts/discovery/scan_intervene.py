"""Within-checkpoint interventions. Only measured TRAIN drawings can compete here."""

from __future__ import annotations

from copy import copy
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import (
    isomer_exchange,
    isomer_grade,
    panel_nested,
    scan_grade_issue,
    scan_inputs,
    scan_rows,
    scan_weights,
    weight_pairs,
)
from scripts.discovery import refit_model as runner
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def norm(tensor):
    return tensor.norm(dim=-1)


def projected(model, index, weight, paired, diagonal):
    """Change only E[x_i x_j] for distinct i,j; keep all learned weights fixed."""
    base = refit.Inverse.project(model, index, weight)
    reference = copy(model)
    reference.scan_arm = "paired"
    measured = reference.moment(*paired)
    reference.scan_arm = "diagonal"
    independent = reference.moment(*diagonal)
    left, right = model.pair(diagonal[0]).chunk(2, -1)
    pooled = (left.unsqueeze(2) * right.unsqueeze(1)).flatten(1)
    tables = {"paired": measured, "diagonal": independent, "mean": pooled}
    contributions = {k: model.gain * model.mix(v) for k, v in tables.items()}
    main = contributions[model.scan_arm]
    diff = contributions["paired"] - contributions["diagonal"]
    stats = {
        "branch_over_base": norm(main) / norm(base).clamp_min(1e-12),
        "cross_over_base": norm(diff) / norm(base).clamp_min(1e-12),
        "cross_over_branch": norm(diff) / norm(main).clamp_min(1e-12),
        "cross_over_table": norm(measured - independent) / norm(measured).clamp_min(1e-12),
        "base_branch_alignment": F.cosine_similarity(base, main),
    }
    return {"off": base, **{k: base + v for k, v in contributions.items()}}, stats


def readout(model, signal):
    h = model.encoder(signal)
    return torch.cat([40 * F.normalize(model.log_odds(h)), 24 * F.normalize(model.query(h))], dim=1)


def choices(u, v):
    return np.stack(
        (
            isomer_exchange.credit(u, v),
            ((u > 0) & (v > 0)).astype(float),
            ((u > 0).astype(float) + (v > 0)) * 0.5,
        ),
        axis=-1,
    )


def summarize(margins, name, families, use):
    components = isomer_exchange.component_labels(families[use])
    reference = margins[name][use]
    base = choices(*reference.T)
    out = {}
    for key, val in margins.items():
        trial = val[use]
        delta = trial - reference
        observed = choices(*trial.T)
        shift = observed - base
        prior = reference > 0
        action = trial > 0
        out[key] = dict(
            assigned=int((trial.sum(1) > 0).sum()),
            assigned_ties=int((trial.sum(1) == 0).sum()),
            both=int(action.all(1).sum()),
            strict=int(action.sum()),
            flips=int((prior != action).sum()),
            gained=int((~prior & action).sum()),
            lost=int((prior & ~action).sum()),
            correct=observed.mean(0).tolist(),
            margin_mean_abs=float(np.abs(trial).mean()),
            shift_mean_abs=float(np.abs(delta).mean()),
            shift_rms=float(np.sqrt(np.mean(delta**2))),
            delta95=isomer_grade.bootstrap(components, shift).tolist()
            if len(np.unique(components)) >= 20
            else None,
        )
    return dict(n=int(use.sum()), components=len(np.unique(components)), arms=out)


def quantiles(stats, use):
    return {k: np.quantile(v[use], [0.1, 0.5, 0.9]).tolist() for k, v in stats.items()}


def process_model(model, table, rows, lengths, left, right, tan, families):
    """Reuse each measurement projection on both endpoints and on every treatment."""
    count = len(lengths)
    device = rows.scans.device
    pair_owners, positions = np.unique(np.stack((left, right)), return_inverse=True)
    positions = torch.tensor(positions.reshape(2, -1), device=device)
    close = np.zeros(count, bool)
    close[pair_owners] = True
    require(len(pair_owners) == 823 and not (tan < 0.65).any(), "unexpected close support")
    ix = torch.as_tensor(pair_owners, device=device)
    candidates = model.candidate(table.fingerprints(ix))
    targets = candidates[positions[0]] - candidates[positions[1]]
    queries = {}
    summaries = []
    native_check = []
    single_check = []
    for lo in range(0, count, data.BATCH):
        sl = slice(lo, min(lo + data.BATCH, count))
        ids = torch.arange(sl.start, sl.stop, device=device)
        index, weight = table.observations(ids)
        paired = rows.batch(ids, int(lengths[sl].sum()))
        diagonal = rows.batch(ids, arm="diagonal")
        signal, stats = projected(model, index, weight.float(), paired, diagonal)
        local = np.flatnonzero(close[sl])
        pick = torch.tensor(local, device=device)
        single = torch.tensor(lengths[sl] == 1, device=device)
        single_check.append(
            (signal["paired"] - signal["diagonal"]).masked_fill(~single[:, None], 0).abs().max()
        )
        raw = signal[model.scan_arm]
        if lo == 0:
            aux = paired if model.scan_arm == "paired" else diagonal
            full, _ = model.spectrum(index, weight.float(), *aux)
            native_check.append((readout(model, raw) - full).abs().max())
        # The hidden branch is evaluated on every owner, the large output head only on endpoints.
        for kind, v in signal.items():
            q = readout(model, v[pick])
            queries.setdefault(kind, []).append(q)
        summaries.append(stats)
    metrics = {k: torch.cat([a[k] for a in summaries]).cpu().numpy() for k in summaries[0]}
    margins = {}
    encoded = {k: torch.cat(values) for k, values in queries.items()}
    signal = encoded[model.scan_arm]
    cosines = {}
    for key, q in encoded.items():
        cosines[key] = float(F.cosine_similarity(q, signal).median())
        # Form the differences in FP64 to avoid a decision from subtracting two nearly equal totals.
        u = (q[positions[0]].double() * targets.double()).sum(1)
        v = -(q[positions[1]].double() * targets.double()).sum(1)
        margins[key] = torch.stack((u, v), dim=1).cpu().numpy()
        require(np.isfinite(margins[key]).all(), "nonfinite pair margins")
    error = float(torch.stack(native_check).max())
    singles = float(torch.stack(single_check).max())
    require(error < 2e-5 and singles < 2e-5, "native replay or single-acquisition parity failed")
    return dict(
        native_error=error,
        single_signal_error=singles,
        projected=dict(
            all=quantiles(metrics, slice(None)),
            close=quantiles(metrics, close),
            multiple=quantiles(metrics, lengths >= 2),
            single=quantiles(metrics, lengths == 1),
        ),
        query_cosine=cosines,
        close=summarize(margins, model.scan_arm, families, tan >= 0.65),
        very_close=summarize(margins, model.scan_arm, families, tan >= 0.80),
    )


@torch.inference_mode()
def read():
    runner.configure()
    start = perf_counter()
    plan = panel_nested.Plan()
    models = scan_grade_issue.load(plan, scan_weights.FIT)
    inputs, _, family = data.receiver(plan)
    left, right, tan = weight_pairs.load(inputs)
    keep = tan >= 0.65
    left, right, tan = left[keep], right[keep], tan[keep]
    require(len(tan) == 441, "wrong role or drawing")
    families = np.column_stack((family[left], family[right]))
    release = scan_rows.load().for_fit(plan.rows(0))
    require(release.sha256 == scan_grade_issue.RECEIVER, "unbound measured scans")
    rows = scan_inputs.Rows(release, inputs.spectra.owners, "cuda")
    lengths = np.diff(release.owner_offsets)
    table = data.Device(inputs)
    result = dict(
        upload_s=perf_counter() - start,
        fit=scan_weights.FIT,
        pairs=weight_pairs.PIN,
        role=inputs.binding,
        reader=data.digest(__file__),
        allow_promotion=False,
    )
    for name, model in models.items():
        t = perf_counter()
        result[name] = process_model(model, table, rows, lengths, left, right, tan, families)
        result[name]["seconds"] = perf_counter() - t
    return dict(
        result,
        elapsed_s=perf_counter() - start,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = read()
    result.update(process=usage.process(), scope=scope.report())
    scan_weights.publish("interventions", result)
    print("Measured scan interventions", result["elapsed_s"], result["reserved_gib"], result["process"])
