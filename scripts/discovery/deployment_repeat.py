"""Independent production-only fits of the repeat-aware ion likelihood.

Use an immutable common order for objective comparisons. Never issue a FIT
teacher or read a control outcome. The strict FIT model is a frozen comparator
in a separate outcome-free score release, never an initialization.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import chem, usage
from casmi.inverse import (
    cleavage_environment,
    cleavage_features,
    cleavage_pack,
    cleavage_two_features,
    cleavage_two_pack,
    ion_hazard,
    path_fast,
    path_fused,
    path_kernels,
    path_ops,
    path_reader,
    yield_reader,
)
from scripts.discovery import (
    cleavage_base,
    cleavage_fit,
    deployment_release,
    deployment_targets,
    event_fit,
    path_reader_fit,
    refit_model,
    rel_issue,
    rel_reader_data,
    yield_reader_fit,
)
from scripts.discovery import (
    deployment_mix as mix,
)
from scripts.discovery import (
    deployment_mix_plan as planning,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_deployment_repeat_20261212")
PATH = "e2958ed80812fcdc72bde0599b24318aaf2977fc4884bb5428e2dc97e91068eb"
LABELS = "7522721a812608a513394f6606baf2b119f746a66817619d2ce428ef3c451ed8"
BASELINE = "6a22030c494c2027fe3c4ae48086ce4af538481d1114a3a276a8bd6d694464a9"
EPOCHS, BATCH, METRICS = yield_reader_fit.EPOCHS, yield_reader_fit.BATCH, yield_reader_fit.METRICS
ARMS = ("supplement", "mixed", "balanced", "dual")
TRIAL = sys.modules[__name__]
POLICY = dict(deployment_only=True, allow_evaluation=False, allow_promotion=False, affected_by_contact=True)


def binding(path_pin):
    require(path_pin == PATH, "invalid geometry receipt")
    modules = (
        chem,
        cleavage_base,
        cleavage_fit,
        cleavage_environment,
        cleavage_features,
        cleavage_pack,
        cleavage_two_features,
        cleavage_two_pack,
        ion_hazard,
        path_fast,
        path_fused,
        path_kernels,
        path_ops,
        path_reader,
        yield_reader,
        yield_reader_fit,
        path_reader_fit,
        deployment_release,
        deployment_targets,
        event_fit,
        refit_model,
        data,
        rel_issue,
        rel_reader_data,
        mix,
        planning,
        planning.mixing,
        planning.path,
        planning.supplemental_labels,
    )
    return dict(
        **POLICY,
        schema="casmi.deployment.repeat.fit.v1",
        roles=["fit", planning.path.source.ROLE],
        measurements=deployment_release.SHA,
        truth=deployment_targets.SHA,
        menu=deployment_targets.MENU,
        path=path_pin,
        labels=LABELS,
        offset_fit=cleavage_base.FIT,
        fit_labels=cleavage_fit.TARGET_SHA,
        reader="repeat",
        optimizer="AdamW",
        decay=0.025,
        batch=BATCH,
        epochs=EPOCHS,
        arms=list(ARMS),
        producer=data.digest(__file__),
        modules={x.__name__: data.digest(x.__file__) for x in modules},
    )


def populations(formula):
    require(
        formula.ndim == 2
        and formula.shape[1] == len(chem.ELEMENTS)
        and formula.dtype.kind in "ui"
        and (formula >= 0).all()
        and formula.any(axis=1).all(),
        "invalid atom inventory",
    )
    free = formula[:, chem.ELEMENT_INDEX["N"]] == 0
    rich = free & (formula[:, chem.ELEMENT_INDEX["O"]] >= 4)
    return dict(all=np.ones(len(formula), bool), nitrogen_free=free, oxygen_rich=rich, complement=~rich)


def balance(formula):
    """Geometric mean of empirical and equal stratum mass, in CE units per owner."""
    rich = populations(formula)["oxygen_rich"]
    n = int(rich.sum())
    require(0 < n < len(rich), "missing exposure stratum")
    weights = np.where(rich, np.sqrt((len(rich) - n) / n), 1.0)
    weights *= len(rich) / weights.sum()
    return weights.astype(np.float32)


def selection(source, formula, rows, targets):
    """Describe the selected owners without reading any unapproved outcomes."""
    size = (source.bridge.index > 0).sum(axis=1)
    require(
        len(formula) == len(size)
        and len(rows) == len(targets)
        and (size[rows] > 1).all()
        and ((targets >= 0) & (targets < size[rows])).all(),
        "bad exposure",
    )
    result = {}
    rr = {}
    for name in ("joint", "transfer"):
        all_scores = getattr(source.offsets, name)
        q = all_scores[rows, targets, None]
        better = (all_scores[rows] > q).sum(axis=1)
        ties = (all_scores[rows] == q).sum(axis=1)
        require((ties >= 1).all() and np.isfinite(q).all(), "bad assigned offset")
        rr[name] = 1.0 / (1 + better + (ties - 1) * 0.5)
    for name, mask in populations(formula).items():
        selected = mask[rows]
        result[name] = dict(
            raw=int(mask.sum()),
            no_offer=int((mask & (size == 0)).sum()),
            one_offer=int((mask & (size == 1)).sum()),
            multiple_miss=int((mask & (size > 1)).sum() - selected.sum()),
            selected=int(selected.sum()),
            selected_slots=int(size[rows][selected].sum()),
            selected_midrank_rr={
                key: float(v[selected].mean()) if selected.any() else None for key, v in rr.items()
            },
        )
    return result


def audit(initial):
    left, right = initial.inputs
    p = initial.proof
    require(
        p["all"] == [70902, 70662]
        and p["selected"] == [64302, 63190]
        and p["order"] == "30486db73788daea0454a1fef843c6db6eea3c2719bf4067131610547ddeea37"
        and p["index"] == "92d95046ba10e243913e9f0248438d7d142c4a7077718f5473f3e6cb996717a0"
        and p["formula"] == "f1a9dbc3a5d802a632472aa1adf2231a0c6b1dc78dcc2e70f4f6c45177137be9"
        and p["include_inactive"] is False
        and p["labels"] == LABELS
        and right.menu.sha256 == deployment_targets.MENU
        and right.sha256 == p["receipt"]
        and p["fit_labels"] == cleavage_fit.TARGET_SHA
        and all(p[k] == v for k, v in planning.path.source.POLICY.items()),
        "not the authorized mixed source",
    )
    full = planning.composition(left, right, (np.arange(len(left)), np.arange(len(right))))
    audit = {}
    start, chosen = 0, 0
    for x, rows in zip(initial.inputs, initial.slots.picks, strict=True):
        f = full[start : start + len(x)]
        sl = slice(chosen, chosen + len(rows))
        require(np.array_equal(f[rows], initial.composition[sl]), "formula selection differs")
        audit[x.menu.role] = selection(x, f, rows, initial.targets[sl])
        start += len(x)
        chosen += len(rows)
    require(audit[right.menu.role]["oxygen_rich"]["selected"] == 1702, "wrong oxygen-rich supply")
    return audit


def objective(arm, prior, delta, target, active, weights=None):
    """All losses operate on exactly the same finite offer set, including the neutral view."""
    logits = prior + delta
    if arm in ("mixed", "supplement"):
        return cleavage_fit.objective(logits, target, active)
    keep = active & (target < logits.shape[1])
    chosen = torch.where(keep, target, 0)
    nll = F.cross_entropy(logits, chosen, reduction="none")
    if arm == "balanced":
        nll = weights * nll
    elif arm == "dual":
        neutral = delta.masked_fill(~torch.isfinite(prior), -torch.inf)
        nll = 0.5 * (nll + F.cross_entropy(neutral, chosen, reduction="none"))
    else:
        raise ValueError("unknown likelihood objective")
    top = logits.argmax(1) == chosen
    return torch.stack((torch.where(keep, nll, 0).sum(), (top & keep).sum(), keep.sum()))


def make(arm):
    require(arm in ARMS, "unknown production fit")
    return yield_reader.Reader("repeat")


def measure(net, arm, table, ids, cap, target, active):
    args = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*args, table.neighbors[ids])
    weights = table.weights[ids] if arm == "balanced" else None
    sums = objective(arm, table.prior[ids], delta, target, active, weights)
    return sums, args[0][0].overflow | args[3].batch.overflow


def schedule(table, arm, profile):
    require(arm in ("supplement", "mixed"), "unexpected reschedule")
    first = table.n_fit if arm == "supplement" else 0
    ids, valid, cap = table.reschedule(epochs=EPOCHS, batch=BATCH, fit_weight=float(first == 0))
    owners = np.arange(first, len(table))
    require(
        ids.shape == valid.shape == (EPOCHS, (len(owners) + BATCH - 1) // BATCH, BATCH)
        and ids.dtype == np.int32
        and valid.dtype == bool
        and (ids >= first).all()
        and (ids < len(table)).all()
        and all(np.array_equal(np.sort(i[v]), owners) for i, v in zip(ids, valid, strict=True)),
        "wrong training exposure",
    )
    targets = table.targets
    if first:
        targets = targets.clone()
        targets[:first] = table.store.width
    rates = refit_model.learning_rates(ids.shape[0] * ids.shape[1]).reshape(ids.shape[:2])
    keep = (slice(0, 2), slice(0, 48)) if profile else slice(None)
    device = tuple(rel_reader_data.upload(np.ascontiguousarray(x[keep])) for x in (ids, valid, rates))
    return targets, device, cap, {**table.proof, "learning_rates": data.sha(rates)}


def run(path_pin, profile, expected=None):
    cfg = binding(path_pin)
    if not profile:
        require(expected["binding"] == cfg and expected["profile"] is True, "unreviewed profile")
    refit_model.configure()
    start = perf_counter()
    initial = planning.prepare(path_pin, LABELS, epochs=EPOCHS, batch=BATCH)
    exposure = audit(initial)
    print("Exposure", json.dumps(exposure), flush=True)
    prepared = perf_counter()
    table = mix.Table.from_prepared(initial)
    del initial
    table.neighbors = yield_reader.cache(table.peaks)
    weights = balance(table.composition)
    rich = populations(table.composition)["oxygen_rich"]
    table.weights = rel_reader_data.upload(weights)
    weighting = dict(
        sha256=data.sha(weights),
        loss_fraction=float(weights[rich].sum(dtype=np.float64) / len(weights)),
        effective_owners=float(len(weights) ** 2 / (weights.astype(np.float64) ** 2).sum()),
    )
    require(
        torch.isfinite(table.neighbors).all().item() and (table.targets < table.store.width).all().item(),
        "nonfinite inputs or missed answer",
    )
    torch.cuda.synchronize()
    ready = perf_counter()
    print("Physical", prepared - start, ready - prepared, torch.cuda.memory_allocated() / 2**30, flush=True)
    states, reports, proofs = {}, {}, {}
    for arm in ARMS:
        if arm in ("supplement", "mixed"):
            targets, device, cap, proof = schedule(table, arm, profile)
        proofs[arm] = proof
        if not profile:
            require(
                proofs[arm] == expected["inputs"][arm]
                and expected["weighting"] == weighting
                and expected["selection"] == exposure,
                "profile mismatch",
            )
        states[arm], reports[arm] = event_fit.train(TRIAL, table, targets, device, cap, arm, profile)
        require(all(torch.isfinite(v).all().item() for v in states[arm].values()), "nonfinite parameters")
    require(cfg == binding(path_pin), "source changed during fitting")
    stats = dict(
        binding=cfg,
        inputs=proofs,
        weighting=weighting,
        selection=exposure,
        reports=reports,
        profile=profile,
        prepare_s=prepared - start,
        upload_s=ready - prepared,
        elapsed_s=perf_counter() - start,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    return states, stats


def read(root, pin):
    return json.loads(rel_issue._read(root / "receipt.json", pin, 1 << 20))


def save(root, states, doc):
    require(not root.exists() and root.resolve() == root.absolute(), "occupied or indirect release")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        path = Path(tmp)
        if not doc["profile"]:
            torch.save(states, path / "weights.pt")
            doc["weights"] = data.digest(path / "weights.pt")
        (path / "receipt.json").write_text(json.dumps(doc, sort_keys=True, allow_nan=False) + "\n")
        path.rename(root)
    print("Release", root, data.digest(root / "receipt.json"), flush=True)


def models(pin):
    root = ROOT / "fit"
    doc = read(root, pin)
    profile = read(ROOT / "profile", doc["profile_pin"])
    cfg = binding(doc["binding"]["path"])
    require(
        doc["profile"] is False
        and profile["profile"] is True
        and doc["binding"] == profile["binding"] == cfg
        and doc["inputs"] == profile["inputs"]
        and doc["weighting"] == profile["weighting"]
        and doc["selection"] == profile["selection"],
        "untrusted deployment fit",
    )
    raw = rel_issue._read(root / "weights.pt", doc["weights"], 64 << 20)
    states = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    require(tuple(states) == ARMS, "different readers")
    nets = {}
    for arm, state in states.items():
        p = doc["inputs"][arm]
        n = sum(p["counts"])
        report = doc["reports"][arm]
        require(
            report["steps"] == EPOCHS * ((n + BATCH - 1) // BATCH) and report["reached"] == [n] * EPOCHS,
            "missing deployment steps",
        )
        net = make(arm)
        net.load_state_dict(state)
        nets[arm] = net.eval().cuda()
    return nets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["profile", "fit"])
    parser.add_argument("--path", required=True)
    parser.add_argument("--profile-pin")
    args = parser.parse_args()
    profile = args.mode == "profile"
    require(profile == (args.profile_pin is None), "full run requires a profile pin")
    expected = None if profile else read(ROOT / "profile", args.profile_pin)
    with usage.Scope() as scope:
        states, doc = run(args.path, profile, expected)
    print(usage.process(), scope.report(), flush=True)
    doc["profile_pin"] = args.profile_pin
    save(ROOT / args.mode, states, doc)


if __name__ == "__main__":
    main()
