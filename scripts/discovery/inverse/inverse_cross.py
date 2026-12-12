"""Isolate inverse readout and bit width on frozen historical search and writer offers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import refit
from scripts.discovery import (
    choice_observations,
    common_e,
    panel_nested,
    refit_model,
    round_grade_issue,
)
from scripts.discovery import (
    inverse_live_issue as source,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    refit_model_grade as joint,
)
from scripts.discovery import (
    refit_model_history as history,
)
from scripts.discovery import (
    refit_model_history_issue as stage,
)
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_inverse_cross_20261212")
HISTORY = "8b75967f0838d714cee7841d60e71b18e7c955fe174c855d6b5b255bb7a0c56c"
EXISTING = "e01d023823ab3359a6120dce0d0c16a6b9e7776f6db27e76623819cb299a5e9f"
MODELS = (*history.ARMS, "joint_wide", "catalogue")
CONTRASTS = [
    ("joint_m2", "v4_m2"),
    ("joint_wide", "v4_wide"),
    ("joint_wide", "joint_m2"),
    ("v4_wide", "v4_m2"),
    ("catalogue", "joint_wide"),
    ("v4_m2", "spec2fp"),
    ("catalogue", "spec2fp"),
    ("catalogue_raw", "catalogue_explicit"),
    *((a + "_embedding", a + "_explicit") for a in (*MODELS, "spec2fp")),
]


def contrast_scores(model, heads, bits, owner, drawing):
    """Exact native score plus each of the two parts, on the requested rows."""
    v, w = heads
    if isinstance(model, history.StageA):
        molecule = model.encode_mol_fp(bits)
        code = (v[owner].clamp(-9.21, 9.21) * bits[drawing]).sum(1) * model.nb_scale() * model.alpha_nb()
        latent = (w[owner] * molecule[drawing]).sum(1) * model.tau_joint()
        return dict(total=code + latent, explicit=code, embedding=latent)
    candidate = model.candidate(bits)
    products = v[owner] * candidate[drawing]
    return dict(
        total=products.sum(1),
        explicit=products[:, : bits.shape[1]].sum(1),
        embedding=products[:, bits.shape[1] :].sum(1),
        raw=(w[owner].clamp(-9.21, 9.21) * bits[drawing]).sum(1),
    )


@torch.inference_mode()
def score(models, projection, device="cuda", *, chunk=4096):
    projection.validate()
    require(chunk > 0 and all(not m.training for m in models.values()), "invalid scoring mode")
    n = len(projection.owners)
    table = data.Device(
        data.Inputs(projection, np.empty((n, 0), np.uint8), np.zeros(n, np.int64), {}), device
    )
    index, val = table.observations(torch.arange(n, device=device))
    heads = {k: m.spectrum(index, val.float()) for k, m in models.items()}
    order = np.argsort(projection.drawing, kind="stable")
    edges = np.searchsorted(projection.drawing[order], np.arange(0, len(projection.bits) + chunk, chunk))
    gather = torch.as_tensor(projection.drawing[order], device=device)
    owner = torch.as_tensor(projection.owner[order], device=device)
    packed = torch.as_tensor(projection.bits, device=device)
    result = {}
    for i, part in enumerate(packed.split(chunk)):
        slots = slice(edges[i], edges[i + 1])
        bits = refit.unpack(part, table.shifts).float()
        for name, model in models.items():
            width = history.M2 if name.endswith("_m2") else bits.shape[1]
            terms = contrast_scores(
                model, heads[name], bits[:, :width], owner[slots], gather[slots] - i * chunk
            )
            for label, v in terms.items():
                if label == "raw" and name != "catalogue":
                    continue
                key = name if label == "total" else f"{name}_{label}"
                if key not in result:
                    result[key] = torch.empty(len(order), device=device)
                result[key][slots] = v
    out = {}
    for name, x in result.items():
        values = np.empty(len(order), np.float32)
        values[order] = x.cpu().numpy()
        require(np.isfinite(values).all(), "nonfinite predictions")
        out[name] = values
    return out


def binding():
    return dict(
        code=data.digest(__file__),
        live=data.digest(source.__file__),
        features=source.FEATURES,
        history=HISTORY,
        joint=joint.FIT,
        control=source.CONTROL,
        slots=common_e.SLOTS,
        promotion=False,
    )


def issue():
    refit_model.configure()
    plan = panel_nested.Plan()
    x = source.load()["pooled"]
    models = stage.load(plan, HISTORY)
    models["joint_wide"] = joint.load(plan, "cuda")["joint"]
    models["catalogue"] = round_grade_issue.load(plan, source.FIT)["catalogue"]
    require(tuple(models) == MODELS, "unexpected roster")
    values = score(models, x)
    receipt = json.loads(checked(source.ROOT / "scores.json", EXISTING).read_bytes())
    with np.load(checked(source.ROOT / "scores.npz", receipt["sha256"]), allow_pickle=False) as original:
        require(np.array_equal(values["catalogue"], original["catalogue"]), "reference drift")
    ROOT.mkdir(parents=True, exist_ok=False)
    path = ROOT / "channels.npz"
    with path.open("xb") as f:
        np.savez(f, **values)
    return dict(
        binding=binding(), scores=data.digest(path), peak_gib=torch.cuda.max_memory_reserved() / 2**30
    )


def grade(pin):
    from scripts.discovery import inverse_live_grade as original
    from scripts.discovery import system_grade as judge

    receipt = json.loads(checked(ROOT / "issue.json", pin).read_bytes())
    require(receipt["binding"] == binding(), "mismatched projection")
    with np.load(checked(ROOT / "channels.npz", receipt["scores"]), allow_pickle=False) as archive:
        scores = dict(archive)
    ids, owner, tab = original.src.offers()
    keys = tab["mk"].to_numpy()
    start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    with np.load(checked(choice_observations.TARGET, judge.OBSERVATIONS), allow_pickle=False) as obs:
        require(obs["slots"].item() == judge.SLOTS == common_e.SLOTS, "wrong offers")
        direct = obs["direct"]
        scores.update(spec2fp=direct[:, 0], spec2fp_embedding=direct[:, 1], spec2fp_explicit=direct[:, 2])
    require(all(v.shape == keys.shape and np.isfinite(v).all() for v in scores.values()), "bad scores")
    ranking = {k: judge.order(start, keys, s.astype(float)) for k, s in scores.items()}
    for item in ranking.values():
        judge.validate_rankings(item, judge.N)
    panel, masks = original.roster(original.src.base.DATA)
    frame, qids = original.domains._design(original.src.base.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    pop = panel.filter(original.pl.Series(exact))
    family = frame[qids]["family"].to_numpy()
    keep = ~original.contacts.exclusion(ids, family)
    require(
        pop["uid"].equals(ids) and len(np.unique(family)) == 581 and keep.sum() == 839, "coverage mismatch"
    )
    truth = pop["truth_key"].to_numpy()
    rr = {k: judge.paid(v, truth) for k, v in ranking.items()}
    out = {}
    for name, active in (("full", np.ones(len(ids), bool)), ("six_excluded", keep)):
        out[name] = original.paired(
            family[active],
            {k: masks[k][exact][active] for k in original.contacts.VIEWS},
            {k: v[active] for k, v in rr.items()},
            CONTRASTS,
            draws=judge.DRAWS,
        )
    primary = out["full"]["scores"]["exact"]
    require(
        abs(primary["spec2fp"] - 0.2819839202202749) < 1e-10
        and abs(primary["catalogue"] - 0.17768229578340744) < 1e-10,
        "control grade mismatch",
    )
    print(primary)
    return dict(issued=pin, allow_promotion=False, results=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("issue", "grade"))
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = issue() if args.mode == "issue" else grade(args.pin)
    result.update(usage=usage.process(), scope=scope.report())
    path = ROOT / f"{args.mode}.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(data.digest(path), result["usage"], result["scope"])


if __name__ == "__main__":
    main()
