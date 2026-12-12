"""Preserve route indicators during same-formula reassignment of proposal records.

The historical decoder flags are read only in the separate tabulation at the end.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.usage import process
from scripts.posterior import proposal_intervention as study
from scripts.posterior.prepare import INPUTS, KEY, SPLIT, TEST, digest
from scripts.posterior.protocol import TENSORS

FIRST = "592dc195a6544e3638a878fd8804ce330d8414a6a4b925dd48a1080053b0eff7"


def subdivisions(owner, formula, proposal):
    base = owner.astype(np.int64) * (int(formula.max()) + 1) + formula
    zero = ~proposal.any(1)
    code = proposal[:, :5].astype(np.int64) @ (1 << np.arange(5))
    status = 2 * base + zero
    return {"zero_fixed": status, "flags_fixed": 32 * status + code}


def tabulate(mask, decoder, exclusive):
    return {
        "rows": int(mask.sum()),
        "with_decoder": int((mask & decoder).sum()),
        "decoder_route": int((mask & exclusive).sum()),
    }


def audit(root, data, slots, proposal, truth):
    ledger = pl.read_parquet(checked(root / "rows.parquet", TENSORS["rows.parquet"]))
    file = f"{SPLIT}/{TEST}/assembled_candidates.parquet"
    labels = pl.read_parquet(
        checked(data / "tmp" / file, INPUTS[file]), columns=[*KEY, "is_c3", "route", "in_isorefine"]
    )
    bound = ledger[slots].select(KEY).join(labels, on=KEY, how="left", validate="1:1", maintain_order="left")
    require(bound["is_c3"].eq(1).fill_null(False).all(), "unassigned generator")
    require(bound["in_isorefine"].is_in([0, 1]).fill_null(False).all(), "unknown decoder usage")
    decoder = bound["in_isorefine"].to_numpy() == 1
    exclusive = bound["route"].to_numpy() == "isorefine"
    return {
        name: tabulate(selection, decoder, exclusive)
        for name, selection in (
            ("all", np.ones(len(proposal), bool)),
            ("zero", ~proposal.any(1)),
            ("no_flags", ~proposal[:, :5].any(1)),
            ("truth", truth),
            ("zero_truth", ~proposal.any(1) & truth),
        )
    }


@torch.inference_mode()
def run(root=study.ROOT, data=Path("data")):
    prior = json.loads(checked(root / "intervention.json", FIRST).read_bytes())
    require(digest(Path(study.__file__)) == prior["source_sha256"], "different intervention")
    net, test, extra, tape = study.read(root)
    valid = test["valid"]
    gen = test["gen"][valid]
    selected = test["gen"] & valid
    owner = np.nonzero(valid)[0]
    gx = owner[gen]
    n = len(valid)
    score = tape[study.ARM].astype(float)
    evidence = tape[study.ARM + "_evidence"].astype(float)
    proposal = extra["extra"][selected][:, 8:]
    sup = torch.from_numpy(proposal)
    spectral = torch.from_numpy(
        np.column_stack((test["x"][selected][:, :5], evidence[gen])).astype(np.float32)
    )
    cells = subdivisions(gx, extra["group"][selected], proposal)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        delta = study.residual(net.proposal, sup, spectral)
    action = study.Intervention(score, evidence, gen, owner, n, delta)
    starts = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    panel, slices, judge, rep, _, _ = study.bind_panel(data, root)
    slots = tape["slots"]
    study.bind_slots(slots, tape["questions"], rep, judge.starts)
    truth = judge.truth[slots]
    generated_truth = truth[gen]

    def rr(s):
        return np.nan_to_num(grouped_rr(starts, truth, s), nan=0)

    values = {"observed": rr(score)}
    rng = np.random.default_rng(20261211)
    moves, mc = {}, {}
    for method, labels in cells.items():
        changes = []
        js = []
        cs = []
        for _ in range(study.REPEATS):
            perm = study.permutation(labels, rng)
            moved = (proposal[perm] != proposal).any(1)
            changes.append((moved.mean(), moved[generated_truth].mean()))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                changed = study.residual(net.proposal, sup.index_select(0, torch.from_numpy(perm)), spectral)
            source, candidate = action.changes(changed)
            shifted = score.copy()
            shifted[gen] += candidate
            cs.append(rr(shifted))
            shifted[gen] += source[gx]
            js.append(rr(shifted))
        moves[method] = dict(
            zip(("fraction_changed", "truth_fraction_changed"), np.mean(changes, 0).tolist(), strict=True)
        )
        for suffix, draws in (("_candidate", cs), ("_joint", js)):
            key = method + suffix
            draws = np.stack(draws)
            values[key] = draws.mean(0)
            mc[key] = study.summaries(draws, slices)
    contrasts = [("observed", name) for name in values if name != "observed"]
    report = paired(panel["family"].to_numpy(), slices, values, contrasts, draws=16384)
    for key, sc in report["scores"].items():
        require(abs(sc["observed"] - prior["scores"][key]["observed"]) < 1e-12, "mismatched observed score")
    exposure = audit(root, data, slots[gen], proposal, generated_truth)
    report.update(
        allow_promotion=False,
        scope="Adaptive frozen intervention, route flags audited after scoring",
        fit_sha256=study.REPAIRED,
        intervention_sha256=FIRST,
        source_sha256=digest(Path(__file__)),
        audit=exposure,
        moves=moves,
        monte_carlo_se=mc,
        usage=process(),
    )
    return report


if __name__ == "__main__":
    report = run()
    with (study.ROOT / "proposal_purity.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["audit"], report["moves"], report["usage"])
    for name, c in report["contrasts"].items():
        print(name, c["c3"], c["exact"])
