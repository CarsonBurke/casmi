"""Frozen generated-evidence interventions on the owner-quarantined score tape.

Run under cpujob as python -m scripts.posterior.proposal_intervention.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.rival_v3 import RivalPosteriorV3
from casmi.usage import process
from scripts.posterior.prepare import digest
from scripts.posterior.protocol import GROUP_INPUTS, TENSORS, bind_slots, verify_inputs
from scripts.posterior.repair import ROOT, verify_repair
from scripts.posterior.repair_grade import REPAIRED, bind_panel

MODES = ("disabled", "zero", "bag", "formula", "local")
PARTS = ("source", "candidate", "joint")
REPEATS = 32
ARM = "support"


def strata(owner, formula, evidence, rng):
    """Permutation cells in generated-row space. No answer or identity as input."""
    f = owner.astype(np.int64) * (int(formula.max()) + 1) + formula
    order = np.lexsort((rng.random(len(f)), -evidence, f))
    starts = np.r_[0, np.flatnonzero(np.diff(f[order])) + 1]
    sizes = np.diff(np.r_[starts, len(f)])
    rank = np.empty_like(order)
    rank[order] = np.arange(len(f)) - np.repeat(starts, sizes)
    band = f * (int(sizes.max()) // 8 + 1) + rank // 8
    return {"bag": owner, "formula": f, "local": band}


def permutation(labels, rng):
    """Jointly reassign complete proposal records uniformly within their cells."""
    order = np.argsort(labels, kind="stable")
    result = np.empty_like(order)
    result[order] = np.lexsort((rng.random(len(labels)), labels))
    return result


def residual(head, support, spectral):
    """The generated-only MLP evaluation from RivalPosteriorV3.forward."""
    paths = support[:, :5].sum(1, keepdim=True).log1p()
    z = torch.cat((support, spectral, paths), 1)
    return head(z).flatten().float().double().numpy()


def partition(scores, owner, n):
    """A missing source has log mass minus infinity."""
    top = np.full(n, -np.inf)
    np.maximum.at(top, owner, scores)
    mass = np.bincount(owner, weights=np.exp(scores - top[owner]), minlength=n)
    return top + np.log(np.where(mass > 0, mass, 1.0))


class Intervention:
    """Recover changes from stored post-G logits without recomputing their context.

    Replacing G by G' adds G'-G within generated rows and then re-normalizes
    those rows. The source change is the difference of spectral log partitions
    with G' and G. The other two marginal logits are unchanged.
    """

    def __init__(self, scores, evidence, gen, owner, n, delta):
        self.gen = gen
        self.n = n
        self.owner = owner[gen]
        self.scores = scores[gen]
        self.evidence = evidence[gen]
        self.delta = delta
        self.live = np.bincount(self.owner, minlength=n) > 0
        self.context_z = partition(self.scores, self.owner, n)
        self.spectral_z = partition(self.evidence + delta, self.owner, n)

    def changes(self, revised):
        diff = revised - self.delta
        condition = partition(self.scores + diff, self.owner, self.n)
        marginal = partition(self.evidence + revised, self.owner, self.n)
        source = np.zeros(self.n)
        source[self.live] = marginal[self.live] - self.spectral_z[self.live]
        candidate = diff - (condition[self.owner] - self.context_z[self.owner])
        return source, candidate


def base_probabilities(scores, miss, gen, owner):
    """Column order is catalogue, generated, outside."""
    n = len(miss)
    z = np.column_stack([partition(scores[g], owner[g], n) for g in (~gen, gen)])
    p = np.exp(z - np.logaddexp(z[:, 0], z[:, 1])[:, None])
    return np.column_stack((p * (1 - miss[:, None]), miss)), z


def rescale(p, source):
    x = p.copy()
    x[:, 1] *= np.exp(source)
    return x / x.sum(1, keepdims=True)


def calibration(prob, source, generated_nll):
    require(
        np.isfinite(prob).all() and np.allclose(prob.sum(1), 1) and prob.min() >= 0,
        "invalid source probabilities",
    )
    observed = np.eye(3)[source]
    sq = np.square(prob - observed)
    return {
        "p_catalogue": float(prob[:, 0].mean()),
        "p_generated": float(prob[:, 1].mean()),
        "p_missing": float(prob[:, 2].mean()),
        "brier_catalogue": float(sq[:, 0].mean()),
        "brier_generated": float(sq[:, 1].mean()),
        "brier_missing": float(sq[:, 2].mean()),
        "brier_sources": float(sq.sum(1).mean()),
        "nll_sources": float(-np.log(prob[np.arange(len(source)), source].clip(1e-15, 1)).mean()),
        "nll_given_generated": float(generated_nll.mean()),
    }


def cpu_replay(net, test, extra):
    """Full CPU BF16 sanity check. The measured endpoint remains the archived GPU tape."""
    scores = []
    for i in range(0, len(test["x"]), 64):
        s = slice(i, i + 64)
        valid = test["valid"][s]
        values, _, _ = net(
            torch.from_numpy(test["x"][s]),
            torch.from_numpy(test["gen"][s]),
            torch.from_numpy(valid),
            torch.from_numpy(extra["group"][s]).long(),
            torch.from_numpy(extra["extra"][s]),
            False,
            True,
        )
        scores.append(values.numpy()[valid])
    return np.concatenate(scores)


def read(root):
    _, receipt = verify_inputs(root)
    run = root / "repaired"
    checked(run / "train.json", REPAIRED)
    meta = verify_repair(run, receipt)
    require(meta["arms_config"][ARM] == [False, True, True, True, False, False, False], "wrong arm")
    net = RivalPosteriorV3()
    net.load_state_dict(torch.load(run / f"{ARM}.pt", map_location="cpu", weights_only=True))
    net.eval()
    with np.load(checked(root / "test.npz", TENSORS["test.npz"]), allow_pickle=False) as z:
        test = dict(z)
    with np.load(checked(root / "group_inputs/test.npz", GROUP_INPUTS["test.npz"]), allow_pickle=False) as z:
        extra = dict(z)
    with np.load(run / "scores.npz", allow_pickle=False) as z:
        tape = {
            k: z[k]
            for k in (
                "slots",
                "questions",
                ARM,
                ARM + "_miss",
                ARM + "_evidence",
                "source_open",
                "source_open_miss",
            )
        }
        require(np.array_equal(z["source_open_evidence"], tape[ARM + "_evidence"]), "spectral arm drift")
    require(
        np.array_equal(tape["slots"], test["slots"][test["valid"]])
        and np.array_equal(tape["questions"], test["questions"]),
        "different tape layout",
    )
    return net, test, extra, tape


def summaries(draws, cells):
    """Monte Carlo error of each estimated average, separate from family uncertainty."""
    masked = draws[:, cells["c3"]].mean(1)
    members = draws[:, cells["v13_C1C2"]].mean(1)
    return {
        name: float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
        for name, x in (("c3", masked), ("members", members), ("exact", 0.85 * members + 0.15 * masked))
    }


@torch.inference_mode()
def run(root=ROOT, data=Path("data")):
    net, test, extra, tape = read(root)
    valid = test["valid"]
    n = len(valid)
    owner = np.nonzero(valid)[0]
    gen = test["gen"][valid]
    selected = test["gen"] & valid
    gx = owner[gen]
    evidence = tape[ARM + "_evidence"].astype(np.float64)
    score = tape[ARM].astype(np.float64)
    support = torch.from_numpy(extra["extra"][selected][:, 8:])
    spectral = torch.from_numpy(
        np.column_stack((test["x"][selected][:, :5], evidence[gen])).astype(np.float32)
    )
    rng = np.random.default_rng(20261211)
    groups = strata(gx, extra["group"][selected], evidence[gen], rng)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cpu_score = cpu_replay(net, test, extra)
        delta = residual(net.proposal, support, spectral)
    effect = Intervention(score, evidence, gen, owner, n, delta)
    p, z = base_probabilities(score, tape[ARM + "_miss"].astype(float), gen, owner)
    # Only the evaluation functions below may see the development labels.
    panel, cells, judge, rep, _, misses = bind_panel(data, root)
    slots = tape["slots"]
    ix = bind_slots(slots, tape["questions"], rep, judge.starts)
    starts = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    truth = judge.truth[slots]
    require(
        np.array_equal(np.add.reduceat(truth.astype(int), starts), (~misses).astype(int)),
        "ambiguous compact truth",
    )
    source = np.full(n, 2, dtype=int)
    source[owner[truth]] = gen[truth]
    correct_generated = gen & truth
    generated_owners = owner[correct_generated]

    def rr(values):
        return np.nan_to_num(grouped_rr(starts, truth, values), nan=0)

    results = {"observed": rr(score), "source_open": rr(tape["source_open"])}
    require(np.array_equal(results["observed"], judge.rr(score[ix])), "compact score drift")
    zero = ~support.numpy().any(1)
    reference = z[generated_owners, 1] - score[correct_generated]
    alt = tape["source_open"].astype(float)
    alt_p, alt_z = base_probabilities(alt, tape["source_open_miss"].astype(float), gen, owner)
    calib = {
        "observed": calibration(p, source, reference),
        "source_open": calibration(alt_p, source, alt_z[generated_owners, 1] - alt[correct_generated]),
    }
    drift = rr(cpu_score) - results["observed"]
    audit = {
        "n_generated": int(gen.sum()),
        "generated_answers": int(len(generated_owners)),
        "source_counts": np.bincount(source, minlength=3).tolist(),
        "natural_zero": float(zero.mean()),
        "natural_zero_given_generated_truth": float(zero[truth[gen]].mean()),
        "cpu_bf16": {
            "max_score_error": float(np.max(np.abs(cpu_score - score))),
            "changed_rr": int((drift != 0).sum()),
            "mean_abs_rr": float(np.abs(drift).mean()),
            "masked_delta": float(drift[cells["c3"]].mean()),
        },
    }
    mc = {}
    for mode in MODES:
        repeats = REPEATS if mode in groups else 1
        draws = {k: [] for k in PARTS}
        measures = {k: [] for k in PARTS}
        changed = []
        for _ in range(repeats):
            if mode == "disabled":
                revised = np.zeros_like(delta)
            else:
                if mode == "zero":
                    replace = torch.zeros_like(support)
                else:
                    perm = permutation(groups[mode], rng)
                    replace = support.index_select(0, torch.from_numpy(perm))
                modified = (replace.numpy() != support.numpy()).any(1)
                changed.append((modified.mean(), modified[truth[gen]].mean()))
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    revised = residual(net.proposal, replace, spectral)
            source_shift, candidate_shift = effect.changes(revised)
            updated = rescale(p, source_shift)
            nll = reference - candidate_shift[truth[gen]]
            for part in PARTS:
                proposal = score.copy()
                if part != "candidate":
                    proposal[gen] += source_shift[gx]
                if part != "source":
                    proposal[gen] += candidate_shift
                draws[part].append(rr(proposal))
                measures[part].append(
                    calibration(
                        p if part == "candidate" else updated,
                        source,
                        reference if part == "source" else nll,
                    )
                )
        for part in PARTS:
            key = f"{mode}_{part}"
            observations = np.stack(draws[part])
            results[key] = observations.mean(0)
            mc[key] = summaries(observations, cells)
            calib[key] = {k: float(np.mean([x[k] for x in measures[part]])) for k in measures[part][0]}
        if changed:
            audit[mode] = dict(
                zip(
                    ("fraction_changed", "truth_fraction_changed"),
                    np.mean(changed, axis=0).tolist(),
                    strict=True,
                )
            )
        print(mode, "complete", flush=True)
    contrasts = [("observed", k) for k in results if k != "observed"] + [("disabled_joint", "source_open")]
    report = paired(
        panel["family"].to_numpy(),
        cells,
        results,
        contrasts,
        draws=16384,
        interactions=tuple((m + "_source", m + "_joint", "observed", m + "_candidate") for m in MODES),
    )
    report.update(
        allow_promotion=False,
        scope="Adaptive development. Frozen intervention with the original slate and fitted context.",
        fit_sha256=REPAIRED,
        source_sha256=digest(Path(__file__)),
        audit=audit,
        calibration=calib,
        repeats=REPEATS,
        monte_carlo_se=mc,
        usage=process(),
    )
    return report


if __name__ == "__main__":
    report = run()
    with (ROOT / "intervention.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(report["audit"], report["usage"])
