"""Learn and stress-test conditional context on the same signed 35964 development task.

The fixed physical logits and bag summaries isolate the context network. This
is never a fitted joint evaluator. No weights or owner-level outputs persist.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from casmi.usage import process
from casmi.v33.bilateral_pairformer import StreamBContextHead, bilateral_listwise_loss
from scripts.v33 import context_weights as cw
from scripts.v33 import verify_blind_split as split
from scripts.v33.context_weights_paths import mixed_groups

ARMS = ("original", "source_odds", "source_conditioned")
SEED = 35964
HEAD_SHA = "83dca410cd3ee1f783b6df53104f617702ecb5113169e9969b4918ab7d92b6f3"


@dataclass
class ContextBag:
    owner_id: str
    bag_formula: str
    cand_mc_rows: np.ndarray
    ctx_feat: np.ndarray
    formula_ids: np.ndarray
    target: int


def _inputs():
    from scripts.v33.eval_joint_v33_panel import load_bags_and_meta

    root = Path("data/tmp/v33_blind_20261211")
    train_shards = sorted(split.TRAIN.glob("*.pt"))
    dev_shards = sorted((root / "dev").glob("*.pt"))
    checked = split.verify_arm_a_split(
        forward_ckpt=split.FORWARD,
        train_shards=train_shards,
        val_bags=root / "dev",
        val_shards=dev_shards,
        spectra_store=split.SPECTRA,
        train_truth_file=split.TRUTHS,
        warm_start=True,
        init_split_sha256=split.ARM_A_SHA256,
    )
    if checked != split.ARM_A_SHA256:
        raise ValueError("Missing Arm A verification")
    split._check_hash(cw.RUN / "last.pt", cw.WEIGHTS)
    split._check_hash(cw.RUN / "summary.json", cw.SUMMARY)
    roles = json.loads((root / "manifest.json").read_bytes())["roles"]
    seen = set()

    def load(files, fold, expected):
        rows = []
        for path in files:
            bags, _ = load_bags_and_meta([path])
            for b in bags:
                key = str(b.owner_id)
                if (
                    b.fold_id != fold
                    or key in seen
                    or (fold == 0 and roles.get(key) != "dev")
                    or not 0 <= b.target < len(b.cand_mc_rows) <= 128
                    or not np.array_equal(b.ctx_feat[:, 0], b.is_gen)
                ):
                    raise ValueError("Changed owner support or source")
                seen.add(key)
                rows.append(
                    ContextBag(key, b.bag_formula, b.cand_mc_rows, b.ctx_feat, b.formula_ids, b.target)
                )
        if len(rows) != expected:
            raise ValueError("Changed number of retained answers")
        return rows

    return load(train_shards, 1, 5355), load(dev_shards, 0, 2951)


def readers(base):
    """Install identical local weights without allowing incomplete checkpoint loads."""
    models = {"original": base.eval()}
    for name in ARMS[1:]:
        m = StreamBContextHead(
            24,
            hidden=base.ctx_fc1.out_features,
            dropout=getattr(base.ctx_drop, "p", 0.0),
            residual_clip=base.residual_clip,
            center_output=base.center_output,
            prior_clear_col_indices=cw.PRIOR,
            prior_clear_prob=base.prior_clear_prob,
            **{name: True},
        )
        extra = {k: v for k, v in m.state_dict().items() if k.startswith(("conditioned.", "source."))}
        m.load_state_dict(base.state_dict() | extra, strict=True)
        models[name] = m.eval()
    return models


def fit(models, train):
    """One matched epoch with identical shuffling and dropout draws."""
    opts = {k: torch.optim.AdamW(m.train().parameters(), lr=1e-3) for k, m in models.items()}
    order = np.random.default_rng(SEED).permutation(len(train))
    totals = dict.fromkeys(models, 0.0)
    for ix in batched(order, 64):
        rows = [train[i] for i in ix]
        targets = torch.tensor([b.target for b in rows])
        state = cw.State.tied(rows)
        rng = torch.get_rng_state()
        for name, head in models.items():
            torch.set_rng_state(rng)
            opt = opts[name]
            opt.zero_grad(set_to_none=True)
            logits = state.score(head)
            loss, _ = bilateral_listwise_loss(
                dict(
                    ll_phys=state.ll,
                    ll_total=logits,
                    ll_total_stream_b=logits,
                    delta_ctx=logits - state.ll,
                    delta_phys=torch.zeros_like(state.ll),
                ),
                state.valid,
                state.same,
                targets,
                stream_b_only=True,
                sf_ce_weight=0.5,
                residual_l2=0.001,
            )
            if not loss.isfinite():
                raise ValueError("Nonfinite training objective")
            loss.backward()
            opt.step()
            totals[name] += loss.item() * len(ix)
    for m in models.values():
        m.eval()
    return {name: value / len(train) for name, value in totals.items()}


def _rank_rows(state, logits, targets):
    """Exact expected RR@25 for a uniform tie break, source probability and NLL."""
    scores = logits.double().masked_fill(~state.valid, -torch.inf)
    answer = scores.gather(1, targets[:, None])
    better = (scores > answer).sum(1)
    tied = (scores == answer).sum(1)
    cumulative = torch.cat((torch.zeros(1), 1.0 / torch.arange(1, 26, dtype=torch.float64))).cumsum(0)
    rr = (cumulative[(better + tied).clamp(max=25)] - cumulative[better.clamp(max=25)]) / tied
    is_gen = state.ctx[..., 0] > 0.5
    same = is_gen == is_gen.gather(1, targets[:, None])
    nll = scores.logsumexp(1) - answer.squeeze(1)
    conditional = scores.masked_fill(~same, -torch.inf).logsumexp(1) - answer.squeeze(1)
    gen_mass = scores.softmax(1).masked_fill(~is_gen, 0.0).sum(1)
    return dict(rr25=rr, nll=nll, source_nll=nll - conditional, within_nll=conditional, gen_mass=gen_mass)


def _summarize(grades):
    result = {}
    for group, mask in (
        ("all", np.ones(len(grades.generated), bool)),
        ("catalogue", ~grades.generated),
        ("generated", grades.generated),
    ):
        rows = {}
        for metric in ("rr25", "nll", "within_nll", "source_nll", "gen_mass", "sf", "within"):
            values = grades.fields[metric]
            ok = mask & np.isfinite(values).all(1)
            if not ok.any():
                continue
            means = values[ok].mean(0).tolist()
            row = dict(n=int(ok.sum()), means=means)
            if metric in ("rr25", "nll", "within"):
                row["paired"] = cw._intervals(
                    grades.formulas[ok], {k: values[ok, 2] - values[ok, i] for i, k in enumerate(ARMS[:2])}
                )
            rows[metric] = row
        result[group] = rows
    return result


@torch.no_grad()
def evaluate(models, dev):
    results = {name: [] for name in ("full", "cleared")}
    for chunk in batched(dev, 64):
        state = cw.State.tied(chunk)
        targets = [b.target for b in chunk]
        for label in results:
            scores = {k: state.score(m, clear=label == "cleared") for k, m in models.items()}
            grade = cw.grade(state, scores, targets, [b.bag_formula for b in chunk])
            rows = [_rank_rows(state, v, torch.tensor(targets)) for v in scores.values()]
            for name in rows[0]:
                grade.fields[name] = np.column_stack([r[name].numpy() for r in rows])
            results[label].append(grade)
    return {k: _summarize(cw.Grades.join(v)) for k, v in results.items()}


def paired_challenge(dev):
    rng = np.random.default_rng(SEED)
    eligible = cw._masks(dev)
    pairs = []
    for b, mask in mixed_groups(b for b, use in zip(dev, eligible, strict=True) if use):
        db, gen = (rng.choice(np.flatnonzero(mask & (b.ctx_feat[:, 0] == g))) for g in (0, 1))
        pairs.append((b, int(db), int(gen)))
    if len(pairs) != 1353:
        raise ValueError("Expected all mixed formulas")
    return pairs


def _odds(state, logits, mask):
    gen = state.ctx[..., 0] > 0.5
    valid = state.valid & mask
    return logits.masked_fill(~(valid & gen), -torch.inf).double().logsumexp(1) - logits.masked_fill(
        ~(valid & ~gen), -torch.inf
    ).double().logsumexp(1)


@torch.no_grad()
def challenge(models, pairs):
    outcomes = {k: [] for k in models}
    for chunk in batched(pairs, 64):
        bags, db, gen = zip(*chunk, strict=True)
        state = cw.State.tied(bags)
        i = torch.arange(len(chunk))
        d, g = torch.tensor(db), torch.tensor(gen)
        same = state.same[i, d]
        if not same[i, g].all():
            raise ValueError("Rivals have different formulas")
        changed = state.ctx.clone()
        changed[..., 19:23] = 0
        draws = {k: [] for k in models}
        for winner, other in ((d, g), (g, d)):
            state.ll.zero_()
            state.ll[i, winner] = 0.5
            for name, m in models.items():
                score = state.score(m, clear=True)
                edited = replace(state, ctx=changed).score(m, clear=True)
                margin = score[i, winner] - score[i, other]
                shifts = [
                    _odds(state, score, grid) - _odds(state, edited, grid) for grid in (same, state.valid)
                ]
                draws[name].append(torch.stack((margin, *shifts), 1))
        for name in models:
            outcomes[name].append(torch.stack(draws[name], 1))
    report = {}
    for name, data in outcomes.items():
        values = torch.cat(data)
        if not values.isfinite().all():
            raise ValueError("Invalid source margin")
        wins = values[..., 0] > 0
        changes = values[..., 1:].abs().flatten(0, 1)
        report[name] = dict(
            catalogue=float(wins[:, 0].double().mean()),
            generated=float(wins[:, 1].double().mean()),
            both=float(wins.all(1).double().mean()),
            mean_abs_change_cell_source=changes.mean(0).tolist(),
            max_abs_change_cell_source=changes.amax(0).tolist(),
        )
    if max(report["source_conditioned"]["max_abs_change_cell_source"]) > 1e-5:
        raise ValueError("A route changed source mass")
    return report


def main():
    torch.manual_seed(SEED)
    train, dev = _inputs()
    inherited = cw._head()
    if cw._readout(inherited)["state_sha256"] != HEAD_SHA:
        raise ValueError("Incorrect legacy context weights")
    models = readers(inherited)
    pairs = paired_challenge(dev)
    results = dict(
        arms=ARMS,
        training_generated=sum(int(b.ctx_feat[b.target, 0] > 0.5) for b in train),
        initial=evaluate(models, dev),
        initial_challenge=challenge(models, pairs),
        loss=fit(models, train),
        fitted=evaluate(models, dev),
        fitted_challenge=challenge(models, pairs),
    )
    print(
        json.dumps(
            dict(allow_promotion=False, simulated_physical=True, results=results, usage=process()),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
