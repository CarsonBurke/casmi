"""External judge for the fixed native pre-rerank channel allocator."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor, choice
from scripts.discovery import leader_channel as policy
from scripts.discovery.arbitrate_sensitivity import exclusion
from scripts.discovery.incumbent_native import provenance
from scripts.discovery.incumbent_transfer import ROOT
from scripts.posterior.domains import _design

OUTPUT = choice.base.ROOT / "leader_channel.json"


@dataclass
class Menu:
    ids: pl.Series
    keys: np.ndarray
    x: object
    table: pl.DataFrame
    generated: np.ndarray
    evidence: list

    @property
    def slices(self):
        return [
            slice(a, b) for a, b in zip(self.x.start, np.r_[self.x.start[1:], len(self.keys)], strict=True)
        ]


def construct():
    ids, d, all_keys, table, _ = choice.choice_inputs.inputs()
    keys = all_keys[d.retain]
    with np.load(checked(choice.choice_observations.TARGET, choice.OBSERVED), allow_pickle=False) as f:
        obs = dict(f)
    require(obs["slots"].item() == choice.choice_observations.slot_hash(table["uid"], keys), "changed inputs")
    physical = table.select("log_p_ppm", "log_p_iso", "log_L_E").to_numpy()
    menu = choice.choice_model.menus(d, physical, obs)
    search = (
        pl.scan_parquet(checked(ROOT / "v32_rows.parquet", PINS["issued_keys"]))
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select("uid", "mk", "is_c3")
        .collect()
    )
    db = provenance(search)
    gen = np.array([k not in db[uid][0] for uid, k in zip(table["uid"], keys, strict=True)])
    plans = Menu(ids, keys, menu, table, gen, [])
    base = d.base[d.retain]
    rank = np.where(np.isfinite(base), np.exp(-menu.x["global"][:, 0]), np.inf)
    w = np.nan_to_num(1 / d.writer[d.retain], nan=np.inf)
    for sl in plans.slices:
        plans.evidence.append(
            policy.before(keys[sl], gen[sl], base[sl], rank[sl], w[sl], obs["direct"][sl, 0])
        )
    return plans


def judge_inputs(plans):
    data = choice.base.DATA
    panel, masks = roster(data)
    frame, qids = _design(data, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    require(rows["uid"].equals(plans.ids) and len(rows) == 845, "wrong roster")
    y = plans.keys == rows["truth_key"].to_numpy()[plans.x.owner]
    present = np.add.reduceat(y.astype(int), plans.x.start)
    require(present.max() == 1, "multiple truth keys")
    received = np.logical_or.reduceat(y & plans.generated, plans.x.start)
    target = np.where(present, received, -1)
    path = data / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in plans.ids])
    group = frame[qids]["family"].to_numpy()
    library = frame[qids]["library"].to_numpy()
    cells = {
        k: masks[k][exact]
        for k in ("v13_C1C2", "v13_C1", "v13_C2", "c3", "v13_C3", "pub", "e180", "np_lowlit", "np_highlit")
    }
    return y, target, group, {"panel": folds, "libraries": library}, cells


def designs(plans):
    full = np.stack([m.design() for m in plans.evidence])
    nr = len(policy.RANK_NAMES)
    return {
        "temperature": ((), full[:, :0], None),
        "ranks": (policy.RANK_NAMES, full[:, :nr], None),
        "leaders": (policy.RANK_NAMES + policy.EXTRA_NAMES, full, None),
        "weighted": (policy.RANK_NAMES + policy.EXTRA_NAMES, full, 0.15),
    }


def partition(groups, axis, active, fold, record):
    held = active & (axis == fold)
    train = active & ~np.isin(groups, groups[held])
    require(
        train.sum() == record["train"]
        and held.sum() == record["test"]
        and not np.isin(groups[train], groups[held]).any(),
        "wrong receiving split",
    )
    return train, held


def crossfit(plans, target, groups, axis, active, fits, inputs, recipient):
    slices = plans.slices
    owner = plans.x.owner
    x = plans.x.x[recipient]
    mixed = np.array([m.mixed for m in plans.evidence])
    fixed = {k: np.array([getattr(m, k) for m in plans.evidence]) for k in ("release", "geometric")}
    scores = {k: np.full(len(x), np.nan) for k in ("base", *fixed, *inputs)}
    params = {}
    for fold in np.unique(axis[active]):
        record = fits[str(fold)]
        training, held = partition(groups, axis, active, fold, record)
        train = training & (target >= 0) & mixed
        # This one upstream fit saw only this outer training set. Never feed
        # predictions made by models from other folds into the allocator.
        beta = np.asarray(record["weights"][recipient])
        source = x @ beta[: x.shape[1]]
        source = np.where(np.isfinite(plans.x.fallback), plans.x.fallback, source)
        odds = np.array([policy.head_odds(source[sl], plans.generated[sl]) for sl in slices])
        arms = fixed.copy()
        params[str(fold)] = {
            "train": int(train.sum()),
            "generated": int(target[train].sum()),
            "weights": {},
        }
        for name, (features, matrix, prior) in inputs.items():
            model = policy.fit(odds[train], matrix[train], target[train], features, prevalence=prior)
            params[str(fold)]["weights"][name] = asdict(model)
            arms[name] = model.coef[0] + model.coef[1] * odds + matrix @ np.asarray(model.coef[2:])
        keep = held[owner]
        scores["base"][keep] = source[keep]
        for key, value in arms.items():
            shift = np.where(mixed, value - odds, 0.0)
            scores[key][keep] = source[keep] + plans.generated[keep] * shift[owner[keep]]
    require(all(np.isfinite(v[active[owner]]).all() for v in scores.values()), "unfinished held scores")
    return scores, params


def run_one(plans, inputs, y, target, group, library, cells, active, axis, weights, expected, prefix):
    rr, fits, comparisons = {}, {}, []
    owner = plans.x.owner
    accepted = active[owner]
    sizes = np.diff(np.r_[plans.x.start, len(owner)])[active]
    start = sizes.cumsum() - sizes
    for r in ("global", "direct"):
        scores, fits[r] = crossfit(plans, target, group, axis, active, weights, inputs, r)
        for name, s in scores.items():
            rr[f"{r}_{name}"] = np.nan_to_num(grouped_rr(start, y[accepted], s[accepted]), nan=0.0)
            if name != "base":
                comparisons.append((f"{r}_{name}", f"{r}_base"))
        comparisons += [(f"{r}_leaders", f"{r}_ranks"), (f"{r}_leaders", f"{r}_temperature")]
        for name in inputs:
            if name not in ("temperature", "ranks", "leaders", "weighted"):
                comparisons.append((f"{r}_{name}", f"{r}_leaders"))
    comparisons += [("direct_base", "global_base"), ("direct_leaders", "global_base")]
    selected = {k: v[active] for k, v in cells.items()}
    out = paired(group[active], selected, rr, comparisons, draws=8192)
    for cell, grades in out["scores"].items():
        for r in ("global", "direct"):
            require(
                abs(grades[f"{r}_base"] - expected[cell][prefix + r]) < 1e-12, f"changed {r} control {cell}"
            )
    by_lib = {}
    for lib in np.unique(library[active]):
        mask = library[active] == lib
        by_lib[lib] = dict(n=int(mask.sum()), scores={k: float(v[mask].mean()) for k, v in rr.items()})
    out.update(fits=fits, by_library=by_lib)
    return out


def evaluate(plans, inputs, prior):
    y, target, group, axes, cells = judge_inputs(plans)
    result = {}
    for subset, active in (("full", np.ones(len(group), bool)), ("refit", ~exclusion(plans.ids, group))):
        expected = prior[subset]
        result[subset] = {}
        for label, axis in axes.items():
            prefix = "transfer_" if label == "libraries" else ""
            result[subset][label] = run_one(
                plans,
                inputs,
                y,
                target,
                group,
                axes["libraries"],
                cells,
                active,
                axis,
                expected["fits"][label],
                expected["scores"],
                prefix,
            )
    return dict(
        **result,
        support={
            k: {
                "member": int((m & (target == 0)).sum()),
                "generated": int((m & (target == 1)).sum()),
                "missing": int((m & (target < 0)).sum()),
            }
            for k, m in cells.items()
        },
        inactive=sum(not m.mixed for m in plans.evidence),
        policy=file_digest(Path(policy.__file__)),
        evaluation=file_digest(Path(__file__)),
        allow_promotion=False,
        usage=process(),
    )


def main():
    prior, _ = anchor.controls()
    plans = construct()
    result = evaluate(plans, designs(plans), prior)
    with OUTPUT.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result["refit"]["libraries"]["scores"]["exact"], result["usage"])


if __name__ == "__main__":
    main()
