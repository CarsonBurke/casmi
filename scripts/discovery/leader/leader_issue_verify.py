"""Export frozen numeric prices and replay only the receiver's held folds.

The numerical reference reconstructs scores from the training implementation's
saved coefficients and signed observations. No saved per-key logits or answer
join is needed. Identity and fold assignment stay in this external verifier.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from time import process_time

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor, choice, choice_attribution, direct_issue
from scripts.discovery import leader_channel as reference
from scripts.discovery import leader_channel_eval as evaluator
from scripts.discovery import leader_channel_language as language
from scripts.discovery import leader_channel_matched as matched
from scripts.discovery import leader_channel_split as split
from scripts.discovery import leader_issue as issuer
from scripts.discovery.arbitrate_sensitivity import exclusion
from scripts.posterior.domains import _design

PANEL = "6acb7db99139e5f9200b355815ad34049c2a2025f18db1eb78febda11d14e6c6"
DIRECT = "20f7c0b26ca2ab64fa43f89b2a50cd8cb768778c0c003f3bd44f8fb865b56a72"
TARGET = choice.base.ROOT / "leader_issue"
VARIANTS = ("global", "direct")


def axes(ids):
    """Use only the historical family links, library assignments and fold numbers."""
    panel = pl.read_parquet(checked(evaluator.ROOT / "panel.parquet", PANEL), columns=["uid", "family"]).sort(
        "uid"
    )
    chosen = panel["uid"].is_in(ids.implode())
    require(panel.filter(chosen)["uid"].equals(ids), "changed development owners")
    # _design needs the union of included views, regardless of class labels.
    frame, qids = _design(
        choice.base.DATA, panel, {"v13_C1C2": chosen.to_numpy(), "c3": np.zeros(len(panel), bool)}
    )
    path = choice.base.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    assignment = json.loads(checked(path, PINS["panel_meta"]).read_bytes())["uid_to_fold"]
    partitions = {
        "panel": np.array([assignment[u] for u in ids]),
        "libraries": frame[qids]["library"].to_numpy(),
    }
    return frame[qids]["family"].to_numpy(), partitions


def package(labels, direct, prices):
    order = [str(i) for i in labels]
    coefficients = {}
    for variant in VARIANTS:
        require(set(prices[variant]) == set(order), "missing price fold")
        rows = [prices[variant][key]["weights"]["pooled"] for key in order]
        require(all(tuple(x["names"]) == issuer.COLUMNS for x in rows), "changed channel basis")
        coefficients[variant] = [x["coef"] for x in rows]
    return issuer.pack(direct, coefficients["global"], coefficients["direct"])


def requests(plans):
    """Prepare anonymous raw inputs, independently of numerical feature vectors."""
    with np.load(checked(choice.choice_observations.TARGET, choice.OBSERVED), allow_pickle=False) as f:
        require(
            f["slots"].item() == choice.choice_observations.slot_hash(plans.table["uid"], plans.keys),
            "changed inverse row binding",
        )
        inverse = f["direct"][:, :4].astype(float)
    physical = plans.table.select("log_p_ppm", "log_p_iso", "log_L_E").to_numpy()
    search = (
        pl.scan_parquet(checked(evaluator.ROOT / "v32_rows.parquet", PINS["issued_keys"]))
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(plans.ids.implode()))
        .select("uid", "mk", "score", "is_c3")
        .collect()
    )
    require(set(search["is_c3"].unique()) == {0, 1}, "unknown search provenance")
    groups = search.group_by("uid").agg("mk", "score", "is_c3").sort("uid")
    require(groups["uid"].equals(plans.ids), "changed search census")
    writer = choice.base.read_writer(plans.ids)
    offerings = dict(writer.sort("uid", "writer_rank").group_by("uid").agg("mk").iter_rows())
    inputs = []
    count = dict(
        search_rows=len(search),
        aliases=0,
        mixed_aliases=0,
        overlap=0,
        writer_only=0,
        no_writer=0,
        no_search=0,
        catalogue_only=0,
        generated_only=0,
    )
    for (uid, keys, scores, flags), sl in zip(groups.iter_rows(), plans.slices, strict=True):
        raw = [issuer.SearchHit(k, x, bool(g)) for k, x, g in zip(keys, scores, flags, strict=True)]
        written = offerings.get(uid, [])
        members = {x.key for x in raw if not x.generated}
        generated = {x.key for x in raw if x.generated}
        known = members | generated
        ws = set(written)
        count["aliases"] += len(raw) - len(known)
        count["mixed_aliases"] += len(members & generated)
        count["overlap"] += len(known & ws)
        count["writer_only"] += len(ws - known)
        count["no_writer"] += not written
        count["no_search"] += not raw
        retained = issuer.retained_keys(raw, written)
        require(retained == tuple(plans.keys[sl]), "different observation requests")
        members_present = [key in members for key in retained]
        require(
            np.array_equal(~np.asarray(members_present), plans.generated[sl]), "different route precedence"
        )
        count["catalogue_only"] += all(members_present)
        count["generated_only"] += not any(members_present)
        full, slim = {}, {}
        for i, k in enumerate(retained, sl.start):
            aux = tuple(physical[i]) if k in known else (None, None, None)
            full[k] = issuer.Evidence(*inverse[i], *aux)
            slim[k] = issuer.Retrieval(inverse[i, 0])
        inputs.append((raw, written, {"global": slim, "direct": full if raw and written else slim}))
    return inputs, count


def expected(plans, axis, receivers, prices, variant):
    score = choice_attribution.reconstruct(plans.x, axis, receivers, variant)
    odds = np.array([reference.head_odds(score[sl], plans.generated[sl]) for sl in plans.slices])
    design = evaluator.designs(plans)["leaders"]
    change = split.replay_adjustment(axis, odds, prices[variant], "pooled", design)
    change[~np.array([e.mixed for e in plans.evidence])] = 0.0
    return score + plans.generated * change[plans.x.owner]


def compare(plans, inputs, active, assignment, models, scores, variant):
    max_error, total, short, cpu = 0.0, 0, 0, 0.0
    slices = plans.slices
    for i in np.flatnonzero(active):
        search, writer, evidence = inputs[i]
        model = models[assignment[i]]
        start = process_time()
        rows = model.issue(search, writer, evidence[variant], limit=None)
        cpu += process_time() - start
        sl = slices[i]
        local = scores[sl]
        keys = plans.keys[sl]
        order = np.lexsort((keys, -local))
        require([r.key for r in rows] == keys[order].tolist(), f"changed ordered {variant} union")
        error = float(np.max(np.abs(local[order] - np.array([r.score for r in rows]))))
        require(error <= 1e-11, f"changed {variant} scores by {error}")
        max_error = max(max_error, error)
        total += len(rows)
        short += len(rows) < issuer.DEPTH
    return dict(
        cpu_s=cpu,
        owners=int(active.sum()),
        matching_ordered_keys=total,
        max_absolute_error=max_error,
        short_lists=short,
    )


def run(stage):
    base = choice.base.ROOT / "direct_issue"
    direct = json.loads(checked(base / "report.json", DIRECT).read_bytes())
    checked(Path(direct_issue.__file__), direct["issuer"]["sha256"])
    require(
        direct["reference"] == choice_attribution.PRIMARY and direct["observations"] == choice.OBSERVED,
        "different Direct archive",
    )
    control = json.loads(checked(evaluator.OUTPUT, language.CONTROL).read_bytes())
    checked(Path(reference.__file__), control["policy"]["sha256"])
    checked(Path(evaluator.__file__), control["evaluation"]["sha256"])
    prices = json.loads(checked(matched.OUTPUT, split.MATCHED).read_bytes())
    checked(Path(matched.__file__), prices["program"]["sha256"])
    prior, _ = anchor.controls()
    plans = evaluator.construct()
    groups, axes_ = axes(plans.ids)
    inputs, coverage = requests(plans)
    reports = {}
    for subset, active in (("full", np.ones(len(groups), bool)), ("refit", ~exclusion(plans.ids, groups))):
        require(active.sum() == prior[subset]["n"], "changed exposure mask")
        for basis, axis in axes_.items():
            labels, assignment = np.unique(axis, return_inverse=True)
            receivers = prior[subset]["fits"][basis]
            pooled = prices[subset][basis]["fits"]
            for label in labels:
                evaluator.partition(groups, axis, active, label, receivers[str(label)])
            name = f"{subset}_{basis}"
            prior_fit = direct["models"][name]
            require([str(k) for k in labels] == prior_fit["fold_order"], "different fold binding")
            frozen = checked(base / f"{name}.json", prior_fit["package"]["sha256"]).read_bytes()
            path = stage / f"{name}.json"
            path.write_bytes(package(labels, frozen, pooled))
            payload = path.read_bytes()
            reports[name] = dict(weights=file_digest(path), variants={})
            for variant in VARIANTS:
                models = [issuer.LeaderIssuer(payload, variant=variant, fold=i) for i in range(len(labels))]
                scores = expected(plans, axis, receivers, pooled, variant)
                reports[name]["variants"][variant] = compare(
                    plans, inputs, active, assignment, models, scores, variant
                )
    return dict(
        coverage=coverage,
        checks=reports,
        observations=choice.OBSERVED,
        direct_archive=DIRECT,
        prices=split.MATCHED,
        primary=PINS["issued_keys"],
        writer=choice.base.RELEASE,
        receivers=choice_attribution.PRIMARY,
        source=file_digest(Path(issuer.__file__)),
        direct=file_digest(Path(direct_issue.__file__)),
        verifier=file_digest(Path(__file__)),
        allow_promotion=False,
        usage=process(),
        scope="Held development coefficient roundtrip only. Mean-fold predictions not evaluated.",
    )


if __name__ == "__main__":
    require(not TARGET.exists(), "portable package already exists")
    with tempfile.TemporaryDirectory(dir=TARGET.parent) as temp:
        stage = Path(temp)
        report = run(stage)
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        stage.rename(TARGET)
    print(report["coverage"], report["usage"])
