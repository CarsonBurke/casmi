"""Recover each historical Direct key and score using the standalone ranker.

The only role of evaluation metadata is to assign the already-fitted fold
and check grades *after* comparing the issued keys and numerical values.
No model is fitted. Run under cpujob from the project root.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor, choice, choice_attribution, choice_observations, direct_issue
from scripts.discovery import arbitrate as base
from scripts.discovery import arbitrate_sensitivity as purge
from scripts.posterior.domains import _design

TARGET = base.ROOT / "direct_issue"


def packages(report):
    """Export numerical ranks only. Store fold labels in the external verification receipt."""
    require(report["features"][:16] == list(direct_issue.DIRECT), "changed Direct design")
    for population in ("full", "refit"):
        for axis in ("panel", "libraries"):
            fits = report[population]["fits"][axis]
            names = sorted(fits)

            def coefficients(label, width, fits=fits, names=names):
                raw = np.array([fits[k]["weights"][label] for k in names])
                require(raw.shape == (len(names), width + len(base.OUTSIDE)), "unknown fit shape")
                return raw[:, :width]

            payload = direct_issue.pack_weights(coefficients("direct", 16), coefficients("global", 6))
            yield population, axis, names, payload


def slates(ids, keys, menu):
    """Reissue from complete raw primary rows. Include duplicate search drawings before collapse."""
    search = (
        pl.scan_parquet(
            checked(base.DATA / "tmp/reach_vs_order_20261211/v32_rows.parquet", PINS["issued_keys"])
        )
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select("uid", "mk", "score")
        .group_by("uid")
        .agg("mk", "score")
        .sort("uid")
        .collect()
    )
    require(ids.equals(search["uid"]), "different search order")
    writer = base.read_writer(ids)
    offers = dict(writer.sort("uid", "writer_rank").group_by("uid").agg("mk").iter_rows())
    start = time.process_time()
    lists = [
        direct_issue.shortlist(zip(k, s, strict=True), offers.get(u, ())) for u, k, s in search.iter_rows()
    ]
    cpu = time.process_time() - start
    require([k for rows in lists for k in rows.keys] == keys.tolist(), "different support or key order")
    require(np.array_equal(np.vstack([s.origin for s in lists]), menu.x["global"]), "origin mismatch")
    return lists, cpu


def evidence(ids, slates, table, writer, observed):
    # No new fingerprints. Read the same two cache generations used at registration.
    fp = choice_observations.fingerprints(table, writer)
    phys = table.select("log_p_ppm", "log_p_iso", "log_L_E").to_numpy()
    enc_path = base.DATA / "tmp/v32_full_slates_20261211/spec2fp_query_cache_1012q.npz"
    with np.load(checked(enc_path, choice_observations.ENC), allow_pickle=False) as z:
        enc = dict(z)
    index = {int(i): j for j, i in enumerate(enc["mol_ids"])}
    require(len(index) == len(enc["mol_ids"]) == 954, "bad spectrum ordering")
    model = direct_issue.InverseProjection(
        enc["mol_m2_weight_t"], enc["mol_bias"], enc["tau_joint"][0], enc["nb_coeff"][0]
    )
    offset = 0
    obs = []
    start = time.process_time()
    for uid, s in zip(ids, slates, strict=True):
        j = index[int(uid.split(":")[1])]
        packed = {k: fp[offset + i] for i, k in enumerate(s.keys)}
        physical = {k: tuple(phys[offset + i]) for i, k in enumerate(s.keys) if np.isfinite(s.search_rank[i])}
        obs.append(model.evidence(s, packed, physical, z_spec=enc["z_spec"][j], z_rank=enc["z_rank"][j]))
        offset += len(s.keys)
    elapsed = time.process_time() - start
    raw = np.array([e[k][:4] for s, e in zip(slates, obs, strict=True) for k in s.keys])
    inverse_error = float(np.max(np.abs(observed[:, :4] - raw)))
    require(inverse_error <= 1e-11, f"inverse mismatch {inverse_error}")
    return obs, inverse_error, elapsed


def verify(slates, observations, menu, weights, names, active, axis, payload, variant):
    # Unlike the training code, scoring receives one query's proposal list and
    # actual evidence. Each model instance has fixed coefficients across calls.
    expected = choice_attribution.reconstruct(menu, axis, weights, variant)
    models = [direct_issue.DirectIssuer(payload, fold=i, variant=variant) for i in range(len(names))]
    fold = {name: model for name, model in zip(names, models, strict=True)}
    issued = np.full_like(expected, np.nan)
    rank_order = []
    elapsed = 0.0
    starts = np.r_[menu.start, len(expected)]
    for i in np.flatnonzero(active):
        s = slates[i]
        piece = slice(starts[i], starts[i + 1])
        target = np.lexsort((s.keys, -expected[piece]))
        issuer = fold[str(axis[i])]
        start = time.process_time()
        score = issuer.score(s, observations[i] if variant == "direct" else {})
        order = np.lexsort((s.keys, -score))
        elapsed += time.process_time() - start
        require(np.array_equal(order, target), "different deterministic ranks")
        issued[piece] = score
        rank_order.append(order)
    selected = active[menu.owner]
    error = float(np.max(np.abs(issued[selected] - expected[selected])))
    require(error <= 1e-11, f"rank logit discrepancy {error}")
    return (
        issued[selected],
        rank_order,
        dict(max_abs_delta=error, keys=int(selected.sum()), queries=len(rank_order), issue_cpu_s=elapsed),
    )


def grade(rows, slates, menu, active, issued, orders, cells, registered, name):
    # The only join between true answers and issued lists.
    keys = [s.keys for s, take in zip(slates, active, strict=True) if take]
    truth = rows["truth_key"].to_numpy()[active]
    counts = np.diff(np.r_[menu.start, len(menu.owner)])[active]
    starts = counts.cumsum() - counts
    labels = np.concatenate([np.asarray(k) == t for k, t in zip(keys, truth, strict=True)])
    rr = np.nan_to_num(grouped_rr(starts, labels, issued), nan=0.0)
    deterministic = np.array(
        [
            next((1 / r for r, i in enumerate(order[:25], 1) if k[i] == t), 0.0)
            for k, t, order in zip(keys, truth, orders, strict=True)
        ]
    )
    scores = {k: float(rr[cells[k][active]].mean()) for k in purge.VIEWS}
    scores["exact"] = 0.85 * scores["v13_C1C2"] + 0.15 * scores["c3"]
    for metric, v in scores.items():
        require(abs(registered["scores"][metric][name] - v) < 1e-12, f"changed {metric} grade")
    return dict(
        exact=scores["exact"],
        changed_rr=int((np.abs(rr - deterministic) > 1e-12).sum()),
        max_abs_rr=float(np.abs(rr - deterministic).max()),
    )


def run():
    report, _ = anchor.controls()
    ids, d, keys, table, writer = choice.choice_inputs.inputs()
    keys = keys[d.retain]
    with np.load(checked(choice_observations.TARGET, choice.OBSERVED), allow_pickle=False) as z:
        obs = dict(z)
    require(obs["slots"].item() == choice_observations.slot_hash(table["uid"], keys), "changed observations")
    menu = choice.choice_model.menus(d, table.select("log_p_ppm", "log_p_iso", "log_L_E").to_numpy(), obs)
    lists, shortlist_cpu = slates(ids, keys, menu)
    physical, diff, projection_cpu = evidence(ids, lists, table, writer, obs["direct"])
    result = dict(
        reference=choice_attribution.PRIMARY,
        observations=choice.OBSERVED,
        issuer=file_digest(Path(direct_issue.__file__)),
        verifier=file_digest(Path(__file__)),
        max_inverse_delta=diff,
        shortlist_cpu_s=shortlist_cpu,
        projection_cpu_s=projection_cpu,
        selection_eligible=False,
        allow_promotion=False,
        models={},
    )
    panel, masks = roster(base.DATA)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    require(rows["uid"].equals(ids), "wrong held roster")
    cells = {k: m[exact] for k, m in masks.items()}
    frame, qids = _design(base.DATA, panel, masks)
    groups = frame[qids]["family"].to_numpy()
    path = base.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    axes = {
        "panel": np.array([meta["uid_to_fold"][u] for u in ids]),
        "libraries": frame[qids]["library"].to_numpy(),
    }
    refit = ~purge.exclusion(ids, groups)
    outputs = {}
    for pop, group, names, payload in packages(report):
        active = np.ones(len(ids), bool) if pop == "full" else refit
        axis = axes[group]
        weights = report[pop]["fits"][group]
        for name in names:
            held = active & (axis.astype(str) == name)
            train = active & ~np.isin(groups, groups[held])
            require(
                train.sum() == weights[name]["train"] and held.sum() == weights[name]["test"], "changed split"
            )
        label = f"{pop}_{group}"
        outputs[label] = payload
        model = result["models"][label] = dict(fold_order=names)
        for variant in ("direct", "global"):
            issued, orders, model[variant] = verify(
                lists, physical, menu, weights, names, active, axis, payload, variant
            )
            key = ("transfer_" if group == "libraries" else "") + variant
            model[variant].update(grade(rows, lists, menu, active, issued, orders, cells, report[pop], key))
    TARGET.mkdir(exist_ok=True)
    for label, value in outputs.items():
        path = TARGET / (label + ".json")
        if not path.exists():
            with path.open("xb") as f:
                f.write(value)
        require(path.read_bytes() == value, "changed package")
        result["models"][label]["package"] = file_digest(path)
    result["usage"] = process()
    return result


if __name__ == "__main__":
    result = run()
    with (TARGET / "report.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))
