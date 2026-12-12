"""Family-disjoint selection across fixed, acquisition-defined development domains.

Run under cpujob from the main checkout with python -m scripts.posterior.domains.
No model fitting. The selector receives only source ranks and source library IDs.
Held outcomes are used by the external judge after model choice.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import Judge, require, roster
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.posterior import selection
from scripts.posterior.prepare import digest
from scripts.posterior.protocol import SIGNED, bind_slots, verify_run

Q = "splits/queries.parquet"
S = "corpus/spectra_store/meta.parquet"
FRAME = "tmp/redteam_20261208/panel/w1_frame.parquet"
PAIR = "tmp/issuer_v32_5eng_e2e_20261206/v32_5eng_coalesce_sawri/paired_vs_v8_526.parquet"
V13 = "tmp/v13_baselines_20261209/w1_v13_c2off_nowrites.parquet"
V7 = "tmp/serve_errors_20261128/w1_v7fix_oof_rr.parquet"
INPUTS = {
    Q: "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f",
    S: "c3c4efe11b37fd783266cbc938a57c30d4c829d1bd8497a46c7d2c20e17f6790",
    FRAME: "0a2ae10a035399ef032a7028478f875654092c21165be8f008b8f57e7503dca2",
    V13: "86bd4434410dc93fc2daeb916be2ee837a7b7f2380ae09b89f7dc19ebc74c0b6",
    V7: "69fb812d9964fe8661a1833f21b67b92c320fa939522ca0eb83c6664dafd48c7",
    PAIR: "e2ffef65b45cc4d6c52141548c4c8dc5c9369a209ff51f9a8ee32776e80ec8e0",
}
LEGACY = (
    "v2base",
    "e7",
    "k_np22",
    "e7fix_k",
    "joint_x2_hn",
    "P6",
    "v3_jepa_s2",
    "npv_s2",
    "A3",
    "s2_readout",
    "v3_frag_s2",
    "W1",
    "c2",
    "rel510",
)
LIBRARIES = ("enveda-180", "enveda-np-examples", "gnps", "riken", "pluskal_ms2", "mona", "spectraverse")
SIGNED_SHA = "df68e561bd76db27d91449e6d4e4716cbe67e9e0955dcc039be4237bae2b878b"
AXES = ("library", "instrument", "polarity", "multiplicity", "precursor")
SUPPORT = ("np250", "np_lowlit", "np_highlit", "heavy550_notwin", "pub", "e180", "c3")
METHODS = ("pooled", "minimax")
DRAWS = 4096


def family_union(original, qids, links):
    """Transitive closure of the W1 family map and the panel's own map."""
    _, family = np.unique(original, return_inverse=True)
    roots = np.arange(family.max() + 1)

    def root(i):
        while i != roots[i]:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    seen = {}
    for qid, label in zip(qids, links, strict=True):
        a = root(family[qid])
        b = root(seen.setdefault(label, a))
        roots[a] = b
    return np.unique([root(i) for i in family], return_inverse=True)[1]


def acquisition_axes(queries: pl.DataFrame, spectra: pl.DataFrame):
    """No class, answer identity, synthetic neutral mass or score inputs."""
    owners = queries.select("qid", "mol_id", "spectra").explode("spectra", empty_as_null=True)
    rows = owners["spectra"].to_numpy()
    require(
        not owners["spectra"].null_count()
        and rows.min() >= 0
        and rows.max() < spectra.height
        and len(np.unique(rows)) == len(rows),
        "missing or repeated scan index",
    )
    raw = spectra[rows]
    require(raw["mol_id"].equals(owners["mol_id"]), "scan and query owners differ")
    require(np.isfinite(raw["precursor_mz"].to_numpy()).all(), "missing measured precursor")
    agg = (
        raw.with_columns(qid=owners["qid"])
        .group_by("qid")
        .agg(
            pl.col("lib", "domain", "mode").unique().sort().str.join("+"),
            pl.len().alias("scans"),
            pl.col("precursor_mz").median(),
        )
        .sort("qid")
    )
    require(agg["qid"].equals(queries["qid"]), "acquisition order mismatch")
    require(set(agg["mode"]) <= {"positive", "negative", "negative+positive"}, "unknown polarity")
    require(all(s and "+" not in s for s in agg["lib"]), "source crosses libraries")
    return pl.DataFrame(
        {
            "library": [s if s in LIBRARIES else "other" for s in agg["lib"]],
            "instrument": [s if s in {"timstof", "orbitrap", "qtof"} else "other" for s in agg["domain"]],
            "polarity": agg["mode"],
            "multiplicity": np.where(agg["scans"].to_numpy() > 1, "multiple", "single"),
            "precursor": np.where(agg["precursor_mz"].to_numpy() >= 550, "high", "low"),
        }
    )


def _design(data, panel, cells):
    def read(path, *columns):
        return pl.read_parquet(checked(data / path, INPUTS[path]), columns=list(columns))

    q = read(Q, "mol_id", "spectra").with_row_index("qid")
    family = read(FRAME, "qid", "family", "scans").sort("qid")
    require(
        q.height == q["mol_id"].n_unique() == 2750
        and q["qid"].equals(family["qid"])
        and q["spectra"].list.len().equals(family["scans"]),
        "changed W1 roster",
    )
    axes = acquisition_axes(q, read(S, "mol_id", "lib", "domain", "mode", "precursor_mz"))
    qids = {m: i for i, m in enumerate(q["mol_id"])}
    views = np.array([qids[int(uid.split(":")[1])] for uid in panel["uid"]])
    merged = family_union(family["family"].to_numpy(), views, panel["family"])
    exact = views[cells["v13_C1C2"] | cells["c3"]]
    require(len(np.unique(views)) == 954 and len(exact) == len(np.unique(exact)) == 845, "bad view mapping")
    return axes.with_columns(
        qid=q["qid"],
        family=merged,
        historical=np.isin(q["qid"].to_numpy(), exact),
        remainder=~np.isin(merged, merged[views]),
    ), exact


def _historical(data, frame):
    def read(path, n, *columns):
        tab = pl.read_parquet(checked(data / path, INPUTS[path]), columns=["qid", *columns]).sort("qid")
        require(
            tab.height == tab["qid"].n_unique() == n and tab["qid"].min() >= 0 and tab["qid"].max() < 2750,
            "archive qids changed",
        )
        return tab.with_columns(pl.col("qid").cast(pl.UInt32))

    rows = read(FRAME, 2750, *LEGACY)
    v7 = read(V7, 2750, "rr_score_oof").rename({"rr_score_oof": "v7-fix"})
    pair = read(PAIR, 2750, "control_rr", "candidate_rr").rename(
        {"control_rr": "v8", "candidate_rr": "v15.9"}
    )
    v13 = read(V13, 2736, "rr_v13_shipped", "writer_exposure").rename({"rr_v13_shipped": "v13"})
    combined = rows.hstack(v7.drop("qid")).hstack(pair.drop("qid"))
    missing = {c: int((~np.isfinite(combined[c].to_numpy())).sum()) for c in combined.columns[1:]}
    admitted = combined.select("qid", *(c for c, n in missing.items() if not n))
    matched = admitted.join(v13, how="inner", on="qid", validate="1:1").sort("qid")
    require(matched.height == 2736 and "v8" in admitted.columns, "no matched archive")
    clean = matched.filter(pl.col("writer_exposure").is_in(["analogue", "unseen"]))
    variants = {
        "full": admitted,
        "matched": matched.drop("writer_exposure"),
        "writer_clean": clean.drop("writer_exposure"),
    }
    reports = {}
    for name, scores in variants.items():
        cohort = frame[scores["qid"].to_numpy()]
        reports[name] = benchmark(cohort, scores, "v8", panel_transfer=True)
    return {"missing": missing | {"v13": 14}, "studies": reports}


def _current(data, panel, frame, exact):
    # Reuse the first two releases' complete verifier and add the independently
    # recompiled signed study. The signed control is a distinct fit.
    root = selection.ROOT
    groups, _, cells, rr, fixed, _ = selection._inputs(data, root)
    require(np.array_equal(groups, panel["family"].to_numpy()), "different panel grouping")
    keep = cells["v13_C1C2"] | cells["c3"]
    checked(root / "signed/train.json", SIGNED_SHA)
    fit = verify_run(root / "signed", selection.PREP)
    require(fit["study"] == "signed", "wrong extended study")
    slots = pl.read_parquet(root / "rows.parquet").rename({"query_id": "uid"})
    judge = Judge.build(panel, slots)
    require(judge.ids.equals(slots.select("uid", "metric_key")), "slot order changed")
    with np.load(root / "signed/scores.npz", allow_pickle=False) as scores:
        ix = bind_slots(
            scores["slots"], scores["questions"], slots["representative"].to_numpy(), judge.starts
        )
        for arm in SIGNED:
            values = scores[arm]
            require(values.shape == scores["slots"].shape, "incomplete signed ratings")
            rr[f"signed/{arm}"] = judge.rr(values[ix])
    require(len(rr) == 24, "unexpected current menu")
    scores = pl.DataFrame({"qid": exact, **{name: row[keep] for name, row in rr.items()}})
    return benchmark(
        frame[exact],
        scores,
        selection.CONTROL,
        refs={k: v[keep] for k, v in fixed.items()},
        slices={k: cells[k][keep] for k in SUPPORT},
    )


def _weighted(w, group, values):
    # Absolute indices into the same draws preserve covariance across domains.
    ids, inverse = np.unique(group, return_inverse=True)
    sums = np.zeros((len(ids), values.shape[1] + 1))
    np.add.at(sums, inverse, np.c_[values, np.ones(len(group))])
    return w[:, ids] @ sums


def choose(values, libraries, group, weights):
    """Select without accepting target values or target membership as parameters."""
    totals = np.zeros((len(weights), values.shape[1] + 1))
    worst = np.zeros((len(weights), values.shape[1]))
    for lib in np.unique(libraries):
        mask = libraries == lib
        sums = _weighted(weights, group[mask], values[mask])
        totals += sums
        means = sums[:, :-1] / sums[:, -1:]
        worst = np.maximum(worst, means.max(1, keepdims=True) - means)
    require((totals[:, -1] > 0).all(), "empty source after family purge")
    mean = totals[:, :-1] / totals[:, -1:]
    return {"pooled": mean.argmax(1), "minimax": worst.argmin(1)}, mean


def _interval(vector):
    return {"estimate": float(vector[0]), "paired95": np.quantile(vector[1:], [0.025, 0.975]).tolist()}


def _decisions(source, target):
    left, right = np.triu_indices(len(source), 1)
    direction = source[left] - source[right]
    delta = (target[left] - target[right]) * np.sign(direction)
    selected = delta[np.abs(direction) >= 0.01 - 1e-12]
    return {
        "n_decisions": len(selected),
        "reversed": int((selected < -1e-12).sum()),
        "mean_regret": float(np.maximum(-selected, 0).mean()) if len(selected) else None,
    }


def _read_target(names, predicted, source, test, test_group, weights, control):
    sums = _weighted(weights, test_group, test)
    means = sums[:, :-1] / sums[:, -1:]
    report = {
        "source": dict(zip(names, source[0].tolist(), strict=True)),
        "target": dict(zip(names, means[0].tolist(), strict=True)),
        "oracle": names[means[0].argmax()],
        "decisions": _decisions(source[0], means[0]),
    }
    regret = {}
    rows = np.arange(len(weights))
    for method, choice in predicted.items():
        selected = means[rows, choice]
        regret[method] = means.max(1) - selected
        report[method] = {
            "arm": names[choice[0]],
            "regret": _interval(regret[method]),
            "gain": _interval(selected - means[:, control]),
        }
    return report, regret


def _slices(results, y, weights, families, choices, control, refs, slices):
    """Secondary diagnostics, joined after choices. Refit the selector in every resample."""
    rows = np.arange(len(weights))
    for name, mask in slices.items():
        if not np.any(mask):
            results[name] = {"n": 0}
            continue
        out = {"n": int(mask.sum())}
        selected = {m: np.zeros(len(weights)) for m in METHODS}
        for target, predictions in choices:
            sub = mask & target
            if not sub.any():
                continue
            totals = _weighted(weights, families[sub], y[sub])
            for m in METHODS:
                selected[m] += totals[rows, predictions[m]]
        base = np.column_stack([y[:, control], *refs.values()])
        denom = _weighted(weights, families[mask], base[mask])
        means = denom[:, :-1] / denom[:, -1:]
        for m in METHODS:
            scores = selected[m] / denom[:, -1]
            out[m] = {
                "score": _interval(scores),
                "gain": _interval(scores - means[:, 0]),
                "references": {k: _interval(scores - means[:, i]) for i, k in enumerate(refs, 1)},
            }
        results[name] = out


def benchmark(frame, scores, control, *, panel_transfer=False, refs=None, slices=None, draws=DRAWS):
    """Score any *complete* frozen score ledger with externally assigned acquisition axes.

    Rows are joined in checked qid order. Column order defines tie breaking.
    Optional reference and supporting slice arrays must also follow the qid order.
    """
    require(
        frame["qid"].equals(scores["qid"]) and frame["qid"].n_unique() == frame.height,
        "different or repeated owner IDs",
    )
    names = [n for n in scores.columns if n != "qid"]
    require(control in names and len(names) > 1, "invalid menu")
    base = names.index(control)
    y = scores.select(names).to_numpy()
    require(np.isfinite(y).all() and (y >= 0).all() and (y <= 1).all(), "invalid or missing RR")
    _, groups = np.unique(frame["family"].to_numpy(), return_inverse=True)
    n = int(groups.max()) + 1
    weights = np.random.default_rng(20261211).exponential(size=(draws + 1, n))
    weights[0] = 1
    libraries = frame["library"].to_numpy()
    summary = {
        "n": len(frame),
        "n_families": n,
        "control": control,
        "pooled_means": dict(zip(names, y.mean(axis=0).tolist(), strict=True)),
        "axes": {},
    }
    worst = {k: np.zeros(draws + 1) for k in METHODS}
    for axis in (*AXES, *(["old_panel"] if panel_transfer else [])):
        targets = {}
        choices = []
        if axis == "old_panel":
            domains = {"remainder": frame["remainder"].to_numpy()}
        else:
            labels = frame[axis].to_numpy()
            domains = {v: labels == v for v in np.unique(labels)}
        if len(domains) < 2 and axis != "old_panel":
            summary["axes"][axis] = {"unavailable": "single-domain population"}
            continue
        for label, test in domains.items():
            train = ~np.isin(groups, groups[test])
            if axis == "old_panel":
                train &= frame["historical"].to_numpy()
            require(test.any() and train.any(), f"{axis} lacks nonempty disjoint support")
            prediction, source = choose(y[train], libraries[train], groups[train], weights)
            held, regret = _read_target(names, prediction, source, y[test], groups[test], weights, base)
            held.update(
                n_train=int(train.sum()),
                n_target=int(test.sum()),
                n_purged=int((~train & ~test).sum()),
                n_target_families=len(np.unique(groups[test])),
            )
            targets[label] = held
            choices.append((test, prediction))
            if axis != "old_panel":
                for k in METHODS:
                    worst[k] = np.maximum(worst[k], regret[k])
        summary["axes"][axis] = {"targets": targets}
        if axis != "old_panel":
            require(np.all(np.sum(list(domains.values()), axis=0) == 1), "overlapping or missing domains")
            support = {"all": np.ones(len(frame), bool)} | (slices or {})
            metrics = {}
            _slices(metrics, y, weights, groups, choices, base, refs or {}, support)
            summary["axes"][axis]["support"] = metrics
    summary["worst_across_axes"] = {k: _interval(v) for k, v in worst.items()}
    summary["minimax_minus_pooled_worst"] = _interval(worst["minimax"] - worst["pooled"])
    return summary


def evaluate(data: Path):
    panel, cells = roster(data)
    frame, exact = _design(data, panel, cells)
    historical = _historical(data, frame)
    current = _current(data, panel, frame, exact)
    return {
        "scope": "Retrospective leave-domain selector stress on frozen development scores, no board calibration.",
        "allow_promotion": False,
        "bayesian_bootstrap_draws": DRAWS,
        "inputs": INPUTS,
        "canonical_prepare_sha256": selection.PREP,
        "canonical_releases": selection.RELEASES,
        "signed_sha256": SIGNED_SHA,
        "script_sha256": digest(Path(__file__)),
        "current": current,
        "historical": historical,
        "usage": process(),
    }


if __name__ == "__main__":
    path = Path("data/tmp/blind_replay_20261211/domains.json")
    report = evaluate(Path("data"))
    payload = json.dumps(report, allow_nan=False)
    with path.open("x") as stream:
        stream.write(payload + "\n")
    print(path, report["usage"])
