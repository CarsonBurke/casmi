"""Grade two v33 development receipts under a fixed roster and controls.

Run python -m casmi.eval.screen CONTROL.receipt.json TRIAL.receipt.json.
This cannot authorize submission, consume a confirmation or select a different
population. A score change on a fixed historical slate has no such authority.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import _moved
from casmi.cache import generation_of
from casmi.eval import cumulative
from casmi.eval.replay import Judge, paired, require, roster
from casmi.eval.transfer import checked, intervention_backtest, prior_sensitivity
from casmi.usage import process

PINS = {
    "packer_meta": "c5b855226412f9048bdb7cd560648c5f23ae39dff026898eb1dbc884fa67b55e",
    "issued_keys": "d0e66bc4848222c3cf2f223e33f5c4597ed65a9316f49940b39351830d3ec8ee",
    "panel_meta": "6195be3350d09e12755e8d7b317d111873b0a8e9a69a6e4825752beb9e5d228b",
    "panel_v1": "65a463a3e79e44182e29c835d4dae2ce38611e5d7e097d9c95a1f3ba41d2bf17",
    "queries_parquet": "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f",
    "v13_replay": "86bd4434410dc93fc2daeb916be2ee837a7b7f2380ae09b89f7dc19ebc74c0b6",
    "evaluator": "c636272594c3ac2fb999fd795b453714227a408755763fd2b3e76acf5a9a7a8c",
}
GROUPS = {
    "shards": "1195f961b576a066ab37933d7a82a689b273e8f5a0f3391db824ab8cdf784ea7",
    "spectra": "eeb7770e8873fa74f478cdeb716dee8e6256cb3aaea46eefe827555e19a051f3",
}
ANCHOR_SHA = "83654c2a287592a52a94d6f56e2e25d3a3253b75aa053a31370d7f7fed8508f2"
DECISION_SHA = "c270dd2354e30761ef2a6884afe0a5f07168b5d84bf52b6b741718e4b963a975"
ROW_NAMES = {"ll_total": "", "cleared_ll_total": "_clear", "ll_phys": "_physical"}
N_ROWS = 572179
N_BAGS = 1012


def decision_exposure(data: Path, exact: pl.DataFrame) -> dict:
    """Bind the historical comparator to its label use, including supervised nulls."""
    path = checked(data / "tmp/historical_exposure_20261211/decision.parquet", DECISION_SHA)
    ledger = pl.read_parquet(path).sort("uid")
    ids = ["uid", "truth_key", "masked_c3"]
    require(
        ledger.select(ids).equals(exact.select(ids).sort("uid"))
        and ledger["uid"].n_unique() == len(ledger)
        and not any(ledger.null_count().row(0)),
        "v13 exposure roster mismatch",
    )
    slot = ledger["slot_target_present"] | ledger["slot_target_null"]
    active = slot | ledger["arm_positive"]
    require(
        not (ledger["slot_target_present"] & ledger["slot_target_null"]).any()
        and slot.equals(ledger["slot_active"])
        and active.equals(ledger["decision_active"]),
        "inconsistent v13 decision supervision",
    )
    family = ledger["merged_family"].to_numpy()
    unseen = ~np.isin(family, family[active.to_numpy()])
    return {
        "archive_sha256": ANCHOR_SHA,
        "decision_sha256": DECISION_SHA,
        "applies_to": ["v13_oracle", "v13_raw_window"],
        "owners": len(ledger),
        "slot_positives": ledger["slot_target_present"].sum(),
        "slot_nulls": ledger["slot_target_null"].sum(),
        "decision_exposed": active.sum(),
        "unexposed_owners_after_family_exclusion": int(unseen.sum()),
        "selection_eligible": False,
        "scope": "Historical fitted references only. A mass filter cannot undo supervised decision fitting.",
    }


def anchors(data: Path, panel: pl.DataFrame) -> dict[str, np.ndarray]:
    columns = {"rr_ship_oracle": "v13_oracle", "rr_ship_raw": "v13_raw_window", "v32_rr": "v32"}
    ids = ["uid", "truth_key", "family"]
    table = pl.read_parquet(
        checked(data / "tmp/reach_vs_order_20261211/per_query.parquet", ANCHOR_SHA),
        columns=ids + list(columns),
    ).sort("uid")
    require(table.select(ids).equals(panel.select(ids)), "wrong anchor identities")
    return {k: table[col].to_numpy() for col, k in columns.items()}


def _issue_context(m: dict, report: dict) -> str:
    """Bind a checkpoint's execution and comparators, excluding output paths and timing."""
    policy = report["training_policy"]
    context = dict(
        inputs={
            k: v["sha256"]
            for k, v in m.items()
            if isinstance(v, dict) and "sha256" in v and k not in ("checkpoint", "oof", "report")
        },
        groups={k: [entry["sha256"] for entry in m[k]] for k in GROUPS},
        code={name: f["sha256"] for name, f in m["scoring_code"].items()},
        versions=m["versions"],
        mode=m["scoring_mode"],
        generation=(m["molecule_store"] or {}).get("generation"),
        ema=report["checkpoint"]["used_ema"],
        k=report["checkpoint"]["effective_k_total"],
        anchor_column=report["anchor"].split(":", 2)[-1],
        policy_k=policy["top_k"] if policy else None,
    )
    return cumulative.digest(cumulative.encode(context))


def register_publication(data, bindings, report, cells, outcomes):
    """Register every development headline before disclosure, including failed diagnostics."""
    # The signed panel uses w1:<owner> IDs. Check overlap even for a copied
    # subset with new metadata. Unrelated synthetic panels have no ledger.
    pinned = any(
        (bindings.get(k) or {}).get("sha256") == PINS[k] for k in ("packer_meta", "panel_meta", "issued_keys")
    )
    supplied = set(cells["all_1012"])
    if not pinned and not any(u.startswith("w1:") for u in supplied):
        return None
    panel, masks = roster(data)
    if not pinned and supplied.isdisjoint(panel["uid"]):
        return None
    for name in ("v13_C1C2", "c3"):
        expected = set(panel["uid"].to_numpy()[masks[name]])
        require(
            name in cells and len(cells[name]) == len(expected) and set(cells[name]) == expected,
            "partial or changed development panel",
        )
    keep = masks["v13_C1C2"] | masks["c3"]
    ids = panel["uid"].to_numpy()[keep].tolist()
    require(set(ids) <= supplied, "partial development panel")
    ref = anchors(data, panel)["v32"][keep]

    def vector(name):
        require(
            outcomes and name in outcomes and all(uid in outcomes[name] for uid in ids),
            "incomplete publication RR",
        )
        values = np.asarray([outcomes[name][uid] for uid in ids], dtype=float)
        require(np.all((values >= 0) & (values <= 1)), "invalid publication RR")
        return values

    arms = {k: vector(k) for k in cumulative.ISSUE_ARMS}
    anchor = vector("anchor")
    contrasts = {k: rr - ref for k, rr in arms.items()}
    contrasts.update({"headline_" + k: arms[k] - anchor for k in cumulative.HEADLINES})
    if report["training_policy"] is not None:
        for key in cumulative.POLICY:
            contrasts[key] = arms[key.removeprefix("policy_")] - vector(key)
    return cumulative.record(
        data,
        ids,
        masks["v13_C1C2"][keep],
        cumulative.ISSUE,
        _issue_context(bindings, report),
        bindings["checkpoint"]["sha256"],
        contrasts,
    )


def _publication(m, report):
    if m["evaluator"]["sha256"] == cumulative.LEGACY_EVALUATOR:
        require("publication" not in m and "publication" not in report, "unexpected legacy publication")
        return None
    issued = m.get("publication")
    key = cumulative.digest(
        cumulative.encode([cumulative.ISSUE, _issue_context(m, report), m["checkpoint"]["sha256"]])
    )
    require(
        issued and issued == report.get("publication") and issued["comparison"] == key,
        "missing or different panel publication",
    )
    # Do not expose stale intervals from the issue-time head as current.
    return {k: issued[k] for k in ("comparison", "as_of", "allow_promotion")}


def _verify_file(entry: dict, pin: str | None = None) -> Path:
    require(entry and (pin is None or entry["sha256"] == pin), "unregistered input")
    return checked(Path(entry["path"]), entry["sha256"])


def check_report(m: dict, report: dict) -> None:
    """Recheck material numeric gates even if the run was started with relaxed cutoffs."""
    require(m["schema"] == "casmi.v33.panel.v1" and m["diagnostic_only"] is True, "unknown panel")
    gates = report["validation_gates"]
    require(
        m["n_rows"] == report["n_rows"] == N_ROWS
        and m["n_gate_bags"] == gates["n_gate_bags"] == m["n_bags"] == report["n_bags"] == N_BAGS,
        "partial panel or partial gates",
    )
    require(m["prior_clear_col_indices"] == list(range(1, 12)), "incomplete prior mask")
    ck = report["checkpoint"]
    require(ck["step"] > 0 and ck["used_ema"] is m["used_ema"] is True, "requires trained EMA")
    require(
        Path(ck["ckpt_path"]).resolve() == Path(m["checkpoint"]["path"]).resolve(), "different checkpoint"
    )
    require(
        m["all_gates_passed"] is gates["all_gates_passed"] is report["all_gates_passed"] is True
        and gates["failed_gates"] == m["failed_gates"] == [],
        "failed panel gates",
    )
    swap = gates["joint_same_formula_swap"]
    for stream in ("ll_phys", "ll_total"):
        block = swap[stream]
        require(
            block["same_formula_n_pairs"] > 0
            and all(0 <= block[k] <= 0.52 for k in ("per_bag_auroc", "overall_auroc", "same_formula_auroc")),
            "failed spectrum swap",
        )
    bias = gates["train_truth_rival_bias"]
    require(bias["n_compared_bags"] > 0 and abs(bias["mean_bag_bias_nats"]) <= 0.15, "training rival bias")


def scoring_code(files: dict) -> dict[str, str]:
    required = {
        "v33/joint_forward_pairformer.py",
        "v33/bilateral_pairformer.py",
        "v33/bilateral_packer.py",
        "v33/async_pack.py",
        "forward/physics_v5.py",
        "molstore.py",
        "cache.py",
        "heavy_overlay.py",
        "metric.py",
        "e2s/gpumatch.py",
        "e2s/kpack.py",
    }
    require(files and required.issubset(files), "missing scoring code")
    for name, entry in files.items():
        current = _moved.current_path(f"src/casmi/{name}")  # a name is a file's place before the layer layout
        places = ("/casmi/" + name, *(["/" + current.removeprefix("src/")] if current else []))
        require(Path(entry["path"]).as_posix().endswith(places), "misbound scoring source")
        _verify_file(entry)
    return {name: item["sha256"] for name, item in files.items()}


def panel_protocol(m: dict, report: dict) -> dict:
    """Check the feature row space and effective gate and scoring settings."""
    required = {"v13_C1": 48, "v13_C2": 559, "v13_C3": 405, "c3": 238, "all_1012": N_BAGS}
    require(required.items() <= report["cell_counts"].items(), "changed panel denominator")
    store = m.get("molecule_store")
    require(
        store
        and store["n_rows"] == N_ROWS
        and store["generation"]
        and generation_of(Path(store["root"])) == store["generation"],
        "missing or changed molecule row generation",
    )
    mode = m.get("scoring_mode")
    require(
        mode
        and mode == report["scoring_mode"]
        and mode["device"]
        and type(mode["bf16"]) is bool
        and mode["batch_size"] > 0
        and mode["swap_permutations"] > 0
        and isinstance(mode["swap_seed"], int),
        "missing or inconsistent scoring mode",
    )
    require(Path(report["oof_parquet"]).resolve() == Path(m["oof"]["path"]).resolve(), "wrong score tape")
    exposure = m.get("declared_training_exposure")
    require(
        exposure
        and exposure == report["declared_training_exposure"]
        and exposure["n_missing_identity"] == 0
        and 0 <= exposure["n_shared_queries"] <= N_BAGS,
        "incomplete training exposure audit",
    )
    return {
        "scoring_mode": mode,
        "molecule_generation": store["generation"],
        "declared_training_exposure": exposure,
    }


def read_release(path: Path) -> tuple[dict, pl.DataFrame]:
    raw = path.read_bytes()
    m = json.loads(raw)
    for name, pin in PINS.items():
        if name == "evaluator" and m[name]["sha256"] == cumulative.LEGACY_EVALUATOR:
            pin = cumulative.LEGACY_EVALUATOR
        _verify_file(m[name], pin)
    for name in ("anchor", "policy_slate", "policy_selector", "heavy_overlay_recipe"):
        if name in m:
            _verify_file(m[name])
    for name, expected in GROUPS.items():
        group = m[name]
        digest = hashlib.sha256("".join(item["sha256"] for item in group).encode()).hexdigest()
        require(digest == expected, f"different {name}")
        for item in group:
            _verify_file(item)
    _verify_file(m["checkpoint"])
    report = json.loads(_verify_file(m["report"]).read_bytes())
    check_report(m, report)
    protocol = panel_protocol(m, report)
    policy = report["training_policy"]
    require(
        (policy is not None) == ("policy_slate" in m) == ("policy_selector" in m), "missing policy inputs"
    )
    rows = (
        pl.read_parquet(
            _verify_file(m["oof"]),
            columns=["qid", "metric_key", "issued_key", "smiles", *ROW_NAMES, "cleared_ll_phys"],
        )
        .rename({"qid": "uid"})
        .sort("uid", "metric_key")
    )
    require(path.read_bytes() == raw, "receipt changed during grading")
    return {
        "checkpoint": m["checkpoint"]["sha256"],
        "evaluator": m["evaluator"]["sha256"],
        "publication": _publication(m, report),
        "receipt": hashlib.sha256(raw).hexdigest(),
        "versions": m["versions"],
        "scoring_code": scoring_code(m.get("scoring_code")),
        "policy": None
        if policy is None
        else {
            "top_k": policy["top_k"],
            "selector": m["policy_selector"]["sha256"],
            "slate": m["policy_slate"]["sha256"],
        },
        **protocol,
    }, rows


def bound_scores(judge: Judge, census: pl.DataFrame, rows: pl.DataFrame, name: str) -> dict:
    ids = ["uid", "metric_key", "smiles", "issued_key"]
    require(rows.select(ids).equals(census.select(ids)), "unregistered drawing or key")
    require(rows.select("uid", "metric_key").equals(judge.ids), "wrong score ordering")
    require(
        np.array_equal(rows["ll_phys"].to_numpy(), rows["cleared_ll_phys"].to_numpy()),
        "physical scores changed under prior clearing",
    )
    return {name + suffix: judge.rr(rows[col].to_numpy()) for col, suffix in ROW_NAMES.items()}


def stress(data: Path, scores: dict, name: str) -> dict:
    full = {key: scores[key][name] for key in ("v13_C1", "v13_C2", "c3")}
    return prior_sensitivity(data, full, scores["v13_C2"][name + "_clear"])


def development_views(data: Path) -> tuple[pl.DataFrame, dict]:
    panel, cells = roster(data)
    path = data / "tmp/blind_replay_20261211/exposure_by_stage.json"
    masks = json.loads(path.read_bytes())["masks"]
    require(
        hashlib.sha256(json.dumps(masks, sort_keys=True).encode()).hexdigest()
        == "4c05c3e1c49c3b247f8071c5dd0c8e2744523295c2d02e5c3ab6f89c6cb33a2b",
        "changed Arm A exposure flags",
    )
    keep = ~np.isin(panel["truth_key"].to_numpy(), list(set().union(*masks.values())))
    cells["arm_a_members"] = cells["v13_C1C2"] & keep
    cells["arm_a_masked"] = cells["c3"] & keep
    require(
        (cells["arm_a_members"].sum(), cells["arm_a_masked"].sum()) == (521, 206), "changed exposure view"
    )
    return panel, cells


def anchor_check(data: Path) -> dict:
    """Reproduce v32's archived scores from the census before comparing either reference."""
    panel, cells = development_views(data)
    canon = checked(data / "tmp/reach_vs_order_20261211/v32_rows.parquet", PINS["issued_keys"])
    raw = pl.read_parquet(canon, columns=["uid", "metric_key", "mk", "score", "is_alt_precursor_hyp"])
    require(raw.height == N_ROWS, "incomplete archive")
    raw = raw.filter(pl.col("is_alt_precursor_hyp") == 0).sort("uid", "metric_key")
    v32 = Judge.build(panel, raw).rr(raw["score"].to_numpy())
    rr = anchors(data, panel)
    require(np.allclose(v32, rr["v32"], rtol=0, atol=1e-7), "archive grade mismatch")
    result = paired(
        panel["family"].to_numpy(), cells, rr, [("v32", "v13_oracle"), ("v32", "v13_raw_window")], draws=8192
    )
    result["allow_promotion"] = False
    result["v13_exposure"] = decision_exposure(data, panel.filter(cells["v13_C1C2"] | cells["c3"]))
    result["scope"] = (
        "Historical only. v13 raw window emulates a mass filter on the original slate. Arm A masks describe a fixed subset, not v32 training exposures."
    )
    result["usage"] = process()
    return result


def read_pair(data: Path, control: Path, trial: Path) -> tuple[pl.DataFrame, dict, dict, dict]:
    """Bind both complete tapes to the same roster and validate before any contrast."""
    panel, cells = development_views(data)
    canon = checked(data / "tmp/reach_vs_order_20261211/v32_rows.parquet", PINS["issued_keys"])
    census = pl.read_parquet(canon, columns=["uid", "metric_key", "mk", "smiles"]).sort("uid", "metric_key")
    require(census.height == N_ROWS, "source census changed")
    judge = Judge.build(panel, census)
    census = census.rename({"mk": "issued_key"})
    rr = anchors(data, panel)
    bindings = {}
    for name, receipt in (("control", control), ("trial", trial)):
        bindings[name], rows = read_release(receipt)
        rr.update(bound_scores(judge, census, rows, name))
        del rows
    require(bindings["trial"]["checkpoint"] != bindings["control"]["checkpoint"], "same checkpoint")
    require(bindings["trial"]["versions"] == bindings["control"]["versions"], "different evaluation stacks")
    require(
        bindings["trial"]["scoring_code"] == bindings["control"]["scoring_code"], "different scoring code"
    )
    for key in ("evaluator", "scoring_mode", "molecule_generation"):
        require(bindings["trial"][key] == bindings["control"][key], f"different {key}")
    # The optional K-subset comparison does not contribute to any graded
    # score. Keep it comparable when both runs requested it.
    if all(b["policy"] is not None for b in bindings.values()):
        require(bindings["control"]["policy"] == bindings["trial"]["policy"], "different training policy")
    same = (
        bindings["trial"]["declared_training_exposure"] == bindings["control"]["declared_training_exposure"]
    )
    bindings = {name: dict(b, same_declared_training_exposure=same) for name, b in bindings.items()}
    # Also covers the prior, transfer and acquisition screens that share this reader.
    # Register before returning any outcomes, including comparisons to a new control.
    keep = cells["v13_C1C2"] | cells["c3"]
    bindings["trial"]["v13_exposure"] = decision_exposure(data, panel.filter(keep))
    publications = [
        (
            binding["publication"],
            {field: rr[name + suffix][keep] - rr["v32"][keep] for field, suffix in ROW_NAMES.items()},
        )
        for name, binding in bindings.items()
        if binding["publication"] is not None
    ]
    bindings["trial"]["cumulative"] = cumulative.record(
        data,
        panel["uid"].to_numpy()[keep].tolist(),
        cells["v13_C1C2"][keep],
        "panel",
        bindings["control"]["receipt"],
        bindings["trial"]["receipt"],
        {
            field: rr["trial" + suffix][keep] - rr["control" + suffix][keep]
            for field, suffix in ROW_NAMES.items()
        }
        | {"vs_" + ref: rr["trial"][keep] - rr[ref][keep] for ref in cumulative.PANEL_REFS},
        publications=publications,
        evaluator=bindings["trial"]["evaluator"],
    )
    return panel, cells, rr, bindings


def compare(data: Path, control: Path, trial: Path) -> dict:
    panel, cells, rr, bindings = read_pair(data, control, trial)
    contrasts = [("trial" + s, "control" + s) for s in ROW_NAMES.values()]
    contrasts += [("trial", ref) for ref in ("v13_oracle", "v13_raw_window", "v32")]
    result = paired(
        panel["family"].to_numpy(),
        cells,
        rr,
        contrasts,
        draws=8192,
        interactions=(("trial", "control", "trial_clear", "control_clear"),),
    )
    result["bindings"] = bindings
    result["v13_exposure"] = bindings["trial"]["v13_exposure"]
    result["historical_stress_only"] = {n: stress(data, result["scores"], n) for n in bindings}
    result["backtest"] = intervention_backtest(data)
    result["scope"] = (
        "Adaptive fixed-slate development. v13 raw-window is an emulation. No serving or confirmation evidence. "
        "Arm A masks are historical. Declared training overlap in bindings covers checkpoint identities only."
    )
    result["allow_promotion"] = False
    result["usage"] = process()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path, nargs="?")
    p.add_argument("trial", type=Path, nargs="?")
    p.add_argument(
        "--anchors-only", action="store_true", help="Verify only the archived v32 and v13 comparison"
    )
    args = p.parse_args()
    if args.anchors_only and args.control is None and args.trial is None:
        report = anchor_check(Path("data"))
    elif not args.anchors_only and args.control and args.trial:
        report = compare(Path("data"), args.control, args.trial)
    else:
        p.error("use a pair of receipts or --anchors-only")
    print(json.dumps(report, indent=2, allow_nan=False))
