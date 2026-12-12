"""Ablate channel price evidence while retaining the modern issuer and every key."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from casmi.absent import slotfill
from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import arbitrate as arb
from scripts.discovery.arbitrate_sensitivity import PRIMARY, exclusion
from scripts.discovery.incumbent_native import PRIMARY_TRANSFER
from scripts.discovery.incumbent_transfer import BUNDLE, LANES, ROOT, SLATES, SLOTS, VARIANTS, K, modern, rr25
from scripts.posterior.domains import _design

CONTROL = (
    "ae5e134806a079c6076285a3c9bbdf689f00e7a1e53c347cec828f98298e64c9",
    "9a33ce6f12adfc8c8ddab5f43522c2ae047f705de504837d44fe8b04968445b2",
    "afc4d54f8db8005d7c646aff16caa4f16b701137c5c2be6dcbbe295a56d5fcdb",
    "1741117c1a00c6149f30ace688d2c9172fc66e5336d23e43bd909df1ab268c7e",
    "d6ed3aeb61e1f7b6763e1753356f783a536d6225397341676dfe31880b72dd6e",
    "508262f126b3ef2ba2c60dbafb987aba0b150b2d59113abaf4b55bbc932b39d0",
    "3310298e4e47d9da14689abff38f1b4225eaf6c48104cfb8d88a5c7558ddbb67",
)
E2E = "cafb0a3698c561a43f5c0684aa037fdc2d6b1ebc1c04351aa82a57aac4227d83"
WEIGHTS = "89f1e23321ab52cb7f454b64804f45d6ee74008eed909866cdbdde671e41f7c7"
LITE = ("lite", "lite_no_f0", "lite_no_a", "lite_no_writer")
HIST = ("bias", "history", "history_no_release", "history_no_f0", "history_no_level", "history_no_member")
ARMS = (*HIST, *LITE, "lite_no_release")


def inputs(qids):
    wanted = pl.Series(qids, dtype=pl.Int64).implode()
    parts = []
    for lane, digest in enumerate(LANES):
        path = checked(SLOTS / f"lane{lane}-v7fix_oof-actual/slot_fill.parquet", digest)
        raw = pl.scan_parquet(path).filter(pl.col("qid").is_in(wanted)).drop("smiles").collect()
        path = checked(SLOTS.parents[2] / f"control-lane-{lane}.parquet", CONTROL[lane])
        ctl = pl.scan_parquet(path).filter(pl.col("qid").is_in(wanted)).collect()
        parts.append(raw.join(ctl, on=["qid", "ik14"], how="left", validate="1:1"))
    slots = pl.concat(parts)
    listed = slots.filter(~pl.col("written"))
    require(listed["stage2_score"].null_count() == 0, "missing stage 2 score")
    # The live W1 union was selected before PUB window emulation. Rebuild only its key mask.
    union = pl.concat(
        [
            listed.sort(["qid", col, "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(64)
            .select("qid", "ik14")
            for col in ("release", "stage2_score")
        ]
    ).unique()
    path = checked(arb.DATA / "tmp/e2e_tta_20261129/export/e2e_tta/w1.parquet", E2E)
    absent = pl.read_parquet(path, columns=["qid", "ik14", "e2e_p_absent"]).select(
        pl.col("qid").cast(pl.Int64), "ik14", p_absent=pl.col("e2e_p_absent").cast(pl.Float64)
    )
    absent = absent.join(union, on=["qid", "ik14"], how="semi")
    return slots.join(absent, on=["qid", "ik14"], how="left", validate="1:1").with_columns(
        pl.when(pl.col("f0").is_finite()).then(pl.col("f0").cast(pl.Float64)).alias("f0"),
        verified=pl.lit(True),
    )


def lite_features(rows, weights, arm1):
    """Omit the Stage B physical residual. SlotFill's listed terms are invariant
    to reassigning the same multiset of release and s values among members.
    """
    frame = slotfill.features(rows)
    x = slotfill.design(frame, weights.names)
    coefficients = dict(zip(weights.names, weights.coef, strict=True))
    coefficients["f0_gap"] += arm1["hyp_f0_extra"]
    coefficients["f0_rank"] += arm1["hyp_f0_rank_extra"]
    coef = np.array([coefficients[c] for c in weights.names])
    group = {
        "lite_no_f0": ("f0_",),
        "lite_no_a": ("a_",),
        "lite_no_writer": ("q_", "pmi_", "log_w_rank", "sampled_gap"),
    }
    values = [coef] + [
        np.array([0 if c.startswith(prefix) else coefficients[c] for c in weights.names])
        for prefix in group.values()
    ]
    matrix = x @ np.column_stack(values)
    require(np.isfinite(matrix).all(), "nonfinite slot scores")
    return frame.select(
        "qid", "hyp", "release", "f0", "stage2_score", "p_absent", "score", "ik14"
    ).with_columns(*[pl.Series(k, matrix[:, j]) for j, k in enumerate(LITE)])


def release_term(member, hyp, w):
    def logrank(v):
        return math.log(min(500, max(1, -v))) if math.isfinite(v) else math.log(50)

    first = float((hyp if math.isfinite(hyp) else -1e9) > (member if math.isfinite(member) else -1e9))
    gap = max(-3.0, min(3.0, logrank(member) - logrank(hyp)))
    return w["inc_slot1_hyp"] * first + w["inc_rank_adv"] * gap


def f0_gap(m, h, w):
    return w["f0_hm_gap"] * max(-3.0, min(3.0, (h - m) / 5.0)) if math.isfinite(h - m) else 0.0


def level(x, w):
    return w["h1_m_level"] * max(-3.0, min(3.0, x / 3.0))


def lite_terms(h, m_release, f0, release, leaders, bias, w):
    """Score the channel from W1 Stage A alone, without historical final scores."""
    out = {}
    for k in LITE:
        idx = h[np.argmax(leaders[k][h])]
        amount = bias + level(leaders[k][idx], w)
        if k != "lite_no_f0":
            amount += f0_gap(f0[m_release], f0[idx], w)
        out[k] = amount + release_term(release[m_release], release[idx], w)
        if k == "lite":
            out["lite_no_release"] = amount
    return out


def breakdown(columns, bias, w, bound):
    h = np.flatnonzero(columns["hyp"])
    m = np.flatnonzero(~columns["hyp"])
    if not len(h) or not len(m):
        return None, 0.0
    f0, rel, s2, absent, score = (columns[k] for k in ("f0", "release", "stage2_score", "p_absent", "score"))
    # SlotFill returns rows ordered by original release. Member reranking permutes
    # that multiset, so the top release value is unaltered. Hypothesis rows retain
    # their original release, even when their final order changes.
    require(np.isfinite(rel).all() and (np.diff(rel) <= 0).all(), "invalid release order")
    original = m[0]
    out = lite_terms(h, original, f0, rel, columns, bias, w)
    h = h[np.argsort(-score[h], kind="stable")]
    m = m[np.argsort(-score[m], kind="stable")]
    odds = np.logaddexp.reduce(score[h][:K]) - np.logaddexp.reduce(score[m][:K])
    a, b = h[0], m[0]
    stage = 0.0
    if len(m) > 1:
        sd = s2[m].std(ddof=1)
        stage = min(4.0, max(0.0, (s2[b] - s2[m[1]]) / (sd or 1.0)))
    p = min(1.0, max(0.0, absent[b])) if math.isfinite(absent[b]) else 0.5
    member = w["s2_m1_margin_z"] * stage + w["e2e_p_absent_c"] * (p - 0.5)
    rank = release_term(rel[original], rel[a], w)
    forward = f0_gap(f0[b], f0[a], w)
    remaining = odds - bias - member - rank - forward
    err = abs(remaining - level(columns["lite"][h].max(), w))
    require(err <= bound + 1e-7, f"level reconstruction outside bound {err} vs {bound}")
    out.update(
        bias=bias,
        history=odds,
        history_no_release=odds - rank,
        history_no_f0=odds - forward,
        history_no_level=odds - remaining,
        history_no_member=odds - member,
    )
    return out, err


def terms(qids):
    bundle = json.loads(checked(Path("configs/v13_v8contract_cleanlib_bundle.json"), BUNDLE).read_bytes())
    arm1 = bundle["arm1_within_formula"]
    arm2 = bundle["arm2_cross_channel"]
    weights = slotfill.Weights.load(
        checked(arb.DATA / "kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json", WEIGHTS)
    )
    w = dict(zip(arm2["pi_feature_names"], arm2["pi_weights"], strict=True))
    bound = abs(w["h1_m_level"] * arm1["hyp_phys_weight"]) * 3.5 / 3
    slots = inputs(qids)
    path = checked(ROOT / "v13_slates.parquet", SLATES)
    ids = pl.Series(qids, dtype=pl.Int64).implode()
    for variant, (label, _) in VARIANTS.items():
        rows = (
            pl.scan_parquet(path)
            .filter(pl.col("qid").is_in(ids) & (pl.col("variant") == label))
            .select("qid", "ik14", "score")
            .collect()
            .join(slots, on=["qid", "ik14"], how="left", validate="1:1", maintain_order="left")
        )
        require(rows["verified"].null_count() == 0, "missing stage A row")
        frame = lite_features(rows, weights, arm1)
        cols = {k: frame[k].to_numpy() for k in frame.columns if k not in {"ik14", "qid"}}
        out, errors = {}, []
        lo = 0
        for qid, n in frame.group_by("qid", maintain_order=True).len().iter_rows():
            sample = {k: x[lo : lo + n] for k, x in cols.items()}
            out[qid], err = breakdown(sample, arm2["pi_bias"], w, bound)
            errors.append(err)
            lo += n
        yield variant, [out.get(q) for q in qids], {"bound": bound, "max_error": max(errors)}


def reprice(proposal, terms):
    base, scores, db = proposal
    orders = {"base": base}
    h = np.array([k not in db for k in base])
    if terms is None or h.all() or not h.any():
        orders.update(dict.fromkeys(ARMS, base))
        return orders
    offset = np.logaddexp.reduce(scores[h][:K]) - np.logaddexp.reduce(scores[~h][:K])
    for name in ARMS:
        order = np.argsort(-(scores + h * (terms[name] - offset)), kind="stable")
        orders[name] = [base[i] for i in order]
    return orders


def run():
    previous = json.loads(checked(arb.ROOT / "incumbent_transfer.json", PRIMARY_TRANSFER).read_bytes())
    primary = json.loads(checked(arb.ROOT / "arbiter.json", PRIMARY).read_bytes())
    checked(Path(arb.__file__), primary["program"]["sha256"])
    panel, masks = roster(arb.DATA)
    frame, qids = _design(arb.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    ids = rows["uid"]
    families = frame[qids]["family"].to_numpy()
    path = arb.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    require(len(ids) == 845 and len(set(families)) == 581, "changed population")
    proposals = modern(ids, folds, primary)["global"]
    cells = {
        k: masks[k][exact]
        for k in ("v13_C1C2", "c3", "v13_C1", "v13_C2", "v13_C3", "pub", "e180", "np_lowlit", "np_highlit")
    }
    clean = ~exclusion(ids, families)
    report = dict(program=file_digest(Path(__file__)), arbiter=PRIMARY, allow_promotion=False)
    for variant, odds, errors in terms(qids):
        rr = {k: [] for k in ("base", *ARMS)}
        for proposal, values, y in zip(proposals, odds, rows["truth_key"], strict=True):
            for k, order in reprice(proposal, values).items():
                rr[k].append(rr25(order, y))
        rr = {k: np.array(v) for k, v in rr.items()}
        contrasts = [(k, "base") for k in ("bias", "history", "lite")] + [("history", "lite")]
        contrasts += [("history", k) for k in HIST if k.startswith("history_no_")]
        contrasts += [("lite", k) for k in ARMS if k.startswith("lite_no_")]
        result = paired(families, cells, rr, contrasts, draws=8192)
        for cell in ("v13_C1C2", "c3", "v13_C1", "v13_C2", "pub", "e180"):
            ref = previous[variant]["global"]["scores"][cell]
            for name, expected in [("base", "base"), ("history", "odds"), ("history_no_f0", "without_f0")]:
                require(
                    abs(result["scores"][cell][name] - ref[expected]) < 1e-12, "historical anchor mismatch"
                )
        result["excluding_exposure_families"] = {
            k: float(0.85 * x[clean & cells["v13_C1C2"]].mean() + 0.15 * x[clean & cells["c3"]].mean())
            for k, x in rr.items()
        }
        result["level_reconstruction"] = errors
        report[variant] = result
    report.update(usage=process())
    return report


if __name__ == "__main__":
    result = run()
    with (arb.ROOT / "incumbent_terms.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for key in VARIANTS:
        print(key, result[key]["scores"]["exact"], result[key]["level_reconstruction"])
    print(result["usage"])
