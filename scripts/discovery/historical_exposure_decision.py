"""Recover historical decision-layer training participation from the original W1 candidates.

The v13 archive scored the exported mean of five fold models, unlike the
original CV. An active training group enters four of those five optimizations.
This is target participation, not proof of a memorized answer or a score lift.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.discovery.historical_exposure import PINS, REACH, align
from scripts.discovery.historical_exposure_stats import (
    ARMS,
    ROOT,
    SHA,
    Paired,
    exposure_masks,
    touched_families,
)

BENCH = "data/bench/v3/dev/"
V8 = "data/tmp/v8_release_20261129/ablations/e0_all3_fast_lean/"
HEAD = "configs/v13_v8contract_cleanlib_bundle.json"
CHAMPION = "data/tmp/v13_v8contract_cleanlib_20261204/champion/v13_v8contract_champion_report.json"
SLOTS = "data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"
PINS_DECISION = {
    HEAD: "d1679ad58d1d2b970c0a7cd47a8636f53707d23de3bf1e33ef807ce1bc8b3d99",
    CHAMPION: "ab21571f68ef4757a39cc1c1b856de9f439d83bda10b06554e66a2dcfe08e1c1",
    SLOTS: "89f1e23321ab52cb7f454b64804f45d6ee74008eed909866cdbdde671e41f7c7",
    V8 + "model_bundle.json": "d71fefabfe734d215c0ef2deea237af418c2704793b5e2f95c3e209cf07e0a4f",
    V8 + "w1_paired_rr.parquet": "5f75b55b2e30fc52862ac35c51c611143f4cb22b75db315daa4a4fd28ea3d4a7",
    BENCH + "queries.parquet": "a4ce87030e9f67030cb0ed9d1006b41cceccb7724e9086b6740ca1d73a981daf",
    BENCH + "query_off.npy": "f62bb53988e9f2d9dc6131f4f71f15115ab41a66b11ee89a0a88628b263e01ab",
    BENCH + "release.npy": "66d54f1e127029f49a3cadc435eaec85944e061c432e61753fc9685f05ace06c",
    BENCH + "key.npy": "b50331be8c3365691689139f448aff0b2842672261ffb2d32b6dc3a8e64917ab",
    REACH + "v13_slates.parquet": PINS[REACH + "v13_slates.parquet"],
}


def bound(name):
    return checked(Path(name), PINS_DECISION[name])


def verify_release():
    v13 = json.loads(bound(HEAD).read_bytes())
    v8 = json.loads(bound(V8 + "model_bundle.json").read_bytes())
    report = json.loads(bound(CHAMPION).read_bytes())
    winner = report["winner"]
    require(
        winner == v13["selected_arm"] == "full5_22_18_12_8_40_v8arm2"
        and not v13["arm1_within_formula"]["cross_formula_member"]
        and "5-fold OOF Arm1 + frozen v8 Arm2" in report["arms"][winner]["desc"],
        "different W1 Arm1 recipe",
    )
    for k in (
        "pi_weights",
        "pi_bias",
        "tau_m",
        "tau_h",
        "gamma_m",
        "gamma_h",
        "pi_feature_names",
        "channel_norm_k",
    ):
        require(v8["arm2_cross_channel"][k] == v13["arm2_cross_channel"][k], f"v8 Arm2 changed {k}")
    require("data/" + v13["slot_fill_weights"] == SLOTS, "wrong slot-fill provenance")
    provenance = json.loads(bound(SLOTS).read_bytes())["provenance"]
    require(
        provenance["bench"] + "/" == BENCH and provenance["queries"] == 2750 and provenance["fit"]["success"],
        "wrong dev roster",
    )


def slot_training(panel):
    """See casmi.absent.place.build/fit_weights and gate.model.Lists.null_y."""
    bench = pl.read_parquet(
        bound(BENCH + "queries.parquet"), columns=["qid", "query_index", "mol_id", "truth_key"]
    )
    require(
        bench.height == 2750 and np.array_equal(bench["query_index"].to_numpy(), np.arange(2750)),
        "changed bench order",
    )

    def load(k):
        return np.load(bound(BENCH + k + ".npy"), mmap_mode="r", allow_pickle=False)

    return slot_targets(panel, bench, load("query_off"), load("release"), load("key"))


def slot_targets(panel, bench, offset, release, key):
    """A nonempty list with no answer still supplied a supervised null label."""
    require(
        len(offset) == len(bench) + 1
        and offset[0] == 0
        and offset[-1] == len(key) == len(release)
        and (offset[1:] >= offset[:-1]).all()
        and key.dtype == np.dtype("S14"),
        "wrong slot row mapping",
    )
    q = np.repeat(np.arange(len(bench)), np.diff(offset).astype(np.int64))
    usable = np.isfinite(release) & (key != b"")
    y = key == bench["truth_key"].to_numpy().astype("S14")[q]
    bench = bench.with_columns(
        available=np.bincount(q[usable], minlength=len(bench)),
        positives=np.bincount(q[y & usable], minlength=len(bench)),
    )
    aligned = align(panel, bench, "qid", "truth_key", "mol_id", "available", "positives")
    require(
        aligned["truth_key"].equals(panel["truth_key"])
        and [int(u.split(":")[1]) for u in panel["uid"]] == aligned["mol_id"].to_list(),
        "bench answers differ",
    )
    return aligned.select(
        slot_target_present=pl.col("positives") > 0,
        slot_target_null=pl.col("positives") == 0,
        slot_active=pl.col("available") > 0,
    )


def fit_masks(panel, slate):
    """Replicate nonempty group tests in historical Arm1.fit and Arm2.fit.

    A union64 mask blanked features only. The pre-raw-window proposal set was used in training.
    Arm2 keeps a top channel head and explicitly inserts truth. Presence of both
    channels and a positive therefore suffices regardless of within-head order.
    """
    rows = slate.filter(pl.col("variant") == "ship").join(
        panel.select("qid", "truth_key"), on="qid", validate="m:1"
    )
    require(
        rows["qid"].n_unique() == len(panel)
        and not any(rows.select("member", "written", "formula").null_count().row(0)),
        "missing original training slates",
    )
    rows = rows.with_columns(
        y=(pl.col("mk") == pl.col("truth_key")).fill_null(False),
        listed=~pl.col("written"),
        hyp=~pl.col("member") | pl.col("written"),
    )
    per_q = (
        rows.with_columns(rivals=pl.col("listed").sum().over("qid", "formula"))
        .group_by("qid")
        .agg(
            arm1a=(pl.col("listed") & pl.col("y") & (pl.col("rivals") >= 2)).any(),
            arm1b=(pl.col("hyp") & pl.col("y")).any() & (pl.col("hyp").sum() >= 2),
            arm2=pl.col("y").any() & pl.col("hyp").any() & (~pl.col("hyp")).any(),
            slate_has_answer=pl.col("y").any(),
        )
    )
    return align(panel, per_q, "qid", "arm1a", "arm1b", "arm2", "slate_has_answer")


def evaluate():
    verify_release()
    panel = pl.read_parquet(checked(ROOT / "ledger.parquet", SHA))
    source = pl.read_parquet(
        bound(REACH + "v13_slates.parquet"), columns=["qid", "variant", "mk", "formula", "member", "written"]
    )
    out = panel.select("uid", "qid", "truth_key", "merged_family", "masked_c3").hstack(slot_training(panel))
    out = out.hstack(fit_masks(panel, source))
    reference = pl.read_parquet(bound(V8 + "w1_paired_rr.parquet"), columns=["qid", "candidate_rr"])
    require(len(reference) == reference["qid"].n_unique() == 2736, "wrong W1 fit roster")
    held = align(panel, reference, "qid", "candidate_rr")
    out = out.with_columns(
        decision_positive=pl.col("slot_target_present") | pl.col("arm1a") | pl.col("arm1b") | pl.col("arm2"),
        arm_positive=pl.col("arm1a") | pl.col("arm1b") | pl.col("arm2"),
        v8_arm_oof=held["candidate_rr"],
    )
    out = out.with_columns(decision_active=pl.col("slot_active") | pl.col("arm_positive"))
    masked = panel["masked_c3"].to_numpy()
    family = panel["merged_family"].to_numpy()
    upstream = exposure_masks(panel)
    masks = {k: out[k].to_numpy() for k in out.columns if out[k].dtype == pl.Boolean and k != "masked_c3"}
    masks["upstream_and_decision_positive"] = upstream["common_possible"] | masks["decision_positive"]
    masks["upstream_and_decision_active"] = upstream["common_possible"] | masks["decision_active"]
    grades = Paired(family, masked, panel.select(ARMS).to_numpy())
    report = {
        "inputs": PINS_DECISION,
        "parent_ledger": SHA,
        "counts": {},
        "strict": {},
        "selection_eligible": False,
        "reason": "The exported W1 calibrators and slot-fill model were fitted using development targets.",
    }
    for name, hit in masks.items():
        report["counts"][name] = {
            "members": int(hit[~masked].sum()),
            "masked": int(hit[masked].sum()),
            "masked_writer_only": int((hit & masked & upstream["writer_only"]).sum()),
            "families": int(len(np.unique(family[hit]))),
        }
        if name in (
            "arm_positive",
            "decision_positive",
            "decision_active",
            "upstream_and_decision_positive",
            "upstream_and_decision_active",
        ):
            report["strict"][name] = {
                "exclude_owner": grades.grade(~hit),
                "exclude_family": grades.grade(~touched_families(family, hit)),
            }
    # Historical OOF has upstream slot and writer exposure and original oracle precursors.
    v8 = out["v8_arm_oof"].to_numpy()
    report["v8_arm_oof_diagnostic"] = {
        "members": float(v8[~masked].mean()),
        "masked": float(v8[masked].mean()),
        "mixed": float(grades.weight @ v8),
    }
    return out, report


if __name__ == "__main__":
    out, report = evaluate()
    out.write_parquet(ROOT / "decision.parquet")
    report["sha256"] = hashlib.sha256((ROOT / "decision.parquet").read_bytes()).hexdigest()
    report["usage"] = process()
    (ROOT / "decision.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in report.items() if k not in ("inputs", "strict")})
