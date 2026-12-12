"""Attribute a historical cross-system contrast at locked scores. All W1 decisions exposed."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import duplex_regate_joint_grade as modern
from scripts.discovery import historical_exposure_stats as hist
from scripts.discovery import observed_physical_early_grade as judge
from scripts.discovery import regate_innovation_grade as original
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.v33.masked_policy import opaque

ROOT = Path("data/tmp/discovery_v13_scalar_audit_20261212")
ARM = "e2ea66a7b55713bf0e8890399d6262aa4dcba70819f353f36101309fe021c07a"
DECISION = "c270dd2354e30761ef2a6884afe0a5f07168b5d84bf52b6b741718e4b963a975"
DUPLEX = "93f4e877f0b724fed8e112563f63495a14b58f026cf13ef2adef2f96df765b2d"


def align(owners):
    panel = pl.read_parquet(checked(hist.ROOT / "ledger.parquet", hist.SHA))
    panel = panel.with_columns(pl.Series("owner", [opaque(u) for u in panel["uid"]])).sort("owner")
    require(np.array_equal(panel["owner"].to_numpy(), owners), "wrong owner axes")
    return panel


def cells(d):
    flag = hist.exposure_masks(d)
    family = d["merged_family"].to_numpy()
    m = d["v13_cls"].to_numpy()
    masks = dict(all=m != "", v13_C1C2=m != "C3", c3=m == "C3", C1=m == "C1", C2=m == "C2")
    for cls in ("C2", "C3"):
        for source in ("np", "e180"):
            masks[cls + "_" + source] = (m == cls) & (d["pool"].to_numpy() == source)
    for key in ("aprime_selected", "v13_possible", "v13_measured", "writer_only"):
        active = flag[key]
        clear = ~hist.touched_families(family, active)
        for name, cell in (("members", m != "C3"), ("masked", m == "C3")):
            masks[name + "_" + key] = cell & active
            masks[name + "_without_" + key] = cell & ~active
            masks[name + "_family_clear_" + key] = cell & clear
    for name in ("truth_in_np_db", "truth_has_lit"):
        hit = d[name].fill_null(False).to_numpy().astype(bool)
        masks["C2_" + name] = (m == "C2") & hit
        masks["C2_without_" + name] = (m == "C2") & ~hit
    return masks


def summarize(panel, values, pairs, extra):
    masks = cells(panel)
    masks.update(extra)
    family = panel["merged_family"].to_numpy()
    require(len(np.unique(family)) == 581, "wrong families")
    points, bands = judge.compare(
        "history", family, masks, {name: dict(rr=x) for name, x in values.items()}, pairs
    )
    w = np.where(masks["c3"], 0.15 / 238, 0.85 / 607)
    delta = values["v13"] - values["scalar"]
    result = {}
    for key, index in masks.items():
        if not index.any():
            continue
        result[key] = dict(
            n=int(index.sum()),
            points={k: float(v[index].mean()) for k, v in values.items()},
            gap=float(delta[index].mean()),
            weight=float(w[index].sum()),
            contribution=float(w[index] @ delta[index]),
            gross=float(w[index] @ delta[index].clip(min=0)),
            debit=float(w[index] @ (-delta[index]).clip(min=0)),
        )
    require(
        abs(points["v13"] - 0.78051) < 0.00001 and abs(points["scalar"] - 0.5738337556896466) < 1e-12,
        "wrong anchor",
    )
    print(points, bands["v13 - scalar"], flush=True)
    return dict(points=points, bands=bands, cells=result)


def run():
    db, _ = inputs.catalogue("history")
    d = align(db.owners)
    labels, _, _ = original.attach("history", sha(db.owners))
    require(np.array_equal(labels.truth_key, d["truth_key"].to_numpy().astype("S14")), "wrong targets")
    pairs = ["uid", "qid", "merged_family", "masked_c3"]
    control = pl.read_parquet(checked(hist.ROOT / "decision.parquet", DECISION))
    a = pl.read_parquet(checked(hist.ROOT.parent / "v13_weights_20261211" / "audit.parquet", ARM))
    for x in (control, a):
        d = d.join(x, on=pairs, how="left", validate="1:1", maintain_order="left", suffix="_control")
    require(
        d["decision_active"].sum() == 845
        and d["slot_target_present"].sum() == 824
        and d["rr_deployed"].equals(d["v13_raw_window"]),
        "wrong exposure or historical outcome",
    )

    def current(root, pin, tag):
        rec = json.loads(checked(root / (tag + "grade.json"), pin).read_bytes())
        require(
            rec["owners"] == sha(db.owners)
            and rec["truth"] == sha(labels.truth_key)
            and rec["family"] == sha(labels.family),
            "wrong release",
        )
        return io.load(root / (tag + "grades.npz"), rec["payload"])

    z = current(io.ROOT / "history", modern.CONTROL["history"], "")
    fresh = current(modern.ROOT / "history", DUPLEX, "joint_")
    v = dict(scalar=z.credits[0, :, 0], cw=z.credits[-1, :, 0], duplex=fresh.credits[-1, :, 0])
    for name, col in dict(
        v13="v13_raw_window",
        oracle="v13_oracle",
        nowrite="v13_c2off_raw",
        held="rr_held",
        equal="rr_equal",
        v8_oof="v8_arm_oof",
    ).items():
        v[name] = d[col].to_numpy()
    masked = d["masked_c3"].to_numpy()
    retained = z.offers[0, :, 0].astype(bool)
    offered = labels.cells["offered"]
    member = ~masked
    hit = (
        d["v13_db_candidate"].to_numpy()
        + d["v13_write_candidate"].to_numpy()
        + d["v13_other_candidate"].to_numpy()
        > 0
    )
    require(
        not (retained & ~offered).any()
        and not (masked & offered).any()
        and not ((v["v13"] > 0) & ~hit).any(),
        "inconsistent support",
    )
    masks = dict(
        masked=masked,
        missing_index=member & ~labels.visible,
        raw_miss=member & labels.visible & ~offered,
        pruned=offered & ~retained,
        shared=retained & hit,
        only_scalar=retained & ~hit,
    )
    require(np.all(sum(masks.values()) == 1), "overlap")
    for key, mask in list(masks.items()):
        masks[key + "_cw_retained"] = mask & z.offers[-1, :, 0].astype(bool)
    for key in ("v13_C1", "v13_C2_np", "v13_C2", "c3"):
        m = labels.cells[key]
        masks[key + "_untouched"] = m & labels.cells["outside"]
        masks[key + "_shared"] = m & retained & hit
        masks[key + "_pruned"] = m & offered & ~retained
    pairs = [("v13", key) for key in v if key != "v13"] + [("cw", "scalar"), ("duplex", "cw")]
    return dict(
        **summarize(d, v, pairs, masks),
        owners=sha(db.owners),
        program=digest(__file__),
        ledger=hist.SHA,
        decision=DECISION,
        arm=ARM,
        duplex=DUPLEX,
        balanced=modern.CONTROL["history"],
        truth=sha(labels.truth_key),
        draws=8192,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        io.publish(ROOT / "audit.json", scope, **run())
