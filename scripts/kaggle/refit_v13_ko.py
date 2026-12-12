"""Rebuild D1 ko_fwd5 from the original archived panels. Run via cpujob.

D1 never serialized this arm. Fit only Arm1 on five W1 training splits, as in
run_stack_knockout_s2_audit.py (3b38bcf47b16), lines 441–449 and 532–615.
The v13 family renormalizes over available engines, so the consumer must also
omit Forward-v5 inputs. Only publish after replay at the recorded precision.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.absent import slotfill
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from casmi.v8_unify import decision, replay
from scripts.v11_unify.fit_eval_v11_unify import V8_E0_DIR, _build_truth_mask, _v8_e0_plugins
from scripts.v12_grand.eval_no_specuni_and_v8_gate import _detailed_w1_slices
from scripts.v12_grand.fit_eval_v12_grand import DATA, DEFAULT_STEPPED_DIR, ISODIFF_DIR, V11_CACHE, V12_CACHE
from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import FWD6B_DIR, _mask_scores_to_union64
from scripts.v13_gate.fit_eval_v13_v8contract_r2 import _attach_extra_upgraded, _v8_w1_plugins
from scripts.v13_gate.fit_eval_v13_v8contract_r3 import _avg_bundle_r3

ARCHIVE = DATA / "tmp/stack_knockout_s2_audit_20261205/d1_stageb_knockout.json"
BASE = DATA / "kaggle/casmi-v13-v8contract/model_bundle.json"
V8 = V8_E0_DIR / "model_bundle.json"
SLOT = DATA / replay.SLOT_WEIGHTS_REL
DEST = DATA / "tmp/v13_ko_refit_20261211"
PINS = {
    ARCHIVE: "24b8549318180367a573712c0b232f168c84c4dd7cdfd9bf40e5209b6fb9c5dd",
    BASE: "d1679ad58d1d2b970c0a7cd47a8636f53707d23de3bf1e33ef807ce1bc8b3d99",
    V8: "d71fefabfe734d215c0ef2deea237af418c2704793b5e2f95c3e209cf07e0a4f",
    SLOT: "89f1e23321ab52cb7f454b64804f45d6ee74008eed909866cdbdde671e41f7c7",
}
STAGE_B = [
    "e2e_score", "e2e_tta_score", "e2e_tta_stock", "e2e_p_absent", "e2e_v2_score",
    "tc_rag", "tc_tta_rag", "tc_tta_stock", "tc_v3_norag", "tc_v3_rag",
    "fwd40_ll", "fwd40_tta_ll", "fwd40_stock_ll", "fwd40_unm_sum",
    "fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll",
    "fwd5_lce_bilat", "fwd5_stock_bilat", "fwd6_lce_bilat", "fwd6_stock_bilat",
]
DROP = ("fwd5_lce_bilat", "fwd5_stock_bilat", "fwd5_bilat", "fwd5_ll", "fwd5_eff")
SLICES = ("all", "envnp", "envnp_db", "C1", "C2", "C3", "C3_np")


def sha(path: Path) -> str:
    return hashlib.sha256(check_unsealed(path).read_bytes()).hexdigest()


def knockout(slots: pl.DataFrame) -> pl.DataFrame:
    if "fwd_v13_family" in slots.columns:
        raise ValueError("Refusing to reuse an already combined Forward family")
    return slots.drop(DROP, strict=False)


def panel(name: str) -> replay.UnifiedPanel:
    print("Loading", name, flush=True)
    if name == "w1":
        p = replay.load_w1_held_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_w1_plugins())
    else:
        loader = {"h1": replay.load_h1_panel, "np500": replay.load_np500_panel}[name]
        p = loader(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins(name))
    tag = "w1_k96" if name == "w1" else name
    step = None if name == "h1" else check_unsealed(DEFAULT_STEPPED_DIR / f"e2ev2_step_{tag}.parquet")
    if step is not None and not step.is_file():
        raise FileNotFoundError(step)
    p.slots = _attach_extra_upgraded(
        p.slots.drop("w5_q", "fwd44_ll", strict=False),
        e2ev2_path=V11_CACHE / f"e2ev2_{tag}.parquet", e2ev2_step_path=step,
        tcv3_path=V11_CACHE / f"tcv3_{tag}.parquet", fwd5_path=V12_CACHE / f"fwd5_lce_{tag}.parquet",
        fwd6_path=FWD6B_DIR / f"fwd6_lce_{tag}.parquet", iso_path=ISODIFF_DIR / f"eval_ep1_full/{name}_isodiff.parquet",
    )
    p.slots = knockout(_mask_scores_to_union64(p.slots, STAGE_B))
    print(name, p.owners.height, p.slots.height, flush=True)
    return p


def fold_ids(owners: pl.DataFrame, slots: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    folds = decision.make_family_folds(owners["family"].to_numpy(), n_folds=5, seed=20261129)
    q_to_fold = dict(zip(owners["qid"].to_list(), folds.tolist(), strict=True))
    if len(q_to_fold) != owners.height or set(folds) != set(range(5)):
        raise ValueError("Need unique W1 owners and five nonempty family folds")
    rows = np.array([q_to_fold.get(int(q), -1) for q in slots["qid"]], dtype=np.int32)
    if (rows < 0).any():
        raise ValueError("Slot owner missing from W1")
    return folds, rows


def fit(p: replay.UnifiedPanel, sf: slotfill.Weights, workers: int) -> tuple[decision.UnifiedBundle, np.ndarray]:
    truth, _ = _build_truth_mask(p.slots, p.owners, {}, workers=workers)
    folds, rows = fold_ids(p.owners, p.slots)
    oof = np.full(p.slots.height, np.nan)
    phys = decision.PurePhysicsModel(
        engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
        weights=(0.22, 0.18, 0.12, 0.08, 0.40), alpha_bilat=1.0, w_su_inv_ortho=0.0,
        align_partial_coverage=True,
    )
    arm2 = replace(decision.load_bundle(V8).arm2_cross_channel, e2e_only_p_absent=True)
    models = []
    for f in range(5):
        val = rows == f
        a1 = decision.Arm1WithinFormulaModel.fit(
            p.slots.filter(pl.Series(~val)), truth[~val], p.owners.filter(pl.Series(folds != f)),
            physics_model=phys, slotfill_weights=sf, extra_plugin_cols=(),
            l2=0.05, l2_gate=0.10, hyp_l2=0.03, use_class_weights=True, fit_hyp_upgrade=True,
            cross_formula_member=False, additive_phys=True, centered_hyp_phys=True,
            score_written_hyp_phys=False, null_safe_f0=False, fit_hyp_fh=False,
        )
        models.append(a1)
        mod, sc, hyp, _ = a1.apply_to_slots(
            p.slots.filter(pl.Series(val)), sf, upgrade_hypotheses=True, member_only_within_formula=True
        )
        oof[val] = arm2.score(mod, sc, hyp)[0]
        print("Held fold", f, "owners", int((folds == f).sum()), flush=True)
        del mod, sc, hyp
    return _avg_bundle_r3([phys] * 5, models, [arm2] * 5, version="v13-v8contract-cleanlib-v1"), oof


def serialize(bundle: decision.UnifiedBundle, path: Path) -> decision.UnifiedBundle:
    payload = bundle.to_dict()
    payload["selected_arm"] = "ko_fwd5"
    # Deployed v13 predates this option. Its loader infers the same default from
    # use_post_slotfill_h1_rel. Reject any policy that would change on reload.
    a2 = payload["arm2_cross_channel"]
    if a2.pop("first_non_null_p_absent", False) or a2["use_post_slotfill_h1_rel"]:
        raise ValueError("Arm2 absence policy differs from original v13")
    path.write_text(json.dumps(payload, sort_keys=True, indent=1, allow_nan=False) + "\n")
    reloaded = decision.load_bundle(path)
    if reloaded != bundle:
        raise ValueError("v13 codec changed the fitted model")
    return reloaded


def verify(metrics: dict, archive: dict) -> None:
    expected = {f"w1.{s}": archive["w1"][s] for s in SLICES}
    expected.update(h1=archive["h1"], np500=archive["np500"]["all"])
    rounded = {k: round(float(v), 5) for k, v in metrics.items()}
    if rounded != expected:
        raise ValueError(f"D1 mismatch: {rounded} vs {expected}")


def main() -> None:
    if DEST.exists():
        raise FileExistsError(DEST)
    for p, digest in PINS.items():
        if sha(p) != digest:
            raise ValueError(f"Unexpected input {p}")
    workers = grant()
    sf = slotfill.Weights.load(SLOT)
    archive = json.loads(ARCHIVE.read_text())["arms"]["ko_fwd5"]
    with tempfile.TemporaryDirectory(dir=DEST.parent, prefix=".v13-ko-") as tmp:
        model = Path(tmp) / "model_bundle.json"
        counts, metrics, km = {}, {}, {}
        with usage.Scope() as scope:
            for name in ("w1", "h1", "np500"):
                p = panel(name)
                counts[name] = dict(owners=p.owners.height, slots=p.slots.height)
                if name == "w1":
                    bundle, scores = fit(p, sf, workers)
                    bundle = serialize(bundle, model)
                else:
                    scores, _ = decision.score_bundle(p.slots, bundle, sf, arm="arm2")
                top, km = replay.issue_top25_from_scores(p.slots, scores, km, workers=workers)
                rr, _, km = replay.eval_issued_rr(top, p.owners, km, workers=workers)
                if name == "w1":
                    slices = _detailed_w1_slices(rr, p.owners)
                    metrics.update({f"w1.{s}": slices[s] for s in SLICES})
                    metrics["w1.all"] = float(rr.mean())
                else:
                    metrics[name] = float(rr.mean())
                print(metrics, flush=True)
                del p, scores, top
        verify(metrics, archive)
        receipt = {
            "job": os.environ.get("MLQ_JOB_ID"), "model_sha256": sha(model), "refit_sha256": sha(Path(__file__)),
            "sources": {str(p.relative_to(DATA)): d for p, d in PINS.items()},
            "panels": counts, "mrr": metrics, "process": usage.process(), "scope": scope.report(),
        }
        (Path(tmp) / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        Path(tmp).rename(DEST)
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
