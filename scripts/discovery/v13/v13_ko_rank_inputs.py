"""Frozen v13 vs two-Forward ranker. No fit, cache extensions or submissions."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import inspect
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl

from casmi import fusion, usage
from casmi.absent import slotfill
from casmi.chem import MetricKeys
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.v8_unify import replay
from scripts.kaggle import v13_no_fwd5 as build

REFIT = "c3a46ab50b684e1742336808e97c921bb89f20865c167fb17556fe773d99a142"
TC = {
    "h1": "f96c2425d4eb11858c116b328026f2eeca8c4db3180649316c27eadd46839de9",
    "np500": "128db591111f9d0cfefce780c104c1f86798677e3b1d57275fe5d309f8cf3cc0",
    "w1": "d43871784ac283b1d61085b3ef68382a55f88ae5577c5264f679147b4dae4e7b",
}
N = {"live8": 8, "h1": 154, "np500": 500}
F5 = ("fwd5", "fwd_v5")


def readers():
    """Use the deployed modules, including their own load_bundle and arm methods."""
    for mod, path in ((slotfill, "absent/slotfill.py"), (fusion, "fusion.py")):
        require(Path(mod.__file__).read_bytes() == (build.DATA / "src/casmi" / path).read_bytes(), path)
    path = build.DATA / "src/casmi/pipeline/v8_unify/replay.py"
    spec = importlib.util.spec_from_file_location("_v13_replay", path)
    saved = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = saved
    spec.loader.exec_module(saved)
    for f in (replay.within_formula_reorder_slots, replay.apply_plugins):
        require(inspect.getsource(f) == inspect.getsource(getattr(saved, f.__name__)), f.__name__)
    filename = build.DATA / build.DECISION
    base = build._verified(filename, build.PINS[build.DECISION]).decode()
    sha = build._prepare(build.DATA, checked(build.MODEL, REFIT).read_bytes(), REFIT, False)
    patched = build._reader(base)
    require(hashlib.sha256(patched.encode()).hexdigest() == sha, "generated reader")
    out = []
    for name, text, bundle in (
        ("_v13_original", base, build.DATA / "model_bundle.json"),
        ("_v13_dual", patched, build.MODEL),
    ):
        mod = ModuleType(name)
        sys.modules[name] = mod
        exec(compile(text, str(filename), "exec"), vars(mod))
        out.append((mod, mod.load_bundle(bundle)))
    weights = checked(
        build.DATA / "slot_fill.json", "89f1e23321ab52cb7f454b64804f45d6ee74008eed909866cdbdde671e41f7c7"
    )
    return *out, slotfill.Weights.load(weights)


def acquire(name, *, corrected=False):
    from scripts.kaggle import refit_v13_ko as d1

    if name == "live8":
        from scripts.discovery import release_features_inputs as h1

        ids, slots, expected = h1.live()
        drawings = pl.read_parquet(
            h1.bound(h1.LIVE / "sub_slot_fill.parquet"), columns=["qid", "ik14", "smiles"]
        )
        slots = slots.join(drawings, on=["qid", "ik14"], how="left", maintain_order="left", validate="1:1")
        owners = (
            pl.scan_parquet(d1.DATA / replay.REGISTRY_REL)
            .filter((pl.col("panel") == "H1") & pl.col("qid").is_in(ids))
            .select("qid", "truth_key", "family")
            .collect()
            .sort("qid")
        )
        return slots, owners, expected
    require(name in ("h1", "np500"), "historical panels only")
    from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import _attach_fwd_lce_col

    checked(Path(d1.__file__), "3e4c53b0b0aed75b7a7282e784f0defd882d715b39ee4fd04ab027b84a1dd159")
    if corrected:
        from scripts.kaggle import v13_replay

        p = v13_replay.panel(name, forward5=True)
        slots = p.slots
    else:
        p = d1.panel(name)
        slots = _attach_fwd_lce_col(p.slots, d1.V12_CACHE / f"fwd5_lce_{name}.parquet", dst_prefix="fwd5")
        slots = d1._mask_scores_to_union64(slots, ["fwd5_lce_bilat", "fwd5_stock_bilat"])
    keep = {*slotfill.RAW, "ik14", "formula", "smiles", "s2", "pmi", *d1.STAGE_B}
    return slots.select(c for c in slots.columns if c in keep), p.owners, None


@dataclass
class Grade:
    head: np.ndarray
    rr: np.ndarray

    def compare(self, before):
        d = self.rr - before.rr
        return dict(
            mrr=self.rr.mean(),
            delta=d.mean(),
            head_changes=int((self.head != before.head).sum()),
            rescues=int(((self.rr == 1) & (before.rr < 1)).sum()),
            losses=int(((self.rr < 1) & (before.rr == 1)).sum()),
            improved=int((d > 0).sum()),
            worsened=int((d < 0).sum()),
        )


class Judge:
    """Side table for grading. No truth or canonical alias enters the reader."""

    def __init__(self, slots, owners, canonical):
        self.keys = slots.select("qid", "ik14").with_columns(pl.Series("key", canonical))
        self.targets = owners.select("qid", "truth_key").sort("qid")
        require(self.keys["key"].null_count() == 0 and self.keys["key"].min() != "", "unresolved key")
        require(self.targets["qid"].n_unique() == len(self.targets), "ambiguous owners")
        require(set(self.targets["qid"]) == set(self.keys["qid"]), "owner coverage")

    def grade(self, score):
        require(np.isfinite(score).all(), "invalid scores")
        ordered = (
            self.keys.with_columns(pl.Series("score", score))
            .sort("qid", "score", "ik14", descending=[False, True, False])
            .unique(["qid", "key"], keep="first", maintain_order=True)
            .with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"))
            .filter(pl.col("rank") <= 25)
            .join(self.targets, on="qid", validate="m:1", maintain_order="left")
        )
        result = ordered.group_by("qid", maintain_order=True).agg(
            head=pl.first("key"),
            rr=(1.0 / pl.col("rank")).filter(pl.col("key") == pl.col("truth_key")).first().fill_null(0.0),
        )
        require(result["qid"].equals(self.targets["qid"]), "lost owner")
        return Grade(result["head"].to_numpy(), result["rr"].to_numpy())


def load(name, *, corrected=False):
    slots, owners, expected = acquire(name, corrected=corrected)
    require(len(owners) == N[name], "wrong panel")
    keys = MetricKeys().keys(slots["smiles"], require_cached=True)
    judge = Judge(slots, owners, np.char.decode(keys, "ascii"))
    identity = hashlib.sha256(
        keys.tobytes()
        + slots.hash_rows().to_numpy().tobytes()
        + judge.targets.hash_rows().to_numpy().tobytes()
    ).hexdigest()
    print(name, "input", identity, "families", owners["family"].n_unique(), flush=True)
    return slots.drop("smiles"), judge, expected


def repairs(name, slots):
    from scripts.kaggle import refit_v13_ko as d1

    train = next(p for p in d1._v8_w1_plugins() if p.name == "tc_tta")
    old = next(p for p in d1._v8_e0_plugins(name) if p.name == train.name)
    for panel, plugin in (("w1", train), (name, old)):
        schema = set(pl.read_parquet_schema(checked(plugin.paths[0], TC[panel])))
        require(set(train.column_map) <= schema and not (schema & set(old.column_map)), "changed TTA mapping")
    new = replace(old, column_map=train.column_map)
    extra, attached = replay.apply_plugins(slots, [new])
    require(
        attached == [new.name] and not (set(new.column_map.values()) & set(slots.columns)),
        "TC already attached",
    )
    cols = list(new.column_map.values())
    restored = d1._mask_scores_to_union64(extra, cols)
    same = restored.with_columns(pl.when(pl.col("tc_rag").is_finite()).then(pl.col(c)).alias(c) for c in cols)
    for policy, s in (("same", same), ("union", restored)):
        print(name, policy, "TC-TTA", s["tc_tta_rag"].is_finite().sum(), flush=True)
        yield policy, s


def without_f5(slots):
    require("fwd_v13_family" not in slots.columns, "premixed inputs")
    return slots.drop(c for c in slots.columns if c.startswith(F5))


def compare(name, variants, sf):
    slots, judge, saved = load(name)
    original = {}
    for policy, source in [("original", slots), *(repairs(name, slots) if name != "live8" else [])]:
        grade = {}
        for arm, (mod, model) in zip(("v13", "ko"), variants, strict=True):
            work = source if arm == "v13" else without_f5(source)
            mod.validate_required_physics_engines(work, model.pure_physics)
            score, _ = mod.score_bundle(work, model, sf, arm="arm2")
            if arm == "v13" and saved is not None:
                np.testing.assert_allclose(score, saved, rtol=0, atol=1e-12)
            grade[arm] = judge.grade(score)
            if policy == "original":
                original[arm] = grade[arm]
                if name != "live8":
                    target = dict(h1=dict(v13=0.55767, ko=0.55781), np500=dict(v13=0.83368, ko=0.83625))
                    require(
                        round(float(grade[arm].rr.mean()), 5) == target[name][arm],
                        f"historical mismatch {name} {arm}",
                    )
        result = {a: g.compare(original[a]) for a, g in grade.items()}
        result["KO_vs_parent"] = grade["ko"].compare(grade["v13"])
        print(name, policy, json.dumps(result), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        parent, ko, weights = readers()
        for panel in N:
            compare(panel, (parent, ko), weights)
            gc.collect()
    print(usage.process(), scope.report())
