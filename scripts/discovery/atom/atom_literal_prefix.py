"""Replay v13 from immutable slot columns, excluding every owner label table."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import MetricKeys
from casmi.eval.transfer import checked
from casmi.v8_unify import replay
from scripts.discovery import atom_local_two_issue as issued
from scripts.discovery import atom_menu_inputs as menus
from scripts.discovery import challenger_stress as challenge
from scripts.discovery import retrieval_agree_inputs as literal
from scripts.discovery import v13_ko_rank_inputs as legacy
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt
from scripts.kaggle import refit_v13_ko as d1
from scripts.kaggle import v13_replay
from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import _attach_fwd_lce_col

ROOT = issued.ROOT
EXCHANGE = "fac5ed6058fc85849613c61975bec53a9cf8cccb5a257f5976dcc0aca58f5646"
# Ordered input hashes from 41475/76 before outcomes.
EXPECTED = {
    "h1": (
        "0019a568fde2e3e4e8a2771ca844e1b2f6223c8e90f22173b2766b8c2b02d7d8",
        "c625992ae08273980a15efb7aa5729d303e6f230a665435121489c91ec3a0430",
        "59d02989f8f8ec84285aabac928a56feb1ce305279cc3bdb61387c0796a535dd",
    ),
    "np500": (
        "6aba6531a504ce248aef565e8d58bfa991d208c05276eefd052ca83a38b58ac6",
        "b9c0cdd5a009d41df8281a2650d9bb8009b9b3a361bc344b13267bafd5f14738",
        "705d1962eb76e37b3cb9d7a109a648b25cffb177aa22730dd4382de6597464ca",
    ),
}


def features(name):
    """Reproduce replay.load_h1_panel/load_np500_panel slot path without reading the registry."""
    checked(Path(d1.__file__), "4096e2d240457baae359fce69702ab49a7c5247893e4f87fb0c3e466c4fe7440")
    path = checked(*literal.PANELS[name][2])
    plan = json.loads(d1.check_unsealed(path.parent.parent / "plan.json").read_text())
    slots = pl.read_parquet(path).with_columns(pl.col("qid").cast(pl.Int64))
    replay.assert_no_forbidden_features(slots.columns, context=name)
    ranked = pl.scan_parquet(d1.check_unsealed(Path(plan["ranked"]))).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    served = (
        ranked.group_by("qid")
        .agg(pl.col("formula").sort_by("score", "ik14", descending=[True, False]).first())
        .collect()
    )
    keys = slots.filter(~pl.col("written")).select(replay.KEYS).lazy()
    listed = (
        ranked.select("qid", "ik14", "formula", s2="score")
        .join(keys, on=list(replay.KEYS), how="semi")
        .collect(engine="streaming")
    )
    slots = replay._attach_served_formula_and_s2(slots, listed, served).with_columns(in_library=pl.lit(False))
    engines = list(replay.default_archived_plugins(d1.DATA, name)) + list(d1._v8_e0_plugins(name))
    slots, _ = replay.apply_plugins(slots, engines)
    replay.assert_no_forbidden_features(slots.columns, context=name)
    step = None if name == "h1" else d1.check_unsealed(d1.DEFAULT_STEPPED_DIR / f"e2ev2_step_{name}.parquet")
    slots = d1._attach_extra_upgraded(
        slots.drop("w5_q", "fwd44_ll", strict=False),
        e2ev2_path=d1.V11_CACHE / f"e2ev2_{name}.parquet",
        e2ev2_step_path=step,
        tcv3_path=d1.V11_CACHE / f"tcv3_{name}.parquet",
        fwd5_path=d1.V12_CACHE / f"fwd5_lce_{name}.parquet",
        fwd6_path=d1.FWD6B_DIR / f"fwd6_lce_{name}.parquet",
        iso_path=d1.ISODIFF_DIR / f"eval_ep1_full/{name}_isodiff.parquet",
    )
    slots = d1.knockout(d1._mask_scores_to_union64(slots, d1.STAGE_B))
    slots = _attach_fwd_lce_col(slots, d1.V12_CACHE / f"fwd5_lce_{name}.parquet", dst_prefix="fwd5")
    slots = d1._mask_scores_to_union64(slots, list(v13_replay.FWD5))
    v13_replay.require_scores(slots, v13_replay.REQUIRED)
    path = d1.DATA / f"tmp/e2e_tta_20261129/export/treecross_tta/{name}-k128.parquet"
    slots = v13_replay.attach_treecross(slots, checked(path, v13_replay.TAPES[name][0]))
    keep = {*legacy.slotfill.RAW, "ik14", "formula", "smiles", "s2", "pmi", *d1.STAGE_B}
    return slots.select(c for c in slots.columns if c in keep)


def build(name, scope):
    ex = read_receipt(ROOT / "exchange.json", EXCHANGE)
    require(
        ex["binding"] == issued.binding() and not ex["allow_evaluation"] and not ex["allow_promotion"],
        "unsealed",
    )
    source = issued.inputs.data
    files = read_receipt(source.ROOT / "inputs.json", issued.inputs.local.literal.INPUT)["files"]
    with np.load(checked(source.ROOT / f"{name}.npz", files[name])) as data:
        qid, raw = data["owners"], data["owner"]
    owner = raw.astype(np.int64)
    slots = features(name)
    original = literal.slots(name)
    require(
        slots.select(original.columns).equals(original)
        and np.array_equal(qid[owner], slots["qid"])
        and sha(qid) == ex["axes"][name]["qid"]
        and sha(raw) == ex["axes"][name]["owner"],
        "wrong panel",
    )
    (module, bundle), _, weights = legacy.readers()
    score, _ = v13_replay.score_by_owner(module, slots.drop("smiles"), bundle, weights)
    key = MetricKeys().keys(slots["smiles"], require_cached=True).astype("S14")
    tie = slots["ik14"].to_numpy().astype("S14")
    order = challenge.ordered(owner, key, tie, score)
    hashes = sha(score), sha(owner[order]), sha(key[order])
    print(name, hashes, flush=True)
    require(hashes == EXPECTED[name], "incumbent mismatch")
    size = np.bincount(owner[order], minlength=len(qid))
    valid = np.arange(15) < size[:, None]
    top = np.where(valid, order[np.where(valid, (size.cumsum() - size)[:, None] + np.arange(15), 0)], -1)
    column, shape = menus.addresses(raw, len(qid))
    positions = np.where(valid, owner[top] * shape[1] + column[top], -1).astype(np.int64)
    require(
        shape[1] == ex["axes"][name]["width"]
        and np.all(~valid | (owner[top] == np.arange(len(qid))[:, None])),
        "wrong positions",
    )
    group = (
        slots.select(pl.struct("qid", "formula", member=pl.col("member") & ~pl.col("written")).rank("dense"))
        .to_series()
        .to_numpy()
    )
    pin = issued.archive.save(
        ROOT / f"{name}_v13.npz",
        score=score,
        key=key,
        tie=tie,
        qid=qid,
        owner=owner,
        group=group,
        top=top,
        positions=positions,
    )
    issued.archive.publish(
        ROOT / f"{name}_v13.json",
        scope,
        sha256=pin,
        code=digest(__file__),
        panel=name,
        exchange=EXCHANGE,
        hashes=hashes,
        count=int(valid.sum()),
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=EXPECTED)
    with usage.Scope() as scope:
        build(parser.parse_args().name, scope)
