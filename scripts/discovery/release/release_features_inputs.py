"""Pinned pre-decision inputs for the grade-free release feature diagnostic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.absent import slotfill
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.v8_unify.decision import load_bundle
from casmi.v8_unify.replay import EnginePlugin, apply_plugins
from scripts.discovery import historical_exposure_decision as hist
from scripts.discovery import v13_weights_replay as replay

DATA = Path("data")
BUNDLE = DATA / "kaggle/casmi-v13-v8contract"
STUB = DATA / "tmp/v13_v8contract_stub_out/commit_stub_receipt.json"
TEST = DATA / "raw/competition/test.parquet"
VISIBLE = DATA / "tmp/v8_release_20261129/kaggle_commit_out"
TIERED = DATA / "tmp/kaggle_tiered/b"
LIVE = DATA / "tmp/v13_v8contract_ship_20261205/h1_8q_2shard/v8_work"
RANKED = DATA / "tmp/v8_release_20261129/dryrun_h1/writer_work/ranked.parquet"
KEYS = ["qid", "ik14"]
PINS = {
    STUB: "a1edc520f9c022e388f18f67a3b09b588e2dbc71a08c68c6196f2d4e88d5cf1c",
    TEST: "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0",
    VISIBLE / "v8_stage_receipt.json": "db5c51abaad2de29a4ae01de9343d1adf1913dfb32ca8a3509034307b26b133a",
    VISIBLE / "writer/answers.parquet": "5dc573532e01b8754c0401388932a3e3ea233e848f7ee5fd3e45db50648d8b22",
    VISIBLE / "writer/ranked.parquet": "0f27616555db6225570fa9d0b9a3435460ce32b226c7f297bba6b8adec182066",
    VISIBLE / "writer/written.parquet": "96dcc7aa74f80e4d8b18ab843e21e1bc675cd7a933fde4efbb222fd375114cde",
    VISIBLE / "writer/report.json": "f1a7ebff3531aba7953c41fe39fdb656e6c5b63392564b802515fa9ad5224f51",
    TIERED
    / "input/competition/test.parquet": "f951ad67fd0b3d3905811d0cb928ce7b5b3c704e3f7c4344e6af205bdf529af3",
    TIERED
    / "tree/writer/work/slot_fill.parquet": "c2d1f7296e41c78da20a7c8fe98cb976c45416e4c4796639946c86d2619d3260",
    TIERED
    / "tree/writer/work/report.json": "d90fea48c86aaff19214db459e9d36c1cf54db8ec7ecc079d8316d75cd198926",
    LIVE / "v8_stage_receipt.json": "9ca7403a518275cddfb99ce1f9f90e0ce11596d6ff3e74f3229fa47fb31e4c02",
    LIVE / "sub_slot_fill.parquet": "850ad55c812eeca3b63448c940a0d41e8373b3dc2c24c0881f12d0022bbb0d70",
    LIVE / "out/answers.parquet": "431ccbc99fa912808559e0afb533ad97f72436d85288a92e76a9b4abaf3067de",
    RANKED: "e2895275a61da1c83c186e791faf4fe84a717b3867947e7da04ea11afcd3e2b6",
    BUNDLE / "model_bundle.json": hist.PINS_DECISION[hist.HEAD],
    BUNDLE / "slot_fill.json": hist.PINS_DECISION[hist.SLOTS],
    TIERED / "input/casmi-writer-c2-slotfill/slot_fill.json": hist.PINS_DECISION[hist.SLOTS],
}
SHARDS = {
    "e2e_tta": (
        "436ce474de9d55fd4687a5ab8434e5509fdb4f4d7634ae9973085ed4fdfb04aa",
        "5e68488c82808043bc20c5bf4def4b7845a3aab851aa4151594adf7ea3ac826d",
    ),
    "e2e_v2": (
        "2e14d166c2192093cdf87926698830797c72771ce86d3677fd9e811d1f56d711",
        "a4d1d444041cce18da96132abd9fa647b0cf4fe1b695a3f992ce3cb8dd1c3946",
    ),
    "forward_v4_5_tta": (
        "577a49cf930908f0b097fe63cfa87e1eec02990fd7b5a24ab81ac8f23d48ecca",
        "dfd685ede11b7ee4b8f9e192bb02015bd57859085f337addc51bd69c86a14a4a",
    ),
    "forward_v5": (
        "d598c2c56ea4030198e8c812129b8232345c302cadf65c380b990e8bdd421afc",
        "56ecff83d2cc8541ded7a98a4e8ef00b575d01836782e5b35bf51ec834e000c1",
    ),
    "forward_v6": (
        "1ef27b802dd1f56fbe131b36a65771d836145028cb94b90acfd51c789d7fef66",
        "54c555257797600d3f15fc904151670501c42f4241b4fa750e63713fed98dbf2",
    ),
    "treecross_tta": (
        "3d96e98afcf580963378cf5cb21e198ef1e3767e2c196ef1e11a24ddda0c5572",
        "31c670669003e8de9e1251ccd82c7bc85b6260445f19d24e3030c821f186e212",
    ),
    "treecross_v3": (
        "c6dc5511692392ea11964e8df4cbd3cde08f38169d78b34493562aceb25b1bb6",
        "55f21c9103aba727843ec2a47fc8bffc55799ef40a1c6e7e40855aabba738cd4",
    ),
}


def bound(path):
    return checked(path, PINS[path])


def models():
    return load_bundle(bound(BUNDLE / "model_bundle.json")), slotfill.Weights.load(
        bound(BUNDLE / "slot_fill.json")
    )


def writer_report(path, n):
    r = json.loads(bound(path).read_text())
    f = r["slot_fill"]
    require(
        r["policy"] == "slot_fill"
        and r["queries"] == n
        and r["top"] == 500
        and r["written"]["insert"] == 50
        and r["step"] == 3000
        and f["aprime"]["step"] == 15000
        and f["f0"]["step"] == 4737,
        "changed writer",
    )
    return dict(
        slot_rows=f["rows"],
        hypotheses=f["hypotheses"],
        hypothesis_coverage=f["coverage"],
        f0_scored=f["f0"]["rows_scored"],
        precision=f["f0"]["read"]["precision"],
    )


def visible():
    """Recover source positions, never the displaced hypothesis's original rank."""
    stub = json.loads(bound(STUB).read_text())
    require(
        stub["stub_active"] and stub["test_sha256"] == PINS[TEST] and stub["submission_rows"] == 400,
        "not stub",
    )
    receipt = json.loads(bound(VISIBLE / "v8_stage_receipt.json").read_text())["receipt"]
    note = writer_report(VISIBLE / "writer/report.json", 400)
    require(receipt["queries"] == 400 and receipt["slot_rows"] == note["slot_rows"], "changed visible writer")
    root = VISIBLE / "writer"
    flags = ["in_pubchem", "in_coconut", "in_lotus"]
    listed = pl.read_parquet(bound(root / "ranked.parquet"), columns=[*KEYS, *flags]).select(
        *KEYS, member=pl.any_horizontal(pl.col(flags).fill_null(False))
    )
    made = pl.read_parquet(bound(root / "written.parquet"), columns=[*KEYS, "listed", "place"])
    admitted = (
        made.filter(~pl.col("listed") & (pl.col("place") <= 100))
        .sort("qid", "place")
        .group_by("qid")
        .head(50)
        .select(*KEYS, member=pl.lit(False))
    )
    kept = pl.read_parquet(bound(root / "answers.parquet"), columns=[*KEYS, "score"]).rename(
        {"score": "release"}
    )
    require(kept.height == 200000 and kept.group_by("qid").len()["len"].min() == 500, "changed retained rows")
    # Rows below rank 500 may come from the full ranking outside the retained shortlist.
    slots = kept.filter(pl.col("release") >= -500).join(
        pl.concat([listed, admitted]), on=KEYS, how="left", validate="1:1"
    )
    require(not slots["member"].null_count(), "unidentified source inside rank 500")
    note.update(v8_pi_median=receipt["diagnostics"]["pi_p50"], v13_stub=True, v13_terminal_observed=False)
    return np.arange(400), slots, note


def tiered():
    raw = pl.read_parquet(bound(TEST))
    visible = pl.read_parquet(bound(TIERED / "input/competition/test.parquet"))
    matched = raw.join(visible.select("molecule_id").unique(), on="molecule_id", how="semi")
    require(
        visible["molecule_id"].n_unique() == 40
        and visible.sort("spectrum_id").equals(matched.sort("spectrum_id")),
        "different visible spectra",
    )
    bound(TIERED / "input/casmi-writer-c2-slotfill/slot_fill.json")
    root = TIERED / "tree/writer/work"
    note = writer_report(root / "report.json", 40)
    slots = pl.read_parquet(bound(root / "slot_fill.parquet"), columns=sorted(slotfill.RAW))
    require(note["slot_rows"] == slots.height, "different 40-owner slot file")
    return np.arange(40), slots, note


def live():
    from scripts.v8_release.serve_v8_on_v7fix import prepare_v7fix_slots

    receipt = json.loads(bound(LIVE / "v8_stage_receipt.json").read_text())["receipt"]
    require(
        receipt["queries"] == 8
        and receipt["bundle_version"] == "v13-v8contract-cleanlib-v1"
        and receipt["outputs"]["answers"]["sha256"] == PINS[LIVE / "out/answers.parquet"],
        "changed live run",
    )
    saved = pl.read_parquet(bound(LIVE / "out/answers.parquet"), columns=[*KEYS, "score"])
    ids = np.unique(saved["qid"].to_numpy())
    slots = prepare_v7fix_slots(
        bound(LIVE / "sub_slot_fill.parquet"), bound(RANKED), qids_filter=set(ids.tolist())
    )
    require(len(ids) == 8 and slots.select(KEYS).equals(saved.select(KEYS)), "live row order changed")
    plugins = []
    for name, hashes in SHARDS.items():
        paths = tuple(
            checked(LIVE / f"out/shard_{i}/live_scores/{name}.parquet", digest)
            for i, digest in enumerate(hashes)
        )
        cols = pl.read_parquet_schema(paths[0]).names()
        mapping = {c: c for c in cols if c not in KEYS and not c.endswith("_unm")}
        plugins.append(EnginePlugin(name, paths, mapping))
    slots, attached = apply_plugins(slots.drop("smiles"), plugins)
    require(len(attached) == len(SHARDS), "missing live engines")
    return ids, slots, saved["score"].to_numpy()


def offline():
    # Select only the roster. No labels, eligibility groups or recorded grades.
    ids = (
        pl.read_parquet(checked(replay.ROOT / "ledger.parquet", replay.SHA), columns=["qid"])["qid"]
        .sort()
        .to_numpy()
    )
    require(len(ids) == len(np.unique(ids)) == 845, "changed W1 roster")
    slots, saved = replay.offers(ids)
    return ids, slots, saved["score"].to_numpy()
