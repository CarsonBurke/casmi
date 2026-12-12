"""TensorBoard tags (`casmi.tb`): `flat_tag` gives every tag exactly one "/" and never merges two tags, on the tags
each writer makes and on every tag in the repo's runs; the writer and the event rewrite apply it."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import pytest

from casmi.tb import SummaryWriter, flat_tag, rewrite

RUNS = Path(__file__).resolve().parents[2] / "runs"

# One of each kind of tag the writers make, with what it becomes.
CASES = {
    "train/nll": "train/nll",
    "perf/steps_per_s": "perf/steps_per_s",
    "val/rr": "val/rr",
    "val/ranking/npC2/mrr25": "val_ranking/npC2_mrr25",
    "val/ema_ranking/nonfinite_candidates": "val_ema_ranking/nonfinite_candidates",
    "read/s1/all/own/rr/e180": "read/s1_all_own_rr_e180",
    "read/sel/by_lambda_in_sample/0.25": "read/sel_by_lambda_in_sample_0.25",
    "read/s1/all/own_vs_ref/rr/mean": "read_vs_ref/s1_all_own_rr_mean",
    "read/s1/slice/dep_vs_base/se": "read_vs_base/s1_slice_dep_se",
    "read/vs_ref/sel/mean": "read_vs_ref/sel_mean",
    "read/no_neardup/vs_base/mean": "read_vs_base/no_neardup_mean",
    "read/s2/own_rr_vs_ref/mean": "read_vs_ref/s2_own_rr_mean",
    "read/e180_rule/delta": "read_vs_ref/e180_rule_delta",
    "read/nll/guard/excess": "nll/guard_excess",
    "read/gate/s2/truth_db/mean": "gates/s2_truth_db_mean",
    "read/probe/p1_u/auc": "probe/p1_u_auc",
    "read/fp32/spearman_min": "read_diag/fp32_spearman_min",
    "read/alpha": "read_diag/alpha",
    "read/queries": "read/queries",
    "read/s1/all/own_vs_ref/rr/n": None,
    "read/s1/all/own_vs_ref/rr/z": None,
    "read/probe/p1_u/n0": None,
    "read/nll/guard/tol": None,
    "read/s2/members": None,
    "development/mixed_all/recall_32": "development/mixed_all_recall_32",  # condition_factorial
    "running/clean/completed/recall_1": "running/clean_completed_recall_1",  # dev_generation
    "profile/fast_v3_steady/beam/wall_seconds": "profile/fast_v3_steady_beam_wall_seconds",  # export_profile
    "config/text_summary": "config/text_summary",
    "profile/original_cold/scope/text_summary": "profile_original_cold_scope/text_summary",
    "loss": "misc/loss",
}


def assert_flat(tags) -> None:
    """Every kept tag is `section/name`, is its own image, and no two tags share one."""
    by_flat = defaultdict(set)
    for tag in tags:
        if (flat := flat_tag(tag)) is None:
            continue
        assert flat.count("/") == 1 and all(flat.split("/")), (tag, flat)
        assert flat_tag(flat) == flat, (tag, flat)
        by_flat[flat].add(tag)
    merged = {flat: sources for flat, sources in by_flat.items() if len(sources) > 1}
    assert not merged, merged


def test_cases():
    assert {tag: flat_tag(tag) for tag in CASES} == CASES
    assert_flat(CASES)


def test_read_records_flatten_whole():
    """A whole read record, through `read_scalars`, as the board writes it: every field once, the val/ headlines and
    the restated gates left to their copies."""
    from casmi.e2s.ktrain import read_scalars

    paired = {"mean": 0.1, "se": 0.05, "n": 40, "z": 2.0, "verdict": "gain"}
    split = {"all": 0.5, "e180": 0.4, "other": 0.6, "sel": 0.5}
    s1 = {"own": {"rr": split, "top1": split}, "own_lambda0": {"rr": split, "top1": split},
          "swap": {"rr": split, "top1": split}, "own_vs_ref": {"rr": paired, "top1": paired},
          "own_lambda0_vs_ref": {"rr": paired, "top1": paired}, "own_vs_base": {"rr": paired, "top1": paired},
          "swap_vs_ref": {"rr": paired, "top1": paired}, "swap_vs_base": {"rr": paired, "top1": paired},
          "dep_vs_ref": paired, "dep_vs_base": paired}
    summ = {"step": 100, "sel": {"sel": 0.5, "sel_lambda0": 0.4, "by_lambda_in_sample": {0.25: 0.5, 1.0: 0.6}},
            "s1": {"all": s1, "generated": s1, "slice": s1, "multi": s1},
            "vs_ref": {"sel": paired, "dep_all": paired}, "vs_base": {"sel": paired, "dep_generated": paired},
            "swap_gate": {"gain": 0.1, "se": 0.05, "ok": True, "vs_base": 0.1}, "pass": {"gain": 0.1, "z": 2.0},
            "nll": {"mean": 1.0, "guard": {"excess": 0.01, "se": 0.01, "n": 9, "tol": 0.03}},
            "gate": {"s1": {"truth": 0.3}}, "probe": {"p1_u": {"auc": 0.7, "n0": 5, "n1": 6}}}
    scalars = read_scalars(summ)
    assert {"val/sel", "val/rr", "val/nll"} <= scalars.keys()
    assert not any(t.startswith(("read/swap_gate/", "read/pass/", "read/vs_ref/dep_all/")) for t in scalars)
    assert "read/s1/all/own/rr/all" not in scalars and "read/s1/all/own/rr/e180" not in scalars
    assert_flat(scalars)
    assert all(flat_tag(t) is None for t in scalars if t.endswith(("/n", "/z", "/n0", "/n1", "/tol")))


def test_writer_flattens_drops_and_refuses_merges(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    with SummaryWriter(tmp_path / "tb") as w:
        w.add_scalar("read/s1/all/own/rr/e180", 0.5, 1)
        w.add_scalar("read/s1/all/own_vs_ref/rr/n", 40, 1)
        w.add_text("profile/cold/scope", "{}", 0)
        w.add_scalar("a/b/c", 1.0, 1)
        with pytest.raises(ValueError, match="both map to"):
            w.add_scalar("a/b_c", 1.0, 1)
    acc = EventAccumulator(str(tmp_path / "tb"))
    acc.Reload()
    assert sorted(acc.Tags()["scalars"]) == ["a/b_c", "read/s1_all_own_rr_e180"]
    assert acc.Tags()["tensors"] == ["profile_cold_scope/text_summary"]


def test_rewrite_keeps_every_point(tmp_path):
    from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
    from torch.utils.tensorboard import SummaryWriter as TorchWriter

    with TorchWriter(tmp_path / "old") as w:
        for step in (1, 2):
            w.add_scalar("read/s1/all/own/rr/e180", 0.5 * step, step, walltime=1000.0 + step)
            w.add_scalar("read/vs_ref/sel/n", 40, step, walltime=1000.0 + step)
        w.add_text("config", "x", 0, walltime=999.0)
    (tmp_path / "old/legacy_export_state.json").write_text('{"points": {}}')  # another tool's state, kept as is
    rewrite(tmp_path / "old", tmp_path / "new")

    def points(d):
        return [(e.step, e.wall_time, v.tag, v.tensor.SerializeToString())
                for f in sorted(d.glob("*tfevents*")) for e in EventFileLoader(str(f)).Load() for v in e.summary.value]

    old, new = points(tmp_path / "old"), points(tmp_path / "new")
    assert new == [(s, w, flat_tag(t), v) for s, w, t, v in old if flat_tag(t) is not None]
    assert (tmp_path / "new/legacy_export_state.json").read_text() == '{"points": {}}'
    assert [p[2] for p in new] == ["read/s1_all_own_rr_e180", "read/s1_all_own_rr_e180", "config/text_summary"]


def run_tags():
    """The tags of each tb/ (and tb.orig/, kept through a rewrite) and of each reads.jsonl (what the board makes of
    it), keyed by path."""
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto import event_pb2

    from casmi.e2s.ktrain import read_scalars

    found = {}
    for d, subdirs, files in os.walk(RUNS, followlinks=True):
        d = Path(d)
        if "reads.jsonl" in files:
            found[d / "reads.jsonl"] = set().union(
                *(read_scalars(json.loads(line)).keys() for line in (d / "reads.jsonl").read_text().splitlines()))
        for tb in ("tb", "tb.orig"):
            if tb in subdirs:
                subdirs.remove(tb)
                found[d / tb] = {v.tag for f in (d / tb).glob("*tfevents*") for raw in RawEventFileLoader(str(f)).Load()
                                 for v in event_pb2.Event.FromString(raw).summary.value}
    return {path: tags for path, tags in found.items() if tags}


@pytest.mark.skipif(not RUNS.is_dir(), reason="no runs/ here")
def test_every_tag_in_the_runs():
    """Within one tb/ or log nothing may share a name; across them a raw tag and its image do by design, but no two
    raw tags may."""
    runs = run_tags()
    assert runs
    for tags in runs.values():
        assert_flat(tags)
    raw = set().union(*runs.values())
    raw = {t for t in raw if flat_tag(t) != t}
    assert_flat(raw)
