import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.aligned.writer_synth import RELEASE, TEACHER_ZERO
from casmi.isoformer.c3_router import request_table
from kaggle.writer.c3_wide_infer import SYNTH_RELEASE, reduce_draws, validate_teacher
from kaggle.writer.c3_wide_pipeline import RerankedPrefix, partition, seed_candidates


def test_wide_route_preserves_prefix_and_never_replaces_a_guarded_out_slot():
    q = pl.DataFrame({"qid": list(range(10)), "spectra": [[i] for i in range(10)]})
    scores = q.select("qid").with_columns(p_absent=pl.lit(.5)).reverse()
    guard = q.select("qid", admit=pl.col("qid") != 1)
    old = request_table(scores, q, guard)
    wide = request_table(scores, q, guard, 50)
    prefix, suffix = partition(wide, len(q), 50)
    assert prefix.drop("route_rank").equals(old)
    assert suffix.select("qid", "route_rank").rows() == [(2, 3), (3, 4), (4, 5)]
    with pytest.raises(ValueError, match="outside"):
        partition(wide.with_columns(route_rank=pl.col("route_rank") + 5), len(q), 50)


def test_seed_candidates_bind_counted_router_drawing_and_order_by_incumbent():
    parent = pl.DataFrame({"qid": [3, 3, 3, 4], "ik14": ["a", "b", "c", "a"],
                           "smiles": ["C", "CC", "O", "C"], "formula": ["CH4", "C2H6", "H2O", "CH4"],
                           "score": [1., 2., 3., 4.]})
    counted = pl.DataFrame({"qid": [3, 3, 4], "ik14": ["a", "b", "a"]})
    suffix = pl.DataFrame({"qid": [3], "route_rank": [4]})
    assert seed_candidates(parent, counted, suffix).select("qid", "ik14").rows() == [(3, "b"), (3, "a")]


def test_prefix_preserves_skip_count_and_slots_while_verifier_reorders_keys():
    selected = pl.DataFrame({"qid": [7, 8], "keys": [["one", "two"], []], "slots": [[2, 5], []]})

    class FixedPlacement:
        def plan(self, candidates, requests):
            return selected

    verified = pl.DataFrame({"qid": [7, 7, 7, 8], "key": ["one", "two", "three", "x"],
                             "rank": [1, 2, 3, 1], "omni": [.2, .1, 1., 2.]})
    out = RerankedPrefix(FixedPlacement(), verified, ("omni",)).plan(pl.DataFrame(), pl.DataFrame())
    assert out.select("qid", "slots").equals(selected.select("qid", "slots"))
    assert out["keys"].to_list() == [["one", "three"], []]


def test_wide_teacher_binds_the_shared_synthesis_receipt(tmp_path):
    run = tmp_path / "writer/run"
    bank = tmp_path / "writer/teacher"
    run.mkdir(parents=True)
    bank.mkdir()
    writer, teacher = run / "best.pt", bank / "ema_16477.pt"
    writer.write_bytes(b"writer")
    teacher.write_bytes(b"teacher")
    ancestry = bank / "likelihood-ancestry.json"
    receipt.write(ancestry, {
        "format": "omni-v4-mle-v1", "checkpoint": receipt.file_digest(teacher), "checkpoint_name": teacher.name,
        "stage_complete": True, "initializer": None, "step": 16477, "schedule": 16477,
        "copy_closure": {"sha256": "closure"}, "audit": {"overlap": dict.fromkeys(TEACHER_ZERO, 0)},
    })
    common = {role: {"sha256": role, "bytes": 8} for role in ("fit_guard", "analog_guard", "synth_build")}
    synth = bank / SYNTH_RELEASE
    receipt.write(synth, {
        "format": RELEASE, "config": {"cohort_sha256": "cohort", "teacher_copy_closure_sha256": "closure"},
        "inputs": {**common, "synth_manifest": {"sha256": "manifest", "bytes": 8},
                   "synth_teacher_checkpoint": receipt.file_digest(teacher),
                   "synth_teacher_ancestry": receipt.file_digest(ancestry)},
    })
    receipt.write(run.parent / "lineage.json", {
        "format": "c3-writer-v4-24k-release-v1", "config": {"cohort_sha256": "cohort"},
        "inputs": {**common, "checkpoint": receipt.file_digest(writer), "shared_synth_release": receipt.file_digest(synth),
                   "shared_synth_manifest": {"sha256": "manifest", "bytes": 8}},
    })
    assert validate_teacher(bank, run)[:3] == (teacher, ancestry, bank / "adducts.txt")
    synth.write_bytes(synth.read_bytes() + b" ")
    with pytest.raises(ValueError, match="signed v4 writer and its shared synthesis release"):
        validate_teacher(bank, run)


def test_wide_reducer_rejects_a_tape_with_different_query_order(tmp_path):
    receipt.write(tmp_path / "vocab.json", {"tokens": []})
    tape = tmp_path / "draws.npz"
    np.savez(tape, qids=[9, 8], ids=np.zeros((2, 512, 1), dtype=np.uint8),
             scores=np.zeros((2, 512)), done=np.ones((2, 512), dtype=bool))
    with pytest.raises(ValueError, match="does not cover the signed prediction plan"):
        reduce_draws(tape, pl.DataFrame({"qid": [8, 9]}), pl.DataFrame(), tmp_path, 1)
