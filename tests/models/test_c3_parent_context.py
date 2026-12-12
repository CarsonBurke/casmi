from dataclasses import replace

import numpy as np
import polars as pl
import pytest
import torch
from test_aligned_writer import small_config, write_pack
from test_writer_analog import _fake_evidence, _tiny_analog_writer

from casmi import receipt
from casmi.aligned.pack import WriterPack
from casmi.aligned.parent_context import ANALOG_ARRAYS, ARMS, SPELLING_ARRAYS, ParentFit
from casmi.aligned.wdata import Batches, Bucket, Shape
from casmi.aligned.writer import Writer
from casmi.aligned.wtrain import Recipe, parent_fit
from casmi.inverse.annotate import formula_counts


@pytest.fixture
def parent_tapes(tmp_path):
    cfg = small_config(context=4, parent_context=True, lossless=True, energies=2)
    raw = write_pack(tmp_path / "writer", cfg)
    pack, analog, tape = raw.path, tmp_path / "analog", tmp_path / "parents"
    analog.mkdir()
    tape.mkdir()
    pl.DataFrame({"owner": raw.s_mol}).write_parquet(pack / "spectra.parquet")
    np.save(pack / "prior_held.npy", np.zeros(len(raw.prior_off) - 1, dtype=bool))
    guards = {"guard_keys": {"sha256": "keys"}, "guard_rows": {"sha256": "rows"}}
    receipt.write(pack / "fit_guard.json", {"format": 1, "cohort_sha256": "fit", "inputs": guards,
                  "overlays": {name: receipt.file_digest(pack / name) for name in (
                      "molecules.parquet", "queries.parquet", "s_role.npy", "prior_held.npy")}})
    receipt.write(analog / "meta.json", {
        "version": "v4_clean_self_contained_modcos_modent", "pack": str(pack), "pack_cohort_sha256": "fit",
        "guard_keys_sha256": "keys", "guard_rows_sha256": "rows",
        "audit": dict(legacy_v1_v2_used=False, guarded_train_scans_in_cc=0, forbidden_keys_in_clean_lib=0,
                      train_nb_embargo_hits=0, eval_analogs_embargo_hits=0),
    })
    n = len(raw.m_formula)
    cc_off = np.zeros(n * 4 + 1, np.int64)
    cc_off[2 * 4 + 1:] = 1
    for name, val in {
        "adduct_carrier": np.zeros(cfg.adducts, np.int8), "clean_lib": np.array([True, True, True, False, False]),
        "cc_off": cc_off, "cc_mz": raw.p_mz[:1], "cc_w": np.array([0.9], np.float32),
        "train_nb": np.full((n, 4), -1, np.int32), "train_sim": np.zeros((n, 4, 2), np.float32),
        "m_mass": np.full(n, 90.0), "m_e180": np.zeros(n, bool),
        "m_canon_len": np.diff(raw.sp_off)[raw.m_sp[:-1]],
    }.items():
        np.save(analog / f"{name}.npy", val)
    roles = np.array([1, 2, 0, 0, 0], np.uint8)
    slots = np.full((n, len(ARMS), 4), -1, np.int32)
    kinds = np.zeros_like(slots, dtype=np.uint8)
    slots[0, 0, 1], kinds[0, 0, 1] = 2, 1
    slots[0, 1, 0], kinds[0, 1, 0] = 0, 2
    slots[0, 2, [1, 2]], kinds[0, 2, [1, 2]] = [2, 0], [1, 2]
    db = raw.vocab.encode("CO").astype(np.uint8)
    for name, val in {
        "role": roles, "slots": slots, "slot_kind": kinds, "db_tok": db, "db_off": np.array([0, len(db)], np.int64),
        "db_formula": formula_counts(["CH4O"]).astype(np.int16),
        "query_scan_off": np.array([0, 1, 2, 2, 2, 2], np.int64), "query_scan_rows": np.array([0, 3], np.int64),
    }.items():
        np.save(tape / f"{name}.npy", val)

    def identities(directory, names):
        rows = {}
        for name in names:
            p = (directory / f"{name}.npy").resolve()
            s = p.stat()
            rows[name] = {"path": str(p), "bytes": s.st_size, "ino": s.st_ino, "dev": s.st_dev,
                          "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns}
        return rows

    meta = {"format": "c3-mixed-fit-pack-v2", "config": {
        "scope": "fit-selection", "writer_pack_cohort_sha256": "fit", "width": 4, "arms": list(ARMS),
        "max_scans": 1, "db_source": "catalogue-order",
    }, "inputs": {k: receipt.file_digest(pack / name) for k, name in (
        ("fit_guard", "fit_guard.json"), ("pack_molecules", "molecules.parquet"), ("pack_spectra", "spectra.parquet"),
        ("roles", "s_role.npy"), ("vocab", "vocab.json"),
    )}, "outputs": {p.name: receipt.file_digest(p) for p in tape.iterdir()}}
    meta["inputs"]["copy_closure"] = {"v3_proof": {"sha256": "fixture"}, "root_count": 5,
                                      "c3_guard_rows": {"sha256": "rows"}}
    meta["inputs"]["analog_source"] = {"meta": receipt.file_digest(analog / "meta.json"),
                                       "bank": identities(analog, ANALOG_ARRAYS),
                                       "spelling": identities(pack, SPELLING_ARRAYS)}
    receipt.write(tape / "meta.json", meta)
    return WriterPack(pack), analog, tape, cfg, meta


def test_parent_batches_share_physical_queries_and_keep_db_peaks_zero(parent_tapes):
    pack, analog, tape, cfg, _ = parent_tapes
    stamp = receipt.file_digest(tape / "meta.json")["sha256"]
    bucket = Bucket(16, 6, 0)
    measured, db, mixed = [Shape(bucket, cfg).views(
        Batches(pack.path, cfg, (bucket,), analog_store=analog, parents=ParentFit(tape, stamp, arm)).batch(0)[1].numpy()
    ) for arm in ARMS]
    for arm in (measured, db, mixed):
        np.testing.assert_array_equal(arm["formula"], np.tile(pack.m_formula[0], (bucket.queries, 1)))
        np.testing.assert_array_equal(arm["p_mz"], measured["p_mz"])
        assert not arm["c_feat"][..., :2].any()
    assert (db["c_tok"] != pack.vocab.pad).any()
    assert not db["p_analog"].any()
    assert not db["c_feat"].any()
    assert measured["p_analog"].any() and mixed["p_analog"].any()


def test_parent_tape_rejects_selection_donor_and_changed_carrier_bytes(parent_tapes):
    pack, analog, tape, _, meta = parent_tapes
    slots = np.load(tape / "slots.npy")
    slots[0, 0, 1] = 1  # The locally held selection owner.
    np.save(tape / "slots.npy", slots)
    pinned = tape / "meta.json"
    with pytest.raises(ValueError, match="Content differs"):
        ParentFit(tape, receipt.file_digest(pinned)["sha256"], "measured").open(pack, analog)
    meta["outputs"]["slots.npy"] = receipt.file_digest(tape / "slots.npy")
    receipt.write(pinned, meta)
    fit = ParentFit(tape, receipt.file_digest(pinned)["sha256"], "measured")
    with pytest.raises(ValueError, match="locally held measured"):
        fit.open(pack, analog)
    np.save(analog / "cc_w.npy", np.array([0.5], np.float32))
    with pytest.raises(ValueError, match="parent source array differs"):
        fit.open(pack, analog)


def test_parents_with_no_alignment_leave_peak_memory_exactly_blind():
    old, vocab = _tiny_analog_writer(context=4)
    writer = Writer(replace(old.config, parent_context=True), vocab).eval()
    with torch.no_grad():
        writer.peak_analog_out.bias[0] = 0.5
        writer.peak_analog_out.weight[0, :].fill_(0.1)
        writer.peak_analog_slot.weight[1, :].fill_(1.0)
    formula, ev = _fake_evidence(writer.config, 1)
    c_present = torch.tensor([[False, True, False, False]])
    alignment = torch.zeros(1, writer.config.peaks, 4, 4)
    blind, mask = writer.encode(formula, **ev)
    parents, mask_p = writer.encode(formula, **ev, p_analog=alignment, c_present=c_present)
    torch.testing.assert_close(parents, blind, atol=0, rtol=0)
    assert torch.equal(mask, mask_p)
    tokens = torch.tensor([[[0, 0, 0], [1, 3, 2], [0, 0, 0], [0, 0, 0]]])
    counts = formula[:, None].expand(-1, 4, -1)
    ctx, present = writer.encode_context(formula, blind[:, 1 + writer.config.spectra:], tokens, counts,
                                          torch.zeros(1, 4, 4), alignment)
    with_metadata, _ = writer.encode_context(formula, blind[:, 1 + writer.config.spectra:], tokens, counts,
                                              torch.ones(1, 4, 4), alignment)
    assert present.any()
    torch.testing.assert_close(ctx, with_metadata, atol=0, rtol=0)
    alignment[0, 0, 1, 0] = 0.9
    matched, _ = writer.encode(formula, **ev, p_analog=alignment, c_present=c_present)
    assert not torch.equal(matched, blind)


def test_parent_recipe_refuses_unsealed_training_streams():
    args = dict(lossless=True, context=4, analog_store="analog", parent_store="fit", parent_store_sha256="digest",
                parent_arm="mixed")
    assert parent_fit(Recipe(**args)).arm == "mixed"
    assert parent_fit(Recipe()) is None
    for variant in ({"lists": True}, {"synth": "other"}, {"init": "previous"}, {"branch": "trunk"}, {"np_share": .5}):
        with pytest.raises(ValueError, match="sealed measured cohort"):
            parent_fit(Recipe(**args, **variant))


def test_parent_fit_requires_the_copy_closed_generation(parent_tapes):
    pack, analog, tape, _, meta = parent_tapes
    pinned = tape / "meta.json"
    meta["format"] = "c3-mixed-fit-pack-v1"
    receipt.write(pinned, meta)
    with pytest.raises(ValueError, match="matching guarded writer fit cohort"):
        ParentFit(tape, receipt.file_digest(pinned)["sha256"], "mixed").open(pack, analog)
    meta["format"] = "c3-mixed-fit-pack-v2"
    meta["inputs"]["copy_closure"]["c3_guard_rows"]["sha256"] = "different"
    receipt.write(pinned, meta)
    with pytest.raises(ValueError, match="full registered physical copy closure"):
        ParentFit(tape, receipt.file_digest(pinned)["sha256"], "mixed").open(pack, analog)


def test_parent_initializer_binds_the_exact_retriever_that_scored_the_tape(monkeypatch):
    from casmi.aligned import retriever_fit
    from casmi.aligned.wtrain import parent_initializer

    release = {"sha256": "retriever-receipt"}
    checkpoint = {"sha256": "retriever-weights"}
    live = {"stamp": release, "binding": {"copy_closure_sha256": "full-copies"},
            "manifest": {"inputs": {"checkpoint": checkpoint}, "config": {"cohort_sha256": "complement"}}}
    monkeypatch.setattr(retriever_fit, "verify_release", lambda path: live)
    fit = {"config": {"db_source": "pmi"}, "inputs": {
        "db": {"pmi": {"release": release, "checkpoint": checkpoint}},
        "copy_closure": {"v3_proof": {"sha256": "full-copies"}},
    }}
    recipe = Recipe(parent_initializer="clean-release.json")
    with pytest.raises(ValueError, match="needs a sealed parent fit"):
        parent_fit(recipe)
    _, lineage = parent_initializer(recipe, fit)
    assert lineage == {"release_sha256": "retriever-receipt", "checkpoint_sha256": "retriever-weights",
                       "cohort_sha256": "complement"}
    fit["inputs"]["db"]["pmi"]["checkpoint"] = {"sha256": "other"}
    with pytest.raises(ValueError, match="sealed recipient-disjoint"):
        parent_initializer(recipe, fit)
