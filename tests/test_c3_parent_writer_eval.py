from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi import receipt
from casmi.aligned.parent_context import ARMS
from casmi.aligned.writer import WriterConfig
from casmi.denovo.tokens import Vocab
from scripts.editsearch.c3_feedback_loop import ATTEMPTS, _init_decoder
from scripts.editsearch.c3_parent_writer_eval import (
    DRAWS,
    FIT_FORMAT,
    HELD_FORMAT,
    SEED_POLICY,
    TAPE_FORMAT,
    _parse_query,
    active_parents,
    count_draws,
    load_tape,
    match_provenance,
    query_seed,
    sample_all_slots,
    summarize,
    verify_checkpoints,
    with_reach,
)


def test_match_provenance_demands_one_live_source_and_the_full_copy_closure():
    release, checkpoint = {"sha256": "fresh"}, {"sha256": "weights"}
    c3, panels = {"sha256": "outer"}, {"sha256": "panels"}
    ranks = {"release": release, "checkpoint": checkpoint, "ranks": {"sha256": "ranks"}}
    copies = {"v3_proof": {"sha256": "full-copy"}}
    fit = {"format": FIT_FORMAT, "config": {"db_source": "pmi"},
           "inputs": {"db": {"pmi": ranks}, "c3": panels, "copy_closure": copies}}
    held = {"config": {"format": HELD_FORMAT, "db_source": "clean-pmi", "db_proof": {"pmi": ranks},
                       "copy_closure": copies}, "inputs": {"c3": c3}}
    live = {"stamp": release, "binding": {"copy_closure_sha256": "full-copy"},
            "manifest": {"inputs": {"checkpoint": checkpoint}, "config": {"cohort_sha256": "same-fit"}}}
    assert match_provenance(fit, held, c3, panels, live) == {
        "release_sha256": "fresh", "checkpoint_sha256": "weights", "cohort_sha256": "same-fit",
    }
    historical = deepcopy(held)
    historical["config"]["db_source"] = "pmi"
    with pytest.raises(ValueError, match="clean-PMI"):
        match_provenance(fit, historical, c3, panels, live)
    other = deepcopy(held)
    other["config"]["db_proof"]["pmi"]["ranks"] = {"sha256": "other-archive"}
    with pytest.raises(ValueError, match="same verified PMI archive"):
        match_provenance(fit, other, c3, panels, live)


def test_checkpoint_is_exact_fixed_final_ema_with_only_the_qualified_initializer(tmp_path):
    fit, release = tmp_path / "fit", tmp_path / "release.json"
    config = asdict(WriterConfig(lossless=True, parent_context=True, context=4))
    vocab = Vocab.build({"C"})
    initialization = {"release_sha256": "r", "checkpoint_sha256": "w", "cohort_sha256": "c"}
    parent = {"sha256": "t", "arm": "mixed", "db_source": "pmi", "copy_closure_sha256": "copy",
              "selection": "fixed-final-update"}
    status = {"step": 2, "steps": 2, "done": True, "culled": False}
    recipe = {"steps": 2, "seed": 0, "lossless": True, "context": 4, "analog_store": "guarded",
              "parent_arm": "mixed", "parent_store": str(fit), "parent_store_sha256": "t",
              "parent_initializer": str(release)}
    w, b = torch.zeros(2, 2), torch.ones(2)
    model = {"token.weight": w, "output.weight": w, "other.weight": b}
    final = {"model": model, "config": config, "vocab": vocab.tokens, "seed": 0, "holdout": "wave",
             "step": 2, "cursor": 2, "parent_fit": parent, "parent_initializer": initialization}
    last = final | {"recipe": recipe, "ema": {"avg": [w, b], "n": torch.tensor(2.)}}
    args = dict(arm="mixed", fit=fit, fit_hash="t", cohort="wave", copy_sha="copy",
                initializer=initialization, release=release, steps=2, context={"config": config, "vocab": vocab.tokens})
    same, observed, _ = verify_checkpoints(last, final, status, **args)
    assert "parent_arm" not in same and observed == config
    with pytest.raises(ValueError, match="unadmitted parent training recipe"):
        verify_checkpoints(last | {"recipe": recipe | {"init": "/historical.pt"}}, final, status, **args)
    with pytest.raises(ValueError, match="exact parent tape"):
        verify_checkpoints(last, final | {"parent_fit": parent | {"arm": "db"}}, status, **args)
    with pytest.raises(ValueError, match="exact final native EMA"):
        verify_checkpoints(last, final | {"model": model | {"other.weight": b + 1}}, status, **args)


def test_counts_include_every_raw_attempt_and_ignore_formula_invalid_draws(tmp_path):
    vocab = Vocab.build({"C", "O"})
    _init_decoder(vocab.tokens)
    scores = np.zeros(DRAWS)
    done = np.zeros(DRAWS, bool)
    done[[24, 25, 28]] = True
    ids = np.full((DRAWS, 8), vocab.pad, dtype=np.uint8)
    for at, spelling in ((24, "CO"), (25, "OC"), (28, "CCC")):
        encoded = vocab.encode(spelling)
        ids[at, :len(encoded)] = encoded
    emissions = _parse_query([(17, arm, "CH4O", ids, scores, done) for arm in ARMS])
    attempts = pl.DataFrame(emissions, schema=ATTEMPTS, orient="row").rename({"lane": "arm"})
    key = attempts.filter(pl.col("draw") == 24)["mkey"][0]
    assert key is not None and attempts.filter(pl.col("draw") == 28)["mkey"].null_count() == 3

    pack, ledger = tmp_path / "parents.npz", tmp_path / "parents.parquet"
    pl.DataFrame({"parent": [0], "qid": [17], "metric_key": [key], "archive": ["clean-pmi"]}).write_parquet(ledger)
    slots = np.full((1, 3, 4), -1, dtype=np.int32)
    kinds = np.zeros_like(slots, dtype=np.uint8)
    slots[0, 2, 3], kinds[0, 2, 3] = 0, 2
    np.savez(pack, slots=slots, slot_kind=kinds, tokens=vocab.encode("CO")[None])
    parents = active_parents(pack, ledger, np.array([17]), vocab)
    assert parents.select("arm", "slot", "mkey").rows() == [("mixed", 3, key)]

    coverage = pl.DataFrame({"qid": [17] * 3, "arm": ARMS, "pool": ["z_np"] * 3, "readable": [True] * 3})
    counted = count_draws(attempts, parents, coverage)
    assert counted.filter(arm="mixed").select("attempts", "valid_attempts", "distinct_keys", "parent_reemissions").row(0) == (
        96, 2, 1, 2,
    )
    cases = attempts.filter((pl.col("arm") != "db") | (pl.col("draw") >= 25))
    per = with_reach(counted, cases, pl.DataFrame({"qid": [17], "mkey": [key]}))
    assert per.filter(arm="mixed").select("reach25", "reach96").row(0) == (True, True)
    assert per.filter(arm="db").select("reach25", "reach96").row(0) == (False, True)
    report = summarize(per, 10)
    assert any(row["metric"] == "reach25" and row["base"] == "db" and row["net_new"] == 1 for row in report["contrasts"])


def test_native_sampler_drives_fourth_slot_under_shared_query_seed(monkeypatch):
    seeds, slots = [], []
    vocab = Vocab.build({"C"})

    class Encoder:
        fields = ()

        def __init__(self, model, *, measured_slots=None):
            assert model.config.context == 4
            assert measured_slots is None

        def __call__(self, formula, evidence):
            assert (evidence["c_tok"][:, 3] != 0).all()
            b = len(formula)
            return torch.zeros((b, 1, 2)), torch.ones((b, 1), dtype=bool), torch.zeros((b, 4, 2)), torch.ones((b, 4), dtype=bool)

    class Workspace:
        rng = SimpleNamespace(manual_seed=seeds.append)

        def __init__(self, _model, _vocab, *_args, ctx_mem, **kwargs):
            slots.append(ctx_mem.shape[1])
            assert kwargs["width"] == DRAWS and not kwargs["use_prior"]

        def sample_rounds(self, _heavy, rounds):
            assert rounds == 1
            scores = torch.zeros(DRAWS)
            return torch.zeros((DRAWS, 5), dtype=torch.uint8), scores, scores, torch.ones(DRAWS, dtype=bool)

        def close(self):
            slots.append("closed")

    monkeypatch.setattr("casmi.aligned.preference.QueryEncoder", Encoder)
    monkeypatch.setattr("casmi.denovo.fast_decode.GuidedDecodeWorkspace", Workspace)
    model = SimpleNamespace(parameters=lambda: iter([torch.empty(0)]), config=SimpleNamespace(max_len=5, context=4),
                            heavy=lambda f: f, token_atoms=None)
    ctx = {"qids": np.array([71]), "formula": np.zeros((1, 3)), "c_tok": np.ones((1, 4, 2)),
           "c_formula": np.zeros((1, 4, 3)), "c_feat": np.zeros((1, 4, 4)), "p_analog": np.zeros((1, 2, 4, 4))}
    ids, _, done = sample_all_slots(model, vocab, ctx)
    assert ids.shape == (1, DRAWS, 5) and done.all()
    assert slots == [4, "closed"] and seeds == [query_seed(71)]


def test_tape_requires_the_complete_signed_attempt_slots(tmp_path):
    check, weights = {"sha256": "checked"}, {"sha256": "sealed"}
    approved = {"config": {"config": {"max_len": 5}}, "inputs": {"db_final": weights}}
    data = tmp_path / "draws.npz"
    rows = np.array([71, 180], dtype=np.int64)
    shape = (2, DRAWS)
    record = tmp_path / "draws.json"

    def write_tape(n):
        np.savez(data, qids=rows, ids=np.zeros((2, n, 5), dtype=np.uint8), done=np.zeros(shape, dtype=bool),
                 score_cond=np.zeros(shape, dtype=np.float32))
        receipt.write(record, {"format": TAPE_FORMAT, "outputs": {"draws.npz": receipt.file_digest(data)},
                               "inputs": {"check": check, "final": weights},
                               "config": {"arm": "db", "seq_len": 5, "draws": DRAWS, "query_n": 2,
                                          "seed_policy": SEED_POLICY}})

    write_tape(DRAWS)
    assert load_tape(tmp_path, check, approved, "db", rows)[0] == record
    write_tape(DRAWS - 1)
    with pytest.raises(ValueError, match="96 raw attempts"):
        load_tape(tmp_path, check, approved, "db", rows)
