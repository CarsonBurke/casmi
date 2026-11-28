import numpy as np
import polars as pl
import pytest
import torch

from casmi.aligned.specrefine import admission
from casmi.aligned.specrefine.objective import advantages, group_rewards, nucleus_logits, policy_loss


def test_guard_requires_measured_key_disjointness_and_freeze_scope():
    keys = pl.Series(["fit", "donor", "holdout"])
    train = np.array([True, False, False])
    clean = np.array([False, True, False])
    held = {"h1": pl.Series(["holdout"])}
    freeze_scope = pl.Series(["fit", "donor"])
    admission.assert_population(keys, train, clean, held, freeze_scope)
    with pytest.raises(ValueError, match="h1 metric-key overlap"):
        admission.assert_population(keys, train, clean, {"h1": pl.Series(["donor"])}, freeze_scope)
    with pytest.raises(ValueError, match="outside the frozen"):
        admission.assert_population(keys, train, clean, held, pl.Series(["fit"]))


def test_guard_rejects_analog_copy_overlap_and_mismatched_cohort():
    guard = {"cohort_sha256": admission.COHORT, "inputs": {
        "guard_rows": {"sha256": "scans"}, "guard_keys": {"sha256": "keys"},
        "v3_copy_closure": {"v3_proof": {"sha256": "copy"}}, "holdout": {"sha256": "holdout"},
    }}
    bank = {"pack_cohort_sha256": admission.COHORT, "guard_rows_sha256": "scans", "guard_keys_sha256": "keys",
            "v3_copy_closure_sha256": "copy", "holdout_sha256": "holdout",
            "audit": dict.fromkeys(admission.ANALOG_AUDIT, 0)}
    admission.assert_bank(guard, bank)
    with pytest.raises(ValueError, match="original fit and copy closure"):
        admission.assert_bank(guard, bank | {"v3_copy_closure_sha256": "changed"})
    bank["audit"]["v3_copy_closed_scans_in_cc"] = 1
    with pytest.raises(ValueError, match="original fit and copy closure"):
        admission.assert_bank(guard, bank)


def test_metric_key_collision_divides_exact_formula_and_tanimoto_credit():
    keys = np.array([b"truth", b"truth", b"other", b"", b"other"])
    fp = np.array([[3], [3], [1], [0], [1]], dtype=np.uint64)
    reward = group_rewards(
        keys, fp, np.array([True, True, True, False, True]),
        np.array([True, True, False, False, True]), b"truth", fp[0],
    )
    np.testing.assert_allclose(reward, [2.25, 2.25, 0.25, -0.5, 0.5])


def test_group_normalization_and_degenerate_group():
    result = advantages(torch.tensor([[0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]]))
    torch.testing.assert_close(result[0], torch.zeros(3))
    torch.testing.assert_close(result[1].square().mean(), torch.tensor(1.0), atol=3e-6, rtol=0)


def test_nucleus_keeps_crossing_token_and_respects_illegal_tokens():
    logits = torch.tensor([0.65, 0.25, 0.1, 0.0]).log()
    assert nucleus_logits(logits, 0.8).isfinite().tolist() == [True, True, False, False]


def test_policy_loss_clips_ratio_and_ignores_eos_padding():
    logits = torch.tensor([[[1.0, 0.0, 2.0], [2.0, 0.0, 1.0]]], requires_grad=True)
    allowed = torch.tensor([[[True, False, True], [True, False, False]]])
    reference = logits.detach().masked_fill(~allowed, -torch.inf).log_softmax(-1).masked_fill(~allowed, 0.0)
    loss, surrogate, kl = policy_loss(
        logits, reference, allowed, allowed, torch.tensor([[2, 0]]), torch.tensor([[True, False]]),
        torch.tensor([[-3.0, 0.0]]), torch.tensor([1.0]), temperature=1.0, beta=0.03, clip=0.2,
    )
    torch.testing.assert_close(surrogate, torch.tensor(1.2))
    torch.testing.assert_close(kl, torch.tensor(0.0))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_rollout_rescore_includes_eos_once_and_keeps_truncated_prefix():
    from casmi.aligned.specrefine.rollout import sampled_prefix
    from casmi.aligned.writer import Writer, WriterConfig
    from casmi.denovo.tokens import Vocab

    vocab = Vocab.build({"C", "O", "="})
    model = Writer(WriterConfig(vocab=len(vocab.tokens), pad=vocab.pad, d=16, enc_layers=1, dec_layers=1), vocab)
    c, o = vocab.index["C"], vocab.index["O"]
    ids = torch.tensor([[vocab.bos, c, o, vocab.eos, vocab.eos], [vocab.bos, c, o, o, o]])
    heavy = (model.token_atoms[c] + model.token_atoms[o]).unsqueeze(0)
    _, _, remaining, active, legal, nucleus = sampled_prefix(
        model, vocab, ids, heavy, torch.zeros(2, dtype=torch.long),
        torch.ones((2, 4, len(vocab.tokens)), dtype=torch.bool),
    )
    assert active.tolist() == [[True, True, True, False], [True] * 4]
    assert legal[0, :, vocab.eos].tolist() == [False, False, True, True]
    assert not remaining[0, 2].any()
    assert nucleus[0, -1].sum() == 1


def test_grouped_teacher_force_matches_writer_decode():
    from casmi.aligned.specrefine.rollout import decoder_only, score
    from casmi.aligned.writer import Writer, WriterConfig
    from casmi.denovo.tokens import Vocab

    vocab = Vocab.build({"C", "O", "="})
    cfg = WriterConfig(vocab=len(vocab.tokens), pad=vocab.pad, d=16, heads=2, enc_layers=1,
                       dec_layers=2, formula_head=True, context=4)
    model = Writer(cfg, vocab).eval()
    params = decoder_only(model)
    assert params and not any(p.requires_grad for p in model.formula_head.parameters())
    assert not any(p.requires_grad for p in model.encoder.parameters())
    for layer in model.decoder:
        torch.nn.init.normal_(layer.cross_out.weight, std=0.1)
    torch.nn.init.normal_(model.ctx_attn[0].out.weight, std=0.1)
    tokens = torch.randint(len(vocab.tokens), (6, 4))
    counts = torch.rand(6, 4, model.token_atoms.shape[-1])
    memory, context = torch.rand(2, 8, cfg.d), torch.rand(2, 8, cfg.d)
    mask = torch.tensor([[True] * 6 + [False] * 2, [True] * 3 + [False] * 5])
    ctx_mask = torch.tensor([[True] * 8, [False] * 8])
    owner = torch.arange(2).repeat_interleave(3)
    wanted = model.decode(tokens, counts, memory[owner], mask[owner], context, ctx_mask, ctx_owner=owner)
    actual = score(model, tokens, counts, memory, mask, context, ctx_mask)
    torch.testing.assert_close(actual, wanted)


def test_reward_chemistry_matches_registered_definitions():
    from casmi.aligned.specrefine.rewards import describe
    from casmi.chem import formula_vector, metric_key, morgan_fingerprints, parse_formula

    smiles = "C[C@H](O)C(=O)O"
    f, key, fp = describe(smiles, None, None)
    np.testing.assert_array_equal(f, formula_vector(parse_formula("C3H6O3")))
    assert key.decode() == metric_key(smiles)
    np.testing.assert_array_equal(fp, morgan_fingerprints([smiles])[0])
    assert describe("C(", None, None)[0] is None
    f2, key2, fp2 = describe(smiles, key, None, dense=False)
    np.testing.assert_array_equal(f2, f)
    assert key2 == key and fp2 is None


def test_blind_prefix_dedupes_keys_at_each_actual_draw_budget():
    from casmi.aligned.specrefine.eval import prefix_metrics, round_robin

    schedule = round_robin((0, 2, 4), 3, 5)
    assert schedule.tolist() == [0, 6, 12, 1, 7]
    keys = np.array([["other", "other", "", "target", "target"]])
    valid = np.array([[True, True, False, True, True]])
    m = prefix_metrics(keys, valid, np.array(["target"]), (3, 5))
    assert m["recall_3"].tolist() == [False]
    assert m["recall_5"].tolist() == [True]
    assert m["unique_formula_5"].tolist() == [2]
    np.testing.assert_allclose(m["formula_valid_5"], [0.8])


def test_blind_draw_resolution_reuses_the_identity_cache():
    from casmi.aligned.specrefine.eval import resolve_draws
    from casmi.chem import metric_key
    from casmi.denovo.tokens import Vocab

    tokens = Vocab.build({"C", "O"})
    ids = np.array([[tokens.encode("CCO"), tokens.encode("OCC"), tokens.encode("CCO")]])
    inv, rows = resolve_draws(tokens, ids, 1)
    assert inv[0, 0] == inv[0, 2]
    assert rows[inv[0, 0]] == rows[inv[0, 1]] == (metric_key("CCO"), "CCO", "C2H6O")
    assert resolve_draws(tokens, ids, 1)[1] == rows


def test_v2_exact_hits_get_full_credit_and_only_admissible_wrong_keys_repeat():
    from casmi.aligned.specrefine.objective import exact_rewards

    keys = np.array([b"truth", b"truth", b"wrong", b"wrong", b"wrong", b"", b"", b"", b"other"])
    valid = np.array([True, True, True, True, True, False, True, True, True])
    formula = np.array([True, False, False, True, True, True, True, True, True])
    np.testing.assert_allclose(
        exact_rewards(keys, valid, formula, b"truth"),
        [3, 3, -0.5, 0, -0.3, -0.5, 0, 0, 0],
    )


def test_v3_changes_bonus_and_wrong_duplicate_penalty_without_discounting_truth():
    from casmi.aligned.specrefine.objective import exact_rewards

    keys = np.array([b"truth", b"truth", b"wrong", b"wrong", b"wrong", b""])
    valid = np.array([True, True, True, True, True, False])
    formula = np.array([True, False, True, True, False, False])
    np.testing.assert_allclose(
        exact_rewards(keys, valid, formula, b"truth", exact_bonus=1.0, duplicate_penalty=-0.25),
        [1, 1, 0, -0.25, -0.5, -0.5],
    )


def test_serving_issuance_handles_ties_at_writer_limit(monkeypatch):
    from scripts.specrefine import w1_portfolio as replay

    monkeypatch.setattr(replay, "parse_tokens", lambda raw, length: (f"{raw[0]:02}", "CH4"))
    monkeypatch.setattr(replay, "canonical_key", lambda canonical: canonical)
    # Key 49 appears before 48, but only ties it on its second draw.
    ids = np.array([49, *range(47), 48, 49], dtype=np.uint8).reshape(-1, 1)
    scores = np.array([-3.0, *([-1.0] * 47), -2.0, -2.0])
    known = {f"{i:02}" for i in range(47)}
    assert replay.novel_writer_keys((10, ids, scores, known, 6)) == (10, ["49"])
    assert replay.novel_writer_keys((10, ids, scores, set(), 6)) == (10, ["00", "01", "02", "03", "04", "05"])


def test_db_replay_pairs_nll_and_preserves_unscored_query_denominator():
    from scripts.specrefine.db_replay import rank_pairs

    rows = pl.DataFrame({
        "qid": [1, 1, 2, 2], "ik14": ["a", "b", "a", "b"], "key": ["a", "b", "a", "b"],
        "is_true": [True, False, True, False], "sft": [-1., -2., -3., -2.], "v2": [-3., -2., -1., -2.],
    })
    result = rank_pairs(rows, "sft", "v2", pl.Series([1, 2, 3]))
    assert result["queries"] == 3
    assert result["truth_nll_queries"] == 2
    assert result["mean_candidate_nll"]["control"] == 2.
    assert result["candidate_mrr"]["control"] == 0.5
    assert result["candidate_mrr"]["delta"] == 0.


def test_np500_cap_replay_deduplicates_engines_and_counts_unissued_queries(tmp_path, monkeypatch):
    from casmi import receipt
    from scripts.specrefine import np500_portfolio as replay

    truth = pl.DataFrame({"qid": [1, 2, 3, 4], "mkey": ["a", "b", "c", "d"]})
    monkeypatch.setattr(replay, "signed_panel", lambda name, labels: truth)
    rows = pl.DataFrame({
        "qid": [1, 1, 2, 3], "arm": ["v4", "cd2", "v5", "alt_v5"],
        "key": ["a", "a", "b", "c"], "rank": [1, 1, 1, 1],
    })
    pools = tmp_path / "capped-pools.parquet"

    def save(data):
        data.write_parquet(pools)
        receipt.write(tmp_path / "paired-pools.json", {"outputs": {pools.name: receipt.file_digest(pools)}})

    save(rows)
    result = replay.read(tmp_path)
    assert result["fixed"] == {"rows": 1, "hits": 1, "n": 4}
    assert result["control"] == result["treatment"] == {"rows": 2, "hits": 2, "n": 4}
    assert result["control_only"] == result["treatment_only"] == 1
    save(rows.with_columns(pl.when(pl.col("arm") == "alt_v5").then(7).otherwise(pl.col("rank")).alias("rank")))
    with pytest.raises(ValueError, match="exceeded its production cap"):
        replay.read(tmp_path)
