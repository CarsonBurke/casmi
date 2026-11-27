from __future__ import annotations

import json

import numpy as np
import pytest

from casmi import receipt
from scripts.aligned.pmi_margin_c3_assemble import assemble


def test_c3_parts_preserve_original_slice_and_intra_slice_draw_order(tmp_path):
    panel = "np500"
    roots = []
    for start, stop in ((4, 8), (0, 4)):
        part = tmp_path / str(start)
        part.mkdir()
        roots.append(part)
        (part / f"{panel}_meta.parquet").write_bytes(b"same physical inputs")
        (part / f"{panel}_seeds.parquet").write_bytes(b"same seed inputs")
        path = part / f"{panel}_w0p00.npz"
        runs = np.arange(start * 64, stop * 64)[None]
        np.savez(path, qids=np.array([7]), ids=runs[:, :, None], score_cond=runs,
                 score_prior=np.zeros_like(runs), done=np.ones_like(runs, dtype=bool),
                 slice_id=np.repeat(np.arange(start, stop), 64))
        report = {"preset": "v2", "step": 640, "checkpoint": {"sha256": "fixed"},
                  "slice_range": [start, stop], "draws_per_slice": 64, "queries": 1,
                  "draw_archive": receipt.file_digest(path), "q_batch": 32,
                  "seed_bank": {"sha256": "seeds"}, "teacher": {"sha256": "teacher"},
                  "analog_store": {"sha256": "analog"}}
        (part / f"{panel}_summary.json").write_text(json.dumps(report))

    out = tmp_path / "assembled"
    assemble(panel, roots, out)
    with np.load(out / f"{panel}_w0p00.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["ids"][0, :, 0], np.arange(512))
        np.testing.assert_array_equal(archive["score_cond"][0], np.arange(512))
    with pytest.raises(ValueError, match="exactly once"):
        assemble(panel, [roots[0], roots[0]], out)


def test_c3_reuses_exact_parent_seed_menu_and_checks_truth(tmp_path):
    import polars as pl

    from scripts.aligned.c3_portfolio_decode import archived_seeds

    qid = np.array([7, 3])
    seed = tmp_path / "seeds.parquet"
    menus = [["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"], ["AAAAAAAAAAAAAA"]]
    pl.DataFrame({"qid": qid, "seed_ik14": menus}).write_parquet(seed)
    assert archived_seeds(seed, qid, ["CCCCCCCCCCCCCC", "BBBBBBBBBBBBBB"]) == (menus, sorted(set(sum(menus, []))))
    with pytest.raises(ValueError, match="seed order"):
        archived_seeds(seed, qid[::-1], ["CCCCCCCCCCCCCC", "BBBBBBBBBBBBBB"])
    with pytest.raises(ValueError, match="held truth"):
        archived_seeds(seed, qid, ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"])


def test_w1_c3_rescue_global_dedup_and_routing():
    import polars as pl

    from casmi.chem import metric_key
    from casmi.denovo.tokens import Vocab
    from scripts.aligned.w1_c3_rescue import _apply_formula_routing, _assemble_arm, _resolve_unique_draws

    # 1. Global 2-stage dedup collapses duplicate token rows, stereoisomers -> same csmi, and tautomers -> same ik14
    smis = [
        "C[C@H](O)CC",     # stereo 1
        "C[C@@H](O)CC",    # stereo 2 (same csmi as stereo 1!)
        "C[C@H](O)CC",     # exact duplicate token row
        "C(C",             # invalid SMILES
        "CC(=O)CC(=O)C",   # keto tautomer
        "CC(=O)C=C(O)C",   # enol tautomer (same metric_key!)
    ]
    chars = sorted({c for s in smis for c in s})
    vocab = Vocab(("<pad>", "<bos>", "<eos>", *chars))
    seq_len = max(len(s) for s in smis) + 2
    ids = np.full((1, len(smis), seq_len), vocab.pad, dtype=np.int32)
    for d, s in enumerate(smis):
        toks = [vocab.bos, *(vocab.index[c] for c in s), vocab.eos]
        ids[0, d, : len(toks)] = toks
    sc = np.array([[-2.0, -1.5, -3.0, -0.1, -2.5, -1.0]], dtype=np.float32)

    [uid], resolved, st = _resolve_unique_draws([ids], vocab.tokens, workers=1)
    assert st["total_draws"] == 6
    assert st["unique_token_rows"] == 5  # duplicate stereo 1 collapsed
    assert st["unique_csmi"] == 3        # stereo 1 + stereo 2 collapsed to 1 csmi; keto + enol = 2 csmis

    tk_taut = metric_key("CC(=O)CC(=O)C")
    tk_alc = metric_key("C[C@H](O)CC")
    assert tk_taut is not None and tk_alc is not None
    rr, cr = _assemble_arm(np.array([42]), [tk_alc], uid, sc, resolved)
    assert rr == [(42, 2, 5, 2)]  # 5 valid draws, 2 distinct ik14s; keto/enol (-1.0) ranks #1, alcohol (-1.5) ranks #2
    assert [(r[1], r[4], r[5]) for r in cr] == [(tk_taut, -1.0, 2), (tk_alc, -1.5, 3)]

    # 2. k128_plus_fh_slot3 keeps K128 top-2 and injects first unseen FH formula at slot 3
    cohort = pl.DataFrame({"qid": [1, 2]})
    top3_f = {1: ["C10H12O2", "C10H14O2", "C10H16O2"], 2: ["C6H6", "C6H8", "C6H10"]}
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "route.parquet"
        pl.DataFrame({
            "qid": [1],
            "k128_f1": ["C10H12O2"], "k128_f2": ["C10H14O2"], "k128_f3": ["C10H16O2"],
            "fh_f1": ["C10H12O2"], "fh_f2": ["C11H12O2"], "fh_f3": ["C12H12O2"],
            "fused_logp_f1": ["C10H12O2"], "fused_logp_f2": ["C11H12O2"], "fused_logp_f3": ["C10H14O2"],
            "fused_rrf_f1": ["C10H12O2"], "fused_rrf_f2": ["C10H14O2"], "fused_rrf_f3": ["C11H12O2"],
        }).write_parquet(rp)
        out_df, out_top3 = _apply_formula_routing(cohort, top3_f, rp, "k128_plus_fh_slot3")
        assert out_top3[1] == ["C10H12O2", "C10H14O2", "C11H12O2"]
        assert out_top3[2] == ["C6H6", "C6H8", "C6H10"]
        assert out_df["blind_f3"].to_list() == ["C11H12O2", "C6H10"]
