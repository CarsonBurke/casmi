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
