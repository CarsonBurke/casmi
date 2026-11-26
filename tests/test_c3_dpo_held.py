import numpy as np
import polars as pl
import pytest

from scripts.editsearch import c3_dpo_held, c3_feedback_eval


def test_matched_fit_difference_is_only_reward():
    dpo = {"objective": "dpo", "steps": 400, "reward": "signed verifier", "beta": .1}
    shuffle = dpo | {"reward": "within-query permutation, PCG64 seed 0"}
    c3_dpo_held.compare_fits(dpo, shuffle)
    with pytest.raises(ValueError, match="reward assignment"):
        c3_dpo_held.compare_fits(dpo, shuffle | {"beta": .2})


def test_tape_binds_complete_ids_and_dtypes():
    n, m = 2, c3_dpo_held.DRAWS
    packed = {"qids": np.arange(n), "ids": np.zeros((n, m, 4), dtype=np.uint8),
              "score_cond": np.zeros((n, m), dtype=np.float32), "done": np.zeros((n, m), dtype=bool)}
    c3_dpo_held.validate_tape(packed, 4)
    with pytest.raises(ValueError, match="packed geometry"):
        c3_dpo_held.validate_tape(packed | {"ids": packed["ids"].astype(np.int64)}, 4)


def test_preference_arm_does_not_receive_untouched_base_draws():
    members = pl.DataFrame({"panel": ["clean_z", "clean_z"], "qid": [1, 1], "mkey": ["A", "B"],
                            "lane": ["round1", "dpo"], "score": [.9, .4], "spectral": [.9, .4]})
    q = pl.DataFrame({"panel": ["clean_z"], "qid": [1], "truth_key": ["A"]})
    base = c3_feedback_eval.rank_arm(q, members, "round1", continuation=False)
    fitted = c3_feedback_eval.rank_arm(q, members, "dpo", continuation=False)
    assert base["issued25"][0] and base["n_candidates"][0] == 1
    assert not fitted["raw_support"][0] and fitted["n_candidates"][0] == 1
