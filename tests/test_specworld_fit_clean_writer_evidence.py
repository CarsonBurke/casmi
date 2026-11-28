from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from casmi.stage2_v5.features import FeatureSpec
from scripts.specworld.fit_clean_writer_evidence import DIRECT, spectral_features


def test_score_only_uses_no_writer_or_structural_features():
    source = ("e2e_rag_z", "writer_z", "writer_q_coverage", "tc_bi_z", "two_cut_hit")
    spec = FeatureSpec(source, (1, 1, 0, 1, 1), "noprov", False, False, True)
    matrix = np.asarray([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=np.float32)
    rows = pl.DataFrame({"qid": [1, 1], **{name: [0.1, 0.2] for name in DIRECT}})
    output, actual = spectral_features(rows, matrix, spec)
    assert actual.names == ("e2e_rag_z", *(f"{name}_{view}" for name in DIRECT for view in ("z", "pct")))
    np.testing.assert_array_equal(output[:, 0], matrix[:, 0])
    np.testing.assert_array_equal(output[:, 2], [0.5, 1.0])
    with pytest.raises(ValueError, match="no-provenance"):
        spectral_features(rows, matrix, replace(spec, arm="capped_prior"))
