from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import formula_counts
from scripts.specworld.np_denovo_roles import _copy_owner_keys, _token_roster


def test_copy_veto_maps_scan_positions_to_normalized_keys(tmp_path):
    np.save(tmp_path / "blocked-owners.npy", [2])
    np.save(tmp_path / "blocked-copy-scans.npy", [0, 2])
    corrected = pl.DataFrame({"metric_key": ["A" * 14, "B" * 14, "C" * 14]})

    keys = _copy_owner_keys(tmp_path, np.array([1, 0, 1]), corrected)

    assert set(keys) == {"B" * 14, "C" * 14}


def test_prior_reuses_only_matching_native_prefix_tokens(tmp_path):
    vocab = Vocab.build({"C", "O", "F", "(", ")"})
    sequences = [vocab.encode(s) for s in ("CC", "OCC", "CCF")]
    np.save(tmp_path / "prior_key.npy", np.array([10, 20, 30], np.uint64))
    pack = SimpleNamespace(
        vocab=vocab, build={"prior": {"corpus_rows": 2}}, path=tmp_path,
        prior_np=np.ones(3, bool), prior_off=np.r_[0, np.cumsum([len(ids) for ids in sequences])],
        prior_tok=np.concatenate(sequences).astype(np.uint8),
        prior_formula=formula_counts(["C2H6", "C2H6O", "C2H5F"]),
    )
    pool = pl.DataFrame(
        {"smiles": ["CC", "CCO", "CCF", "O"], "metric_key": ["A" * 14, "B" * 14, "C" * 14, "D" * 14],
         "isomer_row": [90, 91, 92, 93]},
    )
    counts = formula_counts(["C2H6", "C2H6O", "C2H5F", "C2H6"])

    arrays, ledger = _token_roster(pack, pool, np.array([10, 20, 30, 40], np.uint64), counts, None)

    assert arrays["np_prior"].tolist() == [0]
    assert arrays["np_extra_offsets"].tolist() == [0, 5, 10]
    assert arrays["np_extra_formula"].tolist() == counts[1:3].tolist()
    assert ledger["mapping"].to_list() == [0, -2, -3, -1]
