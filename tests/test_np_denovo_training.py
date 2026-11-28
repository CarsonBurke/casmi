import numpy as np
import torch
from torch import nn

from casmi.aligned.np_writer import NaturalProductWriter
from casmi.aligned.wdata import Shape
from casmi.aligned.writer import WriterConfig
from scripts.specworld.pretrain_np_denovo import _split_at
from scripts.specworld.train_np_denovo import FIT_BUCKETS


def test_fixed_graph_dose_splits_targets_without_modifying_teacher_inputs():
    tokens = np.array([[1, 4, 2, 0], [1, 5, 5, 2]], dtype=np.uint8)
    views = {"tokens": tokens.copy(), "target_mask": np.zeros_like(tokens, dtype=bool)}
    _split_at(views, 0, skip=1, take=3)
    np.testing.assert_array_equal(views["tokens"], tokens)
    np.testing.assert_array_equal(views["target_mask"], [[0, 0, 1, 0], [0, 1, 1, 0]])
    _split_at(views, 0, skip=4, take=1)
    assert views["target_mask"].sum() == 1
    assert views["target_mask"][1, 3]


def test_projection_sees_all_posterior_blocks():
    model = NaturalProductWriter.__new__(NaturalProductWriter)
    nn.Module.__init__(model)
    model.posterior_projection = nn.Parameter(torch.ones((4, 2048, 2)))
    model.posterior_position = nn.Parameter(torch.zeros(4, 2))
    model.posterior_norm = nn.Identity()
    probability = torch.zeros((1, 8192))
    probability[0, [0, 2048, 4096, 8191]] = torch.tensor([1, 4, 9, 16]) / 16
    expected = torch.tensor([1, 2, 3, 4]).float() / 4
    torch.testing.assert_close(model.posterior_memory(probability)[0, :, 0], expected)


def test_certified_training_packs_only_retained_analog_rows():
    cfg = WriterConfig(vocab=10, pad=0, adducts=1, context=4)
    bucket = FIT_BUCKETS[0]
    _, fields = Shape(bucket, cfg, scan_rows=True).empty(0)
    assert fields["c_idx"].shape == (bucket.queries // 2,)
    assert fields["c_tok"].shape[0] == bucket.queries // 2
    assert fields["scan_rows"].shape == (bucket.queries, cfg.spectra)
    assert (fields["scan_rows"] == -1).all()


def test_short_budget_preserves_native_route_formulas_and_draw_order():
    from scripts.specworld.evaluate_np_denovo import _rank_budget

    ids = np.arange(64, dtype=np.uint8).reshape(1, 64, 1)
    done = np.zeros((1, 64), dtype=bool)
    done[0, [0, 40, 56]] = True
    scores = np.arange(64, dtype=np.float32)[None]

    def resolve(tokens):
        formula = {0: "C", 40: "C2", 56: "C3"}
        return [(str(int(token)), "C", formula[int(token)]) for token in tokens[:, 0]]

    offers, counts, _ = _rank_budget(np.array([1]), ids, done, scores, [("C", "C2", "C3")], resolve, 64)
    assert offers["metric_key"].to_list() == ["56", "40", "0"]
    assert counts["formula_valid_checked"].item() == 3
