"""scripts/ranker/setrank.py: the set ranker's lists, encoding, loss and model invariances, and that it learns a
planted signal (small CPU fixtures; the lab trains on CUDA)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ranker"))
import setrank  # noqa: E402

CPU = torch.device("cpu")


def fixture(lists=6, size=40, features=5, seed=0, signal=True):
    """`lists` lists of `size` rows: per row its list, formula (4 per list), metric key (rows 0 and 1 of each list
    share one: two drawings), label (one true row) and features; with `signal` feature 0 is highest at the truth."""
    rng = np.random.default_rng(seed)
    list_id = np.repeat(np.arange(lists), size)
    formula = np.array([f"F{i % 4}" for i in range(len(list_id))])
    key = np.array([f"K{i:013d}".encode() for i in range(len(list_id))], dtype="S14")
    key[1::size] = key[0::size]
    label = np.zeros(len(list_id), bool)
    truth = rng.integers(2, size, lists) + np.arange(lists) * size
    label[truth] = True
    x = rng.normal(size=(len(list_id), features)).astype(np.float32)
    x[rng.random(x.shape) < 0.1] = np.nan
    if signal:
        x[truth, 0] = rng.uniform(1, 2, lists) + np.nanmax(x[:, 0])
    return list_id, formula, key, label, x


def test_lists_pad_code_and_mark_true_keys():
    list_id, formula, key, label, _ = fixture(lists=3, size=7)
    label[:] = False
    label[1] = True  # the second drawing of list 0's shared key: both drawings are the truth to the metric
    label[7 + 5] = True
    li = setrank.build_lists(list_id, formula, key, label, np.r_[np.full(7, 2.0), np.ones(14)], CPU)
    assert li.index.shape == (3, setrank.LIST)
    assert (li.index[:, :7] == torch.arange(21).view(3, 7)).all() and (li.index[:, 7:] == -1).all()
    assert (li.formula[:, 7:] == -1).all() and (li.key[:, 7:] == -1).all()
    assert li.formula[0, :7].tolist() == [0, 1, 2, 3, 0, 1, 2]
    assert li.key[0, 0] == li.key[0, 1] and len(set(li.key[0, :7].tolist())) == 6
    assert li.pos[0, :7].tolist() == [True, True, False, False, False, False, False]
    assert li.pos[1, 5] and li.pos[1].sum() == 1 and not li.pos[2].any()
    assert li.weight.tolist() == [2.0, 1.0, 1.0]


def test_key_loss_reads_each_key_at_its_best_drawing():
    s = torch.tensor([[2.0, 0.5, 1.0, -1.0, float("-inf")]])
    key = torch.tensor([[0, 0, 1, 2, -1]])
    pos = torch.tensor([[False, False, True, False, False]])
    # keys at their best drawing: 2.0, 1.0, -1.0; the truth is key 1
    want = -torch.log(torch.exp(torch.tensor(1.0)) / torch.exp(torch.tensor([2.0, 1.0, -1.0])).sum())
    got = setrank.key_softmax_loss(s, key, pos, torch.ones(1))
    assert torch.allclose(got, want)
    # weights scale lists; the loss is their mean
    two = setrank.key_softmax_loss(s.repeat(2, 1), key.repeat(2, 1), pos.repeat(2, 1), torch.tensor([3.0, 1.0]))
    assert torch.allclose(two, 2 * want)
    # a rival's other drawings below its best one change nothing
    s2 = s.clone()
    s2[0, 1] = -5.0
    assert torch.allclose(setrank.key_softmax_loss(s2, key, pos, torch.ones(1)), want)


def test_encoder_is_the_cdf_and_keeps_missing():
    x = torch.tensor([[0.0, 5.0], [1.0, float("nan")], [2.0, 7.0], [3.0, 9.0]])
    enc = setrank.Encoder(x, 5)
    u = enc.encode(torch.tensor([[-1.0, 6.0], [1.5, float("nan")], [10.0, 100.0]])).float()
    assert torch.isnan(u[1, 1]) and not torch.isnan(u[[0, 1, 2], [0, 0, 0]]).any()
    assert ((u[~torch.isnan(u)] >= 0) & (u[~torch.isnan(u)] <= 1)).all()
    assert u[0, 0] < u[1, 0] < u[2, 0] and u[0, 1] < u[2, 1]
    # a monotone transform of the sample and the input leaves the encoding as it is
    enc2 = setrank.Encoder(torch.exp(x), 5)
    u2 = enc2.encode(torch.exp(torch.tensor([[-1.0, 6.0], [1.5, float("nan")], [10.0, 100.0]]))).float()
    assert torch.equal(torch.nan_to_num(u, -1), torch.nan_to_num(u2, -1))


@pytest.mark.parametrize("layers", [0, 2])
def test_model_is_permutation_equivariant_and_ignores_padding(layers):
    torch.manual_seed(0)
    list_id, formula, key, label, x = fixture(lists=2, size=30)
    enc = setrank.Encoder(torch.from_numpy(x), 64)
    u = setrank.encode_rows(enc, x, CPU)
    li = setrank.build_lists(list_id, formula, key, label, np.ones(len(x)), CPU)
    model = setrank.SetRanker(x.shape[1], replace(setrank.Net(), layers=layers, d=32)).eval()
    with torch.no_grad():
        s = model(setrank.gather(u, li), li.formula, li.key)
        assert torch.isinf(s[:, 30:]).all() and torch.isfinite(s[:, :30]).all()
        # permute list 0's rows (its index, codes and truth together)
        perm = torch.randperm(30)
        p = setrank.Lists(li.index.clone(), li.formula.clone(), li.key.clone(), li.pos.clone(), li.weight)
        for t in (p.index, p.formula, p.key, p.pos):
            t[0, :30] = t[0, perm]
        sp = model(setrank.gather(u, p), p.formula, p.key)
        assert torch.allclose(sp[0, :30], s[0, perm], atol=1e-5)
        # what padding slots hold does not reach the real slots
        junk = setrank.gather(u, li).clone()
        junk[:, 30:] = 0.123
        assert torch.allclose(model(junk, li.formula, li.key)[:, :30], s[:, :30], atol=1e-5)


def test_list_context_is_read_only_with_attention():
    """The same row scores differently next to different rivals with attention, identically without."""
    torch.manual_seed(0)
    list_id, formula, key, label, x = fixture(lists=2, size=30)
    x[30] = x[0]  # list 1's first row is list 0's first row, among other rivals
    enc = setrank.Encoder(torch.from_numpy(x), 64)
    u = setrank.encode_rows(enc, x, CPU)
    li = setrank.build_lists(list_id, formula, key, label, np.ones(len(x)), CPU)
    for layers, same in ((0, True), (2, False)):
        model = setrank.SetRanker(x.shape[1], replace(setrank.Net(), layers=layers, d=32)).eval()
        with torch.no_grad():
            s = model(setrank.gather(u, li), li.formula, li.key)
        assert torch.isclose(s[0, 0], s[1, 0], atol=1e-5) == same


def test_training_learns_a_planted_signal():
    list_id, formula, key, label, x = fixture(lists=48, size=40, seed=1)
    enc = setrank.Encoder(torch.from_numpy(x), 128)
    u = setrank.encode_rows(enc, x, CPU)
    tr = list_id < 32
    train = setrank.build_lists(list_id[tr], formula[tr], key[tr], label[tr], np.ones(tr.sum()), CPU)
    held = setrank.build_lists(list_id[~tr] - 32, formula[~tr], key[~tr], label[~tr], np.ones((~tr).sum()), CPU)
    net = replace(setrank.Net(), epochs=40, d=32, batch=4, lr=3e-3, dropout=0.0)
    idx = torch.from_numpy(np.flatnonzero(~tr))
    s, _ = setrank.train_fold(net, u, train, u[idx], held, [1, 40], progress=lambda m: None, compile=False)
    assert s.shape == (2, 16, setrank.LIST) and np.isnan(s[:, :, 40:]).all()
    truth = held.pos.numpy()
    top = np.nanargmax(s[-1], axis=1)
    # chance is 1/40; the planted truths sit in the top 2.5% of feature 0's CDF, inside its top PLE bin with the
    # highest rivals, so a held list or two goes to a rival (14-16 of 16 over seeds and thread counts)
    assert truth[np.arange(16), top].mean() >= 0.8


def test_weight_decay_is_on_the_linear_weights_only():
    model = setrank.SetRanker(5, replace(setrank.Net(), layers=2, d=32))
    decay, rest = setrank.decay_groups(model, 0.05)
    names = {id(p): n for n, p in model.named_parameters()}
    got = sorted(names[id(p)] for p in decay["params"])
    assert got == sorted(n for n, m in model.named_modules() for n in [f"{n}.weight"] if isinstance(m, torch.nn.Linear))
    assert any(n.startswith("blocks.1.ff") for n in got)  # the transformer's weights decay too
    assert {"w", "b", "missing", "blocks.0.pair"} <= {names[id(p)] for p in rest["params"]}
    assert len(decay["params"]) + len(rest["params"]) == len(names)


def test_scores_leave_the_model_in_fp32_under_autocast():
    list_id, formula, key, label, x = fixture(lists=2, size=30)
    enc = setrank.Encoder(torch.from_numpy(x), 64)
    u = setrank.encode_rows(enc, x, CPU)
    li = setrank.build_lists(list_id, formula, key, label, np.ones(len(x)), CPU)
    model = setrank.SetRanker(x.shape[1], replace(setrank.Net(), d=32)).eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        s = model(setrank.gather(u, li), li.formula, li.key)
    assert s.dtype == torch.float32
    finite = s[torch.isfinite(s)]
    assert len(finite.unique()) == len(finite)  # no bf16 rounding ties


def test_key_rr_counts_rival_keys_at_their_best_drawing():
    s = torch.tensor([[2.0, 0.5, 1.0, 1.0, -1.0, float("-inf")]])
    key = torch.tensor([[0, 0, 1, 2, 3, -1]])
    pos = torch.tensor([[False, False, True, False, False, False]])
    assert torch.allclose(setrank.key_rr(s, key, pos), torch.tensor([1 / 3]))  # key 0 ahead, key 2 tied
    pos2 = torch.tensor([[True, False, False, False, False, False]])
    assert torch.allclose(setrank.key_rr(s, key, pos2), torch.tensor([1.0]))


def test_augmentation_keeps_truths_and_shapes_and_is_off_by_default():
    torch.manual_seed(0)
    list_id, formula, key, label, x = fixture(lists=64, size=40)
    enc = setrank.Encoder(torch.from_numpy(x), 64)
    u = setrank.gather(setrank.encode_rows(enc, x, CPU), li := setrank.build_lists(list_id, formula, key, label,
                                                                                    np.ones(len(x)), CPU))
    same = setrank.augment(u, li.formula, li.key, li.pos, 0.0, 1.0)
    assert same[0] is u and same[1] is li.formula and same[2] is li.key
    ua, fa, ka = setrank.augment(u, li.formula, li.key, li.pos, 0.25, 0.5)
    assert ua.shape == u.shape and fa.shape == li.formula.shape
    real = li.formula >= 0
    assert (fa[li.pos] >= 0).all() and (ka[li.pos] >= 0).all()  # true drawings stay
    assert ((fa < 0) == (ka < 0)).all() and not (fa[~real] >= 0).any()  # dropped slots are padding to both
    kept = (fa >= 0)[real & ~li.pos].float().mean()
    assert 0.65 < kept < 0.85  # E[keep] = .75
    dropped = torch.isnan(ua[:, :40].float()).all(1, keepdim=True)  # (lists, 1, features): missing on every row
    assert torch.equal(torch.nan_to_num(torch.where(dropped, torch.nan, u[:, :40])), torch.nan_to_num(ua[:, :40]))
    assert 0.15 < dropped.float().mean() < 0.35
    # the model scores dropped slots -inf and the loss ignores them
    model = setrank.SetRanker(x.shape[1], replace(setrank.Net(), d=32)).eval()
    with torch.no_grad():
        s = model(ua, fa, ka)
    assert torch.isinf(s[fa < 0]).all() and torch.isfinite(setrank.key_softmax_loss(s, ka, li.pos, li.weight))
