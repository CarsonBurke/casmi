import numpy as np
import pytest

from casmi.forward.data import I_C, I_H, I_O
from scripts.v33.ion_direction_paths import LOCAL, TOTAL, WIDTH, _block, _boundaries, _links, columns
from scripts.v33.ion_teacher_features import EVIDENCE, _match, _paths


def test_witness_excludes_self_and_uses_both_orientations():
    p = np.zeros((2, 3, 4), np.float32)
    p[0, 0, 0] = 1
    p[0, 1, 1] = 1
    p[1, 0, 0] = 3
    p[1, 0, 1] = 1
    w = np.array([0.8, 0.2], np.float32)
    out = np.zeros((2, TOTAL), np.float32)
    _links.py_func(p, w, out)
    np.testing.assert_allclose(np.expm1(out[0, LOCAL : LOCAL + 2]) / 48, [0.15, 0.05], atol=1e-6)
    np.testing.assert_allclose(out[0, LOCAL + 2 : LOCAL + 6], 0, atol=1e-6)
    # Tensor views for refitting drop every witness to or from a censored depth.
    keep = columns((0, 2))
    assert all(t not in keep for t in list(range(WIDTH, 2 * WIDTH)) + [LOCAL + 2, LOCAL + 6])


def test_direction_follows_fragments_in_high_mask():
    atoms = np.zeros((69, 9), np.int8)
    atoms[:, 0] = I_C
    atoms[68, 0] = I_O
    ends = np.array([[68, 0]])
    directed, features = _boundaries.py_func(
        atoms,
        ends,
        np.array([[1, 0, 0]]),
        np.array([1, 1]),
        np.array([[0], [0]]),
        np.array([0, 1], np.uint64),
        np.array([16, 0], np.uint64),
    )
    assert directed[:, 0].tolist() == [0, 1]
    assert features[:, 1].tolist() == [1, 0]
    assert features[:, 3].tolist() == [0, 1]


@pytest.mark.slow(reason="Compiles the Numba physical join and link accumulation on first use")
def test_path_counts_and_orientations_match_original_physics():
    atoms = np.zeros((3, 9), np.int8)
    atoms[:, 0] = [I_C, I_O, I_C]
    edges = np.array([[0, 1], [1, 2]], np.int16)
    types = np.array([[1, 0, 0], [1, 0, 0]], np.int8)
    fm = np.zeros((2, 16), np.int16)
    fm[:, [I_C, I_H, I_O]] = [[1, 3, 0], [0, 0, 1]]
    mass = np.array([15.023, 15.995])
    cuts = np.array([1, 2, 1], np.int8)
    idx = np.array([[0, -1, -1], [0, 1, -1], [1, -1, -1]], np.int16)
    group = np.array([0, 1, 0], np.int32)
    lo = np.array([1, 2, 4], np.uint64)
    data = (
        np.array([0, 3, 3]),
        np.array([0, 2, 2]),
        np.array([0, 2, 2]),
        np.array([0, 3, 3]),
        atoms,
        edges,
        types,
        cuts,
        idx,
        group,
        mass,
        fm,
        lo,
        lo * 0,
    )
    mz = np.array([14.014, 15.022, 16.030, 17.002, 17.039, 18.010])
    obs = (
        np.array([0, len(mz), len(mz)]),
        mz,
        np.full(len(mz), 1 / len(mz), np.float32),
        np.array([1, 1]),
        np.full(2, np.nan),
        np.zeros(2, np.int64),
    )
    out = np.zeros((len(mz), 2, TOTAL), np.float32)
    _block(np.arange(2), np.arange(2), data, obs, out)
    profile = _paths.py_func(2, atoms, edges, types, cuts, idx, group)
    ref = np.zeros((len(mz), len(EVIDENCE)), np.float32)
    _match.py_func(mz, 1, np.nan, 0, mass, fm, np.argsort(mass), profile, ref)
    np.testing.assert_allclose(out[:, 0, :LOCAL:WIDTH], ref[:, 6:9], atol=1e-6)
    assert (out[:, 0, LOCAL:] > 0).any()
    assert not out[:, 1].any()


def test_exclusive_fit_never_sees_other_queries_and_swap_negates():
    import torch

    from scripts.v33.ion_direction import Direction, exclusive_weights
    from scripts.v33.ion_teacher_features import CONTEXT

    idx, w = exclusive_weights(np.array([0, 2, 0, 1, 2, 1, 0]), np.array([3, 2, 2]), np.arange(7) >= 5)
    np.testing.assert_array_equal(idx, [0, 2, 3])
    np.testing.assert_array_equal(w.numpy(), [0.5, 0, 0.5, 1, 0, 0, 0])
    obs = torch.randn(12, len(CONTEXT))
    x = torch.randn(12, 2, TOTAL)
    model = Direction(TOTAL)
    torch.testing.assert_close(model(x, obs), -model(x.flip(1), obs))


def test_only_exclusive_ions_affect_local_judge_and_pairs_stay_together():
    from scripts.v33.ion_direction_read import group_result, measure

    labels = np.array([0, 2, 1, 0, 1])
    margins = np.array([2.0, -1.0, 0.0, 2.0])
    weights = np.array([0.8, 0.2, 1.0, 1.0, 1.0])
    signed = np.array([1.0, 99.0, -1.0, 1.0, -1.0])
    lengths = np.array([2, 1, 1, 1])
    row = measure(signed, margins, lengths, labels, weights)
    rows = {k: row for k in ("counts", "teacher", "pool", "local", "paths")}
    report = group_result(rows, np.array(["a", "b"]), np.array([True, True]))
    assert report["teacher"]["single"] == 0.625
    assert report["teacher"]["direction"] == 1.0
    assert report["teacher"]["nll"] == pytest.approx(np.logaddexp(0.0, -1.0))
    assert report["paths"]["minus_teacher"]["nll"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("arm", ["continue", "neutral", "query"])
def test_followup_symmetry_and_neutrality(arm):
    import torch

    from scripts.v33.ion_direction_fit import objective_loss

    labels = torch.tensor([0, 2, 1, 2, 2])
    logits = torch.tensor([1.0, 0.1, -0.5, 0.2, -0.5], requires_grad=True)
    scan = torch.tensor([0, 0, 1, 1, 1])
    owner_x = torch.tensor([True, False])
    n = torch.tensor([2, 3])
    cost = objective_loss(logits, labels, owner_x, scan, n, arm)
    reverse = objective_loss(-logits, torch.tensor([1, 0, 2])[labels], ~owner_x, scan, n, arm)
    torch.testing.assert_close(cost, reverse)
    cost.backward()
    if arm == "continue":
        assert torch.all(logits.grad[labels == 2] == 0)
    elif arm == "neutral":
        assert torch.all((logits.grad * logits)[labels == 2] > 0)
    else:
        assert logits.grad[1] < 0 and logits.grad[3] > 0


def test_empty_query_is_exactly_neutral():
    import torch

    from scripts.v33.ion_direction_fit import objective_loss

    logits = torch.empty(0, requires_grad=True)
    empty = torch.empty(0, dtype=torch.long)
    loss = objective_loss(logits, empty, torch.tensor([True]), empty, torch.tensor([0]), "query")
    assert loss.item() == pytest.approx(np.log(2))
    loss.backward()
    assert not logits.grad.numel()


def test_single_scan_adapter_no_alternate_input_and_empties(monkeypatch):
    from types import SimpleNamespace

    from scripts.v33 import ion_direction_score as api
    from scripts.v33.ion_direction import Direction
    from scripts.v33.ion_teacher_features import CONTEXT, Observations

    def observe(_, ids):
        assert ids.tolist() == [2, 1, 2]
        return Observations(
            np.array([0, 1, 1, 2]),
            np.array([95.0, 91.0]),
            np.ones(2, np.float32),
            np.zeros((2, len(CONTEXT)), np.float32),
        )

    def evidence(_, rows, sp, ids, obs):
        assert obs.off.tolist() == [0, 1, 1, 1, 1, 2, 2]
        assert ids.tolist() == [2, 2, 1, 1, 2, 2]
        return rows.reshape(-1, 2)[[0, 2], :, None].astype(np.float32)

    monkeypatch.setattr(api, "observations", observe)
    monkeypatch.setattr(api.paths, "pathways", evidence)
    scorer = api.IonDirectionScorer({"local": Direction(1)})
    sp = SimpleNamespace(off=np.array([0, 0, 0, 0]))
    result = scorer.score_pairs(None, [[0, 1], [0, 0], [1, 0]], sp, [2, 1, 2])["local"]
    assert result[1] == 0 and result[0] == pytest.approx(-result[2])
    with pytest.raises(ValueError):
        scorer.score_pairs(None, [[0, 1]], sp, [-1])
