"""Candidate-local alternative cleavage assignments and the alignment intervention."""

from contextlib import closing
from dataclasses import replace
from itertools import permutations

import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33 import joint_forward_pairformer as joint
from casmi.v33.async_pack import prepack_joint_batch_host
from casmi.v33.cleavage import (
    MAX_ATOMS,
    CleavageExchange,
    CleavageInput,
    CleavageQueries,
    oriented_cut_codes,
    site_messages,
)
from casmi.v33.frozen_grid import FrozenGrid
from scripts.v33.train_joint_v33 import _load_joint_start

SITE_WIDTH = 4 * MAX_ATOMS


def _cut(retained, lost, bond=0, *, reverse=False):
    profile = torch.zeros(SITE_WIDTH)
    profile[retained] = profile[MAX_ATOMS + lost] = 1
    profile[(2 + int(reverse)) * MAX_ATOMS + bond] = 1
    return profile


def test_conditioned_endpoints_match_enumerated_paths_and_gradients():
    # Bond token offsets differ per molecule. Exercise the high mask's sign
    # bit, reversed orientation, two cuts, no cuts, and an unsupported lane.
    codes = oriented_cut_codes({
        "bond_tok": torch.tensor([[9, 10], [74, 11], [327, 202]]),
        "bond_u": torch.tensor([0, 65, 127]),
        "frag_lo": torch.tensor([1, 2, 7, 0]),
        "frag_hi": torch.tensor([2, 0, 0, -(1 << 63)]),
        "frag_cut_bonds": torch.tensor([[0, 1, -1], [0, -1, -1], [-1, -1, -1], [2, -1, -1]]),
    })
    logits = torch.tensor([[0.4, 1.1], [2, -1], [-0.1, 0.9], [0.3, 0.0], [-torch.inf, -torch.inf]], requires_grad=True)
    edges = torch.tensor([[0.6, -1.0], [1.2, 0.03]], requires_grad=True)
    q = edges.softmax(-1)
    query = CleavageQueries(
        codes, torch.tensor([0, 0, 1, 1, 2, 3]),
        torch.cat((q.flatten(), torch.ones(2))), torch.zeros(4, SITE_WIDTH),
    )
    # Unsorted CSR, same (row=0, channel=0) contributes to two observations.
    rows = torch.tensor([0, 1, 0, 0, 2])
    joint._compute_channel_conditioned_row_col_states(
        torch.tensor([0, 3, 0, 1, 4, 6]), logits,
        *joint._build_row_pair_csr(rows, n_rows=4),
        torch.tensor([0, 3, 1, 2, 0]), None, torch.zeros(5), n_items=2, d_fp=0, cleavage=query,
    )
    multi = (_cut(0, 1) + _cut(65, 2, 1)) / 2
    mix = logits[[0, 2, 3]].T.softmax(-1) @ torch.stack((multi, _cut(1, 0, reverse=True), torch.zeros_like(multi)))
    expected = torch.stack((
        q[0, 0] * mix[0] + q[0, 1] * _cut(127, 2),
        q[1] @ mix,
        torch.zeros_like(multi),
        torch.zeros_like(multi),
    ))
    torch.testing.assert_close(query.out, expected)
    weight = torch.arange(SITE_WIDTH).float().sqrt()
    actual_grad = torch.autograd.grad((query.out.square() * weight).sum(), (logits, edges), retain_graph=True)
    dense_grad = torch.autograd.grad((expected.square() * weight).sum(), (logits, edges))
    for actual, reference in zip(actual_grad, dense_grad, strict=True):
        assert reference.abs().sum() > 0
        torch.testing.assert_close(actual, reference)


def _dense_messages(sites, source):
    n, p, _ = sites.shape
    sides = sites.reshape(n, p, 4, -1)
    overlap = torch.einsum("npia,nqja->npqij", sides, sides)
    overlap = overlap.masked_fill(torch.eye(p, dtype=torch.bool)[None, :, :, None, None], 0)
    pairs = torch.einsum("npqij,nqd->npijd", overlap, source)
    aa, ad, dd = pairs[:, :, 0, 0], pairs[:, :, 0, 1], pairs[:, :, 1, 1]
    same = pairs[:, :, 2, 2] + pairs[:, :, 3, 3]
    reverse = pairs[:, :, 2, 3] + pairs[:, :, 3, 2]
    return torch.stack((aa, ad, pairs[:, :, 1, 0], dd, same, reverse), dim=2)


def test_factored_exchange_matches_enumerated_pairs_and_gradients():
    gen = torch.Generator().manual_seed(42)
    sites = torch.rand((3, 6, 4 * 13), generator=gen, requires_grad=True)
    source = torch.randn((3, 6, 9), generator=gen, requires_grad=True)
    inputs = (sites, source)
    actual, _ = site_messages(*inputs)
    expected = _dense_messages(*inputs)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
    ga = torch.autograd.grad(actual.square().mean(), inputs)
    gb = torch.autograd.grad(expected.square().mean(), inputs)
    for a, b in zip(ga, gb, strict=True):
        torch.testing.assert_close(a, b)


def test_independent_control_is_the_exact_permutation_mean():
    def second(i, j, k):
        def directed(a, b):
            # All three edges of a triangle, indexed by their missing vertex.
            return _cut(a, b, 3 - a - b, reverse=a > b)

        return 0.8 * directed(j, i) + 0.2 * directed(i, k)

    sites = torch.stack((0.5 * _cut(0, 1, 2), second(0, 1, 2)))[None]
    source = torch.tensor([[[1.0, 0.0], [0.0, -0.2]]])
    null, marginal = site_messages(sites, source, torch.tensor([3]))
    # Fix the first ion's numbering. The second ion's relative permutation
    # is uniform even if the first ion is independently permuted.
    outcomes = []
    for perm in permutations(range(3)):
        changed = sites.clone()
        changed[:, 1] = second(*perm)
        outcomes.append(_dense_messages(changed, source))
        torch.testing.assert_close(site_messages(changed, source)[1], marginal)
    torch.testing.assert_close(null, torch.stack(outcomes).mean(0))


def test_equal_marginals_different_weak_ion_support_and_orientation():
    # Only cross-ion alignment differs. Identical one-ion information and
    # identical judge parameters must suffice to discriminate the three cases.
    sites = torch.stack([torch.stack((_cut(0, 1), second)) for second in (
        _cut(0, 1), _cut(1, 0, reverse=True), _cut(2, 3, 1),
    )])[None]
    torch.manual_seed(41)
    layer = CleavageExchange(8)
    h = torch.zeros(1, 3, 2, 8)
    valid = torch.ones(1, 3, 2, dtype=torch.bool)
    absent = torch.tensor([[False, True]])
    explained = torch.full((1, 3, 2), 0.7)
    occupancy = torch.full_like(explained, 0.004, requires_grad=True)
    args = (valid, absent, explained, occupancy)
    aligned = layer(h, CleavageInput(sites), *args)
    independent = layer(h, CleavageInput(sites, torch.full((1, 3), 4)), *args)
    torch.testing.assert_close(independent, independent[:, :1].expand_as(independent), atol=0, rtol=0)
    assert torch.pdist(aligned[0, :, 0]).min() > 0
    grad = torch.autograd.grad(aligned[:, :, 0].square().sum(), occupancy)[0]
    assert grad[0, :2, 1].abs().min() > 0
    assert grad[0, 2].abs().sum() == grad[..., 0].abs().sum() == 0
    # Relabel all atoms consistently. Masking the other ion removes the link.
    permuted = sites.view(1, 3, 2, 4, -1).flip(-1)[..., [0, 1, 3, 2], :].flatten(3)
    torch.testing.assert_close(aligned, layer(h, CleavageInput(permuted), *args))
    valid[..., 1] = False
    masked = layer(h, CleavageInput(sites), *args)
    torch.testing.assert_close(masked, masked[:, :1].expand_as(masked))
    assert masked[..., 1, :].abs().sum() == 0


def test_bond_coupling_distinguishes_identical_atom_marginals():
    # Two ions each support two alternatives on a four-cycle. Marginalizing
    # the endpoints loses which retained atom goes with which lost atom.
    ll_rr = (_cut(0, 2, 0) + _cut(1, 3, 1)) / 2
    lr_rl = (_cut(0, 3, 2) + _cut(1, 2, 3)) / 2
    sites = torch.stack((torch.stack((ll_rr, ll_rr)), torch.stack((ll_rr, lr_rl))))
    source = torch.ones((2, 2, 1))
    aligned, moments = site_messages(sites, source)
    null, _ = site_messages(sites, source, torch.tensor([4, 4]))
    torch.testing.assert_close(moments[0], moments[1])
    torch.testing.assert_close(null[0], null[1])
    torch.testing.assert_close(aligned[0, :, :4], aligned[1, :, :4])
    assert aligned[0, 0, 4] == 0.5 and aligned[1, 0, 4] == 0


def _joint(world, mode, *, frozen=False):
    base = _make_joint_model(len(world["adducts"]), freeze_forward=frozen)
    cfg = replace(base.joint_cfg, cleavage_mode=mode, absent_min_p_pred=0.001)
    model = joint.JointForwardPairformerV33(base.forward_model, base.pairformer.cfg, cfg)
    missing = model.load_state_dict(base.state_dict(), strict=False)
    assert not missing.unexpected_keys
    assert all(k.startswith("pairformer.cleavage.") for k in missing.missing_keys)
    return model


def test_joint_physics_gradient_and_no_leakage(toy_world):
    ms, sp = toy_world["ms"], toy_world["packed"]
    bag = toy_world["bags"][0]
    model = _joint(toy_world, "aligned")
    off = _joint(toy_world, "off")
    null = _joint(toy_world, "independent")
    null.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        baseline = off([bag], ms, sp, return_debug=True)
        control = null([bag], ms, sp, return_debug=True)
        flipped = replace(bag, target=2, ctx_feat=bag.ctx_feat * -10)
        no_truth = model([flipped], ms, sp, return_debug=True)
    out = model([bag], ms, sp, return_debug=True)
    sites = out["cleavage"]
    assert "cleavage" not in baseline
    for key in ("ll_fwd", "ll_obs", "frag_post", "peak_ll", "p_pred", "attrib"):
        torch.testing.assert_close(out[key], baseline[key], atol=0, rtol=0)
    torch.testing.assert_close(sites, control["cleavage"], atol=0, rtol=0)
    torch.testing.assert_close(out["ll_phys"], no_truth["ll_phys"], atol=0, rtol=0)
    assert not torch.equal(out["ll_phys"], control["ll_phys"])
    mass = sites.view(*sites.shape[:-1], 4, -1).sum(-1)
    torch.testing.assert_close(mass[..., 0], mass[..., 1])
    torch.testing.assert_close(mass[..., 0], mass[..., 2] + mass[..., 3])
    assert mass.min() >= 0 and mass.max() < 1.00001
    assert mass[:, :, out["peak_is_absent"][0]].sum() > 0
    assert mass[:, :, ~out["peak_is_absent"][0]].sum() > 0
    # Isolate the new route all the way back to Forward's channel logits.
    loss = torch.nn.functional.cross_entropy(out["ll_phys"], out["target"])
    grad = torch.autograd.grad(loss, sites, retain_graph=True)[0]
    assert grad.abs().sum() > 0
    params = tuple(p for p in model.forward_model.parameters() if p.requires_grad)
    grads = torch.autograd.grad(sites, params, grad, allow_unused=True)
    assert sum(g.abs().sum() for g in grads if g is not None) > 0


@pytest.mark.parametrize("mode", ["aligned", "independent"])
def test_frozen_replay_and_hybrid_learn_the_same_exchange(toy_world, tmp_path, mode):
    ms, sp = toy_world["ms"], toy_world["packed"]
    args = (toy_world["bags"][:1], ms, sp)
    live = _joint(toy_world, mode)
    frozen = _joint(toy_world, mode, frozen=True)
    frozen.load_state_dict(live.state_dict(), strict=True)
    packed = prepack_joint_batch_host(*args, frozen.joint_cfg, frozen.pairformer.cfg, training=True, batch_seed=1)
    with closing(FrozenGrid(frozen, ms, sp, tmp_path)) as cache:
        frozen.frozen_grid = cache
        reference = None
        for model, k in ((live, 3), (live, 6), (frozen, 0), (frozen, 0)):
            out = model(*args, prepacked_all=packed if model is frozen else None, k_grad_override=k, return_debug=True)
            params = tuple(model.pairformer.cleavage.parameters())
            loss = torch.nn.functional.cross_entropy(out["ll_phys"], out["target"])
            grads = torch.autograd.grad(loss, params)
            assert all(g.abs().sum() > 0 for g in grads)
            values = [out["ll_phys"], out["cleavage"], *grads]
            if reference is None:
                reference = [x.detach() for x in values]
            else:
                for actual, expected in zip(values, reference, strict=True):
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert cache.hits == 1
        assert cache.written < cache.raw
    # Cutting across both scans can reorder floating point reductions.
    frozen.eval()
    frozen.joint_cfg = replace(frozen.joint_cfg, eval_max_pairs=1)
    chunked = frozen(*args, return_debug=True)
    for name, expected in zip(("ll_phys", "cleavage"), reference[:2], strict=True):
        torch.testing.assert_close(chunked[name], expected, atol=1e-6, rtol=1e-6)


def test_checkpointed_bf16_parity_and_optimizer_membership(toy_world):
    model = _joint(toy_world, "aligned")
    model.forward_model.cfg.checkpoint_energies = True
    model.forward_model.cfg.checkpoint_cascade = True
    report = joint.audit_k_grad_numerics_parity(
        model, toy_world["bags"][:2], toy_world["ms"], toy_world["packed"], amp_bf16=True,
    )
    assert report["bf16_tested"] and report["passed"]
    assert report["per_key_diff"]["absent_cleavage"] == report["per_key_diff"]["obs_cleavage"] == 0
    optim = joint.build_joint_v33_optimizers(model, compile_muon=False)
    registered = [id(p) for opt in optim.optimizers for group in opt.param_groups for p in group["params"]]
    assert all(registered.count(id(p)) == 1 for p in model.pairformer.cleavage.parameters())


def test_strict_plain_warm_start_preserves_scores_and_opens_residual(toy_world):
    args = (toy_world["bags"][:1], toy_world["ms"], toy_world["packed"])
    off = _joint(toy_world, "off")
    ckpt = {"joint_cfg": {}, "ema_model_state_dict": off.state_dict()}
    with torch.no_grad():
        baseline = off(*args)
    for mode in ("independent", "aligned"):
        model = _joint(toy_world, mode)
        _load_joint_start(model, ckpt)
        out = model(*args)
        torch.testing.assert_close(out["ll_total"], baseline["ll_total"], atol=0, rtol=0)
        loss = torch.nn.functional.cross_entropy(out["ll_phys"], out["target"])
        grad = torch.autograd.grad(loss, model.pairformer.cleavage.update[-1].weight)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    with pytest.raises(RuntimeError, match="pairformer.cleavage"):
        _load_joint_start(model, {**ckpt, "joint_cfg": {"cleavage_mode": "aligned"}})
    del ckpt["ema_model_state_dict"]["pairformer.head_out.weight"]
    with pytest.raises(RuntimeError, match="pairformer.head_out.weight"):
        _load_joint_start(model, ckpt)
