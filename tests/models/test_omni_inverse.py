"""J, the inverse channel (`casmi.omni.inverse`), in `OmniModel` on the toy kgroups' units."""

from __future__ import annotations

import torch

from casmi.omni.contracts import units
from casmi.omni.model import OmniConfig, OmniLoss, OmniModel, OmniRead
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)
from test_omni_data import kg  # noqa: F401  (module fixture)
from test_omni_readout import omni, perturb, units_case  # noqa: F401


def test_zero_init_leaves_the_model_without_j_and_trains_its_output(units_case):  # noqa: F811
    names, shape, v = units_case
    plain, inv = omni(names), omni(names, inverse=True)
    # J's draws are forked (`_fresh`): every other part starts as without it.
    for (n, p), (m, q) in zip(plain.named_parameters(), [x for x in inv.named_parameters()
                                                         if not x[0].startswith("inverse.")], strict=True):
        assert n == m and torch.equal(p, q)
    a, b = plain.forward_parts(v, shape, 16), inv.forward_parts(v, shape, 16)
    torch.testing.assert_close(a.readout, b.readout)
    res = OmniLoss(inv, shape, 16)._forward_tensor(v)
    (res["ce"] + res["qce"]).backward()
    assert inv.inverse.out.weight.grad.abs().sum() > 0


def test_j_is_a_cell_term_of_its_member_query_and_column_molecule(units_case):  # noqa: F811
    names, shape, v = units_case
    net = omni(names, inverse=True, readout=False)
    perturb(net)
    out = net.forward_parts(v, shape, 16)
    u = units(v, shape)
    live = u.live.reshape(-1)
    assert torch.isfinite(out.readout).all() and (out.readout[~live] == 0).all() and (out.readout[live] != 0).all()
    # Brute force: per live cell, J of that member's query embedding and that column's molecule state.
    q = net.query(v, shape, {k: t for k, t in __import__("casmi.omni.contracts", fromlist=["x"]).spectrum_index(
        v, shape).items()})
    uq = net.inverse.embed_queries(q)
    m = net.inverse.mol(out.s.glob.float())
    U, K, C = shape.units, shape.members, shape.cands
    ref = torch.zeros(U, K, C)
    for a in range(U):
        for i in range(K):
            for c in range(C):
                if u.live[a, i, c]:
                    x = uq[u.query[a, i]] * m[u.mol[a, c]]
                    ref[a, i, c] = net.inverse.out(torch.nn.functional.gelu(net.inverse.hidden(x)))[0]
    torch.testing.assert_close(out.readout, ref.reshape(-1), rtol=1e-5, atol=1e-6)
    with torch.no_grad():
        read = OmniRead(net, shape, 16)._forward_tensor(v)
    torch.testing.assert_close(read["readout"], out.readout.detach())


def test_s_gets_js_gradient_only_with_inverse_grad(units_case):  # noqa: F811
    names, shape, v = units_case
    for grad in (False, True):
        net = omni(names, inverse=True, readout=False, inverse_grad=grad)
        perturb(net)
        out = net.forward_parts(v, shape, 16)
        g = torch.autograd.grad(out.readout.sum(), out.s.glob, allow_unused=True)[0]
        assert (g is not None and g.abs().sum() > 0) == grad


def test_q_outputs_do_not_depend_on_j(units_case):  # noqa: F811
    names, shape, v = units_case
    a, b = omni(names), omni(names, inverse=True)
    from casmi.omni.contracts import spectrum_index
    idx = spectrum_index(v, shape)
    qa, qb = a.query(v, shape, idx), b.query(v, shape, idx)
    for x, y in zip(qa, qb, strict=True):
        if x is not None:
            torch.testing.assert_close(x, y)


def test_param_set_and_config_contract():
    from test_omni import KIN
    names = ("[M+H]+", "[M-H]-")
    net = OmniModel(OmniConfig(KIN, emission="kinetics", adducts=names, query=True, readout=True, inverse=True))
    sets = net.param_sets()
    assert set(sets["inverse"].losses) == {"units"}
    assert {id(p) for p in sets["inverse"].params} == {id(p) for p in net.inverse.parameters()}
    ids = [id(p) for s in sets.values() for p in s.params]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in net.parameters()}
    try:
        OmniConfig(KIN, emission="kinetics", adducts=names, inverse=True)
    except ValueError:
        pass
    else:
        raise AssertionError("J without Q must be refused")


def test_j_runs_in_fp32_under_the_steps_bf16_autocast(units_case):  # noqa: F811
    names, shape, v = units_case
    net = omni(names, inverse=True)
    perturb(net)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        j = net.inverse(net.forward_parts(v, shape, 16).s.glob, net.query(v, shape, __import__(
            "casmi.omni.contracts", fromlist=["x"]).spectrum_index(v, shape)), units(v, shape))
        res = OmniLoss(net, shape, 16)._forward_tensor(v)
    assert j.dtype == torch.float32 and torch.isfinite(j).all()
    (res["ce"] + res["qce"]).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.inverse.parameters() if p.grad is not None)
    assert net.inverse.out.weight.grad.abs().sum() > 0
