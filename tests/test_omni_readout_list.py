"""`casmi.omni.readout`'s list term R_list (`OmniConfig.readout_list`; `data/tmp/omni_20261116/list_r_design.md`):
- `list_stats` equals a brute-force per (list, peak) reference: reach, rel and rank (ties, unexplained elements, dead
  keys, extreme log masses).
- A fresh list term is exactly 0 and leaves R_cell as it was (its parameters drawn in a fork of the RNG); its zero
  output projection is what the first step trains.
- In a step R is R_cell + R_list over the batch's lists; a read returns R_cell and the inputs, and the reader's post
  pass (`list_post`, `ListReads`) gives the same R_list over whole lists, however the list's cells are batched or
  ordered, counting a repeated spectrum once in the statistics and once per repeat in the sum.
- R_list is equivariant under permuting a list's columns and reads only its own list (another unit's evidence moves
  nothing; another column of its own list does).
- `shuffled` permutes each group's evidence over its positions; `ListReads` logs per query the spread of R_list as
  read and shuffled.
- In `OmniModel` on the toy kgroups units: a finite loss whose gradient reaches the list head, and the read path
  plus the post pass equal the step's R."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)
from test_omni_data import kg  # noqa: F401  (module fixture)
from test_omni_readout import (  # noqa: F401
    D_Q,
    D_ROW,
    HEADS,
    D,
    case,
    leaves,
    needs_cuda,
    omni,
    on,
    perturb,
    units_case,
)

from casmi.omni.readout import (
    LIST_PEAK,
    ListHead,
    ListInputs,
    ListReads,
    Readout,
    list_post,
    list_stats,
    shuffled,
)


def brute_stats(key, lm, ex, keys) -> np.ndarray:
    key, lm, ex = key.numpy(), lm.numpy().astype(np.float64), ex.numpy()
    out = np.zeros((len(key), 3))
    for j in range(len(key)):
        if not 0 <= key[j] < keys:
            continue
        seg = (key == key[j])
        n, e = seg.sum(), (seg & ex).sum()
        out[j, 0] = e / n
        if ex[j]:
            others = lm[seg & ex]
            out[j, 1] = lm[j] - others.max()
            out[j, 2] = ((others > lm[j]).sum() + 0.5 * ((others == lm[j]).sum() - 1)) / e
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_list_stats_against_a_brute_force_reference(seed):
    rng = np.random.default_rng(seed)
    M, K = 400, 23
    key = torch.tensor(rng.integers(-1, K + 2, M))  # some dead: -1, K, K + 1
    lm = torch.tensor(np.round(rng.normal(-8, 4, M) * 2) / 2, dtype=torch.float32)  # ties
    lm[:4] = torch.tensor([1e30, -1e30, 0.0, -0.0])  # any finite magnitude; -0.0 ties +0.0
    ex = torch.tensor(rng.random(M) < 0.6)
    got = list_stats(key, lm, ex, K)
    np.testing.assert_allclose(got.numpy(), brute_stats(key, lm, ex, K), rtol=1e-6, atol=1e-6)
    assert got.dtype == torch.float32 and not got.requires_grad


def test_list_stats_resolve_adjacent_floats_at_a_large_key():
    """The sort key is exact at any key: L_p one fp32 step apart rank apart, equal ones tie, at the last of 2**22
    keys (the float64 key * 4096 + L_p it replaces resolved only ~4e-6 there, four fp32 steps at -8)."""
    K = 2**22
    a = torch.tensor(-8.0)
    up = torch.nextafter(a, torch.tensor(0.0))
    key = torch.tensor([K - 1, K - 1, K - 1, K - 1, 0])
    lm = torch.stack([a, up, up, a - 1, a])
    ex = torch.tensor([True, True, True, True, True])
    got = list_stats(key, lm, ex, K)
    np.testing.assert_allclose(got[:, 2].numpy(), [0.5, 0.125, 0.125, 0.75, 0.0])
    np.testing.assert_allclose(got.numpy(), brute_stats(key, lm, ex, K), rtol=1e-6, atol=1e-7)


def list_readout(seed: int = 0, scale: float = 0.3) -> Readout:
    torch.manual_seed(seed)
    r = Readout(D_ROW, D_Q, D, HEADS, lists=True)
    with torch.no_grad():
        for p in r.parameters():
            p.add_(scale * torch.randn_like(p))
    return r


def test_a_fresh_list_term_is_zero_and_leaves_r_cell_unchanged():
    c = case(0)
    torch.manual_seed(5)
    plain = Readout(D_ROW, D_Q, D, HEADS)
    torch.manual_seed(5)
    lists = Readout(D_ROW, D_Q, D, HEADS, lists=True)
    state = lists.state_dict()
    assert all(torch.equal(t, state[k]) for k, t in plain.state_dict().items())
    with torch.no_grad():
        for m in (plain, lists):
            for name, p in m.named_parameters():
                if not name.startswith("lists.") and not name.startswith("out."):
                    p.add_(0.3 * torch.randn_like(p, generator=torch.Generator().manual_seed(len(name))))
    r, li = lists(c.s, c.q, c.e, c.batch, c.v, c.shape, c.u)
    assert li is None
    torch.testing.assert_close(r, plain(c.s, c.q, c.e, c.batch, c.v, c.shape, c.u)[0], rtol=0, atol=0)
    r.sum().backward()
    assert lists.lists.h[-1].weight.grad.abs().sum() > 0
    assert lists.output_layers == (lists.out, lists.lists.h[-1])


def read_keys(c, li: ListInputs) -> tuple[torch.Tensor, torch.Tensor]:
    """A reader's ids for the live inputs: cell, and the list peak as (slot, position in its spectrum)."""
    live = li.cell < c.shape.cells
    slot = torch.tensor(c.inst_slot + [0])[li.inst]
    return live, slot * 1000 + li.pos


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_steps_list_term_equals_the_read_post_pass(seed):
    c = case(seed, drop_cells=(4,))
    r = list_readout(seed)
    with torch.no_grad():
        step, none = r(c.s, c.q, c.e, c.batch, c.v, c.shape, c.u)
        cell_r, li = r(c.s, c.q, c.e, c.batch, c.v, c.shape, c.u, read=True)
    assert none is None and li is not None
    live, key = read_keys(c, li)
    # Every live input is a real peak of a live instance at its own position in its slot's spectrum.
    for j in torch.nonzero(live)[:, 0].tolist():
        x = int(li.inst[j])
        assert c.inst_cell[x] == int(li.cell[j]) and c.slot_peaks[c.inst_slot[x]][int(li.pos[j])] == int(li.key[j])
    ids, rl = list_post(r.lists, li.cell[live], key[live], li.log_mass[live], li.explained[live], li.own[live],
                        li.w[live])
    want = cell_r.clone()
    want[ids] += rl
    alive = c.u.live.reshape(-1)
    torch.testing.assert_close(step, torch.where(alive, want, 0.0), rtol=1e-5, atol=1e-6)
    assert (step - cell_r).abs()[alive].sum() > 0  # the list term is there


def test_the_list_term_is_equivariant_under_permuting_a_lists_columns():
    c = case(1)
    r = list_readout(1)
    perm = [2, 0, 1]  # unit 0's three live columns
    K, C = 2, 3
    moved = [((x // C) * C + perm[x % C]) if x < K * C else x for x in c.v["i_cell"].tolist()]
    v = dict(c.v, i_cell=torch.tensor(moved, dtype=torch.int32))
    with torch.no_grad():
        before = c.run(r)
        after = c.run(r, v=v)
    for cell in range(c.shape.cells):
        to = (cell // C) * C + perm[cell % C] if cell < K * C else cell
        torch.testing.assert_close(after[to], before[cell], rtol=1e-5, atol=1e-6)


def synthetic(seed: int, cells: int = 9, peaks: int = 7):
    """Two lists (queries 0 and 1, one spectrum each) of `cells` cells over `peaks` peaks: per (cell, peak) a log
    mass, explained or not; random own terms and weights."""
    rng = np.random.default_rng(seed)
    cell = np.repeat(np.arange(2 * cells), peaks)
    query = cell // cells
    pos = np.tile(np.arange(peaks), 2 * cells)
    f = lambda x: torch.tensor(x, dtype=torch.float32)  # noqa: E731
    return {"cell": torch.tensor(cell), "query": torch.tensor(query), "spectrum": torch.tensor(query + 100),
            "pos": torch.tensor(pos), "log_mass": f(rng.normal(-6, 3, len(cell))),
            "explained": torch.tensor(rng.random(len(cell)) < 0.6),
            "own": f(rng.normal(size=(len(cell), LIST_PEAK))), "w": f(rng.uniform(0.1, 1, len(cell)))}


def head(seed: int = 0) -> ListHead:
    torch.manual_seed(seed)
    h = ListHead(D_Q)
    with torch.no_grad():
        for p in h.parameters():
            p.add_(0.5 * torch.randn_like(p))
    return h


def post(h: ListHead, x: dict) -> dict[int, float]:
    _, key = torch.unique(torch.stack([x["query"], x["spectrum"], x["pos"]], -1), dim=0, return_inverse=True)
    ids, r = list_post(h, x["cell"], key, x["log_mass"], x["explained"], x["own"], x["w"])
    return dict(zip(ids.tolist(), r.tolist(), strict=True))


def test_the_post_pass_reads_each_list_alone():
    h, x = head(), synthetic(0)
    base = post(h, x)
    other = {k: t.clone() for k, t in x.items()}
    j = int(torch.nonzero((x["query"] == 1) & x["explained"])[0])
    other["log_mass"][j] += 5.0  # a cell of list 1
    moved = post(h, other)
    assert all(moved[c] == base[c] for c in range(9))  # list 0 untouched
    assert any(moved[c] != base[c] for c in range(9, 18) if c != int(x["cell"][j]))  # its list's other cells move


@pytest.mark.parametrize("chunks", [1, 2, 5])
def test_list_reads_are_batching_and_order_invariant(chunks):
    h, x = head(1), synthetic(1)
    want = post(h, x)
    rng = np.random.default_rng(chunks)
    order = torch.tensor(np.argsort(x["query"].numpy() * 10 + rng.random(len(x["query"])), kind="stable"))
    lr = ListReads(h)
    for part in np.array_split(order.numpy(), chunks):
        part = torch.tensor(part)
        q = int(x["query"][part].min())  # this chunk's first query; every one before it is complete
        lr.add(q, q, **{k: t[part] for k, t in x.items()})
    ids, r, diag = lr.result()
    # fp32 sums in another order: equal to rounding
    assert dict(zip(ids.tolist(), r.tolist(), strict=True)) == pytest.approx(want, rel=1e-5, abs=1e-6)
    assert diag.shape == (2, 4) and diag[:, 0].tolist() == [0, 1] and diag[:, 1].tolist() == [9, 9]
    assert (diag[:, 2:] >= 0).all() and torch.isfinite(diag).all()


def test_a_repeated_spectrum_counts_once_in_the_statistics_and_per_repeat_in_the_sum():
    h, x = head(2), synthetic(2)
    base = post(h, x)
    rep = x["cell"] == 3  # cell 3's spectrum listed twice (a donor read's repeat)
    twice = {k: torch.cat([t, t[rep]]) for k, t in x.items()}
    got = post(h, twice)
    assert all(got[c] == pytest.approx(base[c], rel=1e-6, abs=1e-7) for c in base if c != 3)
    assert got[3] == pytest.approx(2 * base[3], rel=1e-5)



def test_the_shuffled_read_moves_a_repeats_copies_together(monkeypatch):
    """`ListReads`' shuffled read draws per distinct (cell, list peak): a repeated spectrum's copies carry the same
    shuffled evidence, as `list_post` takes them for one element."""
    from casmi.omni import readout

    h, x = head(2), synthetic(2)
    rep = x["cell"] == 3
    twice = {k: torch.cat([t, t[rep]]) for k, t in x.items()}
    seen = []
    post_ = readout.list_post
    monkeypatch.setattr(readout, "list_post", lambda *a: seen.append(a) or post_(*a))
    lr = ListReads(h)
    lr.add(0, 2, **twice)
    lr.result()
    cell, key, lm, ex = seen[1][:4]  # the shuffled call
    n = len(x["cell"])
    copy = torch.nonzero(rep)[:, 0]
    assert torch.equal(key[n:], key[copy]) and torch.equal(lm[n:], lm[copy]) and torch.equal(ex[n:], ex[copy])
    assert not torch.equal(lm[copy], x["log_mass"][copy])  # shuffled


def test_a_training_unit_listing_a_spectrum_twice_is_refused(packed, kg):  # noqa: F811
    """R's list term counts each (cell, peak) of a step once, so the training collator refuses a cell that lists one
    of its spectra twice (`list_stats` takes the step's elements as distinct)."""
    import dataclasses

    from test_e2s_ktrain import holding_shape

    from casmi.e2s.ktrain import CostTables
    from casmi.omni.contracts import OmniShape
    from casmi.omni.data import OmniCollator, UnitConfig, unit_epoch, unit_instances

    _, store, ps, g, lists, _ = kg
    us, _ = unit_epoch(g, lists, CostTables(store, ps, None),
                       UnitConfig(members=3, cands=8, spectra_per_mol=2, delete_share=0.0), 0)
    us = us.slice(0, 1)
    r_mol, r_spec, *_ = unit_instances(us, lists)
    a = lambda *x: np.array(x, np.int64)  # noqa: E731
    nll = (a(0), a(0, 2), a(0, 1))
    rs = holding_shape(store, ps, np.r_[np.repeat(nll[0], np.diff(nll[1])), r_mol], np.r_[nll[2], r_spec])
    shape = OmniShape(**dataclasses.asdict(rs) | {"units": 1, "members": 3, "cands": 8})
    OmniCollator(store, ps, shape, g, lists)(nll, us)  # as drawn: accepted
    spec = us.spec.copy()
    spec[us.spec_off[0] + 1] = spec[us.spec_off[0]]  # member 0's second spectrum is its first again
    with pytest.raises(ValueError, match="lists a spectrum twice"):
        OmniCollator(store, ps, shape, g, lists)(nll, dataclasses.replace(us, spec=spec))


def test_shuffled_permutes_each_groups_evidence_over_its_positions():
    x = synthetic(3)
    group = x["cell"]
    lm, ex = shuffled(group, x["pos"], x["log_mass"], x["explained"], torch.Generator().manual_seed(0))
    for g in group.unique().tolist():
        m = group == g
        assert sorted(lm[m].tolist()) == sorted(x["log_mass"][m].tolist())
        pairs = sorted(zip(lm[m].tolist(), ex[m].tolist(), strict=True))
        assert pairs == sorted(zip(x["log_mass"][m].tolist(), x["explained"][m].tolist(), strict=True))
    assert not torch.equal(lm, x["log_mass"])


def test_config_needs_readout_for_the_list_term():
    from casmi.forward.model import ForwardConfig
    from casmi.omni.model import OmniConfig

    with pytest.raises(ValueError, match="readout_list"):
        OmniConfig(ForwardConfig(), readout_list=True)


def test_omni_model_with_the_list_term(units_case):  # noqa: F811
    from casmi.omni.contracts import units
    from casmi.omni.model import OmniLoss, OmniRead

    names, shape, v = units_case
    net = omni(names, readout_list=True)
    assert torch.equal(net.forward_parts(v, shape, 16).readout, torch.zeros(shape.cells))
    res = OmniLoss(net, shape, 16)._forward_tensor(v)
    assert all(torch.isfinite(res[k]) for k in ("nll", "ce", "qce"))
    (res["ce"] + res["qce"]).backward()
    assert net.readout.lists.h[-1].weight.grad.abs().sum() > 0
    perturb(net)
    with torch.no_grad():
        step = net.forward_parts(v, shape, 16).readout
        read = OmniRead(net, shape, 16)._forward_tensor(v)
    live_cells = units(v, shape).live.reshape(-1)
    assert torch.isfinite(step).all() and (step[~live_cells] == 0).all()
    li = {k.removeprefix("list_"): t for k, t in read.items() if k.startswith("list_")}
    live = li["cell"] < shape.cells
    slot = v["i_spec"].long()[li["inst"]]
    ids, rl = list_post(net.readout.lists, li["cell"][live], (slot * 100_000 + li["pos"])[live],
                        li["log_mass"][live], li["explained"][live], li["own"][live], li["w"][live])
    want = read["readout"].clone()
    want[ids] += rl
    torch.testing.assert_close(step, torch.where(live_cells, want, 0.0), rtol=1e-4, atol=1e-5)
    assert (step - read["readout"]).abs()[live_cells].sum() > 0


@needs_cuda
def test_the_list_term_compiled_and_captured_equals_eager_on_the_gpu():
    """R with its list term compiled (fullgraph, static shapes: the int64 sort key's bit casts, the sort and the
    `searchsorted`s) and its forward + backward replayed from one CUDA graph equal eager, bitwise run to run; and
    equal the CPU's."""
    dev = torch.device("cuda")
    c = case(3, drop_cells=(4,))
    r = list_readout(3)
    with torch.no_grad():
        cpu = c.run(r)
    c, xs = leaves(on(c, dev))
    r = r.to(dev)
    params = list(r.parameters())

    def step(fn):
        out = fn()
        return out.detach(), torch.autograd.grad(out.square().sum(), xs + params, allow_unused=True)

    ref, ref_g = step(lambda: c.run(r))
    torch.testing.assert_close(ref.cpu(), cpu, rtol=1e-5, atol=1e-6)
    comp = torch.compile(lambda: c.run(r), fullgraph=True, dynamic=False)
    got, got_g = step(comp)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    # A gradient is a sum over every cell, so compiled and eager differ by its reduction order: float32 rounding
    # on the tensor's scale, not on each element's (a small element of attn.weight was 3e-6 off at 1.3e-3
    # relative, its tensor's scale far larger). Held to 1e-4 of each tensor's largest element, floored at the model's
    # gradient scale (the largest over every parameter): a tensor whose true gradient is zero (attn.bias, under the
    # softmax's shift invariance) holds rounding alone, which sets no scale of its own.
    names = [None] * len(xs) + [n for n, _ in r.named_parameters()]
    floor = max(float(b.abs().max()) for b in ref_g[len(xs):] if b is not None)
    for n, a, b in zip(names, got_g, ref_g, strict=True):
        if a is not None:
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4 * max(float(b.abs().max()), floor),
                                       msg=lambda m, n=n: f"{n}: {m}")
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            step(comp)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        static, static_g = step(comp)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(static, got)
    assert all(a is None or torch.equal(a, b) for a, b in zip(static_g, got_g, strict=True))
