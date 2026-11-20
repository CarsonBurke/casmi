import numpy as np
import pytest
import torch

from casmi.forward.fragset import (
    BLOCK,
    RELATIONS,
    FragmentContext,
    FragmentSetBlock,
    atom_counts,
    run_block_mask,
    runs,
)
from casmi.molstore import MAX_FRAGMENTS

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def random_runs(rng, slots: int, longest: int = 700) -> torch.Tensor:
    """Non-decreasing run indices with runs of 1..`longest` slots (several blocks, and several runs per block)."""
    sizes = []
    while sum(sizes) < slots:
        sizes.append(int(rng.choice([rng.integers(1, 40), rng.integers(100, 700), longest])))
    run = np.repeat(np.arange(len(sizes)), sizes)[:slots]
    return torch.as_tensor(run, dtype=torch.int32)


def random_context(rng, slots: int, device) -> FragmentContext:
    run = random_runs(rng, slots).to(device)
    n_atoms = torch.as_tensor(rng.integers(3, 100, int(run.max()) + 1), device=device)[run.long()]
    bits = torch.as_tensor(rng.random((slots, 128)) < 0.3, device=device)
    bits &= torch.arange(128, device=device) < n_atoms[:, None]
    bits[:, 0] |= ~bits.any(1)  # no empty fragment
    # Some exact complements and subsets within each run, so every relation occurs.
    same = torch.cat([torch.zeros(1, dtype=torch.bool, device=device), run[1:] == run[:-1]])
    full = torch.arange(128, device=device) < n_atoms[:, None]
    flip = same & torch.as_tensor(rng.random(slots) < 0.2, device=device)
    bits[1:][flip[1:]] = full[1:][flip[1:]] & ~bits[:-1][flip[1:]]
    sub = same & ~flip & torch.as_tensor(rng.random(slots) < 0.2, device=device)
    bits[1:][sub[1:]] = bits[:-1][sub[1:]] & torch.as_tensor(rng.random((int(sub[1:].sum()), 128)) < 0.6, device=device)
    bits[:, 0] |= ~bits.any(1)
    weights = (1 << torch.arange(64, device=device, dtype=torch.int64))
    word = lambda b: (b.long() * weights).sum(-1)  # noqa: E731  (bit 63 wraps to the sign, as the store's view)
    lo, hi = word(bits[:, :64]), word(bits[:, 64:])
    n_in = bits.sum(1)
    formula = torch.as_tensor(rng.integers(0, 6, slots), device=device)
    return FragmentContext(run, lo, hi, n_in, n_atoms, formula), bits


def test_relations_by_hand():
    # One molecule of 4 atoms; fragments {0,1,2,3}, {0,1}, {2,3}, {0}, {1,2}, {3}.
    sets = [{0, 1, 2, 3}, {0, 1}, {2, 3}, {0}, {1, 2}, {3}]
    mask = torch.tensor([sum(1 << a for a in s) for s in sets])
    n = torch.tensor([len(s) for s in sets])
    ctx = FragmentContext.__new__(FragmentContext)
    ctx.lo, ctx.hi, ctx.n_in, ctx.n_mol = mask, torch.zeros_like(mask), n, torch.full_like(n, 4)
    ctx.formula = torch.tensor([0, 1, 2, 3, 2, 4])  # {2,3} and {1,2} isomeric
    code = lambda q, k: int(ctx.relation(torch.tensor(q), torch.tensor(k)))  # noqa: E731
    R = {r: i for i, r in enumerate(RELATIONS)}
    assert code(0, 0) == R["self"]
    assert code(0, 1) == R["child"] and code(1, 0) == R["parent"]
    assert code(1, 2) == R["complement"] and code(2, 1) == R["complement"]
    assert code(3, 5) == R["disjoint"]
    assert code(1, 4) == R["overlap"]
    assert code(2, 4) == R["overlap"] + len(RELATIONS)
    assert code(1, 3) == R["child"]


def test_runs_split_molecules_and_chunk_padding():
    frag_mol = torch.tensor([0, 0, 0, 1, 1, 0, 0, 0, 2, 2, 0, 0])
    n_in = torch.tensor([1, 2, 1, 3, 1, 0, 0, 0, 2, 2, 0, 0])
    r = runs(frag_mol, n_in, chunk_len=4, mols=3)
    # Chunk 0: molecule 0, then 1; chunk 1: the rest of molecule 1, then padding; chunk 2: molecule 2, then padding.
    assert r.tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_block_mask_is_the_dense_run_mask(seed):
    rng = np.random.default_rng(seed)
    slots = BLOCK * 40 - 37 * (seed == 2)  # a partial last block
    if seed == 3:  # runs of the most fragments a molecule has, and more blocks than the band is wide
        slots = BLOCK * 400
    run = random_runs(rng, slots, MAX_FRAGMENTS if seed == 3 else 700)
    mask = run_block_mask(run, lambda b, h, q, k: run[q] == run[k])
    nb = -(-slots // BLOCK)
    r = torch.cat([run, (run[-1:] + 1).expand(nb * BLOCK - slots)]).view(nb, BLOCK)
    lo, hi = r[:, 0], r[:, -1]
    reach = (lo[:, None] <= hi[None]) & (lo[None] <= hi[:, None])
    full = (lo == hi)[:, None] & (lo == hi)[None] & (lo[:, None] == lo[None])
    dense = torch.zeros(nb, nb, dtype=torch.bool)
    dense_full = torch.zeros(nb, nb, dtype=torch.bool)
    for i in range(nb):
        dense[i, mask.kv_indices[0, 0, i, : mask.kv_num_blocks[0, 0, i]].long()] = True
        dense_full[i, mask.full_kv_indices[0, 0, i, : mask.full_kv_num_blocks[0, 0, i]].long()] = True
    assert not (dense & dense_full).any()
    assert torch.equal(dense_full, full)
    assert torch.equal(dense | dense_full, reach)
    # The element mask within reach is the run mask: nothing outside reach is attended.
    rp = r.view(-1)
    elem = (rp[:, None] == rp[None]).view(nb, BLOCK, nb, BLOCK).any(3).any(1)
    assert not (elem & ~reach).any()


@needs_cuda
@pytest.mark.parametrize("compiled", [False, True])
def test_block_equals_dense_masked_attention(compiled):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = torch.device("cuda")
    slots, d, heads = BLOCK * 24 - 50, 64, 4
    ctx, _ = random_context(rng, slots, dev)
    block = FragmentSetBlock(d, heads, 2, zero_init=False).to(dev)
    with torch.no_grad():
        block.rel_bias.normal_()
    x = torch.randn(slots, d, device=dev, requires_grad=True)
    run = block if not compiled else torch.compile(block, fullgraph=True)
    y = run(x, ctx)

    # Reference: dense attention, the relation bias and run mask spelled out.
    q_i, k_i = torch.meshgrid(torch.arange(slots, device=dev), torch.arange(slots, device=dev), indexing="ij")
    rel = ctx.relation(q_i, k_i)
    bias = block.rel_bias[:, rel]  # (heads, slots, slots)
    bias = bias.masked_fill(ctx.run[:, None] != ctx.run[None], -torch.inf)
    h = block.ln1(x)
    q, k, v = block.qkv(h).view(slots, 3, heads, d // heads).permute(1, 2, 0, 3).unbind(0)
    q, k = torch.nn.functional.rms_norm(q, (d // heads,)), torch.nn.functional.rms_norm(k, (d // heads,))
    a = torch.softmax(q @ k.transpose(-1, -2) / (d // heads) ** 0.5 + bias, -1) @ v
    ref = x + block.out(a.transpose(0, 1).reshape(slots, d))
    ref = ref + block.ffn(block.ln2(ref))
    torch.testing.assert_close(y, ref, atol=2e-4, rtol=2e-4)

    g = torch.randn_like(y)
    gx, gb = torch.autograd.grad(y, (x, block.rel_bias), g)
    rx, rb = torch.autograd.grad(ref, (x, block.rel_bias), g)
    torch.testing.assert_close(gx, rx, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(gb, rb, atol=2e-3, rtol=2e-3)
    assert set(rel.unique().tolist()) >= set(range(len(RELATIONS)))
    # without autograd (evaluation) the bias is read from its table, as compiled inference
    with torch.no_grad():
        torch.testing.assert_close(run(x, ctx), ref, atol=2e-4, rtol=2e-4)


@needs_cuda
def test_block_compiles_without_autograd_on_a_context_built_in_graph():
    # As the model's evaluation: the context's tensors computed in the compiled graph, no autograd to realise them.
    rng = np.random.default_rng(1)
    dev = torch.device("cuda")
    slots = BLOCK * 6 - 30
    ctx, bits = random_context(rng, slots, dev)
    assert torch.equal(atom_counts(ctx.lo, ctx.hi), bits.sum(1, dtype=torch.int32))
    block = FragmentSetBlock(64, 4, 2, zero_init=False).to(dev)
    x = torch.randn(slots, 64, device=dev)
    mols = int(ctx.run.max()) + 1

    def in_graph(x, frag_mol, lo, hi, n_mol, formula):
        n_in = atom_counts(lo, hi)
        return block(x, FragmentContext(runs(frag_mol, n_in, slots, mols), lo, hi, n_in, n_mol, formula))

    with torch.no_grad():  # every slot holds atoms, so the runs are the molecules: the context's own
        y = torch.compile(in_graph, fullgraph=True)(x, ctx.run, ctx.lo, ctx.hi, ctx.n_mol, ctx.formula)
        torch.testing.assert_close(y, block(x, ctx), atol=2e-4, rtol=2e-4)


def dense_tables(num, idx, nb_k):
    out = torch.zeros(num.shape[-1], nb_k, dtype=torch.bool)
    for i in range(num.shape[-1]):
        out[i, idx[0, 0, i, : num[0, 0, i]].long()] = True
    return out


@pytest.mark.parametrize("seed", range(6))
def test_cross_block_mask_against_the_dense_truth(seed):
    """Cross attention between two run sequences (runs missing on either side, runs straddling blocks, partial last
    blocks, keys much shorter than queries): every pair of equal runs lies in a partial or full block, full blocks are
    exactly those whose every pair is equal, no block is both, and the query-side tables are the transpose."""
    rng = np.random.default_rng(seed)
    n_runs = int(rng.integers(5, 60))
    q_sizes, k_sizes = rng.integers(0, 400, n_runs) * (rng.random(n_runs) < .9), rng.integers(0, 30, n_runs)
    q_sizes[0] = max(q_sizes[0], 1)
    q_run = torch.as_tensor(np.repeat(np.arange(n_runs), q_sizes), dtype=torch.int32)
    k_run = torch.as_tensor(np.repeat(np.arange(n_runs), k_sizes), dtype=torch.int32)
    if len(k_run) == 0:
        k_run = torch.tensor([n_runs + 5], dtype=torch.int32)
    m = run_block_mask(q_run, lambda b, h, q, k: q_run[q] == k_run[k], k_run)
    nq, nk = -(-len(q_run) // BLOCK), -(-len(k_run) // BLOCK)
    pad = int(max(q_run[-1], k_run[-1])) + 1
    qp = torch.cat([q_run, torch.full((nq * BLOCK - len(q_run),), pad, dtype=torch.int32)]).view(nq, BLOCK)
    kp = torch.cat([k_run, torch.full((nk * BLOCK - len(k_run),), pad, dtype=torch.int32)]).view(nk, BLOCK)
    eq = qp.view(nq, BLOCK, 1, 1) == kp.view(1, 1, nk, BLOCK)
    some, every = eq.any(3).any(1), eq.all(3).all(1)
    partial = dense_tables(m.kv_num_blocks, m.kv_indices, nk)
    full = dense_tables(m.full_kv_num_blocks, m.full_kv_indices, nk)
    assert not (partial & full).any()
    assert torch.equal(full, every)
    assert not (some & ~(partial | full)).any()
    assert torch.equal(dense_tables(m.q_num_blocks, m.q_indices, nq), partial.T)
    assert torch.equal(dense_tables(m.full_q_num_blocks, m.full_q_indices, nq), full.T)
