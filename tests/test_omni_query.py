"""`casmi.omni.query`, Q: shapes and initial outputs, permutation invariance over peaks within a spectrum and over
spectra (and queries) within a batch, candidate independence (Q reads spectrum-side fields only, so any candidate
set gives the same outputs), the packed batch against each query run alone, inert padding, and on CUDA the flex
attention path (eager, compiled, captured) against the CPU's dense one, forward and gradients."""

from __future__ import annotations

import dataclasses
import re

import numpy as np
import pytest
import torch

from casmi.forward.fragset import BLOCK
from casmi.forward.model import PEAK_NOISE_INIT
from casmi.omni import query as query_module
from casmi.omni.contracts import PEAK_POWER, R_DIM, OmniShape, spectrum_index
from casmi.omni.query import RHO_INIT, Layout, Query
from casmi.spectra import MAX_CE_VALUES

needs_cuda = pytest.mark.gpu
N_ADDUCTS = 5
# Every field Q may read (`Query.forward`'s docstring): the slots' and peaks' and the counts `spectrum_index` uses.
SPECTRUM_SIDE = {"s_adduct", "s_lib", "s_domain", "s_charge", "s_ce", "s_pmz", "s_carrier_mass", "s_carrier_h",
                 "s_peaks", "s_query", "s_raw_peaks", "s_drop", "p_mz", "p_w"}


def random_queries(rng, n: int, max_spectra: int = 5, max_peaks: int = 300) -> list[list[dict]]:
    """n queries of 1..max_spectra spectra: m/z-sorted peaks (some 13C partners), some tied intensities, an acquisition
    (some stepped, some without an energy), a raw count at or above the kept one."""
    out = []
    for _ in range(n):
        pmz = float(rng.uniform(150, 900))
        charge = int(rng.choice([1, -1]))
        spectra = []
        for _ in range(int(rng.integers(1, max_spectra + 1))):
            k = int(rng.choice([rng.integers(1, 20), rng.integers(20, max_peaks)]))
            mz = np.sort(rng.uniform(40, pmz + 1, k))
            iso = rng.random(k) < 0.2
            mz = np.sort(np.r_[mz, mz[iso] + 1.003355])
            it = rng.permutation(len(mz)) + 1.0 + rng.random(len(mz))
            tie = rng.random(len(mz)) < 0.15  # tied intensities (detector saturation, rounding): the rank must not split them
            it[tie] = it[int(np.argmax(tie))] if tie.any() else it[tie]
            ce = np.full(MAX_CE_VALUES, np.nan, np.float32)
            n_ce = int(rng.choice([0, 1, 1, 3]))
            ce[:n_ce] = np.sort(rng.uniform(10, 60, n_ce))
            spectra.append({"mz": mz, "it": it, "pmz": pmz, "charge": charge, "ce": ce,
                            "adduct": int(rng.integers(0, N_ADDUCTS)), "lib": int(rng.integers(0, 11)),
                            "domain": int(rng.integers(0, 6)), "raw": len(mz) + int(rng.choice([0, 0, 50])),
                            "drop": int(rng.integers(0, 8))})
        out.append(spectra)
    return out


def shape_for(Su: int, Pu: int, Q: int, drop: bool = True) -> OmniShape:
    return OmniShape(rows=1, row_len=64, chunks=1, chunk_len=16, mols=64, atoms=64, bonds=64, formulas=64, frags=64,
                     codes=64, uspectra=Su, upeaks=Pu, spectra=64, item_rows=64, pairs=64, peaks=64, edges=64,
                     queries=Q, drop=drop)


def pack(queries: list[list[dict]], slack_slots: int = 3, slack_peaks: int = 17, slack_queries: int = 2,
         fill: float = 0.0, drop: bool = True, caps: tuple[int, int, int] | None = None):
    """The host fields Q reads for these queries, slots of a query contiguous, and their shape (capacities `caps`
    (slots, peaks, queries), or the contents plus the slacks). Padding entries hold `fill` (any finite value is inert)
    in value fields and 0 in index fields. A spectrum without peaks is an invalid slot inside its query."""
    specs = [s for q in queries for s in q]
    Su, Pu, Q = caps or (len(specs) + slack_slots, sum(len(s["mz"]) for s in specs) + slack_peaks,
                         len(queries) + slack_queries)
    shape = shape_for(Su, Pu, Q, drop)
    v = {k: torch.full(s, fill, dtype=torch.float32) for k, s in
         (("s_pmz", (Su,)), ("s_carrier_mass", (Su,)), ("p_mz", (Pu,)), ("p_w", (Pu,)), ("s_ce", (Su, MAX_CE_VALUES)))}
    v["s_pmz"], v["p_mz"], v["s_carrier_mass"] = v["s_pmz"].double(), v["p_mz"].double(), v["s_carrier_mass"].double()
    for k in ("s_adduct", "s_lib", "s_domain", "s_peaks", "s_query", "s_raw_peaks", "i_spec", "i_mol"):
        v[k] = torch.zeros(64 if k.startswith("i_") else Su, dtype=torch.int32)
    v["s_charge"], v["s_carrier_h"] = torch.zeros(Su, dtype=torch.int8), torch.zeros(Su, dtype=torch.int8)
    v["s_drop"] = torch.zeros(Su, dtype=torch.uint8)
    v["n"] = torch.tensor([0, 0])
    p = 0
    for i, s in enumerate(specs):
        k = len(s["mz"])
        w = s["it"] ** PEAK_POWER
        if k:
            v["p_mz"][p : p + k], v["p_w"][p : p + k] = torch.tensor(s["mz"]), torch.tensor(w / w.sum(), dtype=torch.float32)
        p += k
        v["s_peaks"][i], v["s_raw_peaks"][i], v["s_pmz"][i], v["s_charge"][i] = k, s["raw"], s["pmz"], s["charge"]
        v["s_ce"][i] = torch.tensor(s["ce"])
        v["s_adduct"][i], v["s_lib"][i], v["s_domain"][i], v["s_drop"][i] = s["adduct"], s["lib"], s["domain"], s["drop"]
    v["s_query"][: len(specs)] = torch.tensor(np.repeat(np.arange(len(queries)), [len(q) for q in queries]))
    return v, shape


def run(q: Query, v, shape):
    return q(v, shape, spectrum_index(v, shape))


def perturbed(seed: int = 0, d: int = 64, layers: int = 2, heads: int = 4, fixed_floor: bool = False) -> Query:
    """A Q with every parameter moved off its initialisation (zero-initialised branches would hide the trunk)."""
    torch.manual_seed(seed)
    q = Query(d, layers, 8, 16, N_ADDUCTS, heads, fixed_floor)
    with torch.no_grad():
        for p in q.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return q.eval()


def slots_and_peaks(queries):
    """Per query, per spectrum: (slot index, first peak index) in `pack`'s layout."""
    out, s, p = [], 0, 0
    for qu in queries:
        row = []
        for sp in qu:
            row.append((s, p))
            s, p = s + 1, p + len(sp["mz"])
        out.append(row)
    return out


def assert_query_outputs_equal(a, ia, b, ib, queries_a, queries_b, qa: int, qb: int, atol=1e-5):
    """Query qa of batch a equals query qb of batch b (the same spectra, maybe in another order: ia, ib map each
    spectrum of the query to its (slot, peak offset) in each batch)."""
    torch.testing.assert_close(a.z[qa], b.z[qb], atol=atol, rtol=atol)
    for (sa, pa), (sb, pb), spec in zip(ia, ib, queries_a[qa], strict=True):
        for f in ("du1", "du2", "floor_shift", "log_rho"):
            torch.testing.assert_close(getattr(a, f)[sa], getattr(b, f)[sb], atol=atol, rtol=atol, msg=f)
        torch.testing.assert_close(a.dr[sa], b.dr[sb], atol=atol, rtol=atol)
        k = len(spec["mz"])
        torch.testing.assert_close(a.gate[pa : pa + k], b.gate[pb : pb + k], atol=atol, rtol=atol)
        torch.testing.assert_close(a.state[pa : pa + k], b.state[pb : pb + k], atol=atol, rtol=atol)


# ----------------------------------------------------------------------------------------------------- tests


def test_shapes_and_initial_outputs():
    rng = np.random.default_rng(0)
    queries = random_queries(rng, 6)
    v, shape = pack(queries)
    torch.manual_seed(0)
    q = Query(64, 2, 8, 16, N_ADDUCTS, 4)
    out = run(q, v, shape)
    Su, Pu, Q = shape.uspectra, shape.upeaks, shape.queries
    assert out.z.shape == (Q, 8) and out.dr.shape == (Su, R_DIM) and out.state.shape == (Pu, 16)
    assert all(getattr(out, f).shape == (Su,) for f in ("du1", "du2", "floor_shift", "log_rho"))
    assert out.gate.shape == (Pu,)
    outputs = out._asdict()
    gate_cap = outputs.pop("gate_cap")  # a monitor (`cap_stats`): float64 sums, its count every valid peak's
    # J's index columns: each unique peak's query and validity
    peak_query, peak_valid = outputs.pop("peak_query"), outputs.pop("peak_valid")
    assert peak_query.dtype == torch.int64 and peak_query.shape == (Pu,) and int(peak_query.max()) < Q
    assert peak_valid.dtype == torch.bool and peak_valid.shape == (Pu,)
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in outputs.values())
    up_valid = Layout(v, shape, spectrum_index(v, shape)).up_valid
    assert gate_cap.dtype == torch.float64 and gate_cap[0] == int(up_valid.sum()) > 0
    # Zero offsets, a uniform rho and the emission's initial gate: Q on starts from the acquisition model.
    for f in ("du1", "du2", "dr", "floor_shift"):
        assert (getattr(out, f) == 0).all(), f
    idx = spectrum_index(v, shape)
    rho0 = torch.nn.functional.logsigmoid(torch.tensor(RHO_INIT))
    torch.testing.assert_close(out.log_rho[idx["u_valid"]], rho0.expand(int(idx["u_valid"].sum())))
    torch.testing.assert_close(out.gate, torch.full((Pu,), PEAK_NOISE_INIT), atol=1e-6, rtol=0)
    assert (out.z[len(queries) :] == 0).all() and (out.z[: len(queries)] != 0).any()
    assert len(q.output_layers) == 4


def test_peak_permutation_within_a_spectrum_permutes_the_peak_outputs():
    """Peaks are shipped in m/z order, but nothing in Q may read the order: shuffled peaks give the same slot and
    query outputs and the same peak outputs, shuffled alike."""
    rng = np.random.default_rng(2)
    queries = random_queries(rng, 5)
    v, shape = pack(queries)
    perm = []
    p = 0
    shuffled = [[dict(s) for s in q] for q in queries]
    for q in shuffled:
        for s in q:
            k = len(s["mz"])
            o = rng.permutation(k)
            s["mz"], s["it"] = s["mz"][o], s["it"][o]
            perm.append(p + o)
            p += k
    perm = np.concatenate(perm)
    w, shape_w = pack(shuffled)
    net = perturbed()
    with torch.no_grad():
        a, b = run(net, v, shape), run(net, w, shape_w)
    for f in ("z", "du1", "du2", "dr", "floor_shift", "log_rho"):
        torch.testing.assert_close(getattr(b, f), getattr(a, f), atol=1e-5, rtol=1e-5, msg=f)
    n = len(perm)
    torch.testing.assert_close(b.gate[:n], a.gate[perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b.state[:n], a.state[perm], atol=1e-5, rtol=1e-5)


def test_spectrum_and_query_permutation():
    """Spectra reordered within each query and queries reordered within the batch: every query's outputs follow."""
    rng = np.random.default_rng(3)
    queries = random_queries(rng, 6)
    order = rng.permutation(len(queries))
    inner = [rng.permutation(len(q)) for q in queries]
    moved = [[queries[i][j] for j in inner[i]] for i in order]
    net = perturbed()
    with torch.no_grad():
        a, b = run(net, *pack(queries)), run(net, *pack(moved))
    ia, ib = slots_and_peaks(queries), slots_and_peaks(moved)
    for new, old in enumerate(order):
        ib_old = [None] * len(queries[old])
        for pos, j in enumerate(inner[old]):
            ib_old[j] = ib[new][pos]
        assert_query_outputs_equal(a, ia[old], b, ib_old, queries, moved, old, new)


def test_queries_are_independent_of_one_another():
    """Each query of a packed batch equals that query run alone, in a batch of its own capacities: packing,
    neighbours and padding enter no output (the per-query unpacked reference)."""
    rng = np.random.default_rng(4)
    queries = random_queries(rng, 7)
    net = perturbed()
    with torch.no_grad():
        a = run(net, *pack(queries))
        ia = slots_and_peaks(queries)
        for i, qu in enumerate(queries):
            alone = run(net, *pack([qu], slack_slots=1, slack_peaks=5, slack_queries=0))
            assert_query_outputs_equal(a, ia[i], alone, slots_and_peaks([qu])[0], queries, [qu], i, 0)


def test_padding_is_inert():
    rng = np.random.default_rng(5)
    queries = random_queries(rng, 4)
    net = perturbed()
    with torch.no_grad():
        a = run(net, *pack(queries, fill=0.0))
        b = run(net, *pack(queries, fill=123.5))
    n_s, n_p = sum(map(len, queries)), sum(len(s["mz"]) for q in queries for s in q)
    for f in ("du1", "du2", "dr", "floor_shift", "log_rho"):
        torch.testing.assert_close(getattr(b, f)[:n_s], getattr(a, f)[:n_s], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b.gate[:n_p], a.gate[:n_p], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b.z[: len(queries)], a.z[: len(queries)], atol=1e-5, rtol=1e-5)


def empty(spec: dict) -> dict:
    return spec | {"mz": np.zeros(0), "it": np.zeros(0), "raw": 0}


def test_slots_without_peaks_inside_and_between_queries_are_inert():
    """Slots without peaks (invalid: `u_valid`) at the start, inside and at the end of queries, so between queries
    too: every real slot's, peak's and query's outputs equal those of the batch without them."""
    rng = np.random.default_rng(10)
    queries = random_queries(rng, 6)
    holed = []
    for i, qu in enumerate(queries):
        qu = list(qu)
        for pos in sorted(rng.choice(len(qu) + 1, size=1 + i % 2, replace=True))[::-1]:
            qu.insert(int(pos), empty(qu[0]))
        holed.append(qu)
    net = perturbed()
    with torch.no_grad():
        a, b = run(net, *pack(queries)), run(net, *pack(holed))
    ia, ib = slots_and_peaks(queries), slots_and_peaks(holed)
    for i in range(len(queries)):
        kept = [loc for loc, sp in zip(ib[i], holed[i], strict=True) if len(sp["mz"])]
        assert_query_outputs_equal(a, ia[i], b, kept, queries, queries, i, i)


def test_backward_on_the_cpu_is_finite_and_reaches_the_trunk():
    queries = random_queries(np.random.default_rng(11), 5)
    queries[1].append(empty(queries[1][0]))
    v, shape = pack(queries)
    net = perturbed().train()
    out = run(net, v, shape)
    (out.z.square().sum() + out.du1.sum() + out.log_rho.sum() + out.gate.square().sum() + out.state.square().mean()
     + out.dr.sum() + out.floor_shift.sum()).backward()
    for n, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    trunk = [p.grad.abs().sum() for n, p in net.named_parameters() if n.startswith("blocks.")]
    assert all(g > 0 for g in trunk)


class Recording(dict):
    """A field dict that records what is read."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.read = set()

    def __getitem__(self, k):
        self.read.add(k)
        return super().__getitem__(k)


def test_candidate_independence():
    """Q reads spectrum-side fields only, so its outputs are the same for any candidate set: random molecule,
    instance and unit fields (the candidates and how they pair with the spectra) leave every output bit-identical."""
    rng = np.random.default_rng(6)
    queries = random_queries(rng, 5)
    v, shape = pack(queries)
    net = perturbed()
    with torch.no_grad():
        base = run(net, v, shape)
        for seed in range(3):
            g = torch.Generator().manual_seed(seed)
            cands = Recording(v | {
                "m_tok0": torch.randint(0, 50, (64,), generator=g, dtype=torch.int32),
                "m_formulas": torch.randint(0, 9, (64,), generator=g, dtype=torch.int32),
                "atom_feat": torch.randint(0, 5, (64, 9), generator=g, dtype=torch.int8),
                "formula_mass": torch.rand(64, generator=g, dtype=torch.float64) * 500,
                "q_mol": torch.randint(0, 64, (8,), generator=g, dtype=torch.int32),
                "i_cell": torch.randint(0, 9, (64,), generator=g, dtype=torch.int32)})
            out = net(cands, shape, spectrum_index(v, shape))
            assert cands.read <= SPECTRUM_SIDE, cands.read - SPECTRUM_SIDE
            for x, y in zip(out, base, strict=True):
                assert torch.equal(x, y)


def test_acquisition_dropout_bits():
    """With `shape.drop`, a slot's s_drop bits replace its domain or adduct by the unknown; without, the field is
    not read."""
    rng = np.random.default_rng(7)
    queries = random_queries(rng, 3)
    net = perturbed()
    v, shape = pack(queries)
    with torch.no_grad():
        dropped = run(net, v, shape)
        v0 = dict(v, s_drop=torch.zeros_like(v["s_drop"]))
        kept = run(net, v0, shape)
        plain = Recording({k: t for k, t in v.items() if k != "s_drop"})
        off = net(plain, dataclasses.replace(shape, drop=False), spectrum_index(v, shape))
    assert not torch.allclose(dropped.du1, kept.du1)
    torch.testing.assert_close(off.du1, kept.du1, atol=0, rtol=0)


def test_labels_reach_the_calibration_heads_alone():
    """Q reads no library, and the domain only through the slot heads' per-domain offsets: another library leaves
    every output bit for bit; another domain moves du1, du2, dr, floor_shift and rho but not the trunk's per-peak
    outputs, the gate and q_p, which R and G read (module docstring, "Labels")."""
    rng = np.random.default_rng(9)
    net = perturbed()
    v, shape = pack(random_queries(rng, 3))
    v = dict(v, s_drop=torch.zeros_like(v["s_drop"]))
    with torch.no_grad():
        base = run(net, v, shape)
        lib = run(net, dict(v, s_lib=(v["s_lib"] + 1) % 11), shape)
        dom = run(net, dict(v, s_domain=(v["s_domain"] + 1) % 5), shape)
    for f, x, y in zip(base._fields, lib, base, strict=True):
        assert torch.equal(x, y), f
    assert torch.equal(dom.gate, base.gate) and torch.equal(dom.state, base.state) and torch.equal(dom.z, base.z)
    assert not torch.equal(dom.du1, base.du1) and not torch.equal(dom.log_rho, base.log_rho)


def test_a_fixed_floor_holds_the_domain_out_of_floor_shift_alone():
    """`fixed_floor` (the density floor's Q): another domain leaves floor_shift bit for bit and still moves du1 and
    rho; the per-domain floor column gets no gradient; and the same weights without it read the domain there."""
    rng = np.random.default_rng(9)
    net, free = perturbed(fixed_floor=True), perturbed()
    v, shape = pack(random_queries(rng, 3))
    v = dict(v, s_drop=torch.zeros_like(v["s_drop"]))
    moved = dict(v, s_domain=(v["s_domain"] + 1) % 5)
    with torch.no_grad():
        base, dom = run(net, v, shape), run(net, moved, shape)
        assert not torch.equal(run(free, v, shape).floor_shift, run(free, moved, shape).floor_shift)
    assert torch.equal(dom.floor_shift, base.floor_shift)
    assert not torch.equal(dom.du1, base.du1) and not torch.equal(dom.log_rho, base.log_rho)
    run(net, v, shape).floor_shift.sum().backward()
    g = net.domain_out.weight.grad
    assert not g[:, query_module.FLOOR_OUT].any() and g.abs().sum() == 0  # floor_shift reads no other column
    net.zero_grad()
    run(net, v, shape).du1.sum().backward()
    assert net.domain_out.weight.grad[:, 0].abs().sum() > 0


def test_head_width_is_checked():
    with pytest.raises(ValueError):
        Query(64, 1, 8, 16, N_ADDUCTS, 8)  # head width 8 < 16


# ------------------------------------------------------------------------------------------------------ CUDA


def to(v, dev):
    return {k: t.to(dev) for k, t in v.items()}


@needs_cuda
def test_flex_attention_equals_the_dense_path():
    """On CUDA Q attends with flex attention under run block masks; on the CPU densely. Many queries (several blocks,
    a spectrum longer than a block, queries straddling blocks): fp32 outputs and gradients agree."""
    rng = np.random.default_rng(8)
    queries = random_queries(rng, 40, max_spectra=6, max_peaks=400)
    v, shape = pack(queries)
    net = perturbed()
    net.train()
    dev = torch.device("cuda")
    cpu = run(net, v, shape)
    gpu_net = perturbed().to(dev).train()
    gpu = run(gpu_net, to(v, dev), shape)
    for f, x, y in zip(cpu._fields, gpu, cpu, strict=True):
        torch.testing.assert_close(x.cpu(), y, atol=2e-4, rtol=2e-4, msg=f)
    loss = lambda o: (o.z.square().sum() + o.du1.sum() + o.log_rho.sum() + o.gate.square().sum()  # noqa: E731
                      + o.state.square().mean() + o.dr.sum())
    loss(cpu).backward()
    loss(gpu).backward()
    for (n, a), b in zip(net.named_parameters(), gpu_net.parameters(), strict=True):
        torch.testing.assert_close(b.grad.cpu(), a.grad, atol=2e-3, rtol=2e-3, msg=n)


@needs_cuda
def test_compiled_and_captured_equals_eager():
    """Q compiled (fullgraph, static shapes) and replayed from a CUDA graph equals eager Q, on the captured batch and
    on another batch copied into its inputs; bf16 autocast stays within bf16's error of fp32."""
    from casmi.cuda_graph import GraphedForward, StaticBatch  # noqa: F401  (the trainer's capture path)

    rng = np.random.default_rng(9)
    queries = random_queries(rng, 30, max_spectra=6, max_peaks=300)
    others = random_queries(np.random.default_rng(12), 25, max_spectra=6, max_peaks=300)
    size = lambda qs: (sum(map(len, qs)), sum(len(s["mz"]) for q in qs for s in q))  # noqa: E731
    caps = (max(size(queries)[0], size(others)[0]) + 5, max(size(queries)[1], size(others)[1]) + 50, 32)
    v, shape = pack(queries, caps=caps)
    dev = torch.device("cuda")
    v = to(v, dev)
    net = perturbed().to(dev)
    idx = spectrum_index(v, shape)
    with torch.no_grad():
        ref = net(v, shape, idx)
        comp = torch.compile(net, fullgraph=True, dynamic=False)
        got = comp(v, shape, idx)
        for f, x, y in zip(ref._fields, got, ref, strict=True):
            torch.testing.assert_close(x, y, atol=2e-4, rtol=2e-4, msg=f)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            comp(v, shape, idx)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g):
            static = comp(v, shape, idx)
        g.replay()
        for f, x, y in zip(ref._fields, static, ref, strict=True):
            torch.testing.assert_close(x, y, atol=2e-4, rtol=2e-4, msg=f)
        # Replay on another batch of the same shape, copied into the captured inputs: the masks are rebuilt.
        other, _ = pack(others, caps=caps)
        other = to(other, dev)
        for k in v:
            v[k].copy_(other[k])
        for k, t in spectrum_index(other, shape).items():
            idx[k].copy_(t)
        g.replay()
        ref2 = net(other, shape, spectrum_index(other, shape))
        for f, x, y in zip(ref2._fields, static, ref2, strict=True):
            torch.testing.assert_close(x, y, atol=2e-4, rtol=2e-4, msg=f)
        assert not torch.allclose(ref2.gate, ref.gate)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            half = comp(v, shape, idx)
        for f, x, y in zip(ref2._fields, half, ref2, strict=True):
            if f == "gate_cap":  # a monitor: float64 sums, whose counts may move with bf16's rounding near a threshold
                assert x.dtype == torch.float64 and x[0] == y[0], f
                continue
            assert x.dtype == torch.float32, f
            torch.testing.assert_close(x, y, atol=5e-2, rtol=5e-2, msg=f)


def test_rotary_angles_are_the_float64_phases():
    """The float32 phase-table angles equal float64's remainder(m * omega, 2 pi) (modulo 2 pi) over the m/z range, at
    every frequency, the shortest period's (5 mDa) included."""
    q = Query(64, 1, 8, 16, N_ADDUCTS, 4)
    mz = torch.cat([torch.rand(5000, dtype=torch.float64) * 2500, torch.tensor([0.0, 1.0, 999.9999, 1000.0])])
    got = q.rotary_angles(mz).double()
    ref = torch.remainder(mz[None, :, None] * q.freqs[:, None, :], 2 * np.pi)
    d = torch.remainder(got - ref + np.pi, 2 * np.pi) - np.pi
    assert d.abs().max() < 2e-4


def toy_layouts():
    """Batches whose layouts stress Q's gathers: empty slots at a query's start, inside it and at its end (with
    padding slots, peaks and queries after them), and an all-peak layout: one spectrum whose token and peaks fill
    whole blocks exactly, with no padding position, padding slot or padding peak."""
    rng = np.random.default_rng(21)
    holed = [list(q) for q in random_queries(rng, 5, max_spectra=4, max_peaks=200)]
    holed[0].insert(0, empty(holed[0][0]))
    holed[2].insert(1, empty(holed[2][0]))
    holed[4].append(empty(holed[4][0]))
    (full,) = random_queries(np.random.default_rng(22), 1, max_spectra=1)
    k = 2 * BLOCK - 1
    mz = np.sort(rng.uniform(40, full[0]["pmz"], k))
    full = [[full[0] | {"mz": mz, "it": rng.random(k) + 1.0, "raw": k}]]
    return [pack(holed), pack(full, caps=(1, k, 1))]


def plain_gather(x, idx, inv, keep=None, inv_keep=None, dim=0):
    """Q's gathers as autograd's plain indexing (a scatter in the backward): the reference `injective_gather`
    replaces."""
    out = x.index_select(dim, idx)
    if keep is None:
        return out
    shape = [1] * out.dim()
    shape[dim] = -1
    return torch.where(keep.view(shape), out, 0.0)


def test_layout_gathers_are_inverse_pairs():
    """Each `injective_gather` in Q is one-to-one on its kept entries and the layout's inverse inverts it exactly
    (as many kept sources as kept entries, each kept entry's source read back by that entry): what makes the backward
    a gather. Also checked: swap (rotate) is an involution, and the all-peak layout has no padding at all."""
    for v, shape in toy_layouts():
        lay = Layout(v, shape, spectrum_index(v, shape))
        for idx, keep, inv, inv_keep in ((lay.seq_slot, lay.is_tok, lay.tok_pos, None),
                                          (lay.seq_peak, lay.is_peak, lay.peak_pos, lay.up_valid),
                                          (lay.key_pos, lay.key_valid, lay.tok_key, lay.tok_key_valid)):
            keep = torch.ones_like(idx, dtype=torch.bool) if keep is None else keep
            inv_keep = torch.ones_like(inv, dtype=torch.bool) if inv_keep is None else inv_keep
            assert int(keep.sum()) == int(inv_keep.sum())
            entries, sources = torch.arange(len(idx))[keep], torch.arange(len(inv))[inv_keep]
            assert torch.equal(inv[idx[keep]], entries) and inv_keep[idx[keep]].all()
            assert torch.equal(idx[inv[inv_keep]], sources) and keep[inv[inv_keep]].all()
        if shape.uspectra == 1:
            assert (lay.is_tok | lay.is_peak).all() and lay.up_valid.all()
            assert shape.uspectra + shape.upeaks == lay.N
    swap = Query(64, 1, 8, 16, N_ADDUCTS, 4).rot_swap
    assert torch.equal(swap[swap], torch.arange(len(swap)))


def test_injective_gathers_equal_plain_indexing(monkeypatch):
    """Q with its gathers' backward as gathers by the inverse equals Q with autograd's plain indexing, forward and
    every parameter's gradient, on the toy layouts (empty slots, padding, all-peak). A peak's head input is now
    exactly zero on padding peaks rather than a padding position's state, which every head masks."""
    def outputs(gather, v, shape):
        monkeypatch.setattr(query_module, "injective_gather", gather)
        net = perturbed(layers=2).train()
        o = run(net, v, shape)
        (o.z.square().sum() + o.du1.sum() + o.du2.sum() + o.dr.square().sum() + o.floor_shift.sum()
         + o.log_rho.sum() + o.gate.square().sum() + o.state.square().sum()).backward()
        return o, {n: p.grad for n, p in net.named_parameters()}

    real = query_module.injective_gather
    for v, shape in toy_layouts():
        (a, ga), (b, gb) = outputs(real, v, shape), outputs(plain_gather, v, shape)
        for f, x, y in zip(a._fields, a, b, strict=True):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=0, msg=f)
        for n, g in ga.items():
            torch.testing.assert_close(g, gb[n], atol=1e-6, rtol=1e-6, msg=n)


def scatters(net, v, shape) -> list[str]:
    """The source lines of the scatters (index_put, index_add) in Q's AOT backward graph, traced on the CPU."""
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.aot_autograd import make_boxed_func

    graphs = {}

    def keep(name):
        def compiler(gm, _):
            graphs[name] = gm
            return make_boxed_func(gm.forward)
        return compiler

    torch._dynamo.reset()
    f = torch.compile(net, backend=aot_autograd(fw_compiler=keep("fw"), bw_compiler=keep("bw")), fullgraph=True,
                      dynamic=False)
    o = f(v, shape, spectrum_index(v, shape))
    (o.z.sum() + o.du1.sum() + o.gate.sum() + o.state.sum()).backward()
    torch._dynamo.reset()
    lines = []
    for n in graphs["bw"].graph.nodes:
        if n.op == "call_function" and re.search(r"index_put|index_add", str(n.target)):
            code = [x.strip() for x in n.meta.get("stack_trace", "").splitlines() if x.strip().strip("^~ ")]
            lines.append(code[-1])
    return lines


def test_backward_has_no_scatter_from_the_layout_gathers(monkeypatch):
    """Q's AOT backward graph holds no scatter from the sequence assembly, rotate or the token and peak reads: what
    is left is z[qi], a many-to-one read (a query's latent to each of its slots) of a few rows. The plain-indexing
    reference shows that the check catches the scatters (one per gather: two for the assembly, two per block for
    rotate plus one for its key tokens, two for the heads)."""
    v, shape = toy_layouts()[0]
    layers = 2
    (left,) = scatters(perturbed(layers=layers).train(), v, shape)
    assert "z[qi]" in left
    monkeypatch.setattr(query_module, "injective_gather", plain_gather)
    assert len(scatters(perturbed(layers=layers).train(), v, shape)) == 1 + 2 + 3 * layers + 2
