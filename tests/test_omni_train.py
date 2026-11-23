"""`casmi.omni.train`: the ladder's flag sets, the control's optimiser sets and step against rung 1's (`KNet.optimizers`,
`KStep`), and end to end on the toy stores: the control arms reproduce rung 1's mle and full runs read for read, and
the matching arm (group units, donor matching) runs, is killed, and resumes bitwise."""

from __future__ import annotations

import dataclasses
import json
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)
from test_e2s_ktrain import kdirs, rank_case, toy  # noqa: F401
from test_omni import pair, rung1_name

from casmi.omni.train import LADDER, OConfig, parse

# Group units' flags (one stream: no phase B, the base read as the reference).
GROUP = {"units": "group", "matching": "donor", "phase_b": 0.0, "reference": "base"}
# The matching arm on the toy stores: group units (one stream, so no phase B and the base read as reference: its NLL
# is not the mle run's), donor matching, under the pair emission (no rung 2 network or kinetics edges on the toy).
TOY_MATCH = GROUP | {"arm": "full", "emission": "pair", "base_read": "read.npz", "members": 3, "cands": 8}


def test_ladder_is_cumulative_and_explicit_flags_win():
    assert LADDER["control-mle"] == {"arm": "mle"}
    assert LADDER["emission"] == {"arm": "full", "emission": "kinetics"}
    assert LADDER["omni"].items() >= {"units": "group", "matching": "donor", "readout": True, "query": True,
                                      "prior": "scalar", "phase_b": 0.0}.items()
    assert not any(LADDER[n].get("lattice") for n in LADDER)  # not before S's faster enumeration
    stage, cfg, _ = parse(["train", "--ladder", "omni", "--no-readout", "--rank-pairs", "7"])
    assert stage == "train" and cfg.name == "omni" and cfg.arm == "full" and cfg.matching == "donor"
    assert cfg.emission == "kinetics" and not cfg.readout and cfg.query and cfg.rank_pairs == 7
    _, cfg, _ = parse(["plan"])
    assert cfg == OConfig()  # no preset, no flag: the defaults (rung 1's full arm)
    _, cfg, _ = parse(["train", "--ladder", "control", "--alphas", "0.5,0"])
    assert cfg.alphas == (0.5, 0.0)


def test_a_length_is_given_in_steps_or_unit_epochs_never_both():
    """Each of `EPOCH_TWINS` is one length: given, a flag replaces its twin's preset; both given is an error."""
    _, cfg, _ = parse(["train", "--ladder", "omni", "--steps", "500", "--read-every", "100"])
    assert (cfg.steps, cfg.unit_epochs, cfg.read_every, cfg.read_epochs) == (500, 0.0, 100, 0.0)
    assert cfg.cull_epochs == 0.25  # the twin not given keeps the preset's
    _, cfg, _ = parse(["train", "--ladder", "omni", "--unit-epochs", "2"])
    assert cfg.unit_epochs == 2.0 and cfg.steps == OConfig().steps  # the plan sizes the steps (`OConfig.sized`)
    with pytest.raises(SystemExit):
        parse(["train", "--steps", "5", "--unit-epochs", "1"])
    for name in ("omni", "omni-control", "omni-list"):
        assert OConfig(**LADDER[name]).unit_epochs == 1.0
    with pytest.raises(ValueError, match="--no-likelihood"):
        OConfig(**LADDER["omni"] | {"likelihood": False, "diag_every": 10})
    with pytest.raises(ValueError, match="--no-likelihood"):
        OConfig(**LADDER["control"] | {"likelihood": False})  # rank units: stream A, always
    with pytest.raises(ValueError, match="one stream"):
        OConfig(**LADDER["omni"] | {"phase_b": 0.5})


def test_matching_weight_reports_the_guards_zero():
    from casmi.omni.train import matching_weight

    got = matching_weight(OConfig(arm="full"), [1500, 1700, 7800])
    assert got == {"steps": {"0.3": 1500, "0.1": 1700, "0.0": 7800}, "combined_steps": 11000, "zero_share": 7800 / 11000}
    assert matching_weight(OConfig(arm="mle"), [0, 0, 0]) is None


def _trace(rr, nll):
    """A `cull_trace` of four queries (two e180), each with one guard spectrum."""
    return {"rr": np.asarray(rr, float), "nll": np.asarray(nll, float), "e180": np.array([1, 1, 0, 0], bool),
            "nll_q": np.arange(4)}


def test_cull_lines_each_need_two_reads_and_wait_for_cull_after():
    """Each autocull line (`train.cull`) fires on its second consecutive read from `cull_after` on, and not at all
    with the cull off; the sel-below and NLL lines hold while the read moves back by over `cull_trend_se` SE of its
    paired difference from the read before; the gain line pairs sel with two reads before, and fires when the gain is
    under `cull_gain` by over `cull_trend_se` SE."""
    from casmi.omni.train import CULL_STATE, cull

    def summ(vs=(0.0, 0.01), excess=0.0, own=0.02, swap=0.0):
        return {"sel": {"sel": 0.5, "lambda_halves": [0.0, 0.0]}, "vs_ref": {"sel": {"mean": vs[0], "se": vs[1]}},
                "nll": {"guard": {"excess": excess, "tol": 0.01, "se": 0.001}},
                "s1": {"all": {"own_vs_ref": {"rr": {"mean": own}}}}, "swap_gate": {"gain": swap}}

    rising = lambda step: _trace(np.array([0.1, 0.3, 0.2, 0.4]) * step, [5.0 - step] * 4)  # noqa: E731
    # Neither: sel gains 0.004 a read (SE 0.021: not rising, nor a stall), NLL moves 0 (SE > 0: not falling).
    noisy = lambda step: _trace(0.5 + np.array([0.034, -0.026, 0.034, -0.026]) * step,  # noqa: E731
                                1.0 + np.array([0.1, -0.1, 0.1, -0.1]) * step)

    def verdicts(reads, trace=noisy, **flags):
        cfg, c = OConfig(**LADDER["omni"] | {"cull_epochs": 0.0, "cull_after": 3} | flags), json.loads(json.dumps(CULL_STATE))
        return [cull(cfg, c, step, summ(**kw), trace(step)) for step, kw in reads]

    assert verdicts([(s, {}) for s in range(1, 7)], trace=rising) == [None] * 6
    low = {"vs": (-0.05, 0.01)}  # 5 SE below
    got = verdicts([(1, low), (2, low), (3, {}), (4, low), (5, low)])
    assert got[:4] == [None] * 4 and got[4].startswith("sel below")  # reads before cull_after do not count
    assert verdicts([(3, low), (4, low), (5, low)], trace=rising) == [None] * 3  # below, but rising
    assert verdicts([(3, low), (4, low)], cull=False) == [None, None]
    over = {"excess": 0.02}
    got = verdicts([(3, over), (4, over)])
    assert got == [None, "NLL excess over tol + 2 SE at two consecutive reads, not falling"]
    assert verdicts([(3, over), (4, over)], trace=rising) == [None, None]  # over, but falling
    assert verdicts([(3, {"excess": 0.011}), (4, {"excess": 0.011})]) == [None, None]  # within tol + 2 SE
    got = verdicts([(3, {"swap": 0.01}), (4, {"swap": 0.01}), (5, {"own": -0.01, "swap": 1.0})], trace=rising)
    assert got == [None, "swap share of the own-spectra gain over 1/3 at two consecutive reads", None]

    # The gain line: sel's paired gain since two reads before, under cull_gain by over 1 SE. Two of the four queries
    # move by d, one in each half: a gain of d / 2 with an SE of |d| / (2 sqrt 2).
    cfg, c = OConfig(**LADDER["omni"] | {"cull_epochs": 0.0, "cull_after": 3}), json.loads(json.dumps(CULL_STATE))
    gained = lambda d: _trace([0.5 + d, 0.5, 0.5 + d, 0.5], [1.0] * 4)  # noqa: E731
    got = [cull(cfg, c, s, summ(), gained(d)) for s, d in ((3, 0.0), (4, 0.0), (5, -0.005))]
    assert got[:2] == [None, None] and got[2] == "sel gained under 0.003 by over 1.0 SE over two reads"
    assert c["trend"]["vs_two_before"]["sel"] == pytest.approx({"mean": -0.0025, "se": 0.005 / 8**0.5})
    c = json.loads(json.dumps(CULL_STATE))
    # +0.002 is under 0.003, but within 1 SE (0.0014) of it: not a stall the reads can tell from noise.
    assert [cull(cfg, c, s, summ(), gained(d)) for s, d in ((3, 0.0), (4, 0.0), (5, 0.004))] == [None] * 3
    # A half of one query has no SE: the gain line judges the gain alone, the guards fire as without a trend.
    one = lambda rr, nll: {"rr": np.asarray(rr, float), "nll": np.asarray(nll, float),  # noqa: E731
                           "e180": np.array([1, 0, 0], bool), "nll_q": np.arange(3)}
    c = json.loads(json.dumps(CULL_STATE))
    got = [cull(cfg, c, s, summ(), one([0.5, 0.5, 0.6], [1.0] * 3)) for s in (3, 4, 5)]
    assert np.isnan(c["trend"]["vs_two_before"]["sel"]["se"]) and got == [None, None, got[2]]
    assert got[2] == "sel gained under 0.003 by over 1.0 SE over two reads"
    c = json.loads(json.dumps(CULL_STATE))
    rise = [cull(cfg, c, s, summ(vs=(-0.05, 0.01)), one([0.1 * s, 0.5, 0.6], [1.0] * 3)) for s in (3, 4)]
    assert rise[1].startswith("sel below")  # rising by 0.05, but with no SE: not shown to be rising
    assert len(c["trail"]) == 2


def test_bench_steady_is_weighted_by_wall_time():
    from casmi.omni.train import steady

    w = lambda ms, n, idle, wait, first=False, cos=False: {  # noqa: E731
        "ms_per_step": ms, "steps": n, "gpu_idle": idle, "loader_wait": wait, "first_window": first} | (
        {"grad_cos": 0.5} if cos else {})
    got = steady([w(5000.0, 9, 0.9, 0.9, first=True), w(40.0, 99, 0.0, 0.5), w(140.0, 1, 0.1, 0.0, cos=True)])
    assert got["steps"] == 100 and got["ms_per_step"] == pytest.approx((40 * 99 + 140) / 100)
    assert got["ms_per_plain_step"] == 40.0
    assert got["gpu_idle"] == pytest.approx(14 / (40 * 99 + 140)) and got["loader_wait"] == pytest.approx(
        0.5 * 40 * 99 / (40 * 99 + 140))


def test_profile_attributes_each_parts_forward_and_backward():
    """`attribute` under `part_scopes` (CPU time: the CPU profiler): the forward and the backward of each part land
    on that part, the optimiser on its scope, and a part's ops once each."""
    from torch import nn
    from torch.autograd import DeviceType
    from torch.autograd.profiler_util import FunctionEvent
    from torch.profiler import ProfilerActivity, profile, record_function

    from casmi.omni.train import SCOPE, attribute, part_scopes

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.structure, self.query = nn.Linear(32, 512), nn.Linear(512, 8)

        def forward(self, x):
            return self.query(torch.relu(self.structure(x)))

    net, x = Net(), torch.randn(256, 32)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    with part_scopes(net), profile(activities=[ProfilerActivity.CPU]) as prof:
        with record_function(SCOPE + "loss"):
            loss = net(x).square().mean()
        with record_function(SCOPE + "backward"):
            loss.backward()
        with record_function(SCOPE + "optimiser"):
            opt.step()
    parts = attribute(prof.events(), "self_cpu_time_total")
    # A device event (a kernel: its launching op's self time holds it already) is not counted again.
    kernel = FunctionEvent(id=10**9, name="kernel", thread=0, start_us=0, end_us=1e6, device_type=DeviceType.CUDA)
    assert attribute([*prof.events(), kernel], "self_cpu_time_total") == parts
    assert {"fwd:S", "bwd:S", "fwd:Q", "bwd:Q", "fwd:loss", "bwd:loss", "optimiser"} <= set(parts), parts
    assert all(v >= 0 for v in parts.values())
    total = sum(e.self_cpu_time_total for e in prof.events()) / 1e3
    assert sum(parts.values()) == pytest.approx(total)
    assert not net.structure._forward_hooks and not net.structure._forward_pre_hooks  # removed on exit
    # Kernels by name land on the part of the op that launched them, keyed "op | kernel", in ms.
    from casmi.omni.train import _parts_of, kernels_by_part

    events = prof.events()
    assert kernels_by_part(events) == {}  # the CPU profiler records no kernels
    (op, _), *_ = [(e, p) for e, p in _parts_of(events) if p == "bwd:Q"]
    op.append_kernel("index_put_kernel", 0, 1500.0)
    op.append_kernel("index_put_kernel", 0, 500.0)
    assert kernels_by_part(events) == {"bwd:Q": {f"{op.name} | index_put_kernel": pytest.approx(2.0)}}


_CACHE_PROBE = """
import json, sys
import torch
from casmi.omni.train import _Bypasses, compile_record
_Bypasses.installed()
class F(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * {A}
    @staticmethod
    def backward(ctx, g):
        return g * {K}
torch.manual_seed(0)
x = torch.randn(8, requires_grad=True)
y = torch.compile(lambda x: F.apply(x).sin())(x)
y.sum().backward()
right = torch.allclose(y, torch.sin({A} * x)) and torch.allclose(x.grad, {K} * torch.cos({A} * x))
print(json.dumps({"caches": compile_record()["caches"], "right": right}))
"""


def test_compile_cache_holds_custom_autograd_functions_and_misses_on_their_edit(tmp_path):
    """A graph with an `autograd.Function` (`_Bypasses.installed`) is cached: a second process hits; one whose
    function's backward differs, and one whose forward differs, each misses and computes its own output and
    gradient; the first's entry hits again (CPU, inductor's C++ backend, a fresh cache directory)."""
    import os
    import subprocess
    import sys

    env = os.environ | {"TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "cache"), "CUDA_VISIBLE_DEVICES": "",
                        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def run(a, k):
        code = _CACHE_PROBE.replace("{A}", str(a)).replace("{K}", str(k))
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        return json.loads(out.stdout.strip().splitlines()[-1])

    first, again, backward, forward, back = run(2, 3), run(2, 3), run(2, 4), run(5, 3), run(2, 3)
    assert all(r["right"] for r in (first, again, backward, forward, back))
    assert first["caches"].get("autograd_cache_saved") and "autograd_cache_bypass" not in first["caches"]
    assert again["caches"].get("autograd_cache_hit") == 1 and back["caches"].get("autograd_cache_hit") == 1
    assert backward["caches"].get("autograd_cache_miss") == 1 and forward["caches"].get("autograd_cache_miss") == 1


def test_config_refuses_what_is_not_built():
    with pytest.raises(ValueError, match="group units"):
        OConfig(matching="donor")
    with pytest.raises(ValueError, match="edit"):
        OConfig(edit=True)
    with pytest.raises(ValueError, match="unit_members"):
        OConfig(unit_members="l")
    from casmi.forward.model import ForwardConfig

    mc = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=3)
    assert OConfig().omni(mc).prior == "head"
    assert OConfig(arm="mle").omni(mc).prior == "none" and OConfig(prior="scalar").omni(mc).prior == "none"


def test_kinetics_counts_are_rung2s_plus_prepares(tmp_path):
    """Under the kinetics emission the mle arm reads rung 2's count as it is (training and reads, its window cap); a
    full arm's training counts are `prepare`'s (rung 2's lacks the lists); the pair emission keeps rung 1's. Per-query
    reads take ksel's from `prepare_read_edges` (plus the full reads' window rows under donor spectra), beside the
    count it tops up; their widest window widens the cap as the training instances' does."""
    from casmi.omni.train import EDGES, EDGES_KINETICS, OmniReader

    d = tmp_path / "kin"
    d.mkdir()
    (d / "count.json").write_text(json.dumps({"hits": 7}))
    (tmp_path / "prepare.json").write_text(json.dumps({"hits": 3}))
    mle = OConfig(arm="mle", emission="kinetics", edges_dir=str(d), base_dir=str(tmp_path))
    assert mle.edges_path() == d / "kgroups.npz" and mle.read_edges() == (d / "kgroups.npz", d / "ksel.npz")
    assert mle.hits() == 7
    full = dataclasses.replace(mle, arm="full")
    assert full.edges_path() == EDGES_KINETICS and dataclasses.replace(full, **GROUP).edges_path() == EDGES_KINETICS
    assert dataclasses.replace(full, read_layout="query").read_edges() == (d / "kgroups.npz", d / "ksel_query.npz")
    pair_ = OConfig(base_dir=str(tmp_path), groups=str(tmp_path), sel=str(tmp_path / "sel"))
    assert pair_.read_edges() == (tmp_path / "edges.npz", tmp_path / "sel/edges.npz")
    assert pair_.hits() == 3 and pair_.edges_path() == tmp_path / "edges.npz"
    np.savez(tmp_path / "edges.npz", widest=np.int64(5))  # training instances wider than the reads': the wider
    assert pair_.hits() == 5
    query = dataclasses.replace(pair_, read_layout="query")
    assert query.read_edges()[1] == tmp_path / "sel/edges_query.npz"
    (tmp_path / "sel").mkdir()
    np.savez(tmp_path / "sel/edges_query.npz", widest=np.int64(9))  # a donor read's window wider still
    assert query.hits() == 9 and pair_.hits() == 5  # instance reads never read it
    assert dataclasses.replace(pair_, **GROUP).edges_path() == EDGES
    with pytest.raises(ValueError, match="per query"):  # Q and R read per query (`QueryReader`)
        dataclasses.replace(mle, query=True)
    with pytest.raises(ValueError, match="QueryReader"):
        OmniReader.check(dataclasses.replace(mle, query=True, read_layout="query"))
    assert dataclasses.replace(mle, lattice_dir=str(d)).lattice_paths() == (d / "kgroups.npz", d / "ksel.npz")


def test_control_trains_knets_two_sides_in_the_right_steps(toy):  # noqa: F811
    """Every switch off, a combined step trains "core" and "prior" (`KStep`'s two sides) and an NLL-only step "core"
    alone; with R on, the combined step adds R's sets and the NLL-only step still trains "core" alone."""
    from casmi.forward.train import TrainConfig
    from casmi.omni.contracts import OmniShape
    from casmi.omni.model import OmniConfig, OmniModel
    from casmi.omni.train import step_sets

    _, _, _, n_adducts = toy
    net, omni = pair(n_adducts)
    tcfg = TrainConfig(model=net.f.cfg, optimizer="normuon")
    shape, *_ = rank_case(toy)
    comb, only = OmniShape(**dataclasses.asdict(shape)), OmniShape(**dataclasses.asdict(shape) | {"units": 0})
    ps, opts = omni.param_sets(), omni.optimizers(tcfg)
    assert [k for k, _, _ in step_sets(ps, opts, comb)] == ["core", "prior"]
    assert [k for k, _, _ in step_sets(ps, opts, only)] == ["core"]
    f_opts, p_opts = net.optimizers(tcfg)
    assert [type(o).__name__ for o in opts["core"]] == [type(o).__name__ for o in f_opts]
    assert len(opts["prior"]) == len(p_opts)
    # R reads the kinetics emission's edge table: a kinetics model (two adducts named; the shapes are not run).
    kin = dataclasses.replace(net.f.cfg, n_adducts=2, noise_gate="peak", noise_dim=16)
    r = OmniModel(OmniConfig(kin, emission="kinetics", adducts=("[M+H]+", "[M-H]-"), query=True, readout=True,
                             matching="donor", prior="head", prior_hidden=16))
    ps = r.param_sets()
    sets = [k for k, _, _ in step_sets(ps, r.optimizers(tcfg), comb)]
    r_sets = {k for k, p in ps.items() if p.losses == {"units"}} - {"prior"}  # R's side (and Q's state projection)
    assert r_sets and sets[0] == "core" and set(sets[1:-1]) == r_sets and sets[-1] == "prior"
    assert [k for k, _, _ in step_sets(ps, r.optimizers(tcfg), only)] == ["core"]


def _kin_checkpoint(path, cfg, adducts, seed=1):
    """A rung 2 kinetics checkpoint as `ktrain` writes it (`KNet`'s forward model under `f.`, its library weights
    with it), from a Q-off kinetics omni model's S and E (perturbed: zero-initialised outputs would hide a miss)."""
    from casmi.omni.model import OmniConfig, OmniModel

    torch.manual_seed(seed)
    src = OmniModel(OmniConfig(cfg, emission="kinetics", adducts=adducts, prior="none"))
    for p in src.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    f = {f"f.{k}": t for k, t in src.structure.encoder.state_dict().items()}
    f |= {f"f.kinetics.{k}": t for k, t in src.structure.rows.state_dict().items()}
    f |= {f"f.{k}": t for k, t in src.emission.state_dict().items()}
    lib = {"f.cond.lib.weight": torch.randn(3, cfg.d_model), "f.acquisition.r_lib": torch.randn(3),
           "f.acquisition.log_t_lib": torch.randn(3)}
    torch.save({"model": f | lib, "weights": "ema", "step": 7, "config": {},
                "model_config": dataclasses.asdict(cfg) | {"library": True, "head": "kinetics", "adducts": adducts}}, path)
    return src


def test_load_kinetics_takes_s_and_e_strictly_and_leaves_q_and_r_fresh(tmp_path):
    """`load_kinetics`: S's encoder and rows and E (with Q off, its own gate too) hold the checkpoint's weights; with
    Q on the checkpoint's gate is dropped and Q, R keep the draws a fresh model of the seed has; the library's weights
    are dropped in both. A stray key, a part's missing key, another trunk or other adducts refuse."""
    from casmi.forward.model import ForwardConfig
    from casmi.omni.model import OmniConfig, OmniModel
    from casmi.omni.train import load_kinetics

    adducts = ("[M+H]+", "[M-H]-")
    cfg = ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=2, noise_gate="peak", noise_dim=16,
                        library=False)
    path = tmp_path / "ema_7.pt"
    src = _kin_checkpoint(path, cfg, adducts)
    want = {**{f"structure.{k}": t for k, t in src.structure.state_dict().items()},
            **{f"emission.{k}": t for k, t in src.emission.state_dict().items()}}

    def fresh(**kw):
        torch.manual_seed(0)
        return OmniModel(OmniConfig(cfg, emission="kinetics", adducts=adducts, prior="none", **kw))

    off = fresh()
    rec = load_kinetics(off, path)
    assert rec["step"] == 7 and set(rec["dropped"]) == {"cond.lib.weight", "acquisition.r_lib", "acquisition.log_t_lib"}
    assert off.emission.cond is not None and set(off.state_dict()) == set(want)
    for k, v in off.state_dict().items():
        torch.testing.assert_close(v, want[k], rtol=0, atol=0, msg=k)

    on_kw = {"query": True, "readout": True, "matching": "donor"}
    on, ref = fresh(**on_kw), fresh(**on_kw).state_dict()
    rec = load_kinetics(on, path)
    assert any(k.startswith("cond.") and "lib" not in k for k in rec["dropped"])
    assert any(k.startswith("peak_noise.") for k in rec["dropped"])
    for k, v in on.state_dict().items():
        torch.testing.assert_close(v, want[k] if k in want else ref[k], rtol=0, atol=0, msg=k)
    assert any(k.startswith("query.") for k in ref) and any(k.startswith("readout.") for k in ref)

    ck = torch.load(path, weights_only=False)
    cases = {"keys of no part": {**ck, "model": ck["model"] | {"f.bogus": torch.zeros(1)}},
             "missing": {**ck, "model": {k: t for k, t in ck["model"].items() if not k.startswith("f.kinetics.")}},
             "another trunk": {**ck, "model_config": ck["model_config"] | {"d_pair": 16}},
             "not a kinetics network": {**ck, "model_config": ck["model_config"] | {"adducts": adducts[::-1]}}}
    for match, bad in cases.items():
        torch.save(bad, tmp_path / "bad.pt")
        with pytest.raises(ValueError, match=match):
            load_kinetics(fresh(), tmp_path / "bad.pt")


def _kin_run(tmp_path, cfg, adducts, step, steps=10, epoch=3):
    """`_kin_checkpoint` at `step` in a rung 2 run directory: its config.json (steps, train fields) and plan.json."""
    run = tmp_path / "kin"
    run.mkdir(exist_ok=True)
    train = {"lr": 4e-4, "muon_lr": 5e-3, "weight_decay": 0.05, "muon_wd": 0.05, "optimizer": "normuon",
             "ema_epochs": 0.5, "warmup_epochs": 1.0, "min_lr_frac": 0.05}
    (run / "config.json").write_text(json.dumps({"steps": steps, "train": train}))
    (run / "plan.json").write_text(json.dumps({"nll": {"steps_per_epoch_a": epoch}}))
    path = run / f"ema_{step}.pt"
    _kin_checkpoint(path, cfg, adducts)
    ck = torch.load(path, weights_only=False)
    torch.save(ck | {"step": step}, path)
    return path, train


def test_warm_start_groups_and_schedule(tmp_path):
    """The warm start's optimisers (`warm_optimizers`): every parameter `load_kinetics` fills sits in a group marked
    warm and based at the checkpoint's last rates (`kinetics_lr`: NorMuon's matrices at its muon_lr, the rest at its
    lr), every other (Q, R) in an unmarked group at the run's; `set_lrs` then gives the loaded groups
    `warm_lr_scale` (from the checkpoint's rate, up to the multiple over the warm-up, cosine back to it at the end)
    and the fresh ones the run's schedule, at steps 0, 100, 700 and the last."""
    import math

    from casmi.forward.model import ForwardConfig
    from casmi.forward.train import TrainConfig
    from casmi.omni.model import OmniConfig, OmniModel
    from casmi.omni.train import (
        kinetics_lr,
        kinetics_parts,
        load_kinetics,
        lr_at,
        set_lrs,
        warm_lr_scale,
        warm_optimizers,
    )
    from casmi.optim import Muon

    adducts = ("[M+H]+", "[M-H]-")
    cfg = ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=2, noise_gate="peak", noise_dim=16,
                        library=False)
    path, train = _kin_run(tmp_path, cfg, adducts, step=7)
    kin = kinetics_lr(path)
    scale = lr_at(6, 10, 3, TrainConfig(model=cfg, lr=train["lr"], min_lr_frac=train["min_lr_frac"])) / train["lr"]
    assert kin == pytest.approx({"lr": 4e-4 * scale, "muon_lr": 5e-3 * scale, "scale": scale})
    # A run's last checkpoint took its last step at the floor (min_lr_frac), as kin's ema_16400 did.
    last = kinetics_lr(_kin_run(tmp_path, cfg, adducts, step=2000, steps=2000)[0])
    assert last["scale"] == pytest.approx(0.05, abs=1e-6) and last["lr"] == pytest.approx(2e-5, rel=1e-4)

    torch.manual_seed(0)
    net = OmniModel(OmniConfig(cfg, emission="kinetics", adducts=adducts, prior="none", query=True, readout=True,
                               matching="donor"))
    load_kinetics(net, path)
    tcfg = TrainConfig(model=cfg, optimizer="normuon", lr=1e-3, muon_lr=2e-2, min_lr_frac=0.1)
    opts = [o for os in warm_optimizers(net, tcfg, kin).values() for o in os]
    loaded = {id(p) for _, m in kinetics_parts(net).values() for p in m.parameters()}
    fresh = {id(p) for m in (net.query, net.readout) for p in m.parameters()}
    assert loaded and fresh and not loaded & fresh
    seen = []
    for o in opts:
        for g in o.param_groups:
            ids = [id(p) for p in g["params"]]
            seen += ids
            assert set(ids) <= (loaded if g["warm"] else set(seen) - loaded)
            muon = isinstance(o, Muon)
            want = (kin["muon_lr"] if muon else kin["lr"]) if g["warm"] else (tcfg.muon_lr if muon else tcfg.lr)
            assert g["base_lr"] == pytest.approx(want)
    assert len(seen) == len(set(seen)) and set(seen) == {id(p) for p in net.parameters()}
    assert any(g["warm"] for o in opts for g in o.param_groups if isinstance(o, Muon))

    total, warmup, mult = 4000, 694, 4.0
    want_warm = {0: 1.03, 100: 4.0, 700: 1 + 1.5 * (1 + math.cos(math.pi * 600 / 3900)), total - 1: 1.0}
    for step, w in want_warm.items():
        f = lr_at(step, total, warmup, tcfg) / tcfg.lr
        assert warm_lr_scale(step, total, 100, mult) == pytest.approx(w, abs=1e-5)
        set_lrs(opts, f, warm_lr_scale(step, total, 100, mult))
        for o in opts:
            for g in o.param_groups:
                assert float(g["lr"]) == pytest.approx(g["base_lr"] * (w if g["warm"] else f), rel=1e-6, abs=1e-12)
    assert warm_lr_scale(99, total, 100, mult) == pytest.approx(4.0)  # the multiple at the warm-up's end

    # A resume (`Run.load`) from a checkpoint saved before the marks: the loaded groups are the saved ones, the marks
    # this run's again.
    from types import SimpleNamespace

    from casmi.omni.train import Run

    marks = [g["warm"] for o in opts for g in o.param_groups]
    old = []
    for o in opts:
        sd = o.state_dict()
        old.append(sd | {"param_groups": [{k: v for k, v in g.items() if k != "warm"} for g in sd["param_groups"]]})
    Run.load(SimpleNamespace(net=net, all_opts=opts, emas={}), {"model": net.state_dict(), "opts": old, "emas": [],
                                                                 "state": {}})
    assert [g["warm"] for o in opts for g in o.param_groups] == marks
    set_lrs(opts, 1.0, 1.0)

    plain = [o for os in warm_optimizers(net, tcfg, None).values() for o in os]  # no warm start: no warm group
    assert not any(g["warm"] for o in plain for g in o.param_groups)

    # Fast parameters (`OConfig.fast_params`): AdamW groups of their own, undecayed, at the factor times the rate
    # they had (the warm start's for a loaded one); a NorMuon matrix or an unknown name is refused.
    names = ["emission.acquisition.floor", "emission.acquisition.log_detect", "emission.acquisition.log_t_domain"]
    named = dict(net.named_parameters())
    fast = [o for os in warm_optimizers(net, tcfg, kin, dict.fromkeys(names, 10.0)).values() for o in os]
    for n in names:
        g = next(g for o in fast for g in o.param_groups if any(q is named[n] for q in g["params"]))
        assert {id(q) for q in g["params"]} <= {id(named[m]) for m in names}
        assert g["warm"] and g["weight_decay"] == 0 and g["base_lr"] == pytest.approx(10 * kin["lr"])
    with pytest.raises(ValueError, match="not one of"):
        warm_optimizers(net, tcfg, kin, {"emission.nope": 10.0})
    matrix = next(n for n, q in net.named_parameters() if any(q is h for ps in net.param_sets().values() for h in ps.hidden))
    with pytest.raises(ValueError, match="NorMuon"):
        warm_optimizers(net, tcfg, kin, {matrix: 10.0})


def test_warm_lr_needs_init():
    with pytest.raises(ValueError, match="warm_lr_mult"):
        OConfig(**(LADDER["omni"] | {"init": ""}))
    with pytest.raises(ValueError, match="warm_lr_mult"):
        OConfig(**(LADDER["omni"] | {"warm_lr_mult": 0.5}))
    assert OConfig(**LADDER["omni"] | {"init": "", "warm_lr_mult": 0.0}).warm_lr_mult == 0  # fresh: the run's schedule


def test_rung_2s_kin_checkpoint_loads_into_the_whole_model():
    """rung 2's kin checkpoint (`LADDER["omni"]`'s `init`) loads into the whole model's network as the run
    builds it: every S and E key, nothing dropped but the library's and the gate Q replaces."""
    from casmi.e2s import ktrain
    from casmi.forward.score import load_model
    from casmi.omni.model import OmniModel
    from casmi.omni.train import KIN_LIBRARY, kinetics_adducts, kinetics_lr, load_kinetics

    cfg = OConfig(**LADDER["omni"])
    if not Path(cfg.init).exists() or not ktrain.FWD_V2.exists() or not cfg.base_path().exists():
        pytest.skip("needs rung 2's kin run and the fwd-v2 checkpoint")
    _, tcfg = load_model(ktrain.FWD_V2, torch.device("cpu"))
    model = cfg.model(tcfg.model)
    net = OmniModel(cfg.omni(model, kinetics_adducts(cfg, model)))
    rec = load_kinetics(net, Path(cfg.init))
    assert rec["step"] == 16_400 and rec["weights"] == "ema"
    assert all(k.startswith((*KIN_LIBRARY, "cond.", "peak_noise.")) for k in rec["dropped"])
    assert rec["loaded"]["encoder"] and rec["loaded"]["rows"] and rec["loaded"]["emission"]
    assert kinetics_lr(Path(cfg.init)) == pytest.approx({"lr": 2e-5, "muon_lr": 2.5e-4, "scale": 0.05}, rel=1e-6)


# ------------------------------------------------------------------------------------------------------- GPU


def _eager(loss: torch.nn.Module):
    """A static loss as `compile_static` serves it (host admission before its tensor body, every call), uncompiled."""
    from casmi.cuda_graph import _GuardedStaticForward, _static_forward_parts

    parts = _static_forward_parts(loss)
    return loss if parts is None else _GuardedStaticForward(*parts)


@pytest.mark.gpu
def test_control_step_is_kstep(toy, deterministic, monkeypatch):  # noqa: F811
    """`OmniStep` with every switch off against `KStep`, from the same weights, with the real optimisers (NorMuon,
    AdamW, the prior's AdamW) and averages: captured steps on a combined batch, then on an NLL-only batch (the prior
    and its average frozen), deterministic kernels. The weights, the averages and the totals agree bitwise. The losses
    run eager under capture (`_eager`): the pairing is the steps' logic. The trainer's compiled loss is
    `test_omni_model_with_readout_on_the_gpu`'s; four compiles here cost most of this test's 44 s warm."""
    import torch._inductor.config

    from casmi.cuda_graph import StaticBatch
    from casmi.e2s.ktrain import TOTALS as K_TOTALS
    from casmi.e2s.ktrain import KCollator, KLoss, KShape, KStep
    from casmi.forward.train import TrainConfig
    from casmi.omni.contracts import OmniShape
    from casmi.omni.model import OmniLoss
    from casmi.omni.train import TOTALS, GradNorms, OmniStep, Totals
    from casmi.training import EMA

    monkeypatch.setattr(torch._inductor.config, "deterministic", True)
    store, ps, g, n_adducts = toy
    shape, nll, rank, _ = rank_case(toy)
    nll_shape = KShape(**{**dataclasses.asdict(shape), "units": 0})
    comb = KCollator(store, ps, shape, g)(nll, rank)["buf"].cuda()
    only = KCollator(store, ps, nll_shape, g)(nll)["buf"].cuda()
    net, omni = pair(n_adducts)
    net, omni = net.cuda(), omni.cuda()
    tcfg = TrainConfig(model=net.f.cfg, optimizer="normuon")
    dev = torch.device("cuda")

    f_opts, p_opts = net.optimizers(tcfg)
    k_emas = [EMA(list(net.f.parameters()), 0.9), EMA(list(net.prior.parameters()), 0.9)]
    k_alpha = torch.tensor(0.3, device=dev)
    ka = KStep(net, _eager(KLoss(net, shape, 4)), (f_opts, p_opts), k_emas, StaticBatch(shape, dev), 3.0, 3.0,
               k_alpha, warmup=1)
    kb = KStep(net, _eager(KLoss(net, nll_shape, 4)), (f_opts, []), k_emas[:1], StaticBatch(nll_shape, dev), 3.0,
               3.0, k_alpha, warmup=1, pool=lambda: ka.graph_pool())

    ps, sets = omni.param_sets(), omni.optimizers(tcfg)
    assert list(ps) == ["core", "prior"]
    params = {k: p.params for k, p in ps.items()}
    o_emas = {k: EMA(params[k], 0.9) for k in ps}
    o_alpha = torch.tensor(0.3, device=dev)
    os_, on_ = OmniShape(**dataclasses.asdict(shape)), OmniShape(**dataclasses.asdict(nll_shape))
    norms = GradNorms.of(omni, ps)  # per-step norm rows beside the totals: the step stays KStep's bitwise
    oa = OmniStep(_eager(OmniLoss(omni, os_, 4)), [(s, sets[s], params[s]) for s in ("core", "prior")],
                  [o_emas["core"], o_emas["prior"]], StaticBatch(os_, dev), 3.0, 3.0, o_alpha, totals=Totals(dev, norms, 8),
                  warmup=1)
    ob = OmniStep(_eager(OmniLoss(omni, on_, 4)), [("core", sets["core"], params["core"])], [o_emas["core"]],
                  StaticBatch(on_, dev), 3.0, 3.0, o_alpha, totals=Totals(dev, norms, 8), warmup=1,
                  pool=lambda: oa.graph_pool())

    for i in range(6):
        for step, buf in ((ka, comb), (oa, comb)) if i < 4 else ((kb, only), (ob, only)):
            step(buf)
        if i == 2:
            k_alpha.fill_(2.0), o_alpha.fill_(2.0)
    ref = dict(net.named_parameters())
    for n, p in omni.named_parameters():
        assert torch.equal(p, ref[rung1_name(n)]), n
    for (a, b) in ((o_emas["core"], k_emas[0]), (o_emas["prior"], k_emas[1])):
        name = {id(p): rung1_name(n) for n, p in omni.named_parameters()}
        kname = {id(p): n for n, p in net.named_parameters()}
        got = {name[id(p)]: x for p, x in zip(a.params, a.avg, strict=True)}
        want = {kname[id(p)]: x for p, x in zip(b.params, b.avg, strict=True)}
        assert got.keys() == want.keys() and all(torch.equal(got[k], want[k]) for k in got)
    for os_step, ks_step in ((oa, ka), (ob, kb)):
        o = dict(zip(TOTALS, os_step.totals.t.tolist(), strict=True))
        k = dict(zip(K_TOTALS, ks_step.totals.tolist(), strict=True))
        assert all(o[x] == k[x] for x in K_TOTALS), {x: (o[x], k[x]) for x in K_TOTALS if o[x] != k[x]}
        assert o["qce"] == 0 and o["readout_grad_norm"] == 0
    # The norm rows: one a step (eager warm-up, capture, replays), each set's the norm the clip read (their sum the
    # totals'), each set the root sum of its modules' squares; the NLL-only step trains no prior: NaN.
    col = {c: i for i, c in enumerate(norms.cols)}
    mods = {s: sorted({norms.group[id(q)] for q in params[s]}) for s in ("core", "prior")}
    assert not set(mods["core"]) & set(mods["prior"]) and len(mods["core"]) > 6
    for os_step, n, sets_on in ((oa, 4, ("core", "prior")), (ob, 2, ("core",))):
        tot, rows = os_step.totals.take_all()
        assert rows.shape == (n, len(norms.cols))
        for s in ("core", "prior"):
            x = rows[:, col[f"set/{s}"]]
            if s not in sets_on:
                assert np.isnan(x).all() and np.isnan(rows[:, mods[s]]).all()
                continue
            np.testing.assert_allclose(x.sum(), tot[{"core": "grad_norm", "prior": "prior_grad_norm"}[s]], rtol=1e-6)
            np.testing.assert_allclose(np.sqrt((rows[:, mods[s]].astype(np.float64) ** 2).sum(1)), x, rtol=1e-5)
        assert os_step.totals.take_all()[1].shape == (0, len(norms.cols))  # taken: the next window starts empty


@pytest.mark.gpu
@pytest.mark.slow(reason="7 training runs (2 rung 1, 5 omni), ~90 s warm / ~190 s cold: the run-level control pairing "
                  "and bitwise resume; the step-level pairing is test_control_step_is_kstep's, by default")
def test_control_and_matching_end_to_end(kdirs, deterministic, monkeypatch):  # noqa: F811
    """On the toy stores (`test_e2s_ktrain`'s end-to-end setup): rung 1's prepare, mle and full runs, without the
    library embedding (no omni arm has it: `ForwardConfig.library`); then omni's control-mle and control runs, which
    must read exactly what those rung 1 runs read at every read step (the same plan, batches, network, steps and
    reads); then omni's prepare (the group units' edges) and the matching arm (`TOY_MATCH`: group
    units in one stream, donor matching, pair emission), uninterrupted and killed at its read of step 20 then resumed, which must agree
    bitwise read for read. Deterministic kernels, as rung 1's test."""
    import torch._inductor.config

    from casmi.e2s import ktrain
    from casmi.omni import train as otrain

    monkeypatch.setattr(torch._inductor.config, "deterministic", True)
    kmodel = ktrain.KConfig.model  # rung 1 minus the library: the control's reference
    monkeypatch.setattr(ktrain.KConfig, "model", lambda self, b: dataclasses.replace(kmodel(self, b), library=False))
    root, groups, sel, fwd = kdirs
    base = dict(steps=41, phase_b=0.25, workers=2, spectra_per_mol=2, nll_pairs=8_000, rank_pairs=20_000,
                eval_pairs=20_000, count_pairs=20_000, read_every=10, diag_every=5, log_every=5, prior_hidden=16,
                kill_nll=1e9, kill_donor=1e9, groups=str(groups), sel=str(sel), fwd=str(fwd), base_dir=str(root / "base"),
                mle_dir=str(root / "mle"), exclude="")  # toy stores: no corpus panel to hold out
    reads = [10, 20, 30, 31, 40, 41]
    load = lambda d, f: [json.loads(x) for x in (root / d / f).read_text().splitlines()]  # noqa: E731
    raw = lambda d, s: dict(np.load(root / d / "reads" / f"{s}.npz"))  # noqa: E731
    if not (root / "base/prepare.json").exists():
        ktrain.prepare(ktrain.KConfig(arm="mle", **base))
    for arm in ("mle", "full"):
        if not (root / arm / "result.json").exists():
            ktrain.train(ktrain.KConfig(arm=arm, run_dir=str(root / arm), **base))

    for ladder, ref in (("control-mle", "mle"), ("control", "full")):
        run = f"omni_{ref}"
        # fp32 reads on, as the e2s reference's are by default: its reads are matched key for key.
        otrain.train(OConfig(**otrain.LADDER[ladder] | {"ladder": ladder, "run_dir": str(root / run),
                                                        "fp32_reads": True} | base))
        assert json.loads((root / run / "result.json").read_text())["status"] == "done"
        assert json.loads((root / run / "plan.json").read_text())["nll"] == json.loads(
            (root / ref / "plan.json").read_text())["nll"]
        assert [r["step"] for r in load(run, "reads.jsonl")] == reads
        la, lb = load(run, "log.jsonl"), load(ref, "log.jsonl")  # the steps first: a read differs after them
        for x, y in zip(la, lb, strict=True):
            for k in ("step", "nll", "ce", "prior_ce", "train_top1", "grad_norm", "prior_grad_norm", "alpha"):
                assert x[k] == y[k], (ladder, x["step"], k, x[k], y[k])
        for s in reads:
            a, b = raw(run, s), raw(ref, s)
            assert a.keys() == b.keys()
            for k in a.keys() - {"seconds"}:  # the read's wall time, not a number it computes
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"{ladder} read {s}: {k}")

    edges = root / "omni_edges.npz"
    match = TOY_MATCH | {"ladder": "matching", "edges": str(edges)}
    otrain.prepare(OConfig(**base | match))
    have, new = np.load(groups / "edges.npz"), np.load(edges)
    assert np.isin(have["keys"], new["keys"]).all() and len(new["keys"]) >= len(have["keys"])
    cfg = OConfig(**base | match | {"run_dir": str(root / "omni_match")})
    otrain.train(cfg)
    res = json.loads((root / "omni_match/result.json").read_text())
    assert res["status"] == "done", res
    plan = json.loads((root / "omni_match/plan.json").read_text())
    assert plan["units"]["members_k"] == 3 and plan["nll"]["members_a"] > 0  # the solo members, in the same steps
    log = load("omni_match", "log.jsonl")
    assert all(r["phase"] == "A" for r in log) and sum(r["steps"] for r in log) == 41  # one stream: no phase B
    # A step may hold no unit or no solo (both share its budget), and a gradient-cosine step logs alone: the windows
    # of several steps each hold both on the toy.
    windows = [r for r in log if r["steps"] > 1]
    assert all(r["ce"] > 0 and r["qce"] > 0 and r["prior_ce"] > 0 and r["nll"] > 0 and r["unit_nll"] > 0 for r in windows)
    assert all(r["raw_ce"] > 0 and 0 <= r["raw_top1"] <= 1 for r in windows)
    assert all(r["neg_bare_share"] == 0 for r in log)  # toy: all measured
    assert res["matching_weight"]["combined_steps"] == 41 and sum(res["matching_weight"]["steps"].values()) == 41
    assert sum("grad_cos" in r for r in log) == 9  # steps 0, 5, ..., 40
    match_reads = sorted(cfg.read_steps())
    assert [r["step"] for r in load("omni_match", "reads.jsonl")] == match_reads
    assert all(r["reference"] == "base" for r in load("omni_match", "reads.jsonl"))

    cut = dataclasses.replace(cfg, run_dir=str(root / "omni_match_r"), kill_nll=-1e9, kill_nll_after=0.45)
    otrain.train(cut)
    killed = json.loads((root / "omni_match_r/result.json").read_text())
    assert killed["status"] == "killed" and killed["step"] == 20
    otrain.train(dataclasses.replace(cut, kill_nll=1e9, resume=True), defer_read_warmup=True)
    resumed = json.loads((root / "omni_match_r/result.json").read_text())
    assert resumed["status"] == "done" and resumed["matching_weight"] == res["matching_weight"]
    for s in match_reads:
        a, b = raw("omni_match_r", s), raw("omni_match", s)
        assert a.keys() == b.keys()
        for k in a.keys() - {"seconds"}:
            np.testing.assert_array_equal(a[k], b[k], err_msg=f"resumed read {s}: {k}")
    ck = torch.load(root / "omni_match_r/ckpt.pt", map_location="cpu", weights_only=False)
    assert ck["state"]["step"] == 41 and len(ck["opts"]) == 3 and len(ck["emas"]) == 2


def _toy_base(kdirs):  # noqa: F811
    """The toy runs' shared flags, and rung 1's prepare and mle run (`test_control_and_matching_end_to_end`'s)."""
    from casmi.e2s import ktrain

    root, groups, sel, fwd = kdirs
    base = dict(steps=41, phase_b=0.25, workers=2, spectra_per_mol=2, nll_pairs=8_000, rank_pairs=20_000,
                eval_pairs=20_000, count_pairs=20_000, read_every=10, diag_every=5, log_every=5, prior_hidden=16,
                kill_nll=1e9, kill_donor=1e9, groups=str(groups), sel=str(sel), fwd=str(fwd), base_dir=str(root / "base"),
                mle_dir=str(root / "mle"), exclude="")  # toy stores: no corpus panel to hold out
    if not (root / "base/prepare.json").exists():
        ktrain.prepare(ktrain.KConfig(arm="mle", **base))
    return root, base


@pytest.mark.gpu
def test_query_reads_are_the_instance_reads_with_q_and_r_off(kdirs, deterministic, monkeypatch):  # noqa: F811
    """With Q and R off a cell's score is rung 1's plain sum, so the per-query layout (`QueryReader`) reads what the
    instance layout (`OmniReader`) reads, field for field, on one network: fp32's tightly, bf16's to its rounding
    (other batches, other reduction orders). Its full S1 read also scores the window rows under donor spectra (the
    instance reads leave them NaN), which no swap rival set holds. The per-query reads are compiled as training
    compiles them (`compile_static`: the default run's compiled read, bf16 and fp32) and the instance reads run eager
    under capture (`_eager`), on one read shape (two compiles, not six)."""
    from casmi.omni import train as otrain

    def eager_reads(self, net, shape):
        read = otrain.OmniRead(net, shape, self.hits)
        return read, _eager(read)

    monkeypatch.setattr(otrain.OmniReader, "_compiled", eager_reads)

    root, base = _toy_base(kdirs)
    edges = root / "omni_edges.npz"
    # `kg_reads`: the query layout's full read reads S2, memo and the probes too, as the instance layout's always does.
    cfg = OConfig(**base | TOY_MATCH | {"ladder": "matching", "edges": str(edges), "fp32_reads": True, "kg_reads": True,
                                        "read_shapes": 1})
    if not edges.exists():
        otrain.prepare(cfg)
    if not cfg.query_read_edges().exists():  # `prepare` counts them for per-query arms; this one reads both ways
        otrain.prepare_read_edges(cfg)
    inp = otrain.inputs(cfg)
    run = otrain.Run(cfg, inp, torch.device("cuda"))
    a = otrain.OmniReader(cfg, inp.g, inp.hits, run.device, inp.raw_peaks)
    b = otrain.QueryReader(dataclasses.replace(cfg, read_layout="query"), inp.g, inp.hits, run.device, inp.raw_peaks)
    for k, v in a.index().items():
        np.testing.assert_array_equal(v, b.index()[k], err_msg=k)
    a.graphs(run.net, run.pool)
    b.graphs(run.net, run.pool)
    (ra, ga), (rb, gb) = a(full=True), b(full=True)
    assert ra.keys() == rb.keys() - {"s1_conf_u"} and ra["overflow"] == rb["overflow"] == 0
    for k in ("s1_u32", "nll32"):
        np.testing.assert_allclose(rb[k], ra[k], rtol=1e-5, atol=1e-3, err_msg=k)
    window = (b.lists["kind"] == "window").to_numpy()[:, None] & (np.arange(b.n_reads) > 0)
    assert np.isnan(ra["s1_u"][window]).all() and np.isfinite(rb["s1_u"][window]).any()
    rb["s1_u"] = np.where(window, np.nan, rb["s1_u"])
    for k in ra.keys() - {"s1_u32", "nll32", "seconds", "overflow", "ll_absdiff_max"}:
        np.testing.assert_allclose(rb[k], ra[k], rtol=2e-2, atol=0.5, err_msg=k)
    np.testing.assert_allclose(gb, ga, rtol=2e-2, atol=2e-2)
    assert np.isnan(ra["s1_u"]).sum() == np.isnan(rb["s1_u"]).sum()
    # `kg_reads` off (the default) skips the kg pass alone: the same shapes and graphs read S1 bit for bit, and no
    # S2, memo or probe field is returned (rather than one left stale).
    c = otrain.QueryReader(dataclasses.replace(cfg, read_layout="query", kg_reads=False), inp.g, inp.hits, run.device,
                           inp.raw_peaks)
    assert c.shapes == b.shapes
    c.graphs(run.net, run.pool)
    rc, gc = c(full=True)
    rb_again = b(full=True)[0]  # `rb` was masked above
    assert gc is None and not any(k.startswith(("s2", "memo")) for k in rc)
    for k in rc.keys() - {"seconds"}:
        np.testing.assert_array_equal(rc[k], rb_again[k], err_msg=k)


def _whole(kdirs, monkeypatch) -> tuple[Path, OConfig]:  # noqa: F811
    """The whole model (`LADDER["omni"]`, sized in steps) on the toy stores under the pair emission, so without R (the
    toy has no kinetics edges, and R reads the kinetics emission's edge table), fresh (no rung 2 network to start
    from) against the toy's base read; its edges prepared. Deterministic kernels."""
    import torch._inductor.config

    from casmi.omni import train as otrain

    monkeypatch.setattr(torch._inductor.config, "deterministic", True)
    # Q's shapes carry raw peak counts, read from the corpus the pack was built from; the toy pack's own are its counts
    # (none cut).
    monkeypatch.setattr(otrain.odata, "store_peak_counts", lambda spectra, store=None: np.diff(spectra.off).astype(np.int32))
    root, base = _toy_base(kdirs)
    edges = root / "omni_edges.npz"
    steps = {k: v for k, v in otrain.LADDER["omni"].items() if k not in otrain.EPOCH_TWINS.values()}
    whole = steps | base | {"init": "", "warm_lr_mult": 0.0, "base_read": "read.npz"}
    whole |= {"emission": "pair", "readout": False, "neardup": "", "ladder": "omni", "edges": str(edges),
              "members": 3, "cands": 8, "phase_b": 0.0, "steps": 41, "kg_reads": True}
    if not edges.exists():
        otrain.prepare(OConfig(**whole))
    if not OConfig(**whole).query_read_edges().exists():  # another test prepared `edges` for instance reads
        otrain.prepare_read_edges(OConfig(**whole))
    return root, OConfig(**whole)


def _culled(root: Path, cfg: OConfig, name: str) -> None:
    """`cfg` with the autocull on from the start and a gain no read can make, over three cull reads: culled by the
    third at the latest (the gain line; the swap line, which the toy may cross, at the second), with its reason and a
    full read where it stops. Without `kg_reads` that read is S1's alone: no S2, memo or probe, and no scalar prior to
    fit on it (`fit_prior_run`)."""
    from casmi.omni import train as otrain

    otrain.train(dataclasses.replace(cfg, run_dir=str(root / name), cull_after=0, cull_gain=1e9, cull_se=1e9,
                                     nll_tol=1e9, cull_reads=3, kg_reads=False))
    culled = json.loads((root / name / "result.json").read_text())
    assert culled["status"] == "culled" and culled["step"] in (20, 30), culled
    assert culled["reason"].startswith(("sel gained under", "swap share")), culled
    reads = [json.loads(x) for x in (root / name / "reads.jsonl").read_text().splitlines()]
    at = culled["step"]
    assert [(r["step"], r["read"]) for r in reads] == [(s, "fast") for s in range(10, at + 1, 10)] + [(at, "full")]
    assert all(r["reference"] == "base" for r in reads) and 0 < reads[0]["queries"] < reads[-1]["queries"]
    assert culled["last_read"]["read"] == "full"
    assert not {"s2", "memo", "probe"} & reads[-1].keys() and "s2" not in reads[-1]["gate"]
    assert {"s2_u", "memo_u", "s2_prior"}.isdisjoint(np.load(root / name / f"reads/{at}_full.npz"))
    with pytest.raises(ValueError, match="kg_reads"):
        otrain.fit_prior_run(root / name)
    log = [json.loads(x) for x in (root / name / "log.jsonl").read_text().splitlines()]
    assert all(r["instances_per_s"] > 0 for r in log) and all(r["qce"] > 0 for r in log if r["steps"] > 1)


@pytest.mark.gpu
def test_a_whole_model_run_reads_and_culls(kdirs, deterministic, monkeypatch):  # noqa: F811
    """The default sibling of `test_the_whole_model_reads_fast_then_full_and_culls` (slow): one whole-model run, its
    steps and reads captured but eager (`_eager`), that trains, reads fast against the base read, culls, reads full
    where it stops, S1 alone without `kg_reads` (`_culled`). The trainer's compiled loss is
    `test_omni_model_with_readout_on_the_gpu`'s (the kinetics emission with Q and R, the recipe that trains); the
    compiled run is the slow sibling's."""
    from casmi.omni import train as otrain

    monkeypatch.setattr(otrain, "compile_static", lambda m, mode="default": _eager(m))
    root, cfg = _whole(kdirs, monkeypatch)
    _culled(root, cfg, "omni_cull")


@pytest.mark.gpu
@pytest.mark.slow(reason="a 41-step whole-model run and the bench, ~45 s warm / ~140 s cold: every read, the "
                  "throughput and prior fields; the cull is test_a_whole_model_run_reads_and_culls', by default")
def test_the_whole_model_reads_fast_then_full_and_culls(kdirs, deterministic, monkeypatch):  # noqa: F811
    """The whole model (`LADDER["omni"]`, sized in steps) on the toy stores, under the pair emission and so without R (the toy
    has no kinetics edges, and R reads the kinetics emission's edge table): per-query reads against the base read,
    fast S1-subset reads at every read step and the full read at the last, the throughput logged, the scalar prior
    fitted on the last read after the run (`fit_prior_run`); and the bench on the same plan (step timing, profile by
    part, reads by stage). The cull is `test_a_whole_model_run_reads_and_culls`'."""
    from casmi.omni import train as otrain

    root, whole = _whole(kdirs, monkeypatch)
    load = lambda d, f: [json.loads(x) for x in (root / d / f).read_text().splitlines()]  # noqa: E731

    cfg = dataclasses.replace(whole, run_dir=str(root / "omni_whole"), cull_after=10**9)
    otrain.train(cfg)
    res = json.loads((root / "omni_whole/result.json").read_text())
    assert res["status"] == "done", res
    reads = load("omni_whole", "reads.jsonl")
    # The cull's two fast reads (`cull_reads`), then the full read at the end.
    assert [(r["step"], r["read"]) for r in reads] == [(10, "fast"), (20, "fast"), (41, "full")]
    n_fast, n_full = reads[0]["queries"], reads[-1]["queries"]
    assert 0 < n_fast < n_full and all(r["reference"] == "base" for r in reads)
    assert "s2" in reads[-1] and not any("s2" in r for r in reads[:-1])
    log = load("omni_whole", "log.jsonl")
    assert all(r["instances_per_s"] > 0 for r in log)
    # A step may hold no unit or no solo (one stream: both share its budget); a gradient-cosine step logs alone.
    for k in ("nll_epochs", "unit_epochs"):
        assert all(np.diff([r[k] for r in log]) >= 0) and log[-1][k] > log[0][k], k
    assert res["gauge_weight"] is None and all("gauge" not in r for r in log)  # no R: no pin
    assert all(r["qce"] > 0 for r in log if r["steps"] > 1)
    # The pair emission reports its logits' all-entry |max| alone; Q's gate passes its depth and signed extremes on.
    assert all("logit_absmax" in r and "logit_max" not in r and "logit_cap_near_share" not in r for r in log)
    assert all(-np.inf < r["gate_min"] <= r["gate_max"] < np.inf and "gate_cap_near_share" in r for r in log)
    # No fp32 agreement unless asked (`fp32_reads`), and no prior fit in the run: its own stage fits it after, on CPU.
    assert "fp32" not in reads[-1] and {"s1_u32", "nll32", "ll_absdiff_max"}.isdisjoint(np.load(root / "omni_whole/reads/41.npz"))
    assert "with_prior" not in res and not (root / "omni_whole/prior_fit.json").exists()
    prior = otrain.fit_prior_run(root / "omni_whole")  # the scalar prior, on the last full read (`train.fit_prior`)
    assert prior["step"] == 41 and prior["served"] == "none" and set(prior["betas"]) == {"s1", "s2"}
    assert np.isfinite(prior["s1_with_s2_prior"]["sel"]) and set(prior["non_natural_share"]) == {"truths", "s1", "s2"}
    assert set(prior["s1_rr_by_source"]) >= {"none", "s1", "s2"} and set(prior["s2_rr_by_source"]) >= {"none", "s1", "s2"}
    assert "np_conformed" in reads[-1] or not any(~np.load(root / "omni_whole/index.npz")["s1_e180"].astype(bool))
    assert (root / "omni_whole/reads/41_prior.npz").exists() and (root / "omni_whole/prior_fit.json").exists()

    # The bench on the same plan: the step timing, the eager profile by part and the reads by stage.
    bench = otrain.bench(whole, 0, 12, profile_steps=2)
    assert np.isfinite(bench["steady"]["ms_per_step"]) and "error" not in bench["profile"], bench["profile"]
    prof = bench["profile"]
    assert {"S", "Q", "E", "optimiser"} <= set(prof["by_part_ms"]), prof
    assert prof["steps"] == 2 and prof["eager_wall_ms_per_step"] > 0, prof
    if prof["kernels_recorded"]:  # else CUPTI was unusable in this process (logged): the attribution is the CPU test's
        assert sum(prof["by_part_share"].values()) == pytest.approx(1.0), prof
        # One stream: the kernels' time within the eager step's wall (each kernel counted once).
        assert prof["kernel_ms_per_step"] <= prof["eager_wall_ms_per_step"], prof
    else:
        warnings.warn(f"the profiler recorded no CUDA kernels: {prof}", stacklevel=1)
    assert "error" not in bench["reads"] and bench["reads"]["full_s"] > 0 and bench["reads"]["fast_1_s"] > 0, bench["reads"]

    _culled(root, cfg, "omni_whole_c")


def test_reads_before_the_last_are_the_culls_alone():
    """With fast reads a run reads `cull_reads` times at `read_every`'s spacing only with the cull on, then at its
    end; without the cull, at its end alone. Without fast reads, rung 1's schedule."""
    from casmi.e2s.ktrain import KConfig

    cfg = OConfig(**LADDER["omni"] | {"cull_epochs": 0.0, "read_epochs": 0.0, "unit_epochs": 0.0, "steps": 1000,
                                      "read_every": 250, "cull_after": 250})
    assert cfg.read_steps() == [250, 500, 1000] and cfg.full_reads() == {1000}
    assert dataclasses.replace(cfg, cull_reads=3).read_steps() == [250, 500, 750, 1000]
    assert dataclasses.replace(cfg, cull_reads=9).read_steps() == [250, 500, 750, 1000]  # never past the end
    assert dataclasses.replace(cfg, cull=False).read_steps() == [1000]
    plain = dataclasses.replace(cfg, fast_reads=0.0)
    assert plain.read_steps() == KConfig.read_steps(plain) == [250, 500, 750, 1000]
    assert dataclasses.replace(cfg, cull_reads=0).read_steps() == [250, 500, 750, 1000]  # a run from before the cap
    cfg.check_cull()  # the lines count from the first read: the second can fire
    with pytest.raises(ValueError, match="no two"):
        dataclasses.replace(cfg, cull_after=400).check_cull()
    dataclasses.replace(cfg, cull_after=10**9).check_cull()  # held off past the end
    sized = OConfig(**LADDER["omni"]).sized(types.SimpleNamespace(info={"units": {"epoch_steps": 3020}},
                                                                    nll=types.SimpleNamespace(ends=[0] * 3020)))
    assert sized.read_steps() == [755, 1510, 3020] and sized.cull_after == 755
    sized.check_cull()
    rank = types.SimpleNamespace(fast_reads=1 / 3, cull=False, read_every=250, steps=1000, cull_reads=2, boundary=750)
    assert OConfig.read_steps(rank) == [750, 1000]  # rank units' phase-B boundary read stays, the cull off
    assert OConfig().cull_reads == 0 and LADDER["omni"]["cull_reads"] == 2
    with pytest.raises(ValueError, match="cull_reads"):
        dataclasses.replace(cfg, cull_reads=1)


def test_the_offline_prior_fit_refuses_a_run_not_done_or_culled(tmp_path):
    """`fit_prior_run` fits a run's end, as the in-train fit did: a paused, crashed or unfinished run is refused."""
    from casmi.omni import train as otrain

    for status in ("paused", "crashed", None):
        run = tmp_path / str(status)
        run.mkdir()
        if status:
            (run / "result.json").write_text(json.dumps({"status": status}))
        with pytest.raises(ValueError, match="done or culled"):
            otrain.fit_prior_run(run)


def test_the_fp32_read_and_the_prior_fit_are_opt_in():
    """omni's full reads add the fp32 agreement only with `fp32_reads` (rung 1's keep it), no ladder preset turns it
    on, nor `kg_reads` (S2, memo, probes), and the scalar prior is fitted after a run by its own CPU stage
    (`fit-prior`), never inside `train`."""
    from casmi.e2s.ktrain import KConfig

    assert KConfig().fp32_reads and not OConfig().fp32_reads and not OConfig().kg_reads
    assert not any(preset.get("fp32_reads") or preset.get("kg_reads") for preset in LADDER.values())
    stage, cfg, _ = parse(["fit-prior", "--run-dir", "runs/omni/ladder/x"])
    assert stage == "fit-prior" and cfg.run_dir == "runs/omni/ladder/x"


@pytest.mark.gpu  # the toy's prepare counts edges on the device
def test_without_fp32_reads_no_fp32_graph_or_pass_is_planned(kdirs):  # noqa: F811
    """Off, neither reader plans an fp32 graph or warmup batch; their read shapes, layout and read sets are the same
    either way (the fp32 set "s1_own" is still fitted under them), so switching it compiles no other bf16 graph."""
    from casmi.omni import train as otrain

    root, base = _toy_base(kdirs)
    edges = root / "omni_edges.npz"
    cfg = OConfig(**base | TOY_MATCH | {"ladder": "matching", "edges": str(edges)})
    if not edges.exists():
        otrain.prepare(cfg)
    if not cfg.query_read_edges().exists():
        otrain.prepare_read_edges(cfg)
    inp = otrain.inputs(cfg)
    cpu = torch.device("cpu")
    for layout, reader in (("instance", otrain.OmniReader), ("query", otrain.QueryReader)):
        off, on = (reader(dataclasses.replace(cfg, read_layout=layout, fp32_reads=v), inp.g, inp.hits, cpu,
                          inp.raw_peaks) for v in (False, True))
        assert off.shapes == on.shapes and off.layout == on.layout, layout
        assert not any(fp32 for fp32, _, _ in off.warm_buffers()), layout
        assert any(fp32 for fp32, _, _ in on.warm_buffers()), layout
        assert [(k, b.tolist()) for f, k, b in off.warm_buffers()] == [
            (k, b.tolist()) for f, k, b in on.warm_buffers() if not f], layout


def test_the_kinetics_arms_network_is_rung_2s_kin_field_for_field():
    """The emission arm's port check reads against rung 2's kinetics run (`runs/e2s/ktrain/kin`): its model config
    must be kin's field for field (the head and its adducts are `OmniConfig`'s emission and adducts here) but the
    library embedding, which no arm has, and the emission's own gate (Q off) kin's module for module but its library
    rows, from the same fwd-v2 checkpoint. A gate sized otherwise
    (fwd-v2's noise_dim, the trunk's ffn_mult) would fail the port before it ran."""
    from casmi.e2s import ktrain
    from casmi.forward.score import load_model
    from casmi.omni.model import OmniModel
    from casmi.omni.train import kinetics_adducts

    kin = ktrain.RUNS / "kin"
    emas = sorted(kin.glob("ema_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not (kin / "config.json").exists() or not emas or not ktrain.FWD_V2.exists():
        pytest.skip("needs rung 2's kin run, a checkpoint of it and the fwd-v2 checkpoint")
    want = json.loads((kin / "config.json").read_text())["model"]
    _, tcfg = load_model(ktrain.FWD_V2, torch.device("cpu"))
    cfg = OConfig(**LADDER["emission"])
    model = cfg.model(tcfg.model)
    omni = cfg.omni(model, kinetics_adducts(cfg, model))
    mine = dataclasses.asdict(model) | {"head": omni.emission, "adducts": list(omni.adducts)}
    assert omni.model == model and mine.pop("library") is False and want.pop("library", True) is True  # kin's: fwd-v2's
    assert mine == want
    gate = OmniModel(dataclasses.replace(omni, query=False, readout=False)).emission
    state = torch.load(emas[-1], map_location="cpu", mmap=True, weights_only=False)["model"]
    for name in ("peak_noise", "cond"):
        ref = {k.removeprefix(f"f.{name}."): t.shape for k, t in state.items()
               if k.startswith(f"f.{name}.") and not k.startswith("f.cond.lib.")}
        assert {k: t.shape for k, t in getattr(gate, name).state_dict().items()} == ref, name


RECORDED = {"omni-full2": None,  # job 20811: NLL excess .198, .105, .064 (falling), sel still rising: no cull at 2400
            # job 20799, culled at 2400 by the sel-below line while its sel rose (+.0207 +- .0112 paired since 1600)
            # and its NLL fell (-.0495 +- .0074): recovering from the warm start's LR shock, not done
            "omni-full-control": None,
            # job 20812: NLL excess flat (.219, .220, .218; -.0022 +- .0088 since 1600) while sel fell: culled
            "omni-full-control2": "NLL excess over tol + 2 SE at two consecutive reads, not falling"}


@pytest.mark.parametrize("run", sorted(RECORDED))
def test_cull_on_the_recorded_ladder_runs(run):
    """The autocull (`train.cull`) replayed on recorded runs' controlled fast reads (their reads/<step>.npz and
    reads.jsonl records): its verdict at 2400, the step each run stopped at under the cull without trends; and
    `cull_trail` rebuilds the trail the replay kept."""
    from casmi.e2s.kread import s1_subset
    from casmi.omni.evaluate import run_config
    from casmi.omni.train import CULL_STATE, RUNS, cull, cull_trace, cull_trail

    out = RUNS / run
    if not (out / "reads" / "2400.npz").exists():
        pytest.skip(f"no recorded run {out}")
    cfg = run_config(json.loads((out / "config.json").read_text()))  # the run's own: its preset is gone
    index = dict(np.load(out / "index.npz"))
    recs = {(r["step"], r["read"]): r for r in map(json.loads, (out / "reads.jsonl").read_text().splitlines())}
    raws = {s: dict(np.load(out / "reads" / f"{s}.npz")) for s in (800, 1600, 2400)}
    # The fast reads' queries: those the fast read scored (`Reader.fast_queries`'s draw).
    fast_q = np.bincount(index["s1_q"], weights=np.isfinite(raws[800]["s1_u"][:, 0]), minlength=len(index["s1_e180"])) > 0
    assert fast_q.sum() == recs[(800, "fast")]["queries"]
    idx = s1_subset(index, raws[800], fast_q)[0]
    c, got = json.loads(json.dumps(CULL_STATE)), {}
    for s, raw in raws.items():
        sub = s1_subset(index, raw, fast_q)[1]
        got[s] = cull(cfg, c, s, recs[(s, "fast")], cull_trace(idx, sub, recs[(s, "fast")]))
    assert got == {800: None, 1600: None, 2400: RECORDED[run]}, c["trend"]
    rebuilt = cull_trail(out, cfg, 2400, index, (idx, None), fast_q)
    for a, b in zip(rebuilt, c["trail"], strict=True):
        assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)


def test_per_step_norms_ring_file_and_summary(tmp_path):
    """`Totals.record` keeps a window's step rows in order (the last `cap` of a longer one); the norms file round
    trips and a resume truncates it at its step; `norm_summary` finds a step over 5x its window's median, its top
    steps, and skips what a step did not train (NaN); `grad_group` puts each numbered block on its own."""
    from types import SimpleNamespace

    from torch import nn

    from casmi.omni.train import (
        NORMS,
        GradNorms,
        Totals,
        grad_group,
        norm_summary,
        open_norms,
        read_norms,
        truncate_norms,
    )

    assert grad_group("structure.encoder.mol.layers.3.qkv.weight") == "structure.encoder.mol.layers.3"
    assert grad_group("query.blocks.0.attn.weight") == "query.blocks.0"
    assert grad_group("structure.encoder.frag_mlp.0.weight") == "structure.encoder.frag_mlp"
    assert grad_group("emission.acquisition.floor") == "emission.acquisition"
    assert grad_group("readout.attn_w") == "readout.attn_w"
    net = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    sets = {"core": SimpleNamespace(params=list(net[0].parameters())),
            "readout": SimpleNamespace(params=list(net[1].parameters()))}
    gn = GradNorms.of(net, sets)
    assert gn.cols == ("set/core", "set/readout", "mod/0.weight", "mod/0.bias", "mod/1.weight", "mod/1.bias")
    assert gn.group[id(net[1].bias)] == 5
    t = Totals("cpu", gn, cap=3)
    for i in range(5):
        t.record(torch.full((len(gn.cols),), float(i)))
    tot, rows = t.take_all()
    assert rows[:, 0].tolist() == [2.0, 3.0, 4.0] and tot["steps"] == 0
    t.record(torch.full((len(gn.cols),), 7.0))
    assert t.take_all()[1][:, 0].tolist() == [7.0]

    steps = np.arange(300)
    x = np.ones((300, 2), np.float32)
    x[:, 1] = np.nan  # a set no step trains
    x[150, 0] = 6.0  # over 5x its window's median
    x[250, 0] = 4.0  # large, not a spike
    summ = norm_summary(steps, x, ("set/core", "set/edit"), window=100)
    assert list(summ) == ["set/core"]
    c = summ["set/core"]
    assert c["spikes"] == 1 and c["spike_steps"] == [150] and c["max_ratio"] == 6.0 and c["top"][:2] == [[150, 6.0], [250, 4.0]]
    assert c["nonfinite"] == 0
    x[20, 0] = np.inf  # a non-finite step: a spike, counted, never dropped
    c = norm_summary(steps, x, ("set/core", "set/edit"), window=100)["set/core"]
    assert c["nonfinite"] == 1 and c["spikes"] == 2 and c["spike_steps"] == [20, 150] and c["max_ratio"] is None
    assert c["top"][0] == [20, "inf"] and c["max"] == 6.0
    json.dumps(c, allow_nan=False)

    f = open_norms(tmp_path, gn.cols)
    f.write(np.column_stack([np.arange(4, dtype=np.float32), np.ones((4, len(gn.cols)), np.float32)]).tobytes())
    f.close()
    truncate_norms(tmp_path / NORMS, 3)
    s_, r_, cols = read_norms(tmp_path)
    assert s_.tolist() == [0, 1, 2] and r_.shape == (3, len(gn.cols)) and cols == gn.cols
    with pytest.raises(ValueError, match="other norm columns"):
        open_norms(tmp_path, gn.cols[:-1])


def test_cap_stats_and_their_log_record():
    """`cap_stats` counts the valid entries near (|x| > CAP_NEAR cap) and over the cap, with their |x| sums, and
    takes their signed extremes; `merge_cap` joins two (`cap_empty` its identity); a log window's `Totals` sum the
    counts and reduce the extremes, and its record (`cap_record`) turns them into shares, means and the extremes,
    leaving out what has no entries (the item logits' all-entry |max| stands in only there); every record key has
    its TensorBoard tag."""
    from casmi.forward.model import CAP_STATS, cap_empty, cap_stats, merge_cap
    from casmi.omni.train import CAP_TOTALS, TOTALS, TRAIN_TAGS, Totals, cap_record

    inf = float("inf")
    raw = torch.tensor([[-35.0, 25.0, 1.0], [40.0, -24.5, 50.0]])
    valid = torch.tensor([[True], [False]])  # the second row's entries are padding: never counted
    got = cap_stats(raw, 30.0, valid)
    assert got.dtype == torch.float64 and got.tolist() == [3.0, 2.0, 1.0, 60.0, 35.0, 25.0, -35.0]
    every = cap_stats(raw, 30.0)
    assert every.tolist() == [6.0, 5.0, 3.0, 174.5, 125.0, 50.0, -35.0]
    none = [0.0, 0.0, 0.0, 0.0, 0.0, -inf, inf]
    assert cap_stats(raw, 30.0, torch.zeros(2, 1, dtype=torch.bool)).tolist() == none == cap_empty("cpu").tolist()
    assert cap_stats(raw[:0], 30.0).tolist() == none
    assert merge_cap(got, every).tolist() == [9.0, 7.0, 4.0, 234.5, 160.0, 50.0, -35.0]
    assert torch.equal(merge_cap(got, cap_empty("cpu")), got) and torch.equal(merge_cap(cap_empty("cpu"), got), got)

    assert TOTALS[-1] == "logit_absmax" and set(CAP_TOTALS) <= set(TOTALS)
    totals = Totals("cpu")
    for absmax in (40.0, 50.0):  # two steps: logits reported, the gate not (`OmniStep`'s `cap_empty`)
        now = dict.fromkeys(TOTALS, 1.0) | dict(zip(CAP_TOTALS, [*got.tolist(), *none], strict=True))
        totals.fold(torch.tensor([(now | {"logit_absmax": absmax})[k] for k in TOTALS], dtype=torch.float64))
    tot = totals.take()
    assert tot["steps"] == 2 and tot["logit_absmax"] == 50.0 and (tot["gate_cap_max"], tot["gate_cap_min"]) == (-inf, inf)
    assert torch.equal(totals.t, totals.init)  # restarted
    rec = cap_record(tot)
    assert rec == {"logit_max": 25.0, "logit_min": -35.0, "logit_cap_near_share": 2 / 3, "logit_cap_near_mean": 30.0,
                   "logit_cap_over_share": 1 / 3, "logit_cap_over_mean": 35.0}  # no gate entries: no gate keys
    tot |= {"gate_cap_n": 4.0, "gate_cap_max": 2.0, "gate_cap_min": -7.0}
    assert cap_record(tot)["gate_cap_near_share"] == 0 and "gate_cap_near_mean" not in cap_record(tot)
    assert cap_record(tot)["gate_min"] == -7.0
    no_depth = cap_record(tot | {"logit_cap_n": 0.0})  # the pair emission: its all-entry |max| alone
    assert no_depth["logit_absmax"] == 50.0 and "logit_max" not in no_depth
    assert set(cap_record(tot)) | set(no_depth) <= set(TRAIN_TAGS) and len(CAP_STATS) == 7
    assert all(TRAIN_TAGS[k].count("/") == 1 for k in rec)  # `casmi.tb`'s flat section/name


def test_the_board_marks_the_superseded_logit_absmax(tmp_path):
    """`OmniBoard` writes a tag of `DESCRIPTIONS` with its description (rebuilt from log.jsonl), every other as a
    plain scalar."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from casmi.omni.train import OmniBoard

    recs = [{"step": 10, "ms_per_step": 100.0, "logit_absmax": 40.0},
            {"step": 20, "ms_per_step": 100.0, "logit_max": 25.0, "logit_min": -35.0}]
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    OmniBoard(tmp_path).close()
    ea = EventAccumulator(str(tmp_path / "tb"))
    ea.Reload()
    assert "superseded" in ea.SummaryMetadata("train/logit_absmax").summary_description.lower()
    assert [(e.step, e.tensor_proto.float_val[0]) for e in ea.Tensors("train/logit_absmax")] == [(10, 40.0)]
    assert {"train/logit_max", "train/logit_min"} <= set(ea.Tags()["scalars"])
    assert [(e.step, e.value) for e in ea.Scalars("train/logit_min")] == [(20, -35.0)]


def test_wsd_schedules():
    """`--schedule wsd`: the run's rate (`run_schedule` through `lr_at`) and the warm start's (`warm_lr_scale`) both
    hold their peaks after the warm-up until the last `decay_share` of the steps, then fall by 1 - sqrt of the
    decay's elapsed share to their floors (the run's `min_lr_frac`, the checkpoint's own rate); the cosine is the
    default and unchanged."""
    import math
    from types import SimpleNamespace

    from casmi.omni.train import OConfig, decay_steps, lr_at, run_schedule, warm_lr_scale

    tcfg = SimpleNamespace(lr=4e-4, min_lr_frac=0.05)
    cfg = OConfig(steps=10_000, schedule="wsd", decay_share=0.2)
    assert decay_steps(cfg) == 2000 and decay_steps(OConfig(steps=10_000)) == 0
    sched, warmup = run_schedule(cfg, tcfg), 694
    for step in (warmup, 5000, 7999):
        assert lr_at(step, cfg.steps, warmup, sched) == pytest.approx(4e-4)
        assert warm_lr_scale(step, cfg.steps, 100, 4.0, 2000) == pytest.approx(4.0)
    t = 1000 / 2000
    assert lr_at(9000, cfg.steps, warmup, sched) == pytest.approx(4e-4 * (0.05 + 0.95 * (1 - math.sqrt(t))))
    assert warm_lr_scale(9000, cfg.steps, 100, 4.0, 2000) == pytest.approx(1 + 3 * (1 - math.sqrt(t)))
    assert lr_at(10_000, cfg.steps, warmup, sched) == pytest.approx(4e-4 * 0.05)
    assert warm_lr_scale(10_000, cfg.steps, 100, 4.0, 2000) == pytest.approx(1.0)
    cos = run_schedule(OConfig(steps=10_000), tcfg)
    assert lr_at(5000, 10_000, warmup, cos) == pytest.approx(lr_at(5000, 10_000, warmup, SimpleNamespace(**vars(tcfg))))
    with pytest.raises(ValueError):
        OConfig(schedule="linear")
    with pytest.raises(ValueError):
        OConfig(schedule="wsd", decay_share=0.0)


@pytest.mark.gpu
def test_an_augmented_run_hands_its_training_collates_the_acquisition(kdirs, monkeypatch, tmp_path):  # noqa: F811
    """With the augmentation on (`casmi.omni.acquire`), training collates carry the count curves of the run's own
    spectra and the prior the config names; the reads' spectra and raw counts are the pack's."""
    import json
    from types import SimpleNamespace

    from casmi.omni import acquire as aq
    from casmi.omni import train as otrain

    # The toy's pack is not the corpus store's rows: its raw counts are its own peaks.
    monkeypatch.setattr(otrain.odata, "store_peak_counts", lambda spectra, store=None: np.diff(spectra.off).astype(np.int32))
    root, base = _toy_base(kdirs)
    _, groups, _, _ = kdirs
    edges = root / "omni_edges.npz"
    steps = {k: v for k, v in otrain.LADDER["omni"].items() if k not in otrain.EPOCH_TWINS.values()}
    whole = steps | base | {"init": "", "warm_lr_mult": 0.0, "base_read": "read.npz", "emission": "pair",
                            "readout": False, "neardup": "", "ladder": "omni", "edges": str(edges), "members": 3,
                            "cands": 8, "phase_b": 0.0, "steps": 41}
    if not edges.exists():
        otrain.prepare(OConfig(**whole))
    from casmi.e2s.kpack import PackedSpectra

    ps = PackedSpectra.load(groups / "spectra")
    src = tmp_path / "store"  # a source store recording the packed peaks (intensity is w ** (1 / power))
    src.mkdir()
    np.save(src / "peak_off.npy", np.asarray(ps.off))
    np.save(src / "intensity.npy", (np.asarray(ps.w, np.float64) ** (1 / aq.PEAK_POWER)).astype(np.float32))
    aq.build(groups / "spectra", tmp_path / "acq", src, log=lambda _: None)
    target = tmp_path / "target.json"
    target.write_text(json.dumps({"log10_rmin": {"0.1": -3.0, "0.9": -1.0}, "peaks": {"0.1": 10, "0.9": 100}}))
    cfg = OConfig(**whole | {"acquire": str(tmp_path / "acq"), "acquire_target": str(target), "acquire_broad": 0.25})
    inp = otrain.inputs(cfg, log=lambda _: None)
    assert inp.acquire.curve.shape == (len(ps.off) - 1, len(aq.GRID))
    want = aq.Prior.matched(json.loads(target.read_text()), inp.acquire.curve, np.flatnonzero(np.asarray(ps.kept)),
                            broad=0.25, seed=cfg.seed)
    assert inp.acquire.prior.broad == 0.25 and inp.acquire.prior.seed == cfg.seed
    np.testing.assert_array_equal(inp.acquire.prior.floor_cdf, want.floor_cdf)
    np.testing.assert_array_equal(inp.acquire.prior.cap_sf, want.cap_sf)
    assert inp.acquire.prior.floor_cdf[0] < 1  # the target is floored: the matched part draws floors
    shapes = (*([inp.plan.nll_shape] if inp.plan.nll_shape is not None else []), *inp.plan.comb_shapes)
    for c in otrain.Run.collates(SimpleNamespace(inp=inp, cfg=inp.cfg), shapes):
        assert c.acquire is inp.acquire and c.spectra is inp.spectra and c.raw is inp.raw_peaks
    for bad in ({"acquire_target": str(target)}, {"acquire": "x", "acquire_broad": 1.5}, {"acquire": "x", "lattice": True}):
        with pytest.raises(ValueError):
            OConfig(**whole | bad)
