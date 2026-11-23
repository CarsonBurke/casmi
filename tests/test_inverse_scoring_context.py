"""CPU checks for persistent scorer preparation; no model executes here."""
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.inverse import score


class FakeCache:
    drawn = None

    def __init__(self):
        self.calls = 0

    def rows(self, smiles):
        self.calls += 1
        return np.array([{"C": 1, "CC": 3}[s] for s in smiles], np.int64)


def context_fixture(monkeypatch):
    fp, graph = FakeCache(), FakeCache()
    monkeypatch.setattr(score, "fp_cache", lambda: fp)
    monkeypatch.setattr(score, "graph_cache", lambda: graph)
    monkeypatch.setattr(score.featurise, "ensure", lambda smiles, stores, workers: {
        "fp": stores["fp"].rows(smiles), "molgraph": stores["molgraph"].rows(smiles)})
    monkeypatch.setattr(score.FingerprintStore, "cached", lambda cache: np.zeros(4))
    monkeypatch.setattr(score.GraphStore, "cached", lambda cache: np.zeros(4))
    monkeypatch.setattr(score, "spectrum_peaks", lambda *args: (np.array([50.0]), np.array([1.0])))
    model = SimpleNamespace(cross=None, cfg=SimpleNamespace(cross_peaks=0, fragment_cuts=0, fragment_alternatives=0))
    spectra = SimpleNamespace(adduct_id=np.array([0, 0]), precursor_mz=np.array([100., 101.]),
                              adducts=SimpleNamespace(charge=np.array([1]), carrier_mass=np.array([1.])))
    cands = pl.DataFrame({"qid": [1, 1, 2], "smiles": ["CC", "C", "C"], "ik14": ["a", "b", "c"]})
    queries = pl.DataFrame({"qid": [1, 2], "spectra": [[0], [1]]})
    return score.JointScoringContext(model, {"max_peaks": 4}, cands, spectra, "cpu", workers=0), fp, graph, queries
@pytest.mark.gpu  # builds a JointScoringContext, which initialises CUDA
def test_context_maps_population_once_and_preserves_local_order(monkeypatch):
    context, fp, graph, queries = context_fixture(monkeypatch)
    with context:
        prepared = context.prepare(np.array([2, 0, 1]), queries)
        assert prepared.cands["ik14"].to_list() == ["c", "a", "b"]
        np.testing.assert_array_equal(prepared.blocks.graph_row, [1, 3, 1])
        np.testing.assert_array_equal(prepared.blocks.order, [0, 2, 1])
        np.testing.assert_array_equal(prepared.blocks.spec_lo, [1, 0, 0])
        context.prepare(np.array([0, 1]), queries.filter(pl.col("qid") == 1))
        assert fp.calls == graph.calls == 1
        assert context.unique_graphs == 2
        with pytest.raises(RuntimeError, match="lookahead"):
            context.prepare(np.array([0]), queries)
    with pytest.raises(RuntimeError, match="closed"):
        context.prepare(np.array([0]), queries)
@pytest.mark.gpu  # builds a JointScoringContext, which initialises CUDA
def test_context_chunk_ownership_consumption_and_sink_requirements(monkeypatch):
    context, _, _, queries = context_fixture(monkeypatch)
    other, _, _, _ = context_fixture(monkeypatch)
    with context, other:
        prepared = context.prepare(np.array([0]), queries)
        with pytest.raises(ValueError, match="another context"):
            other.score(prepared, pair_sink=lambda *args: None)
        with pytest.raises(ValueError, match="requires a pair sink"):
            context.score(prepared)
        calls = []
        monkeypatch.setattr(score, "score_joint", lambda *args, **kw: calls.append(kw))
        context.score(prepared, pair_sink=lambda *args: None)
        assert calls[0]["prepared"] is prepared
        assert calls[0]["reduce"] is False
        with pytest.raises(ValueError, match="consumed"):
            context.score(prepared, pair_sink=lambda *args: None)


@pytest.mark.gpu  # builds a JointScoringContext, which initialises CUDA
@pytest.mark.parametrize("rows", [np.array([-1]), np.array([3]), np.array([0.5]), np.array([[0]])])
def test_context_rejects_bad_candidate_indices(monkeypatch, rows):
    context, _, _, queries = context_fixture(monkeypatch)
    with context, pytest.raises(ValueError, match="integer indices"):
        context.prepare(rows, queries)
@pytest.mark.gpu  # builds a JointScoringContext, which initialises CUDA
def test_context_buffers_reuse_float32_and_boolean_without_truncating(monkeypatch):
    context, _, _, _ = context_fixture(monkeypatch)
    with context:
        state = context.buffer("states", (5, 2, 3))
        state.fill_(4)
        tail = context.buffer("states", (2, 2, 3))
        assert tail.dtype == torch.float32
        assert tail.data_ptr() == state.data_ptr()
        assert tail.shape == (2, 2, 3)
        assert (tail == 4).all()
        assert context.buffer("valid", (5, 2), torch.bool).dtype == torch.bool


@pytest.mark.gpu
@torch.no_grad()
def test_cuda_context_matches_pair_sink_and_preserves_previous_chunks(monkeypatch):
    from test_inverse import JOINT, TOY, ToySpectra

    from casmi.inverse.model import InverseConfig, InverseModel

    torch.manual_seed(13)
    model = InverseModel(InverseConfig(**TOY, **JOINT, dropout=0., zero_init=False, fragment_cuts=0)).cuda().eval()
    spectra = ToySpectra(3, np.random.default_rng(18))
    cands = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["a", "b", "c"],
                          "smiles": ["CCO", "CCN", "CCO"], "formula": ["C2H6O", "C2H7N", "C2H6O"]})
    queries = pl.DataFrame({"qid": [0, 1], "spectra": [[0, 1], [2]]})
    monkeypatch.setattr(score, "MOL_CHUNK", 4)
    monkeypatch.setattr(score, "MOL_ENTRIES", 2048)
    monkeypatch.setattr(score, "GRAPH_ROWS", 2)
    monkeypatch.setattr(score, "PAIR_CHUNK", 4)
    monkeypatch.setattr(score, "BLOCK_CANDS", 2)

    def collect(output):
        def sink(dest, spec, scores, states):
            for i, (d, s) in enumerate(zip(dest.tolist(), spec.tolist(), strict=True)):
                output[d, s] = (torch.stack([scores[k][i] for k in ("inv", "xe", "joint")]).clone(),
                                states[i].clone())
        return sink

    # Optional diagnostic compares the first changed tensor at each compiled
    # boundary. Host copies synchronize, so this is diagnostic evidence only.
    import os
    if os.environ.get("CASMI_CONTEXT_DIAGNOSTIC") == "1":
        original = score.joint_functions
        reference, seen = {}, {}
        phase = ["baseline"]
        def tree_copy(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().clone()
            if isinstance(value, dict):
                return {k: tree_copy(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return tuple(tree_copy(v) for v in value)
            return value
        def check(x, y, label):
            if isinstance(x, torch.Tensor):
                torch.testing.assert_close(x, y, atol=0, rtol=0, equal_nan=True, msg=label)
            elif isinstance(x, dict):
                assert x.keys() == y.keys(), label
                for k in x:
                    check(x[k], y[k], label+"/"+k)
            elif isinstance(x, tuple):
                for i, (a, b) in enumerate(zip(x, y, strict=True)):
                    check(a, b, label+"/"+str(i))
            else:
                assert x == y, label
        def functions(*args):
            wrapped = []
            for name, function in zip(("molecules", "pair", "spectrum"), original(*args), strict=True):
                def call(*inputs, _name=name, _function=function, **kwargs):
                    index = seen.get((phase[0], _name), 0)
                    seen[phase[0], _name] = index+1
                    key = _name, index
                    before = tree_copy((inputs, kwargs))
                    if phase[0] == "context":
                        check(reference[key][0], before, "input/"+str(key))
                    result = _function(*inputs, **kwargs)
                    after = tree_copy(result)
                    if phase[0] == "baseline":
                        reference[key] = before, after
                    else:
                        check(reference[key][1], after, "output/"+str(key))
                    print("context diagnostic", phase[0], key, "matched", flush=True)
                    return result
                wrapped.append(call)
            return tuple(wrapped)
        monkeypatch.setattr(score, "joint_functions", functions)

    expected = {}
    score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cuda", 0,
                      pair_sink=collect(expected), capture=True)
    with score.JointScoringContext(model, {"max_peaks": 32}, cands, spectra, "cuda", workers=1) as context:
        prepared = context.prepare(np.arange(3), queries)
        tail = context.prepare(np.array([2]), queries.filter(pl.col("qid") == 1))
        for i, future in enumerate(prepared.items):
            direct, worker = prepared.blocks[i], future.result()
            for key in ("cand", "cand_mol", "pair_cand", "pair_spec", "pair_ann"):
                assert torch.equal(direct[key], worker[key]), "worker mapping differs: "+key
            for (a, ac), (b, bc) in zip(direct["chunks"], worker["chunks"], strict=True):
                assert ac == bc and torch.equal(a, b), "worker collated molecule buffer differs"
        if os.environ.get("CASMI_CONTEXT_DIAGNOSTIC") == "1":
            phase[0] = "context"
        observed = {}
        assert context.score(prepared, pair_sink=collect(observed)) is None
        assert expected.keys() == observed.keys()
        for key in expected:
            for x, y in zip(expected[key], observed[key], strict=True):
                torch.testing.assert_close(x, y, atol=1e-5, rtol=0)
        preserved = {key: tuple(x.clone() for x in values) for key, values in observed.items()}
        if os.environ.get("CASMI_CONTEXT_DIAGNOSTIC") == "1":
            monkeypatch.setattr(score, "joint_functions", original)
        tail_values = {}
        context.score(tail, pair_sink=collect(tail_values))
        for key in preserved:
            for x, y in zip(preserved[key], observed[key], strict=True):
                assert torch.equal(x, y)
        for x, y in zip(expected[2, 2], tail_values[0, 2], strict=True):
            torch.testing.assert_close(x, y, atol=1e-5, rtol=0)
        assert context.buffers["states"].dtype == torch.float32
        assert context.last_timings["gpu_timeline_seconds"]["pair"] > 0
@pytest.mark.gpu  # builds a JointScoringContext, which initialises CUDA
def test_precomputed_rows_bypass_population_lookup_and_validate_boundaries(monkeypatch):
    template, fp, graph, queries = context_fixture(monkeypatch)
    with template:
        before = (fp.calls, graph.calls)
        with score.JointScoringContext(template.model, template.cfg, template.cands, template.spectra,
                                       "cpu", workers=0, mapped_rows=(np.array([3, 1, 1]), np.array([3, 1, 1]))) as context:
            context.prepare(np.array([2]), queries)
            assert (fp.calls, graph.calls) == before
        for mapped in ((np.array([1]), np.array([1])),
                       (np.array([0, 1, 4]), np.array([1, 1, 3]))):
            with pytest.raises(ValueError, match="precomputed cache rows"):
                score.JointScoringContext(template.model, template.cfg, template.cands, template.spectra,
                                         "cpu", workers=0, mapped_rows=mapped)
@pytest.mark.gpu  # builds a JointScoringContext, which initialises CUDA
def test_real_worker_collation_matches_parent_static_shape(monkeypatch):
    """A fresh worker must obey the serialized shape, including custom capacities."""
    from test_inverse import JOINT, TOY, ToySpectra

    from casmi.inverse.model import InverseConfig

    model = SimpleNamespace(cfg=InverseConfig(**TOY, **JOINT, fragment_cuts=2), cross=object())
    spectra = ToySpectra(3, np.random.default_rng(18))
    cands = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["a", "b", "c"],
                          "smiles": ["CCO", "CCN", "CCO"], "formula": ["C2H6O", "C2H7N", "C2H6O"]})
    queries = pl.DataFrame({"qid": [0, 1], "spectra": [[0, 1], [2]]})
    monkeypatch.setattr(score, "MOL_CHUNK", 1)
    monkeypatch.setattr(score, "MOL_ENTRIES", 2048)
    monkeypatch.setattr(score, "GRAPH_ROWS", 2)
    monkeypatch.setattr(score, "PAIR_CHUNK", 4)
    monkeypatch.setattr(score, "BLOCK_CANDS", 2)
    with score.JointScoringContext(model, {"max_peaks": 32}, cands, spectra, "cpu", workers=1) as context:
        prepared = context.prepare(np.arange(3), queries)
        assert len(prepared.blocks) > 1
        assert prepared.blocks.match_windows is None
        with score.JointScoringContext(model, {"max_peaks": 32}, cands, spectra, "cpu", workers=0,
                                       mapped_rows=(context.fp_rows, context.graph_rows)) as local:
            optimized = local.prepare(np.arange(3), queries)
            assert optimized.blocks.match_windows is not None
            direct_blocks = list(score.block_items(optimized.blocks, workers=2, threaded=True))
        for direct, future, threaded in zip(
            direct_blocks, prepared.items, score.block_items(prepared.blocks, workers=2, threaded=True), strict=True,
        ):
            for worker in (future.result(), threaded):
                for key in ("cand", "cand_mol", "pair_cand", "pair_spec", "pair_ann", "frag", "fmask", "fstat"):
                    assert torch.equal(direct[key], worker[key]), "worker mapping differs: "+key
                for (a, ac), (b, bc) in zip(direct["chunks"], worker["chunks"], strict=True):
                    assert ac == bc
                    assert torch.equal(a, b), "worker collated molecule buffer differs"


def test_domain_scoring_reduces_to_columns_only():
    with pytest.raises(ValueError, match="no pair sink"):
        score.score_joint(None, {}, None, None, None, "cpu", 0, pair_sink=lambda *a: None, domains=("",))
    with pytest.raises(ValueError, match="no pair sink"):
        score.score_joint(None, {}, None, None, None, "cpu", 0, domains=())


@pytest.mark.gpu
@torch.no_grad()
def test_domains_match_one_pass_per_domain_and_restore_conditioning(monkeypatch):
    from test_inverse import JOINT, TOY, ToySpectra

    from casmi.data.domains import DOMAIN_INDEX
    from casmi.inverse.model import InverseConfig, InverseModel

    torch.manual_seed(13)
    model = InverseModel(InverseConfig(**TOY, **JOINT, dropout=0., zero_init=False, fragment_cuts=0)).cuda().eval()
    spectra = ToySpectra(3, np.random.default_rng(18))
    cands = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["a", "b", "c"],
                          "smiles": ["CCO", "CCN", "CCO"], "formula": ["C2H6O", "C2H7N", "C2H6O"]})
    queries = pl.DataFrame({"qid": [0, 1], "spectra": [[0, 1], [2]]})
    monkeypatch.setattr(score, "MOL_CHUNK", 4)
    monkeypatch.setattr(score, "MOL_ENTRIES", 2048)
    monkeypatch.setattr(score, "GRAPH_ROWS", 2)
    monkeypatch.setattr(score, "PAIR_CHUNK", 4)
    monkeypatch.setattr(score, "BLOCK_CANDS", 2)

    def one(domain):
        model.spec.condition_domain_as(domain)
        try:
            return score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cuda", 0)
        finally:
            model.spec.condition_domain_as(None)

    model.spec.condition_domain_as("orbitrap")  # a served conditioning the call must leave in place
    both = score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cuda", 0, domains=("", "qtof"))
    assert int(model.spec.domain_as) == DOMAIN_INDEX["orbitrap"]
    model.spec.condition_domain_as(None)
    own, qtof = one(""), one("qtof")
    assert both.columns == ["qid", "ik14", *(f"{c}_own" for c in own.columns[2:]), *(f"{c}_qtof" for c in qtof.columns[2:])]
    for ref, tag in ((own, "own"), (qtof, "qtof")):
        for c in ref.columns[2:]:
            np.testing.assert_allclose(both[f"{c}_{tag}"].to_numpy(), ref[c].to_numpy(), atol=1e-5, rtol=0)
    assert not np.allclose(both["inv_mean_own"].to_numpy(), both["inv_mean_qtof"].to_numpy())
