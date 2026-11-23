"""CPU checks for persistent scorer preparation; no model executes here."""
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.inverse import score


class FakeCache:
    def __init__(self):
        self.calls = 0

    def rows(self, smiles):
        self.calls += 1
        return np.array([{"C": 1, "CC": 3}[s] for s in smiles], np.int64)


def context_fixture(monkeypatch):
    fp, graph = FakeCache(), FakeCache()
    monkeypatch.setattr(score, "fp_cache", lambda: fp)
    monkeypatch.setattr(score, "graph_cache", lambda: graph)
    monkeypatch.setattr(score.FingerprintStore, "cached", lambda cache: np.zeros(4))
    monkeypatch.setattr(score.GraphStore, "cached", lambda cache: np.zeros(4))
    monkeypatch.setattr(score, "spectrum_peaks", lambda *args: (np.array([50.0]), np.array([1.0])))
    # Bookkeeping only: no stores, so nothing is collated.
    monkeypatch.setattr(score.JointBlocks, "uploads", lambda self, workers, device: (x for x in ()))
    model = SimpleNamespace(cross=None, cfg=SimpleNamespace(cross_peaks=0, fragment_cuts=0, fragment_alternatives=0))
    spectra = SimpleNamespace(adduct_id=np.array([0, 0]), precursor_mz=np.array([100., 101.]),
                              adducts=SimpleNamespace(charge=np.array([1]), carrier_mass=np.array([1.])))
    cands = pl.DataFrame({"qid": [1, 1, 2], "smiles": ["CC", "C", "C"], "ik14": ["a", "b", "c"]})
    queries = pl.DataFrame({"qid": [1, 2], "spectra": [[0], [1]]})
    return score.JointScoringContext(model, {"max_peaks": 4}, cands, spectra, "cpu", workers=0), fp, graph, queries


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


@pytest.mark.parametrize("rows", [np.array([-1]), np.array([3]), np.array([0.5]), np.array([[0]])])
def test_context_rejects_bad_candidate_indices(monkeypatch, rows):
    context, _, _, queries = context_fixture(monkeypatch)
    with context, pytest.raises(ValueError, match="integer indices"):
        context.prepare(rows, queries)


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

    expected = {}
    score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cuda", 0,
                      pair_sink=collect(expected), capture=True)
    with score.JointScoringContext(model, {"max_peaks": 32}, cands, spectra, "cuda", workers=2) as context:
        prepared = context.prepare(np.arange(3), queries)
        tail = context.prepare(np.array([2]), queries.filter(pl.col("qid") == 1))
        observed = {}
        assert context.score(prepared, pair_sink=collect(observed)) is None
        assert expected.keys() == observed.keys()
        for key in expected:  # the same captured graphs on the same inputs
            for x, y in zip(expected[key], observed[key], strict=True):
                assert torch.equal(x, y), key
        preserved = {key: tuple(x.clone() for x in values) for key, values in observed.items()}
        tail_values = {}
        context.score(tail, pair_sink=collect(tail_values))
        for key in preserved:
            for x, y in zip(preserved[key], observed[key], strict=True):
                assert torch.equal(x, y)
        for x, y in zip(expected[2, 2], tail_values[0, 2], strict=True):
            torch.testing.assert_close(x, y, atol=1e-5, rtol=0)
        assert context.last_timings["gpu_timeline_seconds"]["pair"] > 0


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


def toy_blocks(monkeypatch, alternatives=0, **chunks):
    from test_inverse import JOINT, TOY, ToySpectra, plant_fragment_ions

    from casmi.inverse.model import InverseConfig

    model = SimpleNamespace(cfg=InverseConfig(**TOY, **JOINT, fragment_cuts=2, fragment_alternatives=alternatives),
                            cross=object())
    rng = np.random.default_rng(18)
    spectra = ToySpectra(3, rng)
    for s, smiles in enumerate(["CCN", "CCO", "c1ccccc1O"]):  # each query's spectra explained by a candidate of it
        plant_fragment_ions(spectra, s, smiles, 3, rng)
    cands = pl.DataFrame({"qid": [0, 0, 1, 1, 1], "ik14": ["a", "b", "c", "d", "e"],
                          "smiles": ["CCO", "CCN", "CCO", "c1ccccc1O", "CC(=O)O"],
                          "formula": ["C2H6O", "C2H7N", "C2H6O", "C6H6O", "C2H4O2"]})
    queries = pl.DataFrame({"qid": [0, 1], "spectra": [[0, 1], [2]]})
    for name, value in ({"MOL_CHUNK": 1, "MOL_ENTRIES": 2048, "GRAPH_ROWS": 2, "PAIR_CHUNK": 1, "BLOCK_CANDS": 3}
                        | chunks).items():
        monkeypatch.setattr(score, name, value)
    return model, spectra, cands, queries


@pytest.mark.parametrize("alternatives", [0, 9])  # at least cross_peaks + 1 (`InverseConfig`)
def test_forked_part_collation_matches_whole_block_matching(monkeypatch, alternatives):
    """Parts collated by ring workers equal parts collated here, and a block's parts (each pair range matched against
    its own molecules' fragments) equal the block matched at once, as one process collated it before parts."""
    from casmi.inverse.atom_masks import pack_atom_masks
    from casmi.inverse.fragments import alternatives as match_alternatives
    from casmi.inverse.fragments import match_fragments, molecule_fragments

    model, spectra, cands, queries = toy_blocks(monkeypatch, alternatives)
    with score.JointScoringContext(model, {"max_peaks": 32}, cands, spectra, "cpu", workers=3) as context:
        prepared = context.prepare(np.arange(5), queries)
        blocks = prepared.blocks
        assert len(blocks) == 2 and blocks.match_windows is not None
        assert sum(part.kind == score.PAIRS for part in blocks.parts) > 2  # pair ranges of PART_PAIR_CHUNKS pairs
        seen = 0
        for j, (part, host, device) in enumerate(prepared.items):
            assert part == blocks.parts[j]
            direct = blocks._collate(part, blocks.plans[part.block])
            assert host.keys() == direct.keys()
            for k in direct:
                assert host[k] is device[k] or torch.equal(host[k], device[k])
                assert torch.equal(host[k], direct[k]), (j, k)
            seen += 1
        assert seen == len(blocks.parts)
        for i in range(len(blocks)):
            item, p = blocks[i], blocks.plans[i]
            pair_cand, pair_spec = blocks._pairs(p)
            assert torch.equal(item["pair_cand"], torch.from_numpy(pair_cand))
            P, L = len(pair_cand), 1 + blocks.cross_peaks
            frags = molecule_fragments(*blocks.graphs.gather(p.uniq), blocks.fragment_cuts)
            code, mask = np.zeros((P, L), np.uint8), np.zeros((P, L, 2), np.uint64)
            stat = np.zeros((P, L, 3), np.float32)
            match_fragments(*frags, p.cand_mol[pair_cand], pair_spec, blocks.query_mz, blocks.query_n,
                            blocks.spec_deltas, code, mask, stat)
            assert code[:, 1:].any(), i  # planted ions matched: the evidence compared is not all empty
            np.testing.assert_array_equal(item["frag"].numpy(), code)
            np.testing.assert_array_equal(item["fmask"].numpy(), mask.view(np.int64))
            np.testing.assert_array_equal(item["fstat"].numpy(), stat)
            if alternatives:
                alt = match_alternatives(frags, p.cand_mol[pair_cand], pair_spec, blocks.query_mz, blocks.query_n,
                                         blocks.spec_deltas, alternatives)
                alt["mask"] = pack_atom_masks(alt["mask"])
                assert item["alternatives"].keys() == alt.keys() - {"count"}
                assert (alt["query"] == -1).any()
                for k, v in item["alternatives"].items():
                    np.testing.assert_array_equal(v.numpy(), alt[k], err_msg=k)


def test_block_parts_of_whole_blocks_are_the_ring_parts(monkeypatch):
    """A store of whole blocks (`block_parts`) feeds scoring the parts the ring would, its first parts with the
    block's annotation rows where the ring's carry each candidate's formula; both give every block's pairs."""
    model, spectra, cands, queries = toy_blocks(monkeypatch, 9)
    with score.JointScoringContext(model, {"max_peaks": 32}, cands, spectra, "cpu", workers=2) as context:
        prepared = context.prepare(np.arange(5), queries)
        blocks = prepared.blocks
        ring = [(part, {k: v.clone() for k, v in host.items()}) for part, host, _ in prepared.items]
        whole = list(score.block_parts(blocks, "cpu"))
    assert [part for part, _ in ring] == [part for part, _, _ in whole]
    for (part, a), (_, b, _) in zip(ring, whole, strict=True):
        if part.first:
            assert a.pop("cand_formula") is not None and set(b) - set(a) == {"pair_ann"}
            item = blocks[part.block]
            for pairs in (score.pair_indices(a["cand_pairs"].numpy(), a["cand_spec_lo"].numpy()),
                          score.device_pair_indices(a["cand_pairs"], a["cand_spec_lo"], part.pairs)):
                for got, want in zip(pairs, (item["pair_cand"], item["pair_spec"]), strict=True):
                    assert torch.equal(torch.as_tensor(got), want)
            pair_cand, pair_spec = (t.numpy() for t in (item["pair_cand"], item["pair_spec"]))
            np.testing.assert_array_equal(blocks.pair_ann(a["cand"].numpy(), pair_cand, pair_spec),
                                          b.pop("pair_ann").numpy())
            for lo in range(part.pairs):  # every slice is the slice of the whole
                got = score.pair_indices(a["cand_pairs"].numpy(), a["cand_spec_lo"].numpy(), lo, part.pairs)
                np.testing.assert_array_equal(got, (pair_cand[lo:], pair_spec[lo:]))
        assert a.keys() == b.keys()
        for k in a:
            assert torch.equal(a[k], b[k]), k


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


def test_scoring_runs_a_block_mix_within_its_declared_compile_budget(monkeypatch):
    """Scoring's compiled bodies (`JointFunctions`) declare their specialisations (`compile_static`'s variants: two
    per body, for its one static shape) and stay within them over blocks of every kind: a full and a short block,
    tower batches and pair ranges, with and without the pair output. Dynamo's own limit is put below the declared
    budget, so the budget alone governs, and with `fail_on_recompile_limit_hit` any specialisation past it fails.
    Scoring again reuses the bodies, declaring nothing more. (The host setup of test_cuda_graph's budget test.)"""
    from test_inverse import JOINT, TOY

    from casmi import cuda_graph
    from casmi.inverse.model import InverseConfig, InverseModel

    model, spectra, cands, queries = toy_blocks(monkeypatch)
    torch.manual_seed(13)
    model = InverseModel(InverseConfig(**TOY, **JOINT, dropout=0., zero_init=False, fragment_cuts=2)).eval()
    compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, mode=None, **kw: compile(fn, backend="eager", **kw))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 1)
    monkeypatch.setattr(torch._dynamo.config, "fail_on_recompile_limit_hit", False)
    monkeypatch.setattr(cuda_graph, "_DECLARED", 0)
    torch._dynamo.reset()
    try:
        pairs = []
        scored = score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cpu", 2)
        score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cpu", 2,
                          pair_sink=lambda dest, spec, scores, states: pairs.append(len(dest)))
        assert score.BLOCK_CANDS == 3 and cands.height == 5  # a full block and a short one, each of several parts
        # Two bodies (molecules, pairs) of two variants each, for each pair output (without, with states).
        assert cuda_graph._DECLARED == 2 * 2 * 2
        assert sum(pairs) == 7  # every (spectrum, candidate) pair: 2 + 2 + 3 x 1
        for c in scored.columns[2:]:
            assert np.isfinite(scored[c].to_numpy()).all(), c
        again = score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cpu", 2)
        assert cuda_graph._DECLARED == 8
        assert scored.equals(again)
        assert torch._dynamo.config.recompile_limit == 1 and not torch._dynamo.config.fail_on_recompile_limit_hit
    finally:
        torch._dynamo.reset()


def test_dynamic_part_claims_score_bitwise_as_the_static_deal(monkeypatch):
    """Ring workers claiming parts as they come free (the default) score every pair and candidate bit for bit as the
    static deal (worker w: parts w, w + W, ...) and as one worker does, though here the first part is slow, so the
    dynamic workers fill later parts before it: the consumer takes parts in order, whoever filled them."""
    import time

    from test_inverse import JOINT, TOY

    from casmi.batchring import BatchRing
    from casmi.inverse.model import InverseConfig, InverseModel

    _, spectra, cands, queries = toy_blocks(monkeypatch)
    torch.manual_seed(13)
    model = InverseModel(InverseConfig(**TOY, **JOINT, dropout=0., zero_init=False, fragment_cuts=2)).eval()
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)  # eager: the parity is the ring's, not a compiler's
    monkeypatch.setattr(score, "cpu_grant", lambda: 3)  # three workers on any grant (they mostly sleep)
    fill = score.JointBlocks.fill

    def slow_first(self, j, buf):
        if j == 0:
            time.sleep(0.5)
        fill(self, j, buf)

    monkeypatch.setattr(score.JointBlocks, "fill", slow_first)
    def keep(x):  # a pair sink's argument, copied: a tensor, a dict of them or None
        return {k: v.clone() for k, v in x.items()} if isinstance(x, dict) else None if x is None else x.clone()

    runs = []
    for dynamic, workers in ((True, 3), (False, 3), (True, 1)):
        rings, pairs = [], []
        monkeypatch.setattr(score, "BatchRing", lambda *a, d=dynamic, made=rings, **k:
                            made.append(BatchRing(*a, dynamic=d, **k)) or made[-1])
        scored = score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cpu", workers,
                                   pair_sink=lambda *t, out=pairs: out.append([keep(x) for x in t]))
        assert [ring.workers for ring in rings] == [workers]
        runs.append((scored, pairs, rings[0].timeline()))
    first = runs[0][2]
    assert (first["filled"][1:4] < first["filled"][0]).all()  # the dynamic workers filled parts out of order
    (want, want_pairs, _), *others = runs
    assert want.height == cands.height and len(want_pairs) > 1
    for got, got_pairs, _ in others:
        assert got.equals(want)
        assert len(got_pairs) == len(want_pairs)
        for a, b in zip(got_pairs, want_pairs, strict=True):
            for x, y in zip(a, b, strict=True):
                if isinstance(x, dict):
                    assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
                else:
                    assert (x is None and y is None) or torch.equal(x, y)
