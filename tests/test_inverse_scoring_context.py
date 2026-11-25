"""CPU checks for persistent scorer preparation, part collation and scoring's order (a toy model, eager)."""
import dataclasses
import json
import os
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
    # Bookkeeping only: no stores, so nothing is collated.
    monkeypatch.setattr(score.JointBlocks, "uploads", lambda self, workers, device: (x for x in ()))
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
    # The tower batch the shrunk constants describe (the module's is built from them at import): one molecule a
    # batch, so a block has several tower parts, and a toy model's eager tower runs on a few slots, not 4,097.
    monkeypatch.setattr(score, "TOWER_SHAPE", dataclasses.replace(
        score.TOWER_SHAPE, mols=score.MOL_CHUNK + 1, entries=score.MOL_ENTRIES, graph_rows=score.GRAPH_ROWS))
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
            direct = blocks._collate(part, blocks._plan(part.block))  # here, from the caches
            assert host.keys() == direct.keys()
            for k in direct:
                assert host[k] is device[k] or torch.equal(host[k], device[k])
                assert torch.equal(host[k], direct[k]), (j, k)
            seen += 1
        assert seen == len(blocks.parts)
        for i in range(len(blocks)):
            item, p = blocks[i], blocks._plan(i)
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
    per body, for its one static shape) and each body stays within its own declaration over blocks of every kind: a
    full and a short block, tower batches and pair ranges, with and without the pair output. A specialisation is what
    a static compile keys on: each input's dtype and shape and the grad mode, recorded here per compiled body in place
    of Dynamo (whose process-wide budget test_cuda_graph covers), so the check is per body and costs no tracing.
    Scoring again reuses the bodies, declaring and specialising nothing more."""
    from test_inverse import JOINT, TOY

    from casmi import cuda_graph
    from casmi.inverse.model import InverseConfig, InverseModel

    _, spectra, cands, queries = toy_blocks(monkeypatch)
    torch.manual_seed(13)
    model = InverseModel(InverseConfig(**TOY, **JOINT, dropout=0., zero_init=False, fragment_cuts=2)).eval()
    seen = []  # per compiled body: (its function, the specialisations it was called with)

    def compile(fn, **kw):
        keys = set()
        seen.append((fn, keys))

        def call(batch):
            keys.add((torch.is_grad_enabled(), tuple((k, v.dtype, tuple(v.shape)) for k, v in sorted(batch.items()))))
            return fn(batch)
        return call

    monkeypatch.setattr(torch, "compile", compile)
    declared = []  # each compile_static call's declared variants (the budget, whichever route cuda_graph takes)
    static = cuda_graph.compile_static
    monkeypatch.setattr(score, "compile_static", lambda body, **kw: declared.append(kw["variants"]) or static(body, **kw))
    pairs = []
    scored = score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cpu", 2)
    score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cpu", 2,
                      pair_sink=lambda dest, spec, scores, states: pairs.append(len(dest)))
    assert score.BLOCK_CANDS == 3 and cands.height == 5  # a full block and a short one, each of several parts
    # Two bodies (molecules, pairs) of two variants each, for each pair output (without, with states).
    assert declared == [2] * 4 and len(seen) == 4
    assert all(1 <= len(keys) <= 2 for _, keys in seen), [len(keys) for _, keys in seen]
    assert sum(pairs) == 7  # every (spectrum, candidate) pair: 2 + 2 + 3 x 1
    for c in scored.columns[2:]:
        assert np.isfinite(scored[c].to_numpy()).all(), c
    before = [set(keys) for _, keys in seen]
    again = score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cpu", 2)
    assert declared == [2] * 4 and [keys for _, keys in seen] == before
    assert scored.equals(again)


def eager_scoring(monkeypatch):
    """A toy model scored eagerly over `toy_blocks` (no compiler: what is compared is collation and order), and
    `run(workers)`: (its scores, every pair sink call's arguments, copied)."""
    from test_inverse import JOINT, TOY

    from casmi.inverse.model import InverseConfig, InverseModel

    _, spectra, cands, queries = toy_blocks(monkeypatch)
    torch.manual_seed(13)
    model = InverseModel(InverseConfig(**TOY, **JOINT, dropout=0., zero_init=False, fragment_cuts=2)).eval()
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)

    def keep(x):
        return {k: v.clone() for k, v in x.items()} if isinstance(x, dict) else None if x is None else x.clone()

    def run(workers, *, mapped=None, prepared=None):
        pairs = []
        scored = score.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cpu", workers,
                                   pair_sink=lambda *t: pairs.append([keep(x) for x in t]), mapped=mapped,
                                   prepared=prepared)
        return scored, pairs

    return cands, run


def assert_same_scores(a, b):
    (scored, pairs), (want, want_pairs) = a, b
    assert scored.equals(want) and len(pairs) == len(want_pairs) > 1
    for got, exp in zip(pairs, want_pairs, strict=True):
        for x, y in zip(got, exp, strict=True):
            if isinstance(x, dict):
                assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
            else:
                assert (x is None and y is None) or torch.equal(x, y)


def test_a_table_scored_window_by_window_scores_as_one_window(monkeypatch):
    """Windows of one block (each planned while the one before is scored, its ring started as that one's last block
    begins) score every pair and candidate bit for bit as one window of the whole table, and drop each window's
    plans once it is scored."""
    from casmi.batchring import BatchRing

    cands, run = eager_scoring(monkeypatch)
    want = run(2)
    rings, made = [], []
    monkeypatch.setattr(score, "WINDOW_BLOCKS", 1)
    monkeypatch.setattr(score, "BatchRing", lambda *a, **k: rings.append(BatchRing(*a, **k)) or rings[-1])
    uploads = score.JointBlocks.uploads
    monkeypatch.setattr(score.JointBlocks, "uploads", lambda self, *a: made.append(self) or uploads(self, *a))
    got = run(2)
    assert_same_scores(got, want)
    (blocks,) = made
    assert len(blocks.windows) == len(rings) == len(blocks) == 2 and blocks.plans == {}
    assert [len(r.sizes) for r in rings] == [len(blocks.planned[k]) for k in range(2)]
    assert len(blocks.parts) == sum(len(r.sizes) for r in rings)


def test_parts_claimed_out_of_order_score_bitwise_as_one_worker(monkeypatch):
    """Ring workers claim parts as they come free; here the first part is slow, so the other workers fill later parts
    before it. Every pair and candidate scores bit for bit as one worker does: the consumer takes parts in order,
    whoever filled them."""
    import time

    from casmi.batchring import BatchRing

    cands, run = eager_scoring(monkeypatch)
    monkeypatch.setattr(score, "cpu_grant", lambda: 3)  # three workers on any grant (they mostly sleep)
    fill = score.JointBlocks.fill

    def slow_first(self, j, buf):
        if j == 0:
            time.sleep(0.5)
        fill(self, j, buf)

    monkeypatch.setattr(score.JointBlocks, "fill", slow_first)
    runs = []
    for workers in (3, 1):
        rings = []
        monkeypatch.setattr(score, "BatchRing", lambda *a, made=rings, **k: made.append(BatchRing(*a, **k)) or made[-1])
        runs.append(run(workers))
        assert [ring.workers for ring in rings] == [workers]
        if workers == 3:
            first = rings[0].timeline()
            assert (first["filled"][1:4] < first["filled"][0]).all()  # the workers filled parts out of order
    assert_same_scores(runs[1], runs[0])


def test_two_threads_scoring_at_once_each_score_as_one_alone(monkeypatch):
    """The kaggle overlay scores a pool's parts on one thread per GPU (`submit.py`'s split), so each thread's rings
    fork while the other thread scores. Each still scores bit for bit as it does alone."""
    import threading

    cands, run = eager_scoring(monkeypatch)
    want = run(2)
    got, errors = [None, None], []

    def one(k):
        try:
            got[k] = run(2)
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=one, args=(k,)) for k in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads)
    if errors:
        raise errors[0]
    for g in got:
        assert_same_scores(g, want)


def test_cpu_scoring_autocast_never_asks_cuda_for_bf16(monkeypatch):
    """Scoring's autocast (`cuda_autocast`) on a CPU device is disabled without touching CUDA, even where CUDA AMP is
    available: an enabled `torch.autocast("cuda", dtype=torch.bfloat16)` asks the current device for bf16 support, which
    initialises CUDA in a CPU scorer (the conftest's gpu-mark guard caught it on a host with a visible GPU). On a CUDA
    device it is the plain bf16 autocast, and off for a None dtype."""
    from casmi.device import cuda_autocast

    def refuse(*_args, **_kwargs):
        raise AssertionError("a CPU scorer asked CUDA for bf16 support")

    monkeypatch.setattr(torch.cuda.amp.common, "amp_definitely_not_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", refuse)
    for device in ("cpu", torch.device("cpu")):
        with cuda_autocast(device, torch.bfloat16):
            assert not torch.is_autocast_enabled("cuda")
            assert torch.equal(torch.ones(2) @ torch.ones(2), torch.tensor(2.0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *_a, **_k: True)
    with cuda_autocast("cuda", torch.bfloat16):
        assert torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
    with cuda_autocast("cuda", None):  # an fp32 reference read (`inference_autocast_dtype`'s None)
        assert not torch.is_autocast_enabled("cuda")


def wrong_records(store) -> dict:
    """A cache store's record arrays replaced in place by wrong ones (its offsets kept), so a part packed from it
    differs; returns the real ones, to put back."""
    real = {name: x for name, x in vars(store).items() if x is not None and name != "off"}
    for name, x in real.items():
        setattr(store, name, np.full_like(np.asarray(x), 7))
    return real


@pytest.mark.parametrize("window_blocks", [1, 16])  # a table a block (filled ahead), or one for the whole table
def test_parts_packed_from_the_window_table_are_the_parts_packed_from_the_caches(monkeypatch, window_blocks):
    """Every part the ring collates from its window's `MoleculeTable` (tower batches and fragment evidence alike) is
    byte for byte the part collated from the memory-mapped caches, with the same plan. The caches hold other
    molecules first, so the tables' rows are not the cache rows; and once a window is planned the caches are
    replaced by wrong records, so a part that read them and not its table would differ. Each table holds each
    distinct molecule of its window once, its byte count is its `nbytes`, and its arrays are read-only."""
    model, spectra, cands, queries = toy_blocks(monkeypatch, 9)
    monkeypatch.setattr(score.JointBlocks, "table", True)  # opt-in
    score.featurise.ensure(pl.Series(["CCCCCC", "c1ccncc1", "OCCO", "CC(C)C"]),
                           {"fp": score.fp_cache(), "molgraph": score.graph_cache()}, workers=1)
    monkeypatch.setattr(score, "WINDOW_BLOCKS", window_blocks)
    real = {}
    plan = score.JointBlocks.plan

    def poison_after_planning(self, window, *a, **k):  # each ring forks after its plan: its workers see wrong caches
        for store in (self.fps, self.graphs):  # a table is filled from the real records
            for name, x in real.pop(id(store), {}).items():
                setattr(store, name, x)
        out = plan(self, window, *a, **k)
        real.update({id(store): wrong_records(store) for store in (self.fps, self.graphs)})
        return out

    monkeypatch.setattr(score.JointBlocks, "plan", poison_after_planning)
    with score.JointScoringContext(model, {"max_peaks": 32}, cands, spectra, "cpu", workers=2) as context:
        prepared = context.prepare(np.arange(5), queries)
        blocks = prepared.blocks
        ring = [(part, {k: v.clone() for k, v in host.items()}) for part, host, _ in prepared.items]
    for store in (blocks.fps, blocks.graphs):
        for name, x in real.pop(id(store)).items():
            setattr(store, name, x)
    assert len(blocks.tables) == len(blocks.windows) == (2 if window_blocks == 1 else 1)
    assert {part.kind for part, _ in ring} == {score.TOWER, score.PAIRS}
    for i in range(len(blocks)):
        k = next(k for k, w in enumerate(blocks.windows) if i in w)
        window = blocks.order[blocks.blocks[blocks.windows[k][0]][0] : blocks.blocks[blocks.windows[k][-1]][1]]
        table = blocks._table(k, 2)
        assert table.graph_rows.min() >= 4 and table.fp_rows.min() >= 4  # local rows 0.. are not the cache rows
        assert table.graphs.data.flags.writeable is False and table.fps.idx.flags.writeable is False
        assert table.nbytes(blocks.fps, blocks.graphs, blocks.fp_row[window], blocks.graph_row[window]) == \
            blocks.tables[-1]["bytes"] == blocks.tables[k]["bytes"]
        np.testing.assert_array_equal(table.graph_rows, np.unique(blocks.graph_row[window]))
        for r, row in enumerate(table.graph_rows):  # each record the cache's, byte for byte
            np.testing.assert_array_equal(table.graphs.gather(np.array([r]))[0], blocks.graphs.gather(np.array([row]))[0])
        for r, row in enumerate(table.fp_rows):
            for got, want in zip(table.fps.get(r), blocks.fps.get(row), strict=True):
                np.testing.assert_array_equal(got, want)
        mapped, tabled = blocks._plan(i), blocks._plan(i, table)
        assert mapped.fps is blocks.fps and tabled.fps is table.fps
        np.testing.assert_array_equal(mapped.bounds, tabled.bounds)
        for part, host in ring:
            if part.block != i:
                continue
            want, got = blocks._collate(part, mapped), blocks._collate(part, tabled)
            assert want.keys() == got.keys() == host.keys()
            for key in want:
                assert torch.equal(want[key], got[key]) and torch.equal(host[key], want[key]), (part, key)


def test_a_ring_forks_holding_its_own_window_s_plans_alone(monkeypatch):
    """When a window's ring forks, the plans (and so the tables) held here are its window's alone: the window before
    gave its plans up when its own ring forked, so no ring's workers inherit an earlier window's table, and at most
    two tables are alive (the window scored, in its workers, and the one filled ahead). None are left after."""
    from casmi.batchring import BatchRing

    cands, run = eager_scoring(monkeypatch)
    monkeypatch.setattr(score, "WINDOW_BLOCKS", 1)
    monkeypatch.setattr(score.JointBlocks, "table", True)  # opt-in
    held, made = [], []

    def ring(*a, **k):
        (blocks,) = made
        held.append(sorted(blocks.plans))
        return BatchRing(*a, **k)

    monkeypatch.setattr(score, "BatchRing", ring)
    uploads = score.JointBlocks.uploads
    monkeypatch.setattr(score.JointBlocks, "uploads", lambda self, *a: made.append(self) or uploads(self, *a))
    run(2)
    (blocks,) = made
    assert held == [[0], [1]] and blocks.plans == {}


def test_a_table_of_bit_fingerprints_holds_no_values():
    """A table of fingerprints without counts (`val` None) holds their indices alone, each record the store's."""
    from casmi.inverse.data import FingerprintStore
    from casmi.molgraph import GraphStore

    rng = np.random.default_rng(5)
    off = np.r_[0, np.cumsum(rng.integers(0, 6, 30))].astype(np.int64)
    goff = np.r_[0, np.cumsum(rng.integers(3, 9, 30))].astype(np.int64)
    fps = FingerprintStore(rng.integers(0, 2048, off[-1]).astype(np.uint16), None, off)
    graphs = GraphStore(rng.integers(0, 255, goff[-1]).astype(np.uint8), goff)
    fp_rows, graph_rows = np.array([9, 2, 9, 17]), np.array([3, 3, 28, 0])
    table = score.MoleculeTable.read(fps, graphs, fp_rows, graph_rows, threads=2)
    assert table.fps.val is None
    assert score.MoleculeTable.nbytes(fps, graphs, fp_rows, graph_rows) == sum(
        a.nbytes for store in (table.fps, table.graphs) for a in vars(store).values() if a is not None)
    fp_at, graph_at = table.at(fp_rows, graph_rows)
    np.testing.assert_array_equal(table.fps.take(fp_at).idx, fps.take(fp_rows).idx)
    np.testing.assert_array_equal(table.graphs.gather(graph_at)[0], graphs.gather(graph_rows)[0])


def test_npneg_compact_pack_preserves_scores_and_candidate_order(monkeypatch, tmp_path):
    from scripts.inverse2.npneg import evaluate

    cands, run = eager_scoring(monkeypatch)
    caches = {"fp": score.fp_cache(), "molgraph": score.graph_cache()}
    score.featurise.ensure(pl.Series(["C", "CCC", "CCN"]), caches, workers=1)
    rows = score.featurise.ensure(cands["smiles"], caches, workers=1)
    fp_rows, graph_rows = rows["fp"], rows["molgraph"]
    fps = score.FingerprintStore.cached(caches["fp"])
    graphs = score.GraphStore.cached(caches["molgraph"])
    assert (np.diff(graph_rows) < 0).any() and len(np.unique(graph_rows)) < len(graph_rows)
    reference = run(1, mapped=(fp_rows, graph_rows, fps, graphs))
    evaluate.pack_molecules(tmp_path, [fp_rows, graph_rows], fps, graphs, workers=1)
    mapped = evaluate.read_molecules(tmp_path)
    np.testing.assert_array_equal(np.argsort(graph_rows, kind="stable"), np.argsort(mapped[1], kind="stable"))
    assert not mapped[2].idx.flags.writeable and not mapped[3].data.flags.writeable
    assert_same_scores(run(1, mapped=mapped), reference)


def test_npneg_compact_pack_rejects_changed_inputs_or_outputs(tmp_path):
    from scripts.inverse2.npneg import evaluate

    pack = tmp_path / "pack"
    sources = {"roster": tmp_path / "roster"}
    with pytest.raises(ValueError, match="Run the pack command"):
        evaluate.pack_manifest(pack, sources)
    pack.mkdir()
    sources["roster"].write_text("frozen candidates")
    data = pack / "data.npy"
    data.write_bytes(b"compact")
    manifest = {"format": 1, "sources": {"roster": evaluate.stamp(sources["roster"])},
                "files": {data.name: evaluate.stamp(data)}}
    evaluate.write_json(pack / "pack.json", manifest)
    assert evaluate.pack_manifest(pack, sources) == manifest
    replacement = pack / "replacement"
    replacement.write_bytes(b"changed")  # same length and mtime, different inode
    os.utime(replacement, ns=(data.stat().st_atime_ns, data.stat().st_mtime_ns))
    replacement.replace(data)
    with pytest.raises(ValueError, match="changed or addresses different inputs"):
        evaluate.pack_manifest(pack, sources)
    manifest["files"][data.name] = evaluate.stamp(data)
    evaluate.write_json(pack / "pack.json", manifest)
    sources["roster"].write_text("another roster")
    with pytest.raises(ValueError, match="changed or addresses different inputs"):
        evaluate.pack_manifest(pack, sources)


def test_npneg_pair_tape_replays_exact_native_score_parts(monkeypatch, tmp_path):
    from scripts.inverse2.npneg import evaluate

    _, run = eager_scoring(monkeypatch)
    native = score.joint_inputs
    blocks = []

    def gather(*args, **kwargs):
        prepared = native(*args, **kwargs)
        blocks.append(prepared)
        return prepared

    monkeypatch.setattr(score, "joint_inputs", gather)
    expected = run(1)
    ((native_blocks, spec_ids),) = blocks
    path = tmp_path / "pairs"
    binding = {"roster": "fixture"}
    evaluate.write_pair_tape(path, native_blocks, spec_ids, binding, workers=1)
    evaluate.write_pair_tape(path, native_blocks, spec_ids, binding, workers=1)
    tape = evaluate.PairTape(path, binding)
    assert len(tape.positions) > 0 and not tape.positions.flags.writeable
    recipe = {name: getattr(native_blocks, name) for name in ("cross_peaks", "fragment_cuts", "fragment_alternatives")}
    mapped = native_blocks.fp_row, native_blocks.graph_row, native_blocks.fps, native_blocks.graphs
    prepared = tape.prepare(mapped, recipe, 1, torch.device("cpu"))
    assert_same_scores(run(1, prepared=prepared), expected)
    assert len(blocks) == 1 and prepared.blocks.match_windows is None
    with pytest.raises(ValueError, match="another pair recipe"):
        evaluate.PairTape(path, {"roster": "changed"})
    assert evaluate.pair_path(tmp_path, "w1", binding) != evaluate.pair_path(tmp_path, "w1", {"roster": "changed"})
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["files"].pop("fmask.npy")
    evaluate.write_json(path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="changed or addresses another pair recipe"):
        evaluate.PairTape(path, binding)


def test_scores_from_the_window_tables_are_the_scores_from_the_caches(monkeypatch):
    """Scoring from the windows' tables (opt-in) scores every pair and candidate bit for bit as scoring with
    the parts reading the caches does, over one window and over a window a block."""
    cands, run = eager_scoring(monkeypatch)
    for window_blocks in (16, 1):
        monkeypatch.setattr(score, "WINDOW_BLOCKS", window_blocks)
        monkeypatch.setattr(score.JointBlocks, "table", False)
        want = run(2)
        monkeypatch.setattr(score.JointBlocks, "table", True)
        assert_same_scores(run(2), want)


def test_csr_bytes_are_the_bytes_of_the_window():
    from casmi.e2s.graphtable import csr_bytes, csr_window

    rng = np.random.default_rng(3)
    off = np.r_[0, np.cumsum(rng.integers(0, 5, 40))].astype(np.int64)
    columns = {"a": (rng.integers(0, 9, (off[-1], 3)).astype(np.uint16), off),
               "b": (rng.integers(0, 9, off[-1]).astype(np.uint8), off)}
    for rows in (np.array([], np.int64), np.array([0, 3, 3, 39]), np.arange(40)):
        values, offs = csr_window(columns, rows, threads=2, piece=16)
        assert csr_bytes(columns, rows) == sum(v.nbytes for v in values.values()) + sum(o.nbytes for o in offs.values())
