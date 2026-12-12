"""Synthetic grammar checks only. No corpus, releases or trained model."""

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.aligned.writer import Writer, WriterConfig
from casmi.denovo.tokens import Vocab, heavy_counts, tokenize
from casmi.writer.feasibility import CompletionMask, FeasibleWorkspace


def vocabulary(texts=()):
    return Vocab.build(set("()123=-#:CO") | {piece for text in texts for piece in tokenize(text)})


def mask(vocab, formula, length=32, syntax=True):
    remaining = torch.as_tensor(heavy_counts(formula), dtype=torch.float32)[None]
    return CompletionMask(vocab, remaining, torch.tensor(1), length, syntax=syntax)


def after(prefix, formula, length=32, extra=(), syntax=True):
    v = vocabulary(extra)
    m = mask(v, formula, length, syntax)
    atoms = torch.as_tensor(v.atoms())
    for token in v.encode(prefix)[1:-1]:
        assert m.allowed()[0, token], (prefix, v.tokens[token])
        m.advance(torch.tensor([int(token)]), torch.tensor([True]))
        m.remaining.sub_(atoms[token])
        m.position.add_(1)
    return {s for s, b in zip(v.tokens, m.allowed()[0].tolist(), strict=True) if b}


def witness(texts):
    """Replay each valid token at its *tightest* capacity, including EOS."""
    vocab = vocabulary(texts)
    atoms = torch.as_tensor(vocab.atoms(), dtype=torch.float32)
    grouped = defaultdict(list)
    for text in texts:
        ids = vocab.encode(text)
        grouped[len(ids)].append(ids)
    total = 0
    for length, rows in grouped.items():
        batch = torch.as_tensor(np.stack(rows), dtype=torch.long)
        pos = torch.tensor(0)
        remaining = atoms[batch].sum(1)
        m = CompletionMask(vocab, remaining, pos, length)
        assert m.syntax
        active = torch.ones(len(rows), dtype=torch.bool)
        for token in batch[:, 1:].T:
            pos.add_(1)
            yes = m.allowed().gather(1, token[:, None])[:, 0]
            assert yes.all(), (vocab.decode(batch[~yes][0]), int(pos))
            m.advance(token, active)
            remaining.sub_(atoms[token])
        assert (remaining == 0).all()
        total += len(rows)
    return total


def walks(limit, dots):
    """Independently enumerate carbon walks of simple graphs, regardless of valence.

    Construct complete branches with their first atom as one operation. Keep an
    actual undirected edge set for ring closure, including endpoint reuse.
    """

    def visit(text, n, head, stack, rings, edges):
        if len(text) + len(stack) + len(rings) > limit:
            return
        if not stack and not rings:
            yield text
        if len(text) >= limit:
            return
        chain = edges | {(head, n)}
        for bond in ("", "="):
            yield from visit(text + bond + "C", n + 1, n, stack, rings, chain)
        yield from visit(text + "(C", n + 1, n, stack + (head,), rings, chain)
        if dots:
            yield from visit(text + ".C", n + 1, n, stack, rings, edges)
        if stack:
            yield from visit(text + ")", n, stack[-1], stack[:-1], rings, edges)
        for label in ("1", "2"):
            open_ = rings.copy()
            if label not in rings:
                open_[label] = head
                yield from visit(text + label, n, head, stack, open_, edges)
            else:
                other = open_.pop(label)
                edge = tuple(sorted((head, other)))
                if other != head and edge not in edges:
                    yield from visit(text + label, n, head, stack, open_, edges | {edge})

    yield from visit("C", 1, 0, (), {}, set())


@pytest.mark.parametrize("dots", [False, True])
def test_independent_walks(dots):
    n = witness(list(walks(9, dots)))
    print("independent carbon walks", dots, n)
    assert n > 100


@pytest.mark.parametrize(
    "texts",
    [
        [
            "C1CC1",
            "C=1CC1",
            "C1CC-1",
            "C(=O)(=O)",
            "C(C(C1))1",
            "C(C(C1))=1",
            "C(CC1)1",
            "C1(C)CC1",
            "C1(CC2)CC12",
            "C12CC1CC2",
            "C1CC1C1CC1",
            "C%10CC%10",
            "C(=C)1CC1",
        ],
        ["C1.C1", "C12.C1.C2", "C=1.C1", "[NH4+].[Cl-]", "[NH4+]", "[O-]C=O", "[O-][N+](=O)C"],
        ["[H]C([H])([H])[H]", "[H][H]", "[2H]O[2H]"],
        ["c1ccccc1", "Clc1cc(Br)ccn1", "c1cc[nH]c1", "F/C=C/F", "N#CC(=O)O"],
    ],
)
def test_valid_spelling_fixtures(texts):
    assert witness(texts) == len(texts)


@pytest.mark.parametrize("syntax", [False, True])
def test_capacity_boundary_includes_bos_and_eos(syntax):
    assert after("", "C3", 4, syntax=syntax) == set()
    assert after("C", "C3", 5, syntax=syntax) == {"C"}
    assert after("CCC", "C3", 5, syntax=syntax) == {"<eos>"}


def test_branch_ring_and_endpoint_impossibility():
    assert after("C(", "C2", 6) == {"C"}
    assert after("C(C", "C2", 6) == {")"}
    assert after("C1CC", "C3", 7) == {"1"}
    assert "1" not in after("C1", "C3")
    assert not {"1", "2", "3"} & after("C", "C2")
    assert "2" not in after("C1", "C3")
    assert "1" in after("C", "C2", extra=["."])
    assert not {"1", "(", ")"} & after("C", "C4", 7)
    assert "1" in after("C", "C4", 8)
    assert "<eos>" not in after("C1(CC", "C3")
    # The parent owns the open label. Returning would strand it on itself.
    assert ")" not in after("C1(CC", "C3")
    assert "1" in after("C1(CC", "C3")


def test_unknown_dialect_falls_back_to_capacity():
    v = Vocab.build({"<future-syntax>", "C", "("})
    a, b = mask(v, "C2"), mask(v, "C2", syntax=False)
    assert not a.syntax
    assert torch.equal(a.allowed(), b.allowed())
    assert a.allowed()[0, v.index["("]]


def test_inactive_and_reset():
    v = vocabulary()
    m = mask(v, "C3")
    before = m.allowed().clone()
    for token in ("C", "1", "("):
        m.advance(torch.tensor([v.index[token]]), torch.tensor([False]))
    assert torch.equal(m.allowed(), before)
    for token in ("C", "1", "("):
        m.advance(torch.tensor([v.index[token]]), torch.tensor([True]))
    assert m.depth.item() == 1 and m.rings.any()
    m.reset()
    assert torch.equal(m.allowed(), before)


def test_inventory_gather_equivalent_to_native_broadcast():
    v = vocabulary(["Cl", "[N+]", "[H]", "c1ccccc1"])
    atoms = torch.as_tensor(v.atoms())
    left = torch.zeros(65, atoms.shape[1])
    left[:, 0] = torch.arange(65) % 3
    left[:, 1] = torch.arange(65) % 2
    left[::4, 2] = 1
    native = (atoms[None] <= left[:, None]).all(-1)
    native[:, :3] = False
    native[:, v.eos] = (left == 0).all(1)
    m = CompletionMask(v, left, torch.tensor(1), 162, syntax=False)
    assert torch.equal(m.allowed(), native)


@pytest.mark.parametrize("prior", [False, True])
@torch.inference_mode()
def test_cpu_writer_guided_workspace_mask_and_failure(prior, monkeypatch):
    v = vocabulary()
    cfg = WriterConfig(
        vocab=len(v.tokens), d=32, heads=2, dec_layers=1, enc_layers=1, d_alt=8, mass_bands=4, max_len=4
    )
    model = Writer(cfg, v).eval()
    memory = torch.zeros(2, 3, cfg.d)
    keys = torch.ones(2, 3, dtype=torch.bool)
    work = FeasibleWorkspace(
        model,
        v,
        memory,
        keys,
        memory if prior else None,
        keys if prior else None,
        model.token_atoms,
        width=3,
        length=4,
        use_prior=prior,
    )
    formula = torch.as_tensor(np.stack([heavy_counts("C2"), heavy_counts("C3")]), dtype=torch.float32)
    work.reset(formula)
    for _ in range(3):
        work._body()
    assert work.done.tolist() == [True] * 3 + [False] * 3
    assert work.score_cond[:3].isfinite().all() and torch.isneginf(work.score_cond[3:]).all()
    assert all(v.decode(row) == "CC" for row in work.ids[:3])
    assert work.ids[:3, -1].eq(v.eos).all()
    work.reset(formula)
    assert work.cond_cache.position.item() == 0 and not work.grammar.seen.any()
    assert not work.done.any()

    # Only device graph capture is substituted. Exercise the real q_batch,
    # prefix, failed-trajectory and optional hydrogen handling in sample_rounds.
    monkeypatch.setattr(work, "capture", lambda *args: None)
    monkeypatch.setattr(work, "graph", SimpleNamespace(replay=work._body))
    ids, scores, _, done = work.sample_rounds(formula, 1)
    assert ids.shape == (2, 3, 4)
    assert done[0].all() and not done[1].any()
    assert torch.isneginf(scores[1]).all()


def test_cpu_full_graph_advance():
    texts = ["C1CC1", "C(C)O", "C=COC"]
    v = vocabulary(texts)
    expected = torch.as_tensor(np.stack([v.encode(s) for s in texts]), dtype=torch.long)
    atoms = torch.as_tensor(v.atoms(), dtype=torch.float32)
    pos = torch.tensor(1)
    state = CompletionMask(v, atoms[expected].sum(1), pos, expected.shape[1])
    active = torch.ones(len(texts), dtype=torch.bool)

    def step(tok):
        allowed = state.allowed()
        state.advance(tok, active)
        state.remaining.sub_(atoms[tok])
        state.position.add_(1)
        return allowed

    traced = []

    def eager(graph, inputs):
        traced.append(graph)
        return graph.forward

    compiled = torch.compile(step, backend=eager, fullgraph=True)
    for token in expected[:, 1:].T:
        result = compiled(token)
        assert result.gather(1, token[:, None]).all()
    assert len(traced) == 1
    assert not state.remaining.any() and not state.rings.any()
