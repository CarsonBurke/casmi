"""Constrained Writer decoding keeps native syntax and exact hydrogen totals."""

import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import parse_formula
from casmi.denovo.smiles_grammar import SmilesGrammar
from casmi.denovo.tokens import Vocab, heavy_counts, tokenize


def _vocab(smiles):
    return Vocab.build(set("()=-#12345") | {t for s in smiles for t in tokenize(s)})


def _replay(grammar, vocab, smiles, formulas, *, valid_final=True):
    batch = len(smiles)
    ids = [vocab.encode(s)[1:] for s in smiles]
    atoms = torch.as_tensor(vocab.atoms())
    remaining = torch.stack([torch.as_tensor(heavy_counts(f)) for f in formulas])
    grammar.reset(torch.as_tensor([parse_formula(f).get("H", 0) for f in formulas]))
    for pos in range(max(map(len, ids))):
        live = torch.tensor([pos < len(row) for row in ids])
        token = torch.tensor([int(row[pos]) if pos < len(row) else vocab.pad for row in ids])
        allowed = grammar.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1))
        actual = allowed[torch.arange(batch), token]
        expected = live if valid_final else live & (token != vocab.eos)
        assert torch.equal(actual & live, expected), (pos, [vocab.tokens[i] for i in token], actual, expected)
        grammar.advance(token, live & actual)
        remaining -= atoms[token] * live[:, None]


def test_native_grammar_replays_varied_chemistry_and_resets():
    smiles = [
        "O=C(O)C(=O)O",
        "CC[NH2+]C",
        "[O-][N+](=O)c1ccccc1",
        "O=c1cccc[nH]1",
        "c1ccc2ccccc2c1",
        "c1ccsc1",
        "p1ccccc1",
        "[n+]1ccccc1",
        "c1ccccc1c2ccccc2",
        "C1CC2(CC1)CCC2",
        "C1(C2)CCC1CCC2",
        "C%10CCCC%10",
        "C1CC1C1CC1",
        "CCS(=O)(=O)C",
        "OP(=O)(O)O",
        "C1=CC=CC=C1",
        "c1ccccc-1",
        "C=1CCCC1",
    ]
    formula = [CalcMolFormula(Chem.MolFromSmiles(s)) for s in smiles]
    vocab = _vocab(smiles)
    state = SmilesGrammar(vocab, len(smiles), 80, "cpu")
    _replay(state, vocab, smiles, formula)
    _replay(state, vocab, smiles[::-1], formula[::-1])


def test_hydrogen_has_to_match_even_when_all_heavy_atoms_are_present():
    smiles = ["CC", "[NH4+]", "c1ccccc1", "C1CC1"]
    vocab = _vocab(smiles)
    state = SmilesGrammar(vocab, len(smiles), 20, "cpu")
    _replay(state, vocab, smiles, ["C2H4", "H3N+", "C6H8", "C3H4"], valid_final=False)


def test_prefix_masks_syntax_ring_duplicates_and_overvalence():
    prefixes = ["C(", "C(C", "C1", "C1C", "N#C", "C=1CC-", "C1CCC1", "C="]
    next_tokens = ["1", "<eos>", "1", "1", "#", "1", ")", "#"]
    vocab = _vocab(prefixes)
    state = SmilesGrammar(vocab, len(prefixes), 30, "cpu")
    atoms = torch.as_tensor(vocab.atoms())
    remaining = torch.stack([torch.as_tensor(heavy_counts("C8H14N"))] * len(prefixes))
    state.reset(torch.full((len(prefixes),), 14))
    ids = [vocab.encode(s)[1:-1] for s in prefixes]
    for pos in range(max(map(len, ids))):
        live = torch.as_tensor([pos < len(row) for row in ids])
        token = torch.as_tensor([int(row[pos]) if pos < len(row) else vocab.pad for row in ids])
        allowed = state.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1))
        assert allowed[torch.arange(len(ids)), token][live].all()
        state.advance(token, live)
        remaining -= atoms[token] * live[:, None]

    allowed = state.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1))
    blocked = [vocab.index[t] for t in next_tokens]
    # The triple-bond prefix has one unit of residual C valence. A triple
    # bond marker needs an endpoint that can actually accommodate that order.
    assert not allowed[torch.arange(len(ids)), blocked].any()
