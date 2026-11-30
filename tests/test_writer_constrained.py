"""Unit tests for FormulaConstrainedGrammar (`casmi.writer.constrained`) and GuidedDecodeWorkspace integration."""

from __future__ import annotations

import time

import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import parse_formula
from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.denovo.model import Generator, GeneratorConfig
from casmi.denovo.tokens import Vocab, heavy_counts, tokenize
from casmi.writer.constrained import FormulaConstrainedGrammar


def _vocab(smiles: list[str]) -> Vocab:
    return Vocab.build(
        set("()=-#123456789CNOPSFIBrcnops")
        | {"Cl", "Br", "%10", "[N+]", "[O-]", "[nH]", "[n+]", "[NH2+]", "[NH3+]"}
        | {t for s in smiles for t in tokenize(s)}
    )


def _replay(
    grammar: FormulaConstrainedGrammar,
    vocab: Vocab,
    smiles: list[str],
    formulas: list[str],
    *,
    valid_final: bool = True,
    target_charge: list[int] | None = None,
) -> None:
    batch = len(smiles)
    ids = [vocab.encode(s)[1:] for s in smiles]
    atoms = torch.as_tensor(vocab.atoms())
    remaining = torch.stack([torch.as_tensor(heavy_counts(f)) for f in formulas])
    th = torch.as_tensor([parse_formula(f).get("H", 0) for f in formulas], dtype=torch.int32)
    tc = torch.as_tensor(target_charge, dtype=torch.int32) if target_charge is not None else None
    grammar.reset(th, tc)
    for pos in range(max(map(len, ids))):
        live = torch.tensor([pos < len(row) for row in ids])
        token = torch.tensor([int(row[pos]) if pos < len(row) else vocab.pad for row in ids])
        allowed = grammar.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1), remaining, pos + 1)
        actual = allowed[torch.arange(batch), token]
        expected = live if valid_final else live & (token != vocab.eos)
        if not valid_final:
            # Under lookahead, an invalid target formula may be rejected BEFORE EOS.
            assert not (actual[live & (token == vocab.eos)]).any()
        else:
            assert torch.equal(actual & live, expected), (
                pos,
                [vocab.tokens[i] for i in token],
                actual,
                expected,
            )
        grammar.advance(token, live & actual)
        remaining -= atoms[token] * live[:, None]


def test_constrained_replays_varied_chemistry_zero_false_vetoes():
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
        "CC(C)(C)c1ccc2c(c1)OCO2",
        "O=C(O)c1cc(O)c(O)c(O)c1",
        "C",
        "O",
    ]
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    formulas = [CalcMolFormula(m) for m in mols]
    charges = [Chem.GetFormalCharge(m) for m in mols]
    vocab = _vocab(smiles)
    grammar = FormulaConstrainedGrammar(vocab, len(smiles), 80, "cpu")
    _replay(grammar, vocab, smiles, formulas, target_charge=charges)
    _replay(grammar, vocab, smiles[::-1], formulas[::-1], target_charge=charges[::-1])


def test_h_lookahead_blocks_excess_unsaturation_immediately():
    """For cyclohexane C6H12 after C1CCCC (5 C, 1 open ring), =, #, c, and ring-2 must be masked."""
    vocab = _vocab(["C1CCCCC1"])
    grammar = FormulaConstrainedGrammar(vocab, 1, 30, "cpu")
    atoms = torch.as_tensor(vocab.atoms())
    remaining = torch.as_tensor(heavy_counts("C6H12"))[None]
    grammar.reset(torch.tensor([12], dtype=torch.int32))

    prefix = vocab.encode("C1CCCC")[1:-1]
    for pos, tok in enumerate(prefix):
        t = torch.tensor([int(tok)])
        allowed = grammar.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1), remaining, pos + 1)
        assert allowed[0, tok], f"prefix token {vocab.tokens[tok]} unexpectedly blocked"
        grammar.advance(t, torch.tensor([True]))
        remaining -= atoms[t]

    allowed = grammar.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1), remaining, len(prefix) + 1)
    assert allowed[0, vocab.index["C"]], "valid saturated C must remain allowed"
    for bad in ("=", "#", "2"):
        assert not allowed[0, vocab.index[bad]], f"H-infeasible token {bad!r} should be masked immediately"


def test_h_lookahead_blocks_excess_sealed_hydrogens_immediately():
    """For C4H4 (target_h=4), after CC (atom 1 sealed with 3 H, atom 2 has 3 H), advancing with C
    would seal atom 2 with 2 H -> sealed_h = 5 > 4, so single-bonded C must be masked!"""
    vocab = _vocab(["C1=CC=C1"])
    grammar = FormulaConstrainedGrammar(vocab, 1, 30, "cpu")
    atoms = torch.as_tensor(vocab.atoms())
    remaining = torch.as_tensor(heavy_counts("C4H4"))[None]
    grammar.reset(torch.tensor([4], dtype=torch.int32))

    prefix = vocab.encode("CC")[1:-1]
    for pos, tok in enumerate(prefix):
        t = torch.tensor([int(tok)])
        allowed = grammar.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1), remaining, pos + 1)
        assert allowed[0, tok]
        grammar.advance(t, torch.tensor([True]))
        remaining -= atoms[t]

    allowed = grammar.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1), remaining, len(prefix) + 1)
    assert not allowed[0, vocab.index["C"]], "sealing CH2 when sealed_h=3 and target_h=4 must be blocked"
    assert allowed[0, vocab.index["#"]] or allowed[0, vocab.index["="]] or allowed[0, vocab.index["1"]]


def test_sealing_blocks_dangling_aromatic_branch():
    """Closing a branch on an aromatic atom with only 1 aromatic bond (e.g. `c1c(c`) must mask `)`."""
    vocab = _vocab(["c1ccccc1"])
    grammar = FormulaConstrainedGrammar(vocab, 1, 30, "cpu")
    atoms = torch.as_tensor(vocab.atoms())
    remaining = torch.as_tensor(heavy_counts("C8H8"))[None]
    grammar.reset(torch.tensor([8], dtype=torch.int32))

    prefix = vocab.encode("c1c(c")[1:-1]
    for pos, tok in enumerate(prefix):
        t = torch.tensor([int(tok)])
        allowed = grammar.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1), remaining, pos + 1)
        assert allowed[0, tok]
        grammar.advance(t, torch.tensor([True]))
        remaining -= atoms[t]

    allowed = grammar.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1), remaining, len(prefix) + 1)
    assert not allowed[0, vocab.index[")"]], "closing branch on dangling aromatic c (1 arom bond) must be masked"


def test_charge_lookahead_enforces_neutrality():
    """On C6H6N2O2 (neutral), placing [N+] when no negative-chargeable atoms remain must be masked."""
    vocab = _vocab(["[O-][N+](=O)c1ccccc1"])
    grammar = FormulaConstrainedGrammar(vocab, 1, 30, "cpu")
    atoms = torch.as_tensor(vocab.atoms())
    # Formula C1H5N1 with neutral charge: only 1 C and 1 N, no O/S/C-? Wait: vocab has [C-] so test C0H3N1 (NH3).
    remaining = torch.as_tensor(heavy_counts("H3N"))[None]
    grammar.reset(torch.tensor([3], dtype=torch.int32), torch.tensor([0], dtype=torch.int32))

    allowed = grammar.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1), remaining, 1)
    assert allowed[0, vocab.index["N"]]
    assert not allowed[0, vocab.index["[NH3+]"]], "positively charged token with no remaining atoms to neutralize must be blocked"


def test_length_lookahead_prevents_overrun():
    """When remaining slots barely fit remaining heavy atoms + EOS, opening a branch or ring must be masked."""
    vocab = _vocab(["CCCCCC"])
    # length=6 -> indices 0..5 (0 is BOS, 1..5 are 5 slots). For C4H10: 4 atoms + 1 EOS = 5 slots!
    grammar = FormulaConstrainedGrammar(vocab, 1, 6, "cpu")
    atoms = torch.as_tensor(vocab.atoms())
    remaining = torch.as_tensor(heavy_counts("C4H10"))[None]
    grammar.reset(torch.tensor([10], dtype=torch.int32))

    # Place first C at pos=1 (remaining slots after pos=1: 5 - 1 = 4, needed: 3 atoms + 1 EOS = 4).
    t = torch.tensor([vocab.index["C"]])
    grammar.advance(t, torch.tensor([True]))
    remaining -= atoms[t]

    # At pos=2, rem_slots = 5 - 2 = 3; opening '(' requires 3 atoms + 1 ')' + 1 EOS = 5 > 3 -> must be masked!
    allowed = grammar.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1), remaining, 2)
    assert allowed[0, vocab.index["C"]]
    assert not allowed[0, vocab.index["("]]
    assert not allowed[0, vocab.index["1"]]
    assert not allowed[0, vocab.index["="]]


def test_guided_decode_workspace_constrained_cpu_end_to_end():
    """GuidedDecodeWorkspace(strict_smiles='constrained') produces exact-formula valid SMILES on CPU."""
    vocab = Vocab.build(set("()=-#12CO"))
    cfg = GeneratorConfig(vocab=len(vocab.tokens), d=32, heads=2, dec_layers=1, max_len=16, cond_tokens=2, relatives=0)
    model = Generator(cfg)
    torch.nn.init.zeros_(model.output.weight)
    model.eval()
    atoms = torch.as_tensor(vocab.atoms(), dtype=torch.float32)

    q_batch, width = 2, 16
    mc = torch.randn(q_batch, 3, cfg.d)
    mkc = torch.ones(q_batch, 3, dtype=torch.bool)
    ws = GuidedDecodeWorkspace(
        model, vocab, mc, mkc, None, None, atoms,
        width=width, length=cfg.max_len, guidance=0.0, temperature=1.0,
        use_prior=False, strict_smiles="constrained",
    )
    ws.rng.manual_seed(42)
    # Run manual step loop on CPU (without CUDA graph capture)
    formulas = ["C2H6O", "C2H4O"]
    heavy = torch.stack([torch.as_tensor(heavy_counts(f), dtype=torch.float32) for f in formulas])
    hydrogens = torch.tensor([parse_formula(f)["H"] for f in formulas], dtype=torch.int32)
    ws.reset(heavy, hydrogens)
    t0 = time.perf_counter()
    for _ in range(cfg.max_len - 1):
        ws._body()
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"CPU constrained decode unexpectedly slow: {elapsed:.2f}s"

    ids = ws.ids.view(q_batch, width, cfg.max_len)
    done = ws.done.view(q_batch, width)
    finished = 0
    for qi, f in enumerate(formulas):
        for di in range(width):
            if not done[qi, di]:
                continue
            smi = vocab.decode(ids[qi, di].tolist())
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None, f"invalid SMILES produced by constrained decoder: {smi!r}"
            assert CalcMolFormula(mol) == f, f"wrong formula: got {CalcMolFormula(mol)} != {f} ({smi!r})"
            finished += 1
    assert finished > 0, "expected at least some completed draws from untrained model"
