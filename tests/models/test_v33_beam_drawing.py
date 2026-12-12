"""Generated beam products, with no scans or stored candidate tables."""

from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

from casmi.c3.analog_delta_m import _sanitize_to_smiles
from casmi.c3gen import beam_2step as beam
from casmi.chem import _morgan_chunk, metric_key, metric_key_mol
from casmi.molstore import process_smiles
from casmi.structure.drawing import product_smiles
from casmi.v32 import c3
from casmi.v32.input import guarantee_unique_top_k
from casmi.v32.retrieval import pack_fp2048
from casmi.v33.live_writer import _describe
from casmi.v33.serve_pipeline import _cand_fp_u8_for_bag

# Both graphs can be sanitized after renumbering. RDKit 2026.03.3
# cannot assign explicit bonds in the canonical aromatic order.
_CASES = (
    (
        "AZCBNPLTVWNGJK",
        "CCc1c(C)c2c3c(C)c(C)c4c5c6c7c(c(C)c(C)c8c9c(C)c(C)c%10c%11c(C)c(C)c(C)c%12cc%13c(C)c(C)c"
        "(C)c%14c1c1c2c(c9c%10c1c(c%12%11)c%13%14)c(c78)c53)C(C)(C)CC6(C)CC4(C)C",
    ),
    (
        "FYOQOHQCGIMAPD",
        "CCc1c(C)c2c3c(C)c(C)c(C)c4cc5c(C)c(C)c(C)c6c7c(C)c(C)c8c9c(C)c(C)c%10c%11c%12c%13c(c(C)c"
        "(C)c%14c1c1c2c(c7c8c1c(c%119)c%13%14)c(c56)c43)C(C)(C)CC%12(C)CC%10(C)C",
    ),
)


def _edited(drawing):
    raw = Chem.MolFromSmiles(drawing, sanitize=False)
    reordered = Chem.RenumberAtoms(raw, list(reversed(range(raw.GetNumAtoms()))))
    return _sanitize_to_smiles(Chem.RWMol(reordered))


def _beam(monkeypatch, seed, formula, products):
    monkeypatch.setattr(beam, "_apply_signed_op", lambda *_: iter(products))
    scorer = beam.Spec2FPv4FastScorer(np.zeros((2048, 1)), np.ones(1), 1.0, 1.0)
    enc = SimpleNamespace(z_spec=np.ones(1), z_rank=np.arange(2048, dtype=np.float32) / 2048)
    return c3.generate_beam2step_candidates_for_bag(
        SimpleNamespace(scans=[]),
        db_cands=[dict(smiles=seed, formula=formula)],
        analog_seeds=[],
        top_forms=[formula],
        cands=[],
        seen_mk=set(),
        mk_fn=metric_key,
        spec2fp_scorer=scorer,
        spec2fp_enc=enc,
    )


@pytest.mark.parametrize("case", [0, 1])
def test_beam_uses_the_scored_graph_through_joint_pack_and_csv(monkeypatch, case):
    key, broken = _CASES[case]
    mol, canonical = _edited(broken)
    assert metric_key_mol(mol) == key
    assert CalcMolFormula(mol) == "C67H64"
    if Chem.MolFromSmiles(broken) is None:
        assert pack_fp2048([broken])[1][0] == 0
        assert process_smiles(broken).status == 2
    # Use the other isomer as the seed. Exercise the real beam and
    # Spec2FP scorer, replacing just the edit enumeration.
    seed = Chem.MolToSmiles(_edited(_CASES[1 - case][1])[0], kekuleSmiles=True)
    (row,) = _beam(monkeypatch, seed, "C67H64", [(mol, canonical, 0.0)] * 2)
    text = row["smiles"]
    assert row["metric_key"] == key == metric_key(text)
    assert row["route"] == "beam2step"
    raw_bits = beam._M2_GEN.GetFingerprintAsNumPy(mol)
    packed = _cand_fp_u8_for_bag([row], None)
    np.testing.assert_array_equal(np.unpackbits(packed), raw_bits)
    assert row["s_ret"] == 1.0 + np.flatnonzero(raw_bits).sum() / 2048
    assert process_smiles(text).status != 2
    assert guarantee_unique_top_k([text], top_k=1, mk_fn=metric_key) == [text]
    proposal = _describe(text)
    assert proposal.key == metric_key(proposal.smiles) == key
    assert proposal.fp == packed.tobytes()


def test_unrecoverable_product_does_not_consume_key_or_displace_sibling(monkeypatch):
    mol = Chem.MolFromSmiles("CCO")
    # Force the secondary serialization to another isomer with the same formula.
    original = Chem.MolToSmiles
    monkeypatch.setattr(
        Chem, "MolToSmiles", lambda m, **kw: "COC" if kw.get("kekuleSmiles") else original(m, **kw)
    )
    assert product_smiles(mol, "!", metric_key("CCO")) is None
    rows = _beam(monkeypatch, "COC", "C2H6O", [(mol, "!", 1.0), (mol, "CCO", 0.0)])
    assert [r["smiles"] for r in rows] == ["CCO"]


def test_explicit_fallback_requires_identity_even_when_the_masks_collide(monkeypatch):
    key, text = _CASES[0]
    mol, _ = _edited(text)
    other, _ = _edited(_CASES[1][1])
    assert beam._M2_GEN.GetFingerprint(mol) == beam._M2_GEN.GetFingerprint(other)
    wrong_drawing = Chem.MolToSmiles(other, kekuleSmiles=True)
    assert metric_key(wrong_drawing) != key
    monkeypatch.setattr(Chem, "MolToSmiles", lambda *a, **kw: wrong_drawing)
    assert product_smiles(mol, "!", key) is None


def test_serving_fingerprints_match_reference_for_repeats_and_failures():
    drawings = ["CCO", "", "!", "c1ccccc1", "CCO", "[Na+]", "C[C@H](O)Cl"]
    expected = _morgan_chunk(drawings)
    actual, pop = pack_fp2048(drawings)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(pop, np.unpackbits(expected.view(np.uint8), axis=1).sum(axis=1))


def test_adm_and_brics_do_not_score_bad_drawing_even_with_prefilled_key(monkeypatch):
    def proposal(text):
        return SimpleNamespace(
            smiles=text,
            metric_key=metric_key("CCO"),
            ik14=metric_key("CCO"),
            formula="C2H6O",
            exact_mass=46.04,
            seed_sim=0.9,
            op_prior=1,
            n_supporting_seeds=1,
            score=1,
        )

    def score(_enc, fp):
        np.testing.assert_array_equal(fp, _morgan_chunk(["CCO"]))
        return np.ones(1)

    def generate(*args, **kwargs):
        return [proposal("!"), proposal("CCO")]

    monkeypatch.setattr(c3, "generate_analog_delta_m_candidates", generate)
    monkeypatch.setattr(c3, "assemble_brics_synthons", generate)
    opts = dict(mk_fn=metric_key, spec2fp_scorer=SimpleNamespace(score_fp_u64=score), spec2fp_enc=object())
    (adm,) = c3.generate_adm_candidates_for_bag(
        46.04,
        seen_mk=set(),
        modcos_seeds=[],
        spec2fp_op_donors=[("CO", 0.1)],
        c3_max_candidates=1,
        **opts,
    )
    (brics,) = c3.generate_brics_candidates_for_bag(
        SimpleNamespace(neutral_mass=46.04, scans=[]),
        brics_index=object(),
        cands=[],
        seen_mk=set(),
        adm_mk_to_idx={},
        analog_seeds=[("CO", 1.0)],
        top_forms_fallback=["C2H6O"],
        brics_max_candidates=1,
        **opts,
    )
    assert adm["smiles"] == brics["smiles"] == "CCO"


def test_guided_rejects_conflicting_scored_fingerprint(monkeypatch):
    seed = "COC"
    mol = Chem.MolFromSmiles("CCO")
    mass = CalcExactMolWt(mol)
    retriever = SimpleNamespace(
        fp_u64=object(),
        query_tanimoto_guided_op_mass_seeds=lambda *_a, **_kw: {0: [(seed, metric_key(seed), 1.0)]},
    )
    monkeypatch.setattr(c3, "_guided_apply_edit_mol", lambda *_a, **_kw: [("CCO", mol, False)])
    opts = dict(
        retriever=retriever,
        cands=[dict(smiles=seed)],
        mk_fn=metric_key,
        spec2fp_scorer=SimpleNamespace(score_fp_u8=lambda _enc, fp: np.ones(len(fp))),
        spec2fp_enc=object(),
    )
    bag = SimpleNamespace(neutral_mass=mass)
    (row,) = c3.generate_guided_candidates_for_bag(bag, seen_mk=set(), **opts)
    assert row["smiles"] == "CCO"
    monkeypatch.setattr(c3, "_pack_fp2048_mols_u8", lambda _mols: _morgan_chunk([seed]).view(np.uint8))
    seen = set()
    assert c3.generate_guided_candidates_for_bag(bag, seen_mk=seen, **opts) == []
    assert not seen
