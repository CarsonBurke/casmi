import pytest
import torch
from rdkit import Chem

from casmi.analog_ctx.diffspec import EditWitness, exact_one_edit, localized_ions, mcs_sites
from casmi.chem import metric_key
from casmi.generate.switch import from_smiles


def test_mcs_sites_use_drawn_order_and_project_the_attachment():
    candidate, donor = (Chem.MolFromSmiles(s) for s in ("CCOC", "CCO"))
    c, d = mcs_sites(candidate, donor)
    assert c.core == d.core == (0b0011, 0)
    assert c.modified == (0b1100, 0)
    assert d.modified == (0b0100, 0)
    order = [3, 2, 1, 0]
    moved, same_donor = mcs_sites(Chem.RenumberAtoms(candidate, order), donor)
    assert moved.core == (0b1100, 0)
    assert moved.modified == (0b0011, 0)
    assert same_donor == d


def test_mcs_filters_charge_incompatible_smarts_embeddings():
    candidate, donor = (Chem.MolFromSmiles(s) for s in ("[NH3+]CCN", "NCCN"))
    c, _ = mcs_sites(candidate, donor)
    assert c.core == (0b1100, 0)
    assert c.modified == (0b0011, 0)


def test_mcs_abstains_when_symmetric_embeddings_are_capped():
    candidate, donor = (Chem.MolFromSmiles(s) for s in ("Oc1ccccc1", "c1ccccc1"))
    assert mcs_sites(candidate, donor, max_embeddings=1) is None


def test_exact_edit_matches_keys_and_site_witnesses():
    parent, child = from_smiles("CCO"), from_smiles("CCOC")
    parent_key, child_key = metric_key("CCO"), metric_key("CCOC")
    assert exact_one_edit(parent, child, parent_key, child_key) == (
        EditWitness("attach:methyl", (2,)),
        EditWitness("exchange:hydroxyl:methoxy", (1, 2)),
    )
    assert exact_one_edit(parent, child, parent_key, parent_key) == ()
    assert exact_one_edit(parent, child, parent_key, metric_key("CCCO")) == ()


def test_neutral_switch_witness_omits_opcode_and_hydrogen_sentinel():
    donor, candidate = "CCC=CC", "C=CCCC"
    witnesses = exact_one_edit(from_smiles(donor), from_smiles(candidate), metric_key(donor), metric_key(candidate))
    switched = [w for w in witnesses if w.operation == "switch"]
    assert switched
    assert all(-1 not in w.donor_atoms and len(w.donor_atoms) in (3, 4) for w in switched)
    assert any(0 not in w.donor_atoms for w in switched)


def test_localization_pools_joint_fragment_events_and_gradients():
    # Atom 63 is core. Atom 64 is the edit. Atom 65 has unresolved assignment.
    lo = -(1 << 63)
    fragments = torch.tensor([[lo, 0], [lo, 1], [lo, 2], [0, 0], [lo, 0], [0, 1],
                              [0, 1], [lo, 0], [lo, 0]], dtype=torch.int64)
    ion = torch.tensor([0, 0, 0, 0, 1, 1, 2, 3, -1])
    p = torch.tensor([.4, .3, .2, .1, .25, .5, float("nan"), float("inf"), float("nan")], requires_grad=True)
    core = torch.tensor([[lo, 0]] * 4, dtype=torch.int64)
    mod = torch.tensor([[0, 1]] * 4, dtype=torch.int64)
    align = torch.tensor([[.5, 0], [0, .8], [.4, .4], [.9, 0]])
    evidence = localized_ions(fragments, p, ion, core, mod, align, torch.tensor([True, True, True, False]))
    torch.testing.assert_close(evidence, torch.tensor([[.2, .15, 0, 0], [0, 0, .4, .2], [0, 0, 0, 0], [0, 0, 0, 0]]))
    evidence.sum().backward()
    assert p.grad.tolist() == pytest.approx([.5, .5, 0., 0., .8, .8, 0., 0., 0.])



def test_empty_localization_supports_backward():
    p = torch.empty(0, requires_grad=True)
    words = torch.empty((0, 2), dtype=torch.int64)
    evidence = localized_ions(words, p, torch.empty(0, dtype=torch.int64), words, words,
                              torch.empty((0, 2)), torch.empty(0, dtype=torch.bool))
    assert evidence.shape == (0, 4)
    evidence.sum().backward()
    assert p.grad.shape == (0,)
