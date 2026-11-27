from rdkit import Chem

from casmi.e2s.graphs import mol_tensors, to_mol
from scripts.modifinder_align.edits import EditBook


def _cached_drawing(smiles):
    return to_mol(mol_tensors(Chem.MolFromSmiles(smiles)))


def _compare(book, candidate, donor):
    return book.compare(candidate, _cached_drawing(candidate), donor, _cached_drawing(donor))


def test_positional_additions_preserve_donor_symmetry_and_residue_identity():
    book = EditBook()
    donor = "Cc1ccccc1"
    ortho = _compare(book, "Cc1ccccc1O", donor)
    para = _compare(book, "Cc1ccc(O)cc1", donor)
    assert ortho is not None and para is not None
    assert ortho.descriptor == para.descriptor == "[H]>O"
    assert ortho.masks == (1 << 2, 1 << 6)
    assert para.masks == (1 << 4,)
    assert ortho.signature != para.signature


def test_deletion_and_same_site_substitution_include_removed_donor_atoms():
    book = EditBook()
    deletion = _compare(book, "Oc1ccccc1", "COc1ccccc1")
    replacement = _compare(book, "Clc1ccc(C)cc1", "Fc1ccc(C)cc1")
    assert deletion is not None
    assert deletion.descriptor == "C>[H]"
    assert deletion.masks == (3,)
    assert replacement is not None
    assert replacement.descriptor == "F>Cl"
    assert replacement.masks == (3,)
    assert _compare(book, "Clc1cc(C)ccc1", "Fc1ccc(C)cc1") is None


def test_native_order_and_rooted_residue():
    book = EditBook()
    donor = _cached_drawing("Cc1ccccc1")
    candidate = _cached_drawing("Cc1ccc(CCC)cc1")
    direct = book.compare("one", candidate, "old", donor)
    reverse = list(range(donor.GetNumAtoms()))[::-1]
    renamed = book.compare("two", Chem.RenumberAtoms(candidate, list(range(candidate.GetNumAtoms()))[::-1]),
                           "renumbered", Chem.RenumberAtoms(donor, reverse))
    branched = _compare(book, "Cc1ccc(C(C)C)cc1", "Cc1ccccc1")
    assert direct is not None and renamed is not None and branched is not None
    assert direct.descriptor == renamed.descriptor
    assert direct.descriptor != branched.descriptor
    assert renamed.masks == (1 << reverse.index(4),)
    assert book.compare("one", candidate, "same drawing", Chem.RenumberAtoms(candidate, list(range(candidate.GetNumAtoms()))[::-1])) is None


def test_single_cut_conjugate_recovers_attachment_with_explicit_hydrogens():
    hit = _compare(EditBook(), "c1ccc2cc(OC3OC(CO)C(O)C(O)C3O)ccc2c1", "c1ccc2cc(O)ccc2c1")
    assert hit is not None
    assert hit.masks == (1 << 6,)
