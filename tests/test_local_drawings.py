import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from casmi.inverse import local_drawings as led
from casmi.inverse import local_transduction as law
from casmi.inverse.fingerprint import fingerprint_mol
from casmi.structure import pickled
from casmi.structure.graph import drawn_graph
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery.rel_completion_raw_edits import inputs


def test_merge_exact_confirms_full_certificate_and_rejects_digest_collision():
    raw = np.array([1, 6, 1, 6, 1, 7], np.int32)
    off = np.arange(0, 8, 2)
    take, slot = led.collapse(raw, off, np.array([3, 3, 1]))
    assert np.array_equal(take, [0, 2])
    assert np.array_equal(slot, [0, 0, 1])
    compact, width = led.trim(raw, off, take)
    assert np.array_equal(compact, [1, 6, 1, 7])
    assert np.array_equal(width, [2, 2])
    with pytest.raises(ValueError, match="share one digest"):
        led.collapse(raw, off, np.array([3, 3, 3]))


@pytest.mark.parametrize("text", ["CC(C)C1CNC1", "c1ccncc1", "CCOCC", "CC(=O)NCC", "C1CCC2CCC12"])
def test_native_projection_after_exact_transport_matches_emitted_chemistry(text):
    mol = Chem.MolFromSmiles(text)
    source = inputs(drawn_graph(mol))
    code = law.code(*source).astype(np.int32)
    rebuilt = led.graph(code)
    assert np.array_equal(np.sort(rebuilt[0]), np.sort(source[0]))
    assert np.array_equal(law.code(*rebuilt), code)
    expected = np.zeros(9216, np.uint8)
    expected[:2048] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(mol)
    expected[2048 + fingerprint_mol(mol)[0]] = 1
    got = np.zeros(pack.bits.WIDTH, np.uint8)
    scratch = np.zeros(pickled.FP_DIM, np.int64)
    pack.projection(*rebuilt, got, scratch, scratch.copy())
    assert np.array_equal(np.unpackbits(got), expected)
