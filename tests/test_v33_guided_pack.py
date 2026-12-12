"""Bit order, null rows and the guided generator's partially sanitized products."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.DataStructs import ExplicitBitVect

from casmi.v32 import c3
from scripts.v33.profile_guided_pack import _guided, _old


def test_every_byte_pattern_matches_big_endian():
    class AllBytes:
        def GetFingerprint(self, _mol):
            fp = ExplicitBitVect(2048)
            for byte in range(256):
                for shift in range(8):
                    if byte & (128 >> shift):
                        fp.SetBit(byte * 8 + shift)
            return fp

    from unittest.mock import patch

    with patch.object(c3, "_guided_rdkit_helpers", return_value={"morgan_gen": AllBytes()}):
        packed = c3._pack_fp2048_mols_u8([None, object(), None])
    assert packed.shape == (3, 256)
    assert packed.dtype == np.uint8 and packed.flags.c_contiguous and packed.flags.writeable
    assert not packed[[0, 2]].any()
    np.testing.assert_array_equal(packed[1], np.arange(256))


def test_guided_intermediates_pack_like_numpy():
    products = _guided(["COc1ccc(O)cc1C(C)=O", "C[C@H](O)C=CCO"])
    assert products
    for mols in [[], [None], [Chem.MolFromSmiles("C"), None, *products]]:
        actual = c3._pack_fp2048_mols_u8(mols)
        np.testing.assert_array_equal(actual, _old(mols))
        assert actual.shape == (len(mols), 256)
        assert actual.flags.c_contiguous and actual.flags.writeable
        assert actual.dtype == np.uint8
