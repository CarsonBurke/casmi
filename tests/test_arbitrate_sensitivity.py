import hashlib

import numpy as np
import pytest

from scripts.discovery import arbitrate_sensitivity as audit


def test_exclusion_follows_opaque_order_and_purges_peers():
    ids = list("abcde")
    opaque = [audit.model.opaque(k) for k in ids]
    signed = sorted(opaque)
    digest = hashlib.sha256("\n".join(signed).encode()).hexdigest()
    mask = np.array([x == opaque[1] for x in signed])
    family = np.array([1, 2, 3, 1, 2])
    expected = np.array([False, True, False, False, True])
    np.testing.assert_array_equal(audit.family_exclusion(ids, family, mask, digest), expected)
    np.testing.assert_array_equal(
        audit.family_exclusion(ids[::-1], family[::-1], mask, digest), expected[::-1]
    )
    with pytest.raises(ValueError, match="order"):
        audit.family_exclusion(list("abcdx"), family, mask, digest)
    with pytest.raises(ValueError, match="invalid mask"):
        audit.family_exclusion(ids, family, mask.astype(float), digest)


def test_primary_cannot_change_when_cells_are_added():
    primary = dict(fits={"gate": 1}, scores={"exact": 1}, contrasts={"gate": {"exact": 1}})
    full = {**primary, "scores": {"exact": 1, "extra": 2}}
    audit.validate(full, primary)
    with pytest.raises(ValueError, match="training"):
        audit.validate({**full, "fits": {}}, primary)
    with pytest.raises(ValueError, match="score"):
        audit.validate({**full, "scores": {"exact": 0}}, primary)
    with pytest.raises(ValueError, match="changed gate"):
        audit.validate({**full, "contrasts": {"gate": {"exact": 2}}}, primary)
