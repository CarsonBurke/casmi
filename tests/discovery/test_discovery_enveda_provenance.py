import hashlib

import pytest

from scripts.discovery.enveda_provenance import margins, read


def test_disjoint_and_forced_intersection():
    assert margins(8, 4, 4) == [0, 4]
    assert margins(8, 7, 5) == [4, 5]
    with pytest.raises(ValueError):
        margins(8, 8, 9)


def test_counterfeit_and_symlink_refused(tmp_path):
    p = tmp_path / "aggr.json"
    p.write_bytes(b"{}")
    pin = hashlib.sha256(p.read_bytes()).hexdigest()
    assert read(p, pin) == {}
    link = tmp_path / "link.json"
    link.symlink_to(p)
    with pytest.raises(ValueError):
        read(link, pin)
    p.write_bytes(b"[]")
    with pytest.raises(ValueError):
        read(p, pin)
