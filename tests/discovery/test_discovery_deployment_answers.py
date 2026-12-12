from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts.discovery import deployment_answers as labels
from scripts.discovery import deployment_pack as pack
from scripts.discovery import deployment_similarity as similarity


def test_pinned_measurement_and_frozen_menu_required(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("answer")
    path.mkdir()
    shape = 3, 4, 3, 6
    files = {k: np.zeros(size, dtype) for k, (dtype, size) in labels.layout(*shape).items()}
    files["keys"][:] = [b"A" * 14, b"B" * 14, b"C" * 14]
    files["smiles"][:] = [b"C", b"CC", b"CCC"]
    files["sid"][:] = [23, -1, 18]
    files["skeleton"][:] = [1, 2, 3]
    files["component"][:] = [1, 0, 0]
    files["formula"][:, 0] = [1, 2, 3]
    files["owners"][:] = labels.OFFSET + np.arange(3)
    files["owner_offsets"][:] = [0, 2, 3, 4]
    files["alias_offsets"][:] = [0, 2, 2, 3]
    files["alias_sid"][:] = [21, 23, 18]
    files["scan"][:] = [7, 8, 1, 2]
    menu, measured = "A" * 64, "B" * 64
    doc = dict(
        measurements=measured,
        menu=menu,
        schema=labels.SCHEMA,
        policy=labels.ROLE,
        geometry=shape,
        files={k: pack.write(path / k, v) for k, v in files.items()},
    )
    pin = pack.record(path, doc)
    x = labels._open(path, pin, measured, menu)
    assert x.sid.tolist() == [23, -1, 18]
    with pytest.raises(ValueError):
        labels._open(path, pin, measured, "C" * 64)
    with pytest.raises(ValueError):
        replace(x, sid=np.array([22, -1, 18])).validate()
    with pytest.raises(ValueError):
        replace(x, scan=np.array([8, 7, 1, 2])).validate()


def test_one_weight_per_metric_owner_and_no_hard_contacts():
    sel = dict(np=(3, np.array([1, 2, 3])))
    owners = np.array([1, 1, 2, 3, 3])
    lengths = np.array([2, 3, 10, 9, 17])
    hits = np.array([4, 4, 8, 0, 0])
    datum = similarity.report(sel, owners, hits, lengths)["np"]
    assert datum["owners_affected"] == 2 and datum["contact_scans"] == 3 and datum["longer_affected"] == 1
    assert datum["interval"][0] < 2 / 3 < datum["interval"][1]
    hits[0] = 1
    with pytest.raises(ValueError):
        similarity.report(sel, owners, hits, lengths)
