import hashlib
import json
from math import exp

import numpy as np
import polars as pl
import pytest

from scripts.discovery import system_policy as p


def key(c):
    return c * 14


def test_mixture_conserves_shared_mass_and_suppresses_only_designated_votes():
    left = p.log_share({key("A"): 9999.0, key("B"): 9999.0}, 1 - p.RESERVE)
    right = p.log_share({key("B"): -2000.0, key("C"): -2000.0}, p.RESERVE)
    assert sum(map(exp, left.values())) == pytest.approx(0.95)
    assert sum(map(exp, right.values())) == pytest.approx(0.05)
    assert p.merge(left, right) == list(map(key, "BAC"))
    assert p.merge(left, right, shared=False) == list(map(key, "ABC"))
    assert p.merge(left, right, novel=False) == list(map(key, "BA"))
    assert p.merge(p.log_share({"A": -2000.0, "B": -1500.0, "C": 5000.0}, 0.95), {}) == ["C", "B", "A"]


def test_distinct_key_interleave_exhaustion_and_ties():
    direct = list(map(key, "JIHGFEDCBA"))
    offered = list(map(key, "KCML")) + [None] * 21
    result = p.row(direct, [0] * 10, range(10), offered, [-1] * 25)
    assert result["interleave"] == list(map(key, "ABCDKEFGHMIJL"))
    assert result["tail"] == list(map(key, "ABCDEFGHIJK"))
    assert result["confirm"][0] == key("C")
    assert result["new_only"] == list(map(key, "ABCDEFGHIJKLM"))
    assert p.interleave(["a"], list(range(30))) == ["a", *range(24)]


@pytest.mark.parametrize(
    ("bad", "vals"),
    [("Z" * 15, [0, 0]), ("", [0, 0]), (key("B"), [0, 0]), (key("A"), [0, np.inf]), (key("X"), [0])],
)
def test_validate_before_cast_or_ranking(bad, vals):
    with pytest.raises(ValueError):
        p.row([key("B"), bad], vals, [0, 0], [None] * 25, [None] * 25)


def fixture():
    uid = np.array(["x", "y:c3"])
    data = dict(
        uid=uid,
        start=np.array([0, 2]),
        mk=np.array(list(map(key, "BAC"))),
        direct=np.array([0.0, 0.0, 1.0]),
        direct_library=np.array([1.0, 0.0, 0.0]),
    )
    ids = sorted(hashlib.sha256(f"v33.raw.1/{u}".encode()).hexdigest()[:20] for u in uid)
    tape = pl.DataFrame(
        dict(
            molecule_id=np.repeat(ids, 25),
            rank=list(range(1, 26)) * 2,
            mk=[key("Z")] * 25 + [None] * 25,
            joint=list(-np.arange(25.0)) * 2,
        )
    )
    return data, tape


def test_atomic_issue_is_readable_and_cannot_be_overwritten(tmp_path):
    data, tape = fixture()
    menu = p.project(data, tape)
    assert menu["direct"][0, :3].tolist() == [key("A"), key("B"), ""]
    assert menu["direct_library"][0, 0] == key("B")
    assert (menu["assembly"] == key("Z")).sum() == 1
    root = tmp_path / "locked"
    metadata = dict(assembly_file="top25", assembly="1" * 64, slots="2" * 64)
    digest = p.publish(root, data["uid"], menu, metadata)
    m = json.loads(p.authenticated(root / "receipt.json", digest))
    assert m["allow_promotion"] is False
    assert p.sha((root / "predictions.npz").read_bytes()) == m["predictions"]
    with np.load(root / "predictions.npz", allow_pickle=False) as issued:
        assert issued.files == ["uid", *p.ARMS]
        for arm in p.ARMS:
            np.testing.assert_array_equal(issued[arm], menu[arm])
    with pytest.raises(ValueError):
        p.publish(root, data["uid"], menu, metadata)


@pytest.mark.parametrize("what", ["start", "rank", "order", "alias", "id"])
def test_project_rejects_wrong_source_or_axis(what):
    data, tape = fixture()
    if what == "start":
        data["start"][1] = 0
    if what == "rank":
        tape[1, "rank"] = 1
    if what == "order":
        tape[2, "joint"] = 1.0
    if what == "alias":
        tape[2, "joint"] = np.nan
    if what == "id":
        tape[12, "molecule_id"] = "other"
    with pytest.raises(ValueError):
        p.project(data, tape)


def test_digest_and_lineage_before_parquet(tmp_path):
    tape = fixture()[1]
    path = tmp_path / "top25.parquet"
    tape.write_parquet(path)
    info = {"bytes": path.stat().st_size, "sha256": p.sha(path.read_bytes())}
    meta = dict(
        allow_promotion=False, order_sha256=p.ORDER, masks=p.DONORS, query=p.QUERY, outputs={path.name: info}
    )
    receipt = tmp_path / "release.json"
    receipt.write_text(json.dumps(meta))
    digest = p.sha(receipt.read_bytes())
    result, _ = p.read_assembly(tmp_path, digest)
    assert result.equals(tape)
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="digest"):
        p.read_assembly(tmp_path, digest)
    receipt.write_text(json.dumps(dict(meta, allow_promotion=True)))
    with pytest.raises(ValueError, match="inputs"):
        p.read_assembly(tmp_path, p.sha(receipt.read_bytes()))
