"""A signed menu must reproduce the registered rule, even when every new key is legal."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scripts.discovery import system_grade as grade
from scripts.discovery import system_policy as policy
from scripts.v33.masked_policy import opaque


@pytest.fixture
def release(tmp_path, monkeypatch):
    """Two artificial owners. Include a shared key, two new keys, one charged alias and holes."""
    uid = np.array(["q", "q:c3"])
    data = dict(
        uid=uid,
        start=np.array([0, 5]),
        mk=np.array([c * 14 for c in "ABCDEABCDE"]),
        direct=np.tile([0.0, 0.0, -2.0, -6.0, -9.0], 2),
        direct_library=np.tile([-1.0, 0.0, -3.0, -5.0, -8.0], 2),
    )
    tape = pl.DataFrame(
        dict(
            molecule_id=np.repeat(sorted(map(opaque, uid)), 25),
            rank=list(range(1, 26)) * 2,
            mk=([c * 14 for c in "BZBY"] + [None] * 21) * 2,
            joint=([10.0, 9.0, 8.0, 6.0] + [None] * 21) * 2,
        )
    )
    monkeypatch.setattr(grade, "ASSEMBLY", tmp_path)
    path = tmp_path / "top25.parquet"
    tape.write_parquet(path)
    binding = dict(bytes=path.stat().st_size, sha256=grade.sha(path.read_bytes()))
    source = dict(**grade.ASSEMBLY_SOURCES, allow_promotion=False, outputs={path.name: binding})
    payload = json.dumps(source).encode()
    (tmp_path / "release.json").write_bytes(payload)
    digest = grade.sha(payload)
    verified, source_binding = policy.read_assembly(tmp_path, digest)
    assert verified.equals(tape) and source_binding == binding
    meta = dict(
        **grade.ASSEMBLY_SOURCES,
        assembly=digest,
        assembly_file="top25",
        binding=binding,
        slots=grade.SLOTS,
        prior=grade.PRIOR,
        reserve=policy.RESERVE,
        primary=["mixture", "direct"],
        policy=grade.sha(Path(policy.__file__).read_bytes()),
        incumbent=policy.INCUMBENT,
        numpy=np.__version__,
    )
    return data, tape, meta


def publish_and_verify(tmp_path, data, menu, meta):
    """Use the real writer, fresh digest and reader for every negative case."""
    path = tmp_path / "policy"
    digest = policy.publish(path, data["uid"], menu, meta)
    doc = json.loads(grade.verified_bytes(path / "receipt.json", digest), object_pairs_hook=grade.unique)
    owners = grade.sha("\n".join(data["uid"]).encode())
    uid, ranking = grade.unpack(doc, (path / "predictions.npz").read_bytes(), len(data["uid"]), owners)
    for name in grade.CONTROLS:
        np.testing.assert_array_equal(ranking[name], grade.order(data["start"], data["mk"], data[name]))
    # This is the old support-only criterion. Every negative below meets it.
    grade.support_counts(data["start"], data["mk"], ranking, ranking["assembly"])
    return grade.verify_assembly(doc, uid, data, data["mk"], ranking)


def test_projected_policy_survives_independent_readback(tmp_path, release):
    data, tape, meta = release
    report, charged = publish_and_verify(tmp_path, data, policy.project(data, tape), meta)
    assert report["duplicates"] == 2 and report["nulls"] == 42
    assert charged[0, 0] == charged[0, 2] == "B" * 14


@pytest.mark.parametrize("name", ("mixture", "mixture_library", "confirm", "new_only", "tail", "interleave"))
def test_same_support_and_fresh_digest_cannot_change_one_arm(tmp_path, release, name):
    data, tape, meta = release
    menu = policy.project(data, tape)
    menu[name][0, :2] = menu[name][0, [1, 0]]
    with pytest.raises(ValueError, match="policy positions"):
        publish_and_verify(tmp_path, data, menu, meta)


@pytest.mark.parametrize("change", ["swap", "omit", "alternate_joint"])
def test_arm_content_bound_even_with_all_names_present(tmp_path, release, change):
    data, tape, meta = release
    menu = policy.project(data, tape)
    if change == "swap":
        assert not np.array_equal(menu["confirm"], menu["new_only"])
        menu["confirm"], menu["new_only"] = menu["new_only"], menu["confirm"]
    elif change == "omit":
        menu["mixture"][:] = ""
    else:
        # Same first appearances and direct controls. Only the normalized reserved mass changes.
        altered = policy.project(data, tape.with_columns((100 * pl.col("joint")).alias("joint")))
        np.testing.assert_array_equal(altered["assembly"], menu["assembly"])
        assert not np.array_equal(altered["mixture"], menu["mixture"])
        menu = altered
    with pytest.raises(ValueError, match="policy positions"):
        publish_and_verify(tmp_path, data, menu, meta)


@pytest.mark.parametrize("field", ["policy", "incumbent", "numpy"])
def test_correct_ranks_still_require_the_registered_producers(tmp_path, release, field):
    data, tape, meta = release
    meta[field] = "0" * 64
    with pytest.raises(ValueError, match="source|runtime"):
        publish_and_verify(tmp_path, data, policy.project(data, tape), meta)
