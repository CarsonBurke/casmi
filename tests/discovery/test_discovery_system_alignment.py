"""Cross-check the UID, raw acquisition and proposal axes without an archive or answer."""

from __future__ import annotations

import hashlib
import io
from itertools import permutations

import numpy as np
import polars as pl
import pytest

from scripts.discovery import system_grade, system_mixed, system_policy, system_queries

# The numeric, lexical and signed opaque orders are all different. The opaque
# permutation is a three-cycle, so the inverse is distinct from the forward map.
UID = ("w1:12", "w1:17:c3", "w1:2", "w1:25")
OPAQUE = (
    "b7515128bc94798aec59",
    "1cd937ab398b70cfa47a",
    "68be218194300f2ad1bf",
    "e221b85a7b8d1334ece1",
)
PLAIN_17 = "c94168989c5420f4798b"


def _raw(ids):
    return pl.DataFrame({"molecule_id": ids, "spectrum_id": [f"r{i}" for i in range(len(ids))]})


def test_w1_numbers_only_resolve_acquisitions_after_exact_opaque_join():
    names = pl.DataFrame({"uid": [*UID, "w1:17"]})
    queries = pl.DataFrame({"mol_id": [2, 17, 25, 12], "spectra": [[6], [27, 12], [9], [1]]})
    raw = _raw([OPAQUE[1], *sorted(OPAQUE)])
    for panel, source in ((names, queries), (names.reverse(), queries), (names, queries.reverse())):
        scans = system_queries.roster(raw, panel, source)
        assert scans["mol_id"].to_list() == [17, 17, 2, 12, 25]
        assert scans["scan"].to_list() == [27, 12, 6, 1, 9]
    with pytest.raises(ValueError, match="owner order"):
        system_queries.roster(raw.reverse(), names, queries)
    with pytest.raises(ValueError, match="missing owner"):
        system_queries.roster(raw, names.filter(pl.col("uid") != "w1:17:c3"), queries)
    # The two names can coexist in the larger source table. Selecting both for
    # the same physical row in one signed roster would double-count its scans.
    with pytest.raises((ValueError, pl.exceptions.ComputeError)):
        system_queries.roster(_raw(sorted([*OPAQUE, PLAIN_17])), names, queries)


def _signed(uid):
    # Authenticate this synthetic envelope independently of the owner-order pin.
    columns = np.full((len(uid), 25), "", dtype="U14")
    columns[:, 0] = [chr(65 + i) * 14 for i in range(len(uid))]
    blob = io.BytesIO()
    arms = dict.fromkeys(system_grade.ARMS, columns)
    np.savez(blob, uid=np.asarray(uid), **arms)
    raw = blob.getvalue()
    meta = dict(
        schema=system_grade.SCHEMA,
        allow_promotion=False,
        slots=system_grade.SLOTS,
        arms=list(arms),
        assembly_file="top25",
        assembly="0" * 64,
        predictions=hashlib.sha256(raw).hexdigest(),
    )
    owners = hashlib.sha256("\n".join(UID).encode()).hexdigest()
    return system_grade.unpack(meta, raw, n=len(UID), owners=owners)


def test_independent_uid_order_check_after_resealing():
    assert _signed(UID)[0].tolist() == list(UID)
    for ids in (UID[1:], UID[::-1], (UID[0], UID[0], *UID[2:]), (UID[0], "w1:17", *UID[2:])):
        with pytest.raises(ValueError, match="owner axis"):
            _signed(ids)


def test_all_independent_direct_and_proposal_permutations():
    # Known full-UID digests above are independent of both runtime hash functions.
    by_uid = dict(zip(UID, OPAQUE, strict=True))
    for direct in permutations(UID):
        uid = np.asarray(direct)
        uid.setflags(write=False)
        for source in permutations(OPAQUE):
            indices = system_policy.align(uid, list(source))
            assert indices.dtype == np.int64 and indices.shape == (len(UID),)
            assert indices.tolist() == [source.index(by_uid[u]) for u in direct]


@pytest.mark.parametrize(
    "direct,offered",
    [
        (UID[:-1], OPAQUE),
        (UID, OPAQUE[:-1]),
        (UID, (*OPAQUE, PLAIN_17)),
        ((UID[0], UID[0], *UID[2:]), OPAQUE),
        (UID, (OPAQUE[0], OPAQUE[0], *OPAQUE[2:])),
        ((UID[0], UID[0], *UID[2:]), (OPAQUE[0], OPAQUE[0], *OPAQUE[2:])),
        (UID, (OPAQUE[0], PLAIN_17, *OPAQUE[2:])),
        (UID, (OPAQUE[0], OPAQUE[1] + "0", *OPAQUE[2:])),
        ((UID[0], "w1:17", *UID[2:]), OPAQUE),
    ],
)
def test_reject_changed_crosswalk_even_if_total_rows_match(direct, offered):
    with pytest.raises(ValueError):
        system_policy.align(np.asarray(direct), list(offered))


def test_mixed_ballot_keeps_empty_owners_and_unpaid_slots_when_reindexed():
    response = pl.DataFrame(
        {
            "molecule_id": sorted(OPAQUE),
            "smiles": [["CO", "", "CN"], [], ["CC"], ["C"]],
            "routes": [3, 0, 1, 1],
        }
    )
    expected = [["CC"], ["CO", None, "CN"], [], ["C"]]
    ballots = system_mixed.ballot(response["molecule_id"], response)
    for source in (ballots, ballots.reverse(), ballots[[1, 2, 0, 3]]):
        index = system_policy.align(np.asarray(UID), source["molecule_id"].to_list())
        assert source["smiles"].gather(index).to_list() == [
            row + [None] * (25 - len(row)) for row in expected
        ]
    # A complete response includes the owner whose list was entirely blank.
    with pytest.raises(ValueError):
        system_policy.align(np.asarray(UID), ballots[[0, 2, 3]]["molecule_id"].to_list())


def test_full_size_synthetic_axis_crosses_255_and_512_without_index_wrap():
    names = sorted(f"w1:{i}{':c3' if i >= 607 else ''}" for i in range(845))
    owners = np.asarray(names)
    raw = [hashlib.sha256(f"v33.raw.1/{u}".encode()).hexdigest()[:20] for u in names]
    proposals = sorted(raw)
    indices = system_policy.align(owners, proposals)
    assert indices.dtype == np.int64
    assert np.array_equal(np.sort(indices), np.arange(len(names)))
    assert [proposals[j] for j in indices] == raw


def test_independent_judge_and_policy_choose_same_sources_even_with_holes():
    # The signed assembly tape is in opaque order. A direct-order list of
    # indices points into that tape, while the independent judge scatters it.
    ids = sorted(OPAQUE)
    a, b, c, d = (letter * 14 for letter in "ABCD")
    raw = [[a, None, a, b], [None], [c], [d]]
    tape = pl.DataFrame(
        {
            "molecule_id": np.repeat(ids, 25),
            "rank": np.tile(np.arange(1, 26), len(ids)),
            "mk": [v for row in raw for v in row + [None] * (25 - len(row))],
        }
    )
    selection = system_policy.align(np.asarray(UID), ids)
    by_source = np.array([[a, b], ["", ""], [c, ""], [d, ""]])
    judged = system_grade.assembly_ranking(OPAQUE, tape)
    np.testing.assert_array_equal(judged[:, :2], by_source[selection])
    assert (judged[:, 2:] == "").all()
    with pytest.raises(ValueError, match="owner or rank"):
        system_grade.assembly_ranking(OPAQUE, tape.with_columns(molecule_id=pl.Series(np.repeat(OPAQUE, 25))))
