"""Synthetic handoff tests. Never discover a model, catalogue or acquisition file."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.v33.live_writer import Proposal
from scripts.discovery import direct_issue as direct
from scripts.discovery.live_inverse import LiveInverse, Observation, SearchHit
from scripts.v34.raw_reader import RawReader
from scripts.v35 import live_roster
from scripts.v35.live_reader import LiveReader

A, B = "A" * 14, "B" * 14
BITS = b"\x01" + bytes(255)


def scans(*owners):
    return pl.DataFrame(
        [
            dict(
                molecule_id=owner,
                spectrum_id=i,
                adduct="[M+H]+",
                precursor_mz=120.0,
                collision_energy_ev=20.0,
                ms2_mzs=[20.0 + i],
                ms2_normalized_intensities=[1.0],
            )
            for i, owner in enumerate(owners)
        ]
    )


class Store:
    def __init__(self):
        self.status = np.array([0, 0, 1, 2], np.int8)

    def __len__(self):
        return len(self.status)


class Keys:
    def __init__(self):
        self.prefetched = []

    def prefetch(self, unique):
        self.prefetched.append(tuple(unique))

    def __call__(self, s):
        assert s in self.prefetched[-1]
        return {"OCC": A, "CCO": A, "N": B}[s]


def _issuer():
    return direct.DirectIssuer(direct.pack_weights(np.ones((5, 16)), np.ones((5, 6))))


def test_one_encoding_per_interleaved_owner_and_exact_binding_before_reader(tmp_path):
    calls, bound = [], []
    unit = np.zeros(256, np.float32)
    unit[0] = 1

    def encode(bag):
        assert bag.molecule_id == "query"
        calls.append(tuple(int(scan.raw_mzs[0]) for scan in bag.scans))
        return SimpleNamespace(z_spec=unit, z_rank=np.zeros(2048, np.float32), tag=calls[-1])

    scorer = SimpleNamespace(
        mol_m2_weight_t=np.zeros((2048, 256), np.float32),
        mol_bias=unit,
        tau_joint=1.0,
        nb_coeff=0.0,
        encode_single_bag=encode,
    )

    def stream(rows):
        assert [r["spectrum_id"] for r in rows] == list(range(len(rows)))
        offers = [Proposal(A, "OCC", "C2H6O", 46.0, BITS)] if rows[0]["ms2_mzs"] == [24.0] else []
        yield "query", offers

    def search(bag, window, encoding):
        assert window is scorer and encoding.tag == calls[-1]
        if len(bag.scans) == 2:
            s = "OCC" if encoding.tag[0] == 20 else "CCO"
            yield SearchHit(A, "raw1", s, BITS, 1.0 + 2.0**-40, -1.0, 0.0, -5.0, 0)
            yield SearchHit(B, "raw2", "N", BITS, 1.0, -1.0, 0.0, -5.0, 0)

    def rows_of(unique):
        bound.append(unique)
        return {"OCC": np.uint64(0), "CCO": 1, "N": np.int32(2), "other": 9}

    def view():
        assert bound == [("OCC", "N", "CCO")]
        return Store()

    reader = LiveReader.__new__(LiveReader)
    reader.raw = RawReader.__new__(RawReader)
    reader.raw.adducts = ["[M+H]+"]

    def physical(out, block, store, spectra):
        out["n_scans"][block.slots] = np.diff(block.off)
        out["full"][block.slots] = block.rows[block.off[:-1]]

    reader._score_block = physical
    key_of = Keys()
    joined = live_roster.score(
        scans(" b ", "a", " b ", "empty", "c", "a"),
        view,
        inverse=LiveInverse(scorer),
        writer=SimpleNamespace(stream=stream),
        search=search,
        issuer=_issuer(),
        reader=reader,
        rows_of=rows_of,
        key_of=key_of,
    )
    assert calls == [(20, 22), (21, 25), (23,), (24,)]
    assert key_of.prefetched == bound
    assert joined.acquisition_ids == ("b", "a", "empty", "c")
    assert joined.owner_ids == ("b", "a", "c")
    slots = joined.slots
    assert slots["molecule_id"].to_list() == ["b", "b", "a", "a", "c"]
    assert slots["smiles"].to_list() == ["OCC", "N", "CCO", "N", "OCC"]
    assert slots["store_row"].to_list() == [0, 2, 1, 2, 0]
    assert slots["direct"].to_list() == [1.0 + 2.0**-40, 1.0] * 2 + [1.0]
    np.testing.assert_array_equal(joined.result.scores["n_scans"], [2, 2, 2, 2, 1])
    np.testing.assert_array_equal(joined.result.ranking.order, [1, 0, 3, 2, 4])
    slots[0, "smiles"] = "CCO"  # identical key but different physical row
    assert joined.slots[0, "smiles"] == "OCC"
    with pytest.raises(ValueError, match="outside"):
        joined.write_submission(tmp_path / "bad.csv", joined.owner_ids, fallback_ids=joined.owner_ids)


def observation(drawing="OCC"):
    return Observation(
        direct.shortlist([(A, 1.0)], []),
        {A: direct.Evidence(0.1, 0.2, 0.3, 0.4, -1.0, 0.0, -2.0)},
        {A: drawing},
    )


def reject(*, raw=None, **replace):
    args = dict(
        inverse=SimpleNamespace(query=lambda *a, **kw: observation()),
        writer=None,
        search=None,
        issuer=_issuer(),
        reader=SimpleNamespace(score=lambda *a, **kw: pytest.fail("reader must not be called")),
        rows_of=lambda unique: {"OCC": 0},
        key_of=Keys(),
    )
    live_roster.score(scans("a") if raw is None else raw, Store(), **(args | replace))


@pytest.mark.parametrize(
    "row", [None, True, np.bool_(True), 1.0, np.timedelta64(1, "ns"), [1], -1, 4, 2**70, 3]
)
def test_invalid_or_unsupported_store_row_fails_before_scoring(row):
    with pytest.raises(ValueError, match="integer store row|Unsupported molecule"):
        reject(rows_of=lambda unique: {"OCC": row})


def test_distinct_spellings_cannot_share_a_row_even_if_keys_agree():
    cases = iter([observation("CCO"), observation("OCC")])
    with pytest.raises(ValueError, match="share a store row"):
        reject(
            raw=scans("a", "b"),
            inverse=SimpleNamespace(query=lambda *a, **kw: next(cases)),
            rows_of=lambda unique: {"OCC": 1, "CCO": 1},
        )


def test_missing_or_conflicting_binding_rejected():
    with pytest.raises(ValueError, match="Missing drawing"):
        reject(rows_of=lambda unique: {"CCO": 0})
    with pytest.raises(ValueError, match="Canonical key mismatch"):
        reject(inverse=SimpleNamespace(query=lambda *a, **kw: observation("N")))
    with pytest.raises(ValueError, match="Invalid retained SMILES"):
        reject(inverse=SimpleNamespace(query=lambda *a, **kw: observation("OCC;CCO")))


@pytest.mark.parametrize("bad", [np.array([1], np.float32), np.array([[1.0]]), np.array([np.nan])])
def test_direct_must_be_complete_finite_float64(bad):
    with pytest.raises(ValueError, match="Direct logit"):
        reject(issuer=SimpleNamespace(score=lambda *a: bad))


def test_empty_incomplete_or_oversize_slate_never_reaches_reader():
    tie = direct.shortlist([(chr(65 + i // 26) + chr(65 + i % 26) * 13, 1.0) for i in range(43)], [])
    assert len(tie.keys) == 43
    for observed, message in (
        (Observation(direct.shortlist([], []), {}, {}), "No acquisition"),
        (Observation(observation().slate, {}, {A: "OCC"}), "one drawing"),
        (Observation(observation().slate, observation().evidence, {B: "OCC"}), "one drawing"),
        (Observation(tie, dict.fromkeys(tie.keys), dict.fromkeys(tie.keys)), "42 candidates"),
    ):
        with pytest.raises(ValueError, match=message):
            reject(inverse=SimpleNamespace(query=lambda *a, case=observed, **kw: case))


def test_invalid_inverse_is_never_silently_treated_as_no_offers():
    def broken(*args, **kwargs):
        raise ValueError("invalid raw peak list")

    with pytest.raises(ValueError, match="invalid raw peak list"):
        reject(inverse=SimpleNamespace(query=broken))


def test_reject_labelled_ambiguous_or_duplicate_acquisitions_before_any_query():
    never = SimpleNamespace(query=lambda *a, **kw: pytest.fail("must reject before query"))
    for raw in (
        scans("a").with_columns(answer=pl.lit("x")),
        scans("a").drop("adduct"),
        scans("a", " a"),
        scans("a", "b").with_columns(spectrum_id=pl.lit("identical")),
    ):
        with pytest.raises(ValueError):
            reject(raw=raw, inverse=never)
