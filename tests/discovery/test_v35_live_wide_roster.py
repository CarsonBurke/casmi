"""Generated observations through a private molecular store and exact local CSV."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from test_v35_live_reader import reader, weights  # noqa: F401 (reader fixtures)
from test_v35_live_roster import scans
from test_v35_roster_emission import FINGERPRINT, _issuer, _observation, _read, _scan

from casmi.chem import ELEMENT_INDEX
from casmi.v33.live_writer import Proposal
from scripts.discovery import direct_issue as direct
from scripts.discovery.live_inverse import LiveInverse, Observation, SearchHit
from scripts.v35.live_store import LiveStore
from scripts.v35.live_wide import WideLiveReader
from scripts.v35.live_wide_roster import WideLiveStore

PRIMARY = tuple("C" * n + end for n in range(3, 11) for end in ("", "N", "O"))
TIE = ("C", "CN", "OCC")
WRITER = tuple("C" * n + end for n in range(3, 11) for end in ("Cl", "F"))
WIDE = PRIMARY + TIE + WRITER
ORDINARY = PRIMARY + ("CCO",)


@pytest.fixture
def model(request):
    base = request.getfixturevalue("reader")
    return WideLiveReader(base.raw, *request.getfixturevalue("weights"))


def _inputs(store, model, encodings):
    unit = np.zeros(256, np.float32)
    unit[0] = 1

    def encode(bag):
        assert bag.molecule_id == "query"
        encodings.append(tuple(int(scan.raw_mzs[0]) for scan in bag.scans))
        return SimpleNamespace(z_spec=unit, z_rank=np.zeros(2048, np.float32))

    window = SimpleNamespace(
        mol_m2_weight_t=np.zeros((2048, 256), np.float32),
        mol_bias=unit,
        tau_joint=1.0,
        nb_coeff=0.0,
        encode_single_bag=encode,
    )

    def search(bag, scorer, encoding):
        assert scorer is window
        for i, drawing in enumerate(PRIMARY):
            yield SearchHit(store.key_of(drawing), str(i), drawing, FINGERPRINT, 24 - i, -1, 0, -1, 0)
        # OCC and CCO are the same chemical key. The primary raw tiebreak
        # must preserve OCC on the wide owner and CCO on the ordinary one.
        for drawing in TIE if len(bag.scans) == 2 else ():
            yield SearchHit(store.key_of(drawing), drawing, drawing, FINGERPRINT, 0, -1, 0, -1, 0)
        yield SearchHit(store.key_of("CCO"), "Z", "CCO", FINGERPRINT, 0, -1, 0, -1, 0)
        yield SearchHit(store.key_of("CO"), "low", "CO", FINGERPRINT, -1, -1, 0, -1, 0)

    def stream(rows):
        assert all(row["molecule_id"] == "query" for row in rows)
        candidates = WRITER if len(rows) == 2 else ()
        # Only the generated drawing, key and packed fingerprint enter Direct.
        yield "query", [Proposal(store.key_of(s), s, "", 0.0, FINGERPRINT) for s in candidates]

    return dict(
        inverse=LiveInverse(window),
        writer=SimpleNamespace(stream=stream),
        search=search,
        reader=model,
        issuer=_issuer(),
    )


def test_live_inverse_through_private_store_to_exact_top25_with_rank25_tie(tmp_path, model):
    raw = scans("tie,owner", "ordinary", "tie,owner")
    encoded = []
    with WideLiveStore(tmp_path) as store:
        args = _inputs(store, model, encoded)
        roster = store.score(raw, **args)
        assert encoded == [(20, 22), (21,)]
        assert len(model.raw.calls) == 1
        assert roster.acquisition_ids == roster.owner_ids == ("tie,owner", "ordinary")
        slots = roster.slots
        assert slots.height == 68
        # Writer-only keys occupy slots in canonical order. Writer rank
        # remains a separate feature of the trained Direct issuer.
        ordered = [*PRIMARY, *sorted(TIE, key=store.key_of), *sorted(WRITER, key=store.key_of), *ORDINARY]
        assert slots["smiles"].to_list() == ordered
        assert slots["key"].to_list() == list(map(store.key_of, ordered))
        np.testing.assert_array_equal(roster.result.scores["n_scans"], [2] * 43 + [1] * 25)
        np.testing.assert_allclose(
            slots["direct"][:43].to_numpy(),
            -np.log([*range(1, 25), 26, 26, 26, *([1] * 16)]),
            rtol=0,
            atol=1e-14,
        )
        exact = sorted(set(WIDE + ORDINARY))
        view = store._view()
        assert len(view) == len(exact) == 44
        assert slots["store_row"].to_list() == [exact.index(s) for s in ordered]
        for spelling in ("OCC", "CCO"):
            assert view.atoms(exact.index(spelling))[0, 0] == ELEMENT_INDEX[spelling[0]]
        assert store.key_of("OCC") == store.key_of("CCO")
        # The Forward double gives the smallest committed row the highest
        # score. Methane is a cutoff tie member with no paid Direct rank.
        assert sorted(WIDE)[0] == "C"
        direct_order = sorted(range(43), key=lambda i: (-slots[i, "direct"], slots[i, "key"]))
        assert ordered.index("C") not in direct_order[:25]
        slots[0, "smiles"] = "tampered"
        report = roster.write_submission(tmp_path / "wide.csv", ["ordinary", "tie,owner"])
        assert not report.missing and not report.padded and not report.direct_ranks
        assert _read(report.path) == [("ordinary", sorted(ORDINARY)[:25]), ("tie,owner", sorted(WIDE)[:25])]
        assert roster.slots[0, "smiles"] == PRIMARY[0]
    assert list(tmp_path.iterdir()) == [report.path]


def test_ordinary_store_parity_and_frozen_builder_width_guard(tmp_path, model):
    with WideLiveStore(tmp_path) as store:
        args = _inputs(store, model, [])
        raw = scans("one")
        stock = LiveStore.score(store, raw, **args)
        wide = store.score(raw, **args)
        assert wide.slots.equals(stock.slots)
        for k, value in stock.result.scores.items():
            assert wide.result.scores[k].tobytes() == value.tobytes()
        for a, b in zip(wide.result.ranking, stock.result.ranking, strict=True):
            np.testing.assert_array_equal(a, b)
        with pytest.raises(ValueError, match="42 candidates"):
            LiveStore.score(store, scans("wide", "wide"), **args)
        assert len(model.raw.calls) == 2


def _supplied(model, cases):
    def query(rows, **kwargs):
        return cases[rows[0]["molecule_id"]]

    return dict(
        inverse=SimpleNamespace(query=query), writer=None, search=None, reader=model, issuer=_issuer()
    )


def test_unsupported_wide_owner_keeps_direct_and_requires_explicit_consent(tmp_path, model):
    with WideLiveStore(tmp_path) as store:
        held = _observation(store.key_of, [(s, s, 1.0) for s in WIDE])
        absent = Observation(direct.shortlist([], []), {}, {})
        args = _supplied(model, {"no-scan": held, "no-offers": absent})
        scans = pl.DataFrame([_scan("no-scan", empty=True), _scan("no-offers")])
        mixed = store.score(scans, **args)
        assert mixed.acquisition_ids == ("no-scan", "no-offers") and mixed.owner_ids == ("no-scan",)
        path = tmp_path / "fallback.csv"
        with pytest.raises(ValueError, match="fallback_ids"):
            mixed.write_submission(path, mixed.acquisition_ids, fallback_ids=["no-scan"])
        with pytest.raises(ValueError, match="No acquisition"):
            store.score(scans.tail(1), **args)
        roster = store.score(scans.head(1), **args)
        assert roster.slots.height == 43 and np.isnan(roster.result.scores["full"]).all()
        with pytest.raises(ValueError, match="fallback_ids"):
            roster.write_submission(path, ["no-scan"])
        assert not path.exists()
        issued = roster.write_submission(path, ["no-scan"], fallback_ids=["no-scan"])
        assert issued.direct_ranks == {"no-scan": tuple(range(1, 26))}
        assert _read(path) == [("no-scan", sorted(WIDE, key=store.key_of)[:25])]
        assert not model.raw.calls


def test_malformed_inputs_and_cost_overrun_never_start_forward(tmp_path, model, request):
    with WideLiveStore(tmp_path) as store:
        key = store.key_of("OCC")
        slate = direct.shortlist([(key, 1.0)], [])
        valid = {key: direct.Evidence(1, 1, 1, 1, 1, 1, 1)}
        for evidence, drawings, error in (
            ({}, {key: "OCC"}, "Incomplete"),
            (valid, {}, "Incomplete"),
            (valid, {key: 42}, "literal"),
            (valid, {key: "CN"}, "Canonical key mismatch"),
        ):
            case = Observation(slate, evidence, drawings)
            with pytest.raises(ValueError, match=error):
                store.score(scans("q"), **_supplied(model, {"q": case}))
        assert len(store._mols.cache) == 0
        limited = WideLiveReader(model.raw, *request.getfixturevalue("weights"), max_extra_edges=83)
        with pytest.raises(ValueError, match="84 extra physical edges"):
            store.score(scans("wide", "wide"), **_inputs(store, limited, []))
        assert not model.raw.calls
