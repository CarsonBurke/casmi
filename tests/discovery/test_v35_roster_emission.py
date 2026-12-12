"""Exercise the live Direct shortlist through the exact ranked CSV with synthetic evidence."""

import csv
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.chem import MetricKeys
from casmi.v32 import input as source
from casmi.v33.live_writer import Proposal
from scripts.discovery import direct_issue as direct
from scripts.discovery import live_inverse as inverse
from scripts.v34.raw_reader import RawReader
from scripts.v35 import live_roster
from scripts.v35.live_reader import LiveReader

CHAINS = tuple("C" * n for n in range(1, 27))
FINGERPRINT = b"\x80" + bytes(255)


@pytest.fixture
def key_of(tmp_path):
    return source.CachedMetricKeys(MetricKeys(tmp_path / "empty"))


def _scan(owner, *, empty=False):
    return dict(
        molecule_id=owner,
        spectrum_id=f"scan-{owner}",
        instrument_type="timsTOF",
        precursor_mz=117.091,
        adduct="[M+H]+",
        collision_energy_ev=20.0,
        ms2_mzs=[] if empty else [27.023, 43.018, 57.034],
        ms2_normalized_intensities=[] if empty else [0.1, 1.0, 0.2],
    )


def _issuer():
    # The mixed Direct score reduces to minus log search rank. A single-source
    # observation still takes the issuer's actual fallback branch.
    weights = np.zeros((5, len(direct.DIRECT)))
    weights[:, 0] = 1
    return direct.DirectIssuer(direct.pack_weights(weights, weights[:, : len(direct.GLOBAL)]))


def _observation(key_of, search, writer=()):
    hits = [
        inverse.SearchHit(key_of(s), raw, s, FINGERPRINT, value, -1.0, -2.0, -3.0, 0)
        for s, raw, value in search
    ]
    unit = np.zeros(256, np.float32)
    unit[0] = 1
    projection = direct.InverseProjection(np.zeros((2048, 256), np.float32), unit, 1.0, 0.0)
    encoding = SimpleNamespace(z_spec=unit, z_rank=np.zeros(2048, np.float32))
    return inverse.resolve(hits, writer, projection, encoding)


class _Store:
    """Physical row numbers are deliberately unrelated to Direct or owner order."""

    def __init__(self, scores):
        drawings = sorted(scores, reverse=True)
        self.rows = {s: i for i, s in enumerate(drawings)}
        self.priority = np.array([scores[s] for s in drawings], np.float64)
        self.status = np.zeros(len(drawings), np.int8)

    def __len__(self):
        return len(self.rows)

    def rows_of(self, smiles):
        return {s: self.rows[s] for s in smiles}


class _Reader(LiveReader):
    """Keep scan cleaning, slot scheduling, support and ranking. Replace only model inference."""

    def __init__(self):
        self.raw = RawReader.__new__(RawReader)
        self.raw.adducts = ["[M+H]+"]

    def _score_block(self, out, block, store, spectra):
        counts = np.diff(block.off)
        live = counts > 0
        out["n_scans"][block.slots] = counts
        first = block.off[:-1][live]
        out["full"][block.slots[live]] = store.priority[block.rows[first]]


def _score(scans, cases, key_of, store):
    def query(rows, *, writer, search):
        (owner,) = {row["molecule_id"] for row in rows}
        return cases[owner]

    return live_roster.score(
        pl.DataFrame(scans),
        store,
        inverse=SimpleNamespace(query=query),
        writer=object(),
        search=object(),
        issuer=_issuer(),
        reader=_Reader(),
        rows_of=store.rows_of,
        key_of=key_of,
    )


def _read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        assert next(reader) == ["molecule_id", "smiles"]
        return [(owner, joined.split(";")) for owner, joined in reader]


@pytest.mark.parametrize("tie", [False, True])
def test_shared_rank_27_reaches_first_and_direct_tie_pays_exact_last_drawing(tmp_path, key_of, tie):
    primary = [(s, f"key{i}", 100 - i if i < 23 else 50) for i, s in enumerate(CHAINS)]
    # Two equivalent search drawings and a writer proposal use one canonical key.
    # The primary raw-key tiebreak prefers the literal noncanonical spelling.
    assert key_of("OCC") == key_of("CCO")
    primary.extend([("CCO", "B", 1), ("OCC", "A", 1)])
    proposal = Proposal(key_of("CCO"), "CCO", "C2H6O", 46.04, FINGERPRINT)
    case = _observation(key_of, primary, [proposal])
    assert len(case.slate.keys) == 27
    assert case.slate.search_rank[-1] == 27
    assert key_of("OCC") not in dict(case.ranked(_issuer()))

    cutoff = sorted(CHAINS[23:], key=key_of)
    priority = {s: 100 - i for i, s in enumerate(CHAINS[:23])}
    priority.update({s: 0 for s in cutoff})
    priority[cutoff[-1]] = 0 if tie else 1
    priority["OCC"] = 200
    owner = "007,case"
    joined = _score([_scan(owner)], {owner: case}, key_of, _Store(priority))
    assert joined.slots["smiles"].to_list() == [*CHAINS[:23], *cutoff, "OCC"]
    assert joined.slots.schema["direct"] == pl.Float64
    np.testing.assert_array_equal(joined.slots["direct"], -np.log([*range(1, 24), 25, 25, 25, 27]))
    np.testing.assert_array_equal(joined.result.scores["n_scans"], np.ones(27, int))
    out = joined.write_submission(tmp_path / "issued.csv", [owner])
    assert not out.missing and not out.padded and not out.direct_ranks
    # Emitting by reassigned scores and keys alone can change the final paid position.
    expected = ["OCC", *CHAINS[:23], cutoff[0 if tie else -1]]
    assert _read(out.path) == [(owner, expected)]


def test_short_and_unsupported_require_distinct_fallback_consent_and_keep_positions(
    tmp_path, key_of, monkeypatch
):
    monkeypatch.setattr(source, "CURATED_FALLBACK_SMILES", CHAINS)
    cases = {
        "no-peaks": _observation(key_of, [(s, s, i) for i, s in enumerate(CHAINS[:25])]),
        "short": _observation(key_of, [("CCC", "A", 10), ("C", "B", 1)]),
        "no-offers": _observation(key_of, []),
    }
    scans = [_scan("no-peaks", empty=True), _scan("no-offers"), _scan("short")]
    joined = _score(scans, cases, key_of, _Store({s: -len(s) for s in CHAINS}))
    assert joined.owner_ids == ("no-peaks", "short")
    required = ["short", "no-offers", "no-peaks"]
    path = tmp_path / "issued.csv"
    for omitted in required:
        with pytest.raises(ValueError, match="fallback_ids"):
            joined.write_submission(path, required, fallback_ids=set(required) - {omitted})
        assert not path.exists()
    out = joined.write_submission(path, required, fallback_ids=required)
    assert out.padded == {"short": 23, "no-offers": 25} and out.missing == ("no-offers",)
    assert out.direct_ranks == {"no-peaks": tuple(range(1, 26))}
    assert _read(out.path) == [
        ("short", ["C", "CCC", "CC", *CHAINS[3:25]]),
        ("no-offers", list(CHAINS[:25])),
        ("no-peaks", list(CHAINS[24::-1])),
    ]
