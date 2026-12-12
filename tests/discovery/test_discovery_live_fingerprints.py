"""Private scratch, invented retrieval tables and generated SMILES only."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest
import test_discovery_live_search as fixtures
from rdkit import Chem

from casmi.chem import _morgan_chunk
from casmi.v32 import retrieval
from scripts.discovery import live_fingerprints as fp
from scripts.discovery.live_search import V32Search

native = fixtures.native
prepared = fixtures.prepared


def table(*names):
    n = len(names)
    return retrieval.WholeDBRetriever(
        group_mass=np.ones(1),
        group_off=np.array([0, n]),
        group_formula=np.zeros((1, 16), dtype=np.uint8),
        smiles_off=np.cumsum([0, *map(len, names)]),
        smiles_heap=np.frombuffer("".join(names).encode(), dtype=np.uint8),
        ik14=np.zeros(n, dtype="S14"),
        flags=np.zeros(n, dtype=np.uint8),
        fp_u64=np.arange(1, n * 32 + 1, dtype=np.uint64).reshape(n, 32),
    )


def test_compact_isomer_coordinates_and_reuse_across_packets(tmp_path, monkeypatch):
    original = table("removed", "first", "deleted", "last")
    db = original.without_rows([0, 2])
    monkeypatch.setattr(fp, "pack_fp2048", lambda _: pytest.fail("indexed fingerprint recomputed"))
    batch = [
        {"smiles": "first"},
        {"smiles": "last", "_isomer_row": np.int64(1), "is_alt_precursor_hyp": 1},
        {"smiles": "first", "_isomer_row": 0},
    ]
    expected = {"first": original.fp_u64[1].tobytes(), "last": original.fp_u64[3].tobytes()}
    with fp.LiveFingerprints(tmp_path) as provider:
        assert provider.for_candidates([], retriever=db) == {}
        assert provider.for_candidates(batch, retriever=db) == expected
        assert provider.for_candidates([{"smiles": "last"}, batch[0]], retriever=db) == expected
        assert not provider._rows
        with pytest.raises(ValueError, match="Changed"):
            provider.for_candidates(batch, retriever=original)
    with pytest.raises(RuntimeError, match="context"):
        provider.for_candidates(batch, retriever=db)
    assert not list(tmp_path.iterdir())


def test_batch_scratch_hits_before_and_after_commit(tmp_path, monkeypatch):
    db = table("indexed")
    expected = _morgan_chunk(["CCO", "OCC", "CNC", "C#N"])
    real = Chem.MolFromSmiles
    calls = []

    def parse(s):
        calls.append(s)
        return real(s)

    # Isolate the shared serving memo and count only actual parser calls.
    memo = lru_cache(maxsize=8)(retrieval.drawing_morgan.__wrapped__)
    monkeypatch.setattr(retrieval, "drawing_morgan", memo)
    monkeypatch.setattr(Chem, "MolFromSmiles", parse)
    monkeypatch.setattr(fp.LiveFingerprints, "_COMMIT", 3)
    cands = [{"smiles": s} for s in ("CCO", "OCC", "CNC", "C#N")]
    indexed = {"smiles": "indexed", "_isomer_row": 0}
    with fp.LiveFingerprints(tmp_path) as provider:
        # A prior C3 generator already fingerprinted CCO.
        memo("CCO")
        first = provider.for_candidates([indexed, cands[0], cands[0], cands[1]], retriever=db)
        assert first["indexed"] == db.fp_u64[0].tobytes()
        assert first["CCO"] == first["OCC"] == expected[0].tobytes()
        memo.cache_clear()
        provider.for_candidates([cands[2], cands[1]], retriever=db)
        assert provider._writer.n == 3
        memo.cache_clear()
        again = provider.for_candidates(cands[::-1], retriever=db)
        assert calls == ["CCO", "OCC", "CNC", "C#N"]
        assert again == {c["smiles"]: row.tobytes() for c, row in zip(cands, expected, strict=True)}
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bad", [-1, 1, 0.0, True, None])
def test_invalid_ordinal_never_takes_parser_path(tmp_path, bad, monkeypatch):
    monkeypatch.setattr(fp, "pack_fp2048", lambda _: pytest.fail("invalid index routed to parser"))
    with fp.LiveFingerprints(tmp_path) as provider, pytest.raises(ValueError, match="ordinal"):
        provider.for_candidates([dict(smiles="x", _isomer_row=bad)], retriever=table("x"))


def test_reject_swapped_duplicate_and_empty_bindings(tmp_path):
    db = table("A", "A", "B")
    first = dict(smiles="A", _isomer_row=0)
    with fp.LiveFingerprints(tmp_path) as provider:
        with pytest.raises(ValueError, match="literal"):
            provider.for_candidates([dict(first, smiles="B")], retriever=db)
        with pytest.raises(ValueError, match="Conflicting"):
            provider.for_candidates([first, dict(first, _isomer_row=1)], retriever=db)
        db.fp_u64[0] = 0
        with pytest.raises(ValueError, match="malformed"):
            provider.for_candidates([first], retriever=db)
        db.fp_u64 = None
        with pytest.raises(ValueError, match="misaligned"):
            provider.for_candidates([first], retriever=db)


def test_actual_v32_finalizer_gets_exact_bits_before_primary_filter(native, prepared, monkeypatch, tmp_path):
    _, pipeline = native
    payload, fps, keys, _, bag = prepared
    keys[1] = "D" * 14
    db = table(*fps)
    db.fp_u64 = np.frombuffer(b"".join(fps.values()), np.uint64).reshape(4, 32)
    cands = payload["assembled"]["cands"]
    for i, c in enumerate(cands):
        c.update(_isomer_row=i, metric_key=keys[i])

    def forward(**kw):
        kw["per_peak_out"][0] = payload["packed_per_peak"]
        return {0: payload["ll_fwd"]}, set(), [], 0.0, len(cands), 0, 0

    monkeypatch.setattr(db, "retrieve", lambda *a, **k: [dict(c) for c in cands])
    monkeypatch.setattr(fp, "pack_fp2048", lambda _: pytest.fail("indexed fingerprint recomputed"))
    monkeypatch.setattr(pipeline, "_score_smiles_chunk_with_bisection", forward)
    z = payload["assembled"]["spec2fp_enc"]
    expected = V32Search(lambda *args: (payload, fps))(bag, None, z)
    with fp.LiveFingerprints(tmp_path) as provider:
        search = V32Search.from_serving(
            provider,
            key_of=payload["mk_fn"],
            v32_params=payload["v32_params"],
            evidence_ensemble=payload["evidence_ensemble"],
            forward_model=object(),
            device="cpu",
            workers=1,
            retriever=db,
            curated=SimpleNamespace(missing_masses=np.zeros(0)),
            enable_move_regioisomers=False,
            enable_beam2step=False,
            enable_guided=False,
            use_c3_analog_delta_m=False,
            pin_ppm_cal=True,
        )
        assert search(bag, None, z) == expected
        assert not provider._rows
