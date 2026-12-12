"""Guard the narrow masked writer hook independently of the chemistry archives."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from test_v33_serve_slates import _tiny_inputs

from casmi.chem import metric_key, morgan_fingerprints
from casmi.v33 import serve_pipeline as serve
from casmi.v33.writer_union import (
    FEATURE_DTYPE,
    FIELDS,
    PROVENANCE,
    WriterOffers,
    _bag_hash,
    _features,
    _mass,
    _Proposal,
    _validate,
)

UID = "0" * 20
E = "CCO"
KEY = metric_key(E)
S = "COC"
SECOND = metric_key(S)


def _entry(s):
    return _Proposal(metric_key(s), s, "C2H6O", _mass("C2H6O"), morgan_fingerprints([s])[0].tobytes())


def _fixture():
    counts = pl.DataFrame(
        {"molecule_id": [UID, "1" * 20], "count": [1, 0]},
        schema={"molecule_id": pl.String, "count": pl.UInt16},
    )
    offers = pl.DataFrame([(UID, 1, KEY, E, "C2H6O", _mass("C2H6O"))], schema=FIELDS, orient="row")
    return counts, offers


def test_payload_closed_world(tmp_path):
    counts, offers = _fixture()
    ids = counts["molecule_id"].to_list()
    _validate(counts, offers, ids)
    for bad in (
        offers.with_columns(rank=pl.lit(2, pl.UInt16)),
        offers.with_columns(formula=pl.lit("CH4")),
        offers.with_columns(metric_key=pl.lit("X")),
        offers.with_columns(molecule_id=pl.lit("1" * 20)),
        offers.with_columns(is_c3=pl.lit(True)),
        offers.clear(),
    ):
        with pytest.raises(ValueError):
            _validate(counts, bad, ids)
    with pytest.raises(ValueError, match="roster"):
        _validate(counts, offers, ids[::-1])
    (tmp_path / "receipt.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        WriterOffers.load(tmp_path, tmp_path / "test.parquet")


def test_isolated_lookup_exactness_and_binding():
    _, offers = _fixture()
    bits = morgan_fingerprints([E])
    payload = np.array([(UID.encode(), 1, KEY.encode(), bits.view(np.uint8)[0])], dtype=FEATURE_DTYPE)
    np.testing.assert_array_equal(_features(offers, payload), bits)
    for field, value in (("key", SECOND.encode()), ("rank", 2), ("molecule_id", b"a" * 20), ("fp", 0)):
        bad = payload.copy()
        bad[field] = value
        with pytest.raises(ValueError, match="binding mismatch"):
            _features(offers, bad)


def test_strict_masked_acquisition_only(tmp_path):
    bags = _tiny_inputs()["bags"]
    bound = WriterOffers({b.molecule_id: () for b in bags}, _bag_hash(bags), {})
    capture = serve.ServeSlateCapture(digest_path=tmp_path / "digest", provenance=PROVENANCE)
    bound.bind(bags, capture, metric_key)
    for bad in (
        bags[:1],
        bags[::-1],
        [replace(bags[0], neutral_mass=0.0), bags[1]],
        [replace(bags[0], scans=(replace(bags[0].scans[0], ce_ev=(5.0,)),)), bags[1]],
    ):
        with pytest.raises(ValueError, match="acquisition"):
            bound.bind(bad, capture, metric_key)
    for name in PROVENANCE:
        changed = serve.ServeSlateCapture(
            digest_path=tmp_path / "digest", provenance={**PROVENANCE, name: "0" * 64}
        )
        with pytest.raises(ValueError, match="exact globally"):
            bound.bind(bags, changed, metric_key)
    with pytest.raises(ValueError, match="without export"):
        bound.bind(
            bags, serve.ServeSlateCapture(export_dir=tmp_path / "out", provenance=PROVENANCE), metric_key
        )


class _Scorer:
    def score_fp_u64(self, enc, fp):
        assert enc is not None
        return np.full(len(fp), 2.75)

    def encode_clean_bags(self, bags):
        return [SimpleNamespace(z_rank=np.zeros(2048)) for _ in bags]


def test_append_uses_canonical_keys_and_never_relabels_incumbents():
    writer = WriterOffers({UID: (_entry(E), _entry(S))}, b"", {})
    old = dict(smiles="OCC", metric_key="X" * 14, is_c3=0.0, pc_lit=8)
    asm = dict(cands=[dict(old)], spec2fp_enc=object(), n_c3=0)
    assert writer.append(UID, asm, metric_key, _Scorer()) == [S]
    assert asm["cands"][0] == old
    row = asm["cands"][-1]
    assert row["metric_key"] == SECOND and row["is_c3"] and row["in_writer"]
    assert row["formula"] == "C2H6O" and row["s_ret"] == 2.75
    assert "rank" not in row and "_isomer_row" not in row
    np.testing.assert_array_equal(
        serve._cand_fp_u8_for_bag([row], None), morgan_fingerprints([S]).view(np.uint8)
    )
    assert writer.append(UID, asm, metric_key, _Scorer()) == []
    assert len(asm["cands"]) == 2
    assert not serve.build_ctx_feat_24_from_cands(asm["cands"])[1, 1:].any()
    asm["cands"] = [dict(smiles=S, metric_key=KEY)]
    with pytest.raises(ValueError, match="collides"):
        writer.append(UID, asm, metric_key, _Scorer())


def test_empty_base_gets_only_scored_candidates():
    writer = WriterOffers({UID: (_entry(E),), "absent": ()}, b"", {})
    asm = dict(cands=[], n_c3=0, spec2fp_enc=None)
    assert writer.append("absent", asm, metric_key, None) == []
    with pytest.raises(ValueError, match="retrieval"):
        writer.append(UID, asm, metric_key, None)
    asm["spec2fp_enc"] = object()
    assert writer.append(UID, asm, metric_key, _Scorer()) == [E]
    assert len(asm["cands"]) == asm["n_c3"] == 1


def test_masked_writer_runs_through_joint_model_and_support(tmp_path, monkeypatch):
    args = _tiny_inputs()
    bags = args["bags"]
    writer = WriterOffers({"q1": (_entry(E),), "q2": ()}, _bag_hash(bags), {E: KEY})
    capture = serve.ServeSlateCapture(digest_path=tmp_path / "digest.json", provenance=PROVENANCE)

    def stub_library(bag, **kwargs):
        kwargs.update(reflib=None, reflib_exclude_fn=None)
        return original(bag, **kwargs)

    original = serve._assemble_v33_stage1
    monkeypatch.setattr(serve, "_assemble_v33_stage1", stub_library)
    report = serve.run_v33_serving(
        **args,
        writer_offers=writer,
        slate_capture=capture,
        output_csv=tmp_path / "predictions.csv",
        reflib=object(),
        reflib_exclude_fn=lambda *_: np.empty(0, int),
        spec2fp_scorer=_Scorer(),
    )
    support = pl.read_parquet(tmp_path / "digest.support.parquet")
    new = support.filter(pl.col("mk") == KEY)
    assert new.to_dicts() == [{"id": "q1", "source_key": KEY, "mk": KEY, "is_c3": True}]
    assert report["n_writer_added"] == report["n_c3_total"] == 1
    assert report["n_cands_total"] == len(support) == 7
    assert json.loads((tmp_path / "digest.json").read_bytes())["provenance"] == PROVENANCE
    assert (tmp_path / "predictions.csv").is_file()
