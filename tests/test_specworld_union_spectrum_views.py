import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.data import peak_features
from scripts.forward_v3.peak_features import PeakFeatureSidecar
from scripts.specworld import union_spectrum_views as views


def _roles():
    return pl.DataFrame({
        "qid": [2, 1, 3],
        "fold": [0, 0, 0],
        "group": ["g2", "g1", "g3"],
        "family": ["f2", "f1", "f3"],
    })


def _queries():
    return pl.DataFrame({"qid": [1, 3, 2], "spectra": [[2, 0], [4], [1, 3]]})


def _swaps():
    return pl.DataFrame({"qid": [3, 1, 2], "swap_qid": [None, 2, 1]})


def _physical():
    mass = np.array([10., 11., 55., 91., 101.])
    offsets = np.array([0, 2, 4, 6, 8, 10])
    mz = np.array([9.01, 10., 8.123, 9.126354835, 25., 45., 54.12, 70.612, 33., 71.])
    intensity = np.array([4., 2., 8., 17., 8., 9., 2., 10., 3., 1.])
    features = np.concatenate([peak_features(mz[a:b], intensity[a:b], m)
                               for a, b, m in zip(offsets[:-1], offsets[1:], mass, strict=True)])
    index = np.arange(len(mass))
    spectra = PackedSpectra(
        mz=mz, w=np.linspace(.1, .2, len(mz), dtype=np.float32), off=offsets, feat=None, adduct_id=index,
        lib_id=index * 10, domain_id=index * 100, ce=np.arange(10).reshape(5, 2), precursor_mz=mass,
        charge=np.array([1, -1, 1, -1, 1]), carrier_mass=np.array([1., 1., np.nan, 3., 5.]), carrier_h=index,
        kept=np.ones(len(mass), dtype=bool),
    )
    return spectra, intensity, PeakFeatureSidecar(offsets, features, {"sha256": "base sidecar"})


def test_v4_slots_preserve_reciprocity_and_original_acquisition_order():
    slots = views.pair_slots(_queries(), _swaps(), _roles())
    assert slots.rows() == [
        (1, 2, 0, 2, 1), (1, 2, 1, 0, 3), (2, 1, 0, 1, 2), (2, 1, 1, 3, 0),
    ]
    for role in ("group", "family", "fold"):
        invalid = _roles().with_columns(
            pl.when(pl.col("qid") == 2).then(pl.lit(1 if role == "fold" else ("g1" if role == "group" else "f1")))
            .otherwise(pl.col(role)).alias(role),
        )
        with pytest.raises(ValueError, match="independent"):
            views.pair_slots(_queries(), _swaps(), invalid)
    with pytest.raises(ValueError, match="equal-width"):
        views.pair_slots(_queries().with_columns(
            pl.when(pl.col("qid") == 2).then(pl.lit([1])).otherwise(pl.col("spectra")).alias("spectra"),
        ), _swaps(), _roles())
    with pytest.raises(ValueError, match="reciprocal"):
        views.pair_slots(_queries(), _swaps().with_columns(
            pl.when(pl.col("qid") == 2).then(pl.lit(None)).otherwise(pl.col("swap_qid")).alias("swap_qid"),
        ), _roles())


def test_conditioned_peaks_match_exact_native_feature_law_and_keep_metadata():
    raw, intensity, features = _physical()
    slots = views.pair_slots(_queries(), _swaps(), _roles())
    result = views.conditioned_view(raw, features, slots)
    assert result.query_spectra().rows() == [(1, [0, 1]), (2, [2, 3])]
    for i, (_, _, _, recipient, donor) in enumerate(slots.iter_rows()):
        lo, hi = raw.off[donor:donor + 2]
        a, b = result.spectra.off[i:i + 2]
        np.testing.assert_array_equal(result.spectra.mz[a:b], raw.mz[lo:hi])
        np.testing.assert_array_equal(result.spectra.w[a:b], raw.w[lo:hi])
        np.testing.assert_array_equal(result.sidecar.features[a:b],
                                      peak_features(raw.mz[lo:hi], intensity[lo:hi], raw.precursor_mz[recipient]))
        for attr in views.CONDITIONS:
            np.testing.assert_array_equal(getattr(result.spectra, attr)[i], getattr(raw, attr)[recipient])
    repeated = slots.with_columns(peak_scan=pl.lit(1, dtype=pl.Int64))
    repeated_view = views.conditioned_view(raw, features, repeated)
    assert repeated_view.slots["virtual_scan"].n_unique() == len(repeated)
    np.testing.assert_array_equal(repeated_view.spectra.mz[:2], repeated_view.spectra.mz[2:4])
    assert repeated_view.sidecar.digest != result.sidecar.digest
    assert repeated_view.sidecar.features[0, 0] != repeated_view.sidecar.features[2, 0]


def test_conditioned_view_caps_and_counts_law_are_explicit(monkeypatch):
    raw, _, features = _physical()
    slots = views.pair_slots(_queries(), _swaps(), _roles())
    monkeypatch.setattr(views, "MAX_PEAKS", 7)
    with pytest.raises(ValueError, match="peak shard cap"):
        views.conditioned_view(raw, features, slots)
    with pytest.raises(ValueError, match="offset changed"):
        views.conditioned_view(raw, features, slots.with_columns(peak_scan=pl.lit(99)))
    shared = {"slots": {"sha256": "slot order"}, "sources": {"raw": "archive"},
              "graph": {"sha256": "drawing"}, "peaks": features.digest, "vocabulary": ("[M-H]-",)}
    mono = views.count_inputs(**shared, law="monoisotopic")
    isotope = views.count_inputs(**shared, law="isotope")
    assert mono != isotope
    assert mono == {**isotope, "matching_law": "monoisotopic"}
    with pytest.raises(ValueError, match="native count law"):
        views.count_inputs(**shared, law="unbound")


def test_conditioned_view_accepts_compact_native14_offsets_for_exact_donor_peaks():
    raw, intensity, features = _physical()
    slots = views.pair_slots(_queries(), _swaps(), _roles()).head(1)
    _, _, _, recipient, donor = slots.row(0)
    omitted = raw.off[1]
    compact_offsets = np.maximum(0, raw.off - omitted)
    compact = PeakFeatureSidecar(compact_offsets, features.features[omitted:], {"sha256": "compact"})
    assert compact.off[donor] != raw.off[donor]
    result = views.conditioned_view(raw, compact, slots)
    before, after = raw.off[donor:donor + 2]
    expected = peak_features(raw.mz[before:after], intensity[before:after], raw.precursor_mz[recipient])
    np.testing.assert_array_equal(result.sidecar.features, expected)

    absent = PeakFeatureSidecar(np.r_[0, 0, 0, 2, 4, 6], features.features[after:], {"sha256": "absent"})
    with pytest.raises(ValueError, match="lengths differ"):
        views.conditioned_view(raw, absent, slots)


def test_archive_permutation_accepts_reused_unequal_donor_bags_as_raw(tmp_path, monkeypatch):
    qid = np.arange(500, dtype=np.uint32)
    scans = [[int(q) * 2] if q > 1 else [int(q) * 2, int(q) * 2 + 1] for q in qid]
    donors = np.r_[1, np.zeros(499, dtype=np.uint32)].astype(np.uint32)
    files = {
        "NP500_PERM_SHA": ("perm.parquet", pl.DataFrame({"qid": qid, "partner": donors})),
        "NP500_RIGHT_SHA": ("table/queries.parquet", pl.DataFrame({"qid": qid, "spectra": scans})),
        "NP500_WRONG_SHA": ("table_perm/queries.parquet",
                            pl.DataFrame({"qid": qid, "spectra": [scans[donor] for donor in donors]})),
    }
    for constant, (rel, data) in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        data.write_parquet(path)
        monkeypatch.setattr(views, constant, receipt.file_digest(path)["sha256"])
    wrong, binding = views.open_np500_archive(tmp_path)
    assert wrong["spectra"].head(4).to_list() == [[2, 3], [0, 1], [0, 1], [0, 1]]
    assert binding["view"] == "archive_raw_donor"
    assert "virtual_scan" not in wrong.columns


def test_both_count_requests_reopen_same_sealed_view_and_reject_law_mix(tmp_path):
    raw, _, features = _physical()
    slots = views.pair_slots(_queries(), _swaps(), _roles())
    original = views.conditioned_view(raw, features, slots)
    out = tmp_path / "count"
    sources = {"archive": {"sha256": "physical file stamps"}}
    graph = {"sha256": "row generation"}
    vocab = ("[M+H]+",)
    mono, isotope = "monoisotopic", "isotope"
    requests = views.write_count_shard(out, original, sources, graph, vocab)
    for law in (mono, isotope):
        reconstructed, spec = views.open_count_shard(out / f"{law}.json", law, sources, graph, raw, features, vocab)
        assert spec == requests[law]
        assert reconstructed.slots.equals(original.slots)
        np.testing.assert_array_equal(reconstructed.sidecar.features, original.sidecar.features)
    with pytest.raises(ValueError, match="matching law"):
        views.open_count_shard(out / f"{mono}.json", isotope, sources, graph, raw, features, vocab)
    with pytest.raises(ValueError, match="candidate geometry"):
        views.open_count_shard(out / f"{mono}.json", mono, sources, {}, raw, features, vocab)
    slots.with_columns(peak_scan=pl.lit(9)).write_parquet(out / "slots.parquet")
    with pytest.raises(ValueError, match="differs from its receipt"):
        views.open_count_shard(out / f"{mono}.json", mono, sources, graph, raw, features, vocab)


def test_paired_bank_keeps_same_fixed_candidate_keys_and_missing_wrong_views(tmp_path):
    from scripts.specworld.score_union_physics_v5 import aggregate, bounded_chunks, pair_instances

    raw, _, features = _physical()
    slots = views.pair_slots(_queries(), _swaps(), _roles())
    bank, bags = views.paired_bank(raw, features, _queries(), slots)
    assert bags.rows() == [(1, [0, 1], [2, 3]), (2, [6, 7], [4, 5]), (3, [8], [])]
    same = bank.slots.filter(pl.col("qid") == pl.col("swap_qid"))
    for i, _, _, _, original, _ in same.iter_rows():
        a, b = bank.sidecar.off[i:i + 2]
        lo, hi = features.off[original:original + 2]
        np.testing.assert_array_equal(bank.sidecar.features[a:b], features.features[lo:hi])
    metric = "A" * 14
    slate = tmp_path / "slate.parquet"
    pl.DataFrame({"qid": [1, 2, 3], "metric_key": [metric] * 3, "isomer_row": [5] * 3}).write_parquet(slate)
    bridge = pl.DataFrame({"isomer_row": [5], "metric_key": [metric], "packed_row": [1]})
    rows, = bounded_chunks(slate, bridge, bags)
    _, scan, cell, wrong = pair_instances(rows)
    values = scan.astype(np.float32) + 1
    for feature in ("forward_v4_0", "physics_v5"):
        result = aggregate(rows, values, cell, wrong, feature=feature)
        assert result.rows() == [(1, metric, 5, 3., 7.), (2, metric, 5, 15., 11.), (3, metric, 5, 9., None)]
    with pytest.raises(ValueError, match="recipient acquisition"):
        views.paired_bank(raw, features, _queries(), slots.with_columns(condition_scan=pl.lit(4)))
    with pytest.raises(ValueError, match="all signed slots"):
        views.paired_bank(raw, features, _queries(), slots.head(1))
