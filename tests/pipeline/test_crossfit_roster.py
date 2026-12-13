from __future__ import annotations

import polars as pl
import pytest

from casmi.pipeline.crossfit import OUT, roster

AUDIT = OUT / "inputs/gnps_sublib_audit.parquet"


def _synthetic(names: list[str]) -> list[bool]:
    return pl.DataFrame({"sub": names}).select(roster.synthetic(pl.col("sub")))["sub"].to_list()


def test_every_spelling_of_a_synthesis_library_is_synthetic():
    suffixes = ("", "-ALL-PARTITION-1", "-FILTERED-PARTITION-4", "-PARTITION-12", "-FILTERED", "_ROUND2_NEGATIVE", "-NEW-SPLIT-PARTITION-007")
    names = [member + suffix for member in roster.SYNTHESIS for suffix in suffixes]
    assert all(_synthetic(names))


def test_a_library_that_only_resembles_a_synthesis_library_is_not_synthetic():
    assert not any(_synthetic(["GNPS-LIBRARY", "GNPS-ALKYLAMINES", "MULTIPLEX-SYNTHESIS-LIBRARYX", "X-GNPS-ION-MOBILITY-LIBRARY", "MASSBANK", "GNPS-SYNTHESIS", "BILELIB19"]))


@pytest.mark.skipif(not AUDIT.exists() or not (OUT / "roster.parquet").exists(), reason="crossfit artefacts not built")
def test_no_sub_library_with_a_synthesis_prefix_escapes_the_built_roster():
    audit = pl.read_parquet(AUDIT)
    prefixed = pl.any_horizontal([pl.col("sub").str.starts_with(member) & (pl.col("sub").str.slice(len(member), 1).is_in(["", "-", "_"])) for member in roster.SYNTHESIS])
    expected = audit.group_by("mol_id").agg(prefixed.all().alias("expected"))
    built = roster.load().select("mol_id", "synth").unique().join(expected, on="mol_id")
    escaped = built.filter(pl.col("expected") & ~pl.col("synth"))
    assert escaped.height == 0, f"{escaped.height} molecules whose every sub-library is a synthesis library are not classed synth"
    assert built.filter(~pl.col("expected") & pl.col("synth")).height == 0


def test_natural_excludes_synthesis_molecules():
    table = pl.DataFrame({"absent": [False, False, True], "np": [True, True, False], "synth": [False, True, False], "domain": ["qtof"] * 3})
    assert roster.natural(table).to_list() == [True, False, False]
    assert roster.cell(table).to_list() == ["present|np|qtof", "present|synth|qtof", "absent|other|qtof"]


def test_select_bag_scans_stays_single_library_and_prefers_primary_adduct():
    meta = pl.DataFrame({
        "scan": list(range(10)),
        "spec_id": list(range(100, 110)),
        "mol_id": [7] * 10,
        "domain": ["orbitrap"] * 10,
        "lib": ["lib_a"] * 7 + ["lib_b"] * 3,
        "adduct": ["[M+H]+"] * 5 + ["[M-H]-"] * 2 + ["[M+H]+"] * 3,
        "neutral": [300.1] * 10,
    })
    bags = roster.select_bag_scans(meta, seed=1)
    assert bags.height == 1
    row = bags.row(0, named=True)
    assert row["source"] == "lib_a"
    assert sorted(row["libs"]) == ["lib_a", "lib_b"]
    assert set(row["all_scans"]) == set(range(7))
    assert set(row["scans"]).issubset(set(range(7)))
    if len(row["scans"]) <= 5:
        assert set(row["scans"]).issubset(set(range(5)))


def test_shared_mask_flags_cross_molecule_identical_scans_only():
    import numpy as np

    from casmi.pipeline.crossfit import pack

    mz = np.array([
        [100.0, 200.0, 300.0, 0.0],
        [100.0, 200.0, 300.0, 0.0],
        [100.0, 200.0, 300.0, 0.0],
        [110.0, 210.0, 0.0, 0.0],
        [110.0, 210.0, 0.0, 0.0],
        [120.0, 220.0, 320.0, 0.0],
        [120.0, 220.0, 320.0, 0.0],
    ], dtype=np.float32)
    inten = np.ones_like(mz, dtype=np.float16)
    count = np.array([3, 3, 3, 2, 2, 3, 3], dtype=np.int16)
    owner = np.array([1, 2, 2, 3, 4, 5, 5], dtype=np.int64)
    got = pack._shared_mask(mz, inten, count, owner)
    assert got.tolist() == [True, True, True, False, False, False, False]


def test_stage_panel_caps_weights_and_diversifies_clusters():
    import importlib.util

    import numpy as np

    from casmi.pipeline.crossfit import ROOT

    spec = importlib.util.spec_from_file_location("stage_panel", ROOT / "scripts/crossfit/stage_panel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    n = 1000
    frame = pl.DataFrame({
        "bag": np.arange(n),
        "mol_id": np.arange(n),
        "cluster": np.arange(n) % 250,
        "fold": np.where(np.arange(n) < 20, 0, 1 + (np.arange(n) % 4)),
    })
    out = mod.sample_cell_balanced(frame, 100, np.random.default_rng(0), stratum_col="fold", max_weight_ratio=4.0)
    assert out.height == 100
    w = out["design_weight"].to_numpy()
    assert abs(w.sum() - n) < 1e-6
    assert w.max() / w.min() <= 4.0 + 1e-9
    ess = float(w.sum() ** 2 / (w**2).sum())
    assert ess >= 85.0
    assert out["cluster"].n_unique() >= 75


def test_stage_panel_mirror_batch_union_and_verify():
    import importlib.util

    from casmi.pipeline.crossfit import ROOT

    spec = importlib.util.spec_from_file_location("stage_panel", ROOT / "scripts/crossfit/stage_panel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    full = pl.DataFrame({
        "bag": pl.Series([1, 2, 3], dtype=pl.UInt32),
        "batch": pl.Series([0, 8, 8], dtype=pl.Int64),
        "population": [None, mod.POP_TIMSTOF_NP_OTHER, mod.POP_TIMSTOF_NP_OTHER],
        "timstof_rows": pl.Series([[10], [11, 12], [21]], dtype=pl.List(pl.UInt32)),
        "reference_rows": pl.Series([[100], [101, 102], [201]], dtype=pl.List(pl.UInt32)),
        "query_rows": pl.Series([[10], [101], [201]], dtype=pl.List(pl.UInt32)),
        "copy_rows": pl.Series([[], [301], [302]], dtype=pl.List(pl.UInt32)),
    })
    mirror = mod.mirror_batch_union(full)
    assert mirror.height == 1
    assert mirror["batch"].to_list() == [8]
    assert mirror["remove_rows_keep_timstof"][0].to_list() == [101, 102, 201, 301, 302]
    assert mirror["remove_rows_keep_other_instruments"][0].to_list() == [11, 12, 21, 101, 201, 301, 302]
    check = mod.verify_mirror(full, mirror)
    assert check["ok"] is True
    assert check["pure_batches"] is True
