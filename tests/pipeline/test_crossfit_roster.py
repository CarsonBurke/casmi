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
