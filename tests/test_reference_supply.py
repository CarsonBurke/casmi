import polars as pl

from scripts.discovery import reference_supply_overlap as probe


def test_public_rows_require_complete_license_chain_and_matching_primary():
    key = "ABCDEFGHIJKLMN-ABCDEFGHIJ-N"
    source = "COCONUT"
    frame = pl.DataFrame(
        dict(
            inchikey=[key] * 7 + ["invalid"],
            source_db=[source] * 8,
            license_tier=["CC0", "CC BY-NC 4.0", "CC0", "CC0", "Unspecified", "CC BY 4.0", None, "CC0"],
            all_sources=[source, "COCONUT|NPAtlas", "LOTUS", "COCONUT|Unknown", source, None, source, source],
        )
    )
    got = probe.clean(frame)
    assert got.to_dicts() == [dict(key=key[:14], multiple=False), dict(key=key[:14], multiple=True)]
