import polars as pl

from scripts.specworld.evaluate_latent_flow import _panel_digest


def test_development_panel_digest_binds_string_keys_and_row_order():
    panel = pl.DataFrame({"owner": [1, 2], "key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"], "charged": [False, True]})
    assert _panel_digest(panel) == _panel_digest(pl.concat([panel.head(1), panel.tail(1)], rechunk=False))
    assert _panel_digest(panel) != _panel_digest(panel.reverse())
    updated = panel.with_columns(pl.col("key").str.replace("A", "C"))
    assert _panel_digest(panel) != _panel_digest(updated)
