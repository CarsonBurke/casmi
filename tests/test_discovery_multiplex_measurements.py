from types import SimpleNamespace

import numpy as np
import polars as pl

from scripts.discovery import multiplex_measurements as access


def test_ambiguous_labels_transmit_veto_between_skeletons():
    group = np.array([-1, 1, 1, 3, 4, 5, 6])
    links = pl.DataFrame(dict(mol_id=[1, 3, 3, 4, 5, 6], cluster_id=[1, 1, 2, 2, 3, 3]))
    closed = access.propagate(group, np.arange(7) == 4, links)
    assert (closed < 0).tolist() == [True] * 5 + [False] * 2
    assert closed[5] == closed[6]


def test_native_spectra_require_every_alternative_and_identical_protocol():
    peak = SimpleNamespace(
        peak_off=np.arange(7) * 3,
        mz=np.array([1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2.3, 3, 1, 2, 3, 1, 2, 3.0], float),
        intensity=np.array([1.0, 2.0, 3.0] * 6, np.float32),
    )
    peak.mz[:6] += 10
    peak.mz[-6:] += 20
    rows = pl.DataFrame(
        dict(
            scan=np.arange(6, dtype=np.uint32),
            n_peaks=[3] * 6,
            authorized=[True] * 6,
            group=[1, 1, 2, 2, 3, 3],
            formula=["C3H8O"] * 6,
            metric=list("ABCDEF"),
            precursor_mz=[61.0] * 6,
            adduct_id=[1] * 6,
            isomers=[1, 1, 1, 1, 2, 2],
            isobaric=[2] * 6,
        )
    )
    events = access.events(rows, peak)
    info = access.source_events(events).sort("event")
    assert info["n"].to_list() == [2, 1, 1, 2]
    assert info["verified"].to_list() == [True, False, False, False]
    assert not access.source_events(events.with_columns(authorized=pl.col("scan") != 1))["verified"].any()
    assert not access.source_events(events.with_columns(adduct_id=pl.col("scan") == 1))["verified"].any()
