"""Compare the mounted deployment-only graph path to the signed, cached physical projection."""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import observed_bridge as portable
from scripts.discovery import observed_bridge_issue as signed
from scripts.discovery.refit_model_data import require


def compare(source, got):
    take = np.searchsorted(source.sid, got.sid)
    require(
        np.array_equal(got.sid, source.sid[take]) and np.array_equal(take[got.index], source.index),
        "physical menu mismatch",
    )
    for name in ("whole", "sites"):
        require(
            np.array_equal(getattr(got, name), getattr(source, name)[take]), f"different {name} identities"
        )
    lengths = np.diff(got.cut_off)
    require(np.array_equal(lengths, np.diff(source.cut_off)[take]), "incomplete theoretical support")
    rows = np.arange(len(got.cuts)) + np.repeat(source.cut_off[take] - got.cut_off[:-1], lengths)
    require(
        np.array_equal(got.cuts, source.cuts[rows]) and np.array_equal(got.mask, source.mask[rows]),
        "direct bridge identity differs",
    )
    require(
        np.array_equal(got.hit_off, source.hit_off)
        and np.array_equal(got.hits, source.hits)
        and np.array_equal(got.values, source.values),
        "measured event mismatch",
    )


def verify(role):
    source = signed.load(role)
    for policy in ("conditional", "native"):
        check = signed.load(role, policy)
        require(
            np.array_equal(check.sid, source.sid) and check.sha256 == source.sha256,
            "different joined raw search",
        )
        del check
    t = perf_counter()
    got = portable.build(signed.GRAPH, source.sid[source.index], signed.GRAPH_PIN, source.values)
    duration = perf_counter() - t
    compare(source, got)
    print("matched", role, source.sha256, len(got.sid), len(got.cuts), len(got.hits), duration)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=signed.ROLES)
    with usage.Scope() as scope:
        verify(p.parse_args().role)
    print(usage.process(), scope.report())
