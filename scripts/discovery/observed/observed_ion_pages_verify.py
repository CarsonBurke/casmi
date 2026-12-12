"""Check occurrence conservation, selected rows, cross-page links and prescore cost."""

import numpy as np

from casmi import usage
from scripts.discovery import observed_ion_pages as pages
from scripts.discovery import observed_ion_pages_profile as profile
from scripts.discovery.refit_model_data import require


def links(x):
    peer = x.links()
    addr = np.vstack((x.base_occurrences, x.occurrences))
    partner = np.vstack((x.base_partner, x.partner))
    active = peer >= 0
    require(np.array_equal(addr.ravel()[peer[active]], partner[active]), "wrong directional counterpart")
    return int(active.sum())


def verify(role):
    v, two, source, axis = profile.open_pages(role)
    x = pages.load(role, v, two)
    count = links(x)
    require(
        count == int(np.count_nonzero(x.base_partner >= 0) + np.count_nonzero(x.partner >= 0)),
        "missing full link",
    )
    require(
        np.array_equal(x.origin, axis.origin) and np.array_equal(x.bridge.index, axis.index), "changed groups"
    )
    print(role, "full", count, x.cost.sum(0).tolist(), flush=True)
    for kwargs in (
        dict(max_pages=1),
        dict(max_pages=1, require_flags=pages.tail.REPEAT),
        dict(rows=np.linspace(0, len(x.origin) - 1, 28, dtype=np.int32), require_flags=pages.tail.MULTI),
    ):
        selected = x.select(**kwargs)
        require(np.all(selected.bridge.values[:, 0, 9] > 0), "lost scan count")
        print(
            role, "subset", len(selected.origin), links(selected), selected.cost.sum(0).tolist(), flush=True
        )
        if "rows" not in kwargs:
            continue
        # Re-run physical matching on compacted, re-numbered tuples.
        row = np.arange(len(selected.origin), dtype=np.int32)
        raw = pages.tail.decode(
            profile.observations.raw(role)[0], source, selected.occurrences, v.owner[selected.origin]
        )
        sub = pages.Plan(
            raw,
            selected.occurrences,
            selected.origin,
            row,
            selected.ordinal,
            selected.bridge.index,
            selected.channel,
        )
        a, b = pages.events(v, two, sub, slice(None))
        for new, old in (
            (a, (selected.bridge.hit_off, selected.bridge.hits, selected.isotope)),
            (b, (selected.two.off, selected.two.hits, selected.two.isotope)),
        ):
            require(
                all(np.array_equal(u, w) for u, w in zip(new, old, strict=True)), "changed event assignments"
            )


if __name__ == "__main__":
    with usage.Scope() as scope:
        for role in profile.observations.RAW:
            verify(role)
    print(usage.process(), scope.report(), flush=True)
