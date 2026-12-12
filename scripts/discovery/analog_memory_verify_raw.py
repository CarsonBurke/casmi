"""Check every model-facing raw-memory observation, pointer and padding coordinate."""

from __future__ import annotations

import numpy as np

from casmi import usage
from casmi.inverse import analog_memory as match
from scripts.discovery import analog_memory_issue, observed_bridge_issue, observed_search, rel_ions
from scripts.discovery import analog_memory_raw as raw
from scripts.discovery.refit_model_data import require


def verify(role, refs):
    x = raw.load(role)
    spec = raw.binding(role)
    graph = observed_bridge_issue.load(role, policy=raw.POLICY)
    source = observed_search.load(role, spec["search"])
    active = graph.index > 0
    require(
        x.menu == graph.menu == spec["menu"]
        and np.array_equal(x.owners, source.ids)
        and np.array_equal(x.owners, graph.owners)
        and not x.values.flags.writeable
        and not x.owners.flags.writeable
        and not x.values[~active].any()
        and np.array_equal(graph.values, source.ions.values),
        "crossed raw inputs",
    )
    with np.load(raw.ROOT / role / "inputs.npz", allow_pickle=False) as f:
        assigned = match.Neighbors(f["rows"], f["features"], f["assignments"], None)
    analog_memory_issue.validate(assigned, source.ions, refs, None, role)
    if role == "history":
        allowed, _ = raw.historical(refs.owners, source.ids)
        require(allowed[assigned.rows[assigned.rows >= 0]].all(), "historical exclusion bypass")
    require(not x.values[assigned.rows[:, 0] < 0].any(), "untraced memory")
    print(role, x.sha256, x.values.shape, int(active.sum()), "empty menus", int((~active.any(1)).sum()))


if __name__ == "__main__":
    with usage.Scope() as scope:
        library = rel_ions.load_fit()
        for name in raw.ROLES:
            verify(name, library)
    print(usage.process(), scope.report())
