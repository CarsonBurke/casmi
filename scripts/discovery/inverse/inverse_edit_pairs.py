"""Which exact legal edit contrasts occur between measured FIT structures?"""

from itertools import combinations

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from casmi import usage
from scripts.discovery import fit_projection
from scripts.discovery import inverse_edit_wide as wide
from scripts.discovery import isomer_exchange as match
from scripts.discovery.refit_model_data import digest, require

base = wide.g.donors.source


def acquisitions(bank, selected):
    panel = match.panel_spectra
    rows = fit_projection.fit_rows()
    rows = rows[np.isin(rows[:, 1], bank.owners[selected])]
    allow = panel.allowed.Allowlist()
    allow.require_pairs(*rows.T, **panel.observed_sources())
    path = panel.LIBRARY / "ce.npy"
    require(digest(path) == match.ENERGY, "foreign energies")
    table = (
        pl.scan_parquet(panel.CORPUS / "meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("scan").is_in(pl.Series(rows[:, 0]).implode()))
        .select("scan", "mol_id", "lib", "domain", "high_res", "mode", "adduct_id")
        .collect()
        .sort("scan")
    )
    require(
        np.array_equal(table.select("scan", "mol_id").to_numpy(), rows)
        and not any(table.null_count().row(0)),
        "foreign scans",
    )
    ce = np.load(path, mmap_mode="r")[rows[:, 0]]
    require(
        np.array_equal(ce, np.load(panel.CORPUS / "ce.npy", mmap_mode="r")[rows[:, 0]], equal_nan=True),
        "misaligned energies",
    )
    return match.signatures(
        np.searchsorted(bank.owners[selected], rows[:, 1]),
        len(selected),
        table.drop("scan", "mol_id").rows(),
        ce,
    )


def pairs(data, bank, truth):
    records = data["contacts"]
    order = np.argsort(truth)
    ids = np.searchsorted(truth[order], records[:, 1])
    loc = order[np.minimum(ids, len(order) - 1)]
    live = truth[loc] == records[:, 1]
    parent = np.unique(np.column_stack((records[live, 0], loc[live])), axis=0)
    ix = np.lexsort((records[:, 2], records[:, 1]))
    r = records[ix]
    ptr = np.r_[0, np.flatnonzero(np.any(r[1:, 1:3] != r[:-1, 1:3], axis=1)) + 1, len(r)]
    sibling = set()
    for first, last in zip(ptr[:-1], ptr[1:], strict=True):
        if last - first < 2:
            continue
        for a, b in combinations(r[first:last], 2):
            require(
                a[0] != b[0] and not np.array_equal(a[3:], b[3:]) and bank.group[a[0]] == bank.group[b[0]],
                "unresolved sibling contrast",
            )
            sibling.add(tuple(sorted((a[0], b[0]))))
    return parent, np.asarray(sorted(sibling), dtype=np.int64).reshape(-1, 2)


def properties(edges, selected, obs, observed):
    a, b = np.searchsorted(selected, edges).T
    common = np.array([bool(obs.protocols[i] & obs.protocols[j]) for i, j in zip(a, b, strict=True)], bool)
    exact = (obs.exact[a] >= 0) & (obs.exact[a] == obs.exact[b])
    result = {}
    for name, mask in dict(all=np.ones(len(a), bool), common=common, identical=exact).items():
        pairs = edges[mask]
        families = np.unique(observed.family[pairs], return_inverse=True)[1].reshape(-1, 2)
        n = len(np.unique(families))
        graph = coo_matrix((np.ones(len(pairs)), tuple(families.T)), shape=(n, n))
        members = np.unique(pairs)
        result[name] = dict(
            pairs=len(pairs),
            owners=len(members),
            absent=int((~observed.indexed[members]).sum()),
            components=int(connected_components(graph, directed=False, return_labels=False)),
        )
    return result


def run():
    _, public = base.source.load(base.PIN)
    _, all_rows = base.load(wide.g.donors.EDGES)
    bank, _, truth, y, _ = base.source.labels()
    require(len(np.unique(truth[truth >= 0])) == (truth >= 0).sum(), "nonunique measured drawing")
    candidates = {}
    for key, data in dict(public=public, unrestricted=all_rows).items():
        par, sib = pairs(data, bank, truth)
        candidates[key + "_parent"] = par
        candidates[key + "_sibling"] = sib
    selected = np.unique(np.concatenate(list(candidates.values())))
    obs = acquisitions(bank, selected)
    return dict(
        binding=dict(
            scope=wide.s.SCOPE,
            public=base.PIN,
            unrestricted=wide.g.donors.EDGES,
            energy=match.ENERGY,
            measurement=digest(match.__file__),
            source=digest(__file__),
        ),
        panels={k: properties(e, selected, obs, y) for k, e in candidates.items()},
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(process=usage.process(), scope=scope.report())
    wide.g.io.stamp(wide.ROOT / "pairs.json", report)
    print(report["panels"], report["process"], report["scope"])
