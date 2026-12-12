"""Census, never a draw. Estimate chemistry support left after training and exposure exclusions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from casmi import usage
from scripts.discovery import panel_inner_folds, panel_spectra
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as issuer
from scripts.discovery import prospective_frame as frame
from scripts.discovery import prospective_judge as judge
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_prospective_capacity_20261212")
HISTORICAL = Path("data/tmp/historical_exposure_20261211/ledger.parquet")
HISTORICAL_SHA = "06e12c1992355c9eef0780d87e976a42fa0fc50c10fd335e7c6a35e650a2641e"
LIBRARY_META = panel_spectra.LIBRARY / "meta.parquet"
OUT = ROOT / "capacity.json"
PROJECTION = ROOT / "eligible.npz"


def matching(left, right):
    """Maximum number of distinct pairs sharing neither endpoint, no assignment disclosed."""
    require(left.ndim == 1 and left.shape == right.shape, "wrong incidence")
    if not len(left):
        return 0
    a, ai = np.unique(left, return_inverse=True)
    b, bi = np.unique(right, return_inverse=True)
    incidence = csr_matrix((np.ones(len(left), bool), (ai, bi)), shape=(len(a), len(b)))
    return int((maximum_bipartite_matching(incidence, perm_type="column") >= 0).sum())


def history(owners):
    require(sha(HISTORICAL) == HISTORICAL_SHA, "changed supervised roster")
    old = pl.read_parquet(HISTORICAL, columns=["truth_key", "key", "truth_ik14"])
    aliases = set(old["truth_key"]) | set(old["key"]) | set(old["truth_ik14"])
    aliases.discard(None)
    require(len(old) == 845 and all(len(k) == 14 for k in aliases), "unknown historic key")
    return (
        owners.select(
            (
                pl.col("key").is_in(aliases)
                | pl.col("train_ik14s").list.eval(pl.element().is_in(aliases)).list.any().fill_null(False)
            ).alias("hit")
        )
        .to_series()
        .to_numpy()
    )


def references(parent, source):
    """Different library identifier is an upper bound before mirror and carrier checks."""
    require(sha(LIBRARY_META) == panel_spectra.LIBRARY_META, "wrong open source")
    pools = (
        pl.scan_parquet(LIBRARY_META)
        .filter(pl.col("mol_id").is_in(pl.Series(np.unique(parent)).implode()))
        .select("mol_id", "lib", "high_res", "adduct_id")
        .collect()
        .group_by("mol_id", "lib")
        .agg(any_supported=((pl.col("adduct_id") >= 0) & pl.col("high_res")).any())
    )
    rows = pl.DataFrame({"mol_id": parent, "source": np.array(custody.NAMES)[source]}).with_row_index("i")
    matched = rows.join(pools, on="mol_id", how="inner").filter(pl.col("lib") != pl.col("source"))
    high = matched.filter(pl.col("any_supported"))
    extra = np.zeros(len(parent), bool)
    extra[matched["i"].to_numpy()] = True
    supported = np.zeros(len(parent), bool)
    supported[high["i"].to_numpy()] = True
    known = np.zeros(len(parent), bool)
    known[high.filter(pl.col("lib").is_in(custody.NAMES))["i"].to_numpy()] = True
    return dict(any_extra=extra, supported_extra=supported, same_release_extra=known)


def capture():
    rows, origin = custody.frame()
    source = issuer.roles()
    first = source["acquisition_index"]
    code = source["owner"].astype(np.int64) * len(custody.NAMES) + origin[first]
    encoded, mapping, count = np.unique(code, return_inverse=True, return_counts=True)
    parent = (encoded // len(custody.NAMES)).astype(np.uint32)
    index = (encoded % len(custody.NAMES)).astype(np.uint8)
    label = source["family"][parent]
    require((label >= 0).all() and source["eligible"][parent].all(), "bad physical projection")
    aliases = pl.read_parquet(custody.STRUCTURES, columns=["mol_id", "key", "train_ik14s", "formula"]).sort(
        "mol_id"
    )
    require(
        sha(custody.STRUCTURES) == custody.PINS[custody.STRUCTURES]
        and np.array_equal(aliases["mol_id"].to_numpy(), np.arange(custody.N))
        and not aliases["formula"].null_count(),
        "wrong formula axis",
    )
    a = panel_inner_folds.Allocation()
    issued, _ = judge.private(judge.PIN)
    known = history(aliases)
    blocked = source["historical_family"]
    touched = np.isin(source["family"], source["family"][known])
    old_owners = issued["mol_id"].to_numpy()
    require(int(touched[old_owners].sum()) == 63, "changed historical closure")
    previous = np.isin(source["family"], issued["family"].to_numpy())
    old_formula = aliases["formula"].cast(pl.Categorical).to_physical().to_numpy()
    active = previous | touched | blocked
    active[a.owners] = True
    # Values are local equality codes. They cannot be used as database indices.
    _, formula = np.unique(old_formula, return_inverse=True)
    observed = pl.read_parquet(frame.RAW, columns=["adduct"])[rows[first]]
    vocab = frame.VOCAB.read_text().splitlines()
    require(sha(frame.VOCAB) == panel_spectra.ADDUCTS_SHA, "changed vocabulary")
    valid = observed["adduct"].is_in(vocab).to_numpy()
    supported = np.bincount(mapping[valid], minlength=len(parent))
    print("Profile", len(parent), len(first), int(valid.sum()), usage.process(), flush=True)
    return dict(
        parent=parent,
        source=index,
        family=label,
        n_scans=count.astype(np.int32),
        supported=supported.astype(np.int32),
        formula=formula[parent].astype(np.int32),
        np_score=source["np_score"][parent],
        previous=previous[parent],
        historical=touched[parent],
        training_exclusion=blocked[parent],
        novel_fit=~np.isin(formula[parent], formula[a.owners[a.fold != 0]]),
        novel_train=~np.isin(formula[parent], formula[a.owners]),
        novel_exposed=~np.isin(formula[parent], formula[active]),
        **references(parent, index),
    )


def describe(data, membership):
    indices = np.flatnonzero(membership)
    family = data["family"][indices]
    formula = data["formula"][indices]
    counts = data["n_scans"][indices]
    observed = data["supported"][indices]
    notes = dict(
        bags=len(indices),
        owners=len(np.unique(data["parent"][indices])),
        raw_scans=int(counts.sum()),
        supported_scans=int(observed.sum()),
        families=len(np.unique(family)),
        formulas=len(np.unique(formula)),
        independent=matching(family, formula),
    )
    if len(counts):
        notes["scans"] = dict(
            median=float(np.median(counts)),
            mean=float(np.mean(counts)),
            max=int(counts.max()),
            median_supported=float(np.median(observed)),
            mean_supported=float(np.mean(observed)),
            beyond_16=int((counts > 16).sum()),
            beyond_16_supported=int((observed > 16).sum()),
            unsupported_only=int((observed == 0).sum()),
        )
    for column in (
        "novel_fit",
        "novel_train",
        "novel_exposed",
        "any_extra",
        "supported_extra",
        "same_release_extra",
    ):
        selected = data[column][indices]
        notes[column] = dict(
            families=len(np.unique(family[selected])),
            independent=matching(family[selected], formula[selected]),
            supported_families=len(np.unique(family[selected & (observed > 0)])),
        )
    notes["families_multiple_supported"] = len(np.unique(family[observed >= 2]))
    return notes


def scopes(data):
    yield "any_source", np.ones(len(data["parent"]), bool)
    for i, name in enumerate(custody.NAMES):
        yield name, data["source"] == i


def remaining(data):
    return ~(data["previous"] | data["historical"] | data["training_exclusion"])


def summary(data):
    output = {}
    for label, ix in scopes(data):
        left = ix & remaining(data)
        output[label] = dict(
            eligible=describe(data, ix),
            unissued=describe(data, ix & ~data["previous"]),
            outside_v13=describe(data, ix & ~(data["previous"] | data["historical"])),
            remaining=describe(data, left),
            np_like=describe(data, left & (data["np_score"] > 0)),
            np_high=describe(data, left & (data["np_score"] >= 1)),
        )
    return output


def run(scope):
    ROOT.mkdir(parents=True, exist_ok=True)
    require(not PROJECTION.exists() and not OUT.exists(), "capacity exists")
    data = capture()
    report = summary(data)
    np.savez(PROJECTION, **data)
    receipt = dict(
        schema="casmi.raw.capacity.v1",
        source=issuer.ROLES,
        parent=judge.PROOF,
        history=HISTORICAL_SHA,
        library=panel_spectra.LIBRARY_META,
        producer=sha(__file__),
        summary=report,
        projection=sha(PROJECTION),
        process=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    OUT.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print("Capacity", sha(OUT))
    for name, cells in report.items():
        print(
            name,
            [
                (
                    k,
                    x["families"],
                    x["independent"],
                    x["novel_exposed"]["independent"],
                    x["supported_extra"]["families"],
                )
                for k, x in cells.items()
            ],
        )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(usage.process(), scope.report())
