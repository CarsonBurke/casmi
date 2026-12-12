"""Independent dictionary-based readback. Exact registered spellings only."""

import hashlib

import polars as pl

from casmi.chem import MetricKeys
from casmi.usage import Scope, process
from scripts.discovery.system_reach import references, require

BEFORE_EXACT = 57_800_901
AFTER_EXACT = 57_803_583
ADDITION = "929a8337206f055df7b1724046884070e6bdc78450e01c58008e0dbaed1210f9"


def verify():
    target, ranked, top = references()
    exposed = target.filter(~pl.col("direct") | pl.col("prefix"))
    expected = dict(exposed.select("molecule_id", "truth_key").iter_rows())
    paid = set(exposed.filter("prefix")["molecule_id"])
    rows = ranked.filter(
        pl.col("molecule_id").is_in(exposed["molecule_id"].implode())
        & (~pl.col("molecule_id").is_in(list(paid)) | (pl.col("rank") <= 25))
    )
    names = rows["smiles"].unique()
    store = MetricKeys()
    supplied = store.found(names).filter(pl.col("row").is_between(BEFORE_EXACT, AFTER_EXACT - 1))
    require(
        len(supplied) == supplied["row"].n_unique() == 2682
        and hashlib.sha256("\n".join(supplied["smiles"].sort()).encode()).hexdigest() == ADDITION,
        "unbound new key rows",
    )
    lookup = dict(store.held(names).iter_rows())
    historical = dict(top.drop_nulls("smiles").iter_rows())
    require(len(lookup) == len(names) and all(len(key) == 14 for key in lookup.values()), "missing key")
    by_owner = dict.fromkeys(expected, 0)
    successes = set()
    for owner, rank, name in rows.select("molecule_id", "rank", "smiles").iter_rows():
        by_owner[owner] += 1
        code = lookup[name]
        if rank <= 25:
            require(code == historical[name].encode("ascii"), "promoted slot changed")
        if code == expected[owner].encode("ascii"):
            successes.add(owner)
    require(all(by_owner.values()) and successes == paid and len(paid) == 27, "byte read disagrees")
    for retained, offered, count in [(True, True, 595), (False, True, 1729), (False, False, 1901)]:
        selection = exposed.filter(
            ~pl.col("direct") & (pl.col("retained") == retained) & (pl.col("offered") == offered)
        )
        require(sum(by_owner[k] for k in selection["molecule_id"]) == count, "wrong denominator")
    return len(successes), len(by_owner) - len(paid), sum(v for k, v in by_owner.items() if k not in paid)


if __name__ == "__main__":
    with Scope() as scope:
        result = verify()
    print(result, process(), scope.report())
