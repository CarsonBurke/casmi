from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from scripts.bench.series_confirmation import ARMS, group_links, membership, outer_folds, reserve


def test_membership_maps_native_ordinals_through_molecule_id(tmp_path: Path):
    bench = tmp_path / "bench"
    parents = {}
    weights = []
    for i, arm in enumerate(ARMS):
        home = bench / arm
        split = home / "v1"
        blind = home / "input-v1"
        split.mkdir(parents=True)
        (blind / "input").mkdir(parents=True)
        ids = [f"{arm}-a", f"{arm}-b"]
        keys = [f"{arm}-a-key", f"{arm}-b-key"]
        queries = pl.DataFrame({"qid": [0, 1], "mol_id": [2 * i, 2 * i + 1], "key": keys,
                                "formula": ["C2H4O", "C3H6O"], "scaffold": ["a", "b"]})
        queries.write_parquet(split / "queries.parquet")
        receipt.write(split / "manifest.json", {"outputs": {"queries.parquet": receipt.file_digest(split / "queries.parquet")}})
        bound = receipt.file_digest(split / "manifest.json")
        parents[arm] = bound
        queries.select("qid", "key", "formula").with_columns(molecule_id=pl.Series(ids)).write_parquet(blind / "answers.parquet")
        pl.DataFrame({"molecule_id": ids[::-1]}).write_parquet(blind / "input/queries.parquet")
        receipt.write(blind / "manifest.json", {"split": bound, "outputs": {str(p.relative_to(blind)): receipt.file_digest(p)
                      for p in (blind / "answers.parquet", blind / "input/queries.parquet")}})
        weights.append(queries.select("qid", "key", "mol_id").with_columns(panel=pl.lit(arm)))
    weighted = bench / "series-guard/weights-v3/per-query.parquet"
    weighted.parent.mkdir(parents=True)
    pl.concat(weights).write_parquet(weighted)
    found = membership(tmp_path, {"panels": parents}, {"outputs": {weighted.name: receipt.file_digest(weighted)}}, {})
    assert found.select("arm", "panel_qid", "native_qid").rows() == [(arm, x, 1 - x) for arm in ARMS for x in range(2)]


def test_whole_family_reservation_and_dev_folds():
    n = 480
    arm = np.repeat(ARMS, n)
    families = np.arange(2 * n)
    families[-1] = 2  # a single family ties the two arms together
    q = pl.DataFrame({"arm": arm, "cluster": families, "domain": ["timstof"] * (2 * n),
                      "np_db": np.arange(2 * n) % 2 == 0})
    pilot = pl.Series([2, 3, n])
    held = reserve(q, pilot, "fixture randomness")
    assert len(held) == 900 and held.isdisjoint(pilot.to_list())
    assert held == reserve(q.reverse(), pilot, "fixture randomness")
    assert sorted(q.filter(pl.col("cluster").is_in(held)).group_by("arm").agg(pl.n_unique("cluster"))["cluster"]) == [450, 450]
    dev = q.filter(~pl.col("cluster").is_in(held))
    roles = dev.with_columns(outer_folds(dev))
    assert roles.group_by("cluster").agg(pl.n_unique("outer_fold"))["outer_fold"].max() == 1
    assert roles["outer_fold"].unique().sort().to_list() == list(range(5))
    assert group_links(pl.DataFrame({"component": ["a", "b", "a", "a"], "node": [6, 2, 1, 1]}),
                       "component", "node").tolist() == [[1, 6]]
