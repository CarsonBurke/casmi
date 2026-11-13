"""Fresh policies share physical evidence, never implicit IK representatives."""

from argparse import Namespace

import polars as pl
import pytest

from casmi.studies.chimera_fresh_scores import (
    PHYSICAL,
    attach_physical,
    core_digest,
    covered,
    exact_cache,
    immutable_namespace,
    physical_union,
    representation_groups,
    require_unpublished,
)


def rows(smiles, keys=None):
    return pl.DataFrame({
        "qid": [0] * len(smiles), "ik14": keys or [f"I{i:013d}" for i in range(len(smiles))],
        "smiles": smiles, "formula": ["C3H6O"] * len(smiles),
        "mono": [58.041864812] * len(smiles), "query_mass": [58.041864812] * len(smiles),
    }).cast({"qid": pl.UInt32})


def test_union_preserves_non_subset_and_different_representations_of_shared_ik():
    m0 = rows(["CC(C)=O", "CCC=O"], ["shared", "m0_only"])
    m01 = rows(["CC(O)=C", "COC=C"], ["shared", "m01_only"])
    union = physical_union({"m0_299": m0, "m01_299": m01})
    assert union.height == 4
    assert union.filter(pl.col("ik14") == "shared")["smiles"].to_list() == ["CC(C)=O", "CC(O)=C"]


def test_same_physical_key_with_conflicting_mass_fails_instead_of_coalescing():
    m0 = rows(["CCC=O"])
    with pytest.raises(ValueError, match="duplicate physical"):
        physical_union({"m0_299": m0, "m01_299": m0.with_columns(mono=pl.col("mono") + .001)})


def test_cache_requires_entire_core_and_preserves_genuine_nulls():
    requested = rows(["CC(C)=O", "CC(O)=C", "CCC=O", "COC=C"])
    prior = requested.with_columns(score=pl.Series([1., 2., None, 4.]))
    prior = prior.with_columns(
        pl.when(pl.col("ik14") == "I0000000000001").then(pl.lit("CC(C)=O"))
        .otherwise(pl.col("smiles")).alias("smiles"),
        pl.when(pl.col("ik14") == "I0000000000003").then(pl.col("mono") + .001)
        .otherwise(pl.col("mono")).alias("mono"),
    )
    cache, missing = exact_cache(requested, prior, ["score"])
    assert cache["score"].to_list() == [1., None]
    assert missing["ik14"].to_list() == ["I0000000000001", "I0000000000003"]


def test_raw_row_binding_preserves_duplicate_ik_without_fake_identity():
    inputs = rows(["CC(C)=O", "CC(O)=C"], ["same", "same"])
    raw = inputs.select("qid", "ik14").with_columns(score=pl.Series([2., 9.]))
    actual = attach_physical(inputs, raw, ["score"])
    assert actual["smiles"].to_list() == inputs["smiles"].to_list()
    assert actual["score"].to_list() == [2., 9.]
    with pytest.raises(ValueError, match="row keys/order"):
        attach_physical(inputs, raw.head(1), ["score"])


def test_coverage_rejects_missing_extra_and_duplicate_physical_scores():
    inputs = rows(["CC(C)=O", "CCC=O"])
    scores = inputs.select(PHYSICAL).with_columns(score=pl.Series([2., 9.]))
    assert covered(inputs, [scores.head(1), scores.tail(1)], ["score"]).height == 2
    with pytest.raises(ValueError, match="cover exactly"):
        covered(inputs, [scores.head(1)], ["score"])
    with pytest.raises(ValueError, match="duplicate physical"):
        covered(inputs, [scores, scores.head(1)], ["score"])


def test_env_calls_do_not_choose_m0_representation_from_m01():
    inputs = rows(["CC(C)=O", "CC(O)=C", "CCC=O"], ["same", "same", "other"])
    groups = representation_groups(inputs)
    assert len(groups) == 2
    assert sum(t.height for t in groups) == inputs.height
    assert all(t.select("ik14", "smiles").unique()["ik14"].n_unique() ==
               t.select("ik14", "smiles").unique().height for t in groups)
    assert pl.concat(groups).select(PHYSICAL).sort(PHYSICAL).equals(inputs.select(PHYSICAL).sort(PHYSICAL))


def test_core_hash_is_order_independent_but_representation_sensitive():
    inputs = rows(["CC(C)=O", "CCC=O"])
    assert core_digest(inputs) == core_digest(inputs.reverse())
    assert core_digest(inputs) != core_digest(inputs.with_columns(smiles=pl.lit("CC(O)=C")))


def test_outputs_cannot_overwrite_source_or_historical_namespace(tmp_path):
    source = tmp_path / "c3"
    good = Namespace(source=source, out=tmp_path / "scores/union", stage2=tmp_path / "stage2")
    immutable_namespace(good)
    with pytest.raises(ValueError, match="generator input"):
        immutable_namespace(Namespace(source=source, out=source / "m0_299", stage2=good.stage2))
    with pytest.raises(ValueError, match="separate"):
        immutable_namespace(Namespace(source=source, out=good.out, stage2=good.out / "policy"))
    with pytest.raises(ValueError, match="generator input"):
        immutable_namespace(Namespace(source=source, out=tmp_path, stage2=good.stage2))


def test_new_union_namespace_cannot_overwrite_completed_policy(tmp_path):
    policy = tmp_path / "stage2/m0_299"
    policy.mkdir(parents=True)
    (policy / "evidence.json").write_text('{}')
    with pytest.raises(ValueError, match="completed policy"):
        require_unpublished(Namespace(stage2=tmp_path / "stage2"))
