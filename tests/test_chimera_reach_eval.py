import copy

import polars as pl
import pytest

from casmi.chem import metric_key
from casmi.studies.chimera_reach import MECHANISMS, readout
from casmi.studies.chimera_reach_eval import admitted_keys, collapse, frame, label_reach


def row(ik, smiles, ranks):
    return {"scope": "v12_absent_pub_C3", "qid": 0, "ik14": ik, "smiles": smiles,
            "metric_key": None, **dict(zip(MECHANISMS, ranks, strict=True))}


def test_all_k_admissions_are_nested_within_top20_union():
    rows = [row(f"{i:04}", "C", (i % 20 + 1, (i * 7) % 20 + 1, None if i % 3 else i % 20 + 1))
            for i in range(1200)]
    union = admitted_keys(rows)
    assert len(union) <= 4 * 299
    for k in (5, 10, 20):
        for mechanism in (*MECHANISMS, "any"):
            ranks = [(min([r[m] for m in MECHANISMS if r[m] is not None])
                      if mechanism == "any" else r[mechanism], r["ik14"]) for r in rows]
            expected = {ik for _, ik in sorted((rank, ik) for rank, ik in ranks
                                               if rank is not None and rank <= k)[:299]}
            assert expected <= union


def test_prefilter_preserves_every_raw_and_bounded_metric_reach():
    truth_smiles = "CC(C)=O"
    truth_key = metric_key(truth_smiles)
    rows = [row(f"A{i:03}", "C=CCO", (1, 1, 1)) for i in range(303)]
    # A true tautomer outside the admission budget still requires a key for raw
    # metric reach; its standard identity differs from the truth's representation.
    rows.append(row("ZZZ", "C=C(C)O", (1, 1, 1)))
    full = copy.deepcopy(rows)
    for r in full:
        r["metric_key"] = metric_key(r["smiles"])
    optimized, diagnostic = label_reach(copy.deepcopy(rows), truth_smiles, "C3H6O", truth_key)
    assert diagnostic["keys_computed"] == 300
    assert diagnostic["keys_uncomputed"] == 4
    assert diagnostic["metric_key_failures"] == 0
    assert optimized[-1]["metric_key"] == truth_key
    truths = pl.DataFrame({"scope": ["v12_absent_pub_C3"], "qid": [0], "pool": ["pub"],
                           "truth_ik14": ["DIFFERENT"], "truth_key": [truth_key]})
    assert readout(frame(optimized), truths) == readout(frame(full), truths)


def test_truth_changes_never_change_admission_or_structure_rows():
    rows = [row("A", "CC(C)=O", (1, None, 4)), row("B", "C=CCO", (2, 1, None))]
    selected = admitted_keys(rows, budget=1)
    left, _ = label_reach(copy.deepcopy(rows), "CC(C)=O", "C3H6O", metric_key("CC(C)=O"))
    right, _ = label_reach(copy.deepcopy(rows), "C=CCO", "C3H6O", metric_key("C=CCO"))
    assert [(r["ik14"], r["smiles"], *[r[m] for m in MECHANISMS]) for r in left] == [
        (r["ik14"], r["smiles"], *[r[m] for m in MECHANISMS]) for r in right]
    assert admitted_keys(left, budget=1) == admitted_keys(right, budget=1) == selected


def test_identity_collapse_keeps_first_structure_and_minimum_per_route():
    first = row("A", "CC(C)=O", (3, None, 2))
    later = row("A", "C=C(C)O", (1, 6, None))
    actual = collapse([first, later])
    assert actual[0]["smiles"] == first["smiles"]
    assert [actual[0][m] for m in MECHANISMS] == [1, 6, 2]


def test_prefilter_rejects_mismatched_truth_source_metadata():
    with pytest.raises(ValueError, match="binding disagrees"):
        label_reach([], "CC(C)=O", "C3H8O", metric_key("CC(C)=O"))
