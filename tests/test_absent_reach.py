import polars as pl
from rdkit import Chem

from casmi.absent.reach import SEEDS_SCHEMA, Truths, ik14s, reach


def _ik(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]


def test_direct_one_and_two_edit_reach():
    truth = "COc1ccc(O)cc1"  # 4-methoxyphenol
    t = pl.DataFrame({"qid": [0], "smiles": [truth], "key": ["X"]}).cast({"qid": pl.UInt32})
    t = Truths(t.join(ik14s([truth], 1), on="smiles"))
    seeds = pl.DataFrame({
        "qid": [0, 0, 0, 0],
        "source": ["direct", "one", "two", "far"],
        "rank": [3, 2, 1, 1],
        # the truth itself; phenol + methoxy (one attach); 4-methylphenol (methyl -> methoxy is two steps:
        # hydroxylate then methylate the new OH, or detach methyl and attach methoxy); unrelated
        "smiles": [truth, "Oc1ccccc1", "Cc1ccc(O)cc1", "CCCCCCCCCC"],
    }).cast(SEEDS_SCHEMA)
    r = reach(seeds, t, {"direct": 0, "one": 5, "two": 5, "far": 5}, workers=1).sort("source")
    by = {row["source"]: row for row in r.to_dicts()}
    assert by["direct"]["direct"] == 3
    assert by["one"]["edit1"] == 2 and by["one"]["edit1_name"] == "attach:methoxy"
    assert by["one"]["derivative"] is False
    assert _ik(by["one"]["edit1_product"]) == _ik(truth)
    assert by["two"]["edit1"] is None and by["two"]["edit2"] == 1
    assert "far" not in by or (by["far"]["edit1"] is None and by["far"]["edit2"] is None)


def test_detach_from_a_derivative_is_flagged():
    truth = "Oc1ccccc1"
    t = pl.DataFrame({"qid": [0], "smiles": [truth], "key": ["X"]}).cast({"qid": pl.UInt32})
    t = Truths(t.join(ik14s([truth], 1), on="smiles"))
    seeds = pl.DataFrame({"qid": [0], "source": ["lib"], "rank": [1], "smiles": ["COc1ccc(O)cc1"]}).cast(SEEDS_SCHEMA)
    r = reach(seeds, t, {"lib": 1}, workers=1).to_dicts()[0]
    assert r["edit1"] == 1 and r["edit1_name"] == "detach:methoxy" and r["derivative"] is True
