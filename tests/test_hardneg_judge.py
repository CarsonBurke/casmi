import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi import hardneg
from scripts.hardneg import fit_cached, judge


def test_feedback_and_missing_native_reads():
    pairs = pl.DataFrame(
        {
            "bag_id": ["a", "a", "a", "b", "b"],
            "metric_key": ["A", "B", "C", "D", "E"],
            "smiles": ["C", "CO", "CC", "F", "O"],
            "is_true": [True, False, False, True, False],
        }
    )
    got = judge.readable(pairs, np.array([True, False, True, False, True]))
    assert got["feature_row"].to_list() == [0, 2]
    scores = pairs.select(judge.PHYSICAL).with_columns(
        score=pl.Series([0.0, 2.0, -1.0, 0.0, 1.0]), model_id=pl.lit("x")
    )
    fb = judge.feedback(pairs, scores, "x")
    worst = fb.filter(pl.col("metric_key") == "B").row(0, named=True)
    assert (worst["rank"], worst["true_score"], worst["score_margin"]) == (1, 0, 2)
    with pytest.raises(ValueError, match="frozen model"):
        judge.feedback(pairs, scores, "other")
    with pytest.raises(ValueError, match="physical roster"):
        judge.feedback(pairs, scores.with_columns(smiles=pl.lit("unscored")), "x")


def test_grouped_softmax_gradient():
    rows = pl.DataFrame(
        {
            "bag_id": ["a", "a", "a", "b", "b"],
            "is_true": [False, True, False, True, False],
            "canon": [-2.0, -9.0, -1.0, -4.0, -3.0],
            "prior": [-3.0, -8.0, -5.0, -3.0, -4.0],
        }
    )
    x = fit_cached.features(rows)
    bounds = fit_cached.boundaries(rows)
    w = np.array([0.2, 0.4, -0.1, 0.5])
    _, gradient = fit_cached.objective(w, x, *bounds, fit_cached.L2)

    def cost(v):
        return fit_cached.objective(v, x, *bounds, fit_cached.L2)[0]

    nums = [(cost(w + d * 1e-5) - cost(w - d * 1e-5)) / 2e-5 for d in np.eye(len(w))]
    np.testing.assert_allclose(nums, gradient, rtol=1e-5)
    result = fit_cached.fit(rows)
    assert result["objective"] < fit_cached.objective(np.zeros(4), x, *bounds, fit_cached.L2)[0]


def _has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def test_native_pairtable_and_list_update(tmp_path):
    aligned = os.environ.get("CASMI_C2_NATIVE_SRC")
    if not aligned and not _has_module("casmi.aligned.head"):
        pytest.skip(
            "set CASMI_C2_NATIVE_SRC to the c2-rank checkout's src to test its optional native reader"
        )
    b = hardneg.with_bag_ids(
        pl.DataFrame(
            dict(
                mol_id=[4],
                truth_key=["T"],
                truth_smiles=["CO"],
                formula=["CH4O"],
                spectra=[[2, 7]],
                lib=["open"],
            )
        )
    )
    key = b["bag_id"][0]
    n = pl.DataFrame(
        {
            "bag_id": [key, key, key],
            "metric_key": ["X", "Y", "Z"],
            "smiles": ["CC", "CCC", "O"],
            "source": ["own_write"] * 3,
            "producer": ["measured"] * 3,
            "rank": [1, 2, 3],
            "candidate_formula": ["C2H6", "C3H8", None],
        }
    )
    store = tmp_path / "store"
    hardneg.publish_round(store, 0, b, n, excluded_keys=[], excluded_spectra=[], inputs={"run": "fixture"})
    (tmp_path / "vocab.json").write_text(json.dumps({"tokens": ["<pad>", "<bos>", "<eos>", "C", "O"]}))
    side = tmp_path / "side"
    counts = judge.prepare_side(store, [0], side, tmp_path)
    assert (counts["pairs_graph"], counts["pairs_readable"]) == (4, 3)
    read = side / "read"
    read.mkdir()
    pairs = pl.read_parquet(side / "pairs.parquet")
    # Fixture supplies clearly distinct, row-specific token terms in native TokenReader layout.
    lens = np.diff(np.load(side / "cands/sp_off.npy"))[pairs["spelling"].to_numpy()] - 1
    terms = np.column_stack([np.repeat([2.0, 0.5, 1.0], lens), np.repeat([3.0, 2.0, 0.75], lens)]).astype(
        np.float16
    )
    terms[-1, :] = np.nan
    np.save(read / "tok.npy", terms)
    np.save(read / "tok_off.npy", np.cumsum([0, *lens], dtype=np.int64))
    binding = dict(
        inputs={name: judge._digest(side / name) for name in judge.SIDE_INPUTS},
        outputs={name: judge._digest(read / name) for name in judge.SIDE_OUTPUTS},
        checkpoint_sha256="fixture",
    )
    (read / "read.json").write_text(json.dumps(binding))
    code = """
import sys
from pathlib import Path
import numpy as np
import torch
from casmi.aligned.head import Judge, PairTable, list_loss
from scripts.hardneg.judge import pair_table, native_batch
side=Path(sys.argv[1])
roster,table=pair_table(side)
assert isinstance(table, PairTable) and len(roster)==2
assert roster['feature_row'].to_list()==[0,1]
model=Judge(5,d=8,heads=2,layers=1,hidden=8)
logits, group, labels, n = native_batch(table,roster,model)
np.testing.assert_allclose(logits.detach().numpy(),[-6.,-1.5])
expected=torch.nn.functional.cross_entropy(logits[None,:],torch.tensor([0]))
before=list_loss(logits,group,labels,n)
torch.testing.assert_close(before,expected)
optimizer=torch.optim.SGD(model.parameters(),lr=.01)
before.backward()
optimizer.step()
after=list_loss(*native_batch(table,roster,model))
assert after.item()<before.item()
print('native PairTable + Judge + list_loss',len(roster),before.item(),after.item())
"""
    root = Path(__file__).resolve().parents[1]
    env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "POLARS_MAX_THREADS": "1"}
    if aligned:
        env["PYTHONPATH"] = os.pathsep.join([str(Path(aligned).resolve()), str(root)])
    result = subprocess.run(
        [sys.executable, "-c", code, str(side)], cwd=root, env=env, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr
    print(result.stdout.strip())
    # Same byte count, offsets and row binding; a feature payload replaced by another reader is rejected.
    terms[0, 0] = 9
    np.save(read / "tok.npy", terms)
    with pytest.raises(ValueError, match="disagrees"):
        judge._read_binding(side)


def test_both_fits_on_published_feedback(tmp_path):
    from argparse import Namespace

    from scripts.hardneg import loop

    formulas = [f"C{i}H{i + 2}" for i in range(3, 32)]
    keep = [v for v in formulas if not fit_cached.held_formula(v)][:3]
    hold = [v for v in formulas if fit_cached.held_formula(v)][:2]
    formulas = keep + hold
    count = len(formulas)
    bags = hardneg.with_bag_ids(
        pl.DataFrame(
            {
                "mol_id": range(count),
                "truth_key": [f"T{i}" for i in range(count)],
                "truth_smiles": [f"true{i}" for i in range(count)],
                "formula": formulas,
                "spectra": [[i + 13] for i in range(count)],
                "lib": ["open"] * count,
            }
        )
    )
    retained = []
    own = []
    reservoir = []
    for i, b in enumerate(bags.iter_rows(named=True)):

        def draw(k, smiles, cond, prior, b=b):
            return {
                "bag_id": b["bag_id"],
                "metric_key": k,
                "smiles": smiles,
                "is_true": k == b["truth_key"],
                "canon": float(cond),
                "prior": float(prior),
                "candidate_formula": b["formula"],
                "native_hypothesis_formula": b["formula"],
            }

        positive = draw(b["truth_key"], b["truth_smiles"], -8 - i, -8)
        near = draw(f"N{i}", f"near{i}", -2, -3)
        easy = draw(f"E{i}", f"easy{i}", -71 - i, -87)
        unknown = draw("PROTECTED", "forbidden", -1, -1)
        from_own = draw(f"W{i}", f"own{i}", -70, -85 - i)
        for j, row in enumerate([positive, from_own]):
            own.append(row | {"archive_row": i * 2 + j, "scored_smiles": row["smiles"]})
        for j, row in enumerate([positive, easy, near, unknown]):
            reservoir.append(row | {"native_row": i * 4 + j, "full_pool": True, "source": "search_pool"})
        for j, row in enumerate([from_own, easy]):
            retained.append(
                row
                | {"rank": j + 1, "producer": "fixture", "source": ("own_write" if not j else "search_pool")}
            )
    store = tmp_path / "source"
    out = tmp_path / "results"
    raw = tmp_path / "pool.parquet"
    ownpath = tmp_path / "own.parquet"
    pl.DataFrame(reservoir).write_parquet(raw)
    pl.DataFrame(own).write_parquet(ownpath)
    hardneg.publish_round(
        store,
        0,
        bags,
        pl.DataFrame(retained),
        excluded_keys=["PROTECTED"],
        excluded_spectra=[999],
        inputs={
            "producers": [
                {"outputs": {"pool": fit_cached.file_digest(raw)}},
                {"outputs": {"source_rows": fit_cached.file_digest(ownpath)}},
            ]
        },
    )
    first = fit_cached.fit_round(store, raw, ownpath, out, 0)
    assert first["fresh_rival_errors"] == 3 and first["fit_rivals_by_origin"]["own_write"] == 3
    scored = pl.read_parquet(out / "pool.parquet")
    ids = bags.filter(pl.col("formula").is_in(keep))["bag_id"].to_list()
    assert set(scored["bag_id"]) == set(ids) and "PROTECTED" not in set(scored["metric_key"])
    args = Namespace(
        store=store,
        iteration=1,
        trained_through=0,
        judge=first["model_id"],
        model=out / "model0.json",
        pool=out / "pool.parquet",
        scores=out / "scores.parquet",
        score_binding=out / "score_binding.json",
        per_bag=1,
    )
    loop.refresh(args)
    second = fit_cached.fit_round(store, raw, ownpath, out, 1)
    assert second["fit_rows_added"] == second["equal_count_random"]["added"] == 3
    assert second["measured"]["bags"] == first["measured"]["bags"] == 2
    assert first["model_id"] != second["model_id"]
