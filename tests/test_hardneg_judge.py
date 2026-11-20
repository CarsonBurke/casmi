import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi import hardneg
from casmi.receipt import file_digest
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
    counts = judge.prepare_side(store, [0], side, tmp_path, max_rivals=2)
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
    other = tmp_path / "other"
    shutil.copytree(side, other)
    for block in (side, other):
        local_pairs = pl.read_parquet(block / "pairs.parquet")
        local_bags = pl.read_parquet(block / "bags.parquet")
        if block == other:
            local_pairs = local_pairs.with_columns(bag_id=pl.lit("other-owner"))
            local_bags = local_bags.with_columns(bag_id=pl.lit("other-owner"))
            local_pairs.write_parquet(block / "pairs.parquet")
            local_bags.write_parquet(block / "bags.parquet")
            changed = binding | {"inputs": {name: judge._digest(block / name) for name in judge.SIDE_INPUTS}}
            (block / "read/read.json").write_text(json.dumps(changed))
        local_bags.write_parquet(block / "graph_bags.parquet")
        local_pairs.with_row_index("feature_row").with_row_index("graph_pair").write_parquet(
            block / "graph_pairs.parquet"
        )
        signed = {
            "inputs": {"selection": {"sha256": block.name}, "guard_parent": "g", "protected_keys": "p"},
            "graph_cache": "fixtured",
            "pairs": len(local_pairs),
            "files": {
                name: file_digest(block / name)
                for name in ("graph_bags.parquet", "graph_pairs.parquet", "pairs.parquet")
            },
        }
        (block / "side.json").write_text(json.dumps(signed))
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
from scripts.hardneg.blocks import combined_graph_roster, combined_pair_table
blocks=[side, side.parent/"other"]
owners,graphs=combined_graph_roster(blocks)
both,combined=combined_pair_table(blocks)
assert owners.height==2 and graphs["feature_row"].to_list()==list(range(6))
assert isinstance(combined,PairTable) and combined.pairs==6
assert sorted(both["feature_row"])==[0,1,3,4]
for f,local in both.select("feature_row","local_feature_row").iter_rows():
    for a,b in zip(combined.gather(torch.tensor([f])),table.gather(torch.tensor([local])),strict=True):
        torch.testing.assert_close(a,b)
torch.testing.assert_close(list_loss(*native_batch(combined,both,model)),before)
try:
    combined_graph_roster([side,side])
except ValueError as e:
    assert "disjoint" in str(e)
else:
    raise AssertionError("same physical owner accepted twice")
optimizer=torch.optim.SGD(model.parameters(),lr=.01)
before.backward()
optimizer.step()
after=list_loss(*native_batch(table,roster,model))
assert after.item()<before.item()
print('native PairTable + Judge + list_loss',len(roster),before.item(),after.item())
# The eager CPU adapter trims graph padding, preserving the production TokenScorer's real-token terms.
from types import SimpleNamespace
from casmi.aligned.score import BUCKETS, ScoreShape, TokenScorer
from casmi.aligned.writer import Writer, WriterConfig, EVIDENCE
from casmi.denovo.tokens import Vocab
from scripts.hardneg.judge import _read_cpu
vocab=Vocab(("<pad>","<bos>","<eos>","C","O"))
cfg=WriterConfig(vocab=5,d=16,heads=2,enc_layers=1,dec_layers=1,ffn_mult=2,d_alt=8,spectra=1,peaks=8)
writer=Writer(cfg,vocab).eval()
shape=ScoreShape(BUCKETS[0],cfg)
buf,v=shape.empty(vocab.pad)
v["tokens"][:2,:3]=np.array([[1,3,2],[1,4,2]])
v["s_adduct"][0,0]=0
v["s_pmz"][0,0]=49
v["s_ce"][0,0,0]=15
v["formula"][0,0]=3
buf=torch.from_numpy(buf)
plan=SimpleNamespace(spelling=np.array([0,1]),batches=[(0,buf,np.array([0,1]))])
with torch.inference_mode():
    terms,off,batches=_read_cpu(writer,plan,SimpleNamespace(off=np.array([0,3,6])))
    v=shape.views(buf)
    direct=TokenScorer(writer)(v["tokens"][:2,:3],v["owner"][:2],v["formula"][:1],{k:v[k][:1] for k in EVIDENCE})
np.testing.assert_array_equal(terms,direct.reshape(-1,2).half().numpy())
assert off.tolist()==[0,2,4] and batches==1 and np.isfinite(terms).all()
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


def test_issuer_kind_is_blind_to_file_labels_and_masks_entire_incomplete_list():
    from scripts.hardneg.side import annotate_issuers, issuer_table

    rows = pl.DataFrame(
        {
            "bag_id": ["a", "a", "a", "b", "b"],
            "metric_key": ["T", "S", "X", "Q", "Z"],
            "is_true": [True, False, False, True, False],
            "source": [None, "own_write", "search_pool", None, "formula_isomer"],
        }
    )
    catalogue = rows[[0, 4]].select("bag_id", "metric_key")
    writes = rows[[0, 1, 3]].select("bag_id", "metric_key")
    nominations = issuer_table(catalogue, writes)
    assigned = annotate_issuers(rows, nominations)
    assert assigned["issuer_kind"].to_list() == [0, 2, None, 2, 0]
    assert assigned["kind"].to_list() == [None, None, None, 2, 0]
    assert assigned["prov_subset"].to_list() == [True, True, False, True, True]
    swapped = rows.with_columns(is_true=pl.Series([False, True, False, False, True]))
    assert annotate_issuers(swapped, nominations)["issuer_kind"].equals(assigned["issuer_kind"])
    historical = annotate_issuers(rows, issuer_table())
    assert historical["kind"].null_count() == len(rows) and historical["prov_subset"].sum() == 0


def test_complete_issued_pool_keeps_not_in_historical_roster_and_unhit_bags():
    from scripts.hardneg.issued_side import nominees

    owners = pl.DataFrame(
        {"bag_id": ["a", "b"], "bag": [0, 1], "truth_key": ["T", "U"], "formula": ["F", "G"]}
    )
    catalogue = pl.DataFrame(
        {
            "bag_id": ["a", "a", "b"],
            "metric_key": ["X", "T", "NEW"],
            "smiles": ["x", "t", "n"],
            "issuer": ["blind"] * 3,
            "blind_rank": [1, 2, 1],
            "formula": ["F", "F", "G"],
        }
    )
    c2 = pl.DataFrame(
        {
            "bag_id": ["a", "a", "b", "b"],
            "metric_key": ["T", "Y", "P", None],
            "smiles": ["other-t", "y", "p", "?"],
            "source": ["own_write"] * 4,
            "producer": ["checkpoint"] * 4,
            "rank": [1, 2, 1, 2],
            "native_hypothesis_formula": ["F", "F", "G", "G"],
            "candidate_formula": ["F", "F+", "G", "G"],
        }
    )
    all_rows, keys = nominees(owners, catalogue, c2, ["P"])
    assert len(all_rows) == 7 and keys["metric_key"].to_list() == ["T", "X", "Y", "NEW"]
    assert keys.filter(pl.col("bag_id") == "b")["is_true"].sum() == 0
    assert keys.filter(pl.col("metric_key") == "T").select("smiles", "kind", "issuers").row(0) == (
        "t",
        0,
        ["blind_catalogue_top96", "c2_emission"],
    )
    assert keys.filter(pl.col("metric_key") == "Y").select("kind", "hypothesis", "candidate_formula").row(
        0
    ) == (2, "F", "F+")


def test_joint_read_preserves_spelling_and_hypothesis_across_two_layouts(tmp_path):
    from scripts.hardneg.joint import joint_side, scatter

    paired = [
        pl.DataFrame(
            {
                "bag_id": ["bag", "bag"],
                "bag": [0, 0],
                "smiles": ["C", "O"],
                "metric_key": ["C", "O"],
                "hypothesis": ["F", "F"],
            }
        ),
        pl.DataFrame(
            {
                "bag_id": ["bag", "bag"],
                "bag": [0, 0],
                "smiles": ["C", "O"],
                "metric_key": ["C", "O"],
                "hypothesis": ["G", "F"],
            }
        ),
    ]
    sides = [tmp_path / "history", tmp_path / "blind"]
    for path, frame in zip(sides, paired, strict=True):
        c = path / "cands"
        c.mkdir(parents=True)
        frame.with_row_index("feature_row").write_parquet(path / "pairs.parquet")
        pl.DataFrame({"bag_id": ["bag"], "bag": [0], "spectra": [[3, 2]]}).write_parquet(
            path / "bags.parquet"
        )
        frame.select("smiles").write_parquet(c / "cands.parquet")
        (c / "vocab.json").write_text(json.dumps({"tokens": ["<pad>", "<bos>", "<eos>", "C", "O"]}))
        np.save(c / "sp_tok.npy", np.array([1, 3, 2, 1, 4, 2], np.uint8))
        np.save(c / "sp_off.npy", np.array([0, 3, 6]))
        np.save(c / "c_sp.npy", np.array([0, 1, 2]))
    rows, maps = joint_side(sides, tmp_path / "joint")
    assert len(rows) == 3 and sum(map(len, maps)) == 4
    values = np.array([[10, 11], [12, 13], [14, 15], [16, 17], [18, 19], [20, 21]])
    got, off = scatter(values, np.array([0, 2, 4, 6]), maps[1]["read_row"].to_numpy())
    np.testing.assert_array_equal(got, values[[2, 3, 4, 5]])
    assert off.tolist() == [0, 2, 4]

    # Curriculum-local numbering can identify a common owner by a different integer. Its physical scans,
    # drawing and hypothesis are the join, including when its own rows use positional feature IDs.
    third = tmp_path / "curriculum"
    shutil.copytree(sides[1], third)
    pairs = (
        pl.read_parquet(third / "pairs.parquet").drop("feature_row").with_columns(bag=pl.lit(42, pl.Int64))
    )
    bags = pl.read_parquet(third / "bags.parquet").with_columns(bag=pl.lit(42, pl.Int64))
    pairs.write_parquet(third / "pairs.parquet")
    bags.write_parquet(third / "bags.parquet")
    full, maps = joint_side([*sides, third], tmp_path / "joint3")
    assert len(full) == 3 and maps[1].equals(maps[2])
    bags.with_columns(spectra=pl.col("spectra").list.reverse()).write_parquet(third / "bags.parquet")
    with pytest.raises(ValueError, match="ordered source spectra"):
        joint_side([*sides, third], tmp_path / "bad")


def test_joint_native_rechecks_all_guard_sets(tmp_path):
    from scripts.hardneg.joint import assert_guarded

    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps([["foreign-global"], [10, 11]]))
    panel = tmp_path / "panel.parquet"
    pl.DataFrame({"key": ["foreign-panel"]}).write_parquet(panel)
    paths = {"ledger_exclusions": ledger, "protected_keys": panel}
    manifest = {
        "guard_files": {k: str(v) for k, v in paths.items()},
        "inputs": {k: file_digest(v) for k, v in paths.items()},
    }
    side = tmp_path / "train"
    side.mkdir()
    pl.DataFrame({"spectra": [[12, 13]]}).write_parquet(side / "bags.parquet")
    for held in ("foreign-global", "foreign-panel"):
        pl.DataFrame({"metric_key": [held]}).write_parquet(side / "pairs.parquet")
        with pytest.raises(ValueError, match="forbidden identity"):
            assert_guarded(tmp_path, manifest, [side])
    pl.DataFrame({"metric_key": ["allowed"]}).write_parquet(side / "pairs.parquet")
    assert_guarded(tmp_path, manifest, [side])
    pl.DataFrame({"spectra": [[10, 13]]}).write_parquet(side / "bags.parquet")
    with pytest.raises(ValueError, match="held acquisition"):
        assert_guarded(tmp_path, manifest, [side])


def test_known_literal_refactor_preserves_reader_identity_only():
    from scripts.hardneg.blocks import reader_identity

    original = "99a932b63c5d141a7b175c112d8e54a844994d009285175e3e8df3b6e46d20c5"
    refactor = "beb2f19d3e1e4455a641add98863b91335f257d3a5200d2faea558f935d5117d"

    def bound(adapter, device="cuda", code="a"):
        return reader_identity(
            {
                "checkpoint_sha256": "c",
                "device": device,
                "inputs": {"cands/vocab.json": "v"},
                "runtime": {"adapter": adapter, "score": code},
            }
        )

    assert bound(original) == bound(refactor)
    assert bound(original) != bound(refactor, device="cpu")
    assert bound(original) != bound(refactor, code="b")
    assert bound(original) != bound("unknown")


def test_signed_suffix_keeps_every_emission_and_every_attempt(tmp_path):
    from scripts.hardneg.side import project_emissions

    parent = pl.DataFrame(
        {
            "bag_id": ["a", "b", "c"],
            "spectra": [[1, 2], [3], [4]],
            "formula": ["A", "B", "C"],
            "fold": [0, 1, 2],
        }
    )
    group = tmp_path / "suffix.parquet"
    block = tmp_path / "block.parquet"
    split = tmp_path / "split.json"
    parent.write_parquet(group)
    parent.tail(2).write_parquet(block)
    split.write_text(json.dumps({"outputs": {"suffix": file_digest(group), "block": file_digest(block)}}))
    cert = {"cohort_role": "suffix", "cohort": file_digest(group), "cohort_binding": file_digest(split)}
    attempted = parent.select("bag_id", "spectra", "formula").with_row_index("qid")
    den = attempted.select("qid", "bag_id").with_columns(emitted=pl.Series([1, 0, 2]))
    rows = pl.DataFrame(
        {"qid": pl.Series([0, 2, 2], dtype=pl.UInt32), "bag_id": ["a", "c", "c"], "key": ["a1", "c1", "c2"]}
    )
    projected, owners = project_emissions(cert, block, split, attempted, den, rows)
    assert projected["key"].to_list() == ["c1", "c2"] and owners["bag_id"].to_list() == ["b", "c"]
    with pytest.raises(ValueError, match="lost a physical nomination"):
        project_emissions(cert, block, split, attempted, den, rows.head(2))
    altered = parent.tail(2).with_columns(fold=pl.lit(4, pl.Int64))
    altered.write_parquet(block)
    split.write_text(json.dumps({"outputs": {"suffix": file_digest(group), "block": file_digest(block)}}))
    with pytest.raises(ValueError, match="registered subset"):
        project_emissions(cert | {"cohort_binding": file_digest(split)}, block, split, attempted, den, rows)
