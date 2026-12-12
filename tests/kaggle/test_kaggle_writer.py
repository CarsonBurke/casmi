"""The writer kernel's seam in a frozen release (`kaggle/writer/w1.py`), with stub packages for both source trees."""

import gzip
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import textwrap
import time
from pathlib import Path

import polars as pl
import pytest

W1 = Path(__file__).resolve().parents[2] / "kaggle/writer/w1.py"
BOOTSTRAP = W1.with_name("casmi_w1_writer.py")

# A frozen release: its ranking, then answers by score, then the file.
SUBMIT = """
import argparse
from pathlib import Path
import polars as pl

def top_answers(cands, score, workers):
    return cands.sort("qid", score, descending=[False, True]).group_by("qid", maintain_order=True).agg(pl.col("smiles").head(2))

def write_submission(answers, queries, sample, out):
    answers.with_columns(pl.col("smiles").list.join(";")).write_csv(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cands = pl.read_parquet(args.test / "cands.parquet")
    write_submission(top_answers(cands, "score", 1), None, None, args.out)
"""

# A writer stage whose answers' table is the ranking reversed within each query and one written structure a query.
SERVE = """
import argparse, json, os
from pathlib import Path
import polars as pl

ap = argparse.ArgumentParser()
for name in ("ranked", "test", "run", "work", "out"):
    ap.add_argument(f"--{name}", type=Path)
ap.add_argument("--weight", type=float)
ap.add_argument("--policy")
ap.add_argument("--workers", type=int)
args = ap.parse_args()
assert args.run.name == "run" and args.policy == "interleave"
t = pl.read_parquet(args.ranked)
assert t.columns == ["qid", "ik14", "smiles", "formula", "score", "in_pubchem", "in_coconut", "in_lotus", "generated"]
assert t["generated"].null_count() == 0  # the slot fill reads it (casmi.aligned.serve)
out = t.select("qid", "ik14", "smiles", score=pl.col("score").reverse().over("qid"))
new = pl.DataFrame({"qid": [0, 1], "ik14": ["W0", "W1"], "smiles": ["w", "x"], "score": [100.0, -100.0]})
new = new.filter(pl.col("qid").is_in(t["qid"].unique().implode()))  # a part of the queries writes for its own
pl.concat([out, new]).head(ROWS(out.height + new.height)).write_parquet(args.out)
new.write_parquet(args.work / "written.parquet")
(args.work / "report.json").write_text(json.dumps({"weight": args.weight, "read_share_of_queries": READ,
                                                   "written": {"decoded_queries": new.height}, "workers": args.workers,
                                                   "generated": t.sort("qid", "ik14")["generated"].to_list(),
                                                   "device": os.environ.get("CUDA_VISIBLE_DEVICES")}))
"""


@pytest.fixture
def trees(tmp_path):
    def package(root: Path, files: dict[str, str]) -> Path:
        for name, source in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(source))
        return root

    frozen = package(tmp_path / "frozen/src", {"casmi/__init__.py": "", "casmi/submit.py": SUBMIT})
    test = tmp_path / "test"
    test.mkdir()
    pl.DataFrame({"qid": [0, 0, 0, 1, 1], "ik14": list("ABCEF"), "smiles": list("abcef"), "formula": ["X"] * 5,
                  "score": [9.0, 8.0, 7.0, 2.0, 1.0], "other": range(5),
                  "in_coconut": [True, False, False, False, True], "in_lotus": [False, True, False, False, False],
                  "in_pubchem": [True, False, True, True, False], "in_library": [False, False, True, False, True],
                  }).write_parquet(test / "cands.parquet")
    release = tmp_path / "release"
    release.mkdir()
    (release / "casmi-writer.json").write_text(json.dumps({"arguments": {"weight": 2.0, "policy": "interleave"}}))

    def run(rows: str, *extra: str, read: float = 1.0, compiler: bool = False,
            env: bool = False) -> subprocess.CompletedProcess:
        body = f"ROWS = {rows}\nREAD = {read}\n" + SERVE
        if compiler:
            (release / "compile_cache.py").write_bytes(W1.with_name("compile_cache.py").read_bytes())
            body = "def main():\n" + textwrap.indent(body, "    ") + "\n"
        writer = package(tmp_path / "writer/src", {"casmi/__init__.py": "", "casmi/aligned/__init__.py": "",
                                                   "casmi/aligned/serve.py": body})
        return subprocess.run(
            [sys.executable, W1, "--release", release, "--source", writer, "--test", test, "--work", tmp_path / "work", *extra,
             "--", "--out", tmp_path / "submission.csv"],
            env={**({k: v for k, v in os.environ.items() if k.startswith("CASMI_")} if env else {}),
                 "PYTHONPATH": str(frozen)}, capture_output=True, text=True)

    return tmp_path, run


def test_the_frozen_release_answers_from_the_stages_table_and_keeps_its_own(trees):
    root, run = trees
    done = run("lambda n: n", "--keep", str(root / "keep"))
    assert done.returncode == 0, done.stderr
    # The stage reversed each query's rows and wrote a structure above query 0's and below query 1's.
    assert pl.read_csv(root / "submission.csv").rows() == [(0, "w;c"), (1, "f;e")]
    assert pl.read_csv(root / "keep/plain.csv").rows() == [(0, "a;b"), (1, "e;f")]
    assert pl.read_parquet(root / "keep/ranked.parquet")["ik14"].to_list() == list("ABCEF")
    assert pl.read_parquet(root / "keep/answers.parquet").height == 7
    assert (root / "keep/report.json").is_file() and (root / "keep/written.parquet").is_file()


@pytest.mark.parametrize("level", ["prior", "stage2"])
def test_the_writer_runs_on_a_prior_only_ranking_and_a_later_levels_flags_pass_as_they_are(trees, level):
    """A ranking of the prior's level (stage 1 lost) has no `generated` column: the stage gets it False, exact for
    database candidates, and runs; a later level's column reaches the stage unchanged."""
    root, run = trees
    cands = pl.read_parquet(root / "test/cands.parquet")
    generated = [False, True, False, True, False]  # by (qid, ik14): A B C E F
    if level == "stage2":
        cands.with_columns(generated=pl.Series(generated)).write_parquet(root / "test/cands.parquet")
    done = run("lambda n: n", "--keep", str(root / "keep"))
    assert done.returncode == 0, done.stderr
    assert "FALLBACK" not in done.stdout + done.stderr  # the writer's answers, not the ranking's
    report = json.loads((root / "keep/report.json").read_text())
    assert report["generated"] == ([False] * 5 if level == "prior" else generated)
    assert pl.read_csv(root / "submission.csv").rows() == [(0, "w;c"), (1, "f;e")]


# A prior-level ranking as the overlay's prior mode hands it to w1.py: its columns exactly (24246's log).
PRIOR_COLUMNS = ["qid", "ik14", "smiles", "formula", "score", "in_pubchem", "in_coconut", "in_lotus"]


def test_every_column_the_writer_stage_reads_is_in_what_it_gets_from_a_prior_level_ranking(trees):
    """The stage reads the ranking's `RANKING` columns and, for a slot fill, its `FLAGS`
    (`casmi.aligned.serve.main`: `read_parquet(columns=[*RANKING, *FLAGS])`; nothing else of the ranking). From a
    prior-level ranking it gets every one, the flags with no nulls."""
    from casmi.aligned.serve import FLAGS, RANKING

    root, run = trees
    cands = pl.read_parquet(root / "test/cands.parquet")
    cands.select(PRIOR_COLUMNS).write_parquet(root / "test/cands.parquet")
    done = run("lambda n: n", "--keep", str(root / "keep"))
    assert done.returncode == 0, done.stderr
    given = pl.read_parquet(root / "keep/ranked.parquet")
    assert {*RANKING, *FLAGS} <= set(given.columns), sorted({*RANKING, *FLAGS} - set(given.columns))
    assert all(given.schema[f] == pl.Boolean and given[f].null_count() == 0 for f in FLAGS)


@pytest.mark.slow(reason="runs the seam three times as subprocesses (one whole, two parts), about 4 CPU-s")
def test_the_stage_split_into_parts_answers_as_one_process_does(trees, monkeypatch):
    root, run = trees
    assert run("lambda n: n").returncode == 0
    whole = pl.read_csv(root / "submission.csv").rows()
    monkeypatch.setenv("CASMI_WRITER_SHARDS", "2")
    done = run("lambda n: n", "--keep", str(root / "keep"), env=True)
    assert done.returncode == 0, done.stderr
    assert pl.read_csv(root / "submission.csv").rows() == whole == [(0, "w;c"), (1, "f;e")]
    assert "writer stage: part 0, 1 queries" in done.stdout and "writer stage: part 1, 1 queries" in done.stdout
    report = json.loads((root / "keep/report.json").read_text())
    assert report["queries"] == 2 and report["written"] == {"decoded_queries": 2} and len(report["shards"]) == 2
    assert report["read_share_of_queries"] == 1.0
    assert len({r["workers"] for r in report["shards"]}) == 1  # the workers split evenly between the parts
    assert pl.read_parquet(root / "keep/written.parquet").sort("qid")["ik14"].to_list() == ["W0", "W1"]


def test_a_part_that_fails_fails_the_stage_and_the_release_answers_from_its_ranking(trees, monkeypatch):
    root, run = trees
    monkeypatch.setenv("CASMI_WRITER_SHARDS", "2")
    done = run("lambda n: n", read=0.4, env=True)  # each part reads under MIN_READ: the merged share is too
    assert done.returncode == 0, done.stderr
    assert "FALLBACK: writer raised" in done.stdout
    assert pl.read_csv(root / "submission.csv").rows() == [(0, "a;b"), (1, "e;f")]


def test_queries_split_into_parts_of_about_equal_cost(trees):
    spec = importlib.util.spec_from_file_location("w1", W1)
    w1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w1)
    cands = pl.DataFrame({"qid": [0] * 5000 + [1] * 100 + [2] * 100 + [3] * 3000})
    groups = w1.shards(cands, 2)
    assert sorted(q for g in groups for q in g) == [0, 1, 2, 3] and groups == [[0, 2], [3, 1]]
    assert w1.shards(cands.filter(pl.col("qid") == 0), 2) == [[0]]  # one query: one part
    assert w1.merged([{"a": 1}], [3]) == {"a": 1}


def test_without_keep_only_the_submission_is_written(trees):
    root, run = trees
    assert run("lambda n: n").returncode == 0
    assert pl.read_csv(root / "submission.csv").rows() == [(0, "w;c"), (1, "f;e")]
    assert not (root / "keep").exists()


def test_compiler_launcher_without_cache_runs_a_frozen_source_without_the_served_class(trees):
    root, run = trees
    done = run("lambda n: n", compiler=True)
    assert done.returncode == 0, done.stderr
    assert pl.read_csv(root / "submission.csv").rows() == [(0, "w;c"), (1, "f;e")]


# The unprobed answers are query 0: "w" (the stage's written structure W0, no ranking row), "c" (C: PubChem, library);
# query 1: "f" (F: COCONUT, library, not PubChem), "e" (E: PubChem). A row mask puts the placeholder for its list
# position in place of each answer it drops; an emptied list is what the real `write_submission` turns into its
# fallback answer.
@pytest.mark.parametrize(("probe", "rows"), [
    ("np_head", [(0, ""), (1, "f;e")]),
    ("not_np_head", [(0, "w;c"), (1, "")]),
    ("rows_not_pubchem", [(0, "w;[Ne]"), (1, "f;[Ne]")]),
    ("rows_pubchem", [(0, "[He];c"), (1, "[He];e")]),
    ("rows_library", [(0, "[He];c"), (1, "f;[Ne]")]),
    ("rows_not_library", [(0, "w;[Ne]"), (1, "[He];e")]),
    ("top1", [(0, "w"), (1, "f")]),
])
def test_a_probe_cuts_the_stages_answers_and_keeps_the_frozen_releases_own(trees, probe, rows):
    root, run = trees
    done = run("lambda n: n", "--keep", str(root / "keep"), "--probe", probe)
    assert done.returncode == 0, done.stderr
    assert f"probe {probe}:" in done.stdout
    assert pl.read_csv(root / "submission.csv").rows() == rows
    assert pl.read_csv(root / "keep/plain.csv").rows() == [(0, "a;b"), (1, "e;f")]


def test_a_row_mask_and_its_complement_partition_every_list_position():
    spec = importlib.util.spec_from_file_location("writer_entry", W1)
    w1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w1)
    chosen = pl.DataFrame({"qid": [0, 1, 2], "smiles": [["w", "b"], ["x", "e"], []]}, schema_overrides={"smiles": pl.List(pl.String)})
    table = pl.DataFrame({"qid": [0, 0, 1, 1], "ik14": ["A", "B", "X", "E"], "smiles": ["w", "b", "x", "e"]})
    cands = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["A", "B", "E"], "in_pubchem": [True, False, True]})
    having = w1.probed(chosen, table, cands, "rows_pubchem")["smiles"].to_list()
    lacking = w1.probed(chosen, table, cands, "rows_not_pubchem")["smiles"].to_list()
    assert having == [["w", "[Ne]"], ["[He]", "e"], []] and lacking == [["[He]", "b"], ["x", "[Ne]"], []]
    for a, b, full in zip(having, lacking, chosen["smiles"].to_list()):
        assert [x if x not in w1.PLACEHOLDERS else y for x, y in zip(a, b)] == full


def test_the_lowlit_np_mask_keeps_only_obscure_pubchem_natural_products():
    spec = importlib.util.spec_from_file_location("writer_entry", W1)
    w1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w1)
    # Per position: A obscure PubChem COCONUT member (10 records, at the bound); B the same in LOTUS with no count (the
    # frozen ranking fills it 0); C a cited one (11); D obscure but in neither NP catalogue; E an NP member that is not
    # in PubChem (a library-only row); "w" a written structure, no ranking row.
    chosen = pl.DataFrame({"qid": [0, 1], "smiles": [["a", "b", "c"], ["d", "e", "w"]]})
    table = pl.DataFrame({"qid": [0, 0, 0, 1, 1, 1], "ik14": ["A", "B", "C", "D", "E", "W"],
                          "smiles": ["a", "b", "c", "d", "e", "w"]})
    cands = pl.DataFrame({"qid": [0, 0, 0, 1, 1], "ik14": ["A", "B", "C", "D", "E"],
                          "in_pubchem": [True, True, True, True, False], "pc_literature": [10.0, None, 11.0, 0.0, 0.0],
                          "in_coconut": [True, False, True, False, True], "in_lotus": [False, True, False, False, False]})
    having = w1.probed(chosen, table, cands, "rows_lowlit_np")["smiles"].to_list()
    lacking = w1.probed(chosen, table, cands, "rows_not_lowlit_np")["smiles"].to_list()
    assert having == [["a", "b", "[Ar]"], ["[He]", "[Ne]", "[Ar]"]]
    assert lacking == [["[He]", "[Ne]", "c"], ["d", "e", "w"]]


def test_placeholders_are_valid_structures_with_distinct_competition_keys():
    from casmi.chem import metric_key, scorer_key

    spec = importlib.util.spec_from_file_location("writer_entry", W1)
    w1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w1)
    assert len(w1.PLACEHOLDERS) >= 25
    for key in (metric_key, scorer_key):
        keys = [key(s) for s in w1.PLACEHOLDERS]
        assert None not in keys and len(set(keys)) == len(keys)


def test_a_probe_reads_a_written_head_that_is_a_ranking_row_as_that_row():
    spec = importlib.util.spec_from_file_location("writer_entry", W1)
    w1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w1)
    # Query 0's head is a written spelling "w" of ranking row A, a COCONUT member beyond the shortlist; query 1's head
    # "x" is a written structure that is no ranking row.
    chosen = pl.DataFrame({"qid": [0, 1], "smiles": [["w", "b"], ["x", "e"]]})
    table = pl.DataFrame({"qid": [0, 0, 1, 1], "ik14": ["A", "B", "X", "E"], "smiles": ["w", "b", "x", "e"],
                          "score": [3.0, 2.0, 3.0, 2.0]})
    cands = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["A", "B", "E"], "smiles": ["a", "b", "e"],
                          "in_coconut": [True, False, True], "in_lotus": [False, False, False]})
    assert w1.probed(chosen, table, cands, "np_head").rows() == [(0, ["w", "b"]), (1, [])]
    assert w1.probed(chosen, table, cands, "not_np_head").rows() == [(0, []), (1, ["x", "e"])]


def test_an_unknown_probe_fails_the_run(trees):
    root, run = trees
    done = run("lambda n: n", "--probe", "np_tail")
    assert done.returncode != 0 and "invalid choice: 'np_tail'" in done.stderr
    assert not (root / "submission.csv").exists()


@pytest.mark.parametrize(("rows", "read", "fault", "error"), [
    ("lambda n: 0", 1.0, "", "no table to take answers from"),
    ("lambda n: 1 / 0", 1.0, "", "CalledProcessError"),
    ("lambda n: n", 0.4, "", "read only 0.40 of the queries"),
    ("lambda n: n", 1.0, "writer", "injected fault"),
])
def test_a_stage_that_fails_leaves_the_frozen_ranking_and_notes_it(trees, monkeypatch, rows, read, fault, error):
    """Whatever the writer stage does wrong, the answers are the frozen release's ranking, the run exits 0, and the
    kernel's ledger says the writer fell back and why."""
    root, run = trees
    monkeypatch.setenv("CASMI_LEDGER", str(root / "ledger.jsonl"))
    monkeypatch.setenv("CASMI_FAULT", fault)
    done = run(rows, read=read, env=True)
    assert done.returncode == 0, done.stderr
    assert pl.read_csv(root / "submission.csv").rows() == [(0, "a;b"), (1, "e;f")]
    [event] = [json.loads(line) for line in (root / "ledger.jsonl").read_text().splitlines()]
    assert event["event"] == "fell_back" and event["stage"] == "writer" and error in event["error"]


@pytest.fixture
def bootstrap(tmp_path, monkeypatch):
    for name in ("INPUT", "WORK", "TREE"):
        monkeypatch.setenv(f"CASMI_{name}", str(tmp_path / name.lower()))
    spec = importlib.util.spec_from_file_location("writer_bootstrap", BOOTSTRAP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # These tests' test sets are stubs of the columns they check; `harden` is tested on real ones below.
    monkeypatch.setattr(module, "harden", lambda test, out: test)
    return module


def test_bootstrap_refuses_to_choose_between_attached_overlays(bootstrap):
    for directory in ("frozen", "fast"):
        marker = bootstrap.INPUT / directory / "casmi-overlay.json"
        marker.parent.mkdir(parents=True)
        marker.touch()
    with pytest.raises(ValueError, match="multiple casmi-overlay.json"):
        bootstrap.find("casmi-overlay.json")


def test_inverse_catalogue_is_bound_to_both_overlay_pin_and_released_db(bootstrap):
    db = "data/db/structures.parquet"
    assets = bootstrap.INPUT / "assets"
    assets.mkdir(parents=True)
    (assets / "casmi-release.json").write_text(json.dumps({"files": {db: {"sha256": "db-a"}}}))
    payload = bootstrap.INPUT / "inverse-catalogue"
    payload.mkdir()
    marker = payload / bootstrap.CATALOGUE_MANIFEST
    marker.write_text(json.dumps({"catalogue_sha256": "db-a"}))
    pin = hashlib.sha256(marker.read_bytes()).hexdigest()
    overlay = bootstrap.INPUT / "overlay"
    assert bootstrap.inverse_catalogue_env({"inverse_catalogue_sha256": pin}, overlay, assets) == {
        "CASMI_INVERSE_CATALOGUE": str(payload), "CASMI_INVERSE_CATALOGUE_SHA256": pin,
    }
    with pytest.raises(ValueError, match="overlay pin"):
        bootstrap.inverse_catalogue_env({"inverse_catalogue_sha256": "wrong"}, overlay, assets)
    (assets / "casmi-release.json").write_text(json.dumps({"files": {db: {"sha256": "db-b"}}}))
    with pytest.raises(ValueError, match="another W1 database"):
        bootstrap.inverse_catalogue_env({"inverse_catalogue_sha256": pin}, overlay, assets)


def test_a_token_probe_sets_the_domains_on_an_s2o_overlay_only(bootstrap, tmp_path):
    assert bootstrap.TOKEN_PROBE == "casmi-token-probe.json"  # the name build_assets stages
    s2o = {"mode": "ranker", "stage2_omni": {}}
    marker = tmp_path / bootstrap.TOKEN_PROBE
    marker.write_text(json.dumps({"inverse_domain": "qtof"}))
    assert bootstrap.token_env(marker, s2o) == (False, {"CASMI_INVERSE_DOMAIN": "qtof"})
    with pytest.raises(ValueError, match="needs an S2o overlay"):
        bootstrap.token_env(marker, {"mode": "ranker"})
    marker.write_text(json.dumps({"inverse_domain": "qtof", "omni_domain": "qtof", "stack": "full"}))
    assert bootstrap.token_env(marker, s2o) == (True, {"CASMI_INVERSE_DOMAIN": "qtof", "CASMI_OMNI_DOMAIN": "qtof"})
    for bad in ({"inverse_domain": "qtof", "omni_domain": "qtof"}, {"inverse_domain": "qtof", "stack": "all"}):
        marker.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="stack"):
            bootstrap.token_env(marker, s2o)


@pytest.mark.parametrize("compiler_mode", ["none", "restore", "export"])
def test_bootstrap_budgets_workers_and_routes_the_compiler_archive(bootstrap, monkeypatch, compiler_mode):
    for bundle, marker in (
        ("competition", "test.parquet"),
        ("assets", "casmi-assets.json"),
        ("overlay", "casmi-overlay.json"),
        ("writer", "casmi-writer.json"),
    ):
        path = bootstrap.INPUT / bundle / marker
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"mode": "ranker", "arguments": {"bias": -0.5}}))
    for bundle in ("overlay", "writer"):
        (bootstrap.INPUT / bundle / "src").mkdir()
    (bootstrap.INPUT / "competition/train.parquet").touch()  # 3 GB on Kaggle, read by no stage
    monkeypatch.setattr(bootstrap, "verify", lambda writer: None)
    monkeypatch.setattr(bootstrap, "install_runtime", lambda: None)
    monkeypatch.setattr(bootstrap.os, "sched_getaffinity", lambda pid: {2, 8, 10})
    if compiler_mode != "none":
        (bootstrap.INPUT / "writer/compile_cache.py").touch()
        marker = ("archive/casmi-writer-compiler.json" if compiler_mode == "restore" else "check/casmi-ranked.json")
        path = bootstrap.INPUT / marker
        path.parent.mkdir()
        path.write_text(json.dumps({"export_writer_compiler": compiler_mode == "export"}))
    calls = []
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    bootstrap.main()
    run, kwargs = calls[-1]
    if compiler_mode == "export":
        assert run[1] == str(bootstrap.TREE / "input/writer/compile_cache.py")  # the bundles are read local
        assert run[run.index("--bias") + 1] == "-0.5"
        assert kwargs["env"]["CASMI_WRITER_COMPILER_OUT"] == str(bootstrap.WORK / "writer/compiler")
        return
    if compiler_mode == "restore":
        assert kwargs["env"]["CASMI_WRITER_COMPILER_ARCHIVE"] == str(bootstrap.TREE / "input/compiler")
    seam = run.index("--")
    assert run[run.index("--workers") + 1] == "3"
    # The writer's tree sits beside W1's, so its file-relative data root (casmi.cache.ROOT) is W1's tree too.
    source = Path(run[run.index("--source") + 1])
    assert source == bootstrap.TREE / "src-writer" and source.parents[0] == bootstrap.TREE
    submit = run[seam + 1:]
    assert submit[submit.index("--workers") + 1] == "3"
    # Every read of the mount was on the lane, one at a time, and the stages are handed local paths only.
    assert bootstrap.LANE.spans and disjoint(bootstrap.LANE.spans) and bootstrap.LANE.strays == []
    assert sorted(p.name for p in (bootstrap.TREE / "input/competition").iterdir()) == ["test.parquet"]
    handed = [v for k, v in kwargs["env"].items() if os.environ.get(k) != v]  # this test's own CASMI_INPUT aside
    assert bootstrap.unlocalized(bootstrap.TREE, [*map(str, run), *handed]) == []


def disjoint(spans):
    """No two of a lane's holds overlap in time."""
    ordered = sorted(spans, key=lambda span: span[1])
    return all(a[2] <= b[1] for a, b in zip(ordered, ordered[1:]))


def test_no_two_mount_reads_overlap_and_a_read_outside_the_lane_is_a_stray(bootstrap, tmp_path):
    import threading

    root = tmp_path / "mount"
    root.mkdir()
    for name in "abc":
        (root / name).write_bytes(b"x" * 1024)
    lane = bootstrap.MountLane(root)
    live = [True]  # an audit hook outlives the test; once it ends, this one is inert
    sys.addaudithook(lambda event, args: live[0] and lane.audit(event, args))
    started = threading.Barrier(3)  # both readers ask for the lane at once

    def read(name):
        started.wait()
        with lane.held(name):
            (root / name).read_bytes()
            time.sleep(0.05)

    try:
        threads = [threading.Thread(target=read, args=(name,)) for name in "ab"]
        for thread in threads:
            thread.start()
        started.wait()
        for thread in threads:
            thread.join()
        assert lane.strays == []
        (root / "c").read_bytes()  # the mount read without the lane
        (tmp_path / "local").write_bytes(b"")  # not the mount
    finally:
        live[0] = False
    assert sorted(what for what, *_ in lane.spans) == ["a", "b"] and disjoint(lane.spans)
    assert lane.strays == [str(root / "c")]


@pytest.mark.parametrize("rerun", [False, True])
def test_the_qualification_waits_for_the_lane_but_never_on_a_stalled_copy(bootstrap, monkeypatch, rerun):
    import threading

    ran, taken, release = [], threading.Event(), threading.Event()
    monkeypatch.setattr(bootstrap, "qualify", lambda rerun: ran.append(rerun))
    monkeypatch.setattr(bootstrap, "QUALIFY_WAIT_S", 0.2)

    def stalled_copy():
        with bootstrap.LANE.held("isomers copy"):
            taken.set()
            release.wait(5)

    copy = threading.Thread(target=stalled_copy)
    copy.start()
    taken.wait(5)
    bootstrap.qualify_on_lane(rerun)  # returns although the copy keeps the lane
    release.set()
    copy.join()
    assert ran == [] and [what for what, *_ in bootstrap.LANE.spans] == ["isomers copy"]
    bootstrap.qualify_on_lane(rerun)  # the lane free: a commit run qualifies, a rerun has nothing to qualify
    assert ran == ([] if rerun else [False])


@pytest.mark.parametrize("case", ["commit", "rerun", "other_test_set"])
def test_a_reduced_commit_run_answers_only_the_pinned_visible_placeholders_first_molecules(bootstrap, monkeypatch, case):
    test = bootstrap.INPUT / "competition/test.parquet"
    test.parent.mkdir(parents=True)
    pl.DataFrame({"molecule_id": ["m3", "m1", "m2", "m1"], "peak": [3, 1, 2, 4]}).write_parquet(test)
    (test.parent / "sample_submission.csv").write_text("molecule_id,smiles\nm1,C\nm2,C\nm3,C\n")
    pin = hashlib.sha256(test.read_bytes()).hexdigest() if case != "other_test_set" else "0" * 64
    header = {"arguments": {}, "commit_queries": {"molecules": 2, "test_sha256": pin}}
    for bundle, marker, content in (("assets", "casmi-assets.json", {}), ("overlay", "casmi-overlay.json", {"mode": "ranker"}),
                                    ("writer", "casmi-writer.json", header)):
        path = bootstrap.INPUT / bundle / marker
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(content))
    for bundle in ("overlay", "writer"):
        (bootstrap.INPUT / bundle / "src").mkdir()
    monkeypatch.setattr(bootstrap, "verify", lambda writer: None)
    monkeypatch.setattr(bootstrap, "install_runtime", lambda: None)
    if case == "rerun":
        monkeypatch.setenv(bootstrap.RERUN, "Batch")
    calls = []
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda args, **kwargs: calls.append(args))
    bootstrap.main()
    convert = next(args for args in calls if "casmi.data.test_set" in args)
    answered = Path(convert[convert.index("--src") + 1])
    submit = calls[-1][calls[-1].index("--") + 1:]
    local = bootstrap.TREE / "input/competition"  # the competition's files, copied off the mount first
    assert Path(submit[submit.index("--sample") + 1]) == local / "sample_submission.csv"
    if case != "commit":
        assert answered == local / test.name
        return
    assert answered == bootstrap.TREE / "commit/test.parquet"
    assert pl.read_parquet(answered).sort("peak").rows() == [("m1", 1), ("m2", 2), ("m1", 4)]


@pytest.mark.parametrize("check", [False, True])
def test_a_probe_dataset_cuts_the_submission_and_refuses_a_stage_check(bootstrap, monkeypatch, check):
    for bundle, marker, content in (("competition", "test.parquet", {}), ("assets", "casmi-assets.json", {}),
                                    ("overlay", "casmi-overlay.json", {"mode": "ranker"}),
                                    ("writer", "casmi-writer.json", {"arguments": {}}),
                                    ("probe", "casmi-probe.json", {"probe": "top1"}),
                                    *((("check", "casmi-ranked.json", {}),) if check else ())):
        path = bootstrap.INPUT / bundle / marker
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(content))
    for bundle in ("overlay", "writer"):
        (bootstrap.INPUT / bundle / "src").mkdir()
    monkeypatch.setattr(bootstrap, "verify", lambda writer: None)
    monkeypatch.setattr(bootstrap, "install_runtime", lambda: None)
    calls = []
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda args, **kwargs: calls.append(args))
    if check:
        with pytest.raises(ValueError, match="writes none"):
            bootstrap.main()
        return
    bootstrap.main()
    entry = calls[-1][:calls[-1].index("--")]
    assert entry[entry.index("--probe") + 1] == "top1"


@pytest.mark.parametrize("check", [False, True])
def test_a_token_probe_ranks_by_the_inverse_alone_and_refuses_a_stage_check(bootstrap, monkeypatch, check):
    for bundle, marker, content in (("competition", "test.parquet", {}), ("assets", "casmi-assets.json", {}),
                                    ("overlay", "casmi-overlay.json", {"mode": "ranker", "stage2_omni": {}}),
                                    ("writer", "casmi-writer.json", {"arguments": {}}),
                                    ("token", bootstrap.TOKEN_PROBE, {"inverse_domain": "qtof"}),
                                    *((("check", "casmi-ranked.json", {}),) if check else ())):
        path = bootstrap.INPUT / bundle / marker
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(content))
    for bundle in ("overlay", "writer"):
        (bootstrap.INPUT / bundle / "src").mkdir()
    monkeypatch.setattr(bootstrap, "verify", lambda writer: None)
    monkeypatch.setattr(bootstrap, "install_runtime", lambda: None)
    calls = []
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    if check:
        with pytest.raises(ValueError, match="writes none"):
            bootstrap.main()
        return
    bootstrap.main()
    # The inverse alone ranks the answers: the overlay's submit in its inverse mode, not the writer's entry point.
    args, kwargs = calls[-1]
    assert args[1:3] == ["-m", "casmi.submit"] and args[args.index("--mode") + 1] == "inverse"
    assert kwargs["env"]["CASMI_INVERSE_DOMAIN"] == "qtof" and kwargs["env"]["PYTHONPATH"] == str(bootstrap.TREE / "src")
    assert not any("w1.py" in str(a) for args, _ in calls for a in args)
    assert all("CASMI_INVERSE_DOMAIN" not in kw.get("env", {}) for _, kw in calls[:-1])


@pytest.mark.parametrize("case", ["passes", "fails", "overruns", "rerun", "late", "unverified"])
def test_the_t4_qualification_runs_after_the_submission_on_the_commit_run_and_never_fails_it(bootstrap, monkeypatch, case):
    bundle = bootstrap.INPUT / "qualification"
    bundle.mkdir(parents=True)
    (bundle / bootstrap.QUALIFICATION).write_text("{}")
    marker = bootstrap.TREE / "children"
    # A runner that starts a reader process of its own, as the real one starts one per arm.
    body = {"passes": "pass", "fails": "sys.exit(3)", "overruns": "time.sleep(60)"}.get(case, "pass")
    (bundle / "t4_qualification.py").write_text(textwrap.dedent(f"""
        import json, os, subprocess, sys, time
        from pathlib import Path
        assert "PYTHONPATH" not in os.environ and Path.cwd() == Path({str(bootstrap.TREE)!r})
        assert os.environ["TORCHINDUCTOR_COMPILE_THREADS"] == "2"
        a = sys.argv[1:]
        assert a[a.index("--bench-src") + 1].endswith("bench") and "--enforce" in a
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        Path({str(marker)!r}).write_text(str(child.pid))
        out = Path(a[a.index("--out") + 1]); out.mkdir(parents=True); (out / "status.json").write_text("{{}}")
        {body}
        child.kill()
    """))
    bootstrap.TREE.mkdir(parents=True)
    def verify(root, what):
        if case == "unverified":
            raise ValueError(f"{what}: SHA256 mismatch for t4_qualification.py")

    monkeypatch.setattr(bootstrap, "verify", verify)
    if case == "late":
        monkeypatch.setattr(bootstrap, "START", time.monotonic() - bootstrap.LIMIT_S)
    if case == "overruns":  # a deadline just over the 600 s floor, which a wait capped at 5 s reaches at once
        monkeypatch.setattr(bootstrap, "LIMIT_S", bootstrap.QUALIFICATION_MARGIN_S + 605)
        real = bootstrap.subprocess.Popen

        class Quick(real):
            def wait(self, timeout=None):
                return super().wait(timeout=None if timeout is None else min(timeout, 5))

        monkeypatch.setattr(bootstrap.subprocess, "Popen", Quick)
    bootstrap.qualify(case == "rerun")  # never raises
    if case in ("rerun", "late", "unverified"):
        assert not marker.exists() and not (bootstrap.WORK / "t4-qualification").exists()
        return
    assert (bootstrap.WORK / "t4-qualification/status.json").exists()
    if case == "overruns":  # the runner's own reader died with it
        pid = int(marker.read_text())
        time.sleep(0.2)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_compiler_archive_requires_matching_writer_runtime_and_payload(tmp_path, monkeypatch):
    import torch

    spec = importlib.util.spec_from_file_location("writer_compiler", W1.with_name("compile_cache.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    writer = tmp_path / "writer"
    writer.mkdir()
    (writer / "casmi-release.json").write_text(json.dumps({"files": {"run/best.pt": {"sha256": "checkpoint"}}}))
    archive = tmp_path / "archive"
    monkeypatch.setattr(module, "runtime_binding", lambda device: {"device": device})
    calls = []
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: (b"compiled", None))
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda payload: calls.append(payload) or True)

    module.export(writer, archive, "recorded")
    module.restore(writer, archive, "other")
    assert calls == []
    module.restore(writer, archive, "recorded")
    assert calls == [b"compiled"]
    (archive / module.PAYLOAD).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        module.restore(writer, archive, "recorded")
    record = json.loads((archive / module.MANIFEST).read_text())
    assert record["sha256"] == hashlib.sha256(b"compiled").hexdigest()


def test_entropy_reference_mount_checks_receipts_before_linking(tmp_path):
    spec = importlib.util.spec_from_file_location("writer_entropy_test", BOOTSTRAP)
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    overlay = tmp_path / "overlay"
    reference = overlay / bootstrap.ENTROPY_REFERENCE
    reference.mkdir(parents=True)
    (reference / "usable.sha256").write_bytes(b"mask")
    raw = json.dumps({"outputs": {"usable.sha256": {"bytes": 4, "sha256": hashlib.sha256(b"mask").hexdigest()}}}).encode()
    (reference / "complete.json").write_bytes(raw)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "casmi-release.json").write_bytes(b"base")
    binding = {"receipt_sha256": hashlib.sha256(raw).hexdigest(),
               "assets_sha256": hashlib.sha256(b"base").hexdigest()}
    header = {"entropy_reference": binding}
    tree = tmp_path / "tree"
    index = tree / "data/test/work/analog_index"

    bootstrap.mount_entropy_reference({}, overlay, assets, tree)
    assert not index.exists()
    bootstrap.mount_entropy_reference(header, overlay, assets, tree)
    assert index.is_symlink() and index.resolve() == reference
    bootstrap.mount_entropy_reference(header, overlay, assets, tree)
    (assets / "casmi-release.json").write_bytes(b"another release")
    with pytest.raises(ValueError, match="base pins"):
        bootstrap.mount_entropy_reference(header, overlay, assets, tmp_path / "other")
    (assets / "casmi-release.json").write_bytes(b"base")
    (reference / "usable.sha256").write_bytes(b"bad!")
    with pytest.raises(ValueError, match="payload mismatch"):
        bootstrap.mount_entropy_reference(header, overlay, assets, tmp_path / "bad")


def test_the_floored_probe_answers_only_queries_whose_every_scan_is_floored(tmp_path):
    import numpy as np

    spec = importlib.util.spec_from_file_location("writer_entry", W1)
    w1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w1)
    # Scans: 0 floored at 1%; 1 with a .1% peak; 2 floored at exactly .5%; 3 empty (unreadable, in no query).
    store = tmp_path / "spectra_store"
    store.mkdir()
    np.save(store / "intensity.npy", np.array([100.0, 1.0, 50.0, 100.0, 0.1, 200.0, 1.0], np.float32))
    np.save(store / "peak_off.npy", np.array([0, 3, 5, 7, 7]))
    # Query 0: scans 0 and 2 (both floored); query 1: scans 0 and 1 (one unfloored); query 2: no readable scan.
    pl.DataFrame({"mol_id": [0, 1, 2], "spectra": [[0, 2], [0, 1], []]},
                 schema_overrides={"spectra": pl.List(pl.UInt32)}).write_parquet(tmp_path / "queries.parquet")
    assert sorted(w1.floored(tmp_path, 0.005).to_list()) == [0]
    chosen = pl.DataFrame({"qid": [0, 1, 2], "smiles": [["a", "b"], ["c"], ["d"]]}).with_columns(pl.col("qid").cast(pl.UInt32))
    out = w1.probed(chosen, pl.DataFrame(), pl.DataFrame(), "floored", tmp_path)
    assert out.rows() == [(0, ["a", "b"]), (1, []), (2, [])]


def test_the_writer_reports_values_are_found_at_any_depth(bootstrap):
    report = {"rows": 3, "slot_fill": {"f0": {"spectra_unknown_adduct": 2}, "variants": [{"spectra_unknown_adduct": 0}]}}
    assert list(bootstrap.reported(report, "spectra_unknown_adduct")) == [2, 0]
    assert list(bootstrap.reported({"rows": 3}, "spectra_unknown_adduct")) == []


def runtime_report(torch="2.14.1+cu130", arch=("sm_75", "sm_120"), capability=(7, 5), imported=None, **packages):
    return json.dumps({"packages": {"torch": torch, "triton": "3.8.0", **packages}, "torch": imported or torch,
                       "torch_file": "/site/torch/__init__.py", "import_s": 7.0, "cuda": "13.0",
                       "arch": list(arch), "driver": 13000,
                       "devices": [{"name": "Tesla T4", "capability": list(capability)}]})


@pytest.fixture
def runtime(bootstrap, monkeypatch):
    """An attached runtime dataset and a stubbed interpreter: `calls` gets each command, `report` is what the
    post-install check prints."""
    root = bootstrap.INPUT / "casmi-torch"
    (root / "wheels").mkdir(parents=True)
    (root / bootstrap.RUNTIME).write_text(json.dumps({
        "packages": {"torch": "2.14.1+cu130", "triton": "3.8.0", "sympy": "1.14.0"},
        "wheels": ["sympy-1.14.0-py3-none-any.whl", "torch-2.14.1+cu130-cp312-cp312-manylinux_2_28_x86_64.whl"]}))
    verified = []
    monkeypatch.setattr(bootstrap, "verify", lambda root, what: verified.append(what))
    calls, state = [], {"report": runtime_report(sympy="1.14.0")}

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=state["report"] if "-c" in args else "")

    monkeypatch.setattr(bootstrap.subprocess, "run", run)
    return root, calls, state, verified


def test_an_attached_runtime_is_verified_installed_over_the_image_and_checked_in_a_fresh_interpreter(bootstrap, runtime):
    root, calls, _, verified = runtime
    bootstrap.install_runtime()
    install, check = calls
    assert verified == ["torch runtime"]
    assert install[-2:] == [str(root / "wheels/sympy-1.14.0-py3-none-any.whl"),
                            str(root / "wheels/torch-2.14.1+cu130-cp312-cp312-manylinux_2_28_x86_64.whl")]
    assert {"--no-index", "--no-deps"} <= set(install)
    assert set(json.loads(check[-1])) == {"torch", "triton", "sympy"}


def test_a_runtime_whose_install_did_not_take_fails_the_run(bootstrap, runtime):
    _, _, state, _ = runtime
    state["report"] = runtime_report(torch="2.10.0+cu128", sympy="1.14.0")
    with pytest.raises(ValueError, match="did not take.*torch"):
        bootstrap.install_runtime()


@pytest.mark.parametrize("arch, fails", [(("sm_80", "sm_90"), True), (("sm_80", "compute_70"), False),
                                         (("sm_75",), False)])
def test_a_torch_without_kernels_for_the_device_fails_the_run(bootstrap, runtime, arch, fails):
    _, _, state, _ = runtime
    state["report"] = runtime_report(arch=arch, sympy="1.14.0")
    if fails:
        with pytest.raises(ValueError, match="no kernels for Tesla T4"):
            bootstrap.install_runtime()
    else:
        bootstrap.install_runtime()


def test_a_torch_imported_from_elsewhere_than_the_runtimes_install_fails_the_run(bootstrap, runtime):
    _, _, state, _ = runtime
    state["report"] = runtime_report(imported="2.10.0+cu128", sympy="1.14.0")
    with pytest.raises(ValueError, match=r"torch \(imported\)"):
        bootstrap.install_runtime()


def site_tar(path: Path, files: dict[str, tuple[bytes, int]]) -> str:
    """A tar of a site directory's `files` (name: (content, mode)), as `build_assets.py --runtime` stages one; its
    sha256."""
    with tarfile.open(path, "w") as tar:
        for name, (content, mode) in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(content), mode
            tar.addfile(info, io.BytesIO(content))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("codec", ["tar", "gzip"])
def test_a_site_tar_is_unpacked_with_its_modes_and_hashed_in_the_same_read(bootstrap, tmp_path, codec):
    archive = tmp_path / "torch-site.bin"
    digest = site_tar(archive, {"torch/__init__.py": (b"__version__ = '2.14.1'\n", 0o644),
                                "triton/backends/nvidia/bin/ptxas": (b"#!/bin/sh\n", 0o755)})
    if codec == "gzip":
        archive.write_bytes(gzip.compress(archive.read_bytes()))
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    out = tmp_path / "site"
    bootstrap.unpack(archive, digest, out, codec)
    assert (out / "torch/__init__.py").read_bytes() == b"__version__ = '2.14.1'\n"
    assert os.access(out / "triton/backends/nvidia/bin/ptxas", os.X_OK)


@pytest.mark.parametrize("codec", ["tar", "gzip"])
def test_a_site_tar_whose_digest_differs_leaves_nothing_unpacked(bootstrap, tmp_path, codec):
    archive = tmp_path / "torch-site.bin"
    site_tar(archive, {"torch/__init__.py": (b"x = 1\n", 0o644)})
    if codec == "gzip":
        archive.write_bytes(gzip.compress(archive.read_bytes()))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        bootstrap.unpack(archive, "0" * 64, tmp_path / "site", codec)
    assert not (tmp_path / "site").exists()


def test_a_broken_compressed_tar_is_removed_on_early_decoder_exit(bootstrap, tmp_path):
    archive = tmp_path / "broken.bin"
    archive.write_bytes(b"not gzip" + bytes(1 << 20))
    with pytest.raises(ValueError, match="tar"):
        bootstrap.unpack(archive, hashlib.sha256(archive.read_bytes()).hexdigest(), tmp_path / "site", "gzip")
    assert not (tmp_path / "site").exists()


def test_verify_leaves_a_streamed_file_to_its_reader_but_still_requires_it(bootstrap, tmp_path):
    root = tmp_path / "runtime"
    root.mkdir()
    (root / "torch-site.bin").write_bytes(b"tar")
    (root / "casmi-torch.json").write_text("{}")
    receipts = {"torch-site.bin": {"sha256": "0" * 64}, "casmi-torch.json": {"sha256": hashlib.sha256(b"{}").hexdigest()}}
    (root / "casmi-release.json").write_text(json.dumps({"files": receipts}))
    bootstrap.verify(root, "torch runtime", streamed=frozenset({"torch-site.bin"}))
    with pytest.raises(ValueError, match="SHA256 mismatch for torch-site.bin"):
        bootstrap.verify(root, "torch runtime")
    (root / "torch-site.bin").unlink()
    with pytest.raises(ValueError, match="missing=.*torch-site.bin"):
        bootstrap.verify(root, "torch runtime", streamed=frozenset({"torch-site.bin"}))


@pytest.mark.parametrize("codec", ["tar", "gzip"])
def test_a_site_runtime_is_unpacked_under_the_tree_and_put_first_on_every_interpreters_path(
        bootstrap, runtime, monkeypatch, tmp_path, codec):
    root, calls, _, verified = runtime
    digest = site_tar(root / "torch-site.bin", {"torch/__init__.py": (b"", 0o644)})
    header = {"packages": {"torch": "2.14.1+cu130", "triton": "3.8.0", "sympy": "1.14.0"}, "site": "torch-site.bin"}
    if codec != "tar":
        header["site_codec"] = codec
    (root / bootstrap.RUNTIME).write_text(json.dumps(header))
    (root / "casmi-release.json").write_text(json.dumps({"files": {"torch-site.bin": {"sha256": digest}}}))
    monkeypatch.setattr(bootstrap, "verify", lambda root, what, streamed=frozenset(): verified.append((what, streamed)))
    unpacked = []
    monkeypatch.setattr(bootstrap, "unpack", lambda *args: unpacked.append(args))
    purelib = tmp_path / "image-site-packages"
    purelib.mkdir()
    monkeypatch.setattr(bootstrap.sysconfig, "get_paths", lambda: {"purelib": str(purelib)})
    bootstrap.install_runtime()
    assert verified == [("torch runtime", frozenset({"torch-site.bin"}))]
    assert unpacked == [(root / "torch-site.bin", digest, bootstrap.TREE / "site", codec)]
    assert (purelib / bootstrap.SITE_PTH).read_text() == f"import sys; sys.path.insert(0, {str(bootstrap.TREE / 'site')!r})\n"
    check, = calls  # no pip: the fresh interpreter's check alone
    assert "pip" not in check and set(json.loads(check[-1])) == {"torch", "triton", "sympy"}


def test_a_pth_puts_the_site_ahead_of_a_pythonpath_set_to_a_tree_alone(tmp_path):
    """Why a `.pth` and not PYTHONPATH: the frozen trees run their subprocesses with PYTHONPATH set to their own source
    alone (W1's submit.py, w1.py), and the runtime has to come first in those too."""
    site, purelib, tree = tmp_path / "site", tmp_path / "purelib", tmp_path / "src"
    for d in (site / "probe_pkg", purelib / "probe_pkg", tree):
        d.mkdir(parents=True)
    (site / "probe_pkg/__init__.py").write_text("WHERE = 'runtime'\n")
    (purelib / "probe_pkg/__init__.py").write_text("WHERE = 'image'\n")
    (purelib / "casmi-runtime.pth").write_text(f"import sys; sys.path.insert(0, {str(site)!r})\n")
    code = f"import site; site.addsitedir({str(purelib)!r}); import probe_pkg; print(probe_pkg.WHERE)"
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(tree)},
                          capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "runtime"


def test_without_the_runtime_the_run_fails_before_installing_anything(bootstrap, monkeypatch):
    calls = []
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda args, **kwargs: calls.append(args))
    with pytest.raises(FileNotFoundError, match="casmi-torch.json"):
        bootstrap.install_runtime()
    assert calls == []


def test_the_writer_kernel_attaches_the_runtime_dataset():
    metadata = json.loads((BOOTSTRAP.parent / "kernel-metadata.json").read_text())
    assert any(s in ("marvintmb/casmi-torch", "marvintmb/casmi-torch-site") for s in metadata["dataset_sources"])


def test_the_runtime_report_runs_in_an_interpreter_with_torch(bootstrap):
    names = ["torch", "triton", "sympy"]
    run = subprocess.run([sys.executable, "-c", bootstrap.RUNTIME_REPORT, json.dumps(names)], capture_output=True,
                         text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout.strip().splitlines()[-1])
    assert set(report["packages"]) == set(names) and report["devices"] == [] and report["driver"] is None
    assert report["arch"] and report["cuda"] and report["torch"] == report["packages"]["torch"]


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("CUDA_VISIBLE_DEVICES") == "", reason="devices hidden outside mlq (tests/conftest.py)")
def test_the_runtime_report_reads_the_devices_and_the_driver(bootstrap):
    """The report's GPU-only paths (device properties, the driver API's version), which a CPU run never reaches."""
    run = subprocess.run([sys.executable, "-c", bootstrap.RUNTIME_REPORT, json.dumps(["torch"])], capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout.strip().splitlines()[-1])
    assert report["devices"] and all(len(d["capability"]) == 2 for d in report["devices"])
    assert report["driver"] >= 12000


DATA = Path(__file__).resolve().parents[2] / "data"  # the repository's (a worktree links it to the checkout's)
V7_SRC = DATA / "kaggle/casmi-overlay-s2o-nbl-mk-em1/src"  # v7's tree, whose test_set.py is the frozen W1's
VISIBLE = DATA / "raw/competition/test.parquet"
ADDUCTS = DATA / "kaggle/assets/data/corpus/spectra_store/adducts.txt"
needs_v7 = pytest.mark.skipif(not (V7_SRC.is_dir() and VISIBLE.is_file() and ADDUCTS.is_file()),
                              reason="v7's staged overlay or the competition files are not here")


@pytest.fixture
def kernel(tmp_path, monkeypatch):
    """The kernel module over a tree holding v7's source (copied: its file-relative root is the tree) and the
    corpus's adduct vocabulary, which is all `casmi.data.test_set` reads of it."""
    for name in ("INPUT", "WORK", "TREE"):
        monkeypatch.setenv(f"CASMI_{name}", str(tmp_path / name.lower()))
    held = {m: module for m, module in sys.modules.items() if m == "casmi" or m.startswith("casmi.")}
    spec = importlib.util.spec_from_file_location("writer_kernel", BOOTSTRAP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if V7_SRC.is_dir():
        import shutil

        shutil.copytree(V7_SRC, module.TREE / "src", ignore=shutil.ignore_patterns("__pycache__"))
        (module.TREE / "data/corpus/spectra_store").mkdir(parents=True)
        (module.TREE / "data/corpus/spectra_store/adducts.txt").symlink_to(ADDUCTS)
    yield module
    # harden may import the tree's casmi.chem: the suite gets back the very modules it held (deleting them instead
    # leaves the classes earlier test modules imported unequal to their re-imports, and pickling them fails)
    for name in [m for m in sys.modules if m == "casmi" or m.startswith("casmi.")]:
        del sys.modules[name]
    sys.modules.update(held)


def convert(kernel, test: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "casmi.data.test_set", "--src", test, "--out", kernel.TREE / "data/test"],
                          cwd=kernel.TREE, capture_output=True, text=True,
                          env={"PYTHONPATH": str(kernel.TREE / "src"), "PATH": os.environ["PATH"], "NUMBA_DISABLE_JIT": "1"})


@needs_v7
def test_harden_leaves_a_test_set_the_pipeline_reads_as_given(kernel):
    """The visible placeholder is used as given (same path, so a reduced commit run's digest pin still holds)."""
    assert kernel.harden(VISIBLE, kernel.TREE / "hardened/test.parquet") == VISIBLE
    assert not (kernel.TREE / "hardened").exists()


@needs_v7
def test_harden_makes_a_hidden_like_test_set_one_the_frozen_test_set_reads(kernel, tmp_path):
    """The cases that stop v7's frozen `casmi.data.test_set` (an adduct it cannot parse, a null one) or misalign
    its peaks (unequal lists), with the rest of the stress cases (`scripts/kaggle/stress_sets.py`): hardened, the
    set converts, every readable molecule is a query, and each kept spectrum keeps its own peaks."""
    rows = pl.read_parquet(VISIBLE).sort("spectrum_id").head(12)
    first = rows["ms2_mzs"][0]
    cases = [
        {"adduct": "Unknown"}, {"adduct": None}, {"adduct": ""}, {"precursor_mz": None},
        {"ms2_mzs": None, "ms2_normalized_intensities": None},
        {"ms2_normalized_intensities": [*rows["ms2_normalized_intensities"][5], 0.5]},
        {"ms2_mzs": [first[0], None, *first[1:]], "ms2_normalized_intensities": [1.0, 0.5, *[0.1] * (len(first) - 1)]},
        {"spectrum_id": rows["spectrum_id"][0]}, {"molecule_id": None},
    ]
    broken = pl.concat([rows.slice(i, 1).with_columns(**{k: pl.lit(v, rows.schema[k]) for k, v in case.items()})
                        for i, case in enumerate(cases)] + [rows.slice(len(cases))]).drop("base_peak_intensity")
    test = tmp_path / "broken.parquet"
    broken.write_parquet(test)
    unhardened = convert(kernel, test)
    assert unhardened.returncode != 0  # v7's rerun would stop here (a null id; then the adducts' charge)
    hardened = kernel.harden(test, kernel.TREE / "hardened/test.parquet")
    assert hardened == kernel.TREE / "hardened/test.parquet"
    done = convert(kernel, hardened)
    assert done.returncode == 0, done.stderr
    t = pl.read_parquet(hardened)
    assert t.columns[:12] == list(kernel.SCHEMA) and t["base_peak_intensity"].is_null().all()
    assert t.height == len(rows) - 5  # the three adducts, the precursor and the molecule id
    assert t["spectrum_id"].n_unique() == t.height
    whole = t.filter(pl.col("ms2_mzs").list.len() == pl.col("ms2_normalized_intensities").list.len())
    assert whole.height == t.height
    holed = t.filter(pl.col("spectrum_id") == rows["spectrum_id"][6])
    assert holed["ms2_mzs"][0].to_list() == first.to_list()  # the null pair removed, the rest kept in order
    untouched = rows.slice(len(cases)).drop("base_peak_intensity")
    assert t.filter(pl.col("spectrum_id").is_in(untouched["spectrum_id"].implode())).select(untouched.columns).equals(untouched)


FIXED = Path(__file__).resolve().parents[2] / "kaggle/overlay_s2o/src/casmi"  # the null-safe store, test set and encoder
OOD = DATA / "tmp/kaggle_stress/ood/test.parquet"  # `scripts/kaggle/stress_sets.py`'s injected cases, where built
ENCODE = """
import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, polars as pl, torch
from casmi.data.domains import DOMAINS
from casmi.inverse.model import InverseConfig, SpectrumEncoder
from casmi.inverse.score import embed_spectra, encode_query_spectra
from casmi.spectra import LIBS, SpectrumStore

torch.manual_seed(0)
store = SpectrumStore(Path(sys.argv[1]))
queries = pl.read_parquet(Path(sys.argv[1]).parent / "queries.parquet")
ids = np.arange(len(store))
report = {"spectra": len(store), "queries": queries.height,
          "ids_in_tables": bool((store.adduct_id >= -1).all() and (store.adduct_id < len(store.adducts)).all()
                                and (store.lib_id >= 0).all() and (store.lib_id < len(LIBS)).all()
                                and (store.domain_id >= 0).all() and (store.domain_id < len(DOMAINS)).all())}
for adducts in (len(store.adducts), 2):  # the trained table, then one too small for the store's vocabulary
    cfg = InverseConfig(d_model=16, n_layers=1, n_heads=2, d_embed=8, n_fourier=4, n_adducts=adducts)
    model = SimpleNamespace(spec=SpectrumEncoder(cfg).eval(), cfg=cfg, cross=None)
    emb = embed_spectra(model, store, ids, 64, torch.device("cpu"), chunk=7)
    query = encode_query_spectra(model, store, ids, 64, torch.device("cpu"), chunk=7)[0]
    report[f"finite_{adducts}"] = bool(torch.isfinite(emb).all() and torch.isfinite(query).all()) and emb.shape[0] == len(ids)
print(json.dumps(report))
"""


def fixed_tree(kernel) -> None:
    for name in ("spectra.py", "data/test_set.py", "inverse/score.py"):
        (kernel.TREE / "src/casmi" / name).write_bytes((FIXED / name).read_bytes())


def encode(kernel) -> tuple[dict, str]:
    run = subprocess.run([sys.executable, "-c", ENCODE, kernel.TREE / "data/test/spectra_store"], cwd=kernel.TREE,
                         capture_output=True, text=True,
                         env={"PYTHONPATH": str(kernel.TREE / "src"), "PATH": os.environ["PATH"], "NUMBA_DISABLE_JIT": "1"})
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1]), run.stdout


@pytest.mark.slow(reason="converts a test set and encodes it in subprocesses")
@needs_v7
@pytest.mark.parametrize("column", list(SCHEMA_COLUMNS := (
    "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct",
    "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_orig", "collision_energy_ev",
    "collision_energy_orig_units")))
def test_a_null_in_any_test_column_reaches_the_encoder_as_ids_inside_its_tables(kernel, tmp_path, column):
    """Every input column of the test parquet null in some rows (one of each three): hardened, converted by the fixed
    test set and read by the fixed store, every spectrum encodes on the CPU (where an out-of-range gather raises
    instead of asserting on a device) to finite embeddings, under the trained adduct table and one too small for it;
    the ids the store holds are inside the encoder's tables. v7's frozen code turned a null instrument into a null
    domain id (INT_MIN on the device: the ood cut's lost stage 1)."""
    assert list(kernel.SCHEMA) == list(SCHEMA_COLUMNS)
    fixed_tree(kernel)
    rows = pl.read_parquet(VISIBLE).sort("spectrum_id").head(24)
    nulled = rows.with_columns(pl.when(pl.int_range(pl.len()) % 3 == 0).then(None).otherwise(pl.col(column)).alias(column))
    test = tmp_path / "nulled.parquet"
    nulled.write_parquet(test)
    done = convert(kernel, kernel.harden(test, kernel.TREE / "hardened/test.parquet"))
    assert done.returncode == 0, done.stderr
    report, _ = encode(kernel)
    assert report["ids_in_tables"] and report["finite_2"] and report[f"finite_{len(ADDUCTS.read_text().split())}"]
    assert report["spectra"] == {"molecule_id": 16, "adduct": 16, "precursor_mz": 16}.get(column, 24)  # harden's drops
    meta = pl.read_parquet(kernel.TREE / "data/test/spectra_store/meta.parquet")
    assert meta.select(pl.col("adduct_id", "lib_id", "domain_id").null_count()).row(0) == (0, 0, 0)
    if column == "instrument_type":
        assert meta["domain"].null_count() == 0 and (meta["domain"] == "unknown").sum() == 8


@pytest.mark.slow(reason="converts a test set and encodes it in subprocesses")
@needs_v7
@pytest.mark.skipif(not OOD.is_file(), reason="the ood stress set is not built here")
def test_the_ood_stress_cases_encode_with_ids_inside_the_tables(kernel):
    fixed_tree(kernel)
    done = convert(kernel, kernel.harden(OOD, kernel.TREE / "hardened/test.parquet"))
    assert done.returncode == 0, done.stderr
    report, out = encode(kernel)
    assert report["ids_in_tables"] and all(v for k, v in report.items() if k.startswith("finite"))
    assert "take -1" in out  # the too-small adduct table's clamp, logged per spectrum


def stage(kernel, sample: list[str], answers: dict[str, str] | None, events: list[dict]) -> tuple[Path, Path, Path]:
    out, sample_file, ledger = kernel.WORK / "submission.csv", kernel.INPUT / "sample_submission.csv", kernel.TREE / "ledger.jsonl"
    for p in (out, sample_file, ledger):
        p.parent.mkdir(parents=True, exist_ok=True)
    sample_file.write_text("molecule_id,smiles\n" + "".join(f"{m},CCO\n" for m in sample))
    if answers is not None:
        out.write_text("molecule_id,smiles\n" + "".join(f"{m},{s}\n" for m, s in answers.items()))
    ledger.write_text("".join(json.dumps(e) + "\n" for e in events) + '{"event": "fell_ba')  # a line cut by a kill
    return out, sample_file, ledger


def test_secure_answers_every_sample_row_once_with_the_given_answer_where_valid(kernel):
    ids = [f"m{i}" for i in range(6)]
    given = {"m0": "C;CC", "m1": "", "m2": "NA", "m3": ";".join(["C"] * 26), "x": "C", "m5": "CC;;N"}
    out, sample, ledger = stage(kernel, ids, given, [{"event": "reached", "stage": "stage1"}])
    report = kernel.secure(out, sample, ledger, marked=True)
    rows = [line.split(",") for line in out.read_text().splitlines()]
    assert rows == [["molecule_id", "smiles"], ["m0", "C;CC"], ["m1", "CCO"], ["m2", "CCO"], ["m3", "CCO"],
                    ["m4", "CCO"], ["m5", "CC;N"]]
    assert report == {"rows": 6, "answered": 2, "fell_back": [], "reached": ["stage1"]}  # no fallback: no mark


def test_secure_writes_every_molecule_the_fallback_when_no_level_was_written(kernel):
    out, sample, ledger = stage(kernel, ["a", "b"], None, [{"event": "raised", "stage": "pipeline"}])
    assert kernel.secure(out, sample, ledger, marked=True)["fell_back"] == ["pipeline"]
    assert out.read_text() == "molecule_id,smiles\na,CCO\nb,CCO\n"


@pytest.mark.parametrize(("first", "marked", "dropped"), [
    ("writer", True, 20), ("stage2", True, 40), ("guided", True, 60), ("stage1", True, 80), ("stage2", False, 0),
])
def test_a_marked_probe_drops_the_first_raising_stages_share_by_molecule_hash(kernel, first, marked, dropped):
    ids = [f"m{i:03d}" for i in range(100)]
    events = [{"event": "fell_back", "stage": first}, {"event": "fell_back", "stage": "writer"}]
    out, sample, ledger = stage(kernel, ids, dict.fromkeys(ids, "C"), events)
    report = kernel.secure(out, sample, ledger, marked=marked)
    rows = dict(line.split(",") for line in out.read_text().splitlines()[1:])
    lost = {m for m, s in rows.items() if s == "CCO"}
    assert len(lost) == dropped and report.get("marked", {}).get("share", 0) * 100 == dropped
    order = sorted(ids, key=lambda m: hashlib.sha256(m.encode()).hexdigest())
    assert lost == set(order[:dropped])  # the same molecules on every run, a smaller mark's inside a larger one's


@pytest.mark.parametrize("rerun", [False, True])
@pytest.mark.parametrize("dies", ["w1", "test_set", "none"])
def test_a_release_run_keeps_its_last_level_and_a_commit_run_with_a_fallback_fails(kernel, monkeypatch, rerun, dies):
    """The pipeline dies after writing stage 1's level (or before any): the rerun exits 0 with stage 1's answers
    (or every molecule the fallback), and notes the stage it died in; the commit run writes the same and fails."""
    for bundle, marker, content in (("assets", "casmi-assets.json", {}), ("overlay", "casmi-overlay.json", {"mode": "ranker"}),
                                    ("writer", "casmi-writer.json", {"arguments": {}})):
        (kernel.INPUT / bundle).mkdir(parents=True)
        (kernel.INPUT / bundle / marker).write_text(json.dumps(content))
        (kernel.INPUT / bundle / "src").mkdir()
    competition = kernel.INPUT / "competition"
    competition.mkdir()
    # Its rows are never read (the conversion is faked below); the kernel only needs the file to find the mount by.
    pl.DataFrame({"molecule_id": [], "spectrum_id": []}, schema={"molecule_id": pl.String, "spectrum_id": pl.String}).write_parquet(competition / "test.parquet")
    (competition / "sample_submission.csv").write_text("molecule_id,smiles\nm0,CCO\nm1,CCO\n")
    monkeypatch.setattr(kernel, "verify", lambda writer: None)
    monkeypatch.setattr(kernel, "install_runtime", lambda: None)
    monkeypatch.setattr(kernel, "harden", lambda test, out: test)
    monkeypatch.setattr(kernel.shutil, "copytree", lambda *a, **k: None)
    if rerun:
        monkeypatch.setenv(kernel.RERUN, "Batch")

    def run(args, **kwargs):
        if "casmi.data.test_set" in args and dies == "test_set":
            raise subprocess.CalledProcessError(1, args)
        if any("w1.py" in str(a) for a in args):
            ledger = Path(kwargs["env"][kernel.LEDGER])
            ledger.write_text(json.dumps({"event": "reached", "stage": "stage1"}) + "\n")
            (kernel.WORK / "submission.csv").write_text("molecule_id,smiles\nm0,C;CC\nm1,N\n")
            if dies == "w1":
                raise subprocess.CalledProcessError(-9, args)
    monkeypatch.setattr(kernel.subprocess, "run", run)
    kernel.WORK.mkdir(parents=True, exist_ok=True)
    if dies != "none" and not rerun:
        with pytest.raises(SystemExit, match="a commit run fell back"):
            kernel.main()
    else:
        kernel.main()
    expected = {"none": "m0,C;CC\nm1,N\n", "w1": "m0,C;CC\nm1,N\n", "test_set": "m0,CCO\nm1,CCO\n"}[dies]
    assert (kernel.WORK / "submission.csv").read_text() == "molecule_id,smiles\n" + expected
    raised = [e for e in kernel.events(kernel.TREE / "ledger.jsonl") if e["event"] == "raised"]
    assert [e["stage"] for e in raised] == {"none": [], "w1": ["guided"], "test_set": ["pipeline"]}[dies]


def isomers_dataset(bootstrap, db: bytes, built_from: bytes, corrupt: str | None = None) -> Path:
    """An attached isomers catalogue (`casmi-isomers.json`) built from a database `built_from`, and the tree's
    mounted database `db`."""
    root = bootstrap.INPUT / "isomers"
    root.mkdir(parents=True)
    files = {"fp.npy": os.urandom(3 * bootstrap.COPY_BLOCK + 17), "db_to_row.npy": b"rows",
             "meta.json": json.dumps({"database": {"sha256": hashlib.sha256(built_from).hexdigest()}}).encode()}
    for name, data in files.items():
        (root / name).write_bytes(data)
    receipts = {n: {"sha256": hashlib.sha256(d).hexdigest(), "bytes": len(d)} for n, d in files.items()}
    if corrupt:
        receipts[corrupt]["sha256"] = "0" * 64
    (root / "casmi-release.json").write_text(json.dumps({"files": receipts}))
    (root / bootstrap.ISOMERS).write_text(json.dumps({"files": list(files), "database": "data/db/structures.parquet"}))
    (bootstrap.TREE / "data/db").mkdir(parents=True)
    (bootstrap.TREE / "data/db/structures.parquet").write_bytes(db)
    return root


def test_an_isomers_catalogue_is_copied_whole_into_the_tree_and_said_loaded(bootstrap, capsys):
    root = isomers_dataset(bootstrap, b"db", b"db")
    bootstrap.mount_isomers(bootstrap.TREE, bootstrap.find(bootstrap.ISOMERS, required=False)).join()
    mounted = bootstrap.TREE / "data/e2s/isomers"
    assert {p.name: p.read_bytes() for p in mounted.iterdir()} == {
        n: (root / n).read_bytes() for n in ("fp.npy", "db_to_row.npy", "meta.json")}
    assert not (bootstrap.TREE / "data/e2s/.isomers-partial").exists()
    assert "isomers catalogue LOADED" in capsys.readouterr().out


def test_an_isomers_catalogue_replaces_the_links_an_overlays_own_isomers_files_left(bootstrap, capsys, tmp_path):
    root = isomers_dataset(bootstrap, b"db", b"db")
    shipped = tmp_path / "overlay-isomers.npy"  # a file of the mounted overlay, as `_serve` links it into the tree
    shipped.write_bytes(b"overlay's")
    (bootstrap.TREE / "data/e2s/isomers").mkdir(parents=True)
    (bootstrap.TREE / "data/e2s/isomers/fp.npy").symlink_to(shipped)
    bootstrap.mount_isomers(bootstrap.TREE, bootstrap.find(bootstrap.ISOMERS, required=False)).join()
    assert "isomers catalogue LOADED" in capsys.readouterr().out
    mounted = bootstrap.TREE / "data/e2s/isomers"
    assert not (mounted / "fp.npy").is_symlink() and (mounted / "fp.npy").read_bytes() == (root / "fp.npy").read_bytes()
    assert shipped.read_bytes() == b"overlay's"  # the link went, not what it pointed to


def test_an_isomers_catalogue_of_another_database_is_said_ignored(bootstrap, capsys):
    isomers_dataset(bootstrap, b"db", b"another db")
    bootstrap.mount_isomers(bootstrap.TREE, bootstrap.find(bootstrap.ISOMERS, required=False)).join()
    out = capsys.readouterr().out
    assert "isomers catalogue IGNORED" in out and hashlib.sha256(b"db").hexdigest()[:8] in out


@pytest.mark.parametrize("corrupt", ["fp.npy", "meta.json"])
def test_an_isomers_file_whose_digest_differs_leaves_no_catalogue_and_never_raises(bootstrap, capsys, corrupt):
    isomers_dataset(bootstrap, b"db", b"db", corrupt=corrupt)
    bootstrap.mount_isomers(bootstrap.TREE, bootstrap.find(bootstrap.ISOMERS, required=False)).join()
    assert not (bootstrap.TREE / "data/e2s/isomers").exists()
    assert not (bootstrap.TREE / "data/e2s/.isomers-partial").exists()
    assert f"isomers catalogue FAILED (ValueError: {corrupt}: SHA256 mismatch)" in capsys.readouterr().out


def test_without_an_isomers_catalogue_the_run_says_the_seeds_are_computed(bootstrap, capsys):
    assert bootstrap.mount_isomers(bootstrap.TREE, bootstrap.find(bootstrap.ISOMERS, required=False)) is None
    assert "isomers catalogue: not attached" in capsys.readouterr().out


MIRROR_STUBS = {
    "casmi/__init__.py": "",
    "casmi/inverse/__init__.py": "",
    # [M+H]+ only: neutral = m/z - 1; anything else does not parse, as the frozen parser refuses it
    "casmi/chem.py": """
class _Adduct:
    def neutral_mass(self, mz):
        return mz - 1.0

def parse_adduct(a):
    if a != "[M+H]+":
        raise ValueError(a)
    return _Adduct()
""",
    "casmi/inverse/catalogue.py": """
import json, os
from pathlib import Path
import numpy as np

def mirror(source, destination, digest, spans):
    if os.environ.get("MIRROR_FAILS"):
        raise OSError("mount gone")
    destination.mkdir(parents=True)
    np.save(destination / "spans.npy", spans)
    (destination / "call.json").write_text(json.dumps([str(source), digest]))
    return {"bytes": 1000, "spans": len(spans), "rows": int((spans[:, 1] - spans[:, 0]).sum())}
""",
}


@pytest.fixture
def mirror_tree(bootstrap, tmp_path):
    pl = pytest.importorskip("polars")
    for name, text in MIRROR_STUBS.items():
        (bootstrap.TREE / "src" / name).parent.mkdir(parents=True, exist_ok=True)
        (bootstrap.TREE / "src" / name).write_text(text)
    (bootstrap.TREE / "data/db").mkdir(parents=True)
    # 12 database rows by mass in two row groups: 100.0 .. 100.011 (rows 0-11), then 200 (row 12)
    mono = [100.0 + 0.001 * i for i in range(12)] + [200.0]
    pl.DataFrame({"mono": mono}).write_parquet(bootstrap.TREE / "data/db/structures.parquet", row_group_size=7)
    # molecule a: 101.0045 and 101.0055 -> neutral median 100.005 (+-20 ppm: 100.003 .. 100.007, rows 3-7);
    # b: 201 -> 200 (row 12); c's adduct and d's missing m/z: no span
    pl.DataFrame({"molecule_id": ["a", "a", "b", "c", "d"], "adduct": ["[M+H]+", "[M+H]+", "[M+H]+", "[M+X]+", "[M+H]+"],
                  "precursor_mz": [101.0045, 101.0055, 201.0, 150.0, None]}).write_parquet(tmp_path / "test.parquet")
    return tmp_path / "test.parquet"


def test_the_inverse_catalogue_is_mirrored_by_its_queries_mass_windows_before_the_pipeline_reads_it(
        bootstrap, mirror_tree, capsys):
    import numpy as np

    env = {"CASMI_INVERSE_CATALOGUE": "/kaggle/input/catalogue", "CASMI_INVERSE_CATALOGUE_SHA256": "pin"}
    thread, ready = bootstrap.start_mirror(env, mirror_tree, bootstrap.TREE)
    thread.join()
    dest = bootstrap.TREE / "data/inverse-catalogue"
    assert ready == {**env, "CASMI_INVERSE_CATALOGUE": str(dest)}
    assert np.load(dest / "spans.npy").tolist() == [[3, 8], [12, 13]]
    assert json.loads((dest / "call.json").read_text()) == ["/kaggle/input/catalogue", "pin"]
    assert "inverse catalogue mirror LOADED" in capsys.readouterr().out


def test_a_failed_mirror_leaves_the_pipeline_no_catalogue_and_never_raises(bootstrap, mirror_tree, capsys, monkeypatch):
    monkeypatch.setenv("MIRROR_FAILS", "1")
    env = {"CASMI_INVERSE_CATALOGUE": "/kaggle/input/catalogue", "CASMI_INVERSE_CATALOGUE_SHA256": "pin"}
    thread, ready = bootstrap.start_mirror(env, mirror_tree, bootstrap.TREE)
    thread.join()
    assert ready == {}
    out = capsys.readouterr().out
    assert "inverse catalogue mirror FAILED" in out and "mount gone" in out


@pytest.mark.parametrize("mode", ["reduced", "different_input", "rerun"])
def test_release_mirrors_only_the_test_rows_the_converter_reads(bootstrap, mirror_tree, monkeypatch, tmp_path, mode):
    import numpy as np

    assets, overlay, writer = (tmp_path / name for name in ("assets", "overlay", "writer"))
    overlay.mkdir()
    (bootstrap.TREE / "src").rename(overlay / "src")
    (writer / "src").mkdir(parents=True)
    digest = hashlib.sha256(mirror_tree.read_bytes()).hexdigest()
    (writer / "casmi-writer.json").write_text(json.dumps({
        "commit_queries": {"molecules": 1, "test_sha256": "other" if mode == "different_input" else digest},
    }))
    if mode == "rerun":
        monkeypatch.setenv(bootstrap.RERUN, "Batch")
    else:
        monkeypatch.delenv(bootstrap.RERUN, raising=False)
    conversion = []
    checked = []
    real_run = subprocess.run

    def run(args, **kwargs):
        if "casmi.data.test_set" in args:
            conversion.append(pl.read_parquet(args[args.index("--src") + 1])["molecule_id"].to_list())
        elif str(writer / "w1.py") in args:
            mirror = Path(kwargs["env"]["CASMI_INVERSE_CATALOGUE"])
            checked.extend(np.load(mirror / "spans.npy").tolist())
        else:
            return real_run(args, **kwargs)

    monkeypatch.setattr(bootstrap.subprocess, "run", run)
    monkeypatch.setattr(bootstrap, "secure", lambda *a: {"fell_back": []})
    bootstrap._serve(mirror_tree, assets, overlay, writer, None, None, None, None, False, False, None,
                     {"mode": "ranker"},
                     {"CASMI_INVERSE_CATALOGUE": "/kaggle/input/catalogue", "CASMI_INVERSE_CATALOGUE_SHA256": "pin"},
                     None)
    assert conversion == ([["a", "a"]] if mode == "reduced" else [["a", "a", "b", "c", "d"]])
    assert checked == ([[3, 8]] if mode == "reduced" else [[3, 8], [12, 13]])


def test_without_a_pinned_inverse_catalogue_nothing_is_mirrored(bootstrap):
    assert bootstrap.start_mirror({}, Path("test.parquet"), bootstrap.TREE) == (None, {})


def compile_caches(bootstrap, tmp_path, monkeypatch) -> tuple[dict, dict[str, Path]]:
    """A runtime report and this run's compile cache roots, each holding a few entries and a compiler's lock. The
    roots are the runtime's defaults, not the environment's: casmi's cache hook (`casmi.compile_cache.track`) would
    start a prune of a TORCHINDUCTOR_CACHE_DIR this process writes into."""
    for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    report = json.loads(runtime_report()) | {"caches": {"inductor": str(tmp_path / "inductor"),
                                                        "triton": str(tmp_path / "triton")}}
    roots = {"inductor": tmp_path / "inductor", "triton": tmp_path / "triton",
             "tree/torchinductor_f0": bootstrap.TREE / "data/cache/torchinductor_f0"}
    for i, root in enumerate(roots.values()):
        (root / "fxgraph/ab").mkdir(parents=True)
        (root / "fxgraph/ab" / f"entry{i}").write_bytes(os.urandom(1000 + i))
        (root / "locks").mkdir()
        (root / "locks/held.lock").write_text("")
    return report, roots


def contents(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def attach_harvest(bootstrap, out: Path, corrupt: bool = False, compressed: bool = False) -> Path:
    """The harvest in `out` staged as a dataset, as `build_assets.py --compile-cache` stages it."""
    root = bootstrap.INPUT / "compile-cache"
    root.mkdir(parents=True)
    for p in out.iterdir():
        (root / p.name).write_bytes(p.read_bytes())
    if compressed:
        header = root / bootstrap.COMPILE_CACHE
        manifest = json.loads(header.read_text())
        for entry in manifest["roots"].values():
            archive = root / entry["archive"]
            data = gzip.compress(archive.read_bytes())
            archive.write_bytes(data)
            entry.update(codec="gzip", expanded_bytes=entry["bytes"], bytes=len(data),
                         sha256=hashlib.sha256(data).hexdigest())
        header.write_text(json.dumps(manifest))
    receipts = {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
                for p in root.iterdir()}
    (root / "casmi-release.json").write_text(json.dumps({"files": receipts}))
    if corrupt:
        with (root / "0.bin").open("r+b") as tar:
            tar.seek(600)
            tar.write(b"x")
    return root


@pytest.mark.parametrize("compressed", [False, True])
def test_compile_caches_harvested_by_a_commit_run_are_restored_whole_into_a_cold_run(
        bootstrap, tmp_path, monkeypatch, capsys, compressed):
    report, roots = compile_caches(bootstrap, tmp_path, monkeypatch)
    want = {n: {k: v for k, v in contents(r).items() if not k.endswith(".lock")} for n, r in roots.items()}
    out = bootstrap.WORK / bootstrap.COMPILE_OUT
    bootstrap.harvest_compile_caches(report, bootstrap.TREE, out)
    manifest = json.loads((out / bootstrap.COMPILE_CACHE).read_text())
    assert set(manifest["roots"]) == set(roots) and manifest["binding"] == bootstrap.compile_binding(report)
    attach_harvest(bootstrap, out, compressed=compressed)
    for root in roots.values():
        subprocess.run(["rm", "-rf", str(root)], check=True)
    (tmp_path / "triton").mkdir()
    (tmp_path / "triton/kept").write_bytes(b"a compile this run already made")
    bootstrap.restore_compile_caches(report, bootstrap.TREE)
    assert {n: contents(r) for n, r in roots.items()} == want | {"triton": want["triton"] | {"kept": b"a compile this run already made"}}
    assert not list(tmp_path.glob(".*.restoring")) and not list(bootstrap.TREE.glob("data/cache/.*.restoring"))
    log = capsys.readouterr().out
    assert "compile caches harvested" in log and "compile caches LOADED" in log


def test_compressed_compile_cache_reserves_expanded_space(bootstrap, tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    report, roots = compile_caches(bootstrap, tmp_path, monkeypatch)
    out = bootstrap.WORK / bootstrap.COMPILE_OUT
    bootstrap.harvest_compile_caches(report, bootstrap.TREE, out)
    attached = attach_harvest(bootstrap, out, compressed=True)
    entries = json.loads((attached / bootstrap.COMPILE_CACHE).read_text())["roots"].values()
    transport = sum(entry["bytes"] for entry in entries)
    assert transport < sum(entry["expanded_bytes"] for entry in entries)
    monkeypatch.setattr(bootstrap.shutil, "disk_usage", lambda _: SimpleNamespace(free=(16 << 30) + transport))
    unpacked = []
    monkeypatch.setattr(bootstrap, "unpack", lambda *a: unpacked.append(a))
    bootstrap.restore_compile_caches(report, bootstrap.TREE)
    assert not unpacked and "compile caches NOT RESTORED" in capsys.readouterr().out


def test_compile_caches_of_another_runtime_are_ignored(bootstrap, tmp_path, monkeypatch, capsys):
    report, roots = compile_caches(bootstrap, tmp_path, monkeypatch)
    out = bootstrap.WORK / bootstrap.COMPILE_OUT
    bootstrap.harvest_compile_caches(report, bootstrap.TREE, out)
    attach_harvest(bootstrap, out)
    for root in roots.values():
        subprocess.run(["rm", "-rf", str(root)], check=True)
    bootstrap.restore_compile_caches(report | {"devices": [{"name": "Tesla P100", "capability": [6, 0]}]}, bootstrap.TREE)
    assert not any(r.exists() for r in roots.values())
    assert "compile caches IGNORED: built under another runtime {'devices'" in capsys.readouterr().out


def test_a_compile_cache_whose_digest_differs_restores_nothing_of_it_and_never_raises(bootstrap, tmp_path, monkeypatch,
                                                                                       capsys):
    report, roots = compile_caches(bootstrap, tmp_path, monkeypatch)
    out = bootstrap.WORK / bootstrap.COMPILE_OUT
    bootstrap.harvest_compile_caches(report, bootstrap.TREE, out)
    attach_harvest(bootstrap, out, corrupt=True)
    for root in roots.values():
        subprocess.run(["rm", "-rf", str(root)], check=True)
    bootstrap.restore_compile_caches(report, bootstrap.TREE)
    assert not roots["inductor"].exists() and not list(tmp_path.glob(".*.restoring"))
    assert "compile caches FAILED (ValueError" in capsys.readouterr().out


def test_without_compile_caches_the_run_says_it_builds_every_compile(bootstrap, capsys):
    bootstrap.restore_compile_caches(None, bootstrap.TREE)
    assert "compile caches: not attached" in capsys.readouterr().out


def test_a_harvest_over_its_cap_leaves_no_output_and_never_raises(bootstrap, tmp_path, monkeypatch, capsys):
    report, _ = compile_caches(bootstrap, tmp_path, monkeypatch)
    monkeypatch.setattr(bootstrap, "COMPILE_CAP", 4096)
    out = bootstrap.WORK / bootstrap.COMPILE_OUT
    bootstrap.harvest_compile_caches(report, bootstrap.TREE, out)
    assert not out.exists()
    assert "compile caches NOT HARVESTED (ValueError: over" in capsys.readouterr().out


def test_a_compile_root_inside_another_is_harvested_once_as_the_others(bootstrap, tmp_path, monkeypatch):
    report, _ = compile_caches(bootstrap, tmp_path, monkeypatch)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "inductor/triton"))
    assert set(bootstrap.compile_roots(report, bootstrap.TREE)) == {"inductor", "tree/torchinductor_f0"}


def test_two_attached_compile_cache_manifests_fail_the_restore_not_the_run(bootstrap, tmp_path, monkeypatch, capsys):
    report, _ = compile_caches(bootstrap, tmp_path, monkeypatch)
    for name in ("old", "new"):
        (bootstrap.INPUT / name).mkdir(parents=True)
        (bootstrap.INPUT / name / bootstrap.COMPILE_CACHE).write_text("{}")
    bootstrap.restore_compile_caches(report, bootstrap.TREE)
    assert "compile caches FAILED (ValueError: multiple" in capsys.readouterr().out


def test_a_harvested_root_this_run_keeps_inside_another_is_skipped_and_the_rest_restored(bootstrap, tmp_path,
                                                                                         monkeypatch, capsys):
    report, roots = compile_caches(bootstrap, tmp_path, monkeypatch)
    out = bootstrap.WORK / bootstrap.COMPILE_OUT
    bootstrap.harvest_compile_caches(report, bootstrap.TREE, out)
    assert all(p.suffix == ".bin" for p in out.iterdir() if p.name != bootstrap.COMPILE_CACHE)
    attach_harvest(bootstrap, out)
    for root in roots.values():
        subprocess.run(["rm", "-rf", str(root)], check=True)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "inductor/triton"))
    bootstrap.restore_compile_caches(report, bootstrap.TREE)
    assert roots["inductor"].is_dir() and roots["tree/torchinductor_f0"].is_dir() and not roots["triton"].exists()
    assert "no root here for ['triton']" in capsys.readouterr().out
