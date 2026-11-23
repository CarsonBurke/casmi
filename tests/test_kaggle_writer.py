"""The writer kernel's seam in a frozen release (`kaggle/writer/w1.py`), with stub packages for both source trees."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import polars as pl
import pytest

W1 = Path(__file__).resolve().parents[1] / "kaggle/writer/w1.py"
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
import argparse, json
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
assert t.columns == ["qid", "ik14", "smiles", "formula", "score", "in_pubchem", "in_coconut", "in_lotus"]  # FLAGS present
out = t.select("qid", "ik14", "smiles", score=pl.col("score").reverse().over("qid"))
new = pl.DataFrame({"qid": [0, 1], "ik14": ["W0", "W1"], "smiles": ["w", "x"], "score": [100.0, -100.0]})
pl.concat([out, new]).head(ROWS(out.height + 2)).write_parquet(args.out)
new.write_parquet(args.work / "written.parquet")
(args.work / "report.json").write_text(json.dumps({"weight": args.weight, "read_share_of_queries": READ,
                                                   "written": {"decoded_queries": 2}}))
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

    def run(rows: str, *extra: str, read: float = 1.0, compiler: bool = False) -> subprocess.CompletedProcess:
        body = f"ROWS = {rows}\nREAD = {read}\n" + SERVE
        if compiler:
            (release / "compile_cache.py").write_bytes(W1.with_name("compile_cache.py").read_bytes())
            body = "def main():\n" + textwrap.indent(body, "    ") + "\n"
        writer = package(tmp_path / "writer/src", {"casmi/__init__.py": "", "casmi/aligned/__init__.py": "",
                                                   "casmi/aligned/serve.py": body})
        return subprocess.run(
            [sys.executable, W1, "--release", release, "--source", writer, "--test", test, "--work", tmp_path / "work", *extra,
             "--", "--out", tmp_path / "submission.csv"],
            env={"PYTHONPATH": str(frozen)}, capture_output=True, text=True)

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


def test_a_stage_without_a_table_fails_the_run(trees):
    root, run = trees
    done = run("lambda n: 0")
    assert done.returncode != 0 and "no table to take answers from" in done.stderr
    assert not (root / "submission.csv").exists()


def test_a_failed_stage_fails_the_run(trees):
    root, run = trees
    done = run("lambda n: 1 / 0")
    assert done.returncode != 0 and not (root / "submission.csv").exists()


def test_a_stage_that_read_few_queries_fails_the_run(trees):
    root, run = trees
    done = run("lambda n: n", read=0.4)
    assert done.returncode != 0 and "read only 0.40 of the queries" in done.stderr
    assert not (root / "submission.csv").exists()


@pytest.fixture
def bootstrap(tmp_path, monkeypatch):
    for name in ("INPUT", "WORK", "TREE"):
        monkeypatch.setenv(f"CASMI_{name}", str(tmp_path / name.lower()))
    spec = importlib.util.spec_from_file_location("writer_bootstrap", BOOTSTRAP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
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
        assert run[1] == str(bootstrap.INPUT / "writer/compile_cache.py")
        assert run[run.index("--bias") + 1] == "-0.5"
        assert kwargs["env"]["CASMI_WRITER_COMPILER_OUT"] == str(bootstrap.WORK / "writer/compiler")
        return
    if compiler_mode == "restore":
        assert kwargs["env"]["CASMI_WRITER_COMPILER_ARCHIVE"] == str(bootstrap.INPUT / "archive")
    seam = run.index("--")
    assert run[run.index("--workers") + 1] == "3"
    # The writer's tree sits beside W1's, so its file-relative data root (casmi.cache.ROOT) is W1's tree too.
    source = Path(run[run.index("--source") + 1])
    assert source == bootstrap.TREE / "src-writer" and source.parents[0] == bootstrap.TREE
    submit = run[seam + 1:]
    assert submit[submit.index("--workers") + 1] == "3"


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
    assert Path(submit[submit.index("--sample") + 1]) == test.parent / "sample_submission.csv"
    if case != "commit":
        assert answered == test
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


def test_without_the_runtime_the_run_fails_before_installing_anything(bootstrap, monkeypatch):
    calls = []
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda args, **kwargs: calls.append(args))
    with pytest.raises(FileNotFoundError, match="casmi-torch.json"):
        bootstrap.install_runtime()
    assert calls == []


def test_the_writer_kernel_attaches_the_runtime_dataset():
    metadata = json.loads((BOOTSTRAP.parent / "kernel-metadata.json").read_text())
    assert "marvintmb/casmi-torch" in metadata["dataset_sources"]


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
