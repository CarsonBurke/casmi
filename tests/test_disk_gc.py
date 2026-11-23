import io
import json
import os
import re
import time
from pathlib import Path
from unittest.mock import ANY

import pytest

from casmi import disk

OLD = time.time() - 3 * 86400


@pytest.fixture
def data(tmp_path, monkeypatch):
    root = tmp_path / "data"
    (root / "tmp").mkdir(parents=True)
    monkeypatch.setattr(disk, "DATA", root)
    monkeypatch.setattr(disk, "REPO", tmp_path)
    monkeypatch.setattr(disk, "TMP", root / "tmp")
    monkeypatch.setattr(disk, "LOG", root / "tmp" / "disk_gc" / "log.jsonl")
    monkeypatch.setattr(disk, "RECENT_H", -1.0)  # a test's files are all new by their ctimes, which nothing sets back
    monkeypatch.setattr(disk, "live_jobs", lambda: [])
    monkeypatch.setattr(disk, "open_paths", lambda names=None: set())
    return root


def put(path, size, mtime=OLD):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)
    os.utime(path, (mtime, mtime))
    return path


def rel(path):
    """`path`'s name as references give it: from data/ on."""
    return "data/" + str(path.relative_to(disk.DATA))


def code_of(tmp_path, source):
    (tmp_path / "checkout" / "src").mkdir(parents=True, exist_ok=True)
    (tmp_path / "checkout" / "src" / "m.py").write_text(source)
    return disk.Code.scan([tmp_path / "checkout"])


def refs(jobs=None, opened=(), cited=(), links=(), code=None):
    return disk.References(jobs or {}, set(opened), set(cited), set(links), code or disk.Code())


def test_gc_deletes_each_named_target_nothing_keeps_whole_and_says_what_keeps_the_rest(data, tmp_path):
    t = data / "tmp"
    put(t / "done_20261101" / "a" / "w.npy", 2000)
    put(t / "live_20261120" / "run" / "w.npy", 2000)  # a live job names a file elsewhere in this entry
    put(t / "open_20261120" / "a" / "w.npy", 2000)  # a process holds a sibling open
    put(t / "rec_20261110" / "w.npy", 2000)  # cited
    put(t / "rec_20261110" / "kept" / "deep" / "x.npy", 2000)  # under a cited directory
    put(t / "rec_20261110" / "x.npy", 2000)  # beside a cited file, not cited: goes
    put(t / "fix_20261110" / "frozen" / "w.npy", 2000)  # code names the entry's directory
    put(t / "pack_20261110" / "tok.npy", 2000)  # a link elsewhere points to it
    put(t / "pin_20261110" / "deep" / "w.npy", 2000)
    (t / "pin_20261110" / disk.KEEP).touch()
    code = code_of(tmp_path, 'ROOT = Path("tmp/fix_20261110/frozen")\n')
    r = refs(jobs={rel(t / "live_20261120" / "inputs.parquet"): {7}}, opened={rel(t / "open_20261120" / "b.log")},
             cited={rel(t / "rec_20261110" / "w.npy"), rel(t / "rec_20261110" / "kept")},
             links={rel(t / "pack_20261110" / "tok.npy")}, code=code)
    targets = [t / "done_20261101", t / "live_20261120", t / "open_20261120" / "a", t / "rec_20261110" / "w.npy",
               t / "rec_20261110" / "kept" / "deep", t / "rec_20261110" / "x.npy", t / "fix_20261110",
               t / "pack_20261110", t / "pin_20261110" / "deep"]
    summary = disk.gc(targets, do=True, refs=r, out=io.StringIO())
    assert {p.name for p in targets if not p.exists()} == {"done_20261101", "x.npy"}
    assert summary["deleted"] == 4000
    kept = summary["kept"]
    assert kept[rel(t / "live_20261120")] == ["job 7"] and kept[rel(t / "fix_20261110")] == ["code"]
    assert kept[rel(t / "open_20261120" / "a")] == ["open"] and kept[rel(t / "pin_20261110" / "deep")] == [disk.KEEP]
    assert kept[rel(t / "rec_20261110" / "kept" / "deep")] == ["cited or linked above"]
    log = [json.loads(line) for line in disk.LOG.read_text().splitlines()]
    assert [e["path"] for e in log] == [rel(t / "done_20261101"), rel(t / "rec_20261110" / "x.npy")]


def test_gc_reads_the_live_jobs_again_and_keeps_what_changed_recently(data, monkeypatch):
    late = put(data / "tmp" / "late_20261101" / "w.npy", 2000).parent
    monkeypatch.setattr(disk, "live_jobs", lambda: [{"id": 9, "args": [str(late)], "cwd": "/"}])
    assert disk.gc([late], do=True, refs=refs(), out=io.StringIO())["kept"] == {rel(late): ["job 9"]}
    monkeypatch.setattr(disk, "live_jobs", lambda: [])
    monkeypatch.setattr(disk, "RECENT_H", 12.0)
    assert disk.gc([late], do=True, refs=refs(), out=io.StringIO())["kept"][rel(late)][0].startswith("changed 0.0 h")
    assert late.exists()


def test_gc_without_do_deletes_nothing_and_writes_nothing(data):
    p = put(data / "tmp" / "done_20261101" / "w.npy", 2000)
    summary = disk.gc([p.parent], do=False, refs=refs(), out=io.StringIO())
    assert p.exists() and summary["would_delete"] == 2000 and not disk.LOG.parent.exists()


def test_gc_takes_only_paths_below_data_x_and_not_its_own_log(data, tmp_path):
    put(data / "e2s" / "kmine" / "a.npy", 10)
    put(disk.LOG, 10)
    put(tmp_path / "elsewhere" / "a.npy", 10)
    for bad in (data / "tmp", data / "e2s", data, tmp_path / "elsewhere", disk.LOG, disk.LOG.parent):
        with pytest.raises(ValueError):
            disk.gc([bad], refs=refs(), out=io.StringIO())
    with pytest.raises(FileNotFoundError):
        disk.gc([data / "tmp" / "gone_20261101"], refs=refs(), out=io.StringIO())
    assert disk.gc([data / "e2s" / "kmine"], refs=refs(), out=io.StringIO())["would_delete"] == 10


def test_gc_deletes_a_superseded_or_garbage_store_that_code_names_only_by_its_family(data, monkeypatch):
    import rdkit

    here = data / "cache" / f"rdkit-{rdkit.__version__}"
    for name in ("edit_products_aaaaaaaaaaaa", "edit_products_bbbbbbbbbbbb", "metric_keys_s14"):
        put(here / name / "x.bin", 10)
    monkeypatch.setattr(disk, "current_stores", lambda roots: ({"edit_products_aaaaaaaaaaaa"}, []))
    code = disk.Code(literals={"metric_keys_s14"}, templates=[re.compile("edit_products_[^/]+?")])
    out = disk.gc([here / n for n in ("edit_products_aaaaaaaaaaaa", "edit_products_bbbbbbbbbbbb", "metric_keys_s14")],
                  refs=refs(code=code), out=io.StringIO())
    assert out["would_delete"] == 10 and set(out["kept"]) == {rel(here / "edit_products_aaaaaaaaaaaa"),
                                                                rel(here / "metric_keys_s14")}
    assert out["kept"][rel(here / "metric_keys_s14")] == ["code", "store named"]


def test_the_report_lists_the_entries_nothing_keeps_largest_first(data):
    t = data / "tmp"
    put(t / "small_20261101" / "a.npy", 10)
    put(t / "big_20261101" / "a.npy", 30)
    put(t / "pin_20261101" / "a.npy", 50)
    (t / "pin_20261101" / disk.KEEP).touch()
    rep = disk.tmp_report(refs())
    assert [r["path"] for r in rep["free"]] == [rel(t / "big_20261101"), rel(t / "small_20261101")]
    assert {r["line"]: (r["entries"], r["held"], r["free_bytes"]) for r in rep["lines"]}["pin"] == (1, 1, 0)


def test_a_job_keeps_what_its_scripts_name(data, tmp_path):
    t = rel(data / "tmp")
    script = tmp_path / "run.sh"
    script.write_text(f'W=${t}/bench_20261120/refit/whole\ncat "$W/rank"\nls tmp/toys_20261119/astra\n')
    job = {"id": 3, "args": ["bash", "run.sh"], "cwd": str(tmp_path), "context": None}
    assert {f"{t}/bench_20261120/refit/whole", f"{t}/toys_20261119/astra"} <= disk._job_paths(job)


def test_data_paths_reads_absolute_relative_and_data_relative_forms_but_not_other_tmp_dirs(data):
    t = rel(data / "tmp")
    text = f"{data}/tmp/a_20261101/x.npy and data/e2s/kmine2, tmp/b_20261102/y, /var/tmp/maint-probe/z"
    assert disk.data_paths(text) == {f"{t}/a_20261101/x.npy", "data/e2s/kmine2", f"{t}/b_20261102/y"}


def test_a_cache_store_is_current_superseded_named_an_alias_or_garbage(data, monkeypatch):
    import rdkit

    here = data / "cache" / f"rdkit-{rdkit.__version__}"
    for name in ("molstore_k3_f8192_aaaaaaaaaaaa", "molstore_k3_f8192_bbbbbbbbbbbb", "metric_keys_s14", "lost_store"):
        put(here / name / "x.bin", 10)
    (here / "molstore_k3_f8192_cccccccccccc").symlink_to("molstore_k3_f8192_aaaaaaaaaaaa")
    put(data / "cache" / "rdkit-2020.09.1" / "metric_keys_s14" / "x.bin", 10)
    monkeypatch.setattr(disk, "current_stores", lambda roots: ({"molstore_k3_f8192_aaaaaaaaaaaa"}, []))
    code = disk.Code(literals={"metric_keys_s14"})
    rows = {r["store"].removeprefix(f"rdkit-{rdkit.__version__}/"): r["status"] for r in disk.cache_report(refs(code=code), [])}
    assert rows == {"molstore_k3_f8192_aaaaaaaaaaaa": "current",
                    "molstore_k3_f8192_bbbbbbbbbbbb": "superseded by molstore_k3_f8192_aaaaaaaaaaaa in every checkout",
                    "molstore_k3_f8192_cccccccccccc": "alias", "metric_keys_s14": "named",
                    "lost_store": "garbage: no code names it", "rdkit-2020.09.1/metric_keys_s14": "garbage: another RDKit's"}


def test_code_names_literals_paths_in_prose_segments_and_f_string_templates(data, tmp_path):
    code = code_of(tmp_path, 'A = ROOT / "data/e2s/kmine2"\nB = CACHE / f"edit_products_{digest}"\nC = "kgroups_all"\n'
                             'D = f"{x}"\n"""Usage: build data/judge/pack_c2_v1 from the roster."""\n')
    assert code.names_path("data/e2s/kmine2") and not code.names_path("data/e2s/kmine")
    assert code.names("edit_products_35c3c894454e") and not code.names("edit_productz_1")
    assert code.names_path("data/e2s/kgroups_all")
    assert code.names_path("data/judge/pack_c2_v1") and code.names_path("data/judge")
    assert not code.names("anything")  # a template of no literal text names nothing
    judge = code_of(tmp_path, 'P = ROOT / f"data/judge/pack_{name}"\n')
    assert judge.names_path("data/judge/pack_np_dev_v1") and not judge.names_path("data/judge/other")


def test_a_placeholder_or_an_entry_cited_keeps_nothing_and_neither_does_an_entrys_own_note(data, tmp_path):
    t = rel(data / "tmp")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "AGENTS.md").write_text(f"Scratch lives in {t}/<topic>_<date>/, as {t}/ab_${{D}}/x.\n"
                                        f"See {t}/run_20261101 and {t}/run_20261101/picked/w.npy; data/e2s; data/e2s/k2.\n")
    put(data / "tmp" / "own_20261101" / "notes.md", 0).write_text(f"wrote {t}/own_20261101/big.npy\n")
    put(data / "tmp" / "own_20261101" / "run.sh", 0).write_text(f"cat {t}/run_20261101/script/w.npy {t}/own_20261101/x\n")
    cited, _ = disk._cited_and_linked([checkout])
    assert cited == {f"{t}/run_20261101/picked/w.npy", f"{t}/run_20261101/script/w.npy", "data/e2s/k2"}
    assert disk.data_paths(f"{t}/<topic>_<date>/ {t}/ab_${{D}}/x", partial=True) == {f"{t}/*", f"{t}/ab_*"}


def test_a_loose_template_names_nothing_and_a_dated_entry_is_kept_by_its_spelled_name_or_a_path_prefix(data, tmp_path):
    for name in ("kaggle_20261101", "kaggle_20261102", "other_20261101", "spelled_20261101", "x_20261101"):
        (data / "tmp" / name).mkdir()
    t = rel(data / "tmp")
    code = code_of(tmp_path, f'A = f"{{name}}_20261101"\nB = f"{t}/kaggle_{{day}}"\nC = "spelled_20261101"\n'
                             f'D = f"{t[5:]}/{{x}}_20261101"\nE = f"{t}/x_{{d}}"\n')
    assert not code.names("anything_20261101")
    assert set(refs(code=code).held_entries) == {"kaggle_20261101", "kaggle_20261102", "spelled_20261101"}


def test_a_job_keeps_what_its_words_name_however_spelled(data, tmp_path):
    t = data / "tmp"
    for name in ("eq_20261120", "rel_20261120", "deep_20261120", "var_20261120", "var_20261121", "free_20261120"):
        (t / name / "a").mkdir(parents=True)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "data").symlink_to(data)  # a checkout's data/ link
    (checkout / "inner.sh").write_text(f"cat {t}/deep_20261120/a\n")
    (checkout / "outer.sh").write_text("bash inner.sh\n")
    job = {"id": 5, "cwd": str(checkout), "context": None,
           "args": ["python", f"--out={t}/eq_20261120/a", f"{rel(t)}/rel_20261120/a", "bash", "outer.sh",
                    f"{t}/var_${{DAY}}"]}
    held = set(refs(jobs={p: {5} for p in disk._job_paths(job)}).held_entries)
    assert held == {"eq_20261120", "rel_20261120", "deep_20261120", "var_20261120", "var_20261121"}


def test_a_link_under_runs_keeps_its_target_but_one_within_its_own_entry_does_not(data, tmp_path):
    t = data / "tmp"
    put(t / "run_20261101" / "w.npy", 10)
    put(t / "self_20261101" / "w.npy", 10)
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "v1").symlink_to(t / "run_20261101")
    (t / "self_20261101" / "latest").symlink_to("w.npy")
    (t / "here").symlink_to(t)
    assert disk._cited_and_linked([])[1] == {rel(t / "run_20261101")}


def test_a_job_keeps_paths_in_its_environment_lists_suffixes_its_scripts_variables_and_entry_names(data, tmp_path):
    t = data / "tmp"
    names = ("env_20261120", "fp_20261120", "list_a_20261120", "list_b_20261120", "var_20261120", "word_20261120",
             "free_20261120")
    for name in names:
        (t / name / "a").mkdir(parents=True)
    checkout = tmp_path / "checkout"
    (checkout / "jobs").mkdir(parents=True)
    (checkout / "data").symlink_to(data)
    d = rel(t)
    (checkout / "jobs" / "run.sh").write_text(f'C={d}/var_20261120/a\nN=word_20261120\nls "$R/{d}/$N"\n')
    job = {"id": 8, "cwd": str(checkout), "context": None, "env": json.dumps({"KERNEL": f"{t}/env_20261120/a"}),
           "args": ["python", "--read", f"a2={d}/fp_20261120/a/ema.pt@fp16",
                    f"--ckpts={t}/list_a_20261120/a.pt,{t}/list_b_20261120/b.pt", "bash", "jobs/run.sh"]}
    held = set(refs(jobs={p: {8} for p in disk._job_paths(job)}).held_entries)
    assert held == set(names) - {"free_20261120"}


def test_live_jobs_adds_each_jobs_environment_and_recent_failures_from_mlqs_database(tmp_path, monkeypatch):
    import sqlite3
    import subprocess

    db = tmp_path / "mlq.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE jobs (id, state, cwd, args, env, context, updated_at)")
        c.execute("CREATE TABLE attempts (job_id, created_at)")
        c.execute("INSERT INTO attempts VALUES (1, 5), (1, 7)")
        now = int(time.time() * 1000)
        c.executemany("INSERT INTO jobs VALUES (?, ?, '/', '[]', ?, NULL, ?)",
                      [(1, "running", '{"A": "1"}', now), (2, "failed", '{"B": "2"}', now),
                       (3, "failed", "{}", now - 10 * 86400_000), (4, "succeeded", "{}", now)])
    status = {"jobs": [{"id": 1, "state": "running", "args": ["x"]}, {"id": 4, "state": "succeeded"}]}
    monkeypatch.setattr(disk, "MLQ_DB", db)
    monkeypatch.setattr(disk.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, json.dumps(status)))
    monkeypatch.delenv("MLQ_JOB_ID", raising=False)
    jobs = {j["id"]: j for j in disk.live_jobs()}
    assert set(jobs) == {1, 2} and jobs[1]["env"] == '{"A": "1"}' and jobs[1]["args"] == ["x"]
    assert jobs[1]["started_at"] == 7 and jobs[2]["started_at"] is None  # 2 never started: its scripts read as now
    monkeypatch.setenv("MLQ_JOB_ID", "2")  # gc run as job 2: what it names is what it was asked to check
    assert {j["id"] for j in disk.live_jobs()} == {1}


def test_a_job_reads_its_own_scripts_but_not_a_source_tree_through_them(data, tmp_path):
    t = data / "tmp"
    for name in ("ran_20261120", "src_20261120"):
        (t / name).mkdir()
    tree = tmp_path / ".worktrees" / "w"
    (tree / "src" / "pkg").mkdir(parents=True)
    (tree / "src" / "pkg" / "m.py").write_text('NAME = "src_20261120"\n')
    (tree / "run.sh").write_text("N=ran_20261120\npython src/pkg/m.py\n")
    job = {"id": 1, "cwd": str(tree), "context": None, "args": ["bash", "run.sh"]}
    assert set(refs(jobs={p: {1} for p in disk._job_paths(job)}).held_entries) == {"ran_20261120"}
    assert disk._is_code(tree / "src" / "pkg" / "m.py") and not disk._is_code(tree / "run.sh")


def test_what_a_job_writes_is_not_read_as_its_script(data, tmp_path):
    t = data / "tmp"
    for name in ("named_20261120", "listed_20261120", "later_20261120"):
        (t / name).mkdir()
    put(tmp_path / "out.txt", 0, OLD).write_text("listed_20261120\n")  # a report the job wrote, naming every entry
    os.utime(tmp_path / "out.txt", (OLD, OLD))  # older than the attempt: only the redirect tells it is an output
    (tmp_path / "late.json").write_text('{"x": "later_20261120"}')  # changed after the attempt started
    job = {"id": 1, "cwd": str(tmp_path), "context": None, "started_at": (time.time() - 60) * 1000,
           "args": ["bash", "-c", "python a.py named_20261120 > out.txt 2>&1; python b.py --json late.json"]}
    assert set(refs(jobs={p: {1} for p in disk._job_paths(job)}).held_entries) == {"named_20261120"}


def test_gc_keeps_a_store_a_current_alias_names(data, monkeypatch):
    import rdkit

    here = data / "cache" / f"rdkit-{rdkit.__version__}"
    put(here / "edit_products_aaaaaaaaaaaa" / "x.bin", 10)
    (here / "edit_products_bbbbbbbbbbbb").symlink_to("edit_products_aaaaaaaaaaaa")
    monkeypatch.setattr(disk, "current_stores", lambda roots: ({"edit_products_bbbbbbbbbbbb"}, []))
    r = refs(code=disk.Code(templates=[re.compile("edit_products_[^/]+?")]))
    out = disk.gc([here / "edit_products_aaaaaaaaaaaa"], refs=r, out=io.StringIO())
    assert out["kept"] == {rel(here / "edit_products_aaaaaaaaaaaa"): ["code", "store current"]}
    assert rel(here / "edit_products_aaaaaaaaaaaa") in disk._cited_and_linked([])[1]  # and the alias links to it


def test_gc_deletes_exactly_the_path_it_checked(data):
    t = data / "tmp"
    put(t / "keep_20261101" / "a.npy", 10)
    (t / "alias_20261101").symlink_to(t / "keep_20261101")
    put(t / "dot_20261101" / "b" / "c.npy", 10)
    disk.gc([t / "alias_20261101"], do=True, refs=refs(), out=io.StringIO())
    assert not (t / "alias_20261101").is_symlink() and (t / "keep_20261101" / "a.npy").exists()  # the link, not its target
    disk.gc([t / "dot_20261101" / "b" / ".."], do=True, refs=refs(), out=io.StringIO())
    assert not (t / "dot_20261101").exists()
    assert json.loads(disk.LOG.read_text().splitlines()[-1])["path"] == rel(t / "dot_20261101")


def test_gc_logs_a_target_it_could_delete_only_in_part_and_goes_on(data, monkeypatch):
    t = data / "tmp"
    put(t / "stuck_20261101" / "a.npy", 10)
    put(t / "next_20261101" / "a.npy", 10)
    real = disk.shutil.rmtree

    def rmtree(path, *a, **k):
        if "stuck" in str(path):
            (Path(path) / "a.npy").unlink()
            raise PermissionError("read-only")
        real(path, *a, **k)
    monkeypatch.setattr(disk.shutil, "rmtree", rmtree)
    out = disk.gc([t / "stuck_20261101", t / "next_20261101"], do=True, refs=refs(), out=io.StringIO())
    assert set(out["failed"]) == {rel(t / "stuck_20261101")} and not (t / "next_20261101").exists()
    log = [json.loads(line) for line in disk.LOG.read_text().splitlines()]
    assert [(e["path"], e["bytes"], "error" in e) for e in log] == [(rel(t / "stuck_20261101"), 10, True),
                                                                    (rel(t / "next_20261101"), 10, False)]


def test_a_compile_cache_is_kept_only_by_a_live_or_queued_job_an_open_file_or_a_keep_inside_it(data, tmp_path):
    t = data / "tmp"
    for name in ("inductor", "triton", "numba"):
        put(t / "bench_20261120" / "refit" / "compiler" / name / "k.so", 2000)
    put(t / "bench_20261120" / "refit" / "manifest.json", 100)
    put(t / "old_20261106" / "inductor" / "k.so", 2000)  # named as a cache: code and citations don't keep it
    put(t / "run_20261106" / "compiler" / "triton" / "k.so", 2000)  # a queued job names it
    put(t / "used_20261106" / "compiler" / "inductor" / "k.so", 2000)  # open
    put(t / "pin_20261106" / "compiler" / "inductor" / disk.KEEP, 0)
    put(t / "mixed_20261106" / "compiler" / "inductor" / "k.so", 2000)  # beside a model: not a cache
    put(t / "mixed_20261106" / "compiler" / "model.pt", 2000)
    compiler = t / "bench_20261120" / "refit" / "compiler"
    code = code_of(tmp_path, f'COMPILER = "{rel(compiler)}"\nOLD = "{rel(t / "old_20261106" / "inductor")}"\n')
    r = refs(jobs={rel(compiler / "numba"): {3}, rel(t / "run_20261106" / "compiler"): {4},
                   rel(t / "mixed_20261106" / "compiler" / "model.pt"): {3}},
             opened={rel(t / "used_20261106" / "compiler" / "inductor" / "k.so")},
             cited={rel(compiler), rel(t / "old_20261106" / "inductor" / "k.so")}, code=code)
    r.retryable = {3}  # failed: it may be retried, and would recompile
    targets = [compiler, t / "old_20261106" / "inductor", t / "run_20261106" / "compiler",
               t / "used_20261106" / "compiler", t / "pin_20261106" / "compiler", t / "mixed_20261106" / "compiler"]
    summary = disk.gc(targets, do=True, refs=r, out=io.StringIO())
    assert not compiler.exists() and not (t / "old_20261106" / "inductor").exists()
    assert (t / "bench_20261120" / "refit" / "manifest.json").exists()
    kept = summary["kept"]
    assert kept == {rel(t / "run_20261106" / "compiler"): ["job 4"], rel(t / "used_20261106" / "compiler"): ["open"],
                    rel(t / "pin_20261106" / "compiler"): [disk.KEEP], **{rel(t / "mixed_20261106" / "compiler"): ANY}}
    assert "job 3" in kept[rel(t / "mixed_20261106" / "compiler")]  # not a cache: the usual rules, a retryable job
    assert not disk.regenerable(t / "run_20261106") and not disk.regenerable(data / "cache")
