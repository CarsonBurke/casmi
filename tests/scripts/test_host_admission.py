"""The admission ledger scripts/host/gpuscope uses (`casmi_admission`), and gpuscope's rule. A fault here raises no
error: it oversubscribes host memory or VRAM (an OOM kill of another line's job), lets a newer job overtake an older
one for ever, or idles the card behind a share nobody holds."""
import importlib.machinery
import importlib.util
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import pytest

HOST = Path(__file__).resolve().parents[2] / "scripts/host"


def load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    loader.exec_module(module)
    return module


admission = load("casmi_admission", HOST / "casmi_admission.py")
gpuscope = load("gpuscope_under_test", HOST / "gpuscope")


def test_a_younger_job_waits_while_the_oldest_fits_and_a_dead_pid_frees_its_place(tmp_path):
    book = admission.Ledger(tmp_path)
    older = subprocess.Popen(["sleep", "60"])
    with book as s:
        s["waiting"]["000000000"], s["next"] = {"pid": older.pid, "since": time.time()}, 1
    got = []
    waiter = threading.Thread(target=lambda: got.append(admission.admit(
        book, {"pid": os.getpid(), "since": time.time()}, lambda s, t: ((lambda j: "main"), len(s["waiting"])),
        lambda n, _w: got.append(n), poll=0.02)))
    waiter.start()
    time.sleep(0.3)
    assert got and set(got) == {2}  # it fits, but so does the older job, which goes first
    older.kill()
    older.wait()
    waiter.join(5)
    assert got[-1] == "000000001"
    with book as s:
        assert s["running"]["000000001"]["pool"] == "main" and not s["waiting"]
    admission.release(book, "000000001")
    with book as s:
        assert not s["running"]


def queue(*jobs: dict) -> dict:
    return {"waiting": {f"{i:09d}": j for i, j in enumerate(jobs)}, "running": {}}


NOW = 10_000.0


@pytest.mark.parametrize(("head_waited", "head_fits", "starts"), [
    (60, False, "main"),  # backfill: the head can't start, so the younger job that fits does
    (60, True, None),  # the head fits: it goes first
    (admission.STARVE_S, False, None),  # the head has waited past the bound: nothing overtakes it
])
def test_backfill_is_bounded_by_the_heads_wait(head_waited, head_fits, starts):
    state = queue({"name": "head", "since": NOW - head_waited}, {"name": "small", "since": NOW})
    place = lambda j: "main" if j["name"] == "small" or head_fits else None  # noqa: E731
    assert admission.may_start(state, "000000001", place, NOW) == starts
    assert admission.may_start(state, "000000000", place, NOW) == ("main" if head_fits else None)



BUDGETS = {"mem": 18.0, "vram": 30.0}


def job(mem: float, vram: float = 0.0, unit: str = "new") -> dict:
    return {"mem": mem, "vram": vram, "unit": unit}


def readings(mem: tuple = (0.0, {}), vram: tuple = (0.0, {}), fixed_vram: float = 0.0) -> dict:
    return {"mem": (*mem, 0.0), "vram": (*vram, fixed_vram)}


def fits(new: dict, running: list[dict], seen: dict) -> bool:
    return gpuscope.decide(new, running, seen, BUDGETS)[0]


@pytest.mark.parametrize(("running", "seen", "largest", "too_big"), [
    ([job(10, unit="a")], readings(), 8, 8.5),  # declarations sum
    ([job(4, unit="a")], readings(mem=(9.0, {"a": 9.0})), 9, 9.5),  # a job over its declaration counts its use
    ([job(8, unit="a")], readings(mem=(5.0, {"a": 5.0})), 10, 10.5),  # under it, its declaration, counted once
    ([], readings(mem=(12.0, {})), 6, 6.5),  # memory the ledger cannot see (an old snapshot's job) counts
    ([job(5, unit="a")], readings(mem=(9.0, {"a": 3.0})), 7, 7.5),  # both together: 5 declared + 6 unseen
])
def test_host_admission_counts_declared_measured_and_unseen(running, seen, largest, too_big):
    assert fits(job(largest), running, seen) and not fits(job(too_big), running, seen)


def test_vram_binds_on_its_own_and_counts_other_processes():
    running = [job(2, vram=12, unit="a")]
    seen = readings(vram=(16.0, {"a": 10.0}))  # 6 GiB of the desktop and an agent's GPU test
    assert fits(job(2, vram=12), running, seen) and not fits(job(2, vram=12.5), running, seen)


def test_a_job_that_cannot_fit_runs_alone_once_only_what_never_leaves_remains():
    big = job(20)
    assert not fits(big, [job(1, unit="a")], readings())  # it waits for every admitted job
    assert not fits(big, [], readings(mem=(5.0, {})))  # and for jobs the ledger cannot see (an old snapshot's)
    assert fits(big, [], readings(mem=(0.1, {})))
    assert not fits(job(1), [job(20, unit="a")], readings())  # and nothing joins it
    display = readings(vram=(2.2, {}), fixed_vram=2.2)  # VRAM no job holds, which never leaves
    for vram in (29.0, 30.0, 40.0):  # under the budget but not beside the display, at it, and over it
        assert fits(job(1, vram=vram), [], display)
    assert not fits(job(1, vram=29), [], readings(vram=(6.0, {}), fixed_vram=2.2))  # an agent's GPU test holds 3.8
    assert not fits(job(15, vram=40), [], readings(mem=(4.0, {}), vram=(2.2, {}), fixed_vram=2.2))


def test_a_resource_declared_as_none_never_holds_a_job_back():
    assert fits(job(1, vram=0), [job(1, vram=29, unit="a")], readings(vram=(31.0, {"a": 28.8}), fixed_vram=2.2))


def test_the_card_reading_splits_what_never_leaves_from_other_jobs(monkeypatch):
    base = "/" + str(admission.USER_CGROUP.relative_to("/sys/fs/cgroup"))
    by = {f"{base}/app.slice/kitty.scope": 0.4, f"{base}/agents.slice/run-p1.scope": 3.0,
          f"{base}/mlq.slice/{gpuscope.SLICE}/casmi-gpu-7-1.scope": 6.0,
          f"{base}/mlq.slice/{gpuscope.SLICE}/casmi-gpu-8-1.scope": 5.0}
    monkeypatch.setattr(gpuscope.admission, "gpu_memory", lambda: (16.2, 31.8, by))
    used, mine, fixed = gpuscope.measure([job(4, vram=8, unit="casmi-gpu-7-1")])["vram"]
    assert (used, mine) == (16.2, {"casmi-gpu-7-1": 6.0})
    assert fixed == pytest.approx(16.2 - 14.4 + 0.4)  # what no process holds, and the desktop's


def test_unmeasured_resources_count_declarations_only():
    assert fits(job(8, vram=20), [job(10, vram=10, unit="a")], {"mem": None, "vram": None})
    assert not fits(job(9, vram=20), [job(10, vram=10, unit="a")], {"mem": None, "vram": None})





def test_more_workers_than_the_hosts_limit_need_the_leads_approval():
    """The lead's rule of 2026-11-23: 4 workers or fewer; more only with an explicit OK."""
    assert admission.over_limit("--threads", admission.MAX_WORKERS, None) is None
    assert "--lead-approved" in admission.over_limit("--threads", admission.MAX_WORKERS + 1, None)
    assert admission.over_limit("--cpus", 8, "quiet host, lead 14:10") is None


def test_a_job_granted_more_cpus_than_the_limit_runs_on_the_limit():
    """mlq may grant more (a direct --cpus 8, or the grant it doubles for a starved command): the job is narrowed to
    MAX_WORKERS CPUs, which everything it execs inherits, with its grant and pools; an approved job keeps them."""
    set_to = []
    env = {"MLQ_CPUS": "8", "OMP_NUM_THREADS": "8", "POLARS_MAX_THREADS": "2", "OTHER": "8"}
    granted = admission.clamp_cpus(env, getaffinity=lambda pid: set(range(8)),
                                   setaffinity=lambda pid, cpus: set_to.append(list(cpus)))
    assert granted == "8 CPUs, grant 8" and set_to == [[0, 1, 2, 3]]
    assert env == {"MLQ_CPUS": "4", "OMP_NUM_THREADS": "4", "POLARS_MAX_THREADS": "2", "OTHER": "8"}
    within = {"MLQ_CPUS": "2.5"}  # a fractional quota over a wide cpuset: narrowed CPUs, the quota kept
    assert admission.clamp_cpus(within, getaffinity=lambda pid: set(range(24)), setaffinity=lambda *a: None)
    assert within == {"MLQ_CPUS": "2.5"}
    wide = {"MLQ_CPUS": "8"}  # a grant above the limit on a narrower cpuset still says the limit
    assert admission.clamp_cpus(wide, getaffinity=lambda pid: {0}, setaffinity=lambda *a: 1 / 0) == "1 CPUs, grant 8"
    assert wide == {"MLQ_CPUS": "4"}
    small = {"MLQ_CPUS": "4"}
    assert admission.clamp_cpus(small, getaffinity=lambda pid: {0, 1, 2, 3}, setaffinity=lambda *a: 1 / 0) is None
    approved = {"MLQ_CPUS": "8", admission.APPROVAL: "lead ok"}
    assert admission.clamp_cpus(approved, getaffinity=lambda pid: set(range(8)), setaffinity=lambda *a: 1 / 0) is None
    assert approved["MLQ_CPUS"] == "8"


def test_gpuscope_under_controlled_admission_runs_the_command_on_the_limit():
    if (cap := admission.own_cap()) is None:
        pytest.skip("not in a capped scope (the suite runs in a cpujob)")
    env = {"PATH": "/usr/bin:/bin", "MLQ_ADMISSION": "controlled", "MLQ_CPUS": "8", "OMP_NUM_THREADS": "8"}
    out = subprocess.run([str(HOST / "gpuscope"), "--mem", f"{cap // 2 ** 20}M", "--vram", "0", "--", "python3", "-c",
                          "import os; print(os.environ['MLQ_CPUS'], os.environ['OMP_NUM_THREADS'], "
                          "len(os.sched_getaffinity(0)))"], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    mlq_cpus, omp, cpus = out.stdout.split()
    assert (mlq_cpus, omp) == ("4", "4") and int(cpus) <= admission.MAX_WORKERS
    assert "worker limit" in out.stderr


def test_no_script_submits_more_cpus_than_the_hosts_limit():
    """A literal mlq `--cpus` above MAX_WORKERS in a script bypasses cpujob's and snap_submit's check (coupling_submit.sh
    asked 12, the fcp and fragment-pooling submitters 8, until 2026-11-23)."""
    root = HOST.parents[1]
    pattern = re.compile(r"""--cpus['"]?(?:,|\s|=)\s*['"]?(\d+(?:\.\d+)?)""")
    wide = [f"{p.relative_to(root)}:{n}" for d in ("scripts", "src") for p in sorted((root / d).rglob("*"))
            if p.is_file() and p.suffix in ("", ".py", ".sh") and p.name != "casmi_admission.py"
            for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1)
            if any(float(m) > admission.MAX_WORKERS for m in pattern.findall(line))]
    assert not wide, f"--cpus above {admission.MAX_WORKERS}: use cpujob or snap_submit, or get the lead's OK: {wide}"


CPUS_BOUNDED = {  # an mlq --cpus from a variable, and where it is held to the host's limit
    "scripts/host/cpujob": "--threads over MAX_WORKERS is refused (admission.over_limit)",
    "scripts/omni/snap_submit.py": "--cpus over MAX_WORKERS is refused (admission.over_limit)",
    "scripts/bench/refit_evidence_run.py": "--workers choices 1-4",
    "scripts/ranker/queue.sh": "job() refuses cpus over 4",
}


def test_an_mlq_cpus_from_a_variable_is_bounded_where_it_is_set():
    """A variable --cpus hides its value from the literal check above: scripts/ranker/queue.sh asked 5 and 6 through
    job()'s argument until 2026-11-23. Each one must be bounded, and listed here with how."""
    root = HOST.parents[1]
    literal = re.compile(r"""--cpus['"]?(?:,|\s|=)\s*['"]?\d""")
    named = re.compile(r"""--cpus(?:['"],|\s|=)\s*['"]?(?:\$|f["']|str\(|[A-Za-z_])""")  # a list item, or a flag
    found = {str(p.relative_to(root)) for d in ("scripts", "src") for p in sorted((root / d).rglob("*"))
             if p.is_file() and p.suffix in ("", ".py", ".sh") and p.name != "casmi_admission.py"
             and any(named.search(line) and not literal.search(line) and "mlq" in text
                     for text in [p.read_text(errors="replace")] for line in text.splitlines()
                     if not line.lstrip().startswith("#"))}
    assert found - CPUS_BOUNDED.keys() == set(), "bound each variable --cpus to MAX_WORKERS and list it in CPUS_BOUNDED"



def test_a_job_queued_without_mlqs_memory_is_refused_at_its_start(tmp_path):
    """23741's family queued `mlq submit -- gpuscope --mem 4G ...`: gpuscope's --mem was no admission, and mlqd capped
    and charged the job its 24G default."""
    assert admission.undeclared(4096, 4 * 2 ** 30) is None
    assert admission.undeclared(4096, int(4.5 * 2 ** 30)) is None  # a margin over the command's own cap
    assert admission.undeclared(4096, 20 * 2 ** 30) is None  # declared to mlq, if generously: mlq's to charge
    assert admission.undeclared(24 * 1024, 24 * 2 ** 30) is None  # a job that declares mlq's default itself
    assert "--memory" in admission.undeclared(4096, 24 * 2 ** 30)
    assert "--memory" in admission.undeclared(4096, None)
    (tmp_path / "memory.max").write_text("max\n")
    assert admission.own_cap(tmp_path) is None
    (tmp_path / "memory.max").write_text("1073741824\n")
    assert admission.own_cap(tmp_path) == 2 ** 30


SUBMIT_PASSES_THROUGH = {  # their mlq options come from the caller, who must declare --memory (checked there)
    "scripts/bench/incumbent_budget.py": "refuses a submit command without --memory",
    "scripts/omni/snap_submit.py": "--memory-max is required and becomes --memory",
    "scripts/e2s/submit.sh": "refuses options without --memory",
}


def _mlq_submits(path: Path):
    """The mlq submit commands in `path`: each Python list holding "mlq", "submit" (with its source), and each shell
    command line (continuations joined) that runs `mlq submit`."""
    import ast

    text = path.read_text(errors="replace")
    if path.suffix == ".py" or text.startswith("#!/usr/bin/env -S python") or text.startswith("#!/usr/bin/env python"):
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return
        for node in ast.walk(tree):
            if isinstance(node, ast.List):
                consts = [e.value for e in node.elts if isinstance(e, ast.Constant)]
                if consts[:2] == ["mlq", "submit"]:
                    yield ast.get_source_segment(text, node) or ""
    elif path.suffix == ".sh":
        for line in re.sub(r"\\\n", " ", text).splitlines():
            if re.search(r"(^|[\s$(])mlq submit\b", line) and not line.lstrip().startswith("#"):
                yield line


def test_every_mlq_submit_declares_memory():
    """mlqd caps and charges a job given no --memory at its 24G default (config.toml), which holds every start behind
    it on a host with 11-18G available."""
    root = HOST.parents[1]
    bare, seen = [], 0
    for d in ("scripts", "src"):
        for p in sorted((root / d).rglob("*")):
            rel = str(p.relative_to(root))
            if p.is_file() and p.suffix in ("", ".py", ".sh") and rel not in SUBMIT_PASSES_THROUGH:
                cmds = list(_mlq_submits(p))
                seen += len(cmds)
                bare += [rel for cmd in cmds if "--memory" not in cmd]
    assert seen >= 12, f"the scan found only {seen} mlq submit commands: it has stopped reading them"
    assert not bare, f"mlq submit without --memory: {sorted(set(bare))}"


def test_pmon_reads_each_processs_sm_share_with_no_kernel_as_zero():
    import importlib.machinery, importlib.util
    from pathlib import Path as _P
    path = _P(__file__).resolve().parents[2] / "scripts/host/casmi_admission.py"
    loader = importlib.machinery.SourceFileLoader("casmi_admission_t", str(path))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("casmi_admission_t", loader))
    loader.exec_module(mod)
    text = ("# gpu         pid   type     sm    mem    enc    dec    jpg    ofa    command \n"
            "# Idx           #    C/G      %      %      %      %      %      %    name \n"
            "    0     766831   C+G      -      -      -      -      -      -    celluloid\n"
            "    0    2022755     C     75     56      -      -      -      -    python\n"
            "    0    2022755     G      5      1      -      -      -      -    python\n")
    assert mod.parse_pmon(text) == {766831: 0.0, 2022755: 80.0}
