"""A refit CPU stage started inside a cpujob stays in the job's cgroup; outside one it gets its own capped scope."""

from scripts.bench import refit_evidence_run as run


def test_cpu_stage_runs_in_the_cpujob_scope(monkeypatch):
    monkeypatch.setattr(run, "in_job_scope", lambda: True)
    command = run.scoped("scripts.bench.refit_rank", "guide", memory_max="12G")
    assert command[0] == "env" and "systemd-run" not in command


def test_cpu_stage_outside_a_cpujob_gets_a_capped_scope(monkeypatch):
    monkeypatch.setattr(run, "in_job_scope", lambda: False)
    command = run.scoped("scripts.bench.refit_rank", "guide", memory_max="12G")
    assert command[:3] == ["systemd-run", "--user", "--scope"] and "--property=MemoryMax=12G" in command


def test_gpu_stage_keeps_gpuscope_inside_a_cpujob(monkeypatch):
    monkeypatch.setattr(run, "in_job_scope", lambda: True)
    command = run.scoped("scripts.bench.refit_panel_forward", "score", gpu=True, memory_max="6G", vram=4.0)
    assert command[0] == str(run.GPUSCOPE)


def test_in_job_scope_reads_the_job_scope(monkeypatch, tmp_path):
    cgroup = tmp_path / "cgroup"
    real = run.Path

    def path(p, *rest):
        return cgroup if str(p) == "/proc/self/cgroup" else real(p, *rest)

    monkeypatch.setattr(run, "Path", path)
    cgroup.write_text("0::/user.slice/user-1000.slice/user@1000.service/agents.slice/agents-casmi.slice/"
                      "cpujob-ranker-np-rank-1-f8.scope\n")
    assert run.in_job_scope()
    cgroup.write_text("0::/user.slice/user-1000.slice/user@1000.service/mlqueue.slice/mlq-23021-18201-4f600ec5.scope\n")
    assert run.in_job_scope()
    cgroup.write_text("0::/user.slice/user-1000.slice/user@1000.service/agents.slice/run-p1-i2.scope\n")
    assert not run.in_job_scope()

