"""Benign stdlib child processes only; no neural imports, models or queue actions."""
import importlib.util
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/v13/run_likelihood_diagnostic_finite.py'
SPEC = importlib.util.spec_from_file_location('_finite_likelihood_test', SCRIPT)
finite = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(finite)
MANIFEST = SCRIPT.parents[2] / 'data/tmp/alignment_likelihood_launch_readiness_20261016_v1/manifest.json'


def test_exact_manifest_and_expected_job_file_handoff(tmp_path):
    if not MANIFEST.exists():
        pytest.skip('local immutable launch packet absent')
    missing = tmp_path / 'missing.json'
    with pytest.raises(FileNotFoundError):
        finite.load_command(MANIFEST, missing)
    for payload in ({'job_id': 0, 'manifest_sha256': finite.MANIFEST_SHA256},
                    {'job_id': 123, 'manifest_sha256': 'wrong'}, {'job_id': '123'}):
        missing.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match='submitter job ID'):
            finite.load_command(MANIFEST, missing)
    missing.write_text(json.dumps({'job_id': 123, 'manifest_sha256': finite.MANIFEST_SHA256}))
    _, request, argv, job_id, job_sha = finite.load_command(MANIFEST, missing)
    assert request['coverage']['scored_sequences_required'] == 1818
    assert argv[argv.index('--queued-job-id') + 1] == '123' and job_id == 123
    assert job_sha == finite.sha(missing.read_bytes())
    bad = tmp_path / 'manifest.json'
    bad.write_text('{}')
    with pytest.raises(ValueError, match='reviewed immutable'):
        finite.load_command(bad, missing)


@pytest.fixture
def local_guard_sha(monkeypatch):
    """Exercise GNU timeout behavior independently of the frozen launch digest."""
    digest = finite.sha(finite.GUARD_PATH.read_bytes())
    monkeypatch.setattr(finite, 'GUARD_SHA256', digest)
    return digest


def test_guard_rejects_unreviewed_executable(tmp_path, monkeypatch):
    unreviewed = tmp_path / 'timeout'
    unreviewed.write_bytes(b'unreviewed fixture')
    monkeypatch.setattr(finite, 'GUARD_PATH', unreviewed)
    with pytest.raises(ValueError, match='reviewed GNU timeout executable changed'):
        finite.guard_command([sys.executable, '-B', '-c', 'pass'], time.monotonic() + 1.)


def run_child(tmp_path, code, validator=lambda _: {'status': 'fixture'}, **options):
    return finite.supervise([sys.executable, '-B', '-c', code], tmp_path / 'receipts', tmp_path / 'output',
        {'fixture_only': True}, validator, started=time.monotonic(), budget=2., grace=.2, **options)


@pytest.mark.usefixtures('local_guard_sha')
def test_successful_child_receipts_and_prospective_numerical_indeterminacy(tmp_path):
    result = run_child(tmp_path, "print('benign fixture')")
    assert result['conditional_tf_descriptive_admitted'] is True
    assert result['numerical_admission'].startswith('INDETERMINATE')
    assert result['full_cached_search_conclusion'] == 'indeterminate'
    assert result['attempts'] == 1 and result['retry_resume_downsize'] is False
    folder = tmp_path / 'receipts'
    assert 'benign fixture' in (folder / 'stdout.log').read_text()
    assert json.loads((folder / 'started.json').read_bytes())['numerical_admission'].startswith('INDETERMINATE')
    assert json.loads((folder / 'child_exit.json').read_bytes())['returncode'] == 0
    with pytest.raises(FileExistsError):
        run_child(tmp_path, "raise RuntimeError('must never rerun')")


@pytest.mark.usefixtures('local_guard_sha')
def test_failed_child_preserves_logs_and_does_not_admit_or_retry(tmp_path):
    result = run_child(tmp_path, "print('before failure', flush=True); raise RuntimeError('fixture')")
    assert result['status'] == 'failed_indeterminate' and result['child_returncode'] == 1
    assert result['completed_case_count'] is None and result['conditional_tf_descriptive_admitted'] is False
    assert 'before failure' in (tmp_path / 'receipts/stdout.log').read_text()


@pytest.mark.usefixtures('local_guard_sha')
def test_stubborn_timeout_is_killed_inside_budget_and_partial_data_preserved(tmp_path):
    output = tmp_path / 'output'
    code = f"import signal,time;from pathlib import Path;signal.signal(signal.SIGTERM,signal.SIG_IGN);p=Path({str(output)!r});p.mkdir();(p/'partial.txt').write_text('preserved');print('running',flush=True);time.sleep(30)"
    result = finite.supervise([sys.executable, '-B', '-c', code], tmp_path / 'receipts', output,
        {'fixture_only': True}, lambda _: pytest.fail('partial result cannot be admitted'),
        started=time.monotonic(), budget=.7, grace=.2)
    assert result['status'] == 'timed_out_indeterminate' and result['child_returncode'] < 0
    assert result['completed_case_count'] is None and result['elapsed_seconds'] < 2.
    assert (output / 'partial.txt').read_text() == 'preserved'
    assert result['output_files_present'] == []
    assert 'retained without recursive enumeration' in result['output_listing_scope']


def test_startup_budget_checked_before_child_spawn(tmp_path):
    marker = tmp_path / 'must-not-exist'
    result = finite.supervise([sys.executable, '-B', '-c', f"open({str(marker)!r},'w').write('bad')"],
        tmp_path / 'receipts', tmp_path / 'out', {}, lambda _: pytest.fail('not launched'),
        started=time.monotonic() - 5., budget=1., grace=.2)
    assert result['status'] == 'timed_out_indeterminate' and result['child_returncode'] is None
    assert not marker.exists()


@pytest.mark.usefixtures('local_guard_sha')
def test_zero_exit_without_valid_complete_bundle_is_indeterminate(tmp_path):
    result = run_child(tmp_path, 'pass', lambda _: (_ for _ in ()).throw(ValueError('no complete1818 bundle')))
    assert result['status'] == 'failed_indeterminate' and result['child_returncode'] == 0
    assert result['conditional_tf_descriptive_admitted'] is False


@pytest.mark.usefixtures('local_guard_sha')
def test_post_child_validator_deadline_cannot_admit_late_success(tmp_path):
    started = time.monotonic()
    with pytest.raises(TimeoutError, match='post-child validation budget'):
        finite.bounded_validation(lambda _: time.sleep(2.), tmp_path, started + .05)
    assert time.monotonic() - started < .5
    result = finite.supervise([sys.executable, '-B', '-c', 'pass'], tmp_path / 'receipts', tmp_path / 'out', {},
        lambda _: time.sleep(2.), started=time.monotonic(), budget=.5, grace=.1)
    assert result['status'] == 'timed_out_indeterminate' and result['child_returncode'] == 0
    assert result['conditional_tf_descriptive_admitted'] is False


def test_expected_job_handoff_wait_is_bounded_and_not_a_model_retry(tmp_path):
    path = tmp_path / 'job.json'
    started = time.monotonic()
    with pytest.raises(TimeoutError, match='startup5s'):
        finite.wait_for_job_file(path, started=started, max_wait=.04)
    assert time.monotonic() - started < .3
    ready = threading.Timer(.03, lambda: path.write_text('{"job_id":123}'))
    ready.start()
    try:
        finite.wait_for_job_file(path, started=time.monotonic(), max_wait=.3)
    finally:
        ready.join()
    assert path.exists()
    path.write_text('malformed')
    started = time.monotonic()
    finite.wait_for_job_file(path, started=started)
    assert time.monotonic() - started < .1  # No waiting/retry for present malformed handoff.


def test_independent_guard_kills_consumer_group_after_supervisor_is_killed(local_guard_sha):
    # The consumer inherits this pipe. EOF after killing its parent therefore
    # proves that the independently supervised consumer no longer holds it open.
    monitor_code = f"""
import importlib.util,subprocess,sys,time
spec=importlib.util.spec_from_file_location('finite_guard', {str(SCRIPT)!r})
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
f.GUARD_SHA256={local_guard_sha!r}
consumer=[sys.executable,'-B','-c',"import time;print('consumer_ready',flush=True);time.sleep(30)"]
subprocess.Popen(f.guard_command(consumer,time.monotonic()+.5),start_new_session=True)
time.sleep(30)
"""
    monitor = subprocess.Popen([sys.executable, '-B', '-c', monitor_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert monitor.stdout.readline() == b'consumer_ready\n'
        started = time.monotonic()
        monitor.kill()
        monitor.communicate(timeout=2.)
        assert time.monotonic() - started < 1.5
    finally:
        if monitor.poll() is None:
            monitor.kill()
            monitor.wait(timeout=1.)
