import hashlib
import json
import threading
from contextlib import suppress

import pytest

from casmi.studies.compiled_provenance import capture_programs


def test_cache_and_compile_callbacks_preserve_source_phase_and_identity(tmp_path):
    class Compiler:
        save_output_code = None
    metadata = {'checkpoint': 'frozen-v2', 'input': 'fixed-shape'}
    with capture_programs(Compiler, tmp_path / 'programs') as recorder:
        with recorder.phase('baseline', metadata):
            metadata['checkpoint'] = 'mutated caller'
            Compiler.save_output_code('baseline_source = 1\n')
        with recorder.phase('layout-cache-hit', {'checkpoint': 'frozen-v2'}):
            Compiler.save_output_code('baseline_source = 1\n')
        with recorder.phase('candidate', {'checkpoint': 'frozen-v3'}):
            Compiler.save_output_code('candidate_source = 2\n')
    events = [json.loads(line) for line in (tmp_path / 'programs/events.jsonl').read_text().splitlines()]
    assert [e['name'] for e in events] == ['baseline', 'layout-cache-hit', 'candidate']
    assert events[0]['metadata']['checkpoint'] == 'frozen-v2'
    assert events[0]['source_sha256'] == events[1]['source_sha256']
    assert len(list((tmp_path / 'programs').glob('*.py'))) == 2
    for event in events:
        data = (tmp_path / 'programs' / event['source_path']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == event['source_sha256']
    assert Compiler.save_output_code is None


def test_failed_call_retains_supplied_code_without_claiming_execution(tmp_path):
    class Compiler:
        save_output_code = None
    with (pytest.raises(ValueError, match='model failed'),
          capture_programs(Compiler, tmp_path / 'programs') as recorder,
          recorder.phase('candidate', {})):
        Compiler.save_output_code('never_execute_this = True\n')
        raise ValueError('model failed')
    assert Compiler.save_output_code is None
    event = json.loads((tmp_path / 'programs/events.jsonl').read_text())
    assert 'successful execution requires separate receipt' in event['evidence']
    assert 'execution_complete' not in event


def test_unattributed_or_overlapping_callbacks_fail_and_existing_observer_survives(tmp_path):
    class Compiler:
        save_output_code = None
    with (pytest.raises(RuntimeError, match='outside'),
          capture_programs(Compiler, tmp_path / 'unattributed'), suppress(RuntimeError)):
        Compiler.save_output_code('x = 1')
    with capture_programs(Compiler, tmp_path / 'programs') as recorder:
        with recorder.phase('first', {}):
            with pytest.raises(RuntimeError, match='overlapping'), recorder.phase('second', {}):
                pytest.fail('entered overlapping phase')
            Compiler.save_output_code('x = 1')
        installed = Compiler.save_output_code
        with (pytest.raises(RuntimeError, match='already installed'),
              capture_programs(Compiler, tmp_path / 'duplicate')):
            pytest.fail('replaced observer')
        assert Compiler.save_output_code is installed
    assert not (tmp_path / 'duplicate').exists()


def test_source_is_never_executed_and_output_cannot_be_overwritten(tmp_path):
    class Compiler:
        save_output_code = None
    path = tmp_path / 'programs'
    with capture_programs(Compiler, path) as recorder, recorder.phase('cache-hit', {}):
        Compiler.save_output_code("raise RuntimeError('must never execute')\n")
    with pytest.raises(FileExistsError), capture_programs(Compiler, path):
        pytest.fail('overwrote source packet')
    assert Compiler.save_output_code is None


def test_foreign_thread_callback_is_rejected_and_latches_failure(tmp_path):
    class Compiler:
        save_output_code = None
    errors = []
    def foreign():
        try:
            Compiler.save_output_code('foreign = True')
        except RuntimeError as error:
            errors.append(str(error))
    with (pytest.raises(RuntimeError, match='foreign thread'),
          capture_programs(Compiler, tmp_path / 'programs') as recorder,
          recorder.phase('owned', {})):
        thread = threading.Thread(target=foreign)
        thread.start()
        thread.join(timeout=2)
        assert not thread.is_alive()
    assert errors and 'foreign thread' in errors[0]
    assert not (tmp_path / 'programs/events.jsonl').exists()
    assert Compiler.save_output_code is None


def test_observer_replacement_is_detected_without_clobbering_it(tmp_path):
    class Compiler:
        save_output_code = None
    def foreign(source):
        raise AssertionError('foreign observer must not be called')
    with (pytest.raises(RuntimeError, match='foreign observer preserved'),
          capture_programs(Compiler, tmp_path / 'programs')):
        Compiler.save_output_code = staticmethod(foreign)
    assert Compiler.save_output_code is foreign


def test_storage_error_cannot_be_swallowed_as_a_torch_cache_miss(tmp_path, monkeypatch):
    from casmi.studies import compiled_provenance
    class Compiler:
        save_output_code = None
    swallowed = []
    def fail_fsync(fd):
        raise OSError('disk error')
    monkeypatch.setattr(compiled_provenance.os, 'fsync', fail_fsync)
    with (pytest.raises(RuntimeError, match='storage failed'),
          capture_programs(Compiler, tmp_path / 'programs') as recorder,
          recorder.phase('cache-hit', {})):
        try:
            Compiler.save_output_code('source = 1')
        except OSError:
            swallowed.append(True)
    assert not swallowed
    assert Compiler.save_output_code is None


def test_swallowed_callback_failure_is_still_refused_at_phase_completion(tmp_path, monkeypatch):
    from casmi.studies import compiled_provenance
    class Compiler:
        save_output_code = None
    def fail_fsync(fd):
        raise OSError('disk error')
    monkeypatch.setattr(compiled_provenance.os, 'fsync', fail_fsync)
    with (pytest.raises(RuntimeError, match='provenance failed'),
          capture_programs(Compiler, tmp_path / 'programs') as recorder,
          recorder.phase('cache-hit', {}), suppress(RuntimeError)):
        Compiler.save_output_code('source = 1')
