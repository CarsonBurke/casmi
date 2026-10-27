"""Capture compiler-provided source on both cache hits and compilation.

The caller supplies the pinned Torch GraphLowering class inside its admitted
execution process. This module imports no model/compiler and executes no source.
A captured program is evidence of supplied code, not proof of a completed model
call; the caller must bind successful fullgraph calls and outputs separately.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

_INSTALL_LOCK = threading.Lock()


class ProgramRecorder:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self._phase = None
        self._lock = threading.RLock()
        self._owner = threading.get_ident()
        self._failures = []

    def _check_owner(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError('compiler provenance callback/phase from a foreign thread')

    def assert_healthy(self):
        with self._lock:
            if self._failures:
                raise RuntimeError('compiler provenance failed: ' + '; '.join(self._failures))

    def fail(self, message):
        with self._lock:
            self._failures.append(message)

    @contextmanager
    def phase(self, name: str, metadata: dict):
        """Associate compiler callbacks with one prospectively identified caller."""
        with self._lock:
            self._check_owner()
            self.assert_healthy()
            if self._phase is not None:
                raise RuntimeError('overlapping compiler provenance phases')
            # Freeze values, never retain mutable caller metadata or tensors.
            self._phase = json.loads(json.dumps({'name': name, 'metadata': metadata}, allow_nan=False))
        try:
            yield
        finally:
            error = sys.exc_info()[1]
            with self._lock:
                self._phase = None
            if error is None:
                self.assert_healthy()
            elif self._failures:
                error.add_note('Compiler provenance also failed: ' + '; '.join(self._failures))

    def capture(self, source: str) -> None:
        try:
            self._capture(source)
        except BaseException as error:
            self.fail(f'{type(error).__name__}: {error}')
            # Torch's cache-load path catches OSError and treats it as a miss.
            # Recorder failures must not silently trigger a different compile.
            if isinstance(error, OSError):
                raise RuntimeError('compiler provenance storage failed') from error
            raise

    def _capture(self, source: str) -> None:
        self._check_owner()
        self.assert_healthy()
        if not isinstance(source, str) or not source:
            raise ValueError('compiler source must be nonempty text')
        encoded = source.encode()
        digest = hashlib.sha256(encoded).hexdigest()
        with self._lock:
            if self._phase is None:
                raise RuntimeError('compiler source outside an identified phase')
            path = self.directory / f'{digest}.py'
            if path.exists():
                if path.read_bytes() != encoded:
                    raise RuntimeError('compiled program source identity changed')
            else:
                with path.open('xb') as stream:
                    stream.write(encoded)
                    stream.flush()
                    os.fsync(stream.fileno())
            event = {**self._phase, 'source_sha256': digest, 'source_path': path.name,
                     'evidence': 'compiler supplied source; successful execution requires separate receipt'}
            # Persist the source before publishing its phase association.
            with (self.directory / 'events.jsonl').open('ab', buffering=0) as stream:
                value = (json.dumps(event, sort_keys=True, allow_nan=False) + '\n').encode()
                while value:
                    written = stream.write(value)
                    if not written:
                        raise OSError('short compiler provenance write')
                    value = value[written:]
                os.fsync(stream.fileno())
            fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


@contextmanager
def capture_programs(graph_lowering, directory: Path):
    """Install Torch's source observer without replacing another observer.

    The installed Torch version must separately be pinned and reviewed to call
    save_output_code on both cache load and compile paths. Directory contents are
    never interpreted as code, nor does counting trace directories prove routes.
    """
    # Cooperating recorder scopes serialize registration. Other components must
    # not mutate this observer concurrently; teardown detects observable changes.
    with _INSTALL_LOCK:
        if getattr(graph_lowering, 'save_output_code', None) is not None:
            raise RuntimeError('compiler source observer already installed')
        recorder = ProgramRecorder(directory)
        previous = graph_lowering.__dict__.get('save_output_code')
        had_attribute = 'save_output_code' in graph_lowering.__dict__
        hook = recorder.capture
        if getattr(graph_lowering, 'save_output_code', None) is not None:
            raise RuntimeError('compiler source observer changed during registration')
        graph_lowering.save_output_code = staticmethod(hook)
    try:
        yield recorder
    finally:
        error = sys.exc_info()[1]
        with _INSTALL_LOCK:
            if getattr(graph_lowering, 'save_output_code', None) is not hook:
                recorder.fail('compiler source observer changed; foreign observer preserved')
            elif had_attribute:
                graph_lowering.save_output_code = previous
            else:
                del graph_lowering.save_output_code
        if error is None:
            recorder.assert_healthy()
        elif recorder._failures:
            error.add_note('Compiler provenance also failed: ' + '; '.join(recorder._failures))
