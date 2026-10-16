"""Protocol helpers only; no model construction or execution."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    'temporal_profile', Path(__file__).parents[1] / 'scripts/v13/profile_temporal_decode.py')
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


def test_query_selection_is_first_last_first_supported_without_truth_selection():
    rows = [{'qid': i, 'status': state} for i, state in
            [(0, 'unsupported'), (1, 'supported'), (2, 'supported'), (3, 'unsupported')]]
    assert [q['qid'] for q in profile.selected_queries(rows)] == [1, 2, 1]


def test_manifest_digest_names_parsed_bytes_even_after_path_changes(tmp_path):
    path = tmp_path / 'manifest.json'
    path.write_text('{"first": 1}\n')
    old_digest = profile.digest(path)
    content, parsed_digest = profile.bound_json(path)
    path.write_text('{"second": 2}\n')
    assert content == {'first': 1} and parsed_digest == old_digest
    assert profile.digest(path) != parsed_digest


@pytest.mark.parametrize('rows', [[], [{'qid': 0, 'status': 'supported'}],
    [{'qid': 0, 'status': 'supported'}, {'qid': 0, 'status': 'supported'}]])
def test_selection_rejects_inadequate_or_duplicated_queries(rows):
    with pytest.raises(ValueError, match='distinct supported'):
        profile.selected_queries(rows)


def test_byte_parity_detects_signed_zero_and_nan_payload_and_dtype():
    left = np.array([0., np.nan], dtype=np.float32)
    assert profile.same_bytes(left, left.copy())
    negative_zero = left.copy()
    negative_zero[0] = -0.
    assert not profile.same_bytes(left, negative_zero)
    changed_nan = left.copy().view(np.uint32)
    changed_nan[1] += 1
    assert not profile.same_bytes(left, changed_nan.view(np.float32))
    assert not profile.same_bytes(left, left.astype(np.float64))


def test_source_binding_rejects_modified_and_escaped_paths(tmp_path):
    root = tmp_path / 'source'
    root.mkdir()
    source = root / 'entry.py'
    source.write_text('pass\n')
    binding = {'entry.py': profile.digest(source)}
    profile.verify_files(root, binding)
    source.write_text('raise RuntimeError\n')
    with pytest.raises(ValueError, match='source changed'):
        profile.verify_files(root, binding)
    outside = tmp_path / 'outside.py'
    outside.write_text('pass\n')
    with pytest.raises(ValueError, match='source changed'):
        profile.verify_files(root, {'../outside.py': profile.digest(outside)})
    with pytest.raises(ValueError, match='bindings required'):
        profile.verify_files(root, {})


def test_import_binding_requires_actual_runtime_module_bytes(monkeypatch, tmp_path):
    module = tmp_path / 'src/casmi/entry.py'
    module.parent.mkdir(parents=True)
    module.write_text('pass\n')
    monkeypatch.setattr(profile, 'sys', SimpleNamespace(modules={
        'casmi.entry': SimpleNamespace(__file__=str(module)),
        'external': SimpleNamespace(__file__='/irrelevant.py')}))
    bindings = {'src/casmi/entry.py': profile.digest(module)}
    profile.verify_imports(tmp_path, bindings)
    with pytest.raises(ValueError, match='unbound runtime import'):
        profile.verify_imports(tmp_path, {})
    module.write_text('raise RuntimeError\n')
    with pytest.raises(ValueError, match='unbound runtime import'):
        profile.verify_imports(tmp_path, bindings)


def test_actual_subprocess_accepts_relative_source_cli_and_reports_wrong_import(tmp_path):
    source = tmp_path / 'snapshot/src/casmi'
    source.mkdir(parents=True)
    init = source / '__init__.py'
    init.write_text('')
    manifest = tmp_path / 'sources.json'
    manifest.write_text(json.dumps({'src/casmi/__init__.py': profile.digest(init)}))
    script = str(Path(profile.__file__).resolve())
    code = '''import importlib.util,json,sys
import casmi
s=importlib.util.spec_from_file_location('profile',sys.argv[1])
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.verify_imports(sys.argv[2],json.loads(open(sys.argv[3]).read()))
'''
    args = [sys.executable, '-B', '-c', code, script, 'snapshot', 'sources.json']
    good = subprocess.run(args, cwd=tmp_path, env={'PYTHONPATH': 'snapshot/src'},
                          text=True, capture_output=True)
    assert good.returncode == 0, good.stderr
    other = tmp_path / 'other/casmi'
    other.mkdir(parents=True)
    (other / '__init__.py').write_text('')
    bad = subprocess.run(args, cwd=tmp_path, env={'PYTHONPATH': 'other'},
                         text=True, capture_output=True)
    assert bad.returncode != 0 and 'actual file=' in bad.stderr and 'frozen root=' in bad.stderr
