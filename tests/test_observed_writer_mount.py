"""Exercise the private delivery contract before locking deployment bytes."""

import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest

from scripts.discovery import observed_writer_stage as stage


@pytest.mark.slow(reason="Authenticates all mounted modules and offline wheels in a clean interpreter")
def test_isolated_writer_mount():
    with TemporaryDirectory(dir=stage.ROOT) as tmp:
        work = stage.Path(tmp)
        root = work / "release"
        report = stage.build(root)
        stage.delivery.write(root / "release.json", report)
        seal = stage.digest(root / "release.json")
        check = """import runpy,sys
from pathlib import Path
m = runpy.run_path('scripts/discovery/observed_writer_mount.py')
root = Path(sys.argv[1])
m['install'].__globals__['RELEASE'] = root / 'release'
service,folder,pins,cmd = m['install'](root,sys.argv[2])
assert pins['writer']=='external'
from scripts.discovery import analog_memory_portable_plan
from scripts.discovery import observed_writer_records
assert hasattr(observed_writer_records, '_literal')
assert hasattr(service.completion, 'propose') and hasattr(service.parent, 'propose')
"""
        subprocess.run([sys.executable, "-I", "-c", check, str(work), seal], check=True)
