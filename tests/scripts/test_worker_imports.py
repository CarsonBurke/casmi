"""A per-structure cache's worker imports only what unpickling its task needs: the task's module and `casmi.cache`.
None of those may import torch, which costs every worker about half a GB and seconds before its first molecule
(`scripts/servefast/worker_cost.py`)."""

import pickle
import subprocess
import sys

import pytest

from casmi import chem, graph_records, molgraph
from casmi.cache import FingerprintCache
from casmi.inverse import data, fingerprint

TASKS = {"fp": (data._fp_chunk, {}), "morgan": (chem._morgan_bits_chunk, {"val_dtype": None})}


@pytest.mark.parametrize("name", [*TASKS, "featurise"])
def test_worker_task_imports_no_torch(name, tmp_path):
    if name == "featurise":  # every shared structure store's (`casmi.structure.featurise.ensure`'s) task
        from casmi.structure import featurise

        task = featurise._task
    else:
        fn, kw = TASKS[name]
        task = FingerprintCache(tmp_path / name, fn, **kw).compute_chunk  # what `rows` hands its pool
    probe = "import pickle, sys; pickle.loads(sys.stdin.buffer.read()); sys.exit('torch' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", probe], input=pickle.dumps(task))
    assert done.returncode == 0, f"unpickling {name}'s task imports torch"


def test_moved_records_are_the_torch_free_modules():
    assert molgraph.encode is graph_records.encode and molgraph.record_from_drawn is graph_records.record_from_drawn
    assert data._fp_chunk is fingerprint._fp_chunk and data.fp_cache is fingerprint.fp_cache
