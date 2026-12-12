"""`casmi.kernels`' sources digest in torch's compile cache key tag, which a process's compile workers must share."""

import os
import subprocess
import sys

import torch

import casmi.kernels as kernels


def test_compile_workers_key_their_caches_with_the_processs_tag():
    """Inductor's compile workers never import `casmi.kernels`; they read the tag from the environment they inherit.
    A child that imports the package again keeps one copy of it."""
    assert kernels.TAG in torch.compiler.config.cache_key_tag
    assert os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] == torch.compiler.config.cache_key_tag
    child = ("import torch; t = torch.compiler.config.cache_key_tag; import casmi.kernels; "
             "print(t); print(torch.compiler.config.cache_key_tag)")
    out = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, check=True).stdout.split()
    assert out == [torch.compiler.config.cache_key_tag] * 2
