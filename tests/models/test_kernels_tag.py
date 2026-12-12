import os
import subprocess
import sys

import torch

import casmi.models.kernels as kernels


def test_compile_workers_key_their_caches_with_the_processs_tag():
    assert kernels.TAG in torch.compiler.config.cache_key_tag
    assert os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] == torch.compiler.config.cache_key_tag
    child = ("import torch; t = torch.compiler.config.cache_key_tag; import casmi.models.kernels; "
             "print(t); print(torch.compiler.config.cache_key_tag)")
    out = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, check=True).stdout.split()
    assert out == [torch.compiler.config.cache_key_tag] * 2
