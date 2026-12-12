"""Fused, deterministic Triton kernels for the forward model, each a `torch.library.triton_op` with a CPU path.

Torch's compile caches (AOTAutograd, FX graph) identify a custom op by its name, not by the Python that launches its
kernels, so after an edit here a cached graph could still run the old kernels. Importing the package adds a digest
of its sources to torch's cache key tag, so an edit invalidates those entries.

The tag goes into the environment too (`TORCH_COMPILE_CACHE_KEY_TAG`, which torch reads at import), so Inductor's
compile workers, which never import this package, key what they cache alike. The autotune cache's key holds the tag:
with it set here alone, a worker saved each kernel's best config under the untagged key and this process looked it up
under the tagged one, so every warm process benchmarked every multi-config kernel again (~11 s a warm omni read;
data/tmp/omni2_20261121/ccache).
"""

import hashlib
import os
from pathlib import Path

import torch

_sources = b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
TAG = f"casmi-kernels-{hashlib.sha256(_sources).hexdigest()[:16]}"
if TAG not in torch.compiler.config.cache_key_tag:  # a child of a casmi process inherits it from the environment
    torch.compiler.config.cache_key_tag += TAG
os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] = torch.compiler.config.cache_key_tag
