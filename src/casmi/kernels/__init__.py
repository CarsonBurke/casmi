"""Fused, deterministic Triton kernels for the forward model, each a `torch.library.triton_op` with a CPU path.

Torch's compile caches (AOTAutograd, FX graph) identify a custom op by its name, not by the Python that launches its
kernels, so after an edit here a cached graph could still run the old kernels. Importing the package adds a digest
of its sources to torch's cache key tag, so an edit invalidates those entries.
"""

import hashlib
from pathlib import Path

import torch

_sources = b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
torch.compiler.config.cache_key_tag += f"casmi-kernels-{hashlib.sha256(_sources).hexdigest()[:16]}"
