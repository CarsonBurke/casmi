import hashlib
import os
from pathlib import Path

import torch

_sources = b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
TAG = f"casmi-kernels-{hashlib.sha256(_sources).hexdigest()[:16]}"
if TAG not in torch.compiler.config.cache_key_tag:
    torch.compiler.config.cache_key_tag += TAG
os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] = torch.compiler.config.cache_key_tag
