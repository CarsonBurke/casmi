"""Generate two self-contained CPU preparation scripts. Offline packaging only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.discovery import mount_catalogue_io as io
from scripts.discovery.mount_catalogue_stage import GRAPH, PRESENCE, RESIDUAL, TARGET

KERNELS = {"presence": PRESENCE, "physical": GRAPH}
SOURCES = [
    "marvintmb/casmi-inverse-catalogue-v1",
    "marvintmb/casmi-isomers-morgan2",
    "marvintmb/casmi-isomers-index",
    RESIDUAL,
]
HEAD = '''"""Offline assembly of previously registered physical records. No test, query or labels."""

import hashlib
import os
import sys
import types

for pool in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[pool] = "1"


def source(name, pin, text):
    raw = text.encode()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("changed source " + name)
    module = types.ModuleType(name)
    sys.modules[name] = module
    module.__file__ = name + ".py"
    exec(compile(raw, module.__file__, "exec"), vars(module))


'''


def render(role):
    parts = ["mount_zstd", "mount_catalogue_io"]
    parts += ["mount_graph" if role == "physical" else "mount_catalogue_presence", "mount_catalogue_run"]
    code, pins = HEAD, {}
    for name in parts:
        body = Path(__file__).with_name(name + ".py").read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        text = body.decode()
        io.require("'''" not in text and "\r" not in text, "unsupported source delimiter")
        code += f"source({name!r}, {digest!r}, r'''{text}''')\n\n"
        pins[name] = digest
    code += f'if __name__ == "__main__":\n    sys.modules["mount_catalogue_run"].prepare("{role}")\n'
    return code.encode(), pins


def metadata(role):
    name = KERNELS[role]
    return dict(
        id=name,
        title=name.split("/")[1],
        code_file="prepare.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=False,
        enable_tpu=False,
        enable_internet=False,
        competition_sources=[],
        dataset_sources=SOURCES,
        kernel_sources=[],
        model_sources=[],
    )


def stage():
    io.signed(TARGET / "mount.json", io.MOUNT)
    out = TARGET / "prepare"
    io.require(not out.exists(), "existing prep scripts")
    with TemporaryDirectory(dir=TARGET.parent) as tmp:
        stage = Path(tmp) / "prepare"
        packed = {}
        for role in KERNELS:
            script, pins = render(role)
            folder = stage / role
            folder.mkdir(parents=True)
            config = json.dumps(metadata(role), sort_keys=True, indent=2).encode() + b"\n"
            compile(script, "prepare.py", "exec")
            (folder / "prepare.py").write_bytes(script)
            (folder / "kernel-metadata.json").write_bytes(config)
            packed[role] = dict(
                sources=pins,
                script=hashlib.sha256(script).hexdigest(),
                metadata=hashlib.sha256(config).hexdigest(),
            )
        (stage / "signatures.json").write_text(json.dumps(packed, sort_keys=True, indent=2) + "\n")
        print(json.dumps(packed))
        stage.rename(out)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    stage()
