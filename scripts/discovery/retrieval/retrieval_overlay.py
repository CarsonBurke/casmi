"""Self-contained Duplex runtime and read-only inverse mount for the production gate."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import deployment_inverse_overlay as parent
from scripts.discovery import observed_issue, observed_runtime
from scripts.discovery import retrieval_amplitude as amplitude
from scripts.discovery import retrieval_production as production
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = production.ROOT


def render():
    """Preserve the original scoring and serving primitives byte for byte."""
    code = observed_runtime.render()
    require(hashlib.sha256(code.encode()).hexdigest() == parent.RUNTIME, "changed baseline runtime")
    marker = inspect.getsource(observed_runtime.restore)
    start = marker.index("    # The catalogue arm")
    end = marker.index("    expected =")
    constructor = """
    with torch.device("meta"):
        model = Duplex("joint", hidden=2048)
        model.query = nn.Linear(2048,1024)
        model.structure = nn.Sequential(
            nn.Linear(BITS,1024), nn.LayerNorm(1024), Residual(1024), nn.LayerNorm(1024)
        )
"""
    head = (
        inspect.getsource(amplitude.compress)
        + "\n\nclass Duplex(Inverse):\n"
        + inspect.getsource(amplitude.Duplex.project)
    )
    require(code.count(marker) == 1, "ambiguous restore")
    rendered = code.replace(marker, head + "\n" + marker[:start] + constructor + marker[end:]).encode()
    compile(rendered, "runtime.py", "exec")
    return rendered


def install(stage, pin):
    stage = Path(stage).absolute()
    target = stage / "inverse.pt"
    require(
        stage.is_dir()
        and stage.resolve() == stage
        and not target.exists()
        and not target.is_symlink()
        and not stage.is_relative_to(production.FIT.absolute()),
        "unsafe mount",
    )
    doc = read_receipt(production.FIT / "receipt.json", pin)
    require(
        doc["contract"] == production.contract()
        and doc["model"]["steps"] == 3336
        and doc["model"]["parameters"] == production.PARAMETERS,
        "wrong trajectory",
    )
    path = production.FIT / "duplex.pt"
    signature, size = doc["weights"], doc["bytes"]
    ancestry = dict(
        **production.reference.deployment_menu_input.POLICY,
        schema="casmi.deployment.duplex-overlay.v1",
        arm="duplex",
        fit=pin,
        donor=doc["contract"]["control"]["donor"],
        sources=doc["sources"],
        reader=digest(production.__file__),
        installer=digest(__file__),
        runtime=hashlib.sha256(render()).hexdigest(),
        weights=signature,
        bytes=size,
    )
    parent._publish(path, target, signature, size)
    return signature, ancestry


@torch.inference_mode()
def verify(pin):
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        code = stage / "runtime.py"
        code.write_bytes(render())
        runtime = observed_runtime.module(code)
        sparse, packed = parent._fixture()
        stamp, ancestry = install(stage, pin)
        first = production.load(pin)
        second = runtime.restore(stage / "inverse.pt", stamp)
        a, b = first.state_dict(), second.state_dict()
        require(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), "state mismatch")
        packed = packed.cuda()
        shifts = torch.arange(7, -1, -1, device="cuda").byte()
        layout = SimpleNamespace(offsets=np.arange(len(sparse[0])))
        result = {}
        for model, module in ((first, observed_issue), (second, runtime)):
            query = module.encode(model, sparse, layout)
            candidate = model.candidate(module.refit.unpack(packed, shifts).float())
            score = module._projection(query, model, packed, shifts, True)
            current = dict(
                query=sha(query.cpu().numpy()),
                candidate=sha(candidate.cpu().numpy()),
                scores=sha(score.cpu().numpy()),
            )
            require(
                (not result or current == result) and torch.isfinite(score).all().item(),
                "portable projections changed",
            )
            result = current
        return dict(ancestry=ancestry, shape=list(score.shape), tensors=len(a), **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    with usage.Scope() as scope:
        report = verify(parser.parse_args().fit)
    report.update(
        scope=scope.report(), process=usage.process(), reserved=torch.cuda.max_memory_reserved() / 2**30
    )
    path = ROOT / "overlay.json"
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(path, digest(path), report)
