"""Apply unchanged paired evidence after the product-mass decision, without outcome access."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from scripts.discovery import cleavage_issue
from scripts.discovery import observed_cleavage as core
from scripts.discovery import observed_cleavage_issue as late
from scripts.discovery import observed_physical_early as first
from scripts.discovery import observed_physical_products as source
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

INPUTS = "d82b0c4c5bba49162d1862cbb00da2253899d8c399f280312f150568fc597b24"
ROOT = source.ROOT / "scores"
ROLES = source.ext.ROLES


def proof():
    return dict(
        inputs=INPUTS,
        projection=source.proof(),
        method=first.proof(),
        driver=data.digest(__file__),
        allow_promotion=False,
    )


def publish(scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    binding = proof()
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == binding["method"]["workspace"],
        "different CUDA workspace",
    )
    base.configure()
    torch.use_deterministic_algorithms(True)
    nets = cleavage_issue.models(late.FIT)
    items, metadata = source.load(INPUTS)
    early, p = first.load(source.SCORES)
    original, q = late.load(source.ext.LATE)
    chosen, doc = source.menus()
    with TemporaryDirectory(dir=source.ROOT) as tmp:
        stage = Path(tmp) / "scores"
        stage.mkdir()
        reports = {}
        for role in ROLES:
            owners = metadata["reports"][role]["owners"]
            require(
                owners
                == p["reports"][role]["owners"]
                == q["reports"][role]["owners"]
                == doc["reports"][role]["owners"],
                "unaligned owner roles",
            )
            m = chosen[role]["products"]
            prior, v = items[role]
            require(
                np.array_equal(prior, source.recover(chosen[role], m))
                and data.sha(m.sid) == metadata["reports"][role]["menu"],
                "different product menus",
            )
            shared = np.concatenate((early[role]["effects"], original[role].effects[2]), axis=2)
            delta = core.increments(nets, v.source, v)
            effects, audit = first.splice(m, prior, v, shared, delta)
            z = core.applied(m.scores, m.groups, effects)
            path = stage / (role + ".npz")
            np.savez(
                path,
                old=early[role]["paired"],
                base=m.scores,
                paired=z.cross[1],
                preserve=z.preserve[1],
                rewired=z.cross[2],
                single=z.cross[0],
                effects=effects,
            )
            reports[role] = dict(owners=owners, file=data.digest(path), support=data.sha(m.sid), audit=audit)
            print(role, reports[role])
        require(binding == proof() and torch.are_deterministic_algorithms_enabled(), "changed producer")
        receipt = dict(
            binding=binding,
            reports=reports,
            process=usage.process(),
            scope=scope.report(),
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print(data.digest(ROOT / "receipt.json"), receipt["reserved"])


def load(pin):
    require(
        ROOT.resolve() == ROOT.absolute() and data.digest(ROOT / "receipt.json") == pin, "wrong decision pin"
    )
    doc = json.loads((ROOT / "receipt.json").read_bytes())
    require(proof() == doc["binding"] and tuple(doc["reports"]) == ROLES, "wrong upstream binding")
    out = {}
    for role, info in doc["reports"].items():
        path = ROOT / (role + ".npz")
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == info["file"] and not path.is_symlink(), "different prices")
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            require(tuple(f.files) == (*first.PRICES, "effects"), "wrong arms")
            out[role] = {k: f[k] for k in f.files}
    return out, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
