"""Frozen multiplicity reader on pre-Duplex signed panels with exact provenance."""

import argparse
import json

import numpy as np
import torch

from casmi import usage
from casmi.inverse.directed_peak import normalized
from scripts.discovery import directed_peak_issue as previous
from scripts.discovery import peak_multiplicity_fit as fit
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = fit.ROOT
CONTROL = "f4ed0cddbaef26c68000d420abe04860594c95cab2f3bdfcc3a65445af75025a"


def reader(pin):
    p = ROOT / "train.json"
    require(digest(p) == pin, "wrong multiplicity receipt")
    doc = json.loads(p.read_bytes())
    cfg = doc["policy"]
    path = ROOT / "reader.pt"
    require(
        cfg["trainer"] == digest(fit.__file__)
        and cfg["model"] == digest(fit.model.__file__)
        and cfg["inputs"] == digest(fit.signed.__file__)
        and cfg["marks"] == fit.signed.PINS["fit"]
        and digest(path) == doc["weights"],
        "changed training assets",
    )
    model = fit.model.Reader(cfg["width"], cfg["depth"]).cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    return model


@torch.no_grad()
def run(pin):
    fit.refit_model.configure()
    net = reader(pin)
    proofs = {}
    for role, menus, prices, doc in previous.prior():
        m = menus["products"]
        source = previous.observed_physical_resolve.load(role)["products"].source
        require(
            sha(source.owners) == doc["owners"]
            and sha(source.values) == doc["peaks"]
            and np.array_equal(source.sid[source.index], m.sid),
            "different ions",
        )
        table = fit.load(role, doc, source.values, m.groups, prices.astype(float))
        active = (table.ions[..., 0] > 0).any(1) & (table.groups >= 0).any(1)
        rows = active.nonzero().flatten()
        result = table.price.clone()
        for block in rows.split(fit.BATCH):
            if len(block):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    delta, _ = net(*table.batch(block))
                result[block] = normalized(table.price[block], table.groups[block], delta)
        z = result.cpu().numpy()
        require(np.isfinite(z).all() and not z[~m.valid].any(), "invalid price")
        path = ROOT / f"{role}.npy"
        with path.open("xb") as f:
            np.save(f, z)
        proofs[role] = dict(
            rows=sha(m.sid),
            groups=sha(m.groups),
            owners=doc["owners"],
            skipped=len(z) - len(rows),
            digest=digest(path),
        )
    return dict(roles=proofs, fit=pin, control=CONTROL, issuer=digest(__file__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    with usage.Scope() as scope:
        doc = run(parser.parse_args().pin)
    doc.update(
        scope=scope.report(), process=usage.process(), reserved=torch.cuda.max_memory_reserved() / 2**30
    )
    path = ROOT / "issue.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(path), doc)
