"""Price the complete FIT-only donor vocabulary on unlabelled raw observations."""

import hashlib
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import observed_issue, observed_issue_release, refit_model
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery.frontier_real import require

VOCAB = "75dd04dcb93b4d0e928299de1547f1c2eac56fc3802b1431dd3b817efac07a50"
ROOT = supply.ROOT


def binding():
    return dict(
        vocab=VOCAB,
        fit=source.STRUCTURE,
        controls=supply.JOINT,
        inputs={role: list(observed_issue_release.PINS[role]) for role in supply.ROLES},
        encoder=grammar.digest(observed_issue.__file__),
        operator=grammar.digest(__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


@torch.inference_mode()
def query(model, projection):
    ptr = projection.sparse[0]
    active = np.diff(ptr) > 0
    # Deliberately independent of the catalogue surviving any particular branch.
    layout = SimpleNamespace(offsets=np.r_[0, np.cumsum(active)])
    q = observed_issue.encode(model, projection.sparse, layout)
    require(q.shape == (len(projection), source.WIDTH), "wrong model representation")
    return q


@torch.inference_mode()
def cap_projection(model, q, packed):
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    out = q.new_empty((len(q), len(packed)))
    for start in range(0, len(packed), source.p.TILE):
        sl = slice(start, start + source.p.TILE)
        out[:, sl] = q @ source.p.embed(model, packed[sl], shifts).T
    require(source.p.finite(out), "nonfinite cap logit")
    return out


def data(pin):
    doc = source.read_receipt(ROOT / "caps.json", pin)
    require(doc["binding"] == binding(), "changed raw proposal inputs")
    q = np.fromfile(checked(ROOT / "query.f32", doc["query"]), "<f4").reshape(-1, source.WIDTH)
    require(len(q) == doc["shape"][0] and np.isfinite(q).all(), "changed raw queries")
    return q, doc


def load(pin):
    q, doc = data(pin)
    z = np.memmap(checked(ROOT / "caps.f32", doc["prices"]), mode="r", dtype="<f4", shape=tuple(doc["shape"]))
    return q, doc, z


@torch.inference_mode()
def run():
    start = perf_counter()
    model = observed_issue.restore()
    vectors = []
    roles = {}
    for role in supply.ROLES:
        panel = supply.raw(role)
        roles[role] = dict(n=len(panel), owners=grammar.sha(panel.ids), raw=panel.sha256)
        vectors.append(query(model, panel))
    q = torch.cat(vectors)
    packed = torch.from_numpy(supply.packed(VOCAB)).cuda()
    torch.cuda.synchronize()
    ready = perf_counter()
    scores = cap_projection(model, q, packed)
    projected = perf_counter()
    encoded = q.cpu().numpy()
    with (ROOT / "query.f32").open("xb") as f:
        f.write(encoded)
    h = hashlib.sha256()
    with (ROOT / "caps.f32").open("xb") as f:
        for chunk in scores.split(64):
            arr = chunk.cpu().numpy()
            h.update(arr)
            require(f.write(arr) == arr.nbytes, "short cap tape")
    return dict(
        binding=binding(),
        roles=roles,
        shape=list(scores.shape),
        query=grammar.sha(encoded),
        prices=h.hexdigest(),
        load_s=ready - start,
        project_s=projected - ready,
        write_s=perf_counter() - projected,
    )


if __name__ == "__main__":
    refit_model.configure()
    with usage.Scope() as scope:
        doc = run()
    doc.update(usage=usage.process(), scope=scope.report(), reserved=torch.cuda.max_memory_reserved() / 2**30)
    print(doc)
    grammar.stamp(ROOT / "caps.json", doc)
