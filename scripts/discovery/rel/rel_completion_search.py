"""Freeze a formula-disjoint owner challenge before generating with the same Structure model."""

import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import catalogue_replay, panel_nested, refit_model, unified_inputs
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_caps as caps
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_rel_search_mass_20261212")
N = 1024
ORIGINAL = 1470


def select(bank, earlier, size=N):
    index = np.searchsorted(bank.owners, earlier)
    require(np.array_equal(bank.owners[index], earlier), "unknown original role")
    excluded = np.unique(bank.group[index])
    candidates = np.flatnonzero(~np.isin(bank.group, excluded))
    require(len(candidates) >= size, "insufficient fresh support")

    def key(i):
        v = int(bank.owners[i])
        return hashlib.blake2b(
            v.to_bytes(8, "little"), digest_size=16, person=b"new-port-formula"
        ).digest(), v

    new = np.sort(sorted(candidates, key=key)[:size])
    return new, len(candidates)


def sample():
    bank = catalogue_replay.load()
    owners, formula = unified_inputs.load(source.p.QUERIES)
    new, eligible = select(bank, owners)
    require(len(owners) == ORIGINAL and len(new) == N, "changed sample size")
    return owners, formula, bank.owners[new], bank.formula[bank.group[new]].astype(np.int32), eligible


def binding(owners, formula):
    return dict(
        parent=caps.FRAGMENTS,
        fit=source.STRUCTURE,
        projection=source.binding("structure", source.STRUCTURE),
        roster=source.p.QUERIES,
        database=source.DATABASE,
        bank=catalogue_replay.RECEIPT_SHA,
        n=N,
        owners=grammar.sha(owners),
        formula=grammar.sha(formula),
        source=grammar.digest(__file__),
        oracle_inventory=True,
        allow_promotion=False,
    )


def release(pin):
    doc = source.read_receipt(ROOT / "caps.json", pin)
    _, _, owners, formula, eligible = sample()
    require(doc["binding"] == binding(owners, formula) and doc["eligible"] == eligible, "changed sample")
    return doc, owners, formula


def prices(pin):
    doc, owners, formula = release(pin)
    path = checked(ROOT / "caps.f32", doc["prices"])
    values = np.memmap(path, mode="r", dtype="<f4", shape=(ORIGINAL + N, source.p.SIZE))
    return owners, formula, values


@torch.inference_mode()
def run():
    start = perf_counter()
    _, _, owners, formula, eligible = sample()
    plan = panel_nested.Plan()
    model = source.network("structure", source.STRUCTURE, plan)
    old = torch.from_numpy(caps.queries()).cuda()
    new = model.spectrum(*source.p.spectra.observed(plan, owners), kernel=refit_model.KERNEL)[0]
    require(new.shape == (N, source.WIDTH) and source.p.finite(new), "unknown spectrum axis")
    check = source.validate_database(
        "structure", source.STRUCTURE, source.DATABASE, dict(owners=owners, formula=formula), model, new
    )
    p = source.p
    packed = torch.from_numpy(p.fragments.verified()).cuda()
    require(len(packed) == p.SIZE, "different cap vocabulary")
    shifts = torch.arange(7, -1, -1, device=new.device).byte()
    scores = new.new_empty((ORIGINAL + N, p.SIZE))
    torch.cuda.synchronize()
    ready = perf_counter()
    for start_id in range(0, p.SIZE, p.TILE):
        sl = slice(start_id, start_id + p.TILE)
        root = p.embed(model, packed[sl], shifts).T
        scores[:ORIGINAL, sl] = old @ root
        scores[ORIGINAL:, sl] = new @ root
    require(p.finite(scores), "missing cap values")
    projected = perf_counter()
    ROOT.mkdir()
    encoded = new.cpu().numpy()
    with (ROOT / "query.f32").open("xb") as f:
        f.write(encoded)
    digest = hashlib.sha256()
    with (ROOT / "caps.f32").open("xb") as f:
        for data in (scores[:ORIGINAL], scores[ORIGINAL:]):
            for chunk in data.split(64):
                values = chunk.cpu().numpy()
                digest.update(values)
                f.write(values)
            if len(data) == ORIGINAL:
                require(digest.hexdigest() == caps.release()["fragments"], "changed anchor projection")
    return dict(
        binding=binding(owners, formula),
        eligible=eligible,
        formulas=len(np.unique(formula, axis=0)),
        query=grammar.sha(encoded),
        prices=digest.hexdigest(),
        database=check,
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
