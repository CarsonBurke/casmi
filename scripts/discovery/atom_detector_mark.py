"""FIT-only marked detector scoring conditional amplitude by Bayes' rule."""

import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import detector_mark as mark
from scripts.discovery import atom_isotope as old
from scripts.discovery import detector_rank as cache
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

base, poly = old.base, old.poly
NAME = "detector_mark"
MODULES = (mark, old, cache, *old.MODULES)
EPOCHS, CHECKS = old.EPOCHS, old.CHECKS
PINS = {
    "fit": "3efa1dc65b04e8fd4c36b0a247b6d874f0891722ab7300e8348b738e3294de49",
    "h1": "6f164e40cba129417d1dea1eb3ca5388f7d7229bdfdcceca507d4e79f1952a78",
    "history": "611afb2c929cbf56643e1592377b6d8925990a682db3b61f888554859560ae82",
    "np500": "a2f7f23fa087323d9023398afbd1be8599d4e19df640791815349c1cc4aea821",
    "prospective": "7f816c8686a2576f25926fc9769aa92784a2143df239729e6e88db005dbad18f",
}


class Scans:
    def __init__(self, raw, role, device="cuda"):
        doc = read_receipt(cache.ROOT / f"{role}.json", PINS[role])
        require(
            doc["binding"] == cache.binding(role)
            and doc["owners"] == sha(raw.owners)
            and not doc["allow_evaluation"],
            "invalid ordering",
        )
        x = np.load(checked(cache.ROOT / f"{role}.npy", doc["payload"]), mmap_mode="c")
        require(
            x.shape == (len(raw.scan), poly.POINTS)
            and x.dtype == np.int32
            and raw.adduct.max() < mark.ADDUCTS
            and raw.adduct.min() >= 0,
            "different measurement",
        )
        self.address = torch.as_tensor(x, device=device)
        self.mz = torch.as_tensor(raw.mz.astype(np.float32), device=device)
        self.intensity = torch.as_tensor(raw.intensity.copy(), device=device)
        self.meta = tuple(
            torch.as_tensor(a.copy(), device=device)
            for a in (raw.pmz.astype(np.float32), raw.adduct, raw.charge, raw.ce)
        )
        self.offset = torch.as_tensor(raw.owner_offsets.copy(), device=device, dtype=torch.long)

    def observation(self, scan):
        idx = self.address[scan]
        obs = poly.emitter.Acquisition(self.mz[idx], *(a[scan] for a in self.meta))
        return obs, mark.assignments(self.intensity[idx])


def model():
    return mark.Emitter(poly.chemistry.carriers())


class Fit(old.Fit):
    network = staticmethod(model)

    def load(self):
        menu, y = base.menus.fit()
        raw = base.scans.load("fit")
        require(np.array_equal(menu.owners, raw.owners), "different owners")
        self.rows = torch.as_tensor(np.flatnonzero(y.train), device="cuda")
        self.val = torch.as_tensor(np.flatnonzero(y.validation), device="cuda")
        self.scans = Scans(raw, "fit")
        del raw
        self.graph = base.graphs.load("fit", base.graphs.PINS["fit"], menu)
        self.tree = old.poly_tree.load("fit")
        self.address = torch.arange(len(y.target), device="cuda") * menu.valid.shape[1] + torch.as_tensor(
            y.target, device="cuda"
        )
        self.axis = dict(
            menu=menu.identity(),
            training=len(self.rows),
            validation=len(self.val),
            tree=old.poly_tree.PIN,
            kernel=digest(old.poly_cuda.SOURCE),
            stack=digest(old.emitter.poly_stack.SOURCE),
            transfer=digest(old.poly_transfer.SOURCE),
            rank=PINS["fit"],
        )

    def measure(self, ids, width, training):
        first = self.scans.offset[ids]
        if training:
            n = self.scans.offset[ids + 1] - first
            scan = first + (n * torch.rand_like(first, dtype=torch.float32)).long()
            tree = torch.randint(4, ids.shape, device="cuda")
        else:
            scan, tree = first, 0
        obs, weights = self.scans.observation(scan)
        pos = self.address[ids]
        topo = self.tree.gather(pos, width, tree)
        bins = poly.emitter.bins(obs.mz)
        g = self.graph.gather(pos, width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            graph = self.net.encode(g)
            if training:
                level = torch.randint(mark.LEVELS, ids.shape, device=ids.device)
                law = self.net.response(graph, obs, topo, level)
                w = weights.gather(1, level[:, None, None].expand(-1, 1, bins.shape[-1]))
                losses = -law.gather(2, bins).log() * w * mark.LEVELS
            else:
                losses = 0.0
                for j in range(mark.LEVELS):
                    law = self.net.response(graph, obs, topo, j)
                    losses = losses - law.gather(2, bins).log() * weights[:, j : j + 1]
        return losses.mean(-1).sum(0)


def make(pin):
    require(pin is None, "fresh")
    return Fit()


if __name__ == "__main__":
    base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = make(None)
        r = fit.epoch(32)
        r["val"] = fit.validate(96)
    print(
        json.dumps(
            dict(
                result=r,
                elapsed=perf_counter() - start,
                scope=scope.report(),
                process=usage.process(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )
