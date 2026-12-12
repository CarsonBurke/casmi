"""Train the full connectivity law with the same parameterization as tree transfer."""

import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import cluster_cuda, cluster_emitter
from scripts.discovery import atom_poly as poly
from scripts.discovery import cluster_table
from scripts.discovery.refit_model_data import digest, require

base = poly.base
NAME = "cluster"
MODULES = (cluster_table, cluster_cuda, cluster_emitter, cluster_emitter.poly_hydrogen, poly, *poly.MODULES)
EPOCHS = 32
CHECKS = tuple(range(1, EPOCHS + 1))


def model():
    return cluster_emitter.Emitter(poly.chemistry.carriers())


class Fit(poly.Fit):
    network = staticmethod(model)
    widths = tuple(cluster_table.LIMITS)

    def load(self):
        menu, y = base.menus.fit()
        data = base.scans.load("fit")
        require(np.array_equal(menu.owners, data.owners), "owner mismatch")
        self.rows = torch.as_tensor(np.flatnonzero(y.train), device="cuda")
        self.val = torch.as_tensor(np.flatnonzero(y.validation), device="cuda")
        self.scans = poly.Scans(data)
        del data
        self.graph = cluster_table.Table("fit", base.graphs.load("fit", base.graphs.PINS["fit"], menu))
        self.address = torch.arange(len(y.target), device="cuda") * menu.valid.shape[1] + torch.as_tensor(
            y.target, device="cuda"
        )
        self.axis = dict(
            menu=menu.identity(),
            training=len(self.rows),
            validation=len(self.val),
            programs=cluster_table.PIN,
            kernel=digest(cluster_cuda.SOURCE),
            common=digest(poly.poly_cuda.SOURCE),
        )

    def measure(self, ids, width, training):
        first = self.scans.offset[ids]
        if training:
            count = self.scans.offset[ids + 1] - first
            first = first + (count * torch.rand_like(first, dtype=torch.float32)).long()
        obs = self.scans.observation(first)
        pos = self.address[ids]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            law = self.net(self.graph.gather(pos, width), obs, self.graph.schedule(pos, width))
        return -law.gather(2, poly.emitter.bins(obs.mz)).log().mean(2).sum(0)


def make(pin):
    require(pin is None, "fresh")
    return Fit()


if __name__ == "__main__":
    base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        t = perf_counter()
        fit = make(None)
        print(fit.lengths.bincount().tolist(), flush=True)
        r = fit.epoch(12)
        r["val"] = fit.validate(64)
    print(
        json.dumps(
            dict(
                result=r,
                elapsed=perf_counter() - t,
                scope=scope.report(),
                process=usage.process(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )
