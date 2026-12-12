"""FIT-only percolation model of observed product masses."""

import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import poly_cuda
from casmi.inverse import poly_emitter as emitter
from scripts.discovery import atom_amplitude as amp
from scripts.discovery import ion_bridge_match as chemistry
from scripts.discovery import poly_tree
from scripts.discovery.refit_model_data import digest, require

base = amp.base
NAME = "poly"
MODULES = (emitter, emitter.poly_stack, poly_cuda, poly_tree, chemistry, amp, base)
EPOCHS = 32
CHECKS = tuple(range(1, EPOCHS + 1))
POINTS = 128


def model():
    return emitter.Emitter(chemistry.carriers())


class Scans:
    def __init__(self, raw, selected=None, device="cuda"):
        scans = np.arange(len(raw.scan)) if selected is None else selected
        # Sample within a scan, never across a scan boundary.
        indices = np.empty((len(scans), POINTS), dtype=np.int32)
        offset = np.arange(len(raw.scan) + 1, dtype=np.int32)
        if selected is not None and not np.array_equal(scans, offset[:-1]):
            raise ValueError("select on compacted acquisition table")
        for i in range(0, len(scans), 8192):
            group = offset[i : i + 8193]
            draws = base.quadrature.addresses(
                group, raw.peak_off, raw.mz, raw.intensity, raw.pmz, raw.charge, views=1, points=POINTS
            )
            indices[i : i + 8192] = draws[:, 0, :, 0]
        self.mz = torch.as_tensor(raw.mz[indices], device=device, dtype=torch.float32)
        self.meta = tuple(
            torch.as_tensor(np.asarray(x).copy(), device=device)
            for x in (raw.pmz.astype(np.float32), raw.adduct, raw.charge, raw.ce)
        )
        self.offset = torch.as_tensor(raw.owner_offsets.copy(), device=device, dtype=torch.long)

    def observation(self, index):
        return emitter.Acquisition(self.mz[index], *(x[index] for x in self.meta))


class Fit(amp.Fit):
    epochs = EPOCHS
    network = staticmethod(model)

    def load(self):
        menu, y = base.menus.fit()
        data = base.scans.load("fit")
        require(np.array_equal(menu.owners, data.owners), "owner mismatch")
        self.rows = torch.as_tensor(np.flatnonzero(y.train), device="cuda")
        self.val = torch.as_tensor(np.flatnonzero(y.validation), device="cuda")
        self.scans = Scans(data)
        del data
        self.graph = base.graphs.load("fit", base.graphs.PINS["fit"], menu)
        self.tree = poly_tree.load("fit")
        self.address = torch.arange(len(y.target), device="cuda") * menu.valid.shape[1] + torch.as_tensor(
            y.target, device="cuda"
        )
        self.axis = dict(
            menu=menu.identity(),
            training=len(self.rows),
            validation=len(self.val),
            tree=poly_tree.PIN,
            kernel=digest(poly_cuda.SOURCE),
            stack=digest(emitter.poly_stack.SOURCE),
        )

    def measure(self, ids, width, training):
        first = self.scans.offset[ids]
        if training:
            n = self.scans.offset[ids + 1] - first
            scan = first + (n * torch.rand_like(first, dtype=torch.float32)).long()
            tree = torch.randint(4, ids.shape, device="cuda")
        else:
            scan = first
            tree = 0
        obs = self.scans.observation(scan)
        pos = self.address[ids]
        g = self.graph.gather(pos, width)
        topo = self.tree.gather(pos, width, tree)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            law = self.net(g, obs, topo)
        losses = -law.gather(2, emitter.bins(obs.mz)).log().mean(2)
        return losses.sum(0)

    def step(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        group = min(128, 4096 // width)
        for ids in self.ids.split(group):
            losses = self.measure(ids, width, True)
            loss = losses.mean()
            (loss / amp.BATCH).backward()
            self.totals[0].add_(len(ids))
            self.totals[1].add_(losses[0].detach())
            self.totals[2].add_(loss.detach())
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optimizer.step()

    @torch.no_grad()
    def validate(self, limit=None):
        widths = torch.tensor(self.widths, device="cuda")
        bins = torch.bucketize(self.graph.lengths(self.address[self.val]), widths)
        groups = self.val[bins.argsort()].split(bins.bincount(minlength=len(widths)).tolist())
        totals = torch.zeros(2, device="cuda")
        n = 0
        for width, group in zip(self.widths, groups, strict=True):
            for ids in group[:limit].split(8192 // width):
                if len(ids):
                    totals += self.measure(ids, width, False)
                    n += len(ids)
        a, b = (totals / n).tolist()
        require(np.isfinite(a + b), "validation divergence")
        return dict(owners=n, values=[a, b, (a + b) / 2])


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
                axis=fit.axis,
                elapsed=perf_counter() - start,
                scope=scope.report(),
                process=usage.process(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )
