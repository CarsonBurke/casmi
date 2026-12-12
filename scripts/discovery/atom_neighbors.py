"""Exact corrected race with generated competitors and unchanged validation menus."""

import json
from copy import copy
from time import perf_counter

import torch
from torch.nn import functional as F

from casmi import usage
from scripts.discovery import atom_segment as segment
from scripts.discovery import atom_sibling_store as store
from scripts.discovery import atom_siblings_release as axes
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

NAME = "neighbors"
PIN = "653eb5ae814ec2f8cd592711c2c14230261c3f8f1f7fc4ebdaf7c0c1b3ca8f47"
MODULES = (segment, *segment.MODULES, store, axes, axes.routes)
model = segment.model
inputs = segment.inputs


class Extended(segment.reader.atom_strict.atom_race.Race):
    def validate(self, limit=None):
        view = copy(self)
        view.width = 128
        view.valid = self.valid[:, :128]
        view.graph = self.original
        return super(Extended, view).validate(limit)


def make(pin):
    require(pin is None, "no pretrained state")
    fit = Extended(correct=True)
    fit.measurements = segment.reader.atom_strict.Crop(fit.measurements)
    fit.net = segment.Reader(fit.net)
    base = inputs(fit.graph, "fit")
    require(read_receipt(store.ROOT / "receipt.json", PIN)["source"] == axes.PIN, "different drawings")
    appended = store.append(base, PIN)
    extra = torch.as_tensor(axes.load().group, device="cuda")
    require(torch.equal(extra >= 0, appended.table.index.view(-1, 144)[:, 128:] > 0), "different padding")
    fit.width = 144
    fit.axis = dict(base=fit.axis, siblings=axes.PIN, geometry=PIN)
    fit.original = copy(appended)
    fit.original.table = copy(appended.table)
    fit.original.table.index = base.table.index
    fit.graph = appended
    fit.price = F.pad(fit.price, (0, 16))
    fit.groups = torch.cat((fit.groups, extra.to(fit.groups.dtype)), 1)
    fit.valid = F.pad(fit.valid, (0, 16))
    fit.offset = torch.zeros_like(fit.price)
    rates = (extra[fit.rows] >= 0).float() * 0.25
    fit.weights_by_slot = torch.cat((fit.weights_by_slot, rates), 1)
    return fit


if __name__ == "__main__":
    from scripts.discovery import atom_ion_train as trainer

    trainer.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = make(None)
        result = fit.epoch(64)
        result["val"] = fit.validate(64)
    result.update(
        elapsed=perf_counter() - start,
        scope=scope.report(),
        process=usage.process(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )
    print(json.dumps(result))
