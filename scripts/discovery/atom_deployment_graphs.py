"""Extend the authenticated FIT graph table in memory with the deployment-only tail."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

from casmi.compile_cache import grant
from scripts.discovery import atom_context_store as store
from scripts.discovery import atom_menu_deployment as inputs
from scripts.discovery import atom_menu_inputs as fit_inputs
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

FIT = store.PINS["fit"]
FIELDS = ("index", "atom_off", "bond_off", "atom", "bond")


def binding():
    return dict(
        policy=inputs.POLICY,
        menu=inputs.ORDER,
        targets=inputs.TARGETS,
        labels=inputs.LABELS,
        measured=inputs.MEASURED,
        supplement=digest(inputs.__file__),
        loader=digest(__file__),
        fit_menu=fit_inputs.MENU,
        fit_graph=FIT,
        shifts=list(store.SHIFT),
        widths=list(store.ATOM_SIZES),
    )


def base():
    doc = read_receipt(store.ROOT / "fit/receipt.json", FIT)
    require(
        doc["widths"] == list(store.ATOM_SIZES)
        and doc["shifts"] == list(store.SHIFT)
        and doc["shape"] == [70902, 128],
        "incorrect FIT encoding",
    )
    return doc


def extend_index(fit, extra):
    n = fit.numel() // 128
    index = fit.new_zeros((n + extra.numel() // 129, 129))
    index[:n, :128].copy_(fit.view(n, 128))
    index[n:].copy_(extra.view(-1, 129))
    return index.flatten()


@dataclass
class Destination:
    data: torch.Tensor
    cursor: int = 0

    def write(self, offset, block):
        require(offset == self.cursor, "noncontiguous transfer")
        self.cursor += len(block)
        self.data[offset : self.cursor].copy_(torch.from_numpy(block), non_blocking=False)


def load(menu, fit, device, pin):
    from scripts.discovery import path_archive, path_device

    root = inputs.ROOT
    doc = read_receipt(root / "receipt.json", pin)
    prior = base()
    require(
        root.resolve() == root.absolute()
        and doc["binding"] == binding()
        and doc["menu"] == menu.identity()
        and doc["counts"]["index"] == menu.sid.size
        and set(doc["files"]) == set(FIELDS)
        and all(getattr(fit, k).numel() == prior["counts"][k] for k in FIELDS)
        and sha(fit.index.cpu().numpy()) == prior["files"]["index"],
        "different deployment competition or FIT table",
    )
    target = torch.device(device)
    require(
        fit.index.device.type == target.type and (target.index is None or target == fit.index.device),
        "wrong device",
    )

    def stage(k):
        source = getattr(fit, k)
        length = doc["counts"][k]
        column = path_archive.Column(menu.role, root / k, doc["files"][k], "<i4", (length,))
        if k == "index":
            _, copy, _ = column.read(lambda c: path_device._Bytes(c.size, device))
            return k, extend_index(source, copy.data.view(torch.int32))
        result = source.new_empty(source.numel() + length)
        result[: source.numel()].copy_(source)
        suffix = result[source.numel() :]

        _, copy, _ = column.read(lambda _: Destination(suffix.view(torch.uint8)))
        require(copy.cursor == column.size, "short supplemental graph read")
        if k.endswith("_off"):
            suffix.add_(prior["counts"][k.removesuffix("_off")])
        return k, result

    with ThreadPoolExecutor(max_workers=min(2, grant())) as pool:
        arrays = dict(pool.map(stage, sorted(FIELDS, key=lambda k: -doc["counts"][k])))
    return store.GraphTable(**arrays)
