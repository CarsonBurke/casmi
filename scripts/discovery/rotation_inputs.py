"""Load each rotated structure once and reuse the catalogue trainer's graph shapes."""

from time import perf_counter

import numpy as np
import torch

from scripts.discovery import isomer_fit, refit_model_catalogue, rotation_plan, rotation_support
from scripts.discovery.refit_model_data import require


def _upload(out, source):
    """Overlap sequential host reads with DMA, dropping mappings as soon as staged."""
    count = 16384
    require(
        out.shape == source.shape and out.dtype == torch.uint8 and source.dtype == np.uint8,
        "changed rotation shape",
    )
    stage = torch.empty((2, count, out.shape[1]), dtype=out.dtype, pin_memory=True)
    fences = [torch.cuda.Event(), torch.cuda.Event()]
    with refit_model_catalogue.PackedReader(source) as reader:
        for j, start in enumerate(range(0, len(source), count)):
            end = min(start + count, len(source))
            buffer = stage[j % 2, : end - start]
            fence = fences[j % 2]
            if j >= 2:
                fence.synchronize()
            reader.read(start, buffer.numpy())
            out[start:end].copy_(buffer, non_blocking=True)
            fence.record()
    for event in fences:
        event.synchronize()


def remap(addresses, maps):
    require(addresses.shape[0] == maps.shape[0], "changed epoch count")
    return torch.gather(maps, 1, addresses.flatten(1).long()).view_as(addresses)


class Training(isomer_fit.Training):
    def __init__(self, inputs, bank):
        super().__init__(inputs, bank)
        started = perf_counter()
        rotation = rotation_support.load(bank)
        maps, tail = rotation_support.address_maps(bank, rotation.order)
        require(
            len(self.bits) == maps.shape[1]
            and len(rotation.bits) == len(tail)
            and len(self.neg) == rotation_plan.EPOCHS,
            "incompatible negative schedule",
        )
        device = self.neg.device
        self.neg = remap(self.neg, torch.from_numpy(maps).to(device)).long()
        groups = torch.from_numpy(tail).to(device=device, dtype=torch.long)
        weight = torch.from_numpy(bank.log_weight.copy()).to(device)
        self.family = torch.cat((self.family[:-1], groups, self.family[-1:]))
        self.importance = torch.cat((self.importance[:-1], weight[groups], self.importance[-1:]))
        n = len(bank.bits)
        bits = torch.empty(
            (len(rotation.order) + 1, self.bits.shape[1]), dtype=self.bits.dtype, device=device
        )
        bits[:n].copy_(self.bits[:-1])
        bits[-1].zero_()
        self.bits = bits
        del groups, tail
        prepped = perf_counter()
        _upload(bits[n:-1], rotation.bits)
        self.stats.update(
            rotation=rotation.sha256,
            rotation_schedule=isomer_fit.data.sha(maps),
            rotation_setup_s=prepped - started,
            rotation_copy_s=perf_counter() - prepped,
            rotation_rows=len(rotation.order),
        )

    def gather(self, addresses):
        # The largest byte offset exceeds int32. Pass int64 addresses so the
        # existing Triton kernel performs the stride multiplication in int64.
        return (
            isomer_fit.project(self.bits, addresses.long()),
            self.family[addresses],
            self.importance[addresses],
        )
