"""Pack occupied native item identities into one bit word per row."""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _mark(items, length, words, capacity: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    edge = tl.program_id(0) * block + tl.arange(0, block)
    active = (edge < capacity) & (edge < tl.load(length))
    item = tl.load(items + edge, active, other=0)
    bit = (tl.full((block,), 1, tl.uint64) << (item % width).to(tl.uint64)).to(tl.int64, bitcast=True)
    tl.atomic_or(words + item // width, bit, sem="relaxed", mask=active)


@triton_op("casmi::item_presence", mutates_args={})
def item_presence(items: torch.Tensor, length: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    """One int64 word per item row. Edges may repeat an item and padding may alias active items."""
    if not 1 <= width <= 64:
        raise ValueError("items need 1 to 64 bits per row")
    result = torch.zeros(rows, device=items.device, dtype=torch.int64)
    if items.numel():
        wrap_triton(_mark)[(triton.cdiv(items.numel(), 256),)](
            items, length, result, items.numel(), width, 256)
    return result


@item_presence.register_kernel("cpu")
def _item_presence_cpu(items, length, rows, width):
    present = torch.zeros((rows, width), device=items.device, dtype=torch.bool)
    present.view(-1)[items[:int(length)].long()] = True
    return (present.long() << torch.arange(width, device=items.device, dtype=torch.int64)).sum(1)
