import torch

from casmi.v34.response import ResponseReader
from scripts.v34 import activations as probes
from scripts.v34 import activations_cascade as study
from scripts.v34 import activations_patch as patch


def test_first_block_value_swap_allows_the_second_to_recompute():
    torch.manual_seed(61)
    reader = ResponseReader(3, width=12).eval()
    donor = probes.ablate(reader, [0, 2], 0.5)
    inputs = torch.randn(3, 6, 2, 3), torch.randn(3, 6, 8), torch.ones(3, 6, dtype=torch.bool)
    x, q, mask = inputs
    table = study.cascade(reader, donor, inputs)
    base, orig = patch.capture(reader, inputs)
    changed, alt = patch.capture(donor, inputs)
    torch.testing.assert_close(table[:, 0], base.expand(2, -1))
    torch.testing.assert_close(table[:, 7], changed.expand(2, -1))

    # Patch only V in the first block and record both layers independently.
    def first_values(_layer, _args, outputs):
        return torch.cat((outputs[..., :24], alt[0][1]), dim=-1)

    with reader.exchange[0].qkv.register_forward_hook(first_values):
        expected, intermediate = patch.capture(reader, inputs)
    torch.testing.assert_close(table[0, 4], expected)
    assert (intermediate[1][1] - orig[1][1]).abs().max() > 1e-6
    torch.testing.assert_close(table[1, 4], patch.patch(reader, inputs, orig, [orig[0], alt[1]]))
    reversed_table = study.cascade(reader, donor, (x.flip(2)[:1], q[:1], mask[:1]))
    torch.testing.assert_close(table[..., :1], -reversed_table)
    assert all(not m._forward_hooks for model in (reader, donor) for m in model.modules())
