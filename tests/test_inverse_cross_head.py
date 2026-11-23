"""The cross head's last block runs for the condition token alone (`TransformerBlock`'s `queries`): its logits and
read-out state are those of running every token through every block, to float32 rounding. CPU only."""

import torch

from casmi.inverse.model import CrossHead, InverseConfig


def test_the_condition_token_only_last_block_scores_as_the_full_stack():
    cfg = InverseConfig(mol_tower="graph", graph_d=32, cross_layers=2, cross_heads=4, ffn_mult=2, d_model=16,
                        dropout=0.0, zero_init=False)
    torch.manual_seed(0)
    head = CrossHead(cfg).eval()
    g = torch.Generator().manual_seed(1)
    P, Lq, Lk = 5, 6, 9
    x = torch.randn(P, Lq, 32, generator=g)
    kv = torch.randn(P, Lk, 32, generator=g)
    x_valid = torch.arange(Lq) < torch.tensor([6, 3, 1, 5, 2])[:, None]
    kv_valid = torch.arange(Lk) < torch.tensor([9, 4, 2, 7, 1])[:, None]
    logit, state = head(x, x_valid, kv, kv_valid, return_state=True)

    ref = x
    for cross, block in zip(head.cross, head.blocks, strict=True):
        ref = ref + cross(ref, kv, kv_valid[:, None, None, :])
        ref = block(ref, x_valid[:, None, None, :])
    ref_state = head.ln(ref[:, 0])  # the head reads out in float32 (as here)
    torch.testing.assert_close(state, ref_state, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(logit, head.score(ref_state).squeeze(-1), rtol=1e-5, atol=1e-5)
