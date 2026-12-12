"""The cross head's last block runs for the condition token alone (`TransformerBlock`'s `queries`): its logits,
read-out state and parameter gradients are those of running every token through every block. CPU at float32; on
the GPU at the reference size, at float32 without TF32, under bf16 autocast (the trainer's) and compiled."""

import pytest
import torch

from casmi.inverse.model import CrossHead, InverseConfig


def _reference(head, x, x_valid, kv, kv_valid):
    """The head before the saving: every token through every block (the fragment-free path)."""
    ref = x
    for cross, block in zip(head.cross, head.blocks, strict=True):
        ref = ref + cross(ref, kv, kv_valid[:, None, None, :])
        ref = block(ref, x_valid[:, None, None, :])
    with torch.autocast(x.device.type, enabled=False):
        state = head.ln(ref[:, 0].float())  # the head reads out in float32
        return head.score(state).squeeze(-1), state


def _inputs(P, Lq, Lk, d, device):
    g = torch.Generator(device=device).manual_seed(1)
    x = torch.randn(P, Lq, d, generator=g, device=device)
    kv = torch.randn(P, Lk, d, generator=g, device=device)
    x_len = torch.randint(1, Lq + 1, (P,), generator=g, device=device)
    kv_len = torch.randint(1, Lk + 1, (P,), generator=g, device=device)
    return (x, torch.arange(Lq, device=device) < x_len[:, None], kv, torch.arange(Lk, device=device) < kv_len[:, None])


def test_the_condition_token_only_last_block_scores_as_the_full_stack():
    cfg = InverseConfig(mol_tower="graph", graph_d=32, cross_layers=2, cross_heads=4, ffn_mult=2, d_model=16,
                        dropout=0.0, zero_init=False)
    torch.manual_seed(0)
    head = CrossHead(cfg).eval()
    x, x_valid, kv, kv_valid = _inputs(5, 6, 9, 32, "cpu")
    logit, state = head(x, x_valid, kv, kv_valid, return_state=True)
    ref_logit, ref_state = _reference(head, x, x_valid, kv, kv_valid)
    torch.testing.assert_close(state, ref_state, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(logit, ref_logit, rtol=1e-5, atol=1e-5)


def _grads(head, fn):
    head.zero_grad(set_to_none=True)
    logit = fn()
    # a loss shaped like the trainer's: logits of 16 slots per spectrum, cross-entropy to slot 0
    torch.nn.functional.cross_entropy(logit.float().view(-1, 16), torch.zeros(logit.numel() // 16, dtype=torch.long,
                                      device=logit.device)).backward()
    return logit.detach(), {n: p.grad.clone() for n, p in head.named_parameters() if p.grad is not None}


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["float32", "bf16", "compiled"])
def test_on_the_gpu_at_the_reference_size_logits_and_gradients_match_the_full_stack(mode):
    """The reference run's cross head (graph_d 256, 8 heads, 2 layers, 65 queries) on 1,024 pairs, in training
    mode without dropout. Float32 (TF32 off): logits and every parameter gradient match the full stack to float32
    rounding. Under bf16 autocast (eager and compiled) the two are rounded differently, so each tensor's error
    against the float32 full stack must be no larger than the bf16 full stack's own (x1.5, plus float32 rounding):
    the saving adds no error beyond bf16's."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    cfg = InverseConfig(mol_tower="graph", graph_d=256, cross_layers=2, cross_heads=8, cross_peaks=64, dropout=0.0)
    torch.manual_seed(0)
    head = CrossHead(cfg).cuda().train()
    with torch.no_grad():  # zero-initialised outputs would make every block the identity: give them weights
        for m in head.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.normal_(0, m.in_features ** -0.5)
    x, x_valid, kv, kv_valid = _inputs(1024, 65, 48, 256, "cuda")
    run = torch.compile(head) if mode == "compiled" else head
    saved = lambda: run(x, x_valid, kv, kv_valid)  # noqa: E731
    full = lambda: _reference(head, x, x_valid, kv, kv_valid)[0]  # noqa: E731
    exact = _grads(head, full)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode != "float32"):
        got = _grads(head, saved)
        want = _grads(head, full)
    assert got[1].keys() == want[1].keys() == exact[1].keys()
    pairs = [("logits", got[0], want[0], exact[0])] + [(n, got[1][n], want[1][n], g) for n, g in exact[1].items()]
    for name, g, w, e in pairs:
        if mode == "float32":
            torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-4, msg=lambda m, name=name: f"{name}: {m}")
        else:
            err, own = (g.float() - e).norm().item(), (w.float() - e).norm().item()
            # + 1e-6: a gradient that is exactly 0 in real arithmetic (the score bias under a softmax over slots)
            assert err <= 1.5 * own + 1e-5 * e.norm().item() + 1e-6, (name, err, own, e.norm().item())
