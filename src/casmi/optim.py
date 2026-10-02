"""NorMuon: Muon with Polar Express orthogonalisation, neuron-wise second-moment normalisation and
cautious weight decay, after the modded-nanogpt optimiser.

  Polar Express (Amsel et al. 2025, arXiv:2505.16932) replaces Muon's fixed quintic Newton-Schulz
  coefficients with per-iteration ones optimised for the polar factor, so the same 5 iterations land
  closer to the orthogonal update.
  NorMuon (arXiv:2510.05491) keeps an Adafactor-like second moment per output neuron of the
  orthogonalised update and equalises the neurons' step sizes, preserving the update's overall norm.
  Cautious weight decay (arXiv:2510.12402) decays only the coordinates the update is also pushing
  toward zero (update and parameter of the same sign), so decay never fights the gradient.

For hidden weight matrices only (PyTorch layout: out x in); embeddings, heads and vectors go to AdamW.
"""

from __future__ import annotations

import torch

# Computed for 5 iterations, safety factor 2e-2, cushion 2 (modded-nanogpt).
POLAR_EXPRESS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def polar_express(g: torch.Tensor) -> torch.Tensor:
    """Approximate polar factor U V^T of `g` (..., m, n), in bfloat16."""
    x = g.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * (1 + 2e-2) + 1e-6)
    for a, b, c in POLAR_EXPRESS:
        s = x @ x.mT
        x = a * x + (b * s + c * (s @ s)) @ x
    return x.mT if tall else x


@torch.compile(dynamic=True, fullgraph=True)
def _normuon_update(p: torch.Tensor, buf: torch.Tensor, second: torch.Tensor, grad: torch.Tensor,
                    step: torch.Tensor, decay: torch.Tensor, momentum: float, beta2: float) -> None:
    """One step for a stack of same-shape weights (k, out, in); `step` = lr x shape factor and
    `decay` = lr x weight decay are device scalars."""
    buf.lerp_(grad, 1 - momentum)
    v = polar_express(grad.lerp(buf, momentum)).float()  # Nesterov momentum, orthogonalised
    # Neuron-wise normalisation (rows = output neurons), rescaled to keep each update's Frobenius norm.
    second.lerp_(v.square().mean(dim=-1, keepdim=True), 1 - beta2)
    scaled = v * second.clamp_min(1e-10).rsqrt()
    v = scaled * (v.norm(dim=(-2, -1), keepdim=True) / scaled.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-10))
    mask = (v * p) >= 0  # cautious: decay only where the update also shrinks the weight
    p.sub_(step * v.to(p.dtype) + decay * p * mask)


class NorMuon(torch.optim.Optimizer):
    """Single-device NorMuon for 2-D weights. Same-shape weights are updated as one stack.
    `weight_decay` is decoupled and scaled by the scheduled lr (as in AdamW); the step is scaled by
    sqrt(max(1, fan_in / fan_out)) as in modded-nanogpt. State (momentum, second moment) lives with
    the first weight of each shape."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, beta2: float = 0.95,
                 weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, beta2=beta2, weight_decay=weight_decay))
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"NorMuon takes 2-D weights, got shape {tuple(p.shape)}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            by_shape: dict[torch.Size, list[torch.nn.Parameter]] = {}
            for p in group["params"]:
                if p.grad is not None:
                    by_shape.setdefault(p.shape, []).append(p)
            for shape, ps in by_shape.items():
                state = self.state[ps[0]]
                if not state:
                    state["momentum_buffer"] = torch.zeros(len(ps), *shape, device=ps[0].device, dtype=ps[0].dtype)
                    state["second"] = torch.zeros(len(ps), shape[0], 1, device=ps[0].device, dtype=torch.float32)
                    state["step"] = torch.zeros((), device=ps[0].device)
                    state["decay"] = torch.zeros((), device=ps[0].device)
                # Device scalars: the schedule changes lr every step without recompiling.
                state["step"].fill_(group["lr"] * max(1.0, shape[1] / shape[0]) ** 0.5)
                state["decay"].fill_(group["lr"] * group["weight_decay"])
                stacked = torch.stack(ps)
                _normuon_update(stacked, state["momentum_buffer"], state["second"], torch.stack([p.grad for p in ps]),
                                state["step"], state["decay"], group["momentum"], group["beta2"])
                torch._foreach_copy_(ps, list(stacked.unbind(0)))
        return loss
