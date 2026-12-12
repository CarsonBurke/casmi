from __future__ import annotations

import functools

import torch

from casmi.nn.cuda_graph import compiled

NEWTON_SCHULZ = ((3.4445, -4.7750, 2.0315),) * 5
POLAR_EXPRESS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def _orthogonalise(g: torch.Tensor, coefficients, polar: bool) -> torch.Tensor:
    x = g.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    norm = x.norm(dim=(-2, -1), keepdim=True)
    x = x / (norm * (1 + 2e-2) + 1e-6) if polar else x / norm.clamp_min(1e-7)
    for a, b, c in coefficients:
        s = x @ x.mT
        x = a * x + (b * s + c * (s @ s)) @ x
    return x.mT if tall else x


def newton_schulz(g: torch.Tensor) -> torch.Tensor:
    return _orthogonalise(g, NEWTON_SCHULZ, polar=False)


def polar_express(g: torch.Tensor) -> torch.Tensor:
    return _orthogonalise(g, POLAR_EXPRESS, polar=True)


def _muon_update(p, buf, grad, lr, momentum: float, scale: float, weight_decay: float) -> None:
    buf.lerp_(grad, 1 - momentum)
    g = grad.lerp(buf, momentum)
    p.sub_(lr * scale * newton_schulz(g).to(p.dtype) + lr * weight_decay * p)


def _normuon_update(p, buf, second, grad, lr, momentum: float, beta2: float, scale: float, weight_decay: float) -> None:
    buf.lerp_(grad, 1 - momentum)
    g = grad.lerp(buf, momentum)
    v = polar_express(g).float()
    second.lerp_(v.square().mean(dim=-1, keepdim=True), 1 - beta2)
    scaled = v * second.clamp_min(1e-10).rsqrt()
    v = scaled * (v.norm(dim=(-2, -1), keepdim=True) / scaled.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-10))
    mask = (v * p) >= 0
    p.sub_(lr * scale * v.to(p.dtype) + lr * weight_decay * p * mask)


@functools.cache
def _compiled(update, tuned: bool = False):
    return compiled(update, variants=64, fullgraph=True, mode="max-autotune-no-cudagraphs" if tuned else "default")


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.0,
                 normuon: bool = False, beta2: float = 0.95, blocks: int = 1, stacked: bool = False,
                 autotune: bool = False):
        self._normuon_step = _compiled(_normuon_update, autotune)
        self._muon_step = _compiled(_muon_update, autotune)
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, normuon=normuon, beta2=beta2,
                                      blocks=blocks))
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"Muon takes 2-D weights, got shape {tuple(p.shape)}")
                if not isinstance(group["blocks"], int) or group["blocks"] < 1 or p.shape[0] % group["blocks"]:
                    raise ValueError(f"{group['blocks']} row blocks do not split a {tuple(p.shape)} weight")
            group["lr"] = torch.tensor(float(group["lr"]), device=group["params"][0].device)
        self._stacks: dict[tuple[int, torch.Size], tuple[int, ...]] = {}
        self._standing: list[dict[torch.Size, tuple[list[torch.nn.Parameter], torch.Tensor, torch.Tensor]]] = []
        if stacked:
            with torch.no_grad():
                for group in self.param_groups:
                    by_shape: dict[torch.Size, list[torch.nn.Parameter]] = {}
                    for p in group["params"]:
                        if not p.requires_grad:
                            raise ValueError(f"Muon(stacked=True) would step a frozen {tuple(p.shape)} weight: leave "
                                             "it out of the hidden matrices")
                        by_shape.setdefault(p.shape, []).append(p)
                    standing = {}
                    for shape, ps in by_shape.items():
                        weights = torch.stack([p.detach() for p in ps])
                        grads = torch.stack([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps])
                        for p, w, g in zip(ps, weights.unbind(0), grads.unbind(0), strict=True):
                            p.data = w
                            p.grad = g
                        standing[shape] = (ps, weights, grads)
                    self._standing.append(standing)

    def zero_grad(self, set_to_none: bool = True) -> None:
        if not self._standing:
            return super().zero_grad(set_to_none)
        with torch.no_grad():
            torch._foreach_zero_([g for standing in self._standing for _, _, g in standing.values()])

    @torch.no_grad()
    def _step_standing(self, group, standing) -> None:
        for shape, (ps, weights, grads) in standing.items():
            for i, p in enumerate(ps):
                if p.grad is None or p.grad.data_ptr() != grads[i].data_ptr() or p.data_ptr() != weights[i].data_ptr():
                    raise RuntimeError(f"Muon(stacked=True): a {tuple(shape)} weight's .data or .grad is no longer "
                                       "its stack's view (replaced, or set to None); write gradients in place")
            state = self.state[ps[0]]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(weights)
                if group["normuon"]:
                    state["second"] = torch.zeros(len(ps), shape[0], 1, device=weights.device, dtype=torch.float32)
            self._update(group, shape, weights, state, grads)

    def _update(self, group, shape: torch.Size, weights: torch.Tensor, state: dict, grads: torch.Tensor) -> None:
        rows = shape[0] // group["blocks"]
        scale = max(1.0, rows / shape[1]) ** 0.5
        w, buf, g = (t.view(-1, rows, shape[1]) for t in (weights, state["momentum_buffer"], grads))
        if group["normuon"]:
            self._normuon_step(w, buf, state["second"].view(-1, rows, 1), g, group["lr"], group["momentum"],
                               group["beta2"], scale, group["weight_decay"])
        else:
            self._muon_step(w, buf, g, group["lr"], group["momentum"], scale, group["weight_decay"])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._standing and len(self._standing) != len(self.param_groups):
            raise RuntimeError("Muon(stacked=True): a param group added after construction has no standing stacks")
        for gi, group in enumerate(self.param_groups):
            if self._standing:
                self._step_standing(group, self._standing[gi])
                continue
            by_shape: dict[torch.Size, list[torch.nn.Parameter]] = {}
            for p in group["params"]:
                if p.grad is not None:
                    by_shape.setdefault(p.shape, []).append(p)
            for shape, ps in by_shape.items():
                members = tuple(id(p) for p in ps)
                if self._stacks.setdefault((id(group), shape), members) != members:
                    raise RuntimeError(f"Muon: the {tuple(shape)} stack's weights changed between steps (a weight "
                                       "without a gradient); give such weights their own optimiser")
                state = self.state[ps[0]]
                if not state:
                    state["momentum_buffer"] = torch.zeros(len(ps), *shape, device=ps[0].device, dtype=ps[0].dtype)
                    if group["normuon"]:
                        state["second"] = torch.zeros(len(ps), shape[0], 1, device=ps[0].device, dtype=torch.float32)
                stacked, grads = torch.stack(ps), torch.stack([p.grad for p in ps])
                self._update(group, shape, stacked, state, grads)
                torch._foreach_copy_(ps, list(stacked.unbind(0)))
        return loss
