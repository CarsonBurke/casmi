"""Muon and NorMuon for hidden weight matrices, CUDA-graph capturable.

  Muon (Keller Jordan): Nesterov momentum orthogonalised by 5 quintic Newton-Schulz iterations.
  NorMuon, after the modded-nanogpt optimiser:
    Polar Express (Amsel et al. 2025, arXiv:2505.16932) replaces Newton-Schulz's fixed coefficients
    with per-iteration ones optimised for the polar factor, so the same 5 iterations land closer to
    the orthogonal update.
    NorMuon (arXiv:2510.05491) keeps an Adafactor-like second moment per output neuron of the
    orthogonalised update and equalises the neurons' step sizes, preserving the update's overall norm.
    Cautious weight decay (arXiv:2510.12402) decays only the coordinates the update is also pushing
    toward zero (update and parameter of the same sign), so decay never fights the gradient.

For hidden weight matrices only (PyTorch layout: out x in); embeddings, heads and vectors go to AdamW.
The learning rate is a device tensor (set it with `group["lr"].fill_(...)`), so a captured step
follows the schedule; nothing in a step synchronises with the host.
"""

from __future__ import annotations

import functools

import torch

from casmi.cuda_graph import compiled

NEWTON_SCHULZ = ((3.4445, -4.7750, 2.0315),) * 5  # torch.optim.Muon / Keller Jordan's coefficients
# Computed for 5 iterations, safety factor 2e-2, cushion 2 (modded-nanogpt).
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
    """Muon's approximate orthogonalisation of `g` (..., m, n), in bfloat16 (singular values ~0.7-1.2)."""
    return _orthogonalise(g, NEWTON_SCHULZ, polar=False)


def polar_express(g: torch.Tensor) -> torch.Tensor:
    """Approximate polar factor U V^T of `g` (..., m, n), in bfloat16."""
    return _orthogonalise(g, POLAR_EXPRESS, polar=True)


def _muon_update(p, buf, grad, lr, momentum: float, scale: float, weight_decay: float) -> None:
    """Muon step for a stack of same-shape weights (k, out, in)."""
    buf.lerp_(grad, 1 - momentum)
    g = grad.lerp(buf, momentum)  # Nesterov
    p.sub_(lr * scale * newton_schulz(g).to(p.dtype) + lr * weight_decay * p)


def _normuon_update(p, buf, second, grad, lr, momentum: float, beta2: float, scale: float, weight_decay: float) -> None:
    """NorMuon step for a stack of same-shape weights (k, out, in)."""
    buf.lerp_(grad, 1 - momentum)
    g = grad.lerp(buf, momentum)  # Nesterov
    v = polar_express(g).float()
    # Neuron-wise normalisation (rows = output neurons), rescaled to keep each update's Frobenius norm.
    second.lerp_(v.square().mean(dim=-1, keepdim=True), 1 - beta2)
    scaled = v * second.clamp_min(1e-10).rsqrt()
    v = scaled * (v.norm(dim=(-2, -1), keepdim=True) / scaled.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-10))
    mask = (v * p) >= 0  # cautious: decay only where the update also shrinks the weight
    p.sub_(lr * scale * v.to(p.dtype) + lr * weight_decay * p * mask)


# A graph per stack shape (stack size, out, in), its kernels tuned to it. Not one dynamic-shape graph for all:
# Inductor tunes a dynamic graph's kernels (e.g. split or serial reductions) for the sizes it first compiles at, and
# its on-disk cache hands that choice to every later process. After a toy model's compile, the trainer's NorMuon
# step on its 38 hidden matrices ran in 6.5 ms against 1.8 ms compiled fresh (jobs 20233, 20234).
# The float hyperparameters are constants of a graph too: only the lr (a device tensor) may change between steps.
# Up to 64 graphs each, over Dynamo's default limit (a model here has 8-16 stack shapes).
# Compiled on first use, not at import: serving imports this module through the training code it shares, and the
# Kaggle image's torch (2.10) takes no per-region budget (`casmi.cuda_graph.compiled` falls back there).
# `tuned`: the same graphs with every matmul benchmarked against Inductor's Triton GEMM templates and the fastest
# kept. At the writer's stack shapes cuBLAS picks small-tile kernels that reach 0.4-56 TFLOP/s on these batched
# (k, m, m) / (k, m, n) products; a Triton template reached 183 on bmm(16x512x2048, 16x2048x512) (job 21367).
# Not bitwise: another kernel sums in another order (bf16 products, fp32 accumulation either way). The choice is
# measured once per shape and kept in Inductor's on-disk autotune cache, so a later process (or snapshot) reuses it.
@functools.cache
def _compiled(update, tuned: bool = False):
    return compiled(update, variants=64, fullgraph=True, mode="max-autotune-no-cudagraphs" if tuned else "default")


class Muon(torch.optim.Optimizer):
    """Single-device Muon (`normuon=False`) or NorMuon (`normuon=True`) for 2-D weights.

    Same-shape weights are updated as one stack; state (momentum, NorMuon's second moment) lives with
    the first weight of each shape. The step is scaled by sqrt(max(1, out / in)) as in torch.optim.Muon
    and modded-nanogpt. A group's `blocks` (default 1) splits each of its weights into that many equal row blocks,
    orthogonalised and scaled each on its own, as separate matrices: for fused projections (a (3d, d) qkv is
    Q, K and V, as modded-nanogpt orthogonalises them, where one block would take a sqrt(3) scale). `weight_decay` is decoupled and scaled by the scheduled lr (as in AdamW); for
    NorMuon it is cautious. Only the learning rate may change between steps (a group's other settings are
    constants of its compiled update: changing them recompiles it).

    A shape's stack is the group's weights of that shape that have a gradient. Its membership must not change
    between steps: the state rows belong to positions in the stack, so a weight without a gradient on one step
    (a head its loss skips) would shift every later weight onto another's momentum. `step` raises if it changes.

    `stacked=True` stores each shape's weights, and their gradients, as rows of one standing (k, out, in) tensor
    from construction on: every weight's `.data` and `.grad` become views of its shape's stacks, so a step updates
    the stack in place instead of gathering the weights and gradients into new stacks and copying the weights back
    (three passes over every hidden weight per step). The update is bitwise the same. Every weight of a group is in
    its shape's stack, with a gradient (zeros until written) that must stay that view: write gradients in place
    (`backward` accumulating, or `.grad.copy_`), and `zero_grad` zeroes the stacks. `step` raises if a weight's
    `.grad` was replaced or dropped. Unlike the gathering step, a weight is stepped whether or not its loss wrote a
    gradient (a zero gradient still moves it by momentum and weight decay), so a frozen weight (`requires_grad`
    False) is refused, and so is a group added after construction. Build it after the model is on its device and
    before anything holds a weight's old storage. A group's `blocks` applies to its standing stacks as to gathered ones (a (k, out, in) stack is
    stepped as its (k * blocks, out / blocks, in) view).

    `autotune=True` runs the update with autotuned matmuls (`_compiled(..., tuned=True)`): faster at the writer's shapes,
    equal to rounding, not bitwise.
    """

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
        # Per group, per shape: (weights, weight stack, gradient stack), when `stacked`.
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
        """As `torch.optim.Optimizer.zero_grad`; with `stacked`, the gradient stacks are zeroed whatever
        `set_to_none` (the weights' `.grad` views stay)."""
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
        """One shape's update, in place on its (k, out, in) weight stack and its state."""
        rows = shape[0] // group["blocks"]
        scale = max(1.0, rows / shape[1]) ** 0.5
        # (k, out, in) as (k * blocks, rows, in): views, so the steps update the stacks in place.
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
