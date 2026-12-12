from __future__ import annotations

import torch

from casmi.nn.cuda_graph import GraphedStep, StaticBatch
from casmi.nn.training import GradNorms


class TrainStep(GraphedStep):
    def __init__(self, model: torch.nn.Module, fwd, opts: list[torch.optim.Optimizer], ema, batch: StaticBatch,
                 spectra_per_batch: float, max_grad_norm: float = 1.0, warmup: int = 3, *,
                 acquisition_augmentation: bool = False, initial_step: int = 0):
        super().__init__(batch, warmup)
        self.model, self.fwd, self.opts, self.ema = model, fwd, opts, ema
        self.spectra_per_batch, self.max_grad_norm = spectra_per_batch, max_grad_norm
        self.params = list(model.parameters())
        self.grad_norms = GradNorms(model)
        self.diag_names = self.grad_norms.names + [
            "diag/noise_gate_mean", "diag/noise_gate_min", "diag/noise_gate_max", "diag/logit_absmax"]
        device = self.params[0].device
        self.aug_step = torch.tensor(initial_step, device=device) if acquisition_augmentation else None
        self.grad_norm = torch.zeros((), device=device)
        self.diag = torch.zeros(len(self.diag_names), device=device)
        self.totals = torch.zeros(2, device=device, dtype=torch.float64)

    def _prepare(self) -> None:
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self) -> None:
        batch = self.batch.views
        if self.aug_step is not None:
            from casmi.models.forward.acquisition import augment

            batch = augment(batch, self.aug_step)
            self.aug_step.add_(1)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.fwd(batch)
        spec_ll = out["spec_ll"]
        (-spec_ll.sum() / self.spectra_per_batch).backward()
        with torch.no_grad():
            norms = self.grad_norms()
            valid = self.batch.views["spec_valid"]
            n = valid.sum()
            gate = out["noise_gate"]
            real = self.batch.views["peak_w"] > 0 if "peak_log_noise" in out else valid
            gate_stats = [torch.where(real, gate, 0).sum() / real.sum().clamp(min=1),
                          torch.where(real, gate, torch.inf).amin(), torch.where(real, gate, -torch.inf).amax(),
                          out["logit_absmax"]]
            self.diag.copy_(torch.stack(norms + gate_stats))
            self.grad_norm.copy_(torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm, foreach=True))
            for opt in self.opts:
                opt.step()
            if self.ema is not None:
                self.ema.update()
            self.totals += torch.stack([-spec_ll.sum(), n]).double()
