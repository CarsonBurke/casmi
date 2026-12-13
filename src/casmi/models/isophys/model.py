from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from casmi.models.e2s.gpumatch import expand
from casmi.models.isophys.bilateral import BilateralBagHead, extract_peak_edge_features, pack_bilateral_bag_tokens
from casmi.models.isophys.config import IsoPhysConfig
from casmi.models.isophys.physics import ForwardPhysicsTrunk


def aggregate_bag_scores(
    spec_ll: torch.Tensor,
    spec_valid: torch.Tensor,
    spec_pair: torch.Tensor,
    spec_weight: torch.Tensor,
    n_pairs: int,
) -> torch.Tensor:
    dev = spec_ll.device
    sp = spec_pair.long().clamp(0, max(n_pairs - 1, 0))
    w = torch.where(spec_valid.bool(), spec_weight.float(), torch.zeros_like(spec_weight, dtype=torch.float32))
    num = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(0, sp, spec_ll.float() * w)
    den = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(0, sp, w).clamp(min=1e-6)
    return num / den


class IsoPhysModel(nn.Module):
    def __init__(self, cfg: IsoPhysConfig):
        super().__init__()
        self.cfg = cfg
        self.trunk = ForwardPhysicsTrunk(cfg)
        self.bilateral = BilateralBagHead(cfg) if cfg.bilat_enabled else None

    @property
    def output_layers(self) -> tuple[nn.Module, ...]:
        outs = list(self.trunk.output_layers)
        if self.bilateral is not None:
            outs.append(self.bilateral.head[-1])
        return tuple(outs)

    def encode_molecules(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        return self.trunk.encode_molecules(batch)

    def score_projected_bags(
        self,
        projected: torch.Tensor,
        fg_slot_bias: torch.Tensor | None,
        batch: dict[str, torch.Tensor],
        matching: dict[str, torch.Tensor],
        spec_bag: torch.Tensor,
        spec_pair: torch.Tensor,
        spec_weight: torch.Tensor,
        n_bags: int,
        n_pairs: int,
        *,
        edges: int,
        hits: int = 24,
        presorted: bool = True,
        ce_true: torch.Tensor | None = None,
        use_bilateral: bool = True,
        bilat_grad_scale: float | None = None,
    ) -> dict[str, torch.Tensor]:
        run_bilat = bool(use_bilateral and self.bilateral is not None)
        t_out = self.trunk.score_from_projected(
            projected,
            fg_slot_bias,
            batch,
            matching,
            spec_bag,
            n_bags,
            edges=edges,
            hits=hits,
            presorted=presorted,
            ce_true=ce_true,
            return_bilateral_inputs=run_bilat,
        )
        ll_gen_bag = aggregate_bag_scores(t_out["ll_gen"], batch["spec_valid"], spec_pair, spec_weight, n_pairs)
        ll_obs_bag = aggregate_bag_scores(t_out["spec_ll"], batch["spec_valid"], spec_pair, spec_weight, n_pairs)
        ll_miss_bag = aggregate_bag_scores(t_out["ll_miss"], batch["spec_valid"], spec_pair, spec_weight, n_pairs)

        if run_bilat:
            assert self.bilateral is not None
            g_scale = self.cfg.bilat_trunk_grad_scale if bilat_grad_scale is None else float(bilat_grad_scale)
            peak_edge = extract_peak_edge_features(
                t_out, batch, matching, self.trunk.n_items, self.trunk.lane_carrier, grad_scale=g_scale
            )
            packed = pack_bilateral_bag_tokens(
                t_out,
                peak_edge,
                batch,
                matching,
                spec_pair,
                n_pairs,
                self.cfg.bilat_p_obs,
                self.cfg.bilat_m_miss,
                self.cfg.n_energies,
                grad_scale=g_scale,
                use_cut_feats=self.cfg.bilat_cut_feats,
            )
            r_bilat = self.bilateral(packed)
        else:
            r_bilat = torch.zeros_like(ll_gen_bag)

        return {
            "ll_gen_bag": ll_gen_bag,
            "ll_obs_bag": ll_obs_bag,
            "ll_miss_bag": ll_miss_bag,
            "r_bilat": r_bilat,
            "score": ll_gen_bag + r_bilat,
            "spec_ll": t_out["spec_ll"],
            "ll_gen": t_out["ll_gen"],
            "ll_miss": t_out["ll_miss"],
            "smooth_log_m": t_out["smooth_log_m"],
            "ce_aux_loss": t_out["ce_aux_loss"],
            "explained": t_out["explained"],
            "unmatched_mass": t_out["unmatched_mass"],
            "edges": t_out["edges"],
            "edge_overflow": t_out["edge_overflow"],
            "hit_overflow": t_out["hit_overflow"],
        }

    def forward_ragged(
        self,
        v: dict[str, torch.Tensor],
        shape,
        *,
        n_bags: int | None = None,
        n_pairs: int | None = None,
        hits: int = 24,
        ce_true: torch.Tensor | None = None,
        use_bilateral: bool = False,
        bilat_grad_scale: float | None = None,
    ) -> dict[str, torch.Tensor]:
        batch, matching = expand(v, shape)
        projected, fg_slot_bias, _glob = self.encode_molecules(batch)
        S = batch["spec_valid"].shape[0]
        dev = projected.device
        spec_bag = v["i_bag"].long() if "i_bag" in v else torch.arange(S, device=dev)
        spec_pair = v["i_pair"].long() if "i_pair" in v else batch["spec_mol"].long()
        spec_weight = v["i_weight"].float() if "i_weight" in v else torch.ones((S,), device=dev, dtype=torch.float32)
        nb = int(shape.mols) if n_bags is None else int(n_bags)
        np_ = int(shape.mols) if n_pairs is None else int(n_pairs)
        return self.score_projected_bags(
            projected,
            fg_slot_bias,
            batch,
            matching,
            spec_bag,
            spec_pair,
            spec_weight,
            nb,
            np_,
            edges=shape.edges,
            hits=hits,
            presorted=True,
            ce_true=ce_true,
            use_bilateral=use_bilateral,
            bilat_grad_scale=bilat_grad_scale,
        )


def listwise_loss(
    scores: torch.Tensor,
    cand_valid: torch.Tensor,
    bag_weight: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    B = scores.shape[0]
    neg = -1e9
    valid = cand_valid.bool()
    bag_ok = valid[:, 0] & (valid.sum(dim=1) >= 2)
    masked = scores.float().masked_fill(~valid, neg)
    masked = torch.where(bag_ok[:, None], masked, torch.zeros_like(masked))
    log_p = F.log_softmax(masked, dim=1)
    nll = -log_p[:, 0]
    if label_smoothing > 0.0:
        cnt = valid.sum(dim=1).clamp(min=1).float()
        uni = -torch.where(valid, log_p, torch.zeros_like(log_p)).sum(dim=1) / cnt
        ce = (1.0 - float(label_smoothing)) * nll + float(label_smoothing) * uni
    else:
        ce = nll
    w = bag_ok.float() if bag_weight is None else bag_ok.float() * bag_weight.float()
    return (ce * w).sum() / w.sum().clamp(min=1.0)


def swap_variance_loss(
    scores_wrong: torch.Tensor,
    cand_valid: torch.Tensor,
    bag_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    valid = cand_valid.bool()
    cnt = valid.sum(dim=1)
    bag_ok = cnt >= 2
    sf = torch.where(valid, scores_wrong.float(), torch.zeros_like(scores_wrong, dtype=torch.float32))
    mean = sf.sum(dim=1, keepdim=True) / cnt.clamp(min=1).float()[:, None]
    var = torch.where(valid, (sf - mean).square(), torch.zeros_like(sf)).sum(dim=1) / cnt.clamp(min=1).float()
    w = bag_ok.float() if bag_weight is None else bag_ok.float() * bag_weight.float()
    return (var * w).sum() / w.sum().clamp(min=1.0)
