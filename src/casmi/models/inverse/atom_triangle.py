"""Directed pair routing between complementary ion-assignment heads."""

import torch
from torch import nn


def joint_mass(x, y, weight, separate=False):
    w = weight[..., None].to(x.dtype)
    if separate:
        return (x * w).sum(-2).unsqueeze(-1) @ (y * w).sum(-2).unsqueeze(-2)
    return (x * w).transpose(-1, -2) @ y


class Routes(nn.Module):
    def __init__(self):
        super().__init__()
        self.roles = nn.Linear(128, 2 * 4 * 16, bias=False)
        self.scales = nn.Parameter(torch.tensor([[2.0, 1.0, 0.75, 1.0, 0.5]] * 4))

    def forward(self, sites, edges, valid, assigned, influence, control):
        b, h, p, k, n = assigned.shape
        a = assigned.permute(0, 3, 1, 2, 4).contiguous()
        other = a.roll(-1, 2)
        weights = influence.transpose(1, 2)[:, None]
        co = joint_mass(a, other, weights, control == "marginal")
        # Hand the response of a shared third site to each pair, including
        # sites whose own posterior receives weight from a different ion.
        u, v = self.roles(sites).view(b, k, n, 2, h, 16).permute(3, 0, 1, 4, 2, 5).unbind()
        bond, observed, direct, two, gain = self.scales.to(a.dtype).T[:, :, None, None].unbind()
        affinity = (u @ v.transpose(-1, -2)) * 0.25
        link = edges.reshape(b, k, h, n, n)
        supported = valid.view(b, k, 1, n)
        strength = (co * 64).tanh()
        relation = affinity + link * bond + observed * strength
        move = relation.masked_fill(~supported[..., None, :], -1.0e4).softmax(-1).to(a.dtype)
        move = move * supported[..., None]
        via = move @ move
        transition = direct * move + two * via
        back = other @ transition.transpose(-1, -2)
        # Preserve the average site energy of the provisional assignment.
        back = back - (back * a).sum(-1, keepdim=True)
        return (gain * back).permute(0, 2, 3, 1, 4)
