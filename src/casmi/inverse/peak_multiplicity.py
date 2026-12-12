"""Assigned ion evidence with chemistry restricted to the frozen physical mark."""

from casmi.inverse import directed_peak


class Reader(directed_peak.Reader):
    """Same acquisition, opportunity and yield architecture without a directional route input."""

    def __init__(self, width=192, depth=4):
        super().__init__(width, depth)
        del self.site

    def forecast(self, ions, sites, count):
        import torch
        from torch.nn import functional as F

        x, same, valid = directed_peak.measurements(ions)
        carrier = self.carrier(ions[..., 6].long())
        h = self.observation(torch.cat((x, carrier), -1))
        bias = same.to(h.dtype).masked_fill(~valid[:, None], -torch.inf)[:, None]
        for layer in self.layers:
            h = layer(h, bias)
        local = F.silu(self.count(count) + self.head(h)[:, None])
        return self.outputs(local + self.context(local)).float()
