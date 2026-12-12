"""FIT 15-way reaction readout without candidate order, identity or prior price."""

import json
from time import perf_counter

import torch

from casmi import usage
from casmi.inverse import poly_reader
from scripts.discovery import atom_amplitude as amp
from scripts.discovery import poly_pack
from scripts.discovery.refit_model_data import require

NAME = "posterior"
MODULES = (poly_reader, amp, poly_pack, poly_pack.extract, *amp.MODULES)
EPOCHS = 16
CHECKS = tuple(range(1, EPOCHS + 1))
model = poly_reader.Reader
base = amp.base


def evaluate(net, pack, rows, labels, forced):
    widths = torch.tensor(amp.Fit.widths, device="cuda")
    bucket = torch.bucketize(pack.lengths(rows), widths)
    groups = bucket.argsort().split(bucket.bincount(minlength=len(widths)).tolist())
    scores = torch.empty((7, len(rows), 15), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for length, group in zip(amp.Fit.widths, groups, strict=True):
            for ids in group.split(max(8, 6144 // length)):
                if len(ids):
                    pred = net(*pack.gather(rows[ids], length))
                    scores[:, ids] = poly_reader.updates(pred).reshape(7, -1, 15)
    require(bool(torch.isfinite(scores).all()), "invalid scores")
    yy = labels[None, :, None].expand(7, -1, 1)
    rank = (scores.argsort(dim=-1, descending=True, stable=True) == yy).float().argmax(2) + 1
    ce = scores.logsumexp(2) - scores.gather(2, yy).squeeze(2)
    return dict(
        owners=len(rows),
        all=rank.float().reciprocal().mean(1).tolist(),
        natural=rank[:, ~forced].float().reciprocal().mean(1).tolist(),
        forced=rank[:, forced].float().reciprocal().mean(1).tolist(),
        ce=ce.mean(1).tolist(),
    )


class Fit(amp.Fit):
    epochs = EPOCHS
    network = staticmethod(model)

    def load(self):
        self.graph, self.held, self.target, self.val, self.rows, self.forced = poly_pack.training()
        self.address = torch.arange(len(self.target), device="cuda")
        self.axis = dict(features=poly_pack.PIN, training=len(self.rows), validation=len(self.val))

    def step(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        n = 128 if width <= 32 else 64 if width <= 64 else 32
        for ids in self.ids.split(n):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a, b, d, _ = self.net(*self.graph.gather(ids, width))
            combo = a + b
            scores = torch.stack((a, b, combo, combo.detach() + d)).reshape(4, n, 15)
            target = self.target[ids]
            ce = scores.logsumexp(2) - scores.gather(2, target.view(1, n, 1).expand(4, -1, 1)).squeeze(2)
            (ce.mean(0).sum() / amp.BATCH).backward()
            self.totals[0].add_(n)
            self.totals[1].add_((scores[-1].detach().argmax(1) == target).sum())
            self.totals[2].add_(ce[-1].detach().sum())
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optimizer.step()

    @torch.no_grad()
    def validate(self):
        labels = self.target[self.val]
        matched = evaluate(self.net, self.graph, self.val, labels, self.forced)
        full = evaluate(self.net, self.held, torch.arange(len(labels), device="cuda"), labels, self.forced)
        return dict(matched=matched, full=full, values=[full["all"][5], full["ce"][5]])


def make(pin):
    require(pin is None, "fresh")
    return Fit()


if __name__ == "__main__":
    base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = Fit()
        r = fit.epoch(32)
        r["val"] = fit.validate()
    print(
        json.dumps(
            dict(
                result=r,
                elapsed=perf_counter() - start,
                scope=scope.report(),
                process=usage.process(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )
