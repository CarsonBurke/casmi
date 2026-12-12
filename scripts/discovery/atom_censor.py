"""Randomize access to trace-ion fragment support during K3 training."""

import sys

import torch

from casmi import usage
from scripts.discovery import atom_triad as triad
from scripts.discovery import atom_triage_issue as rollout

NAME = "censor"
MODULES = (triad, *triad.MODULES, rollout)
EPOCHS = triad.EPOCHS
CHECKS = triad.CHECKS


def censor(query, cutoff):
    q = query[..., :4].contiguous().clone()
    q[..., 3].masked_fill_(query[..., 4] < cutoff, 0.0)
    return q


class Reader(triad.Reader):
    deployed = False

    def measurements(self, p):
        s = super().measurements(p)
        abundance = p.context[..., 0].square()
        relative = abundance / abundance.amax(1, keepdim=True).clamp_min(1.0e-20)
        return s._replace(query=torch.cat((s.query, relative[..., None]), -1))

    def molecules(self, g):
        z = super().molecules(g)
        return z._replace(table=(z.table, z.prior)) if self.deployed else z

    def scores(self, z, s, controls=False, control="joint"):
        score = super().scores
        if not self.deployed:
            threshold = (
                0.01 * (torch.rand((len(s.vector), 1), device=s.query.device) < 0.5)
                if torch.is_grad_enabled()
                else 0.0
            )
            return score(z, s._replace(query=censor(s.query, threshold)))
        table, unpriced = z.table
        price = (z.prior - unpriced).view(len(s.vector), -1)
        z = z._replace(table=table)

        def at(cut):
            return score(z, s._replace(query=censor(s.query, cut)))[2]

        full, strong = at(0.0), at(0.01)
        primary = full, strong, full - strong + price
        if not controls:
            return primary
        return *primary, *(full - at(cut) + price for cut in (0.003, 0.03, 0.1))


def model():
    net = Reader(triad.reader.base.AtomIon())
    net.deployed = True
    return net


def make(pin):
    fit = triad.make(pin)
    old = fit.net
    net = Reader(old.core)
    net.update, net.competition, net.events = old.update, old.competition, old.events
    fit.net = net
    return fit


if __name__ == "__main__":
    with usage.Scope() as scope:
        rollout.run(NAME, sys.argv[1], scope)
