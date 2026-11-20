"""Connect the fragment channel to c2-rank's independent listwise judge."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from casmi.e2s.fragment_channel import FRAGMENT_WIDTH, FragmentChannel, fragment_features

MOLECULE_WIDTH = 4 * (FRAGMENT_WIDTH + 1)


def molecule_summary(store, row):
    """Mean fragment chemistry and log fragment count by cut depth."""
    formulas, masses = store.formula_table(row)
    low, high, cuts, cut_bonds, formula = store.fragments(row)
    bonds, bond_feat = store.bond_arrays(row)
    values = fragment_features(formulas, masses, formula, low, high, cuts, cut_bonds,
                               bonds, bond_feat, store.atoms(row))
    summary = np.zeros((4, FRAGMENT_WIDTH + 1), np.float32)
    counts = np.bincount(cuts, minlength=4)
    np.add.at(summary[:, :-1], cuts, values)
    summary[:, :-1] /= counts[:, None].clip(min=1)
    summary[:, -1] = np.log1p(counts) / 10
    return summary.ravel()


class MoleculeFragmentChannel(nn.Module):
    """Graph-only control using all available enumerated fragments."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.project = nn.Sequential(nn.Linear(MOLECULE_WIDTH, 32), nn.SiLU(), nn.Linear(32, width))
        self.register_buffer("features", None, persistent=False)

    def use_features(self, features):
        self.features = torch.from_numpy(features)

    def forward(self, ids, hidden):
        if ids.device.type != "cpu":
            raise ValueError("The molecule fragment control requires host pair IDs")
        return self.project(self.features[ids].to(hidden.device))


class NullFragmentChannel(nn.Module):
    """Leave the Judge's channel input width fixed for the token-only control."""

    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, ids, hidden):
        return hidden.new_zeros((len(hidden), self.width))


class IndependentFragmentJudge(nn.Module):
    """PairTable-compatible judge with candidate tokens and physical evidence.

    The proposal writer's token likelihoods or provenance are not model inputs.
    The underlying listwise judge owns the output and can accept additional
    channels, such as the retrieved library analog graph.
    """

    def __init__(self, vocab, channel: FragmentChannel | MoleculeFragmentChannel | NullFragmentChannel, channels=()):
        super().__init__()
        from casmi.aligned.head import Judge

        self.model = Judge(vocab, channels=[channel, *channels], writer_free=True, d=64, layers=1, hidden=64)

    @property
    def fragments(self) -> FragmentChannel:
        return self.model.channels[0]

    def forward(self, tokens, terms, seg, pos, pairs, group, kind=None, ids=None):
        return self.model(tokens, terms, seg, pos, pairs, group, ids=ids)
