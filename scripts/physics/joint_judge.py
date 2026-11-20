"""Connect the fragment channel to c2-rank's independent listwise judge."""

from __future__ import annotations

from torch import nn

from casmi.e2s.fragment_channel import FragmentChannel


class IndependentFragmentJudge(nn.Module):
    """PairTable-compatible judge with candidate tokens and physical evidence.

    The proposal writer's token likelihoods or provenance are not model inputs.
    The underlying listwise judge owns the output and can accept additional
    channels, such as the retrieved library analog graph.
    """

    def __init__(self, vocab, channel: FragmentChannel, channels=()):
        super().__init__()
        from casmi.aligned.head import Judge

        self.model = Judge(vocab, channels=[channel, *channels], writer_free=True, d=64, layers=1, hidden=64)

    @property
    def fragments(self) -> FragmentChannel:
        return self.model.channels[0]

    def forward(self, tokens, terms, seg, pos, pairs, group, kind=None, ids=None):
        return self.model(tokens, terms, seg, pos, pairs, group, ids=ids)
