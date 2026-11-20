"""G, the edit head: per (seed, cut, delta) a logit that the cut's substituent should be replaced by one whose
formula differs by delta (`docs/history/omni-model-2026-11-15.md`, "The network"). Owner: none in build 1.

Interface only. H1 failed (ABLATIONS "One-model toy tests"): a spectrum score over a seed's cuts adds +.017 reach@300
and the serving order already ranks the best reaching seed at median 1, so G is last on the ladder, its switch is
off by default and seeds keep their serving order. A learned G is built only if a later measurement reopens it. The
contract stays so that the batch layout (`OmniShape.edits`, `contracts.Edits`) and the objective (`objective.edit_ce`)
need no change if it is.

Form, when built: inputs the seed's structure-table rows on each side of the cut (the 1-cut fragment `o_frag` and
its complement), q_p at the peaks near u and u + delta, the option's delta; a pair's value is the log-sum-exp over
its options; training is teacher-forced (seed, truth) one-exchange pairs, leave-self-out by metric key, the truth's
spectra as the query, negatives the seed's other cuts and substituent formulas.
"""

from __future__ import annotations

import torch
from torch import nn

from casmi.omni.contracts import Edits, QueryOut, StructureOut


class EditHead(nn.Module):
    def __init__(self, d_row: int, d_q: int, d: int):
        super().__init__()
        self.d_row, self.d_q, self.d = d_row, d_q, d
        self.output_layers: tuple[nn.Linear, ...] = ()

    def forward(self, s: StructureOut, q: QueryOut | None, batch: dict[str, torch.Tensor], g: Edits) -> torch.Tensor:
        """(options,) float32 logits of every option of the batch's edit pairs."""
        raise NotImplementedError("G is not built in build 1 (H1 failed)")
