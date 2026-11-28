"""Writer V5 decoder with learned memory for the frozen substructure posterior."""

from __future__ import annotations

import torch
from torch import nn

from casmi.aligned.writer import Writer
from casmi.specworld.substructure import EXPANDED_FINGERPRINT_BITS

POSTERIOR_TOKENS = 4


class NaturalProductWriter(Writer):
    """Use one learned token per block of calibrated fingerprint probabilities."""

    def __init__(self, config, vocab):
        super().__init__(config, vocab)
        width = EXPANDED_FINGERPRINT_BITS // POSTERIOR_TOKENS
        self.posterior_projection = nn.Parameter(torch.empty(POSTERIOR_TOKENS, width, config.d))
        nn.init.normal_(self.posterior_projection, std=width ** -.5)
        self.posterior_position = nn.Parameter(torch.empty(POSTERIOR_TOKENS, config.d))
        nn.init.normal_(self.posterior_position, std=config.d ** -.5)
        self.posterior_norm = nn.LayerNorm(config.d)

    def posterior_memory(self, probability: torch.Tensor) -> torch.Tensor:
        blocks = probability.unflatten(-1, (POSTERIOR_TOKENS, -1))
        # Square roots compress the dominant differences among rare probabilities.
        projected = torch.einsum("btk,tkd->btd", blocks.sqrt(), self.posterior_projection)
        return self.posterior_norm(projected + self.posterior_position)

    def prior_logits(self, tokens: torch.Tensor, formula: torch.Tensor) -> torch.Tensor:
        """The sequence likelihood for a formula alone, sharing the full Writer decoder."""
        memory, mask = self.encode_formula(formula)
        tokens = tokens.long()
        remaining = self.heavy(formula)[:, None] - self.token_atoms[tokens].cumsum(1)
        return self.decode(tokens, remaining, memory, mask)

    def conditioned_logits(
        self, tokens: torch.Tensor, formula: torch.Tensor, evidence: dict[str, torch.Tensor],
        probability: torch.Tensor,
    ) -> torch.Tensor:
        return self(tokens, formula, evidence, extra_memory=self.posterior_memory(probability))
