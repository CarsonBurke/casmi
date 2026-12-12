"""Optional, conservative next-token constraints for the V5 sample workspace.

Use FeasibleWorkspace in place of GuidedDecodeWorkspace at construction. The
native score, temperature, RNG, guidance and failure handling remain in charge.
The mask renormalizes probabilities, so changing it does change the sampling law.

Soundness is relative to complete, valid Writer SMILES at this heavy inventory
and sequence length. No neutrality, valence, organic-only chemistry, hydrogen
target or connectedness assumptions are imposed on the generated molecule.
This is a necessary check. A permitted prefix need not have a valid completion.
"""

from __future__ import annotations

import re

import numpy as np
import torch

from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.denovo.tokens import SPECIALS, Vocab

_START, _READY, _OPEN, _NEED, _BOND = range(5)
_SKIP, _ATOM, _LEFT, _RIGHT, _LABEL, _EDGE, _DOT = range(7)
_ATOM_TEXT = re.compile(r"(?:Cl|Br|[BCNOPSFIbcnops]|\[[^\[\]\s]+\])")
_LABEL_TEXT = re.compile(r"(?:[0-9]|%[0-9]{2})")
_PUNCT = {"(": _LEFT, ")": _RIGHT, ".": _DOT, **dict.fromkeys("-=#:$/\\~", _EDGE)}


def _classify(token):
    if token in SPECIALS:
        return _SKIP
    if _ATOM_TEXT.fullmatch(token):
        return _ATOM
    if _LABEL_TEXT.fullmatch(token):
        return _LABEL
    return _PUNCT.get(token, -1)


def _syntax(kinds, cost):
    """Extra outstanding slots after the choice. Impossible states use infinity."""
    debit = np.full((5, len(kinds)), np.inf, np.float32)
    state = np.zeros_like(debit, dtype=np.int64)
    # An atom supplies one unit already reserved by the heavy inventory,
    # unless it is a zero-cost token such as explicit [H].
    atom = kinds == _ATOM
    debit[:, atom] = -cost[atom]
    state[:, atom] = _READY
    for k, used, after in ((_LEFT, 1, _OPEN), (_RIGHT, -1, _READY), (_EDGE, 0, _BOND), (_DOT, 0, _NEED)):
        debit[_READY, kinds == k] = used
        state[_READY, kinds == k] = after
    # Branches may begin with a bond. A disconnected component still needs an atom.
    for k in (_DOT, _EDGE):
        debit[_OPEN, kinds == k] = 0
        state[_OPEN, kinds == k] = _NEED
    # Ring labels are resolved separately according to whether they are open.
    state[:, kinds == _LABEL] = _READY
    return debit, state


class CompletionMask:
    """References the native remaining [rows, elements] and next slot scalar.

    Position p is post-step: BOS occupies 0, the first sample fills 1. After
    choosing at p there are L - 1 - p slots left. In every completion a heavy
    atom, a closing parenthesis, each open ring digit and EOS use separate
    tokens. Opening a branch or ring creates one more such obligation.
    Unsupported lexical alphabets fall back to the heavy-capacity bound alone.
    """

    def __init__(
        self, vocab: Vocab, remaining: torch.Tensor, position: torch.Tensor, length: int, *, syntax=True
    ):
        matrix = vocab.atoms()
        if (
            vocab.tokens[:3] != SPECIALS
            or len(vocab.tokens) != len(set(vocab.tokens))
            or length < 2
            or remaining.ndim != 2
            or remaining.shape[1] != matrix.shape[1]
            or position.ndim
            or position.device != remaining.device
            or position.dtype != torch.long
            or (matrix < 0).any()
            or (matrix.sum(1) > 1).any()
            or matrix[:3].any()
        ):
            raise ValueError("expected V5 single-element tokens and a scalar next position")
        self.remaining, self.position, self.length = remaining, position, length
        self.eos = vocab.eos
        rows, device = len(remaining), remaining.device

        def tensor(value, dtype=torch.long):
            return torch.as_tensor(value, device=device, dtype=dtype)

        self.column = tensor(matrix.argmax(1))
        cost = matrix.sum(1).astype(np.float32)
        self.cost = tensor(cost, torch.float32)
        kinds = np.array([_classify(t) for t in vocab.tokens])
        self.syntax = bool(syntax and np.all(kinds >= 0))
        self.zero_atom = bool(np.any((kinds == _ATOM) & (cost == 0)))
        self.disconnected = "." in vocab.tokens
        if not self.syntax:
            return
        debit, transitions = _syntax(kinds, cost)
        self.debit = tensor(debit, torch.float32)
        self.transition = tensor(transitions)
        self.kind = tensor(kinds)
        self.left, self.right, self.dot = (vocab.index.get(t) for t in ("(", ")", "."))
        # Normalise numeric label aliases. Zero is reserved as a scratch column.
        labels = {}
        by_id = np.zeros(len(kinds), np.int64)
        ring = np.flatnonzero(kinds == _LABEL)
        for i in ring:
            label = int(vocab.tokens[i].lstrip("%"))
            by_id[i] = labels.setdefault(label, 1 + len(labels))
        self.has_rings = bool(len(labels))
        self.ring_ids = tensor(ring)
        self.label = tensor(by_id)
        self.ring_slot = tensor(by_id[ring])
        self.edge_ids = tensor(np.flatnonzero(kinds == _EDGE))
        self.has_edges = bool((kinds == _EDGE).any())

        def zeros(*shape):
            return torch.zeros(rows, *shape, dtype=torch.long, device=device)

        self.state, self.depth, self.seen, self.head, self.opened = (zeros() for _ in range(5))
        self.parents = zeros(length)
        self.rings = zeros(1 + len(labels))

    def reset(self, hydrogens=None):
        # Hydrogen counts are intentionally not used by this predicate.
        if self.syntax:
            for buf in (self.state, self.depth, self.seen, self.head, self.opened, self.rings):
                buf.zero_()
            # Unreachable stack entries are overwritten on push.

    def _room(self, depth, left):
        """Upper bound on distinct future ring partners of the current atom.

        Each open label from this atom must end on a different atom. Only
        ancestors on the branch stack or future atoms can become current.
        With an empty stack and no dot, the very first new atom is already
        joined to this one by a chain bond and cannot be a ring partner.
        """
        room = depth + left
        if not self.disconnected:
            room = room - ((depth == 0) & (left > 0)).long()
        return room

    def allowed(self):
        # Equivalent to (atoms[None] <= remaining[:, None]).all(-1) for
        # nonnegative V5 inventories. No batch × vocab × elements array.
        inventory = self.remaining.index_select(1, self.column) >= self.cost
        left = self.remaining.sum(-1)
        slack = (self.length - 1 - self.position) - left - 1
        if not self.syntax:
            ok = inventory & (slack[:, None] >= -self.cost)
            ok[:, :3] = False
            ok[:, self.eos] = left == 0
            return ok

        origins = self.rings[:, 1:]
        opened = (origins != 0).sum(-1)
        slack = slack - self.depth - opened
        ok = inventory & (self.debit.index_select(0, self.state) <= slack[:, None])
        available = left > 0
        if self.zero_atom:
            # Without any remaining heavy atom, reserve an additional atom
            # token for an empty branch or a new component.
            available = available | (slack >= 1)
        if self.left is not None:
            branch = available if not self.zero_atom else ((left > 0) | (slack >= 2))
            ok[:, self.left] &= branch
        if self.dot is not None:
            ok[:, self.dot] &= available
        if self.right is not None:
            closing = self.depth > 0
            if self.has_rings and not self.zero_atom:
                parent = self.parents.gather(1, self.depth[:, None])
                closing = closing & ((origins == parent).sum(-1) <= self._room(self.depth - 1, left))
            ok[:, self.right] &= closing

        ready = self.state == _READY
        if self.has_edges and not self.zero_atom:
            # With no more atoms and no return to another endpoint a bond
            # can only prefix an existing ring closure.
            possible = (left > 0) | (ready & ((self.depth > 0) | (opened > 0)))
            ok.index_copy_(1, self.edge_ids, ok.index_select(1, self.edge_ids) & possible[:, None])
        if self.has_rings:
            opening = slack >= 1
            if not self.zero_atom:
                count = (origins == self.head[:, None]).sum(1)
                opening = opening & (count < self._room(self.depth, left))
                # Every label pair consumes one edge of a simple graph. A
                # connected spelling already spends n-1 edges on its tree.
                n = self.seen + left
                max_rings = n * (n - 1) / 2
                if not self.disconnected:
                    max_rings = max_rings - (n - 1)
                opening = opening & (self.opened < max_rings)
            start = self.rings.index_select(1, self.ring_slot)
            close = (start != self.head[:, None]) & (slack[:, None] >= -1)
            ring = (ready | (self.state == _BOND))[:, None] & torch.where(start > 0, close, opening[:, None])
            ok.index_copy_(1, self.ring_ids, ring)
        ok[:, self.eos] = (left == 0) & ready & (self.depth == 0) & (opened == 0)
        return ok

    def advance(self, token, active):
        """Update exactly the rows that accepted a token, before native heavy subtraction."""
        if not self.syntax:
            return
        kind = self.kind[token]
        atom = active & (kind == _ATOM)
        push = active & (kind == _LEFT)
        pop = active & (kind == _RIGHT)
        if self.has_rings:
            slot = torch.where(active, self.label[token], 0)[:, None]
            old = self.rings.gather(1, slot)[:, 0]
            new = (slot[:, 0] > 0) & (old == 0)
            self.opened.add_(new.long())
            self.rings.scatter_(1, slot, torch.where(new, self.head, 0)[:, None])
        before = self.parents.gather(1, self.depth[:, None])[:, 0]
        self.depth.add_(push.long() - pop.long())
        # Writing a non-push into column zero cannot change an active parent.
        self.parents.scatter_(
            1, torch.where(push, self.depth, 0)[:, None], torch.where(push, self.head, 0)[:, None]
        )
        self.seen.add_(atom.long())
        self.head.copy_(torch.where(atom, self.seen, torch.where(pop, before, self.head)))
        self.state.copy_(torch.where(active, self.transition[self.state, token], self.state))


class FeasibleWorkspace(GuidedDecodeWorkspace):
    """Opt-in replacement using the GuidedDecodeWorkspace sampling ABI.

    Construct before graph capture. The existing strict_smiles modes remain
    separate. A zero placeholder satisfies the optional grammar lifecycle API
    for callers that only supply heavy counts.
    """

    def __init__(self, *args, syntax=True, strict_smiles=False, **kwargs):
        if strict_smiles not in (False, None, "none"):
            raise ValueError("choose one grammar mode")
        super().__init__(*args, strict_smiles=False, **kwargs)
        expected = torch.as_tensor(self.vocab.atoms(), device=self.atoms.device, dtype=self.atoms.dtype)
        if not torch.equal(self.atoms, expected):
            raise ValueError("token costs disagree with V5 vocabulary")
        self.grammar = CompletionMask(
            self.vocab, self.remaining, self.cond_cache.position, self.length, syntax=syntax
        )
        self._unused_h = torch.zeros(self.q_batch, device=self.token.device, dtype=torch.long)

    def _legal(self):
        allowed = self.grammar.allowed()
        inactive = self.done | ~self.score_cond.isfinite()
        failed = ~allowed.any(-1) & ~inactive
        return allowed, inactive | failed, failed

    def reset(self, heavy, hydrogens=None):
        super().reset(heavy, self._unused_h if hydrogens is None else hydrogens)

    def sample_rounds(self, heavy, rounds, *, hydrogens=None, max_steps=None, early_exit_frac=1.0):
        return super().sample_rounds(
            heavy,
            rounds,
            hydrogens=self._unused_h if hydrogens is None else hydrogens,
            max_steps=max_steps,
            early_exit_frac=early_exit_frac,
        )
