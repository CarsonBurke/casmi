"""CPU-only synthetic V5 legality microbenchmark. No chemistry or model inputs."""

from __future__ import annotations

from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.denovo.tokens import Vocab
from casmi.writer.feasibility import CompletionMask, FeasibleWorkspace


def fixture(n=1024, size=44):
    symbols = set("()=#-:1234567890BCNOPSFIbcnops")
    vocab = Vocab.build(
        symbols
        | set(
            [
                "Cl",
                "Br",
                "%10",
                "%11",
                "[NH+]",
                "[N+]",
                "[N-]",
                "[NH2+]",
                "[NH3+]",
                "[O-]",
                "[O+]",
                "[nH]",
                "[n+]",
                "[nH+]",
                "[C+]",
                "[C-]",
                "[P+]",
                "[S+]",
                "[S-]",
            ]
        )
    )
    assert len(vocab.tokens) == 52
    stems = (
        "C1CCCCC1",
        "CC(O)CC(=O)O",
        "CCN(C)CCOc1ccccc1",
        "C12CCC1CC2",
        "C(C(C1))1",
        "OC(=O)C(N)CC",
        "C#CC=C",
        "c1ccc(C(=O)O)cc1",
    )

    def row(i):
        text = "C" * (i % 4)
        while True:
            stem = stems[(i + len(text)) % len(stems)]
            if len(text) + len(stem) > size:
                return vocab.encode(text + "C" * (size - len(text)))
            text += stem

    ids = torch.as_tensor(np.stack([row(i) for i in range(n)]), dtype=torch.long)
    return vocab, ids[:, 1:].T.contiguous()


class Replay:
    def __init__(self, vocab, stream, length, mode):
        atoms = torch.tensor(vocab.atoms(), dtype=torch.float32)
        self.trajectory = stream
        self.initial = atoms[stream].sum(0)
        self.position = torch.tensor(0)
        self.live = torch.ones(stream.shape[1], dtype=torch.bool)
        remaining = torch.zeros_like(self.initial)
        grammar = None
        if mode != "native":
            grammar = CompletionMask(vocab, remaining, self.position, length, syntax=mode == "syntax")
            assert grammar.syntax == (mode == "syntax")
        self.legal = GuidedDecodeWorkspace._legal if grammar is None else FeasibleWorkspace._legal
        self.state = SimpleNamespace(
            vocab=vocab,
            atoms=atoms,
            remaining=remaining,
            grammar=grammar,
            done=~self.live,
            score_cond=torch.zeros(len(self.live)),
        )

    def run(self, check=False):
        s = self.state
        self.position.zero_()
        s.remaining.copy_(self.initial)
        if s.grammar is not None:
            s.grammar.reset()
        masks = []
        for token in self.trajectory:
            self.position.add_(1)
            allowed, inactive, failed = self.legal(s)
            if check:
                assert not inactive.any() and not failed.any()
                assert allowed.gather(1, token[:, None]).all()
                masks.append(allowed)
            if s.grammar is not None:
                s.grammar.advance(token, self.live)
            s.remaining.sub_(s.atoms[token])
        if check:
            assert not s.remaining.any()
            return torch.stack(masks)


@torch.inference_mode()
def profile(length):
    v, stream = fixture()
    modes = ("native", "capacity", "syntax")
    tests = [Replay(v, stream, length, mode) for mode in modes]
    masks = [test.run(check=True) for test in tests]
    assert not (masks[1] & ~masks[0]).any() and not (masks[2] & ~masks[1]).any()
    support = [int(m.sum()) for m in masks]
    del masks
    timings = [[] for _ in tests]
    for _ in range(3):
        for idx in (0, 1, 2, 2, 1, 0):
            start = perf_counter_ns()
            tests[idx].run()
            timings[idx].append((perf_counter_ns() - start) / len(stream) / 1000)
    for name, times, choices in zip(modes, timings, support, strict=True):
        print(
            "length",
            length,
            name,
            "steps",
            stream.numel(),
            "choices",
            choices,
            "removed",
            round(1 - choices / support[0], 5),
            "median_us",
            round(median(times), 2),
            "min_max_us",
            tuple(round(f(times), 2) for f in (min, max)),
            "vs_native",
            round(median(timings[0]) / median(times), 3),
        )


def main():
    torch.set_num_threads(1)
    with usage.Scope(whole=True) as scope:
        for length in (162, 46):
            profile(length)
    print(scope.report(), usage.process())


if __name__ == "__main__":
    main()
