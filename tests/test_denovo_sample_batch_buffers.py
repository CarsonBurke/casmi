"""CPU orchestration proof: reused decoder buffers cannot overwrite earlier draws."""
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from casmi.denovo import fast_decode, sample


def test_sample_materializes_reused_full_and_partial_workspace_in_order(monkeypatch):
    monkeypatch.setattr(torch, 'autocast', lambda *a, **k: nullcontext())
    monkeypatch.setattr(torch, 'compile', lambda fn, **k: fn)
    monkeypatch.setattr(sample, '_prepare', lambda *a: (None, torch.empty(0)))
    condition = sample.GeneratorCondition(torch.zeros(1, 2), torch.zeros(1, 1),
                                         torch.zeros(1), torch.zeros(1))
    model = SimpleNamespace(config=SimpleNamespace(max_len=4),
                            encode=lambda **k: (torch.empty(0), torch.empty(0)))
    states, calls = {}, []

    class Workspace:
        def __init__(self, width):
            self.width, self.serial = width, 0
            self.ids = torch.empty(width, 4, dtype=torch.long)
            self.scores = torch.empty(width)

        def import_rng(self, source):
            calls.append(('import', self.width))

        def export_rng(self, source):
            calls.append(('export', self.width))

        def run(self, heavy, *, manage_rng):
            assert manage_rng is False
            self.serial += 1
            self.ids.fill_(self.width * 10 + self.serial)
            self.scores.fill_(-self.width * 10 - self.serial)
            return self.ids, self.scores

    def workspace(model, vocab, memory, mask, atoms, width, *args):
        states[width] = Workspace(width)
        return states[width]

    monkeypatch.setattr(fast_decode, 'workspace', workspace)
    result = sample.sample_decode(model, object(), condition, 'CH4', draws=5,
                                  batch_size=2, rng=torch.Generator())
    assert result.sequences == ((21,) * 4, (21,) * 4, (22,) * 4, (22,) * 4, (11,) * 4)
    assert result.log_probabilities == (-21., -21., -22., -22., -11.)
    assert calls == [('import', 2), ('export', 2), ('import', 1), ('export', 1)]
