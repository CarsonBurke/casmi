"""Finite-population partition, hard replay, and batch privacy on tiny graphs."""

from types import SimpleNamespace

import pytest
import torch

from casmi.inverse import exchange, isomer, pair_objective, replay_rivals


class Table:
    def __init__(self, counts, batch):
        self.counts = torch.tensor(counts)
        self.groups = torch.repeat_interleave(torch.arange(len(counts)), self.counts)
        self.bits = (torch.arange((sum(counts) + 1) * 16).reshape(-1, 16).float().sin() > 0).float()
        self.bits[-1].zero_()
        self.groups = torch.cat((self.groups, torch.tensor([-1])))
        self.rows = torch.zeros(24, 1, batch, dtype=torch.long)
        self.owners = SimpleNamespace(packed=torch.zeros(batch - 1))

    def gather(self, addr):
        group = self.groups[addr]
        n = self.counts[group].float()
        return self.bits[addr], group, (n / 32).clamp_min(1).log()


def contest(memory, ids, addresses, comp, live):
    _, group, logw = memory.table.gather(addresses)
    return memory.prepare(ids, addresses, comp, live, group, logw)


def test_all_24_passes_with_empty_exhaustive_partial_wrap_and_unseen_groups():
    counts = [0, 1, 16, 31, 32, 33, 60, 64, 95, 112, 767, 768, 12505]
    n = len(counts)
    table = Table(counts, n + 1)
    memory = replay_rivals.Replay(table)
    ids = torch.tensor([*range(n), 0])
    live = torch.arange(n + 1) < n
    pool = [torch.where(table.groups == g)[0] for g in range(n)]
    history = [set() for _ in counts]
    top = [None] * n
    for step in range(24):
        packet = [p[(torch.arange(min(len(p), 32)) + 32 * step) % max(len(p), 1)] for p in pool]
        addresses = torch.cat((*packet, torch.full((4,), memory.sentinel))).flip(0)
        draw = contest(memory, ids, addresses, ids, live)
        raw = draw.addresses.float()
        memory.advance(draw, live, raw)
        assert not draw.multiplicity[-1].any()
        torch.testing.assert_close(draw.multiplicity[:-1].sum(1), table.counts.float())
        for i, choices in enumerate(packet):
            actual = draw.addresses[i, draw.multiplicity[i] > 0].tolist()
            assert len(actual) == len(set(actual)) and set(choices.tolist()) <= set(actual) <= set(
                pool[i].tolist()
            )
            assert draw.fresh[i].sum() == len(set(choices.tolist()) - history[i])
            if top[i] is not None:
                assert top[i] in actual
            history[i].update(choices.tolist())
            stored = memory.history[i]
            assert sorted(stored[stored != memory.sentinel].tolist()) == sorted(history[i])
            if len(choices):
                top[i] = max(history[i])
                assert memory.winner[i] == top[i]
    assert (memory.steps[:n] == 24).all()
    assert not memory.steps[n:].any()
    assert (memory.history[n:] == memory.sentinel).all()


def test_owner_specific_winner_refresh_and_partial_duplicate_accounting():
    table = Table([35], 3)
    memory = replay_rivals.Replay(table)
    ids = torch.tensor([0, 1, 0])
    live = torch.tensor([True, True, False])
    comp = torch.zeros(3, dtype=torch.long)
    draw = contest(memory, ids, torch.arange(32), comp, live)
    raw = torch.zeros(3, 34)
    raw[0, 1] = 20
    raw[1, 31] = 60
    memory.advance(draw, live, raw)
    ids = ids[[1, 0, 2]]
    draw = contest(memory, ids, torch.arange(32, 64) % 35, comp, live)
    # One owner has 31 as surviving champion, another now sees 1 directly.
    assert draw.addresses[0, 32] == 31 and draw.multiplicity[0, 32] == 1
    assert draw.multiplicity[1, 32] == 0
    assert draw.multiplicity[:, 33].tolist() == [2, 3, 0]
    assert draw.fresh.sum(1).tolist() == [3, 3, 0]
    raw.zero_()
    raw[0, 30] = 2
    raw[1, 29] = 1
    memory.advance(draw, live, raw)
    assert memory.winner[:2].tolist() == [32, 33]


def test_fresh_observed_and_old_mass_partition_matches_complete_enumeration():
    table = Table([160], 2)
    memory = replay_rivals.Replay(table)
    ids = torch.tensor([0, 0])
    live = torch.tensor([True, False])
    first = contest(memory, ids, torch.arange(32), ids, live)
    memory.advance(first, live, first.addresses.float())
    recovered = torch.zeros(160)
    for j in range(31):
        memory.draw[0, 1] = (j + 0.5) / 31
        draw = contest(memory, ids, torch.arange(32, 64), ids, live)
        recovered[draw.addresses[0].long()] += draw.multiplicity[0] / 31
    torch.testing.assert_close(recovered[:32], torch.ones(32))
    torch.testing.assert_close(recovered[32:64], torch.full((32,), 4.0))
    assert not recovered[64:].any()


@pytest.mark.parametrize("amp", [False, True])
def test_full_model_census_matches_paired_and_supplemental_observations_train(amp):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38318)
        model = isomer.Isomer("catalogue", width=8, hidden=8, channels=(4, 4, 4, 4)).eval()
    table = Table([3, 32], 4)
    replay = replay_rivals.Replay(table)
    ids = torch.tensor([0, 1, 2, 1])
    addresses = torch.arange(36)
    x = torch.tensor([[1, 2], [5, 0], [3, 1], [5, 0]])
    weights = torch.full((4, 2), 0.50)
    args = (
        x,
        weights,
        torch.eye(16)[ids],
        torch.tensor([0, 1, 1, 1]),
        torch.tensor([True, True, True, False]),
        *table.gather(addresses),
    )
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        expected = pair_objective.objective(model, *args)
        actual = replay_rivals.objective(model, *args, replay=replay, ids=ids, addresses=addresses)
    torch.testing.assert_close(expected, actual)
    params = tuple(model.parameters())
    for a, b in zip(
        torch.autograd.grad(expected[0], params), torch.autograd.grad(actual[0], params), strict=True
    ):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        joint = replay_rivals.objective(
            model,
            *args,
            replay=replay,
            ids=ids,
            addresses=addresses,
            views=((x, weights), (x, weights)),
            extra=exchange.penalty,
        )
    assert joint.shape == (5,)
    assert all(g.isfinite().all() for g in torch.autograd.grad(joint[0], params))


def test_no_proposals_no_state_mutation_from_padding():
    table = Table([0], 3)
    memory = replay_rivals.Replay(table)
    ids = torch.tensor([0, 0, 0])
    live = torch.tensor([True, False, False])
    draw = contest(memory, ids, torch.empty(0, dtype=torch.long), ids, live)
    assert not draw.multiplicity.any()
    memory.advance(draw, live, torch.ones_like(draw.multiplicity))
    assert (memory.winner == memory.sentinel).all()
    assert memory.steps.tolist() == [1, 0, 0, 0, 0]


def test_champion_and_uniform_residual_recompute_full_current_energy_and_gradient():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38350)
        model = isomer.Isomer("catalogue", width=8, hidden=8, channels=(4, 4, 4, 4)).eval()
    table = Table([96], 3)
    replay = replay_rivals.Replay(table)
    live = torch.tensor([True, True, False])
    group = torch.zeros(3, dtype=torch.long)
    ids = torch.tensor([0, 1, 0])
    first = contest(replay, ids, torch.arange(32), group, live)
    # Opposite arbitrary old winners. Their stale scores must have no role in the new denominator.
    provisional = torch.zeros_like(first.multiplicity)
    provisional[0, 1] = 120
    provisional[1, 2] = 150
    replay.advance(first, live, provisional)
    draw = contest(replay, ids, torch.arange(32, 64), group, live)
    assert draw.addresses[:2, 32].tolist() == [1, 2]
    assert (draw.multiplicity[:2, 33] == 31).all()
    q = torch.arange(3 * 24, dtype=torch.float32).reshape(3, 24).cos().requires_grad_()
    scored = model.candidate(table.bits)
    measured = q @ scored[64:67].T
    current = q @ scored[32:64].T
    actual = replay.expanded(model, q, measured.float(), current.float(), group, live, draw)
    rival_scores = [
        (q[j] @ scored[draw.addresses[j].long()].T).float() + draw.multiplicity[j].log() for j in range(2)
    ]
    expected = torch.stack(
        [
            torch.cat((measured[j, :2].float(), rival_scores[j])).logsumexp(0) - measured[j, j].float()
            for j in range(2)
        ]
    )
    torch.testing.assert_close(expected, actual[:2])
    assert not actual[2]
    params = (q, *model.structure.parameters())
    observed = torch.autograd.grad(actual.sum(), params, retain_graph=True)
    exact = torch.autograd.grad(expected.sum(), params)
    for a, b in zip(observed, exact, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
