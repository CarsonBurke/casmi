import numpy as np

from scripts.specworld.nominate_specreader_v7 import Frontier, resolve


def test_extend_exact_head_and_sample_eligible_tail_without_keying_it_all():
    rows = np.arange(1000)
    scores = -rows.astype(np.float32)
    keys = np.asarray([f"{row:014d}" for row in rows], dtype="S14")
    keys[4] = keys[3]
    simulated = []

    def read_keys(drawings):
        simulated.extend(drawings)
        return keys[drawings]

    def draw():
        frontier = Frontier({"qid": 77, "formula": "C4H8O"}, rows, scores, {keys[0]})
        return resolve([frontier], {keys[2]}, read_keys)

    offers = draw()
    assert len(offers) == 40
    assert len(set(simulated)) < 100
    assert [row for _, _, _, row, _, _ in offers[:32]] == [1, 3, *range(5, 35)]
    assert all(35 <= row < 512 for _, _, _, row, _, _ in offers[32:])
    assert [source_rank for *_, source_rank, _ in offers] == list(range(1, 41))
    assert [rank for *_, rank in offers] == sorted(rank for *_, rank in offers)
    assert len({key for _, key, *_ in offers}) == 40
    assert offers == draw()


def test_head_refills_past_sampling_cap_without_rescoring_or_emitting_blocked_keys():
    rows = np.arange(550)
    scores = -rows.astype(np.float32)
    keys = np.asarray([f"{row:014d}" for row in rows], dtype="S14")
    frontier = Frontier({"qid": 88, "formula": "C8H16O"}, rows, scores, set())
    offers = resolve([frontier], set(keys[:513]), lambda drawings: keys[drawings])
    assert [row for _, _, _, row, _, _ in offers] == list(range(513, 545))
