import numpy as np
import pytest

from scripts.discovery import leader_channel_domains as domains


def test_matched_populations_share_bootstrap_families_and_exclude_pub_only_in_sensitivity():
    families = np.tile(np.arange(10), 5)
    pool = np.repeat(np.arange(5), 10)
    cells = {k: pool == i for i, k in enumerate(("np99", "np97", "env159", "env141", "pub349"))}
    cells["c3"] = cells["np97"] | cells["env141"]
    cells["v13_C1C2"] = ~cells["c3"]
    response = np.r_[np.linspace(0, 1, 10), np.zeros(10), np.linspace(1, 0, 10), np.ones(10), np.ones(10)]
    grades = {"a": response, "b": np.zeros_like(response)}
    stats = domains.aggregate(families, cells, grades, [("a", "b")], draws=128)
    delta = stats["contrasts"]["a - b"]
    assert delta["np"]["delta"] == pytest.approx(0.85 * 0.5)
    assert delta["enveda"]["delta"] == pytest.approx(0.85 * 0.5 + 0.15)
    # Each family has the same sum across NP and Enveda. Independent
    # resamples would give a nonzero width here.
    assert delta["balanced"]["ci95"] == pytest.approx([0.5, 0.5])
    assert delta["exact"]["delta"] == pytest.approx(0.85 * 2 / 3 + 0.15 * 0.5)
    assert stats["support"]["c3"] == {"n": 20, "groups": 10}
