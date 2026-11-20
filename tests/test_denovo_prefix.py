from types import SimpleNamespace

import torch

from scripts.denovo.td_decode import install_prefix, make_prefix_cache


def test_prefill_copies_only_consumed_positions_once_per_stem():
    def fake_step(current, remaining, cache):
        position = int(cache.position)
        cache.keys[0][:, 0, position, 0].copy_(current)
        cache.values[0][:, 0, position, 0].copy_(remaining[:, 0])
        cache.position.add_(1)
        return torch.zeros((len(current), 5))

    vocab = SimpleNamespace(bos=1, pad=0, eos=2)
    buffer = torch.full((4, 1, 9, 1), -7.0)
    ws = SimpleNamespace(
        width=4, length=9, graph_chunk=2, dtype=torch.bfloat16,
        vocab=vocab, atoms=torch.tensor([[0], [0], [0], [1], [0]]),
        forward=fake_step,
        cache=SimpleNamespace(keys=[buffer.clone()], values=[buffer.clone()],
                              cross=[], mask=torch.ones(4, 1), position=torch.zeros((), dtype=torch.long)),
        token=torch.zeros(4, dtype=torch.long), remaining=torch.zeros(4, 1),
        score=torch.zeros(4), ids=torch.full((4, 9), vocab.pad, dtype=torch.long),
    )
    ws.ids[:, 0] = vocab.bos
    prefixes = torch.tensor([[3, 4], [4, 3]])
    install_prefix(ws, make_prefix_cache(ws, 2), torch.tensor([[2.0]]), prefixes)
    assert ws.cache.position.item() == 2
    assert ws.token.tolist() == [4, 4, 3, 3]
    assert ws.remaining.flatten().tolist() == [1., 1., 1., 1.]
    assert torch.equal(ws.ids[:, :3], torch.tensor([[1, 3, 4], [1, 3, 4], [1, 4, 3], [1, 4, 3]]))
    assert ws.cache.keys[0][:, 0, :3, 0].tolist() == [[1, 3, -7], [1, 3, -7], [1, 4, -7], [1, 4, -7]]
    assert torch.allclose(ws.score, torch.full((4,), -2 * torch.log(torch.tensor(2.))))


def test_retained_cap_preserves_the_natural_hit_and_counts_only_one_key(tmp_path, monkeypatch):
    import polars as pl

    from casmi.eval import candidates
    from scripts.denovo import td_keys

    n = 40
    paths = pl.DataFrame({
        "qid": [1] * (n + 1), "arm": ["f"] * (n + 1),
        "raw": [f"s{i}" for i in range(n)] + ["s0"],
        "path_score": [-float(i + 1) for i in range(n)] + [-1.],
    })
    scaffolds = [1] + [2] * (n - 1)
    chemistry = pl.DataFrame({
        "raw": [f"s{i}" for i in range(n)], "canonical": [f"c{i}" for i in range(n)],
        "elements": ["formula"] * n, "skeleton": scaffolds,
    })
    monkeypatch.setattr(td_keys, "truth_rows", lambda plan, data, workers: pl.DataFrame(
        {"qid": [1], "truth": ["c0"], "target_skeleton": [1], "expected_elements": ["formula"]}
    ))
    monkeypatch.setattr(candidates, "metric_keys", lambda smiles, workers: pl.DataFrame(
        {"smiles": smiles, "key": smiles}, schema={"smiles": pl.String, "key": pl.String}
    ))
    archive = tmp_path / "tmp/basin_20261119/l2/written.parquet"
    archive.parent.mkdir(parents=True)
    pl.DataFrame({"qid": [1], "ik14": ["c1"]}).write_parquet(archive)
    plan = pl.DataFrame({"qid": [1], "pool": ["z_np"], "prefix_length": [8]})
    counts = pl.DataFrame({"qid": [1, 1], "arm": ["f", "a"], "ended": [n + 1, 0]})
    results, proposed = td_keys.outcomes(tmp_path, plan, paths, counts, chemistry, 1)
    assert results["raw_hit"].to_list() == [True, False]
    assert results["retained_hit"].to_list() == [True, False]
    assert proposed.height == td_keys.CAP
    assert proposed["key"].n_unique() == td_keys.CAP
    assert proposed["score"][0] == -1.
    assert "c1" not in proposed["key"].to_list()
