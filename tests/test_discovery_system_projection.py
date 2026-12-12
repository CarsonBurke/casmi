"""Exercise the controller and the paid key prefix with synthetic owners only."""

import hashlib
import io
import json
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.chem import PROTON
from scripts.discovery import system_assembly as scorer
from scripts.discovery import system_assembly_keys as keys
from scripts.discovery import system_assembly_run as run
from scripts.discovery.assembly_union import LIMIT, ROLES, pad


def _inputs(root):
    owners = list("abcd")
    scans = pl.DataFrame(
        [(str(i), q, 150.0, "[M+H]+", [12.0], "test", [55.0 + PROTON], [1.0]) for i, q in enumerate("aabcd")],
        schema=scorer.FIELDS,
        orient="row",
    )

    # b has no offers. The winning spelling Y has a witness, its alias X does not.
    def names(text):
        return [[q + v for v in text] if q != "b" else [] for q in owners]

    offers = pl.DataFrame(
        {
            "molecule_id": owners,
            **{k: list(map(pad, names(v))) for k, v in zip(ROLES, ("XB", "XB", "YC", "Y"), strict=True)},
        }
    )
    bank = pl.DataFrame(
        [
            (q + n, (q + ("X" if n == "Y" else n)).encode(), np.int64(m * 1_000_000 << 8).tobytes())
            for q in "acd"
            for n, m in (("X", 30), ("Y", 55), ("B", 70), ("C", 90))
        ],
        schema=("smiles", "code", "paths"),
        orient="row",
    )
    routes = {"measured": root / "measured.parquet", "pure": root / "pure.npz"}
    pl.DataFrame(
        {"molecule_id": owners, "fit_bridge": names("XB"), "fit_ring": names(""), "site_bridge": names("XB")}
    ).write_parquet(routes["measured"])
    ids = np.full((4, LIMIT), -1, np.int32)
    values = np.zeros((4, LIMIT))
    for i in (0, 2, 3):
        ids[i, :2] = [10 * i, 10 * i + 1]
        values[i, :2] = [10 + i, 1]
    np.savez(routes["pure"], ids=ids, score=values, count=(ids >= 0).sum(axis=1))
    weights = np.zeros((2, 44))
    weights[:, 0] = [-8.0, 8.0]
    return scans, offers, routes, bank, np.array([1, 0, 1, 0]), weights


@contextmanager
def _local_worker(folder):
    """Keep the actual IPC protocol, replacing only the process launch."""
    folder.mkdir()

    def receive():
        scorer.issue(folder)
        return "done 0 0\n"

    yield SimpleNamespace(stdin=io.StringIO(), stdout=SimpleNamespace(readline=receive))


def _controller(monkeypatch, root, inputs):
    monkeypatch.setattr(run, "ROOT", root)
    monkeypatch.setattr(run, "RANKED", root / "ranked.parquet")
    monkeypatch.setattr(run, "SCORES", root / "scores.json")
    monkeypatch.setattr(run.graph, "inputs", lambda digest: inputs)
    monkeypatch.setattr(run, "worker", _local_worker)
    monkeypatch.setattr(run, "inventory", lambda frame: None)
    run.main()


def test_interleaved_owners_get_exact_weights_and_own_routes(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path)
    _controller(monkeypatch, tmp_path, inputs)
    report = json.loads(run.SCORES.read_bytes())
    assert report["outputs"][run.RANKED.name] == receipt.file_digest(run.RANKED)
    assert report["owners"] == 4 and report["offered"] == 3
    for i, (entry, beta) in enumerate(zip(report["logs"], inputs[-1], strict=True)):
        stream = io.BytesIO()
        np.save(stream, beta, allow_pickle=False)
        assert entry["group"] == i and entry["owners"] == 2
        assert entry["weights.npy"] == hashlib.sha256(stream.getvalue()).hexdigest()
    ranked = pl.read_parquet(run.RANKED)
    assert ranked["molecule_id"].to_list() == list("aaacccddd")
    y = ranked.filter(pl.col("smiles").str.ends_with("Y"))
    assert y["rank"].to_list() == [1, 1, 3]
    assert y["pure_route_id"].to_list() == [0, 20, 30]
    assert y["pure_score"].to_list() == [10, 12, 13]
    assert y["direct_1cut"].to_list() == [2, 1, 1]
    logits = np.arcsinh([2, 1, 1]) * [8, 8, -8]
    np.testing.assert_allclose(y["raw_logit"], logits)
    np.testing.assert_allclose(y["joint"], np.log(6) + 0.5 * logits)


@pytest.mark.parametrize("damage", ["scan order", "missing role", "missing owner", "route order"])
def test_invalid_projection_never_publishes(tmp_path, monkeypatch, damage):
    inputs = list(_inputs(tmp_path))
    if damage == "scan order":
        inputs[0] = inputs[0].reverse()
    elif damage == "missing role":
        inputs[1] = inputs[1].drop("mixed")
    elif damage == "missing owner":
        inputs[0] = inputs[0].filter(pl.col("molecule_id") != "b")
    else:
        path = inputs[2]["measured"]
        pl.read_parquet(path).reverse().write_parquet(path)
    with pytest.raises((ValueError, pl.exceptions.ColumnNotFoundError)):
        _controller(monkeypatch, tmp_path, inputs)
    assert not run.SCORES.exists() and not run.RANKED.exists()


def test_prefix_keeps_failed_keys_aliases_and_empty_owners(tmp_path, monkeypatch):
    # Intentionally nonalphabetic spellings. Equal keys and a failed key still occupy a rank.
    frame = pl.DataFrame(
        {
            "molecule_id": ["a"] * 26 + ["c"],
            "rank": [*range(1, 27), 1],
            "smiles": ["z", "y", "x", *list("abcdefghijklmnopqrstuv"), "tail", "z"],
            "joint": np.arange(27, dtype=float)[::-1],
        }
    )
    owners = pl.Series("molecule_id", list("abc"))
    proof = dict.fromkeys(("query", "masks", "order_sha256", "fit", "graph"), "synthetic")
    proof.update(
        owners=3, denominator=run.DENOMINATOR, roles=ROLES, role_weights=(1, 1, 2, 2), coefficient=0.5
    )

    def lookup(names, **kwargs):
        assert names == ["z", "y", "x", *list("abcdefghijklmnopqrstuv"), "z"]
        return np.array([b"Z" * 14, b"", b"Z" * 14, *(k.encode() * 14 for k in "ABCDEFGHIJKLMNOPQRSTUVZ")])

    monkeypatch.setattr(keys, "ROOT", tmp_path)
    monkeypatch.setattr(keys, "scores", lambda: (proof, owners, frame))
    monkeypatch.setattr(keys, "MetricKeys", lambda: SimpleNamespace(keys=lookup))
    keys.run()
    output = tmp_path / "top25.parquet"
    release = json.loads((tmp_path / "release.json").read_bytes())
    assert release["outputs"][output.name] == receipt.file_digest(output)
    prefix = pl.read_parquet(output)
    assert prefix["rank"].to_list() == list(range(1, 26)) * 3
    assert prefix["molecule_id"].to_list() == list("a" * 25 + "b" * 25 + "c" * 25)
    assert prefix.drop_nulls("smiles").drop("mk").equals(frame.filter(pl.col("rank") <= 25))
    assert prefix["mk"][:4].to_list() == ["Z" * 14, None, "Z" * 14, "A" * 14]
    assert prefix["mk"][25:50].null_count() == 25 and prefix["mk"][50] == "Z" * 14
    with pytest.raises(ValueError, match="slot drift"):
        keys.pad_prefix(owners, frame.head(25).reverse())


def test_key_loader_rejects_shifted_or_unbound_ranking(tmp_path, monkeypatch):
    # Construct a local release with the exact census size, without opening the real one.
    owners = [f"q{i:03}" for i in range(845)]
    order = hashlib.sha256("\n".join(owners).encode()).hexdigest()
    monkeypatch.setattr(keys, "ROOT", tmp_path)
    monkeypatch.setattr(keys, "QUERY_ROOT", tmp_path)
    scans = tmp_path / keys.QUERY
    scans.parent.mkdir()
    pl.DataFrame({"molecule_id": owners}).write_parquet(scans)
    source = tmp_path / "release.json"
    receipt.write(source, dict(order_sha256=order, outputs={keys.QUERY: receipt.file_digest(scans)}))
    ranked = tmp_path / "ranked.parquet"
    scores = tmp_path / "scores.json"

    def bind(frame):
        frame.write_parquet(ranked)
        receipt.write(
            scores,
            dict(
                query=run.sha(source),
                owners=845,
                order_sha256=order,
                candidates=len(frame),
                outputs={ranked.name: receipt.file_digest(ranked)},
            ),
        )
        monkeypatch.setattr(keys, "SCORES", run.sha(scores))

    good = pl.DataFrame(
        {"molecule_id": [owners[0], owners[0], owners[-1]], "rank": [1, 2, 1], "smiles": list("xyz")}
    )
    bind(good)
    assert keys.scores()[2].equals(good)
    good.reverse().write_parquet(ranked)
    with pytest.raises(ValueError, match="input changed"):
        keys.scores()
    for frame in (good.reverse(), good[[0, 0, 2]], good.with_columns(rank=pl.Series([1, 3, 1]))):
        bind(frame)
        with pytest.raises(ValueError, match="score axis"):
            keys.scores()
