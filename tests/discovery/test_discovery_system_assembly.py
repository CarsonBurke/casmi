"""Synthetic contract and scoring parity for the four-ballot deployment."""

import numpy as np
import polars as pl
import pytest

from casmi.chem import PROTON
from scripts.discovery import frozen_assembly_contract as proof
from scripts.discovery import system_assembly as worker
from scripts.discovery import system_assembly_graph as graph
from scripts.discovery import system_assembly_run as run
from scripts.discovery.assembly_union import DENOMINATOR, LIMIT, ROLES, pad


def paths(*ms):
    return np.asarray([(m * 1_000_000) << 8 for m in ms], np.int64).tobytes()


def scan():
    return pl.DataFrame(
        [("q1", "a", 150.0, "[M+H]+", [12.0], "test", [55.0 + PROTON, 70.0 + PROTON], [1.0, 0.49])],
        schema=worker.FIELDS,
        orient="row",
    )


def example():
    streams = [["A", "R"], ["A", "R"], ["Alias", None, None, "B", "A"], ["C", None, "Alias", "B"]]
    graphs = {
        "A": (b"a", paths(1)),
        "Alias": (b"a", paths(55, 55)),
        "B": (b"", b""),
        "C": (b"c", paths(70)),
        "R": (b"r", paths(44)),
    }
    weights = np.zeros(44)
    weights[0] = 2.0
    return tuple(map(pad, streams)), graphs, weights


def resolve(rows, graphs, reply):
    codes = {k: v[0] for k, v in graphs.items()}
    components = (["A"], ["R"], ["A"])
    pure = (np.arange(25), 8.0 - np.arange(25), 24)
    values = list(run.resolve("a", rows, components, reply, codes, pure))
    return pl.DataFrame(values, schema=run.COLUMNS, orient="row")


def test_frozen_graph_vote_and_exact_spelling_evidence():
    rows, graphs, beta = example()
    spectrum = worker.original.measurements(scan())
    reply = worker.predict(rows, spectrum, beta, graphs)
    proof.verify_response(dict(zip(ROLES, rows, strict=True)), graphs, spectrum, beta, reply)
    frame = resolve(rows, graphs, reply)
    assert frame["smiles"].to_list() == [s for s in reply["joint"] if s]
    alias = frame.filter(pl.col("smiles") == "Alias").row(0, named=True)
    assert alias["support_count"] == 4
    assert alias["vote_numerator"] == 4 * DENOMINATOR + 2 * (DENOMINATOR // 3)
    assert alias["pure_rank"] == 1 and alias["pure_score"] == 8.0
    assert alias["path_count"] == 2 and alias["direct_1cut"] == 1
    assert alias["raw_logit"] == pytest.approx(2.0 * np.arcsinh(1.0))
    assert alias["fit_bridge_rank"] == alias["site_bridge_rank"] == 1
    missing = frame.filter(pl.col("smiles") == "B").row(0, named=True)
    assert missing["physical_score"] == 0 and missing["raw_logit"] is None
    assert missing["pure_rank"] == missing["mixed_rank"] == 4
    reply["vote_numerator"][0] += DENOMINATOR
    with pytest.raises(ValueError, match="changed terms"):
        resolve(rows, graphs, reply)


@pytest.mark.parametrize("count", [0, 1, 100])
def test_original_ties_and_empty(count):
    graphs = {f"s{i}": (b"", b"") for i in range(count)}
    rows = [pad(list(graphs)[i : i + LIMIT]) for i in range(0, 100, LIMIT)]
    beta = np.zeros(44)
    result = worker.predict(rows, None, beta, graphs)
    proof.verify_response(dict(zip(ROLES, rows, strict=True)), graphs, None, beta, result)
    assert len(result["proposals"]) == count
    assert result["joint"].count(None) == max(0, 25 - count)


def test_isolation_and_order(tmp_path):
    rows, graphs, beta = example()
    scan().write_ipc(tmp_path / "test.arrow")
    frame = pl.DataFrame({"molecule_id": ["a"], **{k: [r] for k, r in zip(ROLES, rows, strict=True)}})
    frame.write_ipc(tmp_path / "offers.arrow")
    np.save(tmp_path / "weights.npy", beta)
    pl.DataFrame(
        [(k, *v) for k, v in graphs.items()], schema=["smiles", "code", "paths"], orient="row"
    ).write_ipc(tmp_path / "graphs.arrow")
    leak = tmp_path / "labels"
    leak.touch()
    with pytest.raises(ValueError, match="workspace"):
        worker.issue(tmp_path)
    leak.unlink()
    worker.issue(tmp_path)
    response = pl.read_ipc(tmp_path / "reply.arrow", memory_map=False)
    assert response["molecule_id"].to_list() == ["a"]
    proof.verify_response(
        dict(zip(ROLES, rows, strict=True)),
        graphs,
        worker.original.measurements(scan()),
        beta,
        response.row(0, named=True),
    )


def test_permuted_or_underfilled_ballots_rejected():
    frame = pl.DataFrame({"molecule_id": ["a", "b"], "smiles": [pad(["x"]), pad([])]})
    ids = frame["molecule_id"]
    assert graph.listing(frame, ids).equals(frame["smiles"])
    for shifted in [frame.reverse(), frame.with_columns(pl.col("smiles").list.head(24))]:
        with pytest.raises(ValueError):
            graph.listing(shifted, ids)


def test_independent_replay_rejects_spelling_tamper_and_tie_permutation():
    from scripts.discovery.system_assembly_verify import ballots

    rows, graphs, _ = example()
    names, votes = worker.original.graph_votes(rows, graphs)
    equal = np.zeros(len(names))
    ballots(rows, names, equal, votes, graphs)
    with pytest.raises(ValueError, match="spelling"):
        ballots(rows, ["A" if name == "Alias" else name for name in names], equal, votes, graphs)
    with pytest.raises(ValueError, match="reciprocal"):
        ballots(rows, names, equal, votes + 1, graphs)
    with pytest.raises(ValueError, match="tie order"):
        ballots(rows, names[::-1], equal, votes[::-1], graphs)
