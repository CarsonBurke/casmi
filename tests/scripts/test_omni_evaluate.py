"""`casmi.omni.evaluate`: the within-formula reorder that gives a same-formula score W1's headline (W1 by its own
scores is W1; a group keeps its positions; ties, unscored rows and unscored groups), the table's per-query cells,
the table reader's layout (every cell read once, on the toy store), a run's recorded config in this tree, and on
the GPU the table reader against the training reads' own per-query read, and its captured graphs reading another
network loaded in place; the configs a shared compile groups (`graph_key`) and the fields it assumes unread."""

from __future__ import annotations

import copy
import dataclasses
import gc
import json
import weakref
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)
from test_e2s_ktrain import kdirs, toy  # noqa: F401
from test_omni_train import TOY_MATCH, _toy_base

from casmi.e2s.gpumatch import EdgeCount
from casmi.e2s.kpack import READ_SNAPPED, SIZE_BITS, RaggedShape, size_class
from casmi.e2s.ktrain import keys_of
from casmi.omni import data as odata
from casmi.omni import evaluate as ev
from casmi.omni import shapes as oshapes
from casmi.omni.train import LADDER, OConfig

KEYS = ["qid", "ik14"]


def ranked(rows) -> pl.DataFrame:
    """A shortlist slice: (qid, formula, ik14, rank_score, rank_score_non_np, score, score_non_np)."""
    return pl.DataFrame(rows, schema={"qid": pl.UInt32, "formula": pl.String, "ik14": pl.String, "rank_score": pl.Float64,
                                      "rank_score_non_np": pl.Float64, "score": pl.Float64,
                                      "score_non_np": pl.Float64}, orient="row")


def test_within_formula_moves_rows_within_their_groups_positions():
    """Query 0's formula A reversed by the score (its twin by its own order); B, unscored, kept; query 1's group
    with a tie (the pair takes its values' mean) and an unscored row (last)."""
    t = ranked([
        (0, "A", "a1", 3.0, 3.5, 1.0, 2.0), (0, "A", "a2", 2.0, 2.5, 2.0, 3.0), (0, "A", "a3", 1.0, 0.5, 3.0, 1.0),
        (0, "B", "b1", 5.0, 5.0, None, None), (0, "B", "b2", 4.0, 4.0, None, None),
        (1, "A", "c1", 9.0, 9.0, None, None), (1, "A", "c2", 8.0, 8.0, 1.0, 1.0), (1, "A", "c3", 7.0, 7.0, 1.0, 1.0),
        (1, "A", "c4", 6.0, 6.0, 0.0, 0.0)])
    out = ev.within_formula(t)
    assert out["rank_score"].to_list() == [1.0, 2.0, 3.0, 5.0, 4.0, 6.0, 8.5, 8.5, 7.0]
    assert out["rank_score_non_np"].to_list() == [2.5, 3.5, 0.5, 5.0, 4.0, 6.0, 8.5, 8.5, 7.0]
    by = lambda f: f.group_by("qid", "formula").agg(pl.col("rank_score").sum()).sort("qid", "formula")  # noqa: E731
    assert by(out).equals(by(t))  # each group keeps its values


def test_within_formula_by_w1s_own_scores_is_w1():
    """W1's scores as the score (ties among them included): every value back where it was, so the headline is W1's
    (`self_check` on the real tables reads .5415)."""
    rng = np.random.default_rng(0)
    n = 400
    w = np.round(rng.normal(size=n), 1)  # rounded: ties within groups
    w_np = np.round(w + rng.normal(scale=0.5, size=n), 1)
    t = ranked([(int(q), f"F{f}", f"k{i}", float(a), float(b), float(a), float(b))
                for i, (q, f, a, b) in enumerate(zip(rng.integers(0, 5, n), rng.integers(0, 4, n), w, w_np, strict=True))])
    out = ev.within_formula(t)
    np.testing.assert_array_equal(out["rank_score"].to_numpy(), w)
    np.testing.assert_array_equal(out["rank_score_non_np"].to_numpy(), w_np)


def test_within_formula_refuses_scores_that_match_no_row():
    t = ranked([(0, "A", "a1", 1.0, 1.0, None, None)])
    with pytest.raises(ValueError, match="no row has a score"):
        ev.within_formula(t)


def test_read_cells_are_rows_against_their_querys_spectra():
    """A cell per scored row, its id the row's table index; each against every spectrum of its query; unscored rows
    (no record, or a query without spectra) read nothing."""
    t = pl.DataFrame({"qid": [7, 7, 3, 3, 9], "row": [0, 1, 2, 0, 4], "ok": [True, True, False, True, False]},
                     schema_overrides={"qid": pl.UInt32})
    q = pl.DataFrame({"qid": [3, 7, 9], "spectra": [[5], [1, 2], []]},
                     schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    c = ev.read_cells(t, q)
    assert c.cell.tolist() == [0, 1, 3] and c.row.tolist() == [0, 1, 0]
    spectra = {int(qq): c.spec[c.spec_off[qq] : c.spec_off[qq + 1]].tolist() for qq in np.unique(c.query)}
    assert [spectra[int(qq)] for qq in c.query] == [[1, 2], [1, 2], [5]]


def toy_tables(toy, tmp_path):  # noqa: F811
    """Two toy tables (`toy` store): three queries (one longer than a unit's columns), and the later two alone; per
    table its cells and its (read set, edges, raw peaks), and the config."""
    store, ps, _, _ = toy
    spec = {0: [0, 2], 1: [1], 2: [2, 3]}
    rows = {0: [0, 1], 1: [2, 3, 4, 0, 5, 1, 3, 2, 4, 5], 2: [1]}
    terms = [(c, q, r, s) for c, (q, r) in enumerate((q, r) for q in spec for r in rows[q]) for s in spec[q]]
    cells = odata.QueryCells.of_terms(*(np.array(x, np.int64) for x in zip(*terms, strict=True)))
    cfg = OConfig(steps=40, cands=4, read_shapes=2, workers=0, eval_pairs=4_000)
    rs = odata.QueryReadSet("table", store, ps, cells, cfg.cands)
    keys = np.unique(keys_of(rs.i_mol, rs.i_spec))
    np.savez(tmp_path / "edges.npz", keys=keys, edges=np.full(len(keys), 3, np.int32))
    part = odata.QueryCells.of_terms(*(np.array(x, np.int64) for x in zip(*(x for x in terms if x[1] > 0), strict=True)))
    other = odata.QueryReadSet("part", store, ps, part, cfg.cands)
    edges = tmp_path / "edges.npz"
    return cfg, {"table": (cells, (rs, edges, None)), "part": (part, (other, edges, None))}


def guarded(cfg: OConfig) -> OConfig:
    """`cfg`, raising on any read of an `evaluate.UNREAD` field: what a shared compile assumes no read sees."""

    class Guarded(type(cfg)):
        def __getattribute__(self, name):
            if name in ev.UNREAD:
                raise AssertionError(f"the read read {name}, listed in evaluate.UNREAD")
            return super().__getattribute__(name)

    g = object.__new__(Guarded)
    g.__dict__.update(cfg.__dict__)
    return g


def test_the_table_layout_reads_no_unread_field(toy, tmp_path):  # noqa: F811
    """`TableReader`'s fit under a config that raises on every `UNREAD` field: the layout of the plain config (its
    graphs and read: `test_table_reads_are_the_training_reads`, on the GPU)."""
    cfg, tables = toy_tables(toy, tmp_path)
    plain = ev.TableReader(cfg, 4, torch.device("cpu"), {n: t for n, (_, t) in tables.items()})
    with pytest.raises(AssertionError, match="UNREAD"):
        guarded(cfg).seed  # noqa: B018
    cfg, tables = toy_tables(toy, tmp_path)
    got = ev.TableReader(guarded(cfg), 4, torch.device("cpu"), {n: t for n, (_, t) in tables.items()})
    assert got.shapes == plain.shapes and got.layout == plain.layout


def test_graph_key_groups_runs_differing_in_training_alone():
    """Every `UNREAD` name is a run config field (a stale name would hide a renamed one); configs differing in unread
    fields alone share a key, in a read one (the candidates read) they do not, and another network structure never
    does, nor loads into this one's tensors."""
    from casmi.forward.model import ForwardConfig
    from casmi.omni.model import OmniConfig, OmniModel

    names = {f.name for f in dataclasses.fields(OConfig)}
    assert names >= ev.UNREAD, ev.UNREAD - names

    def net_of(cfg: OmniConfig) -> OmniModel:  # graph_key and load_in_place's refusal read the config alone
        net = OmniModel.__new__(OmniModel)
        net.cfg = cfg
        return net

    cfg, net = OConfig(**LADDER["omni"] | {"ladder": "omni"}), net_of(OmniConfig(model=ForwardConfig()))
    key = ev.graph_key(cfg, net)
    assert ev.graph_key(dataclasses.replace(cfg, seed=cfg.seed + 1, steps=cfg.steps + 1, init="x.pt"), net) == key
    assert ev.graph_key(dataclasses.replace(cfg, cands=cfg.cands + 1), net) != key
    other = net_of(dataclasses.replace(net.cfg, d_row=net.cfg.d_row * 2))
    assert ev.graph_key(cfg, other) != key
    with pytest.raises(ValueError, match="structure"):
        ev.load_in_place(net, other)


def test_a_family_reads_each_member_under_one_capture_a_precision():
    """`read_order`: every read paired with its own member, the reads grouped by precision (members and reads in
    their given order within one), and a capture before the first read of each precision only; another family's
    reads are not its."""
    a, b = (Path("a.pt"), False, "cfg-a", "net-a", {}), (Path("b.pt"), False, "cfg-b", "net-b", {})
    reads = [ev.Read("a16", Path("a.pt")), ev.Read("b32", Path("b.pt"), amp=torch.float32),
             ev.Read("b16", Path("b.pt")), ev.Read("a32", Path("a.pt"), amp=torch.float32),
             ev.Read("x16", Path("x.pt"))]
    got = [(m[3], r.name, c) for m, r, c in ev.read_order([a, b], reads)]
    assert got == [("net-a", "a16", True), ("net-b", "b16", False), ("net-a", "a32", True), ("net-b", "b32", False)]


def test_table_reader_reads_every_cell_once(toy, tmp_path):  # noqa: F811
    """On the toy store: three queries (one longer than a unit's columns), each row in one batch, at one grid cell;
    a second table, the first's later queries alone, read beside it under the one shape family; the layout fitted
    without a GPU."""
    cfg, tables = toy_tables(toy, tmp_path)
    reader = ev.TableReader(cfg, 4, torch.device("cpu"), {n: t for n, (_, t) in tables.items()})
    assert reader.raw_peaks_of("part") is None
    (cells, (rs, _, _)), (part, (other, _, _)) = tables["table"], tables["part"]
    for rs_, ids in ((rs, cells.cell), (other, part.cell)):
        seen = np.concatenate([rs_.cells_of(b)[0] for b in range(len(rs_.ends))])
        assert np.sort(seen).tolist() == np.sort(ids).tolist()
        assert len(rs_.ends) >= 1 and set(rs_.buckets.tolist()) <= set(range(len(reader.shapes)))
        for b in range(len(rs_.ends)):
            _, pos = rs_.cells_of(b)
            a, e = rs_.batch(b)
            assert len(np.unique(pos)) == len(pos) and pos.max() < (e - a) * rs_.cands


def test_table_reader_lays_the_fitted_batches_out_in_size_classes(toy, tmp_path, monkeypatch):  # noqa: F811
    """`QueryLayout._fit` packs under the fitted shape and lays the batches out in its size classes
    (`kpack.canonical`): the batches and their cells are the fitted layout's (bits past any count: each value its
    own class), each shape's snapped capacities, token rows and chunks a size class at or above the fitted, and
    each batch in a shape that holds it."""
    from casmi.e2s.kpack import READ_SNAPPED, SIZE_BITS, size_class

    cfg, tables = toy_tables(toy, tmp_path)
    reader = ev.TableReader(cfg, 4, torch.device("cpu"), {n: t for n, (_, t) in tables.items()})
    snapped = {n: (rs.ends.copy(), rs.buckets.copy()) for n, (_, (rs, _, _)) in tables.items()}
    for d in SIZE_BITS:
        monkeypatch.setitem(SIZE_BITS, d, 63)
    cfg, tables = toy_tables(toy, tmp_path)
    fitted = ev.TableReader(cfg, 4, torch.device("cpu"), {n: t for n, (_, t) in tables.items()})
    monkeypatch.undo()
    for n, (_, (rs, _, _)) in tables.items():
        assert snapped[n][0].tolist() == rs.ends.tolist()
        for b, k in enumerate(snapped[n][1].tolist()):  # raises past any capacity
            odata.QueryReadCollator(rs.store, rs.spectra, reader.shapes[k], None)(rs, b)
    top = fitted.shapes[-1]
    for sh in reader.shapes:
        for d in (*READ_SNAPPED, "units"):
            x = getattr(sh, d)
            assert x >= getattr(top, d) and size_class(x, SIZE_BITS[d]) <= x + 63, (d, x)
        assert size_class(sh.rows, SIZE_BITS["rows"]) == sh.rows and size_class(sh.chunks, SIZE_BITS["chunks"]) == sh.chunks
        assert sh.atoms == sh.rows * sh.row_len and sh.queries == fitted.shapes[0].queries
    assert max(sh.rows for sh in reader.shapes) >= top.rows and max(sh.chunks for sh in reader.shapes) >= top.chunks


@pytest.mark.parametrize(("spec", "want"), [
    ("omni=runs/a/ema_1.pt", ev.Read("omni", Path("runs/a/ema_1.pt"), False, torch.float16)),  # fp16 by default
    ("tr=runs/a/ema_1.pt@bf16", ev.Read("tr", Path("runs/a/ema_1.pt"), False, torch.bfloat16)),
    ("k=kin:runs/k/ema_2.pt@fp16", ev.Read("k", Path("runs/k/ema_2.pt"), True, torch.float16)),
    ("ref=runs/a/ema_1.pt@fp32", ev.Read("ref", Path("runs/a/ema_1.pt"), False, torch.float32)),
    ("at=runs/x@2026/ema.pt", ev.Read("at", Path("runs/x@2026/ema.pt"))),
])
def test_a_read_spec_names_its_network_kind_and_precision(spec, want):
    assert ev.Read.parse(spec) == want


@pytest.mark.parametrize("spec", ["runs/a/ema_1.pt", "=runs/a.pt", "a=", "a=@fp16"])
def test_a_malformed_read_spec_is_refused(spec):
    with pytest.raises(ValueError):
        ev.Read.parse(spec)


def test_channels_split_the_score_and_summarise_each_rows_spectra(toy):  # noqa: F811
    """Per table row: score = ll + r_cell + r_list; the per-spectrum log-likelihood's max/mean/min and count over its
    query's spectra; the network's prior of its molecule; null for an unscored row (and one past the last read
    cell)."""
    store, ps, _, _ = toy
    t = pl.DataFrame({"qid": [0, 0, 1, 1], "ik14": ["a", "b", "c", "d"], "row": [0, 1, 2, 3],
                      "ok": [True, True, True, False]}, schema_overrides={"qid": pl.UInt32})
    q = pl.DataFrame({"qid": [0, 1], "spectra": [[0, 2], [1]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    rs = odata.QueryReadSet("table", store, ps, ev.read_cells(t, q), 4)
    ll = np.arange(len(rs.i_cell), dtype=np.float32)
    r = {"score": np.array([10.0, 20.0, 30.0]), "r_cell": np.array([1.0, 2.0, 3.0]), "r_list": np.array([0.5, 0.0, -1.0]),
         "ll": ll, "prior": {0: -1.0, 1: -2.0, 2: -3.0}}
    out = ev.channels(t, rs.i_cell, r)
    assert out["score"].to_list()[:3] == [10.0, 20.0, 30.0] and out["score"][3] is None
    assert out["ll"].to_list()[:3] == [8.5, 18.0, 28.0]
    assert out["prior"].to_list() == [-1.0, -2.0, -3.0, None]
    for cell in range(3):
        mine = ll[rs.i_cell == cell]
        assert out["spec_max"][cell] == mine.max() and out["spec_min"][cell] == mine.min()
        assert out["spec_mean"][cell] == pytest.approx(mine.mean()) and out["n_spec"][cell] == len(mine)
    assert out["n_spec"].to_list()[:3] == [2, 2, 1] and out["n_spec"][3] is None


def test_complement_leaves_out_rows_scored_through_the_same_spectra(tmp_path):
    """A row another table scored is left out only if that table read its query through the spectra this build
    reads; an unscored row there, or a query read through other spectra (an older filter), stays to be read here."""
    old = tmp_path / "old"
    old.mkdir()
    pl.DataFrame({"qid": [1, 1, 2, 3], "ik14": ["a", "b", "c", "d"], "ok": [True, False, True, True]},
                 schema_overrides={"qid": pl.UInt32}).write_parquet(old / "table.parquet")
    pl.DataFrame({"qid": [1, 2, 3], "spectra": [[5, 6], [7], []]},
                 schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)}).write_parquet(old / "queries.parquet")
    t = pl.DataFrame({"qid": [1, 1, 1, 2, 3], "ik14": ["a", "b", "e", "c", "d"]}, schema_overrides={"qid": pl.UInt32})
    q = pl.DataFrame({"qid": [1, 2, 3], "spectra": [[5, 6], [7, 8], [9]]},
                     schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    out = ev.complement(t, q, [old])
    assert out["ik14"].to_list() == ["b", "e", "c", "d"]


def test_run_config_reads_a_snapshots_paths_as_the_same_files_from_anywhere(tmp_path, monkeypatch):
    """A run's recorded config (`asdict`, through JSON) back as its `OConfig`. The run ran in snapshot `a`, since
    pruned; it is read from the tree and from another snapshot `b` (whose ROOT is `.snap/b`, as a job's is), each
    with runs and data linked as `snap_submit` links them. Its paths are the same files either way; names, unset
    paths ("") and relative paths are kept."""
    import json

    main = tmp_path / "main"
    for d in ("runs/forward/v2", "runs/e2s/ktrain/kin", "data/e2s/ksel"):
        (main / d).mkdir(parents=True)
    tree = tmp_path / "tree"
    for b in (tree, tree / ".snap/b"):
        b.mkdir(parents=True)
        for name in ("runs", "data"):
            (b / name).symlink_to(main / name)
    ran = tree / ".snap/a"  # never made: pruned
    cfg = OConfig(**LADDER["omni"] | {"ladder": "omni"})
    paths = {"init": "runs/e2s/ktrain/kin/ema_16400.pt", "fwd": "runs/forward/v2/best.pt", "sel": "data/e2s/ksel"}
    recorded = json.loads(json.dumps(dataclasses.asdict(cfg) | {k: str(ran / v) for k, v in paths.items()}
                                     | {"edges": "", "base_read": "read.npz"}))
    read = []
    for root in (tree, tree / ".snap/b"):
        monkeypatch.setattr(ev.otrain, "ROOT", root)
        read.append(ev.run_config(recorded))
    assert read[0] == read[1]
    assert {k: getattr(read[0], k) for k in paths} == {k: str(main / v) for k, v in paths.items()}
    assert (read[0].edges, read[0].base_read, read[0].ladder) == ("", "read.npz", "omni")
    assert read[0].lambdas == cfg.lambdas  # JSON's list back as the tuple


def test_run_config_drops_removed_fields_and_refuses_what_this_tree_does_not_train():
    """A finished run's config from before a training choice was removed: the removed field is dropped (the
    two-stream runs' `nll`, `schedule_pairs`; reads use the network and read fields), and a combination no longer
    trained (group units with phase B, the old matching arm) is refused, pointing at the run's snapshot."""
    import json

    recorded = json.loads(json.dumps(dataclasses.asdict(OConfig(**LADDER["omni"] | {"ladder": "omni-e1"}))))
    cfg = ev.run_config(recorded | {"nll": "stream", "schedule_pairs": 600_000})
    assert cfg == ev.run_config(recorded) and cfg.likelihood
    with pytest.raises(ValueError, match="'matching': a configuration this tree does not train .* snapshot"):
        ev.run_config(recorded | {"ladder": "matching", "phase_b": 0.15, "reference": "mle"})


def test_network_takes_one_checkpoint_of_the_right_kind(tmp_path):
    with pytest.raises(ValueError, match="an omni checkpoint or a rung 2 one"):
        ev.network(None, None)
    torch.save({"model": {}, "weights": "ema", "config": {"arm": "mle"}}, tmp_path / "ktrain.pt")
    with pytest.raises(ValueError, match="not an omni run"):
        ev.network(tmp_path / "ktrain.pt", None)


def test_kinetic_precursor_uses_signed_neutral_domain(tmp_path):
    old, new = tmp_path / "old.pt", tmp_path / "new.pt"
    torch.save({}, old)
    torch.save({"config": {"neutral_domain": True}}, new)
    assert not ev.network_config(None, old).neutral_domain
    assert ev.network_config(None, new).neutral_domain


def test_an_omni_checkpoint_reads_from_itself_alone(tmp_path):
    """The network is rebuilt from the configs the checkpoint recorded, no fwd-v2 checkpoint or corpus needed (its
    run's paths name files that do not exist here), its weights and adduct vocabulary as trained."""
    from test_omni import KIN

    from casmi.omni.model import OmniConfig, OmniModel
    from casmi.omni.train import _omni_record

    names = ("[M+H]+", "[M-H]-")
    net = OmniModel(OmniConfig(KIN, emission="kinetics", adducts=names, query=True, readout=True))
    cfg = dataclasses.replace(OConfig(**LADDER["omni"]), ladder="omni", fwd=str(tmp_path / "gone/best.pt"))
    torch.save({"model": net.state_dict(), "weights": "ema", "step": 7, "config": dataclasses.asdict(cfg),
                "model_config": dataclasses.asdict(KIN), "omni": _omni_record(net.cfg)}, tmp_path / "ema_7.pt")
    got_cfg, got, record = ev.network(tmp_path / "ema_7.pt", None)
    assert got.cfg == net.cfg and got.cfg.adducts == names
    assert record == {"ckpt": str(tmp_path / "ema_7.pt"), "step": 7, "ladder": "omni"}
    for (k, a), (k2, b) in zip(net.state_dict().items(), got.state_dict().items(), strict=True):
        assert k == k2 and torch.equal(a, b)


def omni_checkpoint(path: Path) -> Path:
    """A small omni network's averaged weights at `path` (`train`'s ema_<step>.pt), readable from itself alone."""
    from test_omni import KIN

    from casmi.omni.model import OmniConfig, OmniModel
    from casmi.omni.train import _omni_record

    net = OmniModel(OmniConfig(KIN, emission="kinetics", adducts=("[M+H]+", "[M-H]-"), query=True, readout=True))
    cfg = dataclasses.replace(OConfig(**LADDER["omni"]), ladder="omni", fwd=str(path.parent / "gone/best.pt"))
    torch.save({"model": net.state_dict(), "weights": "ema", "step": 7, "config": dataclasses.asdict(cfg),
                "model_config": dataclasses.asdict(KIN), "omni": _omni_record(net.cfg)}, path)
    return path


@pytest.mark.parametrize("shapes", ["file", True, False])
def test_score_reads_every_member_under_its_shape_family(tmp_path, monkeypatch, shapes):
    """`score`'s read loop on the host (the GPU's parts faked): every read written, each table counted and read
    under the shape family `shapes` names (a file, the cache's default, or none: fitted alone), and a family the
    reader grew saved back."""
    from types import SimpleNamespace

    from casmi.omni import train as otrain

    ckpt = omni_checkpoint(tmp_path / "ema_7.pt")
    out = tmp_path / "table"
    out.mkdir()
    t = pl.DataFrame({"qid": [0], "ik14": ["a"], "row": [0], "ok": [True]}, schema_overrides={"qid": pl.UInt32})
    q = pl.DataFrame({"qid": [0], "spectra": [[0]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    (out / "build.json").write_text(json.dumps({"inputs": {}}))
    cells = ev.read_cells(t, q)
    monkeypatch.setattr(ev, "load_table", lambda o: (t, cells, q, None, None, None, None))
    monkeypatch.setattr(odata, "QueryReadSet", lambda *a: SimpleNamespace(i_mol=np.zeros(1, np.int64),
                                                                          i_spec=np.zeros(1, np.int64), cell=np.zeros(1, np.int64)))
    monkeypatch.setattr(oshapes, "DIR", tmp_path / "cache")
    seen = {"count": [], "reader": [], "written": []}

    def count(o, cfg, adducts, keys, log, base, held):
        seen["count"].append(held)
        return {"widest": 3}

    class Reader:
        def __init__(self, cfg, hits, device, sets, family):
            seen["reader"].append(family)
            fam = family or oshapes.ShapeFamily(oshapes.key(cfg))
            self.family, self.layout, self.amp_dtype = dataclasses.replace(fam, hits=fam.hits + 4), {}, None

        def graphs(self, net, pool, amp):
            self.amp_dtype = amp

        def warm_inputs(self):
            return []

        def __call__(self, name):
            return {"loader_wait_s": 0.0}

    monkeypatch.setattr(ev, "count", count)
    monkeypatch.setattr(ev, "TableReader", Reader)
    monkeypatch.setattr(ev, "write_read", lambda o, name, *a: seen["written"].append(name))
    monkeypatch.setattr(otrain, "_Bypasses", SimpleNamespace(installed=lambda: None))
    monkeypatch.setattr(otrain, "compile_record", lambda since=None: {})
    real_device = torch.device
    monkeypatch.setattr(ev.torch, "device", lambda *a: real_device("cpu"))
    for f in ("graph_pool_handle", "reset_peak_memory_stats", "empty_cache"):
        monkeypatch.setattr(torch.cuda, f, lambda *a: None)
    file = tmp_path / "f.json" if shapes == "file" else shapes
    ev.score([out], [ev.Read("a", ckpt), ev.Read("b", ckpt, amp=torch.bfloat16)], shapes=file)
    assert sorted(seen["written"]) == ["a", "b"]
    if shapes is False:
        assert seen["count"] == [None] and seen["reader"] == [None]
        assert not (tmp_path / "cache").exists()
    else:
        (held,) = seen["count"]
        assert isinstance(held[0], oshapes.ShapeFamily) and seen["reader"] == [held[0]]
        cfg = ev.network_config(ckpt, None)
        assert oshapes.load(cfg, None if file is True else file).hits == 4  # the reader's growth saved


def test_a_table_without_a_cell_to_read_is_written_unscored(tmp_path, monkeypatch, capsys):
    """A table with no ok row, and one whose ok rows' queries have no spectrum, have no cell to read (2026-11-21:
    the recond w1-fix cut's crashed the reader's shape fit): neither reaches a reader, each warns, and each read
    writes every row's score and channels null (the channels' schema a read's) and a record of no cell. Neither
    table's store nor spectra is opened: they are absent here."""
    def fail(*a, **k):
        raise AssertionError("a table without a cell to read reached the reader")

    monkeypatch.setattr(ev, "TableReader", fail)
    monkeypatch.setattr(ev, "count", fail)
    ckpt = omni_checkpoint(tmp_path / "ema_7.pt")
    outs = []
    for name, ok, spectra in (("none-ok", [False, False, False], [[0], [1]]), ("no-spectra", [True, True, False], [[], []])):
        out = tmp_path / name
        (out / "packed").mkdir(parents=True)
        (out / "packed" / "packed.json").write_text(json.dumps({"rows_id": "r1"}))
        (out / "build.json").write_text(json.dumps({"rows_id": "r1", "inputs": {"table": "t"}}))
        t = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["a", "b", "c"], "row": [0, 1, 2], "ok": ok},
                         schema_overrides={"qid": pl.UInt32})
        t.write_parquet(out / "table.parquet")
        pl.DataFrame({"qid": [0, 1], "spectra": spectra},
                     schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)}).write_parquet(out / "queries.parquet")
        outs.append(out)
    ev.score(outs, [ev.Read("omni", ckpt), ev.Read("bf", ckpt, amp=torch.bfloat16)])
    printed = capsys.readouterr().out
    schema = {"qid": pl.UInt32, "ik14": pl.String, **dict.fromkeys(
        ("score", "ll", "r_cell", "r_list", "prior", "spec_max", "spec_mean", "spec_min"), pl.Float64),
        "n_spec": pl.UInt32}
    for out in outs:
        assert f"warning: {out} has no cell to read" in printed
        t = pl.read_parquet(out / "table.parquet")
        for name, precision in (("omni", "float16"), ("bf", "bfloat16")):
            s = pl.read_parquet(out / "scores" / f"{name}.parquet")
            assert s.select(KEYS).equals(t.select(KEYS)) and s["score"].null_count() == t.height
            c = pl.read_parquet(out / "scores" / f"{name}_channels.parquet")
            assert dict(c.schema) == schema and c.select(KEYS).equals(t.select(KEYS))
            assert all(c[k].null_count() == t.height for k in schema if k not in KEYS)
            rec = json.loads((out / "scores" / f"{name}.json").read_text())
            assert rec["cells"] == rec["scored"] == rec["batches"] == 0 and rec["precision"] == precision
            assert rec["network"]["step"] == 7 and rec["tables_read_together"] == [str(o) for o in outs]
            assert "unread" in rec and set(rec["seconds"]) == {"setup", "graphs", "read", "loader_wait"}


def test_an_unscored_tables_channels_have_a_reads_schema(toy):  # noqa: F811
    """The empty read `write_unscored` records (`nothing_read`) gives the channels a read gives (`channels` on a
    real read set), all null."""
    store, ps, _, _ = toy
    t = pl.DataFrame({"qid": [0, 1], "ik14": ["a", "b"], "row": [0, 1], "ok": [True, True]},
                     schema_overrides={"qid": pl.UInt32})
    q = pl.DataFrame({"qid": [0, 1], "spectra": [[0], [1]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    rs = odata.QueryReadSet("table", store, ps, ev.read_cells(t, q), 4)
    read = ev.channels(t, rs.i_cell, {"score": np.ones(2), "r_cell": np.zeros(2), "r_list": np.zeros(2),
                                      "ll": np.zeros(len(rs.i_cell), np.float32), "prior": {0: -1.0, 1: -1.0}})
    unread = ev.channels(t, np.zeros(0, np.int64), ev.nothing_read())
    assert unread.schema == read.schema and unread.null_count().row(0)[2:] == (2,) * (unread.width - 2)


# ------------------------------------------------------------------------------------------ shape families
# `casmi.omni.shapes` on the host: the merge holds both shapes, a family round-trips its file and merges another
# process's growth on save, a table reads under a family that holds it without changing it (and grows the family only
# where it needs), a grown family is a fixed point of its tables, and a read without a family lays out as before
# families. The reads' parity under a family, on the GPU: test_a_family_reads_as_the_fitted_read.


def family_reader(cfg, tables, family=None, names=("table", "part")):
    return ev.TableReader(cfg, 4, torch.device("cpu"), {n: tables[n][1] for n in names}, family)


def ragged_shape(**kw) -> RaggedShape:
    base = dict(rows=4, row_len=256, chunks=10, chunk_len=256, mols=64, atoms=1024, bonds=64, formulas=64, frags=640,
                codes=64, uspectra=64, upeaks=128, spectra=128, item_rows=128, pairs=1024, peaks=256, edges=64)
    return RaggedShape(**base | kw)


def test_the_merge_holds_both_shapes():
    """Each capacity the larger, the fragment chunks the larger beside the larger rows (chunks carry a row's padding
    each, so the merge's fragment room is either's at least); fixed fields must agree."""
    a, b = ragged_shape(rows=8, chunks=12, atoms=2048, mols=128), ragged_shape(rows=4, chunks=14, edges=128)
    m = oshapes.merge(a, b)
    assert (m.rows, m.chunks, m.mols, m.edges) == (8, 18, 128, 128)
    for s in (a, b):
        assert (m.limits() >= s.limits()).all()
    with pytest.raises(ValueError, match="row_len"):
        oshapes.merge(a, ragged_shape(row_len=128))


def test_a_family_round_trips_its_file_beside_another_configs(toy, tmp_path):  # noqa: F811
    """A file holds one family per read config: each loads its own, an absent one loads empty, and saving one keeps
    the other's entry."""
    cfg, tables = toy_tables(toy, tmp_path)
    fam = family_reader(cfg, tables).family
    path = tmp_path / "f.json"
    assert oshapes.save(fam, path) == fam
    assert oshapes.load(cfg, path) == fam
    assert oshapes.load(cfg, tmp_path / "none.json") == oshapes.ShapeFamily(oshapes.key(cfg))
    other_cfg = dataclasses.replace(cfg, eval_pairs=cfg.eval_pairs * 2)
    assert oshapes.load(other_cfg, path) == oshapes.ShapeFamily(oshapes.key(other_cfg))
    other = dataclasses.replace(fam, key=oshapes.key(other_cfg), hits=fam.hits + 4)
    oshapes.save(other, path)
    assert oshapes.load(other_cfg, path) == other and oshapes.load(cfg, path) == fam


def test_save_merges_what_another_process_wrote(toy, tmp_path):  # noqa: F811
    """A family saved over one another process grew keeps both's growth (the union): neither is lost."""
    cfg, tables = toy_tables(toy, tmp_path)
    fam = family_reader(cfg, tables).family
    path = tmp_path / "f.json"
    big = dataclasses.replace(fam, fitted=dataclasses.replace(fam.fitted, mols=fam.fitted.mols * 2),
                              chunks=(*fam.chunks[:-1], fam.chunks[-1] * 2))
    oshapes.save(big, path)
    wider = dataclasses.replace(fam, hits=fam.hits + 8, shape=dataclasses.replace(fam.shape, edges=fam.shape.edges * 2))
    got = oshapes.save(wider, path)
    assert got == oshapes.load(cfg, path)
    assert got.fitted.mols == big.fitted.mols and got.chunks == big.chunks
    assert got.hits == wider.hits and got.shape.edges == wider.shape.edges


def test_a_table_its_family_holds_reads_in_it_unchanged(toy, tmp_path):  # noqa: F811
    """Without a family the layout is the fitted one (a family made of it); under that family the same tables read in
    the same shapes and batches and leave it as it was: a fixed point."""
    cfg, tables = toy_tables(toy, tmp_path)
    plain = family_reader(cfg, tables)
    ends = {n: tables[n][1][0].ends.copy() for n in tables}
    cfg, tables = toy_tables(toy, tmp_path)
    again = family_reader(cfg, tables, plain.family)
    assert again.family == plain.family and again.shapes == plain.shapes and again.layout == plain.layout
    for n in tables:
        assert tables[n][1][0].ends.tolist() == ends[n].tolist()


def test_a_table_reads_in_a_larger_family_and_leaves_it_unchanged(toy, tmp_path):  # noqa: F811
    """A family larger than a table's fit (another table's, wider everywhere) holds it: the table reads in the
    family's shapes, each batch in a bucket that holds it (collated, which raises past any capacity), and the family
    does not change."""
    cfg, tables = toy_tables(toy, tmp_path)
    fam = family_reader(cfg, tables).family
    grow = lambda sh: dataclasses.replace(sh, mols=sh.mols * 2, uspectra=sh.uspectra * 2, edges=sh.edges * 2)  # noqa: E731
    big = dataclasses.replace(fam, fitted=grow(fam.fitted), shape=grow(fam.shape),
                              chunks=tuple(c * 2 for c in fam.chunks), rows=tuple(r * 2 for r in fam.rows))
    cfg, tables = toy_tables(toy, tmp_path)
    r = family_reader(cfg, tables, big)
    assert r.family == big and r.shapes == big.shapes()
    for n in tables:
        rs = tables[n][1][0]
        for b, k in enumerate(rs.buckets.tolist()):
            odata.QueryReadCollator(rs.store, rs.spectra, r.shapes[k], None)(rs, b)


def test_a_table_beyond_its_family_grows_it_where_it_needs(toy, tmp_path):  # noqa: F811
    """A family fitted to a part of the table (its later queries) grows to read the whole: the fitted caps and the
    canonical shape no smaller anywhere, the lower buckets kept, the top bucket alone grown; the grown family then
    holds the whole table unchanged, and the part too."""
    cfg, tables = toy_tables(toy, tmp_path)
    small = family_reader(cfg, tables, names=("part",)).family
    cfg, tables = toy_tables(toy, tmp_path)
    grown = family_reader(cfg, tables, small, names=("table",)).family
    for a, b in ((grown.fitted, small.fitted), (grown.shape, small.shape)):
        assert (a.limits() >= b.limits()).all() and a.units >= b.units
    assert grown.chunks[:-1] == small.chunks[:-1] and grown.rows[:-1] == small.rows[:-1]
    assert grown.chunks[-1] >= small.chunks[-1] and grown.rows[-1] >= small.rows[-1]
    for names in (("table",), ("part",), ("table", "part")):
        cfg, tables = toy_tables(toy, tmp_path)
        assert family_reader(cfg, tables, grown, names=names).family == grown


def test_the_ladder_grows_its_top_bucket_alone():
    fam = oshapes.ShapeFamily({}, chunks=(16, 32), rows=(4, 8))
    assert fam.assign(np.array([8, 16, 20, 32, 40]), np.array([2, 4, 4, 9, 2])).tolist() == [0, 0, 1, -1, -1]
    g = fam.grow_ladder(np.array([8, 40, 32]), np.array([2, 2, 9]))
    assert g.chunks == (16, 40) and g.rows == (4, size_class(9, SIZE_BITS["rows"]))
    assert g.grow_ladder(np.array([40]), np.array([9])) == g


def test_a_short_ladder_gains_buckets_and_holds_what_it_held():
    """A ladder its first table fitted short (one bucket) refits to `k` buckets over its own and the new batches
    (`rebucket`): every batch the old bucket held a new one holds, a refit over nothing new is the same ladder,
    and it never has more than `k` buckets."""
    one = oshapes.ShapeFamily({}, chunks=(16,), rows=(4,))
    c, r = np.array([16, 48, 64, 160, 160]), np.array([2, 8, 4, 16, 4])
    g = one.rebucket(c, r, 3)
    assert len(g.chunks) == 3 and g.chunks[-1] == 160
    assert (g.assign(c, r) >= 0).all() and (g.assign(np.array(one.chunks), np.array(one.rows)) >= 0).all()
    assert g.rebucket(c, r, 3) == g
    assert len(g.rebucket(np.arange(1, 40) * 16, np.full(39, 4), 3).chunks) == 3


def test_the_count_shape_is_canonical_and_grows_by_merge(toy, tmp_path):  # noqa: F811
    """`fit_count`: the count's own fit, canonical and merged into the family's; counts whose fits differ by a little
    share it, and a larger fit grows it to hold both."""
    from casmi.e2s.kpack import Costs

    cfg, tables = toy_tables(toy, tmp_path)
    rs = tables["table"][1][0]
    costs = Costs.of(rs.store, rs.spectra, rs.i_mol, rs.i_spec)
    fam, sh = oshapes.fit_count(oshapes.ShapeFamily(oshapes.key(cfg)), costs, cfg)
    own = RaggedShape.fit(costs, cfg.count_pairs, 1.0, cfg.row_len, cfg.chunk_len)
    assert fam.count == sh and (sh.limits() >= own.limits()).all()
    assert sh.rows == size_class(sh.rows, SIZE_BITS["rows"]) and sh.mols == size_class(sh.mols, SIZE_BITS["mols"])
    assert oshapes.fit_count(fam, costs, cfg) == (fam, sh)
    part = tables["part"][1][0]
    fam2, sh2 = oshapes.fit_count(fam, Costs.of(part.store, part.spectra, part.i_mol, part.i_spec), cfg)
    assert sh2 == sh  # the part's fit is held
    big = dataclasses.replace(fam, count=dataclasses.replace(sh, mols=sh.mols * 4))
    assert oshapes.fit_count(big, costs, cfg)[1].mols == sh.mols * 4


GROWN = ("mols", "bonds", "formulas", "codes")


def test_saves_from_stale_reads_lose_no_growth(toy, tmp_path):  # noqa: F811
    """Processes that each read the family file before any of them wrote it, each growing another capacity, then
    saving in turn (the lock serialises the saves, not the reads): every one's growth is in the file after."""
    cfg, tables = toy_tables(toy, tmp_path)
    fam = family_reader(cfg, tables).family
    path = tmp_path / "f.json"
    oshapes.save(fam, path)
    stale = [oshapes.load(cfg, path) for _ in GROWN]
    for f, mine in zip(GROWN, stale, strict=True):
        oshapes.save(dataclasses.replace(mine, fitted=dataclasses.replace(mine.fitted, **{f: getattr(mine.fitted, f) * 2})),
                     path)
    got = oshapes.load(cfg, path).fitted
    assert all(getattr(got, f) == 2 * getattr(fam.fitted, f) for f in GROWN)


@pytest.mark.gpu
def test_table_reads_are_the_training_reads(kdirs, deterministic):  # noqa: F811
    """S1's own read (read 0) as a table: the table reader scores each cell as the training reads' per-query reader
    (`QueryReader`, set "s1") does, on one network, to bf16's rounding (other batches, other reduction orders)."""
    from casmi.e2s.kpack import PackedSpectra, PackedStore
    from casmi.omni import train as otrain

    root, base = _toy_base(kdirs)
    edges = root / "omni_edges.npz"
    cfg = OConfig(**base | TOY_MATCH | {"ladder": "matching", "edges": str(edges), "read_layout": "query"})
    if not edges.exists():
        otrain.prepare(cfg)
    if not cfg.query_read_edges().exists():  # another test prepared `edges` for instance reads
        otrain.prepare_read_edges(cfg)
    inp = otrain.inputs(cfg)
    run = otrain.Run(cfg, inp, torch.device("cuda"))
    q = otrain.QueryReader(cfg, inp.g, inp.hits, run.device, inp.raw_peaks)
    q.graphs(run.net, run.pool)
    want = q._run_q("s1", q.amp)["score"]
    R, terms = q.n_reads, q.terms.filter(pl.col("read") == 0)  # S1's own read: cell ids cell * R, as the reader's
    cell = terms["cell"].to_numpy()
    own = odata.QueryCells.of_terms(cell * R, q.cell_q[cell] * R, terms["row"].to_numpy(), terms["spectrum"].to_numpy())
    sel = kdirs[2]
    rs = odata.QueryReadSet("table", PackedStore(sel / "packed"), PackedSpectra.load(sel / "spectra"), own, cfg.cands)
    # Fitted, compiled, captured and read under a config raising on every field a shared compile assumes unread.
    t = ev.TableReader(guarded(cfg), inp.hits, run.device, {"table": (rs, sel / "edges.npz", inp.raw_peaks)})
    t.graphs(run.net, run.pool, q.amp_dtype)
    r = t("table")
    got = r["score"]
    assert r["over"] == 0 and r["lists"] is None  # no list term in this arm
    ids = np.unique(own.cell)
    assert np.isfinite(got[ids]).all()
    assert not r["r_list"].any()
    np.testing.assert_allclose(got[ids], want[ids], rtol=2e-2, atol=0.5)
    # Another network of the structure loaded into the captured one's tensors (`load_in_place`: `score`'s one
    # compile for several checkpoints) reads as its own graphs read it.
    other = copy.deepcopy(run.net)
    torch.manual_seed(1)
    with torch.no_grad():
        for p in other.parameters():
            p.mul_(1 + 0.05 * torch.randn_like(p))
    own = ev.TableReader(cfg, inp.hits, run.device, {"table": (rs, sel / "edges.npz", inp.raw_peaks)})
    own.graphs(other, run.pool, q.amp_dtype)
    want = own("table")["score"]
    ev.load_in_place(run.net, other)
    moved = t("table")["score"]
    assert not np.allclose(moved[ids], got[ids])
    np.testing.assert_allclose(moved[ids], want[ids], rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
def test_a_family_reads_as_the_fitted_read(kdirs, deterministic):  # noqa: F811
    """A table read in a shape family larger than its own fit (`casmi.omni.shapes`: every capacity and bucket
    doubled, the window rows wider) scores each cell as its fitted read does, at fp32 to its rounding (other batch
    paddings, other reduction orders), and fp16's within its own; the reader retabled to another table (half the
    cells) and back under the same family compiles nothing new and reads each as before. The edge count in the
    family's count shape counts each instance's edges as the count's own fit does, exactly."""
    from casmi.e2s import ktrain
    from casmi.e2s.kpack import Costs, PackedSpectra, PackedStore
    from casmi.omni import shapes as oshapes
    from casmi.omni import train as otrain

    root, base = _toy_base(kdirs)
    edges = root / "omni_edges.npz"
    cfg = OConfig(**base | TOY_MATCH | {"ladder": "matching", "edges": str(edges), "read_layout": "query"})
    if not edges.exists():
        otrain.prepare(cfg)
    if not cfg.query_read_edges().exists():
        otrain.prepare_read_edges(cfg)
    inp = otrain.inputs(cfg)
    run = otrain.Run(cfg, inp, torch.device("cuda"))
    terms = otrain.QueryReader(cfg, inp.g, inp.hits, run.device, inp.raw_peaks).terms.filter(pl.col("read") == 0)
    cell = terms["cell"].to_numpy()
    sel = kdirs[2]
    store, spectra = PackedStore(sel / "packed"), PackedSpectra.load(sel / "spectra")

    def table(keep):
        own = odata.QueryCells.of_terms(cell[keep], cell[keep], terms["row"].to_numpy()[keep],
                                        terms["spectrum"].to_numpy()[keep])
        return {"table": (odata.QueryReadSet("table", store, spectra, own, cfg.cands), sel / "edges.npz", inp.raw_peaks)}

    whole, half = np.ones(len(cell), bool), cell % 2 == 0
    prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        want, fams = {}, {}
        # fp32 alone: the toy's pair emission reads through the fused `pair_lse`, bf16 or fp32 only; fp16 (kinetics,
        # the served read) is held to the recorded channels by scripts/omni/serve_bench.py's parity.
        for dtype in (torch.float32,):
            for name, keep in (("whole", whole), ("half", half)):
                fitted = ev.TableReader(cfg, inp.hits, run.device, table(keep))
                fitted.graphs(run.net, run.pool, dtype)
                want[dtype, name], fams[name] = fitted("table")["score"], fitted.family
        fam = fams["whole"]  # the family every table here fits (the half table's needs are within the whole's)
        # Every capacity doubled (`READ_SNAPPED`'s: a size class doubled is one), so any table here packs within it.
        grow = lambda sh: dataclasses.replace(sh, **{d: getattr(sh, d) * 2 for d in READ_SNAPPED})  # noqa: E731
        # Its ladder doubled, and full (`read_shapes` buckets: a short one is refitted, `ShapeFamily.rebucket`),
        # its top doubled again for each bucket it lacks.
        chunks, rows = [c * 2 for c in fam.chunks], [r * 2 for r in fam.rows]
        while len(chunks) < cfg.read_shapes:
            chunks, rows = [*chunks, chunks[-1] * 2], [*rows, rows[-1]]
        big = dataclasses.replace(fam, fitted=grow(fam.fitted), shape=grow(fam.shape), hits=fam.hits * 2,
                                  chunks=tuple(chunks), rows=tuple(rows))
        for dtype, tol in ((torch.float32, 1e-5),):
            reader = ev.TableReader(cfg, inp.hits, run.device, table(whole), big)
            assert reader.family == big
            held = []
            for name, keep in (("whole", whole), ("half", half), ("whole", whole)):
                reader.retable(table(keep), inp.hits, big)
                reader.graphs(run.net, run.pool, dtype)
                otrain.prewarm(reader.warm_inputs())
                held.append(dict(reader._held))
                got, ids = reader("table")["score"], np.unique(cell[keep])
                assert np.isfinite(got[ids]).all()
                np.testing.assert_allclose(got[ids], want[dtype, name][ids], rtol=tol, atol=tol)
            assert all(h == held[0] for h in held) and len(held[0]) <= len(big.chunks)  # one set of graphs
            # Released between calls (`OmniServer`'s), a reader pins none of its tables; the next reads as before.
            probe = table(whole)
            ref = weakref.ref(probe["table"][0])
            reader.retable(probe, inp.hits, big)
            reader.graphs(run.net, run.pool, dtype)
            reader("table")
            del probe
            reader.release()
            gc.collect()
            assert ref() is None and reader._held == held[0]
            reader.retable(table(whole), inp.hits, big)
            reader.graphs(run.net, run.pool, dtype)
            np.testing.assert_allclose(reader("table")["score"][np.unique(cell[whole])],
                                       want[dtype, "whole"][np.unique(cell[whole])], rtol=tol, atol=tol)
    finally:
        torch.set_float32_matmul_precision(prec)
    rs = table(whole)["table"][0]
    keys = np.unique(ktrain.keys_of(rs.i_mol, rs.i_spec))
    kcfg = dataclasses.replace(cfg, count_hits=ev.COUNT_HITS)
    own = ktrain.RaggedShape.fit(Costs.of(store, spectra, keys >> 32, keys & 0xFFFFFFFF), cfg.count_pairs, 1.0,
                                 cfg.row_len, cfg.chunk_len)
    wide = dataclasses.replace(big, count=dataclasses.replace(own, mols=own.mols * 2, formulas=own.formulas * 2,
                                                              uspectra=own.uspectra * 2, spectra=own.spectra * 2))
    used, counts = {}, {}
    for name, fit in (("own", None), ("family", lambda c: oshapes.fit_count(wide, c, cfg)[1])):
        shape_of = (lambda c, fit=fit, name=name: used.setdefault(name, fit(c))) if fit else None
        ktrain.count_universe(store, spectra, keys, kcfg, root / f"count_{name}.npz", print, fit=shape_of)
        counts[name] = np.load(root / f"count_{name}.npz")["edges"]
    assert used["family"].mols >= own.mols * 2  # counted in another shape than its own fit
    np.testing.assert_array_equal(counts["family"], counts["own"])
    # A held counter (`OmniServer.count_graph`'s): its graph replayed over other keys counts each pass afresh, its
    # widest the pass's own.
    held, fam_fit = [], lambda c: oshapes.fit_count(wide, c, cfg)[1]  # noqa: E731
    counter_of = lambda sh: held[0] if held else held.append(EdgeCount(sh, run.device)) or held[0]  # noqa: E731
    sub = keys[: len(keys) // 3]
    fresh = ktrain.count_universe(store, spectra, sub, kcfg, root / "count_sub.npz", print, fit=fam_fit)
    for name, k in (("whole", keys), ("sub", sub), ("whole", keys)):
        res = ktrain.count_universe(store, spectra, k, kcfg, root / "count_held.npz", print, fit=fam_fit,
                                    counter_of=counter_of)
        got = np.load(root / "count_held.npz")["edges"]
        np.testing.assert_array_equal(got, counts["family"] if name == "whole" else
                                      np.load(root / "count_sub.npz")["edges"])
        if name == "sub":
            assert res["widest"] == fresh["widest"]
    assert len(held) == 1 and held[0].graph is not None


def test_panel_answers_key_by_input_row_through_molecule_id(tmp_path):
    """answers.parquet's own qid is another numbering than the input's row (bench's score files); the answer a
    query gets is its molecule's, never the one sharing its qid."""
    (tmp_path / "input").mkdir()
    pl.DataFrame({"molecule_id": ["m2", "m0", "m1"], "spectra": [[5], [3, 4], []]}).write_parquet(
        tmp_path / "input/queries.parquet")
    pl.DataFrame({"qid": [0, 1, 2], "molecule_id": ["m0", "m1", "m2"], "key": ["K0", "K1", "K2"],
                  "formula": ["F0", "F1", "F2"]}).write_parquet(tmp_path / "answers.parquet")
    a = ev.panel_answers(tmp_path)
    assert a["qid"].to_list() == [0, 1, 2]
    assert a["key"].to_list() == ["K2", "K0", "K1"]
    assert a["spectra"].to_list() == [[5], [3, 4], []]
    pl.DataFrame({"qid": [0, 1], "molecule_id": ["m0", "m1"], "key": ["K0", "K1"], "formula": ["F0", "F1"]}
                 ).write_parquet(tmp_path / "answers.parquet")
    with pytest.raises(ValueError, match="without an answer"):
        ev.panel_answers(tmp_path)


def test_w1_view_is_built_once_and_rebuilt_when_an_input_changes(tmp_path, monkeypatch):
    """The view is cached beside its inputs' digests: a second read does not rebuild it; a changed input does."""
    from casmi.e2s import evaluate as e2s_eval

    files = {n: tmp_path / f"{n}.bin" for n in ("POOL", "STAGE1", "SERVED", "W1_SHORT")}
    for n, p in files.items():
        p.write_bytes(n.encode())
        monkeypatch.setattr(e2s_eval, n, p)
    monkeypatch.setattr(ev, "read_queries", lambda path: pl.DataFrame({"qid": [0]}))
    built = []
    monkeypatch.setattr(ev, "_w1_view", lambda: built.append(1) or pl.DataFrame({"qid": [len(built)]}))
    cache = tmp_path / "w1_view.parquet"
    assert ev.w1_view(cache)[0]["qid"].to_list() == [1]
    assert ev.w1_view(cache)[0]["qid"].to_list() == [1] and len(built) == 1
    files["SERVED"].write_bytes(b"other")
    assert ev.w1_view(cache)[0]["qid"].to_list() == [2]


class _Store:
    """An isomer store's per-row ik14, metric key and SMILES, row r's all `K<r>`."""

    def __init__(self, n: int):
        self.ik14 = np.array([f"K{r:013d}" for r in range(n)], "S14")

    def metric_keys(self, rows):
        return self.ik14[rows]

    def smiles(self, rows):
        return [f"C{r}" for r in np.asarray(rows).tolist()]


class _Roster:
    """Two panel queries: one formula of 4 identities (truth row 2), one of 300 (truth row 150)."""

    def __init__(self):
        from types import SimpleNamespace

        self.store = _Store(1000)
        self.table = pl.DataFrame({"qid": [7, 8], "local": ["0", "1"], "formula": ["C4", "C9"], "pop": ["np", "np"]})
        self._cat = {7: (np.arange(10, 14), 12), 8: (np.arange(500, 800), 650)}
        self._ns = SimpleNamespace

    def queries(self, pop):
        return self.table.filter(pl.col("pop") == pop)

    def catalogue(self, qid, scope):
        rows, truth = self._cat[qid]
        return self._ns(rows=rows, is_truth=rows == truth)


def _answers(keys):
    """A panel's input queries 5 and 3: their numbering is neither the roster's qid nor its `local`."""
    return pl.DataFrame({"qid": pl.Series([5, 3], dtype=pl.UInt32), "key": keys})


def test_roster_rows_hold_the_truth_and_a_seeded_sample_of_its_formula():
    r = _Roster()
    # Answers list the 300-identity query's truth first: a roster query is its input by its truth's key.
    t = ev.roster_rows(r, "np", _answers(["K0000000000650", "K0000000000012"]), sample=127)
    a, b = t.filter(pl.col("qid") == 3), t.filter(pl.col("qid") == 5)
    assert a["roster_qid"].unique().to_list() == [7] and b["roster_qid"].unique().to_list() == [8]
    assert a["isomer_row"].sort().to_list() == [10, 11, 12, 13]  # fewer than the sample: every identity
    assert b.height == 128 and b["is_true"].sum() == 1 and b.filter("is_true")["isomer_row"].item() == 650
    assert b["isomer_row"].is_unique().all() and b["isomer_row"].is_between(500, 799).all()
    assert b["n_formula"].unique().to_list() == [300] and a["n_formula"].unique().to_list() == [4]
    again = ev.roster_rows(r, "np", _answers(["K0000000000650", "K0000000000012"]), sample=127)
    assert again.equals(t)  # the same rows for every scorer


@pytest.mark.parametrize("keys", [["K0000000000012", "K0000000000651"],  # a truth that is no answer
                                  ["K0000000000012", "K0000000000012"]])  # a key two answers share
def test_roster_rows_refuse_truths_that_do_not_pair_with_the_answers(keys):
    with pytest.raises(ValueError, match="pair by key|repeat a key"):
        ev.roster_rows(_Roster(), "np", _answers(keys), sample=127)


class _Spectra:
    """Three spectra: 4 peaks, none, and one at the store's 512-peak limit."""

    def __init__(self):
        rng = np.random.default_rng(0)
        lens = np.array([4, 0, 512])
        self.peak_off = np.r_[0, np.cumsum(lens)]
        self.mz = np.sort(rng.uniform(50, 500, lens.sum()))
        self.it = rng.uniform(0.001, 1, lens.sum()).astype(np.float32)
        self.it[:4] = [100.0, 0.8, 1.5, 0.4]  # base 100: 1% keeps 100 and 1.5, 0.5% also 0.8

    def peaks(self, i):
        s = slice(self.peak_off[i], self.peak_off[i + 1])
        return self.mz[s], self.it[s]


def test_degraded_spectra_keep_the_peaks_over_the_floor_and_the_strongest_under_the_cap():
    store = _Spectra()
    mz, it = ev.DegradedSpectra(store, floor=0.01).peaks(0)
    assert it.tolist() == [100.0, 1.5] and (np.diff(mz) > 0).all()
    assert np.allclose(ev.DegradedSpectra(store, floor=0.005).peaks(0)[1], [100.0, 0.8, 1.5])
    mz, it = ev.DegradedSpectra(store, cap=3).peaks(2)
    assert len(it) == 3 and set(it.tolist()) == set(np.sort(store.peaks(2)[1])[-3:].tolist())
    assert (np.diff(mz) > 0).all()  # still in m/z order
    assert len(ev.DegradedSpectra(store, floor=0.01).peaks(1)[0]) == 0


def test_degraded_raw_counts_are_what_the_acquisition_recorded():
    store = _Spectra()
    ids = np.array([0, 2])
    # Nothing dropped: the store's own counts, its limit written 513 (cut, true count unknown).
    assert ev.DegradedSpectra(store, floor=1e-9).raw_peaks(ids).tolist() == [4, 0, 513]
    # A cap is the whole recording: exact. A floor that thins the clipped spectrum makes its count known.
    assert ev.DegradedSpectra(store, cap=64).raw_peaks(ids).tolist() == [4, 0, 64]
    assert ev.DegradedSpectra(store, floor=0.5).raw_peaks(ids)[2] < 512



def test_a_count_basis_moves_with_the_build_and_the_vocabulary(tmp_path):
    (tmp_path / "build.json").write_text('{"inputs": {"table": "a"}}')
    a = ev.count_basis(tmp_path, ("[M+H]+",))
    assert ev.count_basis(tmp_path, ("[M+H]+",)) == a and json.loads(json.dumps(a)) == a  # as count.json holds it
    assert ev.count_basis(tmp_path, ("[M+Na]+",)) != a
    (tmp_path / "build.json").write_text('{"inputs": {"table": "b"}}')
    assert ev.count_basis(tmp_path, ("[M+H]+",)) != a


def test_a_count_plan_makes_counts_host_checks(tmp_path):
    """`count_plan` (`count`'s every step before the GPU, `score --check`'s): a count its count.json records under
    this basis is reused only if it holds exactly the read set's instances (22957 failed on that after 9.7 h
    queued); one it does not record is counted, less what an edge base holds; a non-kinetics network has no count.
    `count` follows the plan: with every instance in the base it counts none, and its count is then reused."""
    kin, other = dataclasses.replace(OConfig(), emission="kinetics"), dataclasses.replace(OConfig(), emission="pair")
    adducts, corpus = ("[M+H]+",), tuple(ev.otrain.corpus_adducts())
    (tmp_path / "build.json").write_text('{"inputs": {"table": "a"}}')
    keys = np.array([3, 5, 9], np.int64)
    np.savez(tmp_path / "edges.npz", keys=keys, edges=np.ones(3, np.int32), widest=np.int64(4), hits=np.int64(ev.COUNT_HITS))
    assert ev.count_plan(tmp_path, kin, adducts, keys).summary() == {"instances": 3, "reuse": False, "from_base": 0, "to_count": 3}
    (tmp_path / "count.json").write_text(json.dumps({"basis": ev.count_basis(tmp_path, adducts)}))
    assert ev.count_plan(tmp_path, kin, adducts, keys).summary() == {"instances": 3, "reuse": True}
    with pytest.raises(AssertionError, match="counts other instances"):
        ev.count_plan(tmp_path, kin, adducts, keys[:2])
    with pytest.raises(AssertionError, match="counts other instances"):
        ev.count(tmp_path, kin, adducts, keys[:2], print)
    assert not ev.count_plan(tmp_path, kin, ("[M+Na]+",), keys[:2]).reuse  # another vocabulary recounts
    with pytest.raises(ValueError, match="kinetics"):
        ev.count_plan(tmp_path, other, adducts, keys)
    base = tmp_path / "base.npz"
    np.savez(base, keys=np.array([3, 9], np.int64), edges=np.array([7, 8], np.int32), widest=np.int64(6),
             hits=np.int64(ev.COUNT_HITS))
    plan = ev.count_plan(tmp_path, kin, corpus, keys, base)
    assert plan.summary() == {"instances": 3, "reuse": False, "from_base": 2, "to_count": 1}
    assert plan.edges.tolist() == [7, 0, 8] and plan.widest == 6 and plan.missing.tolist() == [False, True, False]
    np.savez(base, keys=keys, edges=np.array([7, 1, 8], np.int32), widest=np.int64(6), hits=np.int64(ev.COUNT_HITS))
    got = ev.count(tmp_path, kin, corpus, keys, print, base)  # the whole count from the base: no GPU
    assert got["from_base"] == 3 and got["widest"] == 6 and "count" not in got
    assert np.load(tmp_path / "edges.npz")["edges"].tolist() == [7, 1, 8]
    assert ev.count_plan(tmp_path, kin, corpus, keys, base).reuse
    np.savez(base, keys=keys, edges=np.ones(3, np.int32), widest=np.int64(4), hits=np.int64(ev.COUNT_HITS + 1))
    (tmp_path / "count.json").unlink()
    with pytest.raises(AssertionError, match="window cap"):
        ev.count_plan(tmp_path, kin, corpus, keys[:1], base)


def test_a_read_sets_instances_do_not_depend_on_the_unit_width(toy, tmp_path):  # noqa: F811
    """`score --check` keys each table once for all its networks: a read set's instances are every cell against its
    query's spectra, whatever `cands` units it is cut into (one query here is longer than any width's unit)."""
    store, ps, _, _ = toy
    _, tables = toy_tables(toy, tmp_path)
    for cells, _ in tables.values():
        keys = [np.unique(keys_of(rs.i_mol, rs.i_spec)) for rs in
                (odata.QueryReadSet("w", store, ps, cells, c) for c in (1, 3, 4, 16))]
        assert all(np.array_equal(keys[0], k) for k in keys[1:]) and len(keys[0])


def test_score_check_runs_the_reads_checks_on_the_host(toy, tmp_path, monkeypatch, deny_cuda):  # noqa: F811
    """`score(check=True)` builds the networks and each table's read set and plans its count, touching no GPU and
    writing nothing: it passes on a count of the read set's instances and refuses one of other instances, as the
    read itself would only after its queue wait."""
    store, ps, _, _ = toy

    def gpu(*a, **k):
        raise AssertionError("the check reached the GPU")

    for name in ("TableReader", "count", "write_unscored"):
        monkeypatch.setattr(ev, name, gpu)
    monkeypatch.setattr(ev.torch.cuda, "graph_pool_handle", gpu)
    monkeypatch.setattr(ev.otrain._Bypasses, "installed", gpu)
    monkeypatch.setattr(ev, "rows_id", lambda p: "r1")
    monkeypatch.setattr(ev, "PackedStore", lambda p: store)
    monkeypatch.setattr(ev.PackedSpectra, "load", lambda p: ps)
    monkeypatch.setattr(ev.odata, "store_peak_counts", lambda s, src=None: np.ones(4, np.int64))
    ckpt = omni_checkpoint(tmp_path / "ema_7.pt")
    out = tmp_path / "table"
    out.mkdir()
    (out / "build.json").write_text(json.dumps({"rows_id": "r1", "inputs": {"table": "t"}}))
    t = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["a", "b", "c"], "row": [0, 1, 2], "ok": [True, True, True]},
                     schema_overrides={"qid": pl.UInt32})
    t.write_parquet(out / "table.parquet")
    q = pl.DataFrame({"qid": [0, 1], "spectra": [[0, 2], [1]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    q.write_parquet(out / "queries.parquet")
    cfg, net, _ = ev.network(ckpt, None)
    rs = odata.QueryReadSet("t", store, ps, ev.read_cells(t, q), cfg.cands)
    keys = np.unique(keys_of(rs.i_mol, rs.i_spec))
    (out / "count.json").write_text(json.dumps({"basis": ev.count_basis(out, net.cfg.adducts)}))
    np.savez(out / "edges.npz", keys=keys, edges=np.ones(len(keys), np.int32), widest=np.int64(4), hits=np.int64(ev.COUNT_HITS))
    before = {p: p.read_bytes() for p in sorted(tmp_path.rglob("*")) if p.is_file()}
    plan = ev.score([out], [ev.Read("a", ckpt), ev.Read("b", ckpt)], check=True)
    assert plan == {f"{ckpt} | {out}": {"instances": len(keys), "reuse": True}}
    assert {p: p.read_bytes() for p in sorted(tmp_path.rglob("*")) if p.is_file()} == before  # nothing written
    np.savez(out / "edges.npz", keys=keys[:-1], edges=np.ones(len(keys) - 1, np.int32), widest=np.int64(4),
             hits=np.int64(ev.COUNT_HITS))
    with pytest.raises(AssertionError, match="counts other instances"):
        ev.score([out], [ev.Read("a", ckpt)], check=True)
    with pytest.raises(ValueError, match="share a name"):
        ev.score([out], [ev.Read("a", ckpt), ev.Read("a", ckpt)], check=True)
