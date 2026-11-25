import json
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.absent import kaggle_beam
from casmi.absent.live_beam import BeamResult, Nominee


def test_gate_uses_full_denominator_and_rejects_changed_physical_rows():
    bags = pl.DataFrame({"qid": range(20)})
    slate = pl.DataFrame({"qid": [7, 3, 3], "ik14": ["A", "B", "C"]})
    scores = slate.with_columns(p_absent=pl.lit(.8))
    assert kaggle_beam.route(scores, slate, bags, 5).row(0) == (1, 3, .8)
    with pytest.raises(ValueError, match="exact nominee roster"):
        kaggle_beam.route(scores.reverse(), slate, bags, 5)
    different = scores.with_columns(p_absent=pl.when(pl.col("ik14") == "C").then(.9).otherwise(pl.col("p_absent")))
    with pytest.raises(ValueError, match="one finite ABSENT probability"):
        kaggle_beam.route(different, slate, bags, 5)
    missing = scores.with_columns(p_absent=pl.when(pl.col("qid") == 3).then(None).otherwise(pl.col("p_absent")))
    assert kaggle_beam.route(missing, slate, bags, 5).row(0) == (1, 7, .8)


@pytest.mark.parametrize("derive_formula", [False, True])
def test_shadow_uses_guarded_parents_and_preserves_physical_incumbent_prefix(monkeypatch, derive_formula):
    rows = pl.DataFrame({"qid": [3] * 128, "ik14": [f"drawing-{i}" for i in range(128)], "row": range(128),
                         "smiles": [f"s{i}" for i in range(128)], "formula": ["C2H6"] * 128})
    slate = rows.select(kaggle_beam.KEYS).with_row_index("nomination_rank", offset=1)
    scores = slate.select(kaggle_beam.KEYS).with_columns(p_absent=pl.lit(.9))
    bags = pl.DataFrame({"qid": range(20), "formula": ["C3H8"] * 20, "spectra": [[1, 0]] * 20})
    founders = pl.DataFrame({"qid": [3, 3, 3, 4], "source": ["spectral", "db_spec2fp", "spectral", "spectral"],
                             "smiles": ["a", "b", "c", "unused"],
                             "mkey": ["A" * 14, "A" * 14, "C" * 14, "D" * 14], "rank": [1, 1, 2, 1]})
    keys = [chr(65 + i // 26) + chr(65 + i % 26) + "A" * 12 for i in range(128)]
    monkeypatch.setattr(kaggle_beam, "metric_keys", lambda smiles, _: keys)
    monkeypatch.setattr(kaggle_beam, "prepare_parents", lambda smiles, _: {s: s.encode() for s in smiles})
    store = SimpleNamespace(adduct_id=[0, 1], precursor_mz=[100., 101.],
                            adducts=SimpleNamespace(names=["[M+H]+", "[M+Na]+"]),
                            peaks=lambda i: (np.array([20. + i]), np.array([1.])))

    class Spectra:
        def __len__(self):
            return 2

        def __getattr__(self, name):
            return getattr(store, name)

    def nominate(requests, *, policy):
        assert len(requests) == 1 and policy.preserve == 32 and not policy.complete_open
        request = requests[0]
        assert request.incumbent_keys == keys
        assert request.p_absent == .9 and request.formula == "C3H8"
        assert [name for name, _ in request.observations] == ["[M+Na]+", "[M+H]+"]
        assert [(p.smiles, p.prior, p.wire) for p in request.founders] == [("b", 1., b"b"), ("c", .5, b"c")]
        return [BeamResult(True, 127, (Nominee("CCC", "Z" * 14, "bridge", 1.),))]

    monkeypatch.setattr(kaggle_beam, "nominate_batch", nominate)
    incumbent = None
    if derive_formula:
        bags = bags.drop("formula")
        incumbent = pl.DataFrame({
            "qid": [3, 3, 3, 4],
            "ik14": ["z-tied", "a-winner-outside-slate", "drawing-0", "other-query"],
            "score": [5., 5., 4., 10.],
            "formula": ["C4H10", "C3H8", "C2H6", "C5H12"],
        }).lazy()
    gate, mixed = kaggle_beam.shadow(scores, slate, rows.lazy(), bags, founders.lazy(), Spectra(),
                                      budget_pct=5, workers=1, incumbent=incumbent)
    assert gate.select("qid", "formula", "spectra").rows() == [(3, "C3H8", [1, 0])]
    assert mixed.height == 128 and mixed["rank"].to_list() == list(range(1, 129))
    assert mixed["ik14"][:-1].to_list() == rows["ik14"][:-1].to_list()
    assert mixed.row(-1, named=True) == {
        "qid": 3, "ik14": "Z" * 14, "rank": 128, "row": -1, "key": "Z" * 14,
        "smiles": "CCC", "formula": "C3H8", "generated": True,
    }


@pytest.mark.parametrize("signed_keys", [False, True])
def test_served_founders_screen_and_deduplicate_before_taking_eight(monkeypatch, signed_keys):
    keys = ["A" * 14] * 3 + [chr(66 + i) * 14 for i in range(9)] + ["Z" * 14]
    pool = pl.DataFrame({
        "qid": [3] * 12 + [4], "ik14": [f"d{i:02d}" for i in range(13)],
        "score": [10., 9., 9., *(8. - i for i in range(9)), 11.],
        "smiles": [f"s{i}" for i in range(13)], "mkey": keys,
        "db_eligible": [False] + [True] * 12,
    })
    if not signed_keys:
        monkeypatch.setattr(kaggle_beam, "metric_keys", lambda ss, _: [keys[int(s[1:])].encode() for s in ss])
        pool = pool.drop("mkey")
    result = kaggle_beam.served_founders(pool.reverse().lazy(), pl.LazyFrame({"qid": [3]}), 1)
    assert result["smiles"].to_list() == ["s1", *(f"s{i}" for i in range(3, 10))]
    assert result["rank"].to_list() == list(range(1, 9))
    assert result["mkey"].n_unique() == 8


def test_unkeyed_founders_resolve_the_tail_only_for_bags_short_of_eight(monkeypatch):
    ids = [f"d{i:02d}" for i in range(20)]
    pool = pl.DataFrame({"qid": [1] * 20 + [2] * 20, "ik14": ids * 2, "score": [float(20 - i) for i in range(20)] * 2,
                         "smiles": [f"{qid}-{i}" for qid in (1, 2) for i in range(20)], "db_eligible": [True] * 40})
    asked = []

    def keys(smiles, _):
        asked.append(list(smiles))
        return [chr(65 + (0 if s.startswith("1-") and int(s[2:]) < 12 else int(s[2:]))).encode() * 14 for s in smiles]

    monkeypatch.setattr(kaggle_beam, "metric_keys", keys)
    chosen = kaggle_beam.served_founders(pool.lazy(), pl.LazyFrame({"qid": [1, 2]}), 1)
    assert asked[1] == [f"1-{i}" for i in range(16, 20)]
    assert chosen.filter(pl.col("qid") == 1)["smiles"].to_list() == ["1-0", *(f"1-{i}" for i in range(12, 19))]
    assert chosen.filter(pl.col("qid") == 2)["smiles"].to_list() == [f"2-{i}" for i in range(8)]


def test_shadow_does_no_nomination_when_the_incumbent_winner_has_no_formula():
    slate = pl.DataFrame({"qid": [1], "ik14": ["scored"], "nomination_rank": [1]})
    scores = slate.select(kaggle_beam.KEYS).with_columns(p_absent=pl.lit(.9))
    bags = pl.DataFrame({"qid": [1], "spectra": [[12, 15]]})
    incumbent = pl.DataFrame({"qid": [1, 1], "ik14": ["missing", "scored"], "score": [2., 1.],
                              "formula": [None, "C3H8"]})
    gate, mixed = kaggle_beam.shadow(scores, slate, pl.LazyFrame(), bags, pl.LazyFrame(), None,
                                      budget_pct=100, workers=1, incumbent=incumbent.lazy())
    assert gate.select("qid", "formula", "spectra").rows() == [(1, None, [12, 15])]
    assert mixed.is_empty()


def test_shadow_refuses_same_path_with_changed_score_bytes(tmp_path, monkeypatch):
    paths = {name: tmp_path / name for name in ("scores", "slate", "candidates", "bags", "founders")}
    for path in paths.values():
        path.write_bytes(b"original")
    spectra = tmp_path / "spectra"
    spectra.mkdir()
    for name in kaggle_beam.STORE_FILES:
        (spectra / name).touch()
    manifest, out = tmp_path / "input.json", tmp_path / "out"
    receipt.write(manifest, kaggle_beam.input_binding(paths, spectra))
    args = ["beam", "--spectra", str(spectra), "--out", str(out), "--input-manifest", str(manifest),
            "--input-sha256", receipt.file_digest(manifest)["sha256"]]
    for name, path in paths.items():
        args.extend([f"--{name}", str(path)])
    monkeypatch.setattr(sys, "argv", args)
    paths["scores"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="trusted pre-injection manifest"):
        kaggle_beam.main()
    assert not out.exists()


def test_live_export_keeps_original_count_rows_and_only_four_guarded_slots(tmp_path):
    pack = tmp_path / "counted"
    reference = tmp_path / "reference"
    query = tmp_path / "queries"
    library = tmp_path / "library"
    for path in (pack, reference / "spectra_store", query, library):
        path.mkdir(parents=True)
    for path in (reference / "spectra_store", query):
        for name in kaggle_beam.STORE_FILES:
            (path / name).touch()
    pl.DataFrame({"mol_id": [1, 20, 10]}).write_parquet(reference / "spectra_store/meta.parquet")
    keys = pl.DataFrame({"qid": [9], "ik14": ["draw"]})
    proposals = keys.with_columns(smiles=pl.lit("CC"))
    keys.with_columns(row=pl.lit(57), formula=pl.lit("C2H6"), ok=pl.lit(True)).write_parquet(pack / "table.parquet")
    pl.DataFrame({"qid": [9], "spectra": [[8, 2]]}).write_parquet(pack / "queries.parquet")
    for name in ("row_refs.npy", "build.json"):
        (pack / name).touch()
    generation = kaggle_beam.counted_generation(pack)
    score, slate, incumbent, queries, hybrid = (tmp_path / name for name in (
        "score.parquet", "slate.parquet", "incumbent.parquet", "queries.parquet", "hybrid.json",
    ))
    keys.with_columns(p_absent=pl.lit(.9)).write_parquet(score)
    keys.with_columns(nomination_rank=pl.lit(1)).write_parquet(slate)
    proposals.write_parquet(incumbent)
    pl.DataFrame({"qid": [9, 10], "spectra": [[2, 8, 4], [7]]}).write_parquet(queries)
    receipt.write(hybrid, {"queries": receipt.file_digest(queries), "query": kaggle_beam._store_stamp(query),
                           "reference": kaggle_beam._store_stamp(reference / "spectra_store")})
    donors = library / "donors.parquet"
    refs = library / "reference_structures.parquet"
    bags = library / "bags.parquet"
    pl.DataFrame({"bag_id": [9], "spectra": [[2, 8]]}).write_parquet(bags)
    pl.DataFrame({"bag_id": [9, 9], "lib_row": [2, 1], "key": ["A" * 14, "B" * 14],
                  "rank": [2, 4], "formula": ["C3H8", "C5H12"]}).write_parquet(donors)
    pl.DataFrame({"mol_id": [10, 20], "metric_key": ["A" * 14, "B" * 14], "formula": ["C3H8", "C5H12"],
                  "smiles": ["CCC", "CCCCC"]}).write_parquet(refs)
    manifest = library / "manifest.json"
    receipt.write(manifest, {"inputs": {"nomination": receipt.file_digest(slate),
                                         "retrieval": {"hybrid_manifest": receipt.file_digest(hybrid)},
                                         **{p.name: receipt.file_digest(p) for p in (donors, refs, bags)}}})
    paths = dict(library_sidecar=library, library_inputs=library, library_sha=receipt.file_digest(manifest)["sha256"])
    output = tmp_path / "export"
    sha = kaggle_beam.publish_live_inputs(output, pack, proposals, score, slate, incumbent, queries, query, reference,
                                          hybrid, paths, generation)
    assert pl.read_parquet(output / "founders.parquet").rows() == [(9, "spectral", 3, "A" * 14, "CCC")]
    assert pl.read_parquet(output / "bags.parquet").rows() == [(9, [8, 2]), (10, None)]
    assert pl.read_parquet(output / "candidates.parquet")["row"].to_list() == [57]
    sources = {"scores": score, "slate": slate, "incumbent": incumbent}
    sources.update({name: output / f"{name}.parquet" for name in ("founders", "bags", "candidates")})
    assert json.loads((output / "input.json").read_text()) == kaggle_beam.input_binding(sources, query)
    assert sha == receipt.file_digest(output / "input.json")["sha256"]
    (pack / "row_refs.npy").write_bytes(b"changed geometry")
    with pytest.raises(ValueError, match="physical inputs changed"):
        kaggle_beam.publish_live_inputs(tmp_path / "wrong", pack, proposals, score, slate, incumbent, queries, query,
                                        reference, hybrid, paths, generation)
    donors.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not bind donors"):
        kaggle_beam.publish_live_inputs(tmp_path / "wrong", pack, proposals, score, slate, incumbent, queries, query,
                                        reference, hybrid, paths, generation)
