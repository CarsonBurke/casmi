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
