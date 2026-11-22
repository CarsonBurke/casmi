"""`casmi.omni.serve`: fwd-v2's spectrum handling as the evaluation's, the queries' readable spectra, and a store
whose adduct ids would index other adducts refused before anything is packed."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.omni import serve


def test_the_fixed_packing_is_fwd_v2s():
    from casmi.e2s.kgroups import FWD_V2
    from casmi.forward.score import load_model

    if not FWD_V2.exists():
        pytest.skip("fwd-v2's checkpoint is not in this tree")
    _, cfg = load_model(FWD_V2, torch.device("cpu"))
    assert {k: getattr(cfg, k) for k in serve.FWD_V2_PACKING} == serve.FWD_V2_PACKING


def test_queries_keep_their_readable_spectra_sorted_and_take_the_tables_qid_type():
    adducts = SimpleNamespace(charge=np.array([1, 2, -1]))
    spectra = SimpleNamespace(adduct_id=np.array([0, 1, 2, -1, 0, 0]), adducts=adducts,
                              high_res=np.array([True, True, True, True, False, True]))
    q = pl.DataFrame({"qid": [3, 9], "spectra": [[5, 0, 1, 4], [2, 3]]})
    got = serve.readable_queries(q, spectra, pl.UInt32)
    assert got.schema["qid"] == pl.UInt32
    assert got["spectra"].to_list() == [[0, 5], [2]]  # 1 doubly charged, 4 low resolution, 3 no adduct


def test_a_store_with_another_adduct_vocabulary_is_refused(tmp_path, monkeypatch):
    import casmi.spectra

    torch.save({"omni": {"adducts": ["[M+H]+", "[M+Na]+"]}}, tmp_path / "ema.pt")
    store = SimpleNamespace(adducts=SimpleNamespace(names=("[M+Na]+", "[M+H]+")))
    monkeypatch.setattr(casmi.spectra, "SpectrumStore", lambda path: store)
    with pytest.raises(ValueError, match="adduct vocabulary is not the network's"):
        serve.serve(tmp_path / "t.parquet", tmp_path / "q.parquet", tmp_path / "store", tmp_path / "ema.pt",
                    tmp_path / "work", tmp_path / "c.parquet", None, 1)
    assert not (tmp_path / "work").exists()


def test_the_cli_hands_every_path_to_serve_resolved(tmp_path, monkeypatch):
    got = {}
    monkeypatch.setattr(serve, "serve", lambda **kw: got.update(kw) or {})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["serve", "--table", "t.parquet", "--queries", "q.parquet", "--spectra", "store",
                                     "--ckpt", "ema.pt", "--work", "w", "--out", "c.parquet", "--precision", "fp16"])
    serve.main()
    assert got["store"] == tmp_path / "store" and got["work"] == tmp_path / "w" and got["amp"] == torch.float16
    assert all(got[k].is_absolute() for k in ("table", "queries", "store", "ckpt", "work", "out"))


@pytest.mark.parametrize(("q", "message"), [
    ({"qid": [1, 1, 2], "spectra": [[0], [1], [2]]}, "repeats a qid"),
    ({"qid": [1], "spectra": [[0]]}, "not in"),
    ({"qid": [1, 2], "spectra": [[0], [-1]]}, "outside"),
    ({"qid": [1, 2], "spectra": [[0], [3]]}, "outside"),
])
def test_queries_that_cannot_be_the_tables_are_refused_before_anything_is_packed(tmp_path, monkeypatch, q, message):
    import casmi.spectra

    names = ("[M+H]+",)
    torch.save({"omni": {"adducts": list(names)}}, tmp_path / "ema.pt")
    class Store:  # three readable spectra
        adducts = SimpleNamespace(names=names, charge=np.array([1]))
        adduct_id, high_res = np.zeros(3, int), np.ones(3, bool)

        def __len__(self):
            return 3

    monkeypatch.setattr(casmi.spectra, "SpectrumStore", lambda path: Store())
    pl.DataFrame({"qid": [1, 2], "ik14": ["A", "B"], "smiles": ["C", "CC"]}).write_parquet(tmp_path / "t.parquet")
    pl.DataFrame(q).write_parquet(tmp_path / "q.parquet")
    with pytest.raises(ValueError, match=message):
        serve.serve(tmp_path / "t.parquet", tmp_path / "q.parquet", tmp_path / "store", tmp_path / "ema.pt",
                    tmp_path / "work", tmp_path / "c.parquet", None, 1)
    assert not (tmp_path / "work").exists()
