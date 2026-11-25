import polars as pl

from scripts.editsearch import c3_formula_site_portfolio as portfolio


def test_formula_attempts_share_fixed_budget_and_refill_exhausted_lanes():
    analogues = [portfolio.Founder(str(i), str(i), "C2H6", i + 1) for i in range(16)]
    formulas = [("C2H6", .6, 1), ("C3H8", .4, 2)]
    catalogue = {"C3H8": [portfolio.Founder("db", "db", "C3H8", 1)]}
    wires = {f.smiles: b"record" for f in [*analogues, *catalogue["C3H8"]]}
    wires["0"] = None
    first, second = portfolio._plan(formulas, catalogue, analogues, wires)
    assert len(first) == len(second) == 10
    assert [f.key for f in first[:2]] == ["1", "2"]
    assert [f.key for f in second[:2]] == ["1", "db"]
    lone, empty = portfolio._plan(formulas, catalogue, [], wires)
    assert not lone and len(empty) == 1


def test_cap_direct_reservation_and_fallback_in_fixed_candidate_menus():
    formulas = pl.DataFrame({"qid": [4, 4], "formula": ["C2H6", "C3H8"], "posterior": [.1, .9]})
    rows = [(4, "C2H6", "prior", 1, "other", "CC", "switch")]
    rows += [(4, "C3H8", "prior", i + 1, f"b{i}", "CCC", "complete:attach")
             for i in range(18)]
    generated = pl.DataFrame(rows, schema=portfolio.MOVE_SCHEMA, orient="row")
    direct = pl.DataFrame({"qid": [4] * 10, "mkey": ["b0", *[f"d{i}" for i in range(9)]],
                           "smiles": ["CCC"] * 10, "formula": ["C3H8"] * 10,
                           "operation": ["catalogue"] * 10, "source": ["msg"] * 10,
                           "abs_ppm": list(range(10))})
    got = portfolio._issue(formulas, generated, direct, {})
    pr = got.filter(arm="prior")
    assert len(pr) == 25
    assert pr["mkey"][0] == "b0"
    assert pr["source"][16] == "beam" and pr["source"][17] == "msg"
    assert pr.filter(source="msg").height == 8
    assert pr["mkey"].n_unique() == pr.height
    assert pr.select("mkey", "rank").equals(got.filter(arm="atom").select("mkey", "rank"))
    assert len(got.filter(arm="equal_prior")) < len(pr)


def test_no_draw_from_active_site_view_does_not_replay_its_prior():
    formulas = pl.DataFrame({"qid": [4], "formula": ["C2H6"], "posterior": [1.]})
    generated = pl.DataFrame([(4, "C2H6", "prior", 1, "only", "CC", "switch")],
                             schema=portfolio.MOVE_SCHEMA, orient="row")
    direct = pl.DataFrame(schema={"qid": pl.Int64, "mkey": pl.String, "smiles": pl.String,
                                 "formula": pl.String, "operation": pl.String, "source": pl.String,
                                 "abs_ppm": pl.Float64})
    got = portfolio._issue(formulas, generated, direct, {(4, "C2H6", "atom"): 0})
    assert not got.filter(arm="atom").height
    assert got.filter(arm="shuffle")["mkey"].to_list() == ["only"]


def test_combine_requires_disjoint_full_query_partition(tmp_path, monkeypatch):
    import pytest

    from casmi import receipt

    panel = tmp_path / portfolio.C3 / "manifest.json"
    panel.parent.mkdir(parents=True)
    panel.write_text("{}")
    monkeypatch.setattr(portfolio, "POOLS", {"z_np": 2, "z_other": 2})
    config = {"format": portfolio.FORMAT, "arms": portfolio.ARMS, "parents": {}, "direct_digest": {},
              "parts": 2, "founder_cap": 20, "draw_cap": 25, "direct_cap": 8, "local_cap": 10,
              "open_cap": 2, "proposals": 0, "requests": 0, "budget": {}}

    def write_shard(path, part, qids):
        path.mkdir(exist_ok=True)
        pl.DataFrame({"qid": qids, "pool": ["z_np", "z_other"]}).write_parquet(path / "queries.parquet")
        for name in portfolio.TABLES[1:]:
            pl.DataFrame(schema={"qid": pl.Int64}).write_parquet(path / f"{name}.parquet")
        stamp = receipt.receipt({"panel": panel}, config | {"part": part})
        stamp["outputs"] = {f"{name}.parquet": receipt.file_digest(path / f"{name}.parquet")
                            for name in portfolio.TABLES}
        receipt.write(path / "proposals.json", stamp)

    first, second = tmp_path / "part0", tmp_path / "part1"
    write_shard(first, 0, [10, 30])
    write_shard(second, 1, [20, 40])
    portfolio.combine(tmp_path, [first, second], tmp_path / "combined")
    assert pl.read_parquet(tmp_path / "combined/queries.parquet")["qid"].to_list() == [10, 20, 30, 40]
    write_shard(second, 1, [10, 40])
    with pytest.raises(ValueError, match="partition the full"):
        portfolio.combine(tmp_path, [first, second], tmp_path / "duplicate")


def test_partial_pmi_fallback_uses_only_admitted_copy_closed_drawings(tmp_path):
    from casmi import receipt

    ns = tmp_path / portfolio.C3
    ns.mkdir(parents=True)
    c3 = ns / "manifest.json"
    c3.write_text("{}")
    base = tmp_path / portfolio.BASELINE
    base.mkdir(parents=True)
    f = base / "formulas.parquet"
    queries = pl.DataFrame({"qid": [5], "formula": ["C2H6"], "rank": [1], "posterior": [1.]})
    queries.write_parquet(f)
    receipt.write(base / "proposals.json", {"outputs": {f.name: receipt.file_digest(f)}})
    ranked = tmp_path / "ranked"
    ranked.mkdir()
    catalogue = pl.DataFrame({"formula": ["C2H6"] * 3, "mkey": ["denied", "backup", "ranked"],
                              "smiles": ["a", "b", "c"], "isomer_row": [1, 2, 3]})
    permitted = catalogue.filter(pl.col("mkey") != "denied")
    clipped = permitted.filter(mkey="ranked").with_columns(qid=pl.lit(5, pl.Int64),
                                                           rank=pl.lit(1), score=pl.lit(.7))
    clipped.write_parquet(ranked / "ranks.parquet")
    permitted.write_parquet(ranked / "eligible-catalogue.parquet")
    meta = {"config": {"format": portfolio.PMI_FORMAT},
            "inputs": {"c3": receipt.file_digest(c3), "formulas": receipt.file_digest(f)},
            "outputs": {p.name: receipt.file_digest(p) for p in ranked.iterdir()}}
    receipt.write(ranked / "meta.json", meta)
    got, _ = portfolio._ranked_catalogue(ranked, tmp_path, queries, catalogue, catalogue)
    assert got["mkey"].to_list() == ["ranked", "backup"]
