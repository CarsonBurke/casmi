import json

import polars as pl

from casmi.chem import scorer_key
from scripts.kaggle.rehearsal_score import main


def test_pinned_roster_counts_missing_answer_as_a_miss(tmp_path, monkeypatch):
    truths = tmp_path / "truths.parquet"
    pl.DataFrame(
        {"molecule_id": ["001", "002", "003"], "truth_key": [scorer_key("CC")] * 3}
    ).write_parquet(truths)
    roster = tmp_path / "roster.csv"
    roster.write_text("molecule_id\n001\n002\n")
    incumbent = tmp_path / "incumbent.csv"
    incumbent.write_text("molecule_id,smiles\n001,CC\n002,CC\n003,CC\n")
    treatment = tmp_path / "treatment.csv"
    treatment.write_text("molecule_id,smiles\n001, CO ; ; CC \n003,CC\n")
    out = tmp_path / "report"
    monkeypatch.setattr(
        "sys.argv",
        [
            "rehearsal_score",
            f"incumbent={incumbent}",
            f"treatment={treatment}",
            "--out", str(out),
            "--roster", str(roster),
            "--truths", str(truths),
            "--workers", "1",
        ],
    )

    main()

    report = json.loads((out / "summary.json").read_text())
    assert report["n_queries"] == 2
    assert report["mrr"] == {"incumbent": 1.0, "treatment": 0.25}
    assert report["pairs"]["incumbent->treatment"]["ci95"] == [-1.0, -0.5]
    assert report["input_digests"]["roster"]["bytes"] == roster.stat().st_size
    assert pl.read_parquet(out / "per_molecule.parquet")["molecule_id"].to_list() == ["001", "002"]
