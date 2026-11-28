import polars as pl
import pytest

from casmi import receipt
from scripts.frag_physics.roster import Inputs
from scripts.specworld import score_clean_writer_incumbent as scorer
from scripts.specworld.evaluate_clean_writer import DECODE_FORMAT, ISSUE_FORMAT, OFFER_SCHEMA
from scripts.specworld.score_clean_writer_incumbent import issued_prefix


def test_issued_prefix_preserves_rank_and_drawing():
    roster = pl.DataFrame({"qid": [9, 4, 3], "offered": [17, 1, 0]})
    offers = pl.DataFrame(
        [(9, "A" * 13 + chr(64 + rank), "CC", "C2H6", 1.0, rank, rank, 17)
         for rank in range(17, 0, -1)] + [(4, "A" * 14, "CO", "CH4O", 0.9, 1, 0, 1)],
        schema=OFFER_SCHEMA, orient="row",
    )
    rows = issued_prefix(offers, roster)
    assert rows.height == 17
    assert rows.select("qid", "smiles", "formula", "source_rank").row(0) == (4, "CO", "CH4O", 1)
    assert rows.filter(pl.col("qid") == 9)["source_rank"].to_list() == list(range(1, 17))
    with pytest.raises(ValueError, match="signed K16 offer prefix"):
        issued_prefix(offers.filter((pl.col("qid") != 9) | (pl.col("source_rank") != 7)), roster)
    with pytest.raises(ValueError, match="signed K16 offer prefix"):
        issued_prefix(offers.with_columns(pl.lit("A" * 14).alias("metric_key")), roster)


@pytest.mark.parametrize("panel,qid", [("h1-k128", 133), ("np500-k128", 1595)])
def test_reads_selected_panel_with_original_owner_and_issue_receipts(tmp_path, monkeypatch, panel, qid):
    issue = tmp_path / "outer-issue"
    decode = tmp_path / "outer-decode"
    for folder in (issue, decode):
        (folder / panel).mkdir(parents=True)

    owners = pl.DataFrame({"qid": [qid], "bag_id": [6]})
    offers = pl.DataFrame(
        [(qid, "A" * 14, "CO", "CH4O", -0.9, 1, 327, 1)], schema=OFFER_SCHEMA, orient="row",
    )

    def outputs(folder, frames):
        manifest = {}
        for name, frame in frames.items():
            path = folder / panel / f"{name}.parquet"
            frame.write_parquet(path)
            manifest[str(path.relative_to(folder))] = receipt.file_digest(path)
        return manifest

    bound = {"fit": "fit-test-digest", "checkpoint": "checkpoint-test-digest"}
    receipt.write(decode / "decode.json", {
        **bound,
        "format": DECODE_FORMAT,
        "outputs": outputs(decode, {
            "queries": owners,
            "donors": owners.select("qid").with_columns(donor_owner=pl.lit([[0, -1]]).first()),
            "prompts": owners.select("qid").with_columns(route=pl.lit(1), formula=pl.lit("CH4O")),
        }),
    })
    receipt.write(issue / "issue.json", {
        **bound,
        "format": ISSUE_FORMAT,
        "decode": receipt.file_digest(decode / "decode.json"),
        "outputs": outputs(issue, {"offers": offers, "queries": owners.with_columns(offered=pl.lit(1))}),
    })
    monkeypatch.setitem(scorer.PANEL_SIZE, panel, 1)
    monkeypatch.setattr(scorer, "ISSUE_SHA", receipt.file_digest(issue / "issue.json")["sha256"])

    _, _, actual_offers, actual_owners, _ = scorer._issued_inputs(tmp_path, Inputs(), panel)
    assert actual_offers.equals(offers)
    assert actual_owners.equals(owners)
