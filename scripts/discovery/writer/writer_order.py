"""External judgment of a fixed archived V5 order where physical responses exist."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import PINS, anchors
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery.writer_complement import REACH, SOURCES
from scripts.discovery.writer_offers import DATA, DEFAULT, ORIGIN, W1, Inputs, WriterOffers

RELEASE = "ee33dceca255c0b30e778f93ca917eb968dcf7a38b7caedd5aedfe4e86d1419f"


def scores(rows):
    """Only order and key matches enter the route comparison."""
    base = pl.col("score")
    writer = pl.col("writer_rank")
    base_rank = base.rank("average", descending=True).over("uid")
    writer_vote = 1.0 / writer
    vote = (1.0 / base_rank).fill_null(0) + writer_vote.fill_null(0)
    no_writer = writer.count().over("uid") == 0
    return rows.with_columns(
        native=writer_vote,
        fused=pl.when(no_writer).then(base).otherwise(vote),
        shared=pl.when(base.is_null()).then(None).when(no_writer).then(base).otherwise(vote),
        first=pl.when(no_writer)
        .then(base)
        .when(writer.is_not_null())
        .then(2.0 + writer_vote)
        .otherwise(1.0 / base_rank),
    )


def rank(rows, panel):
    sizes = rows.group_by("uid", maintain_order=True).len()
    require(sizes["uid"].equals(panel["uid"]), "incomplete ranking")
    require(not rows.select("uid", "mk").is_duplicated().any(), "duplicate proposal")
    n = sizes["len"].to_numpy().astype(np.int64)
    start = np.cumsum(n) - n
    truth = np.repeat(panel["truth_key"].to_numpy(), n) == rows["mk"].to_numpy()

    def grade(name):
        return np.nan_to_num(grouped_rr(start, truth, rows[name].to_numpy()), nan=0.0)

    return {name: grade(name) for name in ("score", "native", "fused", "shared", "first")}


def run():
    index = WriterOffers.load(expected_sha256=RELEASE)
    inputs = Inputs()
    forbidden = np.load(
        inputs.bind(ORIGIN + "roles-fit/forbidden_keys.npy", inputs.roles["outputs"]["forbidden_keys.npy"])
    )
    panel, cells = roster(DATA)
    w1 = (
        pl.read_parquet(inputs.bind(W1), columns=["mol_id", "spectra"])
        .with_row_index("qid")
        .with_columns(pl.col("qid").cast(pl.Int64))
    )
    panel = panel.with_columns(
        pl.col("uid").str.extract(r"^w1:(\d+)(?::c3)?$", 1).cast(pl.Int64).alias("mol_id")
    ).join(w1, on="mol_id", how="left", validate="m:1", maintain_order="left")
    require(
        panel["spectra"].null_count() == 0 and panel["truth_key"].str.len_bytes().eq(14).all(),
        "bad physical owners",
    )
    require(
        np.isin(panel["truth_key"].to_numpy().astype("S14"), forbidden).all(), "owner outside signed embargo"
    )
    candidates = []
    sizes = []
    for uid, specs in panel.select("uid", "spectra").iter_rows():
        choices = index.lookup(specs)[:24]
        candidates.extend((uid, x.metric_key, x.rank) for x in choices)
        sizes.append(len(choices))
    v5 = pl.DataFrame(
        candidates, schema={"uid": pl.String, "mk": pl.String, "writer_rank": pl.UInt16}, orient="row"
    )
    v32 = (
        pl.scan_parquet(checked(DATA / (REACH + "v32_rows.parquet"), PINS["issued_keys"]))
        .filter(pl.col("is_alt_precursor_hyp") == 0)
        .group_by("uid", "mk")
        .agg(pl.col("score").max())
        .collect()
    )
    require(v32["score"].is_finite().all(), "missing v32 scores")
    both = scores(v32.join(v5, on=["uid", "mk"], how="full", coalesce=True, validate="1:1").sort("uid", "mk"))
    rr = rank(both, panel)
    rr.update(anchors(DATA, panel))
    require(np.allclose(rr.pop("score"), rr["v32"], rtol=0, atol=1e-7), "incumbent grade mismatch")
    n = np.array(sizes)
    for key in ("fused", "first", "shared"):
        require(
            np.allclose(rr[key][n == 0], rr["v32"][n == 0], rtol=0, atol=1e-7), "empty fallback changed ranks"
        )
    nonempty = n > 0
    exact = cells["v13_C1C2"] | cells["c3"]
    support = {"exact": exact, **cells}
    for key in ("v13_C1C2", "c3"):
        cells[key + "_with_response"] = cells[key] & nonempty
    result = paired(
        panel["family"].to_numpy(),
        cells,
        rr,
        [
            ("fused", "v32"),
            ("shared", "v32"),
            ("first", "v32"),
            ("fused", "shared"),
            ("fused", "v13_raw_window"),
            ("fused", "v13_oracle"),
        ],
        draws=8192,
    )
    result["responses"] = {
        k: {
            "n": int(m.sum()),
            "responses": int((m & nonempty).sum()),
            "slots": int(n[m].sum()),
            "new_ranked": int((m & (rr["v32"] == 0) & (rr["fused"] > 0)).sum()),
            "lost_ranked": int((m & (rr["v32"] > 0) & (rr["fused"] == 0)).sum()),
        }
        for k, m in support.items()
    }
    wa = pl.read_parquet(
        checked(DATA / (REACH + "edit_reach.parquet"), SOURCES[REACH + "edit_reach.parquet"])
    )
    missed = panel["uid"].is_in(wa.filter(pl.col("w_excl") & ~pl.col("v32_post"))["uid"].implode()).to_numpy()
    result["missed_writer"] = {
        "n": int(missed.sum()),
        "supported": int((nonempty & missed).sum()),
        "sum_rr": {k: float(x[missed].sum()) for k, x in rr.items()},
    }
    result.update(
        allow_promotion=False,
        scope="Historical development only. W1 archive eligibility used the donor identity guard. No unmeasured responses imputed.",
        release=RELEASE,
        script=file_digest(Path(__file__)),
        usage=process(),
    )
    return result


if __name__ == "__main__":
    result = run()
    with (DEFAULT.parent / "writer_order.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    for m in ("exact", "v13_C1", "v13_C2", "c3", "v13_C1C2_with_response", "c3_with_response"):
        print(m, result["responses"].get(m), result["scores"][m], result["contrasts"]["fused - v32"][m])
    print(result["missed_writer"], result["usage"])
