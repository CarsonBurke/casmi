# Judge-guided edit search handoff

This is a native .510 pilot. The prospective catalogue-deleted CASMI 2022
adapter is owned by Astra. Do not use the private deletion map with this CLI.

`prepare.json` binds the 64-query subset. `queries.parquet` contains qid,
W1 formula, measured `spectra` and release writer `q_spectra`. Use the
independent judge's signed acquisition protocol and cite the file's SHA in
the response. `judge_wave1.parquet` contains qid, formula, competition
metric_key, exact smiles, SHA256 of literal smiles as `drawing`, `anchor`,
and nullable `issued_sid`. `issued_sid` is the permanent graph row for that
exact stock string, never the c2 q-drawing ID. A null SID requires a physical
drawing read from the exact provided SMILES. No attached truth, c2 scores or
outcomes accompany the request. The declared writer-independent judge
must score all request rows including anchors on the common acquisition
and with no writer output or provenance features.

The score export is Parquet with exactly (qid, drawing, member, score),
higher is better and every member must cover every request row. score is a
finite floating-point value. The judge owner provides a JSON response
receipt with `request_sha256`, `queries_sha256`, `scores_sha256`,
`writer_independent: true`, `checkpoints` mapping member to
{checkpoint SHA256: path}, and `exposure` with the keys `file`, `sha256`.
The latter names an audited Parquet table with (qid, member, checkpoint,
out_of_fit), one row per scored qid/member with the checkpoint's SHA and
true held-out status. Paths resolve relative to the response receipt.
Search verifies the bindings but cannot itself infer training membership
from a checkpoint.

Given the export, `advance --scores ... --provenance ...` selects up to
two wave-one parents per query and applies the same construction cap in
each arm. The control keeps proposal order. The treatment uses the mean
fraction of fixed anchors beaten across members, with ties counted as
half, minus half its standard deviation. A single member exercises only
the independent judge. A final response for `judge_union.parquet` is
consumed by `rank` to produce `verified_rate.parquet` and
`verified_judge.parquet`, each with lineage and anchor-relative score.
Both arms use the same scoring context. If the judge reads across
candidate rows, the union is a matched diagnostic and a deployment run
must score the eligible single-arm shortlist.

Pass verified novel keys to Astra's frozen issuer with the required
physical features and exact unchanged .510 prefix. Search makes no
issuance decision. Judge-routed and control arms must match the request,
caps, exposure contract and issuer. Compare paired net RR and displacement
on the same native queries against their exact release order.
