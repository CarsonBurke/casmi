---
date: 2026-10-16
line: legacy
arm: real-source-witnesses-and-the-seven-miss-decision
status: legacy
result: no finding recorded: source-witness audit of 80 target pairs (46 with true row witnesses) and seven-miss diagnosis (misses not uniform; q18 incomplete samples); generation E16 -> union17 unchanged
topics: generation, data-sources
moved_from: ABLATIONS.md line 5526 at b2b89c7b
---
### 2026-10-16 — Real source witnesses and the seven-miss decision

Main4299b39 fixes the generation audit's valid-versus-retained distinction: products include all
valid metric identities, while only positive `union_rank` within the declared limit is retained.
Classification, counts and nearest-retained similarity now use that boundary. Ten tests pass.
The actual72 products have no excluded rows, so the source-bound replay leaves E16→union17 unchanged.

Main02963ab adds a strictly bounded allowed-source witness reader. Actual five-row-group streaming
reads63,520,002 compressed bytes across four columns, retaining physical row IDs, raw spellings,
Boolean flags, footer and selected-chunk hashes. Among80 target pairs,46 have true allowed-source
row witnesses: four direct canonical spellings and42 original spellings. A separate tiny CPU audit
reproduces all42 canonical strings/formulas/graphs under the pinned canonicalizer. Direct canonical
database flags are not inferred for those42. Thirty-four pairs remain unresolved; all remain
nontrainable. Eleven fixtures and independent artifact review pass. Original caches are untouched.

The seven-miss/four-success diagnosis joins55 acquisition metadata rows using7,475,799 compressed
bytes of selected raw-metadata chunks, checks96 selected retrieval mask bits, and rehashes305 small
consumed files. The misses are not uniform: q18 has49/55/63 incomplete U/A/F samples and only4/3/2
valid samples; q9 gains61→110 valid samples with A but still misses truth. All five NP misses and
both NP successes share timsTOF/eV/library labels. F retains measured input. C3 truth exclusion is
intentional; actual bank alias membership remains unknown. No full bank/mask/source scan is implied.

Main4e8aedd adds receipt-bound active-token tie-rank intervals, best-token gaps and legal-token
counts from existing scoring logits, with no extra neural pass. The next proposed measurement is
the already frozen1,818-score/87,180-active-token U/A/F common/empty panel. Its falsifiable primary
forecast and conditional100-score best/worst-relative follow-up are in
`docs/history/missing-truth-next-test-2026-10-16.md`. An impossible earlier rank>32 forecast is
preserved and explicitly corrected: four of seven cases never have more than32 legal next tokens.
No local rank threshold certifies global search failure or molecular identity probability.

Independent implementation/provenance and scientific adversarial reviews approved the corrected
candidate. A committed-source archive of02963ab passes117 tests with two local-packet skips; both
actual packet tests pass separately using the archived consumer. Ruff passes; all60 inventoried
unrelated files retain their hashes. No models, jobs, hold releases or scheduler changes occurred.
Exact bindings: `docs/history/scientific-investigation-2026-10-16.json`.

