---
date: 2026-11-24
line: iso-rag
arm: open-source-c3
status: completed
result: 24/189 z_np omissions have exact external records; 0 W1/H1 unindexed recoveries; 4 W1 misses have copy-screened additional references
topics: data-sources, library-matching, metric-key, c3-absent-truth, retrieval-recall
scratch: data/tmp/iso_rag_20261124/open-source-c3
---

## Exact reach from additional allowed source records

The earlier [GNPS extension](2026-11-20_legacy_gnps-ext-gnps-libraries-as-a-library-extension-not-adopted.md)
found zero first references for the W1 truths. The
[HMDB experimental audit](2026-11-19_legacy_hmdb-experimental-ms-ms-as-a-library-extension-redundant.md)
found one new reference owner after provenance and copy checks.
The `data/tmp/data_survey_20261108/db_report.json` curated audit
counted 1,168 unique standard connectivity keys outside the DB,
without the current three-panel exact joins.

Compare the declared structure releases against the frozen
`data/db/structures.parquet` and physical acquisition sources
against `data/corpus/spectra.parquet`. Read COCONUT October and
November, LOTUS v11, ChEBI, LIPID MAPS, NPAtlas, HMDB,
MassSpecGym v1 and v1.5, and the explicitly allowed public
GNPS-NIST14-MATCHES. Include the local PubChem catalogue layer,
Enveda-180 and labelled competition source where available.
Exclude every other NIST/private or unsupported acquisition lineage.

Distinguish exact truths that are absent from the baseline structure
DB, truths missing from the frozen nomination slate, and scored
rank misses. Use the full metric's tautomer-corrected identity to
attribute panel recoveries. Count global catalogue coverage using
the DB's standard identifier projection and label that scope
explicitly. A measurement provenance match and physical-copy check
are required for an independent new exact-reference claim.
Predict less than 1% committed new reach for each panel. Exact
catalogue matches of already indexed candidates measure corroboration.
The audit does not train on the measured target identities.

### Source acquisition and normalization budget

Download only missing official public exports needed for the
comparison. The current November COCONUT CSV lite is 191 MB and
the official MassSpecGym v1 TSV is 262 MB. The live LIPID MAPS
structure TSV and open standards spectra require at most another
50 MB combined under the fetch limits. Compare ChEBI staging to
the official November release headers first. Transport cost
is bounded disk I/O, with zero GPU.

Use existing parsed ChEBI, NPAtlas, LIPID MAPS and HMDB
tables and project the COCONUT/LOTUS releases without holding
whole inflated files. Forecast .008–.035 CPU-h, minimum .006
for reading the requested columns and hashes, 0.8 GiB anon,
3 GiB inclusive, two CPUs and 130 s. Sign source release
identities and each normalized ledger.

### Native panels and release additions

Verify the signed W1 union, H1 and 204-query z_np inputs before
the source join. Lift exact candidate aliases for the archived z_np
generation scope. Estimate 18–35 CPU-s, minimum 1.5 CPU-s for the
projected inputs and 4 CPU-s for cached aliases, two CPUs, .8 GiB
anon, 2.5 GiB inclusive and 65 s, zero VRAM. Include H1 as a
library-free diagnostic until the structure DB class is verified.

COCONUT November arrived as one CSV with 576.9 MB uncompressed.
The newly fetched LIPID MAPS CC0 structure export has 50,850
records and 25 distinct previously unbound drawings. Reuse cached
keys for older drawings. The structure job also hashes the frozen
2.64 GB DB to bind the PubChem catalogue layer. Its resource
forecast and cap stay as declared above.

### Spectral qualification and copy checks

Project both official MSG releases, the allowed GNPS export, the
LIPID MAPS experimental standards, Enveda-180 and labelled competition
train data. MSG release identities are eligible for structure coverage.
Per-record upstream acquisition lineage is unresolved and its peak
payload is not used for an independent reference claim. Reuse the
registered Enveda release scope. Compare admitted physical spectra
to corpus acquisition IDs and equal-count mirrors across labels.
The floor is .012 CPU-h for projected data and sparse copy matching.
Forecast .02–.07 CPU-h, four CPUs, 5 GiB inclusive, up to 3.6 GiB
anon, and 330 s at zero VRAM. Treat a measured negative exact-copy
flag as novel under that rule, with processed-copy and held-reference
independence decided separately if there are potential benchmark hits.

Trace the HMDB ZIP to admitted MassBank/MoNA originals and measured
HMDB experiments. The floor is one pass over 65,030 XML records,
2.6 GiB of MoNA ZIP and a MassBank projection. Forecast .05–.12
CPU-h, minimum .035, four CPUs, 2.2–3.6 GiB anon, 5 GiB inclusive
and 420 s, zero VRAM. Run after the fast pass completes.

## Initial verified source and panel sizes

Record 25447 took 13.61 CPU-s, .97 GiB anon and 2.85 GiB inclusive.
November COCONUT shares 466,263 admissible standard connectivity
keys with October, adds zero and removes one. The current LIPID MAPS
release shares 39,792 admissible standard keys with the staged copy
and adds 17.

Job 25448 binds 1,504 query rows. W1 includes 1,146 masked C3
queries, with 535 omissions and 23 additional finite outside-25
ranks under the four-reader evaluation. H1 is the 154 catalogue-selected
standard roster, with nine omissions and 19 finite outside-25 ranks.
The latest z_np cumulative round-two slate reaches 15 of 204 truths.
Its scored round-one predecessor reaches 14, of which 11 receive
expected top-25 credit. Store the two z_np scopes separately.
Panel loading used 2.02 CPU-s, .66 GiB anon and 2.38 GiB inclusive.

### Retry and exact-key join declaration

Job 25451 stopped on the LIPID MAPS JSON decoder. Ancillary
fields vary in type. Read only the seven required fields under
explicit record and peak types. The complete 15 MB input resolves
1,991 unique accessions and 165,681 peaks with that decoder.
Repeat the original spectral arm with the same resource bound.
The HMDB trace is a separate source receipt.

Stream a standard-key projection of the 91,048,415-row DB
and match eligible source IDs. Then resolve exact panel keys
against the existing native skeleton index, with an exceptional
row check on the 226,692 DB entries omitted by that index.
Use heavy composition and skeleton screening before any missing
metric-key computation. The analytical floor is the projected DB,
the 693 MiB sequential skeleton array and cached key lookups.
Estimate .04–.24 CPU-h, minimum .022, .9–3.8 GiB anon, four
CPUs, 6 GiB inclusive, 360 s and zero VRAM. Emit separate
latest nomination, original ranked slate, and row-level source
witness receipts. A unique union uses one query per cohort and
corrected key presence across releases.

## Measured spectrum and source coverage

| Source | Release rows | Usable high-resolution rows in audit scope | Without an equal-count corpus mirror |
| --- | ---: | ---: | ---: |
| Public GNPS-NIST14-MATCHES | 5,763 | 2,858 | 57 |
| LIPID MAPS experimental standards | 1,991 | 784 | 599 |
| Open Enveda-180 | 1,175,202 | 14,109 | 14,032 |
| HMDB experimental | 65,030 | 20,263 | 6,040 |
| Competition train | 2,539,608 | 2,082,231 | 0 |

The Enveda physical screen covers the 14,510 rows whose standard
key is absent from the competition Enveda collection. The
competition source has 2,184,776 records retained by the cleaned
corpus. The HMDB origin check admitted 22,575 before physical
usability checks. This comparison measures the cleaned corpus,
whereas the earlier 243-spectrum HMDB result compared to the
already extended reference library. The equal-count screen leaves
processed mirrors for the targeted witness read.

MassSpecGym v1 and v1.5 share all 231,104 accessions and all
standard keys, formulas and adducts on those accessions. SMILES
changed on 221,859 records and precursor m/z on 94. The released
table has 28,929 standard keys. The original authors list mixed
upstream acquisitions including vendor collections separately
refused by the project's GNPS audit. Their use of NIST20 was a
filtering comparison. Without traceable row-level source labels,
these releases contribute identity metadata only in this read.
[Official releases](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/main/README.md) · [Collection and filtering](https://papers.nips.cc/paper_files/paper/2024/file/c6c31413d5c53b7d1c343c1498734b0f-Supplemental-Datasets_and_Benchmarks_Track.pdf)

Job 25468 used 19.26 CPU-s, 1.59 GiB anon and 4.75 GiB inclusive.
Job 25460 used 92.70 CPU-s, with up to 2.9 GiB anon reported by
mlq and 4.75 GiB inclusive. Scope's sampled HMDB anon peak was
2.05 GiB. Both source ledgers are signed.

The licence and version references are the official
[COCONUT download](https://coconut.naturalproducts.net/download),
[LOTUS v11 deposit](https://zenodo.org/records/19360665),
[ChEBI Release 257 files](https://ftp.ebi.ac.uk/pub/databases/chebi/flat_files/),
[NPAtlas downloads](https://www.npatlas.org/download),
[HMDB archive index](https://www.hmdb.ca/downloads),
[LIPID MAPS structure release](https://lipidmaps.org/index.php/databases/lmsd/download),
[LIPID MAPS standard spectra](https://lipidmaps.org/index.php/databases/standardspectraDB/download),
and the [specific GNPS public collection](https://gnps.ucsd.edu/ProteoSAFe/gnpslibrary.jsp?library=GNPS-NIST14-MATCHES).

### Bounded catalogue scan retry

Stopped job 25469 after the whole-table projected scan held about
5.72 GiB anon and triggered sustained cgroup full-memory pressure
near the 6 GiB cap. Replace the lazy scans with explicit Arrow
parquet batches of at most 262,144 projected rows. Keep only the
matched raw standard keys and omitted index ordinals. The population
and key rule remain the same. Reuse four CPUs, 6 GiB inclusive,
360 s and zero VRAM. Forecast .05–.24 CPU-h and at most 3.8 GiB
anon. Record actual stage boundaries and peaks.

## First exact read and formula-screen falsifier

Job 25477 completed in 303.02 CPU-s with 4.06 GiB anon and 5.71 GiB
inclusive. It measured 22 DB-absent W1 C3 truths, zero DB-absent
H1 truths and 204 DB-absent z_np truths. The union of just the
eight requested external sources reached 24 of 189 latest z_np
omissions: 21 MSG identities, two COCONUT entities and one ChEBI
entry. Both COCONUT entities are already in October. The Enveda
public release adds three more z_np omissions whose labels
already exist in the competition corpus. Competition train is
the source of the benchmark labels and cannot count as external
recovery. Neither W1 nor H1 gained an unindexed truth from the
eight-source union. The W1 shelf has nine previously ranked
misses with a usable additional acquisition under the corpus
equal-count rule, eight from HMDB and one from LIPID MAPS.

Repeat the exact joins without relying on supplied molecular
formula on any unresolved drawing. Apply the shared heavy
skeleton cache to the actual SMILES and compute `metric_key`
only at matching skeletons. Verify a common packed corpus store
for both spectral ledgers. Reuse the signed standard-key
projection and previous positive catalogue hits; recheck the raw
DB rows omitted from the native index. Issue the catalogue-only,
eight-source, public-external and baseline-inclusive unions as
separate explicit rows. Expect the three certified catalogue
hits to persist. The corrected search may recover additional
hits from mismatched source annotations.

Compute floor one 2.64 GB DB stream for the omitted ordinals,
one projected source pass and cached drawing lookups. Forecast
.06–.22 CPU-h, minimum .028, up to 4.5 GiB anon, four CPUs,
6 GiB inclusive, 420 s and zero VRAM.

### Corrected drawing loss inside a known connectivity group

The three catalogue witnesses have the exact held formulas.
ChEBI `CHEBI:94744` lacks an indexed row under its standard
connectivity key. The COCONUT entities `CNP0556096` and
`CNP0557645` both already share standard keys with native
representative rows. The stored drawings have the same heavy
skeletons as the source drawings but different competition
metric keys. Both rows carry PubChem and COCONUT flags.
The DB builder keeps the PubChem drawing first per standard
key. The two recoveries come from preserving an alternative
drawing present in both COCONUT exports.

### Targeted W1 reference copy qualification

Replay the 67 candidate acquisitions for the nine W1 ranking
misses against the current serving library and the held native
acquisitions. This is 66 HMDB records and one LIPID MAPS standard,
accession 1167. Compare the signed raw source bytes to the
earlier receipt. Measure equal-count mirrors and registered
same-polarity contained copies across labels. Keep acquisitions
below the eight-peak containment floor explicitly unresolved
after the exact mirror screen. Predict fewer than five W1
queries gain an independent additional acquisition. An additional
reference for an existing DB truth is a spectral evidence
opportunity, without a rank measurement.

An indexed precursor screen gives at most 707,413 windows
against 126,618 served rows and about 251 MiB of projected
peak arrays. Replay source traces and bind 3.64 GB approved
inputs and 3.3 GB serving peak arrays. Compute floor .004 CPU-h,
forecast .012–.025 CPU-h and .85 GiB anon, two CPUs, 5 GiB
inclusive, 130 s and zero VRAM.

## Formula-independent result

Job 25489 verified the same 32,015 exact source witness rows and
the same 1,278 distinct indexed panel truth keys without using
source formula metadata. The signed final receipt separates the
source unions. All output digests were verified. Compute cost
was 968.52 CPU-s (.269 CPU-h), 4.20 GiB anon and 5.70 GiB
inclusive. The exact skeleton pass over large omitted DB
drawings drove CPU cost above the bound.

| Cohort | Frozen queries | Exact latest omissions | In frozen DB among omissions | DB-absent omissions in requested external sources |
| --- | ---: | ---: | ---: | ---: |
| W1 masked C3 | 1,146 | 535 | 515 | 0 |
| H1 catalogue-selected standards | 154 | 9 | 9 | 0 |
| z_np guarded novel NP | 204 | 189 | 0 | 24 |

The 24 z_np hits are distinct across groups: 21 MSG accession
identities, two COCONUT alternative drawings and one ChEBI entry.
Their measurable gain here is potential exact candidate reach.
Independent spectral support and model rank credit were not
measured for these structure witnesses. The public Enveda
metadata re-lists competition-corpus targets, so it is a
separate union and never counted in the requested eight-source
headline. No audited source supplies a first high-resolution
corpus reference to a matched benchmark truth.

## Targeted W1 reference result

Job 25491 resolved the 67 acquisitions against 6,759 held W1
scans and the current serving library. The screen found 52
source records linked to served acquisitions, including two
copies of the query's own held scans. All 214 direct links to
serving came from unequal-peak containment, beyond the earlier
equal-count corpus screen. Two records had fewer than eight
peaks and remain inconclusive.

Thirteen records form nine additional acquisition groups
across four W1 ranking misses under the registered thresholds.
HMDB covers qids 270, 584 and 1477. LIPID MAPS standard 1167
covers qid 714. These are reference acquisition opportunities
for already-indexed structures. MRR impact and copies outside
the registered screen remain unmeasured.

The indexed read evaluated 699,637 precursor windows with
22.0 million projected fragments. It used 10.28 CPU-s,
0.84 GiB peak anon and 4.75 GiB including page cache.
The receipt is
`data/tmp/iso_rag_20261124/open-source-c3-refcheck/manifest.json`.
