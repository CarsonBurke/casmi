---
date: 2026-11-25
line: c3-iterate
arm: open-catalogue
status: completed
result: "At 10 ppm, admitted sources add 20 z_np and 2 z_other exact keys over native+variants, all MassSpecGym. Native formula availability 189/204 and 495/534. Omitted primary rows add zero z_other keys or formulas."
topics: data-sources, formula-adduct, c3-absent-truth, retrieval-recall
code: scripts/editsearch/c3_open_catalogue_audit.py
scratch: data/tmp/c3_open_catalogue_20261125
---

## 2026-11-25 · Admitted source coverage after native lookup

The [earlier source census](2026-11-24_iso-rag_open-source-c3.md) and [blind MassSpecGym run](2026-11-25_foundations_msg-structure-audit.md) establish recent exact z_np additions. Reuse the signed releases of MassSpecGym, NPAtlas, HMDB, ChEBI, LIPID MAPS, admitted GNPS, COCONUT and LOTUS across 204 z_np, 534 z_other and 470 masked W1 C3. The W1 cohort is a simulated catalogue omission from previously attainable structures. Use current native index and drawing variant membership as the reference, distinguish a missing key from a missing usable drawing and report against the archived guarded clean-z founder pool separately.

Use source drawings and neutral formulas only. Use the declared open GNPS allowlist. No NIST, originating NIST reference peaks, closed vendor collection, learned embeddings or weights enter the audit. Freeze exact source/formula candidate windows before outcome joins. Report intrinsic source membership, exact-key and correct-formula coverage under the recorded 10 ppm mass input, fresh structures over the index, and distinct candidate load. Compare formula recall and fixed rank caps. Where a prior full raw catalogue search has a signed adjudication, carry its scope independently of the current native lookup. Predict that MassSpecGym supplies most additional z_np exact keys, that z_other has a smaller fractional increase, and that few W1 keys are added over the original reachable source. Predict that the all-source formula increase under a single nearest formula stays below 10 percentage points in both clean-z cells.

Reuse previous normalized source rows, signed candidate and truth rosters and native indexes. The floor is one 111 MiB normalized structure scan and key/formula window lookups, approximately 12 CPU-s and .65 GiB of active rows/indexes. Forecast .02–.15 CPU-h and 2–4 GiB peak anonymous memory through cpujob with four CPUs and 6 GiB. Reuse previous signed adjudications to avoid a full 91-million-row raw-table screen. GPU busy and VRAM are zero.

## 2026-11-25 · Fill missing formula labels from source drawings

Job 26122 stopped before candidate windows or outcome joins. The signed metadata lacks formula labels for 1,077 GNPS, 780 LIPID MAPS standards and 2,214 screened HMDB experimental drawings. Across releases these are 4,064 distinct SMILES. Apply the existing corpus descriptor and competition key caches once to each missing drawing. Retain the same source eligibility and keep candidate windows sealed before joining labels. Expect all three source rows to reappear in the coverage table.

Forecast an additional 6–18 CPU-s with a minimum of about 2 CPU-s for the projected cache reads and key checks. The 4,064 rows and temporary cache lookups fit within the original four-CPU and 6 GiB memory declaration. Zero VRAM.

Job 26124 loaded 3,137,802 source and variant drawing rows across the 1,208 bags, then stopped before writing the formula tape. The native and external window tables have the same fields in different orders. Project both into the same order before concatenation and retain the original prediction and scope. Use the existing cache entries on retry. Peak anonymous memory was 3.5 GiB. Keep the four-CPU and 6 GiB admission.

### 2026-11-25 · Indexed and open structure results

CPU 26125 projected 3,137,802 admitted source/drawing rows. It sealed 276,455 measured formula rows before joining exact truth. The table reports a source's exact key with the correct formula inside the measured 10 ppm window, then true formula anywhere in that source window. Fractions retain all signed bags. Source rows overlap.

| Source | z_np exact / formula (204) | z_other exact / formula (534) | Masked W1 C3 exact / formula (470) |
| --- | ---: | ---: | ---: |
| MassSpecGym v1 + v1.5 | 20 / 85 | 2 / 179 | 88 / 257 |
| NPAtlas | 0 / 89 | 0 / 81 | 11 / 87 |
| HMDB structure + screened experimental metadata | 0 / 66 | 1 / 93 | 20 / 133 |
| ChEBI | 1 / 118 | 1 / 227 | 54 / 272 |
| LIPID MAPS structures + standards metadata | 0 / 42 | 0 / 2 | 2 / 18 |
| Admitted public GNPS match labels | 0 / 4 | 0 / 5 | 1 / 12 |
| COCONUT October + November 2026 | 2 / 147 | 0 / 283 | 127 / 325 |
| LOTUS v11 | 0 / 117 | 0 / 98 | 33 / 147 |
| Open source union | 23 / 156 | 3 / 320 | 127 / 359 |
| Native isomer index | 0 / 189 | 0 / 495 | 462 / 462 |
| Native isomer index + signed drawing variants | 3 / 189 | 1 / 495 | 462 / 462 |
| Native + signed variants + open sources | 23 / 189 | 3 / 495 | 462 / 462 |

The open union has 24 z_np exact keys before the mass check, including 21 from MassSpecGym. The remaining MSG hit is 11.69 ppm. At 10 ppm the union adds 20 z_np exact keys over the live index and variants, and two z_other exact keys. Both incremental sets are supplied by MassSpecGym. The earlier signed raw-table adjudication found no z_np exact keys among 204 truths. The live drawing variant companion supplies three of those keys through COCONUT and ChEBI. Using the matched earlier z_np variant-augmented nomination baseline, these increments reproduce 18→38/204. The earlier 2.11 mean counts metric-key nominations from its v1 lane. This broader v1/v1.5 union averages 4.76 distinct admitted drawings per z_np query before exact-key collapse. z_other has no matched archived nomination baseline in this read. The 470 W1 C3 bags were historical pool misses selected for exact same-formula catalogue presence. All 470 exist in the primary raw table and unmasked live index, and 462 satisfy the measured 10 ppm predicate. The external sources add zero over the unmasked index in this selected stratum. This is a structure-only census and includes one query quarantined from strict-copy generation.

The full native menu at 10 ppm includes the right formula in 189/204 z_np and 495/534 z_other. This exceeds the guarded NP menu's 136/204 and 278/534. Nearest mass on the full index chooses only 63 and 133 correctly. Its top five reach 114 and 293, with median menus of 37 and 36, respectively. The eight open sources alone reach 153 and 317 at five. They add zero true 10 ppm formulas over the full native menu. Distributing the same structure-generation budget over spectrally ranked formulas is the unresolved lever. The W1 formula incumbent has 444/470 correct formulas. A blind nearest-mass rerank of the full native 10 ppm window would retain only 90/470.

The signed source inputs cover the local ChEBI release, official NPAtlas v2024_09, HMDB 5.0 structures, the dated LIPID MAPS CC0 structure export and archived structure table, COCONUT October/November 2026, LOTUS v11, and the two main MassSpecGym release tables. Use only structure labels from the screened public depositor GNPS match rows and other approved metadata. The MassSpecGym publisher also lists auxiliary retrieval and pretraining collections. Those separately mixed source sets were outside this census. A supplementary Enveda result identifies 4 z_np, 218 z_other and 329 W1 matches. All were already competition Enveda owners, so they are excluded from independent open-source increments. [MassSpecGym releases](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/main/README.md) · [NPAtlas](https://www.npatlas.org/download) · [HMDB](https://www.hmdb.ca/downloads) · [ChEBI](https://www.ebi.ac.uk/chebi/downloads) · [LIPID MAPS](https://lipidmaps.org/index.php/databases/lmsd/download) · [COCONUT](https://coconut.naturalproducts.net/download) · [LOTUS](https://zenodo.org/records/19360665) · [GNPS collection](https://gnps.ucsd.edu/ProteoSAFe/gnpslibrary.jsp?library=GNPS-NIST14-MATCHES)

The signed run used 87.50 scoped CPU-s and 34 wall s, with 3.93 GiB sampled anonymous peak and 5.71 GiB including page cache. GPU and VRAM were zero. [Source and window receipt](../../data/tmp/c3_open_catalogue_20261125/final/manifest.json)

## 2026-11-25 · Adjudicate the omitted primary DB rows on z_other

The earlier raw catalogue exact audit did not include the 534 z_other queries. Reuse the 26125 receipt and inspect the 226,692 primary DB rows absent from the native row map. Read the existing bounded parquet projection with the stored `mono` column. Seal formula availability under the same measured windows before applying exact key labels. Read the shared skeleton and metric-key caches. Record any exact aliases, their native index rejection reason, and whether stored mass and formula make them reachable. Predict at most two new exact keys beyond the live index and no more than four newly available true formulas. Separately group the already measured public Enveda structure overlaps by their published owner tiers.

The minimum is about 12 CPU-s for the projected primary catalogue and row map. Forecast 35–110 CPU-s and 2–3.5 GiB anonymous memory with the reused caches. Declare four CPUs, 6 GiB and zero VRAM.

### 2026-11-25 · Omitted-row result

CPU 26131 screened all 226,692 primary database rows excluded by the native isomer row map. It found zero exact keys for the 534 z_other bags. Six true formulas occur in the omitted rows and fit their measured 10 ppm windows. The native index already supplies all six. The primary table therefore supplies zero exact z_other keys across the indexed and omitted partitions. The separate live drawing variants supply one. The independent Enveda owner-tier join again gives zero exact structure keys from outside the competition Enveda owner set in all three panels.

The warm shared caches reduced this to 8.79 scoped CPU-s, 11.49 whole-job CPU-s and 11.07 wall s. The peak was 1.04 GiB sampled anonymous and 3.69 GiB including page cache. Future equivalent passes can use two CPUs with a 4.5 GiB cap. [Omitted-row receipt](../../data/tmp/c3_open_catalogue_20261125/raw-omitted/manifest.json)
