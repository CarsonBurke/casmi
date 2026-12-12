# Open reference supply for v13, 2026-12-12

**Keep the shipped reference channel.** The new source with the strongest evidence of independent measurements was MultiMS2. All 20 sampled CID hits among 99 natural-product examples already ranked first. A second catalogue mostly reproduced prior membership. Neither study measures private test access. Counts below use [the exposed historical archive](../experiments/2026-12-11_discovery_historical-exposure.md), with all 238 simulated omissions held out of the interpretation. [Reproducible checks and hashes](../experiments/2026-12-12_discovery_reference-supply.md) cover every new comparison.

## Independent QTOF and timsTOF evidence

[MultiMS2](https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giag069/8705428) is a useful acquisition bridge. The lab measured pooled standards from NEXUS, MSMLS and Selleck by direct injection on a ZenoTOF with CID and EAD. The instrument manufacturer supplied the hardware. The lab released its [own data under CC0](https://github.com/zamboni-lab/MultiMS2/blob/9219d19d8ef370a1ef0eadf0594b7dfe5e2bf83a/data/LICENSE). The published 43,728 spectra cover 2,899 compounds. Fixed metadata windows yielded 6,691 complete records, 2,311 connectivity prefixes, 818 already represented on QTOF, 58 on timsTOF and 2,200 on Orbitrap in raw Open v2. Instruments overlap. Among 2,132 CID prefixes, 82 were absent from raw library labels, 62 of those already in COCONUT or LOTUS.

| Sampled CID contact | Members | Truth matched | Already first | Decoy contact only | Perfect direct gain |
|---|---:|---:|---:|---:|---:|
| Natural-product examples | 99 | 20 | 20 | 12 | .00000 |
| Public NP-selected | 349 | 16 | 11 | 28 | .01096 |
| Enveda-180 | 159 | 0 | 0 | 32 | .00000 |
| Total | 607 | 36 | 31 | 72 | .00630 |

Only six of the 36 already had eligible references in [41151](../experiments/2026-12-12_discovery_reference-veto.md). That is why comparing to the entire raw library understates potential reach. Even so, all remaining recoverable credit comes from five public-source examples. Direct injection, pooled standards and energy differences require physical checks before scoring. [41096](../experiments/2026-12-12_discovery_reference-v13.md) found only 14/97 high-similarity historical leaders correct. No spectra were imported in this audit.

For future instrument transfer, [Enveda TIMS-Bench](https://zenodo.org/records/20816379) lists a plant spike-in experiment, with [separate plant notebooks](https://github.com/enveda/tims-bench/tree/39288003007b1241b4eae85e36ab8db16477532a). The single CC BY 4.0 archive also contains an SRM panel and combined reference resources. Plant-only standard provenance and independence remain unverified. No archive contents requested. Exclude this source unless the plant measurements can be established independently with open labels and unambiguous rights.

## Catalogue variants and botanical support

[THEOBROMA v1.36](https://doi.org/10.1093/nar/gkag1083) has 1,132,805 full identifiers but 486,032 connectivity groups. Preserve upstream rights per attester under its [source manifest](https://zenodo.org/records/22816330). In the first 50,000 records, 4,612 plant-labelled, sole-COCONUT prefixes at 100–800 Da were outside both local stores. Of these, 369 already occur in the unfiltered local COCONUT source. The remaining 4,243 had no curated organism or DOI. The [loader](https://github.com/ThorKlm/theobroma/blob/a0045732271b0c8baf7f4c2797cca2a2756c55d5/merge_with_coconut.py) reads a prepared SDF and defaults missing kingdom to plant. Attribution alone cannot establish botanical origin.

Across ten additional row groups retain only [COCONUT](https://zenodo.org/records/13692394), [LOTUS](https://zenodo.org/records/19360665) and [NPAtlas](https://zenodo.org/records/13756408) with documented tiers. Of 257,280 prefixes, 233 match unmasked truths. Two extra raw matches beyond local catalogue flags already had NP status in the ledger. Boosting exclusive contacts changed no credits. Existing local membership gained .00447 on 607, external .00202, all from the 349 public controls selected on NP membership. The 99 natural-product examples and 159 Enveda owners were unchanged. A direct public flag on masked candidates can silently reverse an evaluation exclusion.

## Sources screened out

- [HMDB](../experiments/2026-11-19_legacy_hmdb-experimental-ms-ms-as-a-library-extension-redundant.md) previously added one new first reference. [GNPS](../experiments/2026-11-20_legacy_gnps-ext-gnps-libraries-as-a-library-extension-not-adopted.md) added none on its evaluation. [Open v2](../experiments/2026-12-02_analogs_reflib-open-v2.md) already folds in audited extensions. The [GNPS2 export index](https://external.gnps2.org/gnpslibrary) yielded no new specialist MGF family beyond the staged names and the already checked lipid resource. [MassBank](../experiments/2026-11-20_legacy_macro-next-external-confirmation-panel.md) had limited fresh controls. [PhenolicsDB](https://zenodo.org/records/8409039), LEAFBot and [other controlled botanical standards](../experiments/2026-12-12_discovery_botanical-release.md) have already been screened.
- [WUR](https://zenodo.org/records/20552933) and [BMDMS-NP](https://zenodo.org/records/8295963) lack freely downloadable original files there. [Open Mass Spectrometry reference library](https://zenodo.org/records/21257250) aggregates GNPS, MoNA, MassBank and MS-DIAL without the row provenance needed here. Reject aggregates without verified rights and any NIST-derived or closed vendor library.
