---
date: 2026-11-20
line: legacy
arm: macro-next-external-confirmation-panel
status: legacy
result: Enveda-180 Zenodo external set frozen as the confirmation panel: 110 unexposed keys on 109 formulas (450 spectra, MDE ~.022-.033); CASMI 2016/2017 spent (97-100% in training libraries); no open panel tests NP transport
topics: dev-panels, eval-protocol, data-sources
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 19382 at b2b89c7b
---
### Macro · Next external confirmation panel (2026-11-20, CPU; the Enveda-180 external set is frozen; no open panel tests NP transport)

The lead asked for an independent panel to confirm a candidate prospectively. H1 was spent on diagnosis. Each candidate was screened with Astra's exposure screener. It excludes c2 prior, c2 and F0 measured identities, and development truth keys and formulas.

| Source | Queries | Unexposed | Catalogue | Instrument and adducts vs 2026 | Licence | Replays unchanged |
|---|---:|---:|---|---|---|---|
| CASMI 2016 cat 2+3 | 208 challenges, 188 keys | 0 | 99% | Q Exactive Plus, stepped HCD; [M+H]+ and [M-H]- | No data licence stated | No: spent |
| CASMI 2017 | 243 challenges, 170 keys | 4 (all in 1–45) | 94% | 46–243 are QTOF MS^E; 1–45 mixed | No data licence stated | No: spent |
| CASMI 2022 (H1) | 156 | 156 | 154 | Q Exactive HF, NCE | CC0 raw | Spent on diagnosis |
| MassBank 2026.11 additions | 156 | 20 C3 | 136 | Mixed; mostly oligomers and research standards | CC BY / CC BY-SA | Physical audit needed |
| MultiMS2, MSnLib, MassSpecGym | 20 / 28 / 9 | small | — | Mixed | Open | Too small |
| **Enveda-180 Zenodo external** | 416 keys | **110** | 107 | **timsTOF, 20/40/60 eV, test adducts** | CC BY 4.0 | Released converter onward |

- **CASMI 2016.** Every key is already in the training libraries: 100% are training-library spectra, and 73–79% are c2 prior keys.
- **CASMI 2017, challenges 46–243.** 97% of keys are in the c2 prior.
- **Enveda-180 external:**
  - **Funnel.** 141 keys have a hidden-test adduct. 24 were dropped because their formula is a development formula, and 7 more because they appear in the `s2_window` decision harness. That leaves 110 keys on 109 formulas, with 450 spectra.
  - **Adducts.** 325 [M+H]+ and 81 [M-H]-; the rest are [M+CH2O2-H]-, [M+Na]+, [M+NH4]+ and [M+Cl]-.
  - **Precision.** The minimum detectable effect is about .022–.033 at 80% power, scaled from Astra's planning SDs.
  - **Recommended.** It is recommended and frozen as identities and peaks only. No model has scored it.
- **Limits of the recommended panel** (independent red-team):
  - **Chemistry.** All keys are Enamine standards with no COCONUT or LOTUS entry. Their nearest training neighbour has median Tanimoto .64, which equals a random enveda-180 training structure (.67). The hidden NP proxy is about .44.
  - **Spectra.** The Zenodo table was filtered at about 1% of base peak. Spectra have a median of 18 peaks, against the hidden test's 230.
  - **Negative exposure.** 79 keys were wrong candidates in decoy, F0 or c2 tables.
  - **Reading.** The panel guards against selection on the 2,750 development keys and gives a paired A-vs-B difference on fresh keys. Its absolute level does not transport, and it does not test NP transfer or C3, which has 3 absent keys.
- **Data gap.** No screened open source offers fresh NP standards on timsTOF.

[Freeze](scripts/macro/panel_enveda_freeze.py) · [Receipt](data/tmp/macro_20261120/panels/enveda_ext_freeze.json) · [CASMI 2016/2017 screen](scripts/macro/panel_casmi1617_screen.py) · [Summary](data/tmp/macro_20261120/panels/casmi1617_summary.json)


