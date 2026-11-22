---
date: 2026-11-21
line: omni-full
arm: why-omni-is-weak-on-np-chemistry-or-acquisition
status: legacy
result: pre-registration only: within-pub instrument/CE split, e180 at np's acquisition, NN coverage to decide NP chemistry vs acquisition for omni's np weakness; read in ...why-omni-is-weak-on-np-chemistry-or-acquisition-2.md
topics: omni, np-chemistry, instrument-shift
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26420 at b2b89c7b
---
### 2026-11-21 · omni-full: why omni is weak on NP, chemistry or acquisition · pre-registration

Regime: strict HELD_EXCLUDE, bench v3 dev, npspec's population (C1/C2 with the truth on the shortlist), omni_total untrained as in npspec. The lead asked for the within-pub split by instrument and collision energy, which would decide between more NP training chemistry and acquisition modelling.

**Known going in** (spectrum-store metadata and omni's training members, looked at before any RR by them):
- **Correction to the npspec results.** np's query spectra are *not* public-library acquisitions. They are Enveda's: library `enveda-np-examples`, timsTOF, collision energy known for every spectrum, median max CE 50 eV, median 127 peaks (129 on the C2 population; the 127 does not reproduce on any population the red team tried). e180's are the same lab and instrument (`enveda-180`, timsTOF, CE known, median 60 eV, 222 peaks).
- pub's are public libraries: GNPS, Pluskal, RIKEN, MoNA, Spectraverse and MassBank; orbitrap in 457 queries, qtof in 399 (the red team gets 500 / 398 on pub C1+C2 and 421 / 342 on C2, the counts R1 uses; the 457 / 399 population is unidentified). CE is known on about half the spectra, and the median is 30-38 peaks.
- So npspec's "np and pub share public acquisition" was wrong. np shares acquisition with e180 and chemistry with pub (catalogued NP truths).
- Omni's training lists (`data/e2s/kgroups_all/members.parquet`, 262,318 members): 176,199 (67%) are e180-flagged. The flag (`src/casmi/e2s/kgroups.py:577`) means the molecule's spectra come *only* from enveda-180, not that it has Enveda spectra: 2,259 unflagged members also carry enveda-180 spectra.
- This is a natural experiment already. np against e180 holds the lab and instrument fixed and varies the chemistry. Omni reads np C2 .276 against e180 .771 (npspec).

**Reads:**
- R1, within pub. Omni's RR by instrument (orbitrap, qtof), by source library (those with n ≥ 50 queries), by max CE (unknown, ≤ 25, > 25 eV), and by majority adduct ([M+H]+ against the rest).
- R2, np against e180 at matched acquisition. e180 reweighted to np's (CE bin × ion mode) distribution, then jointly with peak count.
- R3, chemistry as training coverage. Each truth's nearest-neighbour Morgan r2/2048 Tanimoto to omni's training members, overall and to e180-flagged members. Read per pool, omni's RR by that similarity within pool, and e180 reweighted to np's distribution of it.

**Predictions:**
- R1: every within-pub split within .10, and no library with n ≥ 50 above .45. Acquisition variety inside pub does not move omni much.
- R2: e180 at np's acquisition stays at or above .70, a gap of at least .40.
- R3:
  - np truths' median NN similarity is at least .15 below e180's.
  - Within e180 and within pub, the top tercile of NN similarity beats the bottom by at least +.15.
  - Reweighting e180 to np's NN distribution closes at least half the np-e180 gap.
- Reading rule:
  - If R1 is flat, R2 holds and R3 closes at least half, the cause is chemistry as training coverage: the lever is NP training chemistry, not acquisition modelling.
  - If R3 closes under a quarter, NP chemistry is hard for omni beyond nearest-neighbour coverage (ring systems, glycosides), or np-examples differs in protocol in a way the metadata does not show.
  - If R1 shows a split of at least .15, public acquisition is a second cause on pub.

**Price.** CPU. About 1,600 truths against 262k fingerprints: about 2-3 GB, a few minutes.

