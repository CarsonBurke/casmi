---
date: 2026-11-22
line: omni-scale
arm: np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from
status: completed
result: np500's far-scaffold misses are its public-library population (47% vs e180-held timsTOF 7%) and track fragmentation regime and size, not NP-likeness; on NP spectra omni's physics ll barely separates the truth from its top rival (W1 np |d_ll| .07-.09) and R decides; ≤3-cut fragments explain truth and rival equally (identifiable-unused .02-.09, falsified low); unexplained intensity is near chance on the precursor lattice at 10 ppm (+.05 W1); the forced-qtof gain runs through R while ll falls, so a likelihood-fitted self-calibration would miss it; follow-up: ll's flatness follows the NP molecule population at matched peak count and floor, in every library (no preprocessing fault), and the heavy ≤ 22 misses are skeletal same-formula isomers (positional .00) that R ranks wrongly with confidence
topics: omni, np-chemistry, forward-model, instrument-shift, dev-panels
parent: 2026-11-22_omni-scale_forced-domain-w1-read-qtof-token-on-np.md
code: none (CPU scripts in scratch)
runs: kin2 (runs/omni/ladder/omni-kin2/ema_2822.pt, fp16) and m1 scores already on disk: the verifier's np500 table (data/tmp/verifier_20261122/np500), the forced-domain W1 tables (mlq 23080, 23206)
scratch: data/tmp/omniscale_20261121/npmiss/{prediction.md, build.py, contrast.py, w1.py, labelfree.py, step1.py, step2.py, *.parquet}
---

## 2026-11-22: np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from (omni-scale)

**Question (lead).** Neon's DIRECTIONS.md §2 ranks two omni directions. Rank 3 targets omni's separable NP errors:
the 31% and 50.5% rank-1 miss rates on np500 at nearest-DB-rival < .4 and .4–.6. Rank 4 is label-free physics
self-calibration on the hidden batch. What do the far-scaffold misses have in common, and which direction has the
better measured headroom for its cost?

**Prior records (`records find`).**
- `2026-11-21_omni-full_identifiability-bound-red-team-corrections-and.md`: oracle NP–synthetic gap .092 against
  omni's .097. NP-like pairs have an unexplained share above .40.
- npchem `hardneg-ft` (np500 bins, kin2 and m1): m1's mined hard negatives were null on ≥ .8.
- `2026-11-22_omni-scale_forced-domain-w1-read-qtof-token-on-np.md`: the all → qtof gain on np is
  calibration-route.

**Data.**
- np500: the verifier's 500 np-series queries, scored by kin2 at fp16. I used DB rows only. The library and CE
  units of each query come from `data/bench/np-series/v1/scans.parquet`, joined by key.
- W1: the native (timstof) and forced-qtof tables. np has 248 queries and e180 has 628.
- Score = ll + r_cell + r_list + prior, exact to 0.0 on both tables. ll is the physics term; r_cell is R's per-cell
  readout term.

### Diagnosis, kin2, np500 DB rows, nearest rival < .6 (n = 248, 95 misses)
- **np500's far bins hold two populations.**
  - Its timsTOF queries are e180-held molecules (55, median NP_Score .18): 7.3% miss.
  - Its public-library NP queries (193): 47% miss. By library, gnps .59, riken .55, spectraverse .45, massbank .42,
    mona .33.
  - So in np500, chemistry and acquisition are confounded. The 31% / 50.5% headline is mostly the public qtof
    population.
- **Within the public far queries, misses track the fragmentation regime and size.**
  - Share of intensity below half the precursor m/z: ≤ .3 misses 64%, against 33% above .5.
  - Heavy atoms: ≤ 22 misses 81%, against 37% above 32.
  - Not NP-likeness: NP_Score bins miss 44 / 48 / 48%.
  - Not CE units: recorded 51%, unknown 45%.
  - Donor similarity (nn_train) has a weak gradient: ≤ .45 misses 53%, > .55 misses 42%.
- **The physics term doesn't separate the truth from the top rival on misses.**
  - |truth − rival| in ll: .18 on misses, .84 on hits.
  - ll alone ranks the truth first on only 30% of misses.
  - r_cell puts the rival ahead on 88%.
- **W1 np (the board population; rank-1 miss .81 over the full shortlist).**
  - The ll margin is flat on hits and misses alike: |d_ll| .07 on hits, .09 on misses.
  - Within-query SD: ll .57 against r_cell 1.26 on np; ll 1.94 against r_cell 1.60 on e180.
  - omni's physics discriminates on e180 spectra and barely on NP spectra. R carries the NP ranking.

### Rank 4 against the one calibration contrast measured (W1, forced qtof minus timstof)
- **Accuracy.** RR@25 np: m1 +.028, kin2 +.016. e180: m1 −.007, kin2 −.027.
- **By channel** (truth's standing, in units of score SD):
  - np: r_cell +.185 (m1) and +.129 (kin2); ll −.082 and −.084.
  - e180: r_cell −.169 and −.263; ll +.050 and +.047.
  - The np gain runs through R, and the physics likelihood moves against it.
- **The label-free batch objective.** M(q) = logsumexp over candidates of ll, minus log n, compared between the two
  calibrations.
  - np: m1 +.025, kin2 −.005; 40% of queries positive. Blind to the gain, or against it.
  - e180: −.86 and −.46; 7% positive. Correct.
  - Orbitrap on np: −2.6, with dRR −.001.
- **Call.** A likelihood-fitted test-time calibration optimises a term that doesn't track np accuracy. Its
  calibration headroom on np is also of the size that serving as qtof already captures (+.02–.03). Not pursued.

### Step 1: are the misses identifiable by ≤ 3-cut fragments? (registered in prediction.md before the read)
The scorer is omni-full's cfrag: ≤ 3-cut fragments, h −2..+2, 10 ppm with a 0.005 Da floor, the top 50 peaks, sqrt
weights 1 / .5 / .25, [M+H]+ and [M−H]− spectra only. It is applied to the truth and to kin2's top-scored rival.

| population | set | n | truth − rival, median (90%) | identifiable-unused (≥ +.10) | truth explained |
|---|---|---|---|---|---|
| np500 public-far | misses | 78 | −.003 [−.010, +.002] | .09 | .14 |
| np500 public-far | hits | 87 | +.042 [+.026, +.059] | .29 | .29 |
| W1 np | misses | 171 | +.000 [−.002, +.000] | .02 | .31 |
| W1 np | hits | 45 | +.000 [+.000, +.001] | .00 | .38 |

- **Calls against the predictions.**
  - np500 misses +.02 [−.03, +.08]: held, near the low edge.
  - np500 hits +.10 [+.05, +.16]: falsified low.
  - W1 misses +.01 [−.04, +.06]: held.
  - W1 hits +.06 [.00, +.12]: held at the edge.
  - The identifiable-unused share, predicted .30 [.18, .45] on np500 and .25 [.12, .40] on W1: falsified low on both.
  - The truth's own explained share, misses minus hits, predicted −.10 [−.18, −.04]: −.15, held.
- **By the registered rule,** omni's emission (failing to use explained peaks) is not the lever. The truth and its
  top rival have the same ≤ 3-cut evidence.

### Step 2: is the unexplained intensity formula-consistent? (golden-path A5 audit, registered before the read)
- **Method.** Of the truth's ≤ 3-cut-unexplained sqrt intensity, what share sits on a precursor subformula, against
  chance?
- **The registered +0.5 Da null was invalid.** It shifts peaks into the mass-defect gap where no formula exists, so
  it reads 0. I replaced it before reading the excess: the null now samples masses uniformly over the lattice's span
  at each peak's nominal mass (20 draws).

| tolerance | population | unexplained | on lattice | chance | excess, median (90%) |
|---|---|---|---|---|---|
| 10 ppm / .005 Da (registered) | np500 public-far misses (78) | .67 | .75 | .74 | −.022 [−.105, +.041] |
| 10 ppm / .005 Da (registered) | W1 np misses (169) | .38 | .87 | .71 | +.052 [+.024, +.096] |
| 3 ppm / .001 Da (exploratory) | np500 public-far misses | .67 | .33 | .20 | +.035 [+.011, +.119] |
| 3 ppm / .001 Da (exploratory) | W1 np misses | .38 | .49 | .19 | +.258 [+.230, +.319] |

- **Calls against the predictions.** W1 .45 [.30, .60] and np500 .35 [.20, .50]: both falsified low at the
  registered tolerance. The registered rule (≤ .30 on both) says stop rank 3 as a forward-basis change.
- **The exploratory 3 ppm read qualifies this.** At timsTOF accuracy, about a quarter of W1 np's unexplained
  intensity is formula-consistent beyond chance. That is about .26 × .38 ≈ 10% of a miss's sqrt intensity: the most
  a structure-conditioned rearrangement channel could add. It would also have to rank same-formula isomers
  differently, and their ≤ 3-cut evidence is already equal. On np500's public qtof spectra the excess stays small
  (+.035).

### Reading
- On the NP spectra that decide the board, omni's physics term barely ranks.
  - The truth's ≤ 3-cut fragments explain its spectrum no better than the top rival's.
  - The rest is mostly not formula-consistent beyond chance. At 3 ppm about 10% of the intensity is, which leaves
    little room for richer fragmentation.
- omni's np ranking, and its calibration sensitivity, live in R.
- Both of Neon's omni directions measure low headroom against their stated mechanisms:
  - Rank 4's likelihood objective doesn't see the one calibration gain we have.
  - Rank 3's forward-basis change has about a tenth of a miss's intensity to work with.
- Not measured here: what R reads that separates NP truths when it does (hits), and whether that is chemistry or
  the acquisition channel. That is the open question for omni on NP.

## 2026-11-22 · lead follow-up (a) and (b): is ll's flatness preprocessing, and are the small misses positional isomers?
Registered in prediction.md before the read; script `npmiss/ab.py`. ll's discrimination is the within-query SD of ll
over DB candidates (rival-free); floor is the median over spectra of min peak / base peak in the pack.

**Before the read.** W1 np's spectra are Enveda timsTOF served as timstof, not public library spectra, so public
preprocessing cannot be the cause of W1 np's flat ll. (a) can test only np500's public population.

### (a) sparsity, floor, library
| population | n | SD(ll) | SD(r_cell) | peaks | floor | ρ(SD(ll), peaks) | ρ(SD(ll), floor) |
|---|---|---|---|---|---|---|---|
| np500 public NP | 425 | .63 | .72 | 70 | .10 | −.30 [−.38, −.22] | −.13 [−.20, −.05] |
| np500 timsTOF (e180-held) | 70 | 1.90 | .57 | 128 | .023 | +.14 [−.08, +.35] | −.26 [−.46, −.05] |
| W1 np (timsTOF) | 248 | .57 | 1.26 | 108 | .043 | −.05 [−.15, +.06] | −.14 [−.24, −.03] |
| W1 e180 (timsTOF) | 628 | 1.94 | 1.60 | 128 | .021 | +.15 [+.08, +.21] | −.30 [−.36, −.24] |

- **Peak count:** predicted +.30 on public, read −.30. Sparse public spectra (peak tercile median 12) have the
  larger SD(ll), .92 against .40 at 128 peaks. Falsified in sign. W1 np's ρ is −.05 against +.25 predicted:
  falsified. Sparsity does not make ll flat.
- **Floor:** public floors are uniformly high (.10, against .02–.04 on timsTOF), and nearly every public query is
  above .02, so the registered high-vs-low floor ratio cannot be read on public. Across populations the floor
  correlates weakly and negatively with SD(ll).
- **Matched cells (W1, peak count × floor):** e180 SD(ll) is 1.2–2.6 and np's is .46–.68 in every cell with n ≥ 8
  on both sides; for example 110–160 peaks at floor .015–.03, e180 2.06 (n 170) against np .68 (n 32). At the same
  spectrum sparsity and floor, ll is flat on NP molecules and discriminating on e180's. The flatness follows the
  molecule population, not the spectrum's processing.
- **Library** (public; SD(ll) and its ratio to the public median, then the ratio at matched peak tercile):
  - gnps (141): .51, .81×, .90× matched
  - mona (119): .59, .93×, 1.12× matched
  - riken (100): .78, 1.23×, .92× matched
  - spectraverse (39): .46, .72×, .84× matched
  - massbank (26): 1.68, 2.66×, 2.08× matched
  - No library is below .5× (rule not met); the band held for all but massbank, which is above it (more
    discriminating). No preprocessing or calibration fault in any source.
- **Candidate pool size** does not explain it: ρ(SD(ll), n_c) is about 0 in every population.
- **Not separable here:** whether ll is flat on NP because it cannot discriminate NP chemistry, or because NP DB pools
  hold candidates that really are spectrally alike. Both are chemistry, not preprocessing.

### (b) heavy ≤ 22, np500 public far (n = 37; 30 misses, the 81% bin)
| set | n | same formula | same formula + Murcko framework | same generic framework | rival Tanimoto | ≤ 3-cut explained, truth / rival |
|---|---|---|---|---|---|---|
| misses | 30 | 1.00 | .00 | .07 | .15 | .30 / .32 |
| hits | 7 | 1.00 | .00 | .14 | .20 | .32 / .31 |

- Same formula: 1.00 on both, against .80 and .75 predicted (the pools are formula-matched at this size).
- Positional isomers: .00, against .35 [.20, .50] predicted, falsified. The rivals are skeletally different isomers
  (Tanimoto .15, frameworks differ in 93%). By the registered rule (≤ .25) the bin is not intensity- or
  ratio-limited between near-identical fragment sets.
- Yet the truth's and the rival's ≤ 3-cut fragments explain the same share (.30 against .32). At this size, at
  10 ppm, two unrelated same-formula skeletons cover the same peaks: a small molecule's ≤ 3-cut subformula lattice
  is dense enough that the explained-share test can't separate skeletons.
- Channels on these misses: d_ll −.07 (flat) and d_r_cell −2.25, so R confidently prefers the rival. These are R
  errors on skeletal isomers from pools of about 2,000 candidates, not physics errors.

### Reading (append)
- ll's flatness on NP is the molecules', not the spectra's. It holds on Enveda timsTOF and on public spectra, at
  matched sparsity and floor, and in every library.
- The small-molecule misses are skeletal same-formula isomers that R ranks wrongly with confidence. Separating them
  needs a physics term that resolves skeletons, through intensities or rearrangements, or an R that doesn't hold a
  strong wrong prior. The open question from step 2 stands: what does R read on NP?

## 2026-11-22 · (a) continued: ≤ 3-cut explained-share separation by peak count, floor and library
This applies step 1's rows to the lead's covariates. Each cell gives the truth's explained share, the median of truth
− rival, and the identifiable-unused share (≥ +.10). Terciles are by query; W1's peak terciles collapse to two bins
on ties.

- **np500 public far (165):**
  - By peaks (11 / 71 / 128): truth .30 / .25 / .20; truth − rival +.009 / +.004 / +.033; identifiable-unused
    .16 / .24 / .18.
  - By floor (.044 / .105 / .176): truth .29 / .27 / .14; truth − rival +.027 / +.002 / +.030.
  - By library: gnps .26 (+.03), mona .26 (+.015), riken .13 (+.006), spectraverse .25 (+.042), massbank .38 (.00).
- **W1 np (216):**
  - By peaks (58 / 128): truth .38 / .29; truth − rival .000 / .000; identifiable-unused .01 / .01.
  - By floor (.018 / .041 / .095): truth .38 / .36 / .25; truth − rival .000 in every bin.
- **Reading:**
  - The truth and rival don't separate in any bin of any covariate, so no preprocessing stratum hides a ≤ 3-cut
    signal.
  - The truth's own explained share falls as the floor rises, from .29 to .14 on public and .38 to .25 on W1. Spectra
    with a high floor keep only their strong peaks, and those are the ones ≤ 3 cuts explain least. riken, which is
    sparse with a high floor, is lowest at .13.
  - That moves coverage, not discrimination.
