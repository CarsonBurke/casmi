---
date: 2026-11-21
line: omni-full
arm: how-much-of-np-c2-s-89-to-believe-nested-channel-2
status: completed
result: NP C2 .891 (S2o-lm +2q): clean/spectrum-clean channels give about .70 (N3 raw .697); PRIOR +.160 and c2 +.034 (overlapping) are the discounted .19-.22; on NP forward/omni/analogues add +.001 over INV+FORM, on e180 +.233
topics: omni, np-chemistry, catalogue-prior, dev-panels
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25792 at b2b89c7b
---
### 2026-11-21 · omni-full: how much of NP C2's .89 to believe · nested channel groups · results

Regime: strict HELD_EXCLUDE, bench v3 dev, readout recipe, out of fold over formula folds. Arms N1-N3 are new fits (`scripts/omni/readout.py`); N4 is S2o-lm. Reads: `data/tmp/omnifull_20261120/arm_read.py` (paired bootstrap within cell, 2,000 draws), `nested.json` / `.npz`. "+2q" is the served c2 q fusion. The reads reproduce S2o-lm+2q at NP C2 .8908.

| RR | N1 INV+FORM | N2 +FWD, FWDR, OMNI | N3 +ANA, LM | N4 +PRIOR (S2o-lm) |
|---|---|---|---|---|
| NP C2 (113), raw | .672 | .673 | .697 | .857 |
| NP C2, +2q | .796 | .805 | .794 | .891 |
| e180 C2 (536), raw | .597 | .830 | .838 | .871 |
| e180 C2, +2q | .766 | .858 | .858 | .881 |
| NP C1 (40), raw / +2q | .686 / .834 | .786 / .862 | .898 / .975 | .925 / .958 |
| pub C2 (779), raw / +2q | .444 / .566 | .580 / .670 | .594 / .660 | .750 / .762 |

Steps with paired 95% intervals:

| step | NP C2 raw | NP C2 +2q | e180 C2 raw | e180 C2 +2q |
|---|---|---|---|---|
| N2 − N1 | +.001 [−.064, +.069] | +.009 [−.036, +.058] | +.233 [+.203, +.264] | +.092 [+.072, +.112] |
| N3 − N2 | +.024 [−.014, +.060] | −.011 [−.049, +.025] | +.008 [−.005, +.021] | .000 [−.012, +.011] |
| N4 − N3 | +.160 [+.103, +.219] | +.097 [+.056, +.141] | +.033 [+.018, +.048] | +.023 [+.011, +.035] |
| +2q on N1 / N3 / N4 | +.124 / +.097 / +.034 | | +.169 / +.021 / +.010 | |

**Guard status for dev C2 queries, by group.**
- Clean:
  - FORM: no training.
  - OMNI: train_excluded_mols plus the series guard.
  - FWDR: fitted on dev labels, out of fold.
  - ANA: the truth's structure is withheld from the analogue search, and a C2 truth has no reference.
  - LM: its calibration is fitted on the np-series lists alone for a dev read (`lm_columns`). I have not re-verified this beyond the code.
- Spectrum-clean, structure not guaranteed: INV and FWD. Dev C2/C3 query spectra are withheld from training, but the structures may sit in training under other spectra.
- Not clean, discounted:
  - PRIOR: no training, but a bench selection shortcut on NP. Per query, the truth's catalogued row is in COCONUT (249/250), against 11% of NP C2 rivals.
  - c2 (+2q): structure-trained on about 98.6% of its pack. A possible structure leak.
- Inherited by every arm: the shortlist itself, stage 1's top 500 (W1 `ranked_v3_frag_hn_nosid`). Stage 1 reads the explicit prior. On truth-formula rows, it keeps catalogued NP rivals at .85 and PubChem-only or generated rows at .03-.05. So no arm here is prior-free: N1-N3 bound the prior-free number from above.

**Against the registration.**
- N1: NP C2 .672, inside .55-.70 (hit). e180 C2 .597, below .70-.82 (miss).
- N2 − N1:
  - NP +.001, against +.05 to +.15: miss. Forward and omni add nothing on NP C2.
  - e180 +.233, against +.03 to +.08: miss on the other side. On Enveda they carry most of the gain.
- N3 − N2: NP +.024 and e180 +.008, both inside (hit).
- N4 − N3: NP +.160 raw, above +.05 to +.15 (miss); +.097 with +2q (hit). e180 +.033, above .00 to +.02 (miss).
- +2q on S2o-lm: NP +.034, just above .00 to +.03 (miss); e180 +.010 (hit).
- Discounted share (PRIOR + c2) of NP C2's .891:
  - PRIOR then c2: .160 + .034 = .19.
  - c2 then PRIOR: .124 + .097 = .22.
  - Registered .05-.18: miss, higher. The two overlap: each takes about half of the other's gain when it comes second.

**Reading.**
- How much of .89 to believe for NP C2: about .70. That is N3 raw, the clean or spectrum-clean groups.
  - It is an upper bound, because stage 1's prior-reading cut is inherited by every arm. INV and FWD are spectrum-clean, not structure-clean.
  - The other .19-.22 is PRIOR and c2. I would not believe either on the board.
  - .70 is still above the board's implied .53-.56. The remaining gap is plausibly the shortlist's prior plus the board's population, not shown here.
- On NP, everything spectral beyond the inverse adds nothing. fwd, omni, analogues and libmatch together give +.025 raw [−.03, +.08]. Every point of NP C2 gain over N1 is prior or c2.
- On Enveda it is the reverse: forward and omni give +.23 and the prior +.03.
- This agrees with the anatomy, where NP spectra are sparser (95-142 peaks against 191-232). ANA and LM, which both read candidates' own references, give NP C1 +.11 [+.01, +.23] and NP C2 +.02 [−.01, +.06]. The C2-aware read below tests how much of that is the self-match.
- Bench N1 is not bench's clean inverse (.51 on NP, by the lead's figure). N1 is a trained INV+FORM readout over stage 1's prior-selected shortlist, and its INV family carries guided generation's seed-literature feature. The gap .51 → .67 is the shortlist plus the readout, unseparated here.
- Side readings (NP C3 and pub C3): PRIOR costs C3 −.09 and −.08 raw, as the regime work found.

**Host cost.** CPU only, 0 GPU, 7 GB cap, each fit alone in its scope:

| fit | CPU-s | peak memory | peak anon |
|---|---|---|---|
| N1 | 601 | 1.60 GB | 1.55 GB |
| N2 | 1,402 | 3.01 GB | 2.83 GB |
| N3 | 2,300 | 3.86 GB | 3.80 GB |

- The fit records' wall time is wrong for N3: the host clock jumped about 10 h mid-fit (a suspend). Its 630 samples at 0.5 s put the real wall time near 5 min.
- Each read: under 5 GB cap, about 1 min.

