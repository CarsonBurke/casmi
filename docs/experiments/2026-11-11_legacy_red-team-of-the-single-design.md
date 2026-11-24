---
date: 2026-11-11
line: legacy
arm: red-team-of-the-single-design
status: legacy
result: red-team corrections: np rivals in no database outrank truth .078 vs database .051; oracle floor ~3x not 10-40x; 15% of np queries carry 78% of far-above rows; presence of observed peaks carries most separation, intensities add .04-.05
topics: shortlist, eval-protocol
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10301 at b2b89c7b
---
### Red-team of the single design (2026-11-11, independent agent, CPU)

Scripts `data/tmp/redteam_20261111/`. It reproduced every table of the entry above (`rederive.py`) and found
three of its readings wrong or incomplete. Corrections to that entry:

- **Rival kind.** The band tables pool database and generated rows. Per np query, 303 rivals are in no
  database and 23.5 of them outrank the truth (.078); 135 are database rows, 6.8 above (.051); pub 276 / 24.1
  (.087) and 127 / 8.9 (.070); e180 159 / 1.9 (.012) and 144 / .84 (.006) (lead re-check on A3, same numbers
  as the red-team's by-kind table). `fwd_readout` RR by rival set, all / no generated / database only /
  NP-member only: np C2 .286 / .506 / .577 / .794; pub C2 .333 / .595 / .630 / .770; e180 C2 .747 / .747 /
  .904 / -. "Every database isomer as a negative" addresses the smaller part.
- **Oracle floor.** For pluskal natural-product database members, measured far rivals beat the replicate
  .009 (under .3) and .028 (.3-.5); non-members .002 / .007. The served readout on np database rows is about
  .042: about 3x, not 10-40x. The lead's ".03" falsifier sat at the oracle rate and is replaced by a ratio
  per band and adduct.
- **Concentration.** 15 % of np and 21 % of pub queries carry 78 % / 87 % of far-above rows. Bad-query share
  by library: spectraverse .555, riken .305, gnps .162, pluskal .102, massbank .087; without an [M+H]+ or
  [M-H]- spectrum .28 (np) / .40 (pub) against .13 / .18. On pub the truth explains .52 of intensity in bad
  queries, .77 in good ones.
- **Popularity.** Literature count over the whole slice: np examples .809, library NP members .389, library
  non-members .152, e180 .004; leaderboard prior-only probe .12. The np pool's .85 does not describe the
  hidden set.
- **Intensity hypothesis: not supported as stated.** Oracle RR among measured rivals, full cosine / presence
  at 1 % of base / shared-peak intensity only: e180 .953 / .932 / .821; pluskal NP members .948 / .930 / .910;
  near rivals only (Tanimoto .5 or more) NP .858 / .812 / .840, e180 .847 / .811 / .833. Presence of observed
  peaks carries most of the separation; intensities add .04-.05 among near rivals, the same on e180 and NP.
  Explained intensity as a score gives .05-.08 on np/pub: the reachable set is uninformative everywhere; which
  reachable fragments form is the information.
- **Gate.** C2 vs C3 from per-query aggregates of current spectrum scores: CV AUC np .56-.62, pub .64-.65,
  e180 .83-.85.
- Stands: Tanimoto is not producing the far-rival result (tautomer canonicalisation moves 5.5 % of far
  rivals to .5 or more; scaffold and count fingerprints agree); 334 of 2,212 queries have several
  metric-equivalent true rows and distance should be to the nearest; no rise with `maxsim_train`.

Not measured by anyone: what the leaderboard's zero stratum (.22 in the fitted mixture) consists of.
Design updated: `docs/history/e2s-design-2026-11-11.md`.

