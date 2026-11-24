---
date: 2026-11-12
line: legacy
arm: pre-registration-b-matched-pair-substituent-exchange-reach
status: legacy
result: pre-registration only: data-read substituent vocabulary, one-exchange reach on post-2017 NPs (predicts .50 vs grammar .275); read in 2026-11-10_legacy_interim-substituent-exchange-reach-reach-side-only.md (.451)
topics: generation, analogs
parent: 2026-11-09: second lead takeover: orphaned results recorded, two pre-registrations (nothing new run yet)
moved_from: ABLATIONS.md line 9747 at b2b89c7b
---
### Pre-registration B: matched-pair substituent exchange, reach on the temporal benchmark (CPU only)

The one-edit grammar (14 groups, 4 redox, 6 moves) reaches .275 of post-2017 natural products from the pre-2017
world, and chimera's vocabulary is 62 hand-written terminal groups. This study replaces the vocabulary with one
read from the data.

- **World.** `temporal_reach`'s strict pre-2017 world (COCONUT/LOTUS structures dated before 2017 plus PubChem
  CIDs below the cut). Targets and controls: the saved 3,000 + 3,000 (`data/tmp/lead_20261109/temporal/y2017`).
- **Index.** Every world natural product is cut at each acyclic single bond between heavy atoms, and at each
  heavy atom carrying a hydrogen (the H "substituent"). A cut gives (core with attachment mark, substituent with
  attachment mark). Vocabulary: substituents seen on at least 5 distinct world cores.
- **Reach.** A target is reached at one substitution if it has a cut whose core (≥ 50 % of its heavy atoms)
  occurs in the world with any other substituent at the same marked atom, and whose substituent is in the
  vocabulary. Read separately: substituent removed (seed contains the truth), H to group, group to group, and
  the same with the mark ignored (core matches at any site). Two substitutions on one core likewise.
- **Cost side.** For reached targets, the number of distinct products a generator would emit for the truth's
  formula from the truth's core family (all world seeds sharing a core with ≥ 50 % of atoms, all vocabulary
  substituents of the complementary formula), and the same from the 20 nearest world structures only.
- **Predictions.** One substitution, strict world: targets .50 (.42 to .60) against the grammar's .275;
  controls .75. Two substitutions: targets .70. Mark-free adds ≤ .05. Median products per reached target from
  the 20 nearest seeds: below 2,000.
- **Rule.** Build the generator if one-substitution target reach is ≥ .40 and the median product count from 20
  seeds is ≤ 5,000. Below .35, the vocabulary is not the limit and the bet moves to seed retrieval and ranking.

