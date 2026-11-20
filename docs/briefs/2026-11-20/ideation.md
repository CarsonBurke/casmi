# Brief: ideation (first-principles designs that generalise)

Read `docs/briefs/2026-11-20/common.md` first. Read-only on the code; write your document to
`docs/briefs/2026-11-20/ideation-result.md` in the root checkout (do not commit; the lead will).

## Question
Our best system ranks catalogue-present truths at RR .37 on an independent real challenge (CASMI 2022) against .81
on our internal panels, and the gap is already there in the first-stage inverse model. Every learned component
appears to read "this spectrum looks like training spectra of that kind of structure", which works when the truth
or its relatives were measured and fails for a fresh lab's standards. Meanwhile, measured references prove the
spectra contain enough information to reach about .9.

What model, objective and training signal would rank same-formula isomers from MS/MS in a way that transfers to
novel compounds and new labs, and what is the optimal (not the convenient) version of it? Think from the physics
and statistics of the problem: what a spectrum determines about a structure (fragment masses, which bonds break,
relative intensities of shared fragments, neutral losses, collision-energy dependence, adduct), what is
nuisance (instrument, lab, noise, detection limit), what can be learned from which allowed data (about 1.9M
training scans; 91M structures without spectra; simulated spectra), and what objective makes ranking among
same-formula candidates the thing that is optimised. Consider the elegance of a single proper likelihood or
cross-entropy over the actual decision instead of caps, floors, and stacked heuristics.

## Deliverable
8-15 ideas, each with: mechanism; why it should transfer where current models do not; what in the record
supports or threatens it (`ABLATIONS.md`, `docs/macro-2026-11-20.md`, `docs/macro-bets-2026-11-20.md`,
`data/tmp/ideation_20261120/gemini_neon.md`: read these only after drafting your own list, then add a section
comparing); its cheapest decisive experiment on a transfer-faithful panel; a predicted outcome; how it could fail.
Then rank by expected final-score gain per compute, name the 2-3 you would bet on, and say what you think the team
is most likely getting wrong. Prefer designs that follow from properties of this problem over adapting published
methods (assume competitors have those). Send the lead a short summary when done.
