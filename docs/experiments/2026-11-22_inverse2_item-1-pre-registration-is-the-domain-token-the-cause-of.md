---
date: 2026-11-22
line: inverse2
arm: item-1-pre-registration-is-the-domain-token-the-cause-of
status: completed
result: pre-registration only: domain-token 2x2 re-read of bench's 76-bag swap (+.115), predicting qtof - timstof token +.05 [-.01,+.11]; the unknown token was never trained (a placebo); read in item-1-result-the-timstof-token-is-the-whole-76-bag-swap (+.161 [+.088,+.238])
topics: domain-token, inverse, instrument-shift
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Item 1, pre-registration: is the domain token the cause of bench's within-truth QTOF gain? (GPU about 12 min)

Facts checked before registering:
- f844f216 trains with `domain_dropout` 0 and `serve_domain` "". Served NP queries (enveda-np-examples, all 281 scans
  `timstof`) are conditioned on the timsTOF token, whose only training spectra are Enveda-180's.
- The "unknown" domain token was **never trained**: every corpus spectrum with domain "unknown" is low-resolution
  (30,898 of 30,898) and `high_res_only` drops them. Its row is still at its N(0,1) initialisation (norm 18.7, like
  every other row: trained rows moved little from init, pairwise cosines |.14| or below). So an "unknown" read is a
  placebo (an arbitrary unseen token), not a "no domain" condition. A trained no-domain condition needs the retrain
  with `domain_dropout`.
- Bench's 76-bag swap (`data/tmp/np_gap_20261121/qtof-result.json`, joint_mean): one-representative timsTOF .218 ->
  QTOF spectra of the same truths .333, +.115 [.045, .186]; as issued .259 -> .392. It bundles spectra, source and token.

Design: bench's packs are domain-free (the token is picked inside SpectrumEncoder from `domain_as`), so the same
packed blocks are re-read with the domain forced (`scripts/inverse2/domain_read.py`, a wrapper over bench's reader).
A 2 x 2 on the 76 bags (spectra timsTOF / QTOF x token timstof / qtof) plus placebo and orbitrap rows; the 113 matched
np C2 bags and the 517 matched e180 C2 bags under the qtof token. Arms: np-113 x {qtof, unknown, orbitrap}; e180-517
x {qtof, unknown}; bench QTOF pack x {timstof, unknown}.

Predictions (joint_mean, same rows as bench's reads, paired bootstrap):
- 76 bags, one-representative, timsTOF spectra, qtof token minus timstof token: +.05 [-.01, +.11], i.e. about 40%
  of the +.115 comes back. Reason: the 11-08 frozen qtof swap gave +.069-.077 on npx, but bench's per-deposit split
  puts most of the gap on gnps (+.23) and little on riken/massbank (+.03), which looks like spectra, not token.
- QTOF spectra, timstof token minus qtof token: -.05 [-.11, +.01] (mirror of the above).
- Placebo (unknown token) on timsTOF spectra: -.02 [-.08, +.04]; orbitrap token: +.02 [-.03, +.07].
- np-113, catalogued keys, qtof token minus own: +.04 [.00, +.08]; all keys +.02 [-.01, +.05].
- e180-517, catalogued keys, qtof token minus own: -.03 [-.06, .00] (on e180 the timsTOF token is the right identity).
Decision rule: if the qtof token recovers >= half of +.115 on the 76 and costs e180 < .02, the shortcut is the
main cause and the retrain is `domain_dropout` .1 + `serve_domain` unknown (item 3 recipe), not a serving swap. If it
recovers < a quarter, the gap is in the spectra themselves and the lever is training-side (NP data, item 3).

