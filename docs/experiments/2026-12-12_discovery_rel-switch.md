---
date: 2026-12-12
line: discovery
arm: rel-switch
status: running
result: unknown
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/rel_switch.py, scripts/discovery/rel_switch_grade.py
scratch: data/tmp/discovery_rel_switch_20261212/
---

## 2026-12-12 · Does the second reader use the correct ions at the correct sites?

The same-formula swap search found [older proposals](../../data/tmp/astra2/GEN.md) and [live kernel measurements](2026-12-11_v33_live-scoring.md). The [posterior objective](2026-12-12_discovery_objective-audit.md) and [conditional reader](2026-12-12_discovery_rel-reader.md) retain search energies as inputs, so a powerful graph prior or energy calibration could look like ion-specific reasoning. Hold the checkpoint, candidate menus, energies, site codes and batch order fixed. Move every ion, scan, abundance, acquisition field and mask together to a different owner of the same supplied formula. Evaluate the joint weights with and without site disruption under this exchange. Also disrupt sites at the separately fitted graph-prior weights. Reuse already frozen joint, prior and disrupted-site scores. The prior has constant ion slots.

Before this read I predict **+.005 RR@25** from the correct bag versus exchange and **+.002** for the difference between that gain on intact and disrupted sites. Both predictions concern owners with at least one exchange partner, not all 18,038. The primary contrast family includes ion dependence at intact and disrupted sites, their difference, site dependence with genuine or exchanged ions, site dependence of the prior, its difference from genuine site dependence, and joint versus prior. The last two compare different weights. The intervention measures model dependence on the input under a counterfactual pairing and can produce distribution shift. It does not estimate the gain of training another architecture or any leaderboard change.

Rotate within groups from the frozen label-blind candidate release. Prioritize equal complete scan multisets of adduct, polarity and collision energy including counts, independent of input order. Swap unmatched residuals within composition, inserting a lone residual into an existing cycle. Use a symmetric owner-order rule independent of scores and labels. Match the maximum number of exact scan types subject to no self-assignment for any repeated formula. Require exact identity with the original controls for all singleton formulas. Report matched scan type and matched adduct subsets. All misses remain in the appropriate denominator. No reserve, FIT label use, or changes to the first pass.

Freeze all extra logits, missed-key scores, support proof and permutation before adjudication. Use the [same primary judge](2026-12-12_discovery_rel-reader-grade.md) and 4,096 paired family bootstrap draws with simultaneous intervals per endpoint. Include a sensitivity analysis joining the receiving and donating families into connected components. A giant component makes its bootstrap unreliable, so report concentration. As a diagnostic of directional evidence, compare the gain in log odds of the correct key over the donor's key within the recipient's unchanged menu where both are present. This removes a shared offset and any fixed first-pass price gap.

### Cost before execution

Fixtures via cpujob 3 GiB, 2 CPUs, 28s, .0017 CPU-h and 1 GiB forecast, minimum .5 GiB and 1.5s imports. [38567](2026-12-12_discovery_rel-reader.md) measured five passes on these exact owners. One GPU issuance via mlq gpuscope 4 GiB host, 6 GiB device, 2 CPUs and 25s to cover startup, authentication, independent hashes and transfer. Predict 6–12 GPU-s, .003 CPU-h, RSS 2.4 GiB and host anonymous 1.6 GiB. Minimum 2.8s input authentication, device transfer and .75 GB graph data plus three measured reader passes. CPU grade via cpujob 3 GiB and 2 CPUs, 27s, forecast 4–10 CPU-s or .0028 CPU-h, 1.5 GiB RSS against ~2s and .65 GiB import and scoring minimum. Never regenerate the original tapes or re-run training.
