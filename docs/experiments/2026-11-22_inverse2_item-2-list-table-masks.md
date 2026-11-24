---
date: 2026-11-22
line: inverse2
arm: item-2-list-table-masks
status: completed
result: list-table masks built over five tables (novel-z superset): selection-masked mined 358,446, generated 194,363, decoys 54,794, foreign 84,866, hard 230,423; red-team: 0 leaks, first build's 177 protected decoy/foreign/hard rows (19 list-reachable) now masked; 8 keyless protected keys rely on the stored-key filter
topics: shortcut-leakage, inverse, metric-key
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Item 2, list-table masks (built and red-teamed; data/tmp/inverse2_20261121/refit/lists-novel-z-all-s1)

The masks cover the novel-z population, a superset of bench's, so they hold for f844f216 and for the S1 winner. Keys
go through main's skeleton-gated `keys_sharing` (`refit/list_keys.py`): 551,363 drawings that were missing from the
shared cache, 278,049 of them gated out, 2,081 fully keyed because a protected key has no SMILES, 409 protected
hits, 0 leaks in a 2,000-row sample, 59 CPU-s.
The veto (`refit/lists_masks.py`, bench's `negative_masks`) runs over all five tables with no owner or formula scope:
1,299 CPU-s, 5.3 GB peak.

| table | rows | selection / train excluded | bench's scoped arm mask (train) |
|---|---|---|---|
| mined | 12,759,721 | 358,446 / 364,510 | (none) |
| generated | 4,678,358 | 194,363 / 195,823 | (none) |
| decoys | 2,362,101 | 54,794 / 57,769 | 40,713 |
| foreign | 4,315,215 | 84,866 / 85,057 | 421 |
| hard | 8,546,490 | 230,423 / 233,606 | 4,173 |

Red-team (independent subagent, data/tmp/inverse2_20261121/redteam-masks):
- Mined and generated are clean.
  - A whole-table SMILES match finds every one of the 26,311 mined and 3,602 generated protected-key rows masked.
  - A 5,402-row sample re-keyed with RDKit has 0 protected keys, and 0 of 4,976 cached keys disagree.
  - Masks and parquet rows align.
- The mined selection mask splits into a Zenodo-formula veto (136,523), key equivalence not already in it (26,000)
  and the scaffold veto alone (195,923). My guess that the scaffold veto explained the 50x gap over the legacy
  key-only masks was only partly right. The legacy masks also cover another population: 911 of their 6,978 mined
  rows are protected here.
- Must-fix, now fixed: bench scopes decoys to its ordinary formulas and foreign/hard to selection owners, but
  `casmi.inverse.lists` draws hard rows and the anchor formula's decoy rows for training owners.
  - Under the first build, 30 decoy, 17 foreign and 130 hard rows held a protected key even after main's
    stored-key filter, and 19 of them (3 decoy, 16 hard) were reachable by lists.
  - The five-table build masks all 177. Every arm mask is the union of bench's scoped mask and the unscoped one
    (superset checked), and every mask sits beside the manifest.
- Residual: 8 protected keys have neither SMILES nor formula, so no composition prefilter reaches them. keys.json
  names them, and main's stored-key filter is their only guard.

