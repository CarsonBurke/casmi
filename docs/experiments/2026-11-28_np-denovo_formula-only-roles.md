---
date: 2026-11-28
line: np-denovo
arm: formula-only-roles
status: completed
result: V4 exact veto removed zero of 391,095 measured-free keys. Outer Murcko family veto removed 66,900. Native Writer vocabulary supports 320,401 of the remaining 324,195.
topics: writer, training-recipe, data-sources, shortcut-leakage
scratch: data/tmp/np_denovo_20261128
---

## 2026-11-28: formula-only-roles (np-denovo)

The [November 24 pool](2026-11-24_simdata_guarded-populations.md) holds 391,095 measured-free NP metric
keys. The [seeded generator audit](2026-11-28_specworld_gen-v4-c3-seeded.md) found no witness for this
pool under the current V4 and internal copy embargoes. Rebind the original pool to the clean Writer V5
roles. Apply the V4 blocked keys, blocked owners and owners of blocked copy scans, the Writer's entire
internal held-key and copy-root veto, and the original measured and series exclusions. Also remove
structures sharing a nonempty stereo-free Murcko scaffold with the signed W1, H1, NP500 or novel-z
structure/twin drawings. Check measured graph-only fit under the same additional family veto. Select
a fixed formula-only development roster from the signed Writer selection split.

Predict at least 250,000 admissible NP identities and 180,000 Writer-spellable identities. Native
Writer token rows should cover at least half the spellable pool. The builder proves reusable token
rows by literal stereo-free token and formula equality. It writes spelling bytes for the remainder.
This measures exposure, physical roster binding, and representation support.

The CPU floor is one projected pass over the 391,095 pool rows, the measured and forbidden key
columns, one scaffold-cache lookup, and one tokenization per admitted drawing. Predict 15–45 CPU-s
for those projections and 60–420 more CPU-s for stereo-free spelling on the unmatched suffix. Peak
anonymous memory floor is about 0.20 GiB for the loaded projections, compact output and one cache
batch. Predict 0.8–2.0 GiB peak anon including short-lived joins and spelling workers. Admit 4
CPUs and 4 GiB through cpujob with a 270 s attempt cap. GPU cost is zero.

### 2026-11-28 · physical device identity

Job 29311 stopped before opening the pool because the Writer pack's archived
device ID differs from this mount. Retry with the byte-verified Writer identity
rebind used by the far-analog job. The existing input digests and resource
declarations still apply.

### 2026-11-28 · formula-only admission

Job 29319 removed zero further exact keys after checking the Writer's
internal holdouts and the 27,564 keys of V4 blocked/copy-closed owners.
The additional 3,221 nonempty Murcko scaffolds removed 66,900 of 391,095
NP rows. Of the 324,195 surviving representatives, 134,190 reused native
token rows, 186,211 supplied additional spellings in the existing vocabulary,
and 3,794 had no supported spelling. Native rows cover 41.88% of supported
drawings, below the predicted 50%. The same guard leaves 203,592 measured
fit owners and 838 fixed selection owners. These are file censuses.
H2 stayed sealed. [Role receipt](../../data/tmp/np_denovo_20261128/roles/roles.json)

Scoped CPU use was 117.94 s, within prediction. Peak anon was 3.03 GiB,
above prediction. Each spelling worker imported the full training and
guard modules through the builder. Move those imports to their caller,
then repeat the same role proof and require byte-identical arrays and
mapping. Predict 90–125 CPU-s at a 20–45 CPU-s projection floor and 1.2–2.1
GiB peak anonymous memory, with a floor of about 0.5 GiB including the
main process runtime. Keep the four CPUs, declare 3.5 GiB and a 210 s cap
through cpujob.

Job 29340 was cancelled before starting because its four-CPU grant
held the spectral GPU profile behind it in shared admission. Repeat
at two CPUs with a 3 GiB cap and the same 210 s limit. The output
parity check is unchanged. Attribute any memory difference to the
worker import change and the smaller worker pool together.

Job 29347 reproduced all seven published arrays and tables byte for byte,
including the unspellable-row mapping. It used 73.30 CPU-s and peaked at
0.98 GiB anon and 2.85 GiB inclusive, versus 117.94 CPU-s, 3.03 GiB anon,
and 3.80 GiB inclusive in the four-worker run. The published roster stays
in place for its checkpoint bindings. [Parity receipt](../../data/tmp/np_denovo_20261128/roles-memory-profile.json)
