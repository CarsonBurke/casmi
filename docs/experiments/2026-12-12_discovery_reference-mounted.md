---
date: 2026-12-12
line: discovery
arm: reference-mounted
status: completed
result: "41035 82.54 MB sidecar reproduces all 40865 counts in 29.36 s cold. 41051 all 1,075 admitted visible copy links guarded, 138 absent. No grade."
topics: library-matching, kaggle-serving, shortcut-leakage, inverse
code: scripts/discovery/reference_mounted*.py
scratch: data/tmp/discovery_reference_mounted_20261212/
---

## 2026-12-12 · Index measured public spectra without uploading available observations

Records search for mounted training and whole-key found [40850 and 40865](2026-12-12_discovery_reference-production.md), [39482](2026-12-12_discovery_reference-portable.md) and no existing implementation of a mounted public train sidecar for these references. The measured public release occupies 2.64 GB locally, exceeding remaining dataset capacity. Competition train may be mounted along with test. Preserve all measured memberships and physical links by reading the exact three precursor and peak columns of train, indexed by previously certified ordinals. Verify each used acquisition with its own 128-bit BLAKE2b digest of the cleaned F64 masses and F32 intensities, offsets and precursor checks, keeping equality with B4 a condition of using a contact. Store additional audited public measurements outside competition train directly. Exclude all query or held-role metadata, development rosters and labels. This production-only index never enters any grade. The [measured-library idea](../ideas/in-context-library.md) still requires protection against linked recordings.

Load only nominated keys, then **all** acquisition rows of those keys before comparison. Preserve same-key exclusion even for alternate polarity, carrier and source recordings. Verify 400 test-only exact replay against 40865, no assessment or hidden overlap inference. Count direct and entropy vetoes and how many approved, very strong and near-threshold independent contacts the fixed matcher sees after veto. Report whole-key veto coverage, number of independent keys and effect on candidate prices. Never use a vetoed or copied reference as evidence or alter the 39482 veto. Preserve prior choices and FIT likelihood unchanged.

Forecast <105 MB application, <180k distinct referenced scans for visible, cold mounted 400 within 55 CPU-s plus raw mount costs locally, same 373 vetoes on 361 observations. CPU only. Fixture and profile on a systematic 1/64 of each B4 store across all sources with 2 CPUs 4 GiB 49s via cpujob. Estimate .004 CPU-h, 1.6 GiB RSS, .85 anonymous vs .8 GiB imports, index and ordinal mapping, digest 2.64 GB once and sequential parquet decode. Use profile to price full assembly. Unit tests 1 CPU 2 GiB 30s, .002 CPU-h and .6 GiB RSS vs .0007 CPU-h and .3 GiB library imports. No uploads, no GPU, no local evaluation.

### 2026-12-12 · Sidecar profile

41017 reproduced all 23,659 distributed originals and public extensions over 3,346,669 measured peaks, 13.29s parquet replay, 20.31 process CPU-s and 4.18 GiB RSS. Open extension measurements total 237,870 peaks. Peak anonymous 3.70 GiB greatly exceeded the estimate. The Arrow reader consumed compressed row groups on the heap (the three columns alone are 3 GB on disk) alongside cleaning arrays. Switch to a file-backed map with pre-buffer disabled for the mounted replay. The initial one-time package stage does not use the Arrow peak reader. 41029 sparse fixture with reversed physical ordering, absent scan, extension, empty query and corruption checks passed in .20s. 1s job, no reliable memory samples.

Full stage 2 CPUs 5 GiB cap 45s. Forecast .003–.006 CPU-h, 3.5 GiB RSS and 1.1 anonymous vs 6 CPU-s initial load/metadata and 2.64 GB touched sequentially with ~.7 GiB interpreter and indexed arrays. No GPU. Keep the 40850 program local as the authoritative measured signatures. Use the same law with default raw 0.04 and guarded 0.01 for movement and false-alarm counts. Preserve blind whole-key exclusions and forbid use of held role rosters. Profile 400 raw in isolated mode, estimate 2 CPUs 9 GiB 108s, .012–.019 CPU-h, ~3 GiB anonymous and ~6 GiB RSS vs 41017 13.29s I/O+cleaning and 40865 36.53 CPU-s. Measure loaded fingerprints against original, active and vetoed key counts, and cold timing, peak RSS and anonymous. No label attachment.

### 2026-12-12 · Visible replay

41032 [sidecar](../../data/tmp/discovery_reference_mounted_20261212/portable/mounted.json) 5e1d02b4, 82,537,068 bytes total. 8.42 process CPU-s, 3.55 GiB RSS/.69 anonymous. 41035 [isolated replay](../../data/tmp/discovery_reference_mounted_20261212/visible.json) 2f68afa0 reproduced every aggregate including first and top-25 changes from 40865. 194,652 scans, of which 489 from extensions. 35,212,154 measured peaks passed the width, precursor and 128-bit digest checks. Program verification, raw selection and recovery 11.32s, matching to candidate authority 18.04s, diagnostics .032s in a fresh process and private Numba cache. 42.46 process CPU-s, 3.54 GiB RSS and 1.79 anonymous.

373 of 40,249 key nominations vetoed across 361 owners, 11 with more than one key vetoed. This removed all 1,686 scans attached to those nominations from further consideration, 3,868 candidate scan pairs. 362 key nominations had a direct containment/equality veto and 54 an entropy veto (overlap possible). 363 with at least two records and four with multiple sources among vetoes. Of the remaining 39,876 nominated keys, maxima of fragment agreement restricted to at least four matched fragment peaks reached .70 for 183 keys across 101 owners, .80 for 89 across 65, .90 for 21 across 18, and .94 for five across four. 17 of 18 with a remaining ≥.90 match also had a different vetoed contact. All nine raw .04 posterior-above-half and the lone capped .04 involved veto-affected owners. Halfway .01 had none. All 15/5/1 corresponding leader changes were on owners with a separate vetoed contact. These are movement counts on visible training stand-ins only. The vetoed observations cannot be used for inference or to determine the key to emit.

[36162](2026-12-11_board_acquisition-shift.md) authenticated all 1,213 visible scan copies via a two-column scan-to-record address table. Independently verify what fraction of these exact physical links was admitted by the current index, whether each admitted one triggers a guard, and whether they explain the gap between 361 vetoes and 400 visible placeholders. No labels, owner identities from training, identity keys, role joins, B4 exclusion reasons or development records. Only scan-level ordinal, adduct, precursor, mode, source, widths and physical arrays. Keep the linkage table separate from the portable package, no matched IDs in outputs. Predict 355–361 owners with eligible scan links and >99% of these guarded. CPUjob 2 CPUs 5 GiB cap 55s. Forecast .004–.008 CPU-h, ~2 GiB RSS and 1.1 GiB anonymous vs ~6 CPU-s loading original authenticated index, ~4 CPU-s compiling isolated contact code and 3 GB of measured file mappings, no GPU.

### 2026-12-12 · Exact physical links

41051 [physical-link audit](../../data/tmp/discovery_reference_mounted_20261212/audit.json) d670f5c6 verified the existing official 1,213-row scan ordinal map. 1,075 admitted across exactly 361 owners. Every permitted physical link triggers a blind veto, with 1,050 rejected by the direct comparison and 25 by entropy. Of 138 links absent from the release, 39 owners have no eligible recording. The counts leave no observed eligible copy leak. They do not establish sensitivity to a reprocessed copy of a different form. 11.42 CPU-s, .56 GiB RSS and .33 anonymous. The approved competition and open spectrometry inputs are sufficient for cold inference. The two-column audit index does not enter it.

### 2026-12-12 · Standalone use

Mount [the 82.54 MB application](../../data/tmp/discovery_reference_mounted_20261212/portable) with its root on sys.path. Include both competition train and test files in the kernel mount. Use the same physical 128 DB positions and float64 joint prices as in [40865](2026-12-12_discovery_reference-production.md), prior to any writer alias merge. No active candidate may have missing energy. Padding including generated positions must be −inf. Callers must keep the unmodified physical policy available if mounted training input is missing or any integrity check fails. The measured package rejects bad mounted data. It does not modify the underlying model.

```python
import measured
from measured import merge

pin = "5e1d02b45cad9f65cecd6b6849f55015c85cdb5d0d149b7372ff8bcea5ef8d61"
table = measured.build(root, pin, bank, grid, test, train=train)
price = np.asarray(price, dtype=np.float64).copy()
joint = np.logaddexp.reduce(price, axis=1)
menu = merge.union(chosen, price[:, :128], table.edges, partition=joint)
price[:, :128] = merge.price(menu, .5 * (table.raw.link + table.safe.link), .01)[:, :128]
```

This release is a local production-only candidate. No Kaggle image or platform tests, uploads, submissions or hidden scoring were performed in this arm. No direct positive evidence on the visible stand-ins survives the copy control in the observed physical links. Local startup may differ on a network-mounted competition file. Do not infer benefit from the observed leader movement.
