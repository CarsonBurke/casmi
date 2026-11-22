---
date: 2026-11-21
line: maint
arm: cpufast-key-gate-merged
status: legacy
result: unknown
moved_from: ABLATIONS.md line 31305 at b2b89c7b
---
## 2026-11-21: cpufast key gate, merged (agent maint; branch `cpufast`; scripts `scripts/cpufast/skeleton_v2.py`; scratch `data/tmp/cpufast_20261121/prof/`, `data/tmp/maint_20261121/`)

Status: completed. This is one gate for every comparison of metric keys (`casmi.chem.keys_sharing`, `key_duplicates`).
A row gets a key computed only if it can share one with a target. Each stage is a necessary condition for the next:
1. composition and ring count, read from the SMILES text (`casmi.structure.composition`, a numba scan);
2. the skeleton (`casmi.structure.skeleton`, certificate-v2: bonds to a metal cut, hydrogens left out, as the
   key's InChI does);
3. the key.

Stored keys are read first. This replaces three private gates: omni-full's `analogs.own_keys` pools, the pack's
`held_out_rows`, and kaggle's text prefilter (d7bbb579), which read a ring closure across a dot (`C1.C1`, ethane) as
no bond. It also replaces `chem.skeleton_key`.

The gate is exact, measured three ways:
- **Text stage.** Over 3,726,917 rows of `metric_keys_s14` (every row of the 796,000 multi-member key groups plus
  2M random rows), the scan's composition never differs from RDKit's unsanitised parse, and no key group is split by
  composition or by ring count. The scan leaves composition unknown on 9 rows and ring count unknown on 7,325
  (`verify_composition.log`). The scan takes 0.26 µs a row. The check cost 822 CPU-s with an anon peak of 1.6 GB.
- **Skeleton stage.** certificate-v1 split 6 key groups (26 rows, bonds to Na or Au); v2 splits none
  (`verify_skeleton.log`).
- **End to end.** I took 40 eval_v2g queries' full pools (588,852 rows) against 1,000 analogs, with empty key and
  skeleton stores, so every row goes through all three stages. The gate matched the same 41 rows as keying every row
  from the real store: 0 differ, and 0 gate keys are wrong. It computed 183 keys and drew 55,379 skeletons, in
  4.7 CPU-s (`ownkeys/gate.log`).

The digest store moved to certificate-v2 (`digests_793d0874df4c`) by a reflink copy, not a rebuild (121 CPU-s,
0.99 GB anon). The proof checks every committed row for a bond to a metal:
- Drawn graph rows have 2 metal atoms in all and 0 metal bonds.
- Of the 14,607 rows the graph store could not draw, one has a metal bond: row 99631315, the tributyltin aryl
  `CCCC[Sn](CCCC)(CCCC)c1ccc(...)`.

The migration rewrites that row's skeleton (identity is unchanged) and records it in `meta.json`. A uniform sample
of 1,000,000 kernel-route rows re-digested under v2 matches exactly. Correction to 0f1856ba: "no v1 store holds a
bond to a metal" holds for the isomer store, the corpus and the library, but not for the digest store. So
`DigestStore.check` now refuses a v1 store; the other stores still read v1 as v2 (`SAME_AS`). The e2s pack records
the new code in `identity.equal_under`, since identity digests do not read the skeleton.

Serving (`aligned.serve.distinct_rows`, kernel path) now partitions a query's rows by `skeleton_text`, a sanitised
`skeleton_of`, instead of `skeleton_key`. Expected diff: keys `skeleton_key` wrongly split now deduplicate. These
are a salt and its metal-bonded drawing (`CC(=O)O[Na]` / `CC(=O)[O-].[Na+]`) and labelled hydrogens
(`[2H]C(=O)O` / `C(=O)O`).

Measured on eval_lists/v1 (639 queries, 429,856 rows, metric keys from the rows' `metric_key`), the kept rows are
identical to main's: 407,881 = the number of distinct (query, key), with no twins either way. So the expected diff
does not occur in that sample. Skeleton CPU is 72 s against `skeleton_key`'s 89. The first port read SMILES
unsanitised and gave a skeleton to 133 keyless written rows with a hypervalent halogen (`C(=O)Cl(C)C`), which
distinct_rows would then have kept. `skeleton_text` now returns None for them, as `skeleton_key` did
(`data/tmp/maint_20261121/distinct/`). kaggle reruns its serving parity before the next bundle.

**Host copies in the inverse stores (AUDIT 2026-11-21, assignment 3; 64d4ba0c), measured under cpujob:**
- Trainer store start, S1-A config, onto the meta device (`data/tmp/invfast/store_start_probe.py`; old code from
  snapshot 7d963b7afddf vs new): peak anon 6.59 → 2.36 GB (−4.2; the audit predicted −4.9). MoleculeStore had
  concatenated every part's maps on the host before its upload; f_lo alone is 4.85 GB.
- Spectrum part build, S1-A recipe, 4 workers, streamed (`data/tmp/invfast/spectrum_build_probe.py`): peak anon
  5.41 GB, 168 s wall, 405 worker CPU-s, largest worker 1.54 GB. The earlier spectrum-only rebuild (whole-array path)
  peaked at 9.2 GB, so −3.8 against the audit's predicted −6.5. Every array is identical to the live part
  spectra-3568efedfe5270271ac5.
- GPU memory per trainer (bench 22764, before this fix): peak allocated 22.40 GiB, reserved 23.89. Allocator cache is
  about 1.5 GiB. About 10.2 GiB stays allocated between steps, of which about 8.2 GiB is the molecule store (fp 2.1,
  g_data 1.0, fragments 5.8). Two trainers need about 36 GiB even with a shared store, so one per card.

**The lead's decision (ed545297): @300, for reasons rather than the guard.**
- boardw is flat from 300 to 1000, so it does not choose. The choice is which population to trust.
- C1 credit is the more certain population on the board (rows_library will size it).
- The extra C3 gain at more rounds comes through the route count, whose transfer depends on test generation matching
  dev.
- Fewer rounds is also the more regularised fit.

**An open objective question for the set ranker.** As GBDT rounds grow, C1 is traded against C3: pub/C1 falls after
200 rounds while np/C3 and pub/C3 rise to about 1000. That is a population trade-off inside one objective. The set
ranker should state it explicitly rather than let the stopping point set it: per-class loss weights, or a class-aware
key loss. It should be read on C1 and C3 separately.

