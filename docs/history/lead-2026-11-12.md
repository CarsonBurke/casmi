# Lead working notes

Current state of the lead role: directives, agents, decisions, next steps. The lead re-reads this after any
context loss and keeps it current. Measurements go in ABLATIONS.md; this file links to them.
Lead since 2026-11-11 ~21:45 MST: cagents session 87a7ce09.

## User suggestions (not directives; aids toward the goal)
- "lead as you see best, don't constrain yourself to previous approaches"
- "you can submit and upload as you see fit, you are lead and own this project" (Kaggle uploads/submissions authorised; keep datasets/kernels private; never touch final-submission selection without thinking)
- Single model: "I thought we intended all of this to be a single model? Are we held back by legacy support?" -> yes; restructured.
- "goal is the best model. Don't be tunnel visioned by pragmatics or what we have. Be ambitious and creative"
- "do not fall for the folly of only mimicking what already exists"
- "careful with subagent use; don't run out of 5-hour usage limit" -> few agents, sonnet for mechanical work, stop idle streams
- AF3 paper as an innovation example (full text data/tmp/af3_notes/af3_main/af3_main.txt, SI af3_si/), "don't overindex"
- Earlier (prev leads): no distillation; speed; exact methods; no magnitude perf waste before compute; plain writing
- CLAUDE.md: no memories, no self-credit in commits, no commits unless asked, worktrees in .worktrees/, /tmp RAM

## Goal / facts
- Kaggle enveda-CASMI26-molecule-id-mass-spectra, deadline 2026-12-14. W1 public LB .484, top ~.54. LB paired SD ~.013 (diff < .025 unresolved).
- Hidden set (per forensics): timsTOF, ~3 spectra/molecule, 20/40/60 eV, [M+H]+ 79%; mostly low-popularity NP-database members; PubChem-only ~.09; ".22 zero stratum" unidentified (A: ~.30 non-db truths; B: ranking 20-30% worse).
- s0 (E2S factorised slot likelihood) far below fwd-v2: pub near64 .374 (exact Z) vs fwd_ll .576 vs fwd_readout .616. Exact Z +.01-.03 only (logged ABLATIONS). fwd-v2 signal lives in cut-bond block (-.194 when removed). "Data (NP x timsTOF) binds, not architecture" (weight-space doc).
- Possible leak to verify: 127k generated training rows equal evaluation candidates (literature architect cites ABLATIONS 11-11).
- New generator wide_cond_lift reach@300 .745 (e180-absent .771; strict noe180 .323) — provisional pending leakage red-team.

## Agents (mine, in-process; SendMessage by name)
- e2s-build: scorer; exact-Z done; approved ~1 GPU-h probe (s0 + per-peak likelihood term) + fragment-grounded cost prototype. NO s1 long run until design.
- e2s-top: PAUSED, no jobs. judge.py reference_features/own_spectra_features factored out. Memory: list build ~1 MiB/owner (40k => shards).
- e2s-reach: red-team CLEAN (honest no-db bound noe180 .173->.323). Generator unified (products.Generator; v4 rows -> parts_wcl/). Approved: build parts 0-10 then full after cost smoke 19761; 2 s serving cap + --generator contract; seed search deferred (serving-only, ctr); local PubChem-out rerun for representativeness. 19774 analog-vs-pool order queued.
- perf-integrate: STOPPED. Gate never run; replays w1/replay-1..4 and integrated/replay-1 complete in .worktrees/perf-integrate/data/tmp/perf_20261109/perf-integrate/e2e/; rerun gate with scripts/perf_integrate/e2e_parity.py gate w1/replay-3 w1/replay-4 integrated/replay-1 [--alternate-library-keys] if W1 speed ever matters.
- kaggle-ops: T4 timing run (upload.txt in data/tmp/e2s_serve_20261111/rehearse_full3/stage/) + probes P-A/P-B/P-C (submit if cheap & decisive).
- architect-lit: DONE -> fwd-v3 (GLACIER/ICEBERG2-style fragment forward, contrastive over slices + generated rivals) + listwise head over top 64 + released ICEBERG/GLACIER + SAFE decoder; ~.52.
- architect-evidence: DONE (resumed for AF3 ideas check) -> fwd-v2 retrain + per-peak noise gate + hard rivals + LightGBM fixes + exchange gen; ~.515; no rented GPUs.
- architect-wild: DONE -> explicit-fragment forward with per-cut barriers + energy as a learned temperature
  (one kinetic cascade explains 20/40/60 eV jointly; stepped spectrum = sum, not double-counted), genealogy
  constraints read from the query's energy series (parent->daughter, complementary pairs) scored against
  the candidate's fragment graph, test-set isomer exclusivity (64/400 share a mass), 4-5 member ensemble
  (rented, ~$150-250). .51-.55. Falsifiers: genealogy oracle (CPU), scalar-energy check Orbitrap vs timsTOF
  (CPU), discriminative fine-tune of fwd-v2 (1-2 GPU-h). AF3 verdicts in docs/ideas.md.
- Briefs: /var/tmp/lead_takeover/COMMON.md, DESIGN_Q.md (agent briefs); AF3 ideas now in docs/ideas.md. tail.py extracts transcripts.
- Previous lead's transcripts: ~/.claude/projects/-home-marvin-Documents-repositories-casmi/bd9caa35-94b2-4b22-9831-0dcd335f0404(.jsonl, /subagents/)

## Facts found by architect-wild
CORRECTION: test.parquet is the training-data placeholder (docs/DESIGN.md), so these do NOT describe the
hidden set; energy-separation facts still hold for Enveda-180-like data.
- data/raw/competition/test.parquet holds the 400 hidden queries' unlabelled spectra: 1,213 spectra, all
  timsTOF, 20/40/60 eV + stepped; precursor 247-440 (median 329; narrow vs Enveda-180's 376/667);
  9/400 lack both [M+H]+ and [M-H]-; 97/400 have both polarities; 64/400 share a 5 ppm mass with another.
- 20 vs 60 eV cosine of one molecule .01-.23 (5/6): energies are separate evidence; stepped ~ sum (.94-.99).

## Chosen design: docs/history/fragment-kinetics-design-2026-11-11.md (falsifiers E1-E4 first)

## Falsifier status
- E1 genealogy: energy order no info; complementary pairs real on s0 pairs but already in fwd-v2 (.478 on its
  losses) -> dropped. E2 energy-as-temperature: PASS with caveats (residual instrument channel needed).
- New-part increment of the design now rests on temperature (E2) + E3 (discriminative). Need more ideas that
  target fwd_readout's near-rival losses specifically (replicate oracle .85 among near rivals: the spectrum
  separates them; the model doesn't).

- E3: +.108 vs control / +.067 vs base on generated rivals, but spectrum-dependent part ~+.009 +- .023;
  e180 -.07; below fwd_readout. Ranking loss learned a structure-only "looks generated" cue.
  -> Objective must cancel per-candidate terms (lead proposal: spectrum-side normalisation / PMI, below).
  Fragment model is loader-bound (529 rows/s; enumeration 1.45 ms/row): precomputed fragment store first.

## Decisions so far
- One model end to end (no frozen-stage stacking, no given-order compat; fwd_readout/W1 are baselines only).
- Design review before any long run. Both incremental designs converge on fwd-v2 extension: treat as FLOOR to beat, not the answer.
- Probes first (cheap, decide ranking vs reach).

## Next
1. E1+E2 (architect-wild, CPU), E3 (e2s-build, leak check first, 1-2 GPU-h), E4 probes (kaggle-ops). Read each vs
   pre-registered kill criteria in the design doc; log in ABLATIONS.
2. Then: e2s-build designs the single trainer for the fragment-kinetics model; e2s-reach adds best-first
   second exchange under the model; e2s-top resumes only for the reference channel (<= 3-atom edits).
3. architect-lit / architect-evidence done (don't resume unless needed). perf-integrate stopped.
- 2026-11-12: e2s-build approved for single-trainer design (doc first, no training until reach build seals):
  PMI / column-softmax ranking so structure-only terms cancel; source mixing; in-training swap control in
  checkpoint selection; separate LL and rank heads (no NLL rise); e180 in selection mix; fragment store
  to fix loader (529 rows/s vs GPU 1.7k).
- 2026-11-12 kaggle-ops done: P-A .417 / P-B .012, so the hidden loss is reach (truths not listed), not
  ranking; generation keeps priority. E2S serving fits T4 with ~50x headroom; CPU-bound there (4 vCPU), so
  the T4 budget allows a much bigger model / wider generation. TODO: kernel slug clash in kaggle/e2s/build.py.
- 2026-11-12 e2s-reach done: parts 0-10 sealed (parts_wcl); nopub arm .062 @300, so the generator mostly
  reaches truths whose series is public. Full build queued 19781 (~5.5 h CPU, maxpar 2). e2s-reach stopped.
  Open problem: truths with no public series (unknown share of the hidden zero stratum) are unreached.
- 2026-11-12 user correction: no cheap fixes (AGENTS.md "reduce its cost"; ML skill). Instances I let pass:
  6/24 cores for the build; "no 10x waste" accepted as done; T4 serving with generation serialised after
  scoring, uneven shards, two processes on 4 vCPUs. Now: e2s-reach owns making the generator ~9x cheaper
  (exact, target full build ~15 min on 24 cores; serving CPU-s/query too). Serving requirements for E2S:
  generation overlapped with GPU scoring, balanced shards, one process driving both T4s, cold-read timed.
  Rule for me: every cost number gets compared with what the hardware could do, not with "fits the limit".
- 2026-11-12 lead audit after "no more lazy": (1) unowned biggest lever = reach for truths with no public
  series; de novo decode was "unspecified" in the E2S design -> architect-decode spawned (analysis then
  design, docs/history/decode-design-2026-11-12.md). (2) cancelled 5 stale held casmi jobs (i2 refactor,
  mmp-cost; superseded). (3) cost standard sent to both build workers (hardware bound, not limit).
- 19787 cancelled (lead): no point running the slow path for hours while making it ~100x faster; it also loaded the CPU the profiling needs.
- Rows redesign (lead decision): 'identical rows' was the wrong constraint; per-product materialisation (canonical SMILES + tautomer key, ~100 us floor) is the cost. Rows become edits + graph arrays; metric key lazy on prefilter collision / top-k. e2s-reach costs it, agrees contract with e2s-build.
- 2026-11-12 trainer design (docs/history/fragment-kinetics-trainer-2026-11-12.md) reviewed: steps 0-1
  approved. Lead changes: serving is a cascade (hidden 4.58M rows / 400 queries; fragment model scores
  top-K; K is a design variable); drop seed replicate; doc must specify the kinetics model itself (barriers,
  energy temperature, noise gate), not just "fwd-v2's form"; reconsider 75/25 cross-fit. kaggle-ops: T4
  timing of the scorer step (fp16, shapes incl. K in 256/1024/4096) plus 5090/T4 ratio.
- Rows key decision (lead): option C (graph equality to DB canonical tautomer; keys only on owner/blocked skeleton collisions; full build ~3-5 min vs 45 min for A). Conditions: leak masks + truth matching exact (tautomer-invariant skeleton prefilter, red-teamed); db_row miss <=5% on parts 0-10; exact-key dedup of serving top-K. Trainer's per-row tautomer canonicalisation (100-200k CPU-s) flagged to e2s-build.
- Cancelled 19804 kg_smoke (e2s-build): per-row tautomer enumeration in casmi.e2s.kgroups. Rule for me: when I flag a waste, immediately check mlq for running/queued jobs on that path and stop them; don't leave it to the worker.
- T4 step: fwd-v2 serve 0.8 ms/row fp16; K=1024 ~5-6 min/T4; 5090 ~8x T4. Budget ~15-30 min serving => at K=1024 on 2 T4 the model can be ~5-10x fwd-v2's cost; per-query sharing (spectrum encoding, subformula dedup) is the other lever.
- architect-decode: de novo parts assembly killed (core ion seen .16 vs .35 line). Budget: no-series ~.05-.07 unreachable; multi-site ~.05 + one-exchange misses ~.09 -> generator target ~.14. Next: k-site edits from holders (analogs + store), cheap reach number on M4 at 300/3000. Serving idea: seed from other hidden queries' confident answers (LB test only).
- Retired the staged judge pipeline (toplists/topscore/toptrain, test_e2s_top, prior fit): superseded by the single trainer. Archive (untracked originals): data/tmp/archive/e2s-top-staged-2026-11-12.tgz. e2s-build deletes; judge.py kept until its reference channel moves into the model. e2s-top (paused) is no longer needed. kaggle/e2s/build.py + serve generator inputs -> e2s-reach.
- 2026-11-12 CPU saturation: cancelled 19832 (decode ksite, 12 workers x 1 GB, 50+ min for 185 targets: materialised products; redo as per-pair diff + counting rank). Held 19837 (reach skeletons over 90.8M store rows; store already has skels.npy). Standing rule to all workers: CPU job > 0.5 CPU-h needs estimate + analytic minimum in predictions; <= 8 workers unless lead approves; never re-derive what is on disk. Remaining load ~70 is another project (parameter-golf), untouchable.
- 2026-11-12 'get your shit in order, repo-wide': AGENTS.md now has a binding 'Compute and data' section; data-audit agent writing docs/data.md (registry of every store), hot-path waste ranking, canonical per-structure layer proposal, disk cleanup list (no deletes). Disk 90% full; data/tmp 623G, data/cache 504G (molstore_k3 438G).
- data-audit -> docs/data.md (registry). Now data-core: owns canonical per-structure layer (sid index, graph_drawn from
  pack g_*, one skeleton/identity in numba, sparse metric keys, merged fps, fragment store format: 438G -> ~125-210G).
  e2s-build: drawn defaults everywhere (canonical-tautomer path removed), fragments from pack arrays, bf16 fix =
  fp32 reductions (not precision fallback). e2s-reach: digests from pack arrays, deterministic work budget instead of
  clock budget, parts_c estimate must approach ~10 us/product. Disk cleanup tier A (~437 GB) awaiting user approval.
- Tests: fixed test_inverse_loader (stale fake + read-count contract); order-dependent CUDA asserts -> conftest
  deny_cuda fixture; dynamo recompile-limit leak -> autouse _fresh_dynamo reset.
- 2026-11-12 disk cleanup (user-approved, cautious): 79 paths deleted, free 381G -> 572G (list: data/tmp/archive/deleted_2026-11-12.txt). Kept: perf-integrate/e2e (W1 replays), data/eval (live CLI defaults), repair_top, isomers/map, all tier B, any ranked_* cited in code/docs/ABLATIONS.
- data-core steps 0-2: numba features 100% on 8 fields, hyb/conj 99.8% -> graph_drawn stores RDKit features (116 us/row vs 111 min; build 19882 ~3.1 CPU-h). Digests from pack: 0 mismatches vs reach db.npy on 59.7M rows, ~1 CPU-h vs reach's 3.9 RDKit. Fix asked: 376k duplicate rows sent to 3.1 ms RDKit fallback. Mask diff comes to lead before live masks change.
- isomers.py (isomer store, skel, masks) assigned to data-core. Skeleton switch = one change with a definition tag checked by every comparer (slices, fwdrank, kgroups, pack skel symlink); lead approves after control-vs-certificate attribution diff.
- reach v6 (C) passes: miss .54%, serving 0.057 CPU-s/query. Full build queued only after the skeleton switch (data-core attribution 19888 -> lead approval).
- 16:58 set time limits to 2-3x prediction: 19882 90m (pred 30-40m), 19887 25m (pred ~8m+loads), 19888 10m (pred ~2m+loads). 19882 worker RSS 9.4G is mmapped file pages (anon 350M).
- switch scope widened: generated.py:142, kdraw.py:37, fwdrank.py:162 recompute skeleton digests per SMILES via RDKit; must read DigestStore under the definition tag (data-core, with e2s-build).
- generated rows need no sids: reach v6 rows carry skel/ident (generator, certificate def); slices.py:140 + fwdrank pool must read them under a checked tag. Remaining no-sid structures (truths/eval candidates outside store): count, then extend mol cache; delete kdraw per-SMILES path.
- v4 generated path (slices.generated_rows, SliceIndex gen_*, fwdrank E3 build, slice scorer) retired, not migrated: kgroups reads SliceIndex members only. e2s-build proposes deletions; executed in data-core's switch window so SliceIndex rebuilds once.
- Slice-scorer stack retired (A + B option 1 incl. judge.py, pmi_check). All of src/casmi/e2s, scripts/e2s, kaggle/e2s are UNTRACKED: deletions archived to data/tmp/archive/e2s-slice-scorer-2026-11-12.tgz first. Flag to user: the e2s package is uncommitted.
- Slice-scorer retired: 33 files archived (e2s-slice-scorer-2026-11-12.tgz), suite 3045 pass/0 fail. prior.py retire; seeds.py KEEP (serving seeds for reach); graph map + pack --reuse dropped (graph_drawn supersedes). OPEN: cascade first stage (was s0 tower pruning) needs a design against the new trainer, with recall@K.
- Switch approved (data-core a-d,f; item e moot: generated.py deleted). Cert masks live; 910k listed get sids. data-core signals reach (full build) and e2s-build (SliceIndex, then kgroups). ABLATIONS entry written.
- Reach serving entry point in generate/reach.py (no retired deps). Gap fixed by design: pack gets ident column from DigestStore (data-core, switch item d) so serving matches duplicates by identity like training. Serving CPU/query to be re-measured post-switch.
- k-site extension NOT assigned (multi-site class .00-.09 @3000, deep places). Next for architect-decode: v6 one-exchange misses (~.09 hidden).
- Reach serving post-switch 0.028-0.033 CPU-s/query (was .057); duplicate-tautomer matching fixed + tested. Remaining RDKit per matched row identity -> must read DigestStore identity via pack.
- Tautomer digest store-wide (140 CPU-h) REJECTED: serving cost ~0.025 CPU-s/query. I over-applied the per-row RDKit rule; the point is once per structure, which lazy+cached touched rows (identities_v1) satisfies. Tautomer-only matches = 3.2% owner / 2.0% decoy db hits, so the definition stays.
- 19894 failed at launch (bus env); resubmitted as 19899/19900 with explicit env. Pack identity link -> data-core. Kaggle serving kernel for cascade recorded as open in trainer doc s8.
- Switch LIVE 17:44 (certificate-v1). masks verify 19897 identical (all 6 arrays + manifest); 910,192 listed appended -> graph_drawn/DigestStore 91,731,933 rows; 757 CPU-s (pred ~400), main RSS 22.1G (pred 9-13; scope hit 24G MemoryMax) -> probe 19901. Pack has identity+ident. scripts/datacore archived. Suite 3048 pass, 1 teardown error (concurrent source edits; recheck). Open: eval/candidates ElementGraph skeleton on a boundary?
- Reach v6 full SEALED 18:31 (72.86M rows, made .850). Serving 0.010 CPU-s/q. kgroups 19907 queued (e2s-build). Delete reach skeletons/{db,blocked,mismatch} after 19907 passes: approved.
- RUSAGE_CHILDREN misses forkserver workers: repo-wide worker CPU/RSS figures unreliable (graph_drawn, reach 19899 worker peak). data-core builds casmi.usage (cgroup scope totals + in-worker RUSAGE_SELF) and migrates 7 callers. ABLATIONS reach entry corrected. Also e2s-reach fixed a shadowed _owners TypeError in build_seeds.
- kgroups 19907 failed at launch (bus env). Root fix: submit.sh passes bus env; AGENTS.md rule added.
- kgroups SUCCEEDED (19920): leaks 0, 0.32 CPU-h, 1232 s. Next: trainer step 2 (e2s-build) - predictions + GPU est first.
- 2026-11-12 user: 'you are lead, make decisions'. Committed the tree as 6 commits 438fbd3..12ec835 (main, no push). Root *.npy scratch left untracked.
- reach v7 ADOPTED: 64 near seeds, 300 rows (+.023 made). Store 69k uncut NP seed graphs first (reuse architect-decode's cuts if equal). v7 rows+kgroups rebuild in parallel with trainer step 2 (v6 data); final training on v7.
- data-core final: 1 eval label (q773) to relabel WITHOUT 10.3M sids; 4 store ident pairs deferred to next store rebuild; poe test thread-dependence + flake assigned.
- q773 C3 leak: same-key candidate row dropped (approved). poe fit made deterministic. data-core done for today.
- ktrain red team: 2 blockers (prior in Muon shape group crashes phase B; StepBatches order) + readout fixes (paired gates vs mle, donor self-rivals, S2 leak 302 keys, lambda cross-fit, u AUCs, noise-gate by kind). No seed replicate; <2 paired SE = unresolved, decided by design. GPU e2e unit test allowed.
- q773: my drop approval was too broad (C3 rule = retrieved only). Restoring as generated-only true row in the two pools.
- CORRECTION: v7 NEAR is training-seed (truth-nearest) coverage, not serving reach. Serving lever = SERVE_SEEDS; measure on eval cells (as 19722).
- serve-reach red team: CPU undercount (seed cache), analog search drift vs 10-01 (possible regression; cause+quality to measure), train/serve library-flag skew in reach.py (one definition), reach300 as served. Directed to e2s-reach.
