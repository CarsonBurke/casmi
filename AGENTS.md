# CASMI

## Goal

Kaggle competition "Enveda CASMI 2026 molecule ID from mass spectra"
(slug `enveda-CASMI26-molecule-id-mass-spectra`): identify molecular structures from MS/MS spectra and
maximise the leaderboard score.

What is served today (W1 stack plus c2 and inserts, best public .510; the top of the board is about .54):

1. Candidate retrieval/generation: a structure DB (PubChem, COCONUT, LOTUS) plus structural edits of seeds.
2. Scoring: an inverse model (spectrum/structure compatibility), a forward model (structure -> spectrum
   likelihood, fragment-based), and spectral analogs.
3. A learned ranker over those features.

That pipeline is the baseline to beat, not the frame to work inside. The target is one model that replaces
its parts: it reads a spectrum, has the whole structure database and spectral library available to its
attention as cached latents, judges candidates and writes structures the database lacks
(`docs/history/e2s-design-2026-11-11.md`; `docs/ideas/`).

Read `docs/README.md`: maintained ontology, implementation and research context. Frozen protocols
and snapshots belong in `docs/history/`. Read `docs/validation.md` plus the exact experiment protocol
before judging results. Write compact agent context: precise facts, hypotheses, predictions,
unresolved questions and evidence links. Preserve measurement scope; keep interpretations revisable.

Each experiment is one record, `docs/experiments/<date>_<line>_<arm>.md`, which its line starts
(`python -m casmi.records new <line> <arm>`) with the prediction before the run and appends to after:
a correction is a new dated section with its evidence, not an edit. Its header's `status` and `result`
are the only text rewritten. When every line appended to one shared ABLATIONS.md, each merge between
lines conflicted at its tail and reading the record meant reading megabytes; a file per experiment
merges cleanly, and the generated index (docs/experiments/README.md: regenerate it with
`python -m casmi.records index`, also to resolve a conflict in it) is the place to read across them.
ABLATIONS.md keeps only what is shared: the current state, the queue and the plan.

**Read before you propose, assign or claim.** Every record's `result:` states its measured finding in one
line, and its `topics:` tag it (vocabulary: `records.TOPICS`; `check` rejects others). Before you register an
experiment, brief an agent, or assert what is known, run `python -m casmi.records find TERM...` (or
`--topic TAG`), which searches the records, the lead's notes, docs/ and the advisors' reports. Cite what you
found, or say that nothing was found. A finding re-derived because no one searched is wasted compute. A
record whose read is final sets `result:` to the measured headline (numbers, CI, panel) at once, not
`unknown`.

**Ideas keep their full strength.** Each idea is one file, `docs/ideas/<slug>.md` (`python -m casmi.ideas new`;
the index is `docs/ideas/README.md`). Its claim states the idea as ambitiously as it was meant, and nothing
rewrites it. A sharper or wider statement is a dated revision. Each implementation is an attempt appended below,
naming what its result is about (`Failure locus:`). The old notepad lost ideas by letting a verdict tag stand for
the idea and writing kill notes into its text. So results never go into the claim, and an idea is never deleted
or marked dead. It is parked only when an attempt explains why it cannot work. When an experiment implements an
idea, its line appends the attempt to the idea's file as well as writing the record. New ideas go in as soon as
they are proposed, before any filtering by cost. `casmi.records check` enforces this: committed lines and the
frozen header fields of an idea cannot change.

## Data rules

* Disallowed: NIST (and NIST-derived private spectra) and proprietary/closed vendor libraries. Never use them.
* Allowed: PubChem, COCONUT, LOTUS, ChEBI, LIPID MAPS, MassSpecGym (v1/v1.5 and models like GLACIER/ICEBERG/DreaMS), Enveda-180, GNPS-NIST14-MATCHES, open-source non-commercial datasets (NPAtlas, HMDB per Oct 17 host clarification), and competition data.

# Thinking and approach

- Don't think about seeds. This is a very deterministic training loop what doesn't warrant multiple
- Keep a reasonable epistemology. You should maintain uncertainty about what runs, diagnostics and architecture say about broader truths. Don't over-rely on ablation results. Things are often much more complicated than "X works or it doesn't", not to mention there are so many implementation details. There are no simple answers or easy conclusions without a good mental model (and those are often wrong as well).
- Objective: leaderboard score of the final model at the deadline (2026-12-14). Gains to the served pipeline and intermediate submissions count only as steps toward it.
- Aim for the ceiling, not the next increment. Reference spectra show the spectra support about .9, and some truths
  are in no catalogue. Choose research directions by how close a design could get to that ceiling. Expected gain on
  the next submission, and offline-to-board transfer arithmetic, are for choosing what to submit, not what to research.
- A recorded loss is a fact about one implementation, one comparison and one panel. It is not a verdict on the idea.
  Before treating an idea as tried, state what specifically failed and why: the objective, the inputs, the training
  signal, or the comparison itself. Until that is explained, the idea stays open. (In one audit, three of four recorded
  losses turned out to be comparison errors.)
- Explain why winning components win before building on them or arguing against them. A result you cannot explain
  means your model of the problem has a gap.
- If a principled design loses to a stacked incumbent, something is not understood yet. Either the incumbent reads
  evidence the design cannot, or the comparison favours the incumbent. Find out which. Then don't settle for the
  principled design either: ask what different framing would make it a special case of something better.
- Question the frame regularly, not only the current step. Ask whether the decomposition (formula -> retrieval ->
  ranking -> writing) and the training objectives fit the aim. Ask what a strong team would build from scratch with
  this data and compute, and which assumptions nobody has tested. Get this from reviewers with little stake in the
  current design.
- No timelines. Don't estimate how long work will take in calendar time, write schedules ("in ~4 days", "N days left"), or value and rank ideas by what seems achievable "by the deadline". Model time estimates are unreliable and far more can be done before the deadline than they suggest. Rank work by expected final-score gain, the read that decides it, and compute cost (GPU/CPU-hours); the deadline only says when the final model is scored.
- Choose direction by analysis: what a spectrum determines about a structure, what each component can learn from its inputs under its loss, where hidden-set weight is lost. Runs answer what analysis leaves open.
- Assume published methods are in competing submissions. Adapting one is baseline work. Prefer designs that follow from properties of this problem and its data.
- Pick the design with the highest expected final score, then reduce its cost (caching, shared computation, exact indexes, different factorisation). Cost and uncertainty are not grounds for picking a weaker design.
- Evaluate a component standalone against what it is meant to replace. Its gain when fused with existing scores is a diagnostic.
- The served pipeline, earlier designs, and proposals from the user or other agents are inputs. Replace instead of extending when analysis no longer supports them. State disagreement with the reason.
- Subagent briefs carry the goal, the reasons and what is undecided. The agent chooses the method.

# Compute and data

The machine (24 cores, one GPU, ~380 GB free disk) is shared with other projects. Waste here is a correctness
problem, not a style problem.

- Per-structure and per-spectrum values (parses, graph arrays, certificates, skeletons, keys, fingerprints,
  fragments) are computed once ever and read thereafter: `casmi.cache` and the stores listed in
  `docs/data.md`. Check `docs/data.md` before deriving anything; extend an existing store rather than writing a
  parallel one; register every new persistent artefact there (path, row set, builder, consumers, size).
- Hot paths do not parse SMILES or call RDKit per row or per product. They read arrays. RDKit runs once per
  distinct structure: in a store build when every structure needs the value, or lazily into a persistent cache keyed
  by structure when only the structures a path touches do (cost the precompute against the lazy total).
- Before queueing: write the job's estimated CPU-h / GPU-s and its analytic minimum (the work the answer
  requires on this hardware) in the experiment's predictions. There is no acceptable gap: any GPU time not spent on
  that work (padding, launch overhead, optimiser fixed cost, recompiles, loader stalls, reads inside training
  slices) is a defect to measure and remove. A job ships as close to the minimum as the code can get.
- Measure the answer, not by brute force: count, index or difference instead of enumerating and materialising.
- CPU jobs over 0.5 CPU-h: at most 8 workers unless the lead approves more. Bound memory, record peak RSS.
- The user works on this machine, and about 15 lines share it. Judging the load line by line froze the desktop
  (2026-11-21, memory stalls and swap), so admission is shared. Any CPU job above about 1 GB or 1 CPU-minute runs
  through `scripts/host/cpujob --mem <cap> --threads <n> --name <line-what> -- cmd`. That includes test runs beyond a
  single file, preps, fits and reads. cpujob submits the command as an mlq job (`cpujob-<name>`, `--memory <cap>
  --cpus <n> --vram 0`, priority 2) and runs it in the foreground: it streams the job's output, exits with its exit
  code, and cancels it on Ctrl-C or SIGTERM. mlqd's controlled admission starts it once its memory (measured from
  past runs of the command, else the cap), CPUs and the desktop reserve fit beside everything else on the host. `--mem`
  is a cap the job must not hit, because at the cap it is killed, so declare generously; the job sees exactly `<n>`
  CPUs. Size worker pools from `casmi.compile_cache.grant()` (the cpuset, `MLQ_CPUS`), not
  `os.cpu_count()` (the host's 24); `casmi` sizes Inductor's compile workers to it on import. Every job shares one
  Inductor cache: set `TORCHINDUCTOR_CACHE_DIR` only to isolate on purpose (`casmi.compile_cache`). If mlqd is unreachable, cpujob exits 200 and runs nothing. A quiet cpujob is usually queued: `mlq show <id>`
  (cpujob prints the id) or `python3 scripts/host/lead_audit.py admission` gives the reason. At exit it prints the
  job's measured peaks against the cap. GPU work goes through mlq. The host memory of all GPU
  jobs together is capped in `mlq-jobs.slice` (18/22 GB). A GPU job wraps its command in `scripts/host/gpuscope --mem
  <anon peak x1.25> --vram <GiB> -- cmd` (`scripts/omni/snap_submit.py --memory-max SIZE --vram GIB` does, and
  requires both), never a bare `systemd-run --scope`: a host drop-in moves every `run-*` scope to agents.slice
  whatever `--slice` says, so until 2026-11-21 late no GPU job was in the GPU cap at all. gpuscope admits a job when
  its declarations fit in 18 GiB host and 30 GiB VRAM beside the running GPU jobs (each at the larger of its
  declaration and its measured use, plus whatever else the slice and the card hold), oldest first with the same
  bounded backfill; a job that can't fit beside the display's VRAM runs alone. The wait does not eat `--time-limit`
  (gpuscope raises the attempt's limit by it). Pass no `--max-parallel-runs`: under mlq's controlled admission any N caps
  every job on the host at N. An exclusive window (1) waits for the whole card to drain, which took over an hour on
  2026-11-22 while the card sat at 10%; a timing comparison that interleaves its variants in one process (A B A B)
  gives a ratio that survives contention and needs no window. A job
  that is mostly CPU work runs under cpujob, not on a GPU lease. `scripts/chain_sf/rss.py` prints each job's peaks against its declarations; declare from
  them, since an over-declaration idles the card and an under-declaration spends room promised to other jobs. Never
  start work outside these two queues to get round a wait. The wait is the host telling you the work is too big or
  too many; make the job leaner.
- mlqd holds every start on the host while any job thrashes at its own memory cap, so one under-declared job idles
  the card for everyone. The `casmi-capwatch` service (`scripts/host/capwatch`) therefore cancels a casmi job whose
  anon fills its `--memory` cap under memory-full pressure of 50% or more for 60 s, and logs the cap to declare next to
  `~/.local/state/casmi/capwatch.jsonl`. A job cancelled this way is too fat for its declaration: make it leaner, or
  redeclare from its measured peak.
- The card's idle capacity is a cost too. Per-job efficiency let the 5090 sit at 60 W while 28 jobs waited behind one
  exclusive benchmark compiling cold (2026-11-21). `scripts/host/gpulog report` (service `casmi-gpulog`) shows power,
  util and memory by running-job set, and the share of time the card idled while work was queued. Every GPU entry
  records its mean W and peak GiB. nvidia-smi util is the share of time any kernel runs, not how much of the card it
  uses.
  - Compile, warm and load before taking an exclusive lease (max-parallel 1). Exclusive covers only the timed window.
  - A changed Inductor config changes the cache key, so `force_disable_caches` is only for measuring compile itself.
  - Priority 3 and up, or protected_drain, needs a decision waiting on the result and the lead's OK. Everything else
    is priority 2, so backfill works.
  - A job that can't fill the card (small batch, one dominant slow kernel) is a make-fast target before it's a run.
- Memory is held to the same standard as GPU time. Before running, predict the job's peak RSS and its minimum (the
  bytes the answer needs resident). Any excess is a defect to remove, not a limit to raise: workers share read-only
  stores through mmap or receive only their slice, never a whole copy each; data streams in chunks instead of being
  materialised; scripts that start a pool keep all work under `if __name__ == "__main__":` (forkserver children
  re-import them). A memory cap does not make a wasteful program acceptable. Record measured peak against the
  prediction; a gap is a bug to diagnose.
- Measure with `casmi.usage`, never `RUSAGE_CHILDREN` (blind to forkserver workers): `Scope` for the job's totals
  (CPU, anon peak apart from page cache) under `systemd-run --scope`; `process()` returned from each worker task,
  summed by `Workers`.
- A job wrapped in `systemd-run --user --scope` needs the user bus, which mlq does not capture by default: submit
  with `--env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus`
  (`scripts/e2s/submit.sh` does).
- Set the mlq `--time-limit` from the predicted wall time plus its measured variance (warm compile, I/O), not a
  round default: a job past its prediction is a bug to diagnose, not to wait out. Schedule work items dynamically
  (one task each), so one slow item cannot serialise a parallel run.
- A redesign that makes a queued or running job's path obsolete stops that job at once.
- No smoke runs: correctness via unit tests on small fixtures; cost via a profile of the real path on a
  representative sample.
- Scratch lives in the experiment's `data/tmp/<topic>_<date>/`; delete it when the experiment's record is
  written, keeping only what the record cites.
- Keep data in order at the source; nothing deletes it on a schedule. A change that builds a new version of a
  product or a store deletes the version it supersedes, in the same change, once nothing still reads it. A run
  that needs its own copy of a tree clones it: `python -m casmi.disk clone SRC DST` (`casmi.disk.clone`) shares
  extents on btrfs and fails where it can't. `--keep-times` keeps a cache's generation, for a frozen copy that is
  only read. Don't copy a tree byte for byte on data/'s filesystem.
- `python -m casmi.disk report` shows what is left: data/tmp by line and the entries nothing references,
  data/cache's stores (current, superseded, named by code, or garbage) and the products, each with what references
  it. `python -m casmi.disk gc PATH... [--do]` deletes the named paths whole, after checking that nothing keeps
  them and nothing in them changed in the last 12 h. It checks live, queued and recently failed mlq jobs (their
  arguments, environments and the scripts they run), open files and processes' command lines, code on main, in a
  worktree or in a live job's snapshot, `.keep` files, citations in docs/ and in notes under data/tmp, and
  symlinks. Deletions are logged to `data/tmp/disk_gc/log.jsonl`.

# Speed is everyone's job

Every agent makes its own paths fast, continuously, as part of the work. Don't wait to be asked or approved, and
don't treat it as a separate project. Before you run anything expensive, profile it, find the analytic minimum, and
close the gap. When you touch code that's slow, make it fast. When you notice another line's path is wasteful, tell
that line. A speedup you've proved goes to main in the same cycle, so every line gets it.

The lead runs `python scripts/host/lead_audit.py` each cycle as a cheap check: CPU by worktree and job, and branch
work stranded off main. It's a check, not a gate. Merge established speedups, fixes and gains, and delete dead branches.

# Which tree runs, and tests

- Every worktree and snapshot shares the main tree's `.venv`. At interpreter start, the venv's path hook
  (`scripts/host/casmi_tree.py`) puts the process's own tree's `src` on `sys.path`. The first rule that applies wins:
  1. `CASMI_SRC`;
  2. the tree of the script being run (except a script under `data/` or `runs/`);
  3. the cwd's tree;
  4. the venv's tree.

  This holds even under `python -I`. An explicit `PYTHONPATH` still wins. To check which tree a process imports,
  run `python -c 'import casmi, casmi_tree; print(casmi.__file__, casmi_tree.SRC, casmi_tree.WHY)'`. casmi warns at
  import when it came from another tree.
- If `uv sync` or a reinstall restores the static editable `.pth`, rerun `scripts/host/install_venv_hooks.sh`. Rerun
  it after editing the hooks too.
- `pytest` (`pythonpath = ["src"]`, `tests/conftest.py`) tests the tree it sits in. Each test gets:
  - one thread per native pool;
  - a private, empty cache root (`CASMI_CACHE_ROOT`);
  - its CPU outside imports measured against a 2 s budget.

  Tests over the budget are listed after the run. Make them cheaper, or mark them
  `@pytest.mark.slow(reason=...)`. Run the files your change touches, not the whole suite.
