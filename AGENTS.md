# CASMI

## Goal

Kaggle competition "Enveda CASMI 2026 molecule ID from mass spectra"
(slug `enveda-CASMI26-molecule-id-mass-spectra`): maximise the leaderboard score by the end of the competition.
It is important to not take this goal myopically. You have plenty of time and so you should not quench any ambition. You should not make predictions about how long things will take because you would grossly overestimate.

The primary thing is to iterate quickly and in big ways. So runs should be optimized make-fast like before they go. Runs should go all the way, testing an idea at its best and using time efficiently so we can test other things after. Marginal gains are not what we are looking for.

Do not be biased by the status quo. The current solution is far from optimal, has many problems, and things need to be approached in detail and at the most macro level. A useful way to look at a part of the model is "can the final output still get 100% accuracy after this part of the model? If not why, what is lossy or bottlenecking etc. that we need to solve".

It's especially important to understand, down to the details, how things work before deciding what would be better / what is suboptimal and making any changes.
A few things to be careful of: ensembles, legacy models, model bloat - usually a sign of a deeper problem, and elegant solutions are generally superior; Minor changes or patches - not going to get us to the optimum.

### Notes

- We can use data from: PubChem, COCONUT, LOTUS, ChEBI, LIPID MAPS, MassSpecGym v1/v1.5, Enveda-180, GNPS-NIST14-MATCHES, open-source non-commercial datasets (NPAtlas, HMDB), and competition data.
- The only documentation we should have is results from runs; simply the numbers with no narrativizing.
- Don't write any comments

### Operations

- Layout: `src/casmi/{core,nn,models,pipeline}`, `scripts/{crossfit,host,kaggle}`, `kaggle/`, `tests/`, `results/2026-W*.md`.
- Active training/eval: `src/casmi/pipeline/crossfit/` + `scripts/crossfit/`.
- Kaggle submissions: package with `scripts/kaggle/stage_release.py` and run via generic `kaggle/submit.py` (`casmi-release.json` manifest; never hand-pin `.py` SHA256s or string-slice kernels).
- Host limits: queue heavy/GPU jobs through `mlq` (`scripts/host/{cpujob,gpuscope}`); `capwatch` enforces memory/PSI limits; GPU tests skip unless inside `mlq`/`gpuscope` or `CASMI_ALLOW_LOCAL_GPU=1`.
- Cache keys: use explicit schema constants (never hash raw `.py` bytes or `inspect.getsource()`).
- Worktrees: place under `.worktrees/` and remove when done.
