"""Direct-only deployment rival sets, in the signed compressed catalogue's row coordinates."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import (
    deployment_inverse_bank as base,
)
from scripts.discovery import (
    deployment_inverse_stream as stream,
)
from scripts.discovery import (
    deployment_menu_input as source,
)
from scripts.discovery import (
    deployment_menu_projection,
    deployment_menu_score,
    deployment_targets,
    fit_projection,
    fit_structure_issue,
    observed_bank,
    rel_bank,
    retrieval_race,
)
from scripts.discovery import (
    retrieval_race_bank as race,
)
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_retrieval_race_deploy_20261212")
BANK = ROOT / "bank"
TAPE = "65608ffc076db7b89528c3750894fb05e31f35762f9e585642c97b16547d7134"
K, EPOCHS = race.K, race.EPOCHS
SHAPE = (2, base.N, EPOCHS, K)


def contract():
    return dict(
        schema="casmi.retrieval.race-deployment.v1",
        **source.POLICY,
        support=stream.BANK,
        fit=retrieval_race.BANK,
        supplement=TAPE,
        fit_proposal=race.pin_bank(retrieval_race.BANK)["contract"],
        source=base.receipt(stream.BANK)["binding"],
        code=digest(__file__),
        scorer=digest(deployment_menu_score.__file__),
    )


def canonical(sid):
    result = sid.copy()
    for primary, alias in source.branch.ALIASES:
        result[result == alias] = primary
    return result


def logical(sid, grid):
    g = np.searchsorted(grid.off, sid, side="right") - 1
    local = sid - grid.off[g]
    stop = grid.reps.cumsum(dtype=np.int64)
    require(
        stop[-1] == observed_bank.ROWS and ((g >= 0) & (local >= 0) & (local < grid.reps[g])).all(),
        "bad physical address",
    )
    return (stop[g] - grid.reps[g] + local).astype(np.int32)


def first_part(index, offset, grid):
    bank, layout = rel_bank.open_bank()
    fit = race.load(retrieval_race.BANK)
    targets = canonical(rel_bank.sids(bank, rel_bank.answers(bank)))
    physical = rel_bank.sids(bank, fit["slots"])
    index[:] = np.r_[logical(physical, grid), np.int32(-1)][fit["index"]]
    offset[:] = fit["offset"]
    # The FIT tape predates canonical alias deletion. Rebuild just the affected choice sets.
    tape = None
    repaired = 0
    for g in np.unique(bank.group):
        start = bank.rep_start[g]
        n = bank.off[g + 1] - bank.off[g]
        holes = source.branch.ALIASES[:, 1] - start
        holes = holes[(holes >= 0) & (holes < n)]
        if not len(holes):
            continue
        if tape is None:
            tape, _ = fit_structure_issue.tape()
        keep = np.delete(np.arange(n), holes)
        mapping = np.r_[logical(start + keep, grid), np.int32(-1)]
        for i in np.flatnonzero((bank.group == g) & (targets >= 0)):
            rng = np.random.default_rng([39580, int(i), 1])
            slots = np.full((2, 1, EPOCHS, K), -1, np.int32)
            offset[:, i] = 0
            target = np.searchsorted(keep, targets[i] - start)
            require(keep[target] + start == targets[i], "missing canonical")
            race.sample(
                tape[layout.scores[i] + keep],
                np.array([0, len(keep)]),
                np.array([0]),
                np.array([target]),
                rng.random((1, EPOCHS, K - 1)),
                rng.exponential(size=(1, EPOCHS, K)),
                slots,
                offset[:, i : i + 1],
            )
            index[:, i] = mapping[slots[:, 0]]
            repaired += 1
    return bank.owners, targets, repaired


def second_part(index, offset, grid):
    x = deployment_menu_projection.load(base.INPUTS)
    truth = deployment_targets.load()
    bank, layout, tape = deployment_menu_score.tape(x, TAPE)
    n = len(x.owners)
    sid = canonical(truth.sid)
    require(
        n + race.N == base.N
        and np.array_equal(x.owners, truth.owners)
        and len(tape) == 336427339
        and np.array_equal(canonical(bank.sid), bank.sid),
        "changed B4 axis",
    )
    starts = np.zeros(n, np.int64)
    starts[layout.roster] = layout.starts
    answers = np.where(sid < 0, -1, np.searchsorted(bank.sid, sid))
    hit = sid >= 0
    require(np.array_equal(bank.sid[answers[hit]], sid[hit]), "B4 target")

    def block(a, b):
        rng = np.random.default_rng([39810, a])
        race.sample(
            tape,
            layout.offsets[a : b + 1],
            starts[a:b],
            answers[a:b],
            rng.random((b - a, EPOCHS, K - 1)),
            rng.exponential(size=(b - a, EPOCHS, K)),
            index[:, a:b],
            offset[:, a:b],
        )

    started = perf_counter()
    block(0, 2048)
    print("profile", perf_counter() - started, usage.process(), flush=True)
    with ThreadPoolExecutor(max_workers=grant()) as workers:
        jobs = [workers.submit(block, a, min(n, a + 512)) for a in range(2048, n, 512)]
        for job in jobs:
            job.result()
    widths = np.diff(layout.offsets)
    mapping = np.r_[logical(bank.sid, grid), np.int32(-1)]
    for choice in index:
        require(
            (choice[:, :, 0] == answers[:, None]).all()
            and ((choice >= 0).sum(2) == np.where(hit, np.minimum(K, widths), 0)[:, None]).all()
            and (
                (choice < 0)
                | ((choice >= starts[:, None, None]) & (choice < (starts + widths)[:, None, None]))
            ).all(),
            "wrong draw",
        )
        choice[:] = mapping[choice]
    return x.owners, sid


def build():
    proof = contract()
    grid = source.observed_search.catalogue()
    index = np.full(SHAPE, -1, np.int32)
    offset = np.zeros(SHAPE, np.float32)
    a, y, repaired = first_part(index[:, : race.N], offset[:, : race.N], grid)
    print("fit", repaired, usage.process(), flush=True)
    b, z = second_part(index[:, race.N :], offset[:, race.N :], grid)
    receipt = base.receipt(stream.BANK)
    target = np.r_[y, z]
    owners = np.r_[a, b]
    require(
        sha(target) == receipt["stats"]["witnesses"] and sha(owners) == receipt["files"]["owners"],
        "direct custody",
    )
    mapped = np.full(base.N, -1, np.int32)
    mapped[target >= 0] = logical(target[target >= 0], grid)
    used = np.zeros(observed_bank.ROWS + 1, bool)
    for choice in index:
        require((choice[:, :, 0] == mapped[:, None]).all(), "positive order")
        order = np.sort(choice, axis=-1)
        require(not ((order[:, :, 1:] >= 0) & (order[:, :, 1:] == order[:, :, :-1])).any(), "repeat")
        used[choice] = True
    require(
        np.isfinite(offset).all()
        and offset.min() >= 0
        and not used[logical(source.branch.ALIASES[:, 1], grid)].any(),
        "correction or alias",
    )
    selected = np.flatnonzero(used[:-1]).astype(np.int32)
    reverse = np.empty(len(used), np.int32)
    reverse[selected] = np.arange(len(selected), dtype=np.int32)
    reverse[-1] = len(selected)
    index[:] = reverse[index]
    stats = dict(
        union=len(selected),
        repaired=repaired,
        owners=sha(owners),
        targets=sha(target),
        indexed=[int((q >= 0).sum()) for q in (y, z)],
        widths=receipt["stats"]["widths"],
    )
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        files = {}
        for name, array in (("logical", selected), ("index", index), ("offset", offset)):
            path = stage / name
            array.tofile(path)
            path.chmod(0o400)
            files[name] = digest(path)
            require(files[name] == sha(array), "bad publication")
        require(proof == contract() and not BANK.exists(), "changed")
        (stage / "receipt.json").write_text(
            json.dumps(dict(contract=proof, files=files, stats=stats), indent=2)
        )
        stage.rename(BANK)
    print("published", digest(BANK / "receipt.json"), stats)


def load(pin):
    doc = read_receipt(BANK / "receipt.json", pin)
    require(doc["contract"] == contract() and sum(doc["stats"]["indexed"]) == 135931, "changed bank")
    arrays = {}
    for name, dtype, shape in (
        ("logical", "<i4", (doc["stats"]["union"],)),
        ("index", "<i4", SHAPE),
        ("offset", "<f4", SHAPE),
    ):
        raw = fit_projection._read(BANK / name, doc["files"][name], 4 * int(np.prod(shape)))
        arrays[name] = np.frombuffer(raw, dtype).reshape(shape)
    return arrays, doc["stats"]


if __name__ == "__main__":
    with usage.Scope() as scope:
        build()
    print(usage.process(), scope.report())
