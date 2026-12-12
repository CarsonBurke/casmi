"""Sample full FIT catalogue races and retain the exact conditional choice offsets."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import crossfit_mass_bank as prior
from scripts.discovery import fit_projection, fit_structure_issue, panel_ancestry, panel_spectra, rel_bank
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_retrieval_race_20261212")
BANK = ROOT / "bank"
K, EPOCHS, N = 8, 24, 70902


@njit(cache=True, nogil=True)
def draw(weight, answer, uniform, intervals, selected, adjust):
    """Sequentially delete arrived intervals from a CDF, racing only unsampled rivals."""
    n = len(weight)
    k = selected.shape[1]
    selected[:, 0] = answer
    if n <= k:
        for j in range(1, n):
            selected[:, j] = j - 1 if j <= answer else j
        return
    cdf = np.cumsum(weight)
    excluded = np.empty(k, np.int64)
    for epoch in range(len(selected)):
        excluded[0] = answer
        rate = cdf[-1] - weight[answer]
        time = 0.0
        for j in range(1, k + 1):
            time += intervals[epoch, j - 1] / rate
            if j == k:
                break
            mark = uniform[epoch, j - 1] * rate
            for idx in range(j):
                a = excluded[idx]
                if mark < (0.0 if a == 0 else cdf[a - 1]):
                    break
                mark += weight[a]
            slot = np.searchsorted(cdf, mark, side="right")
            assert slot < n and rate > 0
            selected[epoch, j] = slot
            rate -= weight[slot]
            pos = j
            while pos > 0 and excluded[pos - 1] > slot:
                excluded[pos] = excluded[pos - 1]
                pos -= 1
            assert pos == 0 or excluded[pos - 1] != slot
            excluded[pos] = slot
        for j in range(k):
            adjust[epoch, j] = -np.log(-np.expm1(-time * weight[selected[epoch, j]]))


@njit(cache=True, nogil=True)
def sample(prices, ptr, first, answers, uniform, intervals, slots, adjust):
    for i in range(len(answers)):
        if answers[i] < 0:
            continue
        row = prices[ptr[i] : ptr[i + 1]]
        n = len(row)
        position = answers[i] - first[i]
        assert 0 <= position < n
        order = np.argsort(-row, kind="mergesort")
        weight = np.empty(n, np.float64)
        soft = np.empty(n, np.float64)
        z = 0.0
        for j in range(n):
            weight[order[j]] = (j + 1.0) ** (-0.85)
            soft[j] = np.exp(0.8 * (np.float64(row[j]) - np.float64(row[order[0]])))
            z += soft[j]
        for j in range(n):
            soft[j] = 0.95 * soft[j] / z + 0.05 / n
        for arm in range(2):
            chosen = slots[arm, i]
            draw(weight if arm == 0 else soft, position, uniform[i], intervals[i], chosen, adjust[arm, i])
            for e in range(len(chosen)):
                for j in range(min(n, K)):
                    chosen[e, j] += first[i]


def contract():
    return dict(
        schema="casmi.retrieval.race.v1",
        code=digest(__file__),
        base=prior._contract(),
        samples=K,
        epochs=EPOCHS,
        designs=["rank", "adaptive"],
        allow_evaluation=False,
        allow_promotion=False,
    )


def pin_bank(pin):
    doc = read_receipt(BANK / "receipt.json", pin)
    require(doc["contract"] == contract() and doc["stats"]["indexed"] == 69112, "wrong race bank")
    return doc


def load(pin):
    doc = pin_bank(pin)
    arrays = {}
    for name, dtype, shape in (
        ("slots", "<i4", (doc["stats"]["union"],)),
        ("index", "<i4", (2, N, EPOCHS, K)),
        ("offset", "<f4", (2, N, EPOCHS, K)),
    ):
        raw = fit_projection._read(BANK / name, doc["files"][name], 4 * int(np.prod(shape)))
        arrays[name] = np.frombuffer(raw, dtype).reshape(shape)
    return arrays


def build():
    start = perf_counter()
    proof = contract()
    parents = prior.parents()
    hashes = panel_ancestry.verify(parents, **panel_spectra.observed_sources())
    meta = read_receipt(prior.fit_structure.ROOT / "fit.json", prior.release.OOF)
    require(hashes == {f"route{i}": x["weights"] for i, x in enumerate(meta["fits"])}, "OOF parent drift")
    bank, layout = rel_bank.open_bank()
    tape, _ = fit_structure_issue.tape()
    answers = rel_bank.answers(bank)
    first = bank.off[bank.group]
    size = np.diff(bank.off)[bank.group]
    require(
        len(answers) == N
        and (answers >= 0).sum() == 69112
        and sha(bank.owners) == fit_projection.OWNERS_SHA
        and np.array_equal(size, np.diff(layout.scores))
        and len(tape) == 360990403,
        "wrong physical support",
    )
    slots = np.full((2, N, EPOCHS, K), -1, np.int32)
    offset = np.zeros(slots.shape, np.float32)

    def block(a, b):
        rng = np.random.default_rng([39580, a])
        uniform = rng.random((b - a, EPOCHS, K - 1))
        jumps = rng.exponential(size=(b - a, EPOCHS, K))
        sample(
            tape,
            layout.scores[a : b + 1],
            first[a:b],
            answers[a:b],
            uniform,
            jumps,
            slots[:, a:b],
            offset[:, a:b],
        )

    before = perf_counter()
    block(0, 2048)
    after = perf_counter()
    print("Profile", before - start, after - before, "seconds", usage.process(), flush=True)
    with ThreadPoolExecutor(max_workers=grant()) as workers:
        jobs = [workers.submit(block, a, min(a + 512, N)) for a in range(2048, N, 512)]
        for job in jobs:
            job.result()
    counts = []
    used = np.zeros(bank.off[-1] + 1, bool)
    for arm, choice in enumerate(slots):
        valid = choice >= 0
        expected = np.where(answers >= 0, np.minimum(size, K), 0)
        require(
            np.all(choice[:, :, 0] == answers[:, None])
            and np.all(valid.sum(2) == expected[:, None])
            and np.all(~valid | ((choice >= first[:, None, None]) & (choice < (first + size)[:, None, None])))
            and np.all(np.isfinite(offset[arm]))
            and offset[arm].min() >= 0,
            "wrong sampled choices",
        )
        order = np.sort(choice, axis=-1)
        require(not np.any((order[:, :, 1:] == order[:, :, :-1]) & (order[:, :, 1:] >= 0)), "repeat draw")
        used[choice] = True
        counts.append(
            dict(
                choices=int(valid.sum()),
                positive_correction=float(offset[arm, answers >= 0, :, 0].mean()),
                all_correction=float(offset[arm][valid].mean()),
                max=float(offset[arm].max()),
            )
        )
    selected = np.flatnonzero(used[:-1]).astype(np.int32)
    index = np.full(len(used), -1, np.int32)
    index[selected] = np.arange(len(selected), dtype=np.int32)
    index[-1] = len(selected)
    stats = dict(
        union=len(selected),
        indexed=int((answers >= 0).sum()),
        small=int(((answers >= 0) & (size <= K)).sum()),
        draws=counts,
        profile=after - before,
        sampling=perf_counter() - after,
        owners=sha(bank.owners),
    )
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        files = {}
        for name, array in (("slots", selected), ("index", index[slots]), ("offset", offset)):
            path = stage / name
            array.tofile(path)
            path.chmod(0o400)
            files[name] = digest(path)
            require(files[name] == sha(array), "physical publication")
        require(proof == contract() and not BANK.exists(), "source drift or occupied")
        (stage / "receipt.json").write_text(
            json.dumps(dict(contract=proof, files=files, stats=stats), allow_nan=False, indent=2)
        )
        stage.rename(BANK)
    print("Bank", digest(BANK / "receipt.json"), stats, perf_counter() - start)


if __name__ == "__main__":
    with usage.Scope() as scope:
        build()
    print(usage.process(), scope.report())
