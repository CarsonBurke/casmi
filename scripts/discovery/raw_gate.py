"""Count exact raw formula windows and the conditional reach they preserve on TRAIN."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import chem, usage
from casmi.retrieval.precursor_hypotheses import _elem_filter_mask, generate_precursor_hypotheses
from casmi.v32.input import _cluster_neutral_masses
from scripts.discovery import catalogue_replay, energy_moments, panel_nested, panel_spectra
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import refit_catalogue_build as groups
from scripts.discovery import unified_grade as judge
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_raw_gate_20261212")
CONTROL = "f8ac576d5ef630bbd60d275875b8b9a6c79bf880ac313d07d29fa14811798f8d"
DISCOVERY = "bd7e499dce20b7f53c50d88c287b79340b01b137dcd0d5a54c291546a046280b"
MASS_PIN = "57b1a95e26b7379ce9723445263d67caa7ec372e78fc775a47134f2162c3e6c8"


@dataclass(frozen=True)
class Grid:
    mass: np.ndarray
    reps: np.ndarray
    formula: np.ndarray

    @classmethod
    def load(cls):
        path = judge.verified(groups.ISO / "group_mass.npy", MASS_PIN)
        grid = cls(np.load(path, mmap_mode="r"), groups._read("group_rep"), groups._read("group_formula"))
        require(
            len(grid.mass) == len(grid.reps) == len(grid.formula)
            and (np.diff(grid.mass) >= 0).all()
            and (grid.reps > 0).all()
            and grid.reps.sum() == 90446124,
            "bad catalogue",
        )
        return grid


def observations():
    """Keep complete declared receiver bags, without target or prior access."""
    rows = panel_nested.Plan().rows(0)
    require(grammar.sha(rows) == energy_moments.RECEIVER_PAIRS, "wrong acquisition roster")
    owners = np.unique(rows[:, 1])
    seen = []
    measured = []
    for block in panel_spectra.TrainingSpectra():
        selected = np.isin(block.owners, owners, assume_unique=True)
        use = np.repeat(selected, np.diff(block.owner_offsets))
        seen.append(np.column_stack((block.scan[use], block.mol_id[use])))
        ions = [chem.parse_adduct(x) for x in block._vocab]
        require(all(a and a.charge and a.n_mol == 1 for a in ions), "invalid declared carrier")
        scale = np.array([abs(a.charge) for a in ions])
        delta = np.array([a.neutral_mass(0.0) for a in ions])
        totals = np.add.reduceat(block.intensity, block.peak_off[:-1], dtype=np.float64)
        for i in np.flatnonzero(selected):
            sl = slice(*block.owner_offsets[i : i + 2])
            pmz = block.precursor_mz[sl]
            ad = block.adduct_id[sl]
            mass = scale[ad] * pmz + delta[ad]
            require(np.isfinite(mass).all() and (mass > 1).all(), "invalid measured neutral")
            forms = np.unique(ad)

            def priority(k, vocab=block._vocab, observations=ad, total=totals[sl]):
                name = vocab[k]
                return (
                    name == "[M+H]+",
                    name == "[M-H]-",
                    int((observations == k).sum()),
                    float(total[observations == k].sum()),
                    name,
                )

            key = max(forms, key=priority)
            primary = block._vocab[key]
            clusters = _cluster_neutral_masses(mass)
            measured.append(
                (
                    int(block.owners[i]),
                    float(np.median(pmz[ad == key])),
                    primary,
                    clusters,
                    tuple(map(float, mass)),
                    len(forms),
                    bool(block.high_res[sl].all()),
                )
            )
    seen = np.concatenate(seen)
    require(
        np.array_equal(seen[np.argsort(seen[:, 0])], rows)
        and np.array_equal(owners, [x[0] for x in measured]),
        "missing receiver acquisitions",
    )
    return owners, measured


def windows(grid, centers, ppm=20, floor=0.004):
    """Return sorted packed (owner, group) codes and best standardized mass distance."""
    owners, x, filters = zip(*centers, strict=True)
    x = np.asarray(x)
    tolerance = np.maximum(x * ppm * 1e-6, floor)
    lo = np.searchsorted(grid.mass, x - tolerance)
    hi = np.searchsorted(grid.mass, x + tolerance, side="right")
    lengths = hi - lo
    idx = np.repeat(np.arange(len(x)), lengths)
    addr = np.arange(len(idx)) + (hi - lengths.cumsum())[idx]
    if any(filters):
        labels = np.array(filters, dtype=object)
        keep = np.ones(len(idx), bool)
        for name in ("c10", "c20", "hal"):
            sel = (labels == name)[idx]
            keep[sel] = _elem_filter_mask(grid.formula[addr[sel]], name)
        require(set(filters) <= {None, "c10", "c20", "hal"}, "unknown element rule")
        addr, idx = addr[keep], idx[keep]
    raw = np.asarray(owners)[idx] * len(grid.mass) + addr
    unique, inverse = np.unique(raw, return_inverse=True)
    distance = np.full(len(unique), np.inf)
    np.minimum.at(
        distance, inverse.ravel(), np.abs(grid.mass[addr] - x[idx]) / np.maximum(x[idx] * 3e-6, 0.001)
    )
    return unique, distance


def heads(code, cost, n):
    """Give 1-based ranks, with catalogue order breaking exact mass ties."""
    bag = code // n
    order = np.lexsort((code, cost, bag))
    start = np.flatnonzero(np.r_[True, np.diff(bag[order]) != 0])
    rank = np.empty(len(order), np.int32)
    rank[order] = np.arange(len(order)) + 1 - np.repeat(start, np.diff(np.r_[start, len(order)]))
    return rank


def issue(grid, measured):
    all_scans = []
    clusters = []
    main = []
    proposed = []
    for i, (_, pmz, ion, centers, scan, _, _) in enumerate(measured):
        all_scans.extend((i, m, None) for m in sorted(set(scan)))
        main.append((i, centers[0], None))
        clusters.extend((i, m, None) for m in centers)
        hs = generate_precursor_hypotheses(
            neutral_mass=centers[0], precursor_mz=pmz, adduct=ion, neutral_mass_clusters=centers
        )
        proposed.extend((i, h.neutral_mass, h.elem_filter) for h in hs)
    codes, err = windows(grid, clusters)
    n = len(grid.mass)
    out = {
        "main": windows(grid, main)[0],
        "clusters": codes,
        "narrow": windows(grid, clusters, 5, 0.001)[0],
        "scans": windows(grid, all_scans)[0],
        "policy": windows(grid, proposed)[0],
    }
    for name, cost in (("near", err), ("size", 0.5 * err**2 - np.log(grid.reps[codes % n].astype(float)))):
        order = heads(codes, cost, n)
        for k in (1, 3, 5):
            out[f"{name}{k}"] = codes[order <= k]
    return out


def outcomes(owners):
    from scripts.discovery import join_decisions

    bank = catalogue_replay.load()
    require(np.array_equal(bank.owners, owners), "different test roster")
    answer, _, family = catalogue_replay.receiver(bank)
    truth = groups._read("group_off")
    g = np.searchsorted(truth, bank.rep_start)
    require(np.array_equal(truth[g], bank.rep_start), "bad ordinal")
    _, counts, _ = join_decisions.control(CONTROL, len(owners))
    credit = judge.credit(counts[:, 0])
    root = join_decisions.ROOT
    proof = json.loads(judge.verified(root / "grade.json", DISCOVERY).read_bytes())
    selection = judge.sample(owners, answer < 0)
    recovered = np.zeros(len(owners), bool)
    with np.load(judge.verified(root / "decisions.npz", proof["decisions_sha"]), allow_pickle=False) as f:
        require(
            np.array_equal(f["owners"], owners[selection])
            and np.array_equal(f["family"], family[selection])
            and np.array_equal(f["missing"], answer[selection] < 0),
            "wrong discovery role",
        )
        x = proof["treatments"].index("live_structure")
        recovered[selection] = f["audit"][:, x, proof["audit"].index("exact")] > 0
    recovered &= answer < 0
    require(recovered.sum() == 260 and (answer < 0).sum() == 446, "bad discovery addresses")
    return bank, g[bank.group], answer >= 0, credit, recovered


def evaluate(grid, owners, bags, policies):
    bank, target, known, credit, recovered = outcomes(owners)
    require(
        np.array_equal(grid.formula[target], bank.formula[bank.group])
        and np.array_equal(grid.reps[target], np.diff(bank.off)[bank.group]),
        "wrong group index",
    )
    x = grid.mass[target]
    n = len(grid.mass)
    q = np.arange(len(owners))
    packed = q * n + target
    policies["supplied"] = packed
    eligible = {}
    rows = {}
    for name, codes in policies.items():
        keep = np.isin(packed, codes, assume_unique=True)
        eligible[name] = keep
        width = grid.reps[codes % n]
        owned = codes // n
        cost = np.bincount(owned, weights=width, minlength=len(owners))
        counts = np.bincount(owned, minlength=len(owners))
        rows[name] = dict(
            formulas=int(keep.sum()),
            indexed=int((keep & known).sum()),
            writer=int((keep & recovered).sum()),
            ceiling=float(np.mean(keep & (known | recovered))),
            credit=(credit * keep[:, None]).mean(0).tolist(),
            groups=len(codes),
            slots=int(width.sum()),
            group_percentiles=np.percentile(counts, [0, 10, 50, 90, 99, 100]).tolist(),
            slot_percentiles=np.percentile(cost, [0, 10, 50, 90, 99, 100]).tolist(),
            small=int((width < 16).sum()),
            empty=int((cost == 0).sum()),
        )
    residual = np.asarray([min(abs(m - x[i]) for m in bag[3]) for i, bag in enumerate(bags)])
    error = np.abs(residual / x) * 1e6
    clusters = np.asarray([len(b[3]) for b in bags])
    adducts = np.asarray([b[5] for b in bags])
    scans = np.asarray([len(b[4]) for b in bags])
    high = np.asarray([b[6] for b in bags])
    masks = {
        "all": q >= 0,
        "one_scan": scans == 1,
        "multi_scan": scans > 1,
        "multi_adduct": adducts > 1,
        "multi_cluster": clusters > 1,
        "all_high": high,
        "some_low": ~high,
        "absent": ~known,
        "writer": recovered,
        "exact_1uda": residual <= 1e-6,
        "over_10ppm": error > 10,
        "near_miss": ~eligible["near1"] & eligible["clusters"],
        "prior_loses": eligible["near1"] & ~eligible["size1"],
        "prior_wins": ~eligible["near1"] & eligible["size1"],
        "alt_adds": eligible["policy"] & ~eligible["clusters"],
        "alt_loses": ~eligible["policy"] & eligible["clusters"],
        "scan_adds": eligible["scans"] & ~eligible["clusters"],
        "narrow_loses": eligible["clusters"] & ~eligible["narrow"],
        "outside": ~eligible["policy"],
    }
    cells = {}
    examples = {}
    for name, mask in masks.items():
        cells[name] = dict(
            n=int(mask.sum()),
            indexed=int((known & mask).sum()),
            writer=int((recovered & mask).sum()),
            groups={k: int((mask & v).sum()) for k, v in eligible.items()},
            score=credit[mask].sum(0).tolist(),
        )
        if name in ("prior_loses", "prior_wins", "alt_loses", "alt_adds", "outside", "scan_adds"):
            examples[name] = []
            for i in np.flatnonzero(mask)[:3]:
                _, pmz, ion, centers, _, _, _ = bags[i]

                def candidate(j):
                    return [
                        chem.hill(dict(zip(chem.ELEMENTS, map(int, grid.formula[j]), strict=True))),
                        float(grid.mass[j]),
                        int(grid.reps[j]),
                    ]

                row = dict(
                    owner=int(owners[i]), pmz=pmz, ion=ion, clusters=centers[:4], target=candidate(target[i])
                )
                for policy in ("near1", "size1"):
                    a = policies[policy]
                    j = np.searchsorted(a, i * n)
                    if j < len(a) and a[j] // n == i:
                        row[policy] = candidate(a[j] % n)
                examples[name].append(row)
    return dict(
        policies=rows,
        cells=cells,
        examples=examples,
        abs_ppm=np.percentile(error, [10, 50, 90, 99, 100]).tolist(),
    )


def main():
    with usage.Scope() as scope:
        t = perf_counter()
        grid = Grid.load()
        owners, bags = observations()
        prep = perf_counter()
        policies = issue(grid, bags)
        hashes = {k: hashlib.sha256(v).hexdigest() for k, v in policies.items()}
        seal = perf_counter()
        print("Routes", hashes, flush=True)
        report = evaluate(grid, owners, bags, policies)
        finish = perf_counter()
    report.update(
        source=grammar.digest(__file__),
        policy_sha=hashes,
        roster=energy_moments.RECEIVER_PAIRS,
        control=CONTROL,
        discovery=DISCOVERY,
        mass=MASS_PIN,
        spectra=panel_spectra.RECEIPT_SHA,
        allow_promotion=False,
        scope=scope.report(),
        process=usage.process(),
        seconds=[prep - t, seal - prep, finish - seal],
    )
    ROOT.mkdir(exist_ok=False)
    grammar.stamp(ROOT / "grade.json", report)
    print(report["policies"], report["process"], report["scope"])


if __name__ == "__main__":
    main()
