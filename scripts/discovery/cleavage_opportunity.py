"""Predict excess support from the physical opportunities of sibling drawings.

No outcome reader. The score release contains additive changes relative to
the archived physical arm at both offsets. All moment estimates used in a
candidate's correction exclude that candidate's measurements and scores.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import cleavage_audit as audit
from scripts.discovery import ion_bridge, ion_bridge_live, rel_live_inputs, transfer_exchange
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_cleavage_opportunity_20261212")
PINS = {
    "receiver": "1a72d7ba6ad30b664cbcf315fad861af16f295915038f7009f51b0a669ff730a",
    "historical": "44e2f838edd683ecb7d7381e08e0bbe1f00e14a294d53d39deb841cf8d5faf20",
}
ARMS = (
    "cuts",
    "rate",
    "positive",
    "loose",
    "within_formula",
    "saturated",
    "intensity",
    "information",
    "quality",
    "saturated_rate",
    "alias_normalized",
    "saturated_alias",
)
COUNTS = (
    "atoms",
    "cuts",
    "opportunities",
    "covered",
    "rare",
    "common",
    "unique",
    "sharp",
    "loose_hits",
    "ce_low",
    "ce_high",
    "ce_unknown",
    "repeated",
)
FIELDS = ("paired", "absence_only", "no_absence", "narrow", "uniform_alias")
PEAKS = 96


def contract(role):
    return dict(
        schema="casmi.discovery.cleavage-opportunity.v1",
        intervention=PINS[role],
        role=role,
        release=audit.binding(role),
        arms=list(ARMS),
        counts=list(COUNTS),
        sources={
            module.__name__: data.digest(module.__file__)
            for module in (audit, ion_bridge, ion_bridge_live, rel_live_inputs, transfer_exchange)
        },
        issuer=data.digest(__file__),
        allow_promotion=False,
    )


@njit(inline="always")
def linear(signal, exposure, own, n):
    # All three aggregate inputs refer only to other valid drawings here.
    return (own - exposure / n) * (signal / exposure) if exposure > 0 and n > 0 else 0.0


@njit(inline="always")
def saturated(count, total, own, n):
    if count <= 0 or total <= 0 or n <= 0:
        return 0.0
    return math.exp(-count / n) - math.exp(-count * (own / total))


@njit(inline="always")
def reliability(hit, mz, pmz):
    direct = hit[4] + 256 * int(hit[5])
    loss = hit[6] + 256 * int(hit[7])
    direct = direct if direct < 32768 else direct - 65536.0
    loss = loss if loss < 32768 else loss - 65536.0
    v = 10000.0 + 0.25 * mz * mz
    w = v + 10000.0 + 0.25 * pmz * pmz
    return max(v / (v + direct * direct), w / (w + loss * loss))


@njit(cache=True)
def compute(idx, atom, cuts, values, off, hits, formula, z):
    """Linear memory in offered positions plus 96 floats per peak workspace."""
    n, k = idx.shape
    count = np.zeros((n, k, len(COUNTS)), np.uint16)
    out = np.zeros((n, k, len(ARMS)), np.float32)
    freq = np.empty(PEAKS, np.int32)
    quality = np.empty(PEAKS, np.float64)
    power = np.empty(PEAKS, np.float64)
    energy = np.empty(PEAKS, np.float64)
    repeat = np.empty(PEAKS, np.bool_)
    support = np.empty((k, PEAKS), np.float64)
    present = np.empty(PEAKS, np.int32)
    for i in range(n):
        support.fill(0.0)
        freq.fill(0)
        quality.fill(0.0)
        sc = sr = sp = sz = sd = sa = 0.0
        noffer = 0
        for j in range(k):
            sid = idx[i, j]
            if sid == 0:
                continue
            noffer += 1
            c = cuts[sid]
            count[i, j, 0] = atom[sid]
            count[i, j, 1] = c
            start = off[i * k + j]
            end = off[i * k + j + 1]
            if end - start > 65535:
                raise ValueError("event count overflow")
            count[i, j, 2] = end - start
            sc += c
            sr -= z[i, j, 1]
            sp += z[i, j, 2]
            sz += z[i, j, 0]
            sd += z[i, j, 0] - z[i, j, 3]
            sa += z[i, j, 4]
            for e in range(start, end):
                peak = hits[e, 0]
                m = values[i, peak]
                r = reliability(hits[e], m[0], m[2])
                if not support[j, peak]:
                    freq[peak] += 1
                    count[i, j, 3] += 1
                if r > support[j, peak]:
                    quality[peak] += r - support[j, peak]
                    support[j, peak] = r
        p = 0
        for a in range(PEAKS):
            if not freq[a]:
                continue
            present[p] = a
            p += 1
            m = values[i, a]
            power[a] = math.sqrt(m[3])
            energy[a] = -1.0
            if m[8] > 0:
                total = 0.0
                for e in range(int(m[8])):
                    total += m[e + 10]
                energy[a] = total / m[8]
            repeat[a] = False
            for b in range(PEAKS):
                if (
                    values[i, b, 0] > 0
                    and m[5] != values[i, b, 5]
                    and m[6] == values[i, b, 6]
                    and abs(m[0] - values[i, b, 0]) <= max(0.002, m[0] * 5e-6)
                ):
                    repeat[a] = True
                    break
        for j in range(k):
            sid = idx[i, j]
            if sid == 0:
                continue
            m = noffer - 1
            c = cuts[sid]
            r = -z[i, j, 1]
            others = sc - c
            other_rate = sr - r
            signal = sz - z[i, j, 0]
            out[i, j, 0] = -linear(signal, others, c, m)
            out[i, j, 1] = -linear(signal, other_rate, r, m)
            out[i, j, 2] = -linear(sp - z[i, j, 2], others, c, m)
            out[i, j, 3] = -linear(sd - (z[i, j, 0] - z[i, j, 3]), others, c, m)
            if formula[i, j] == 0:
                out[i, j, 4] = out[i, j, 0]
            elif formula[i, j] > 0:
                sf = cf = 0.0
                nf = 0
                for alt in range(k):
                    if alt != j and formula[i, j] == formula[i, alt] and idx[i, alt] != 0:
                        sf += z[i, alt, 0]
                        cf += cuts[idx[i, alt]]
                        nf += 1
                out[i, j, 4] = -linear(sf, cf, c, nf)
            all_mass = power_mass = info_mass = quality_mass = 0.0
            all_delta = power_delta = info_delta = quality_delta = rate_delta = 0.0
            for a0 in range(p):
                a = present[a0]
                hit = support[j, a]
                h = freq[a] - int(hit > 0)
                if hit > 0:
                    if h == 0:
                        count[i, j, 6] += 1
                    if h * 10 <= m:
                        count[i, j, 4] += 1
                    if 2 * h >= m and m:
                        count[i, j, 5] += 1
                    if hit >= 0.5:
                        count[i, j, 7] += 1
                    else:
                        count[i, j, 8] += 1
                    if energy[a] < 0:
                        count[i, j, 11] += 1
                    elif energy[a] < 40.0:
                        count[i, j, 9] += 1
                    else:
                        count[i, j, 10] += 1
                    if repeat[a]:
                        count[i, j, 12] += 1
                if not h:
                    continue
                info = math.log((m + 1.0) / (h + 1.0))
                sharp = quality[a] - hit
                # Other candidate frequencies, exactly excluding this candidate.
                change = saturated(h, others, c, m)
                all_delta += change
                power_delta += power[a] * change
                info_delta += info * change
                quality_delta += saturated(sharp, others, c, m)
                rate_delta += saturated(h, other_rate, r, m)
                all_mass += h
                power_mass += h * power[a]
                info_mass += h * info
                quality_mass += sharp
            if all_mass:
                out[i, j, 5] = -all_delta * signal / all_mass
                out[i, j, 9] = -rate_delta * signal / all_mass
            if power_mass:
                out[i, j, 6] = -power_delta * signal / power_mass
            if info_mass:
                out[i, j, 7] = -info_delta * signal / info_mass
            if quality_mass:
                out[i, j, 8] = -quality_delta * signal / quality_mass
            out[i, j, 10] = z[i, j, 4] - z[i, j, 0]
            out[i, j, 11] = out[i, j, 10] - (all_delta * (sa - z[i, j, 4]) / all_mass if all_mass else 0.0)
    return out, count


def formula_codes(role, valid, menu):
    if role == "receiver":
        return np.zeros(valid.shape, np.int32)
    history = rel_live_inputs.load(menu)
    selected = history.selected()
    require(np.array_equal(valid, selected >= 0), "unaligned historical formula")
    values = transfer_exchange.historical_formula(history, selected)
    codes = np.unique(values, return_inverse=True)[1].reshape(valid.shape)
    return np.where(values == "", -1, codes + 1).astype(np.int32)


def run(role, profile, scope):
    root = ROOT / role
    require(profile or (not root.exists() and not root.is_symlink()), "already issued")
    started = perf_counter()
    proof = contract(role)
    _, base, tape, rows, _ = audit.read(role, PINS[role])
    bridge = ion_bridge.load(role) if role == "receiver" else ion_bridge_live.load()
    valid = bridge.index != 0
    require(
        bridge.menu == base.menu == tape.menu
        and bridge.sha256 == proof["release"]["inputs"]["bridges"]
        and np.array_equal(valid, np.isfinite(base.transfer)),
        "unsigned axis",
    )
    formula = formula_codes(role, valid, base.menu)
    ix = [audit.ARMS.index(k) for k in FIELDS]
    atoms = bridge.whole[:, 5].astype(np.int32)
    lengths = np.diff(bridge.cut_off)
    loaded = perf_counter() - started
    n, width = valid.shape
    slices = [slice(j, j + 160) for j in np.linspace(0, n - 160, 8, dtype=int)] if profile else [slice(0, n)]
    summary = []
    for s in slices:
        before = perf_counter()
        z = np.ascontiguousarray(rows[ix, s].transpose(1, 2, 0))
        first = s.start * width
        end = s.stop * width
        change, counts = compute(
            bridge.index[s],
            atoms,
            lengths,
            bridge.values[s],
            bridge.hit_off[first : end + 1],
            bridge.hits,
            formula[s],
            z,
        )
        require(
            np.isfinite(change).all() and not change[~valid[s]].any() and not counts[~valid[s]].any(),
            "wrong coverage",
        )
        for name, j in (("cuts", 1), ("events", 2), ("covered", 3), ("repeated", 12)):
            field = {"covered": "peaks"}.get(name, name)
            ref = rows[len(audit.ARMS) + audit.COUNTS.index(field), s]
            require(np.array_equal(ref, counts[:, :, j]), f"incorrect {field}")
        require(np.array_equal(counts[:, :, 3], counts[:, :, 7] + counts[:, :, 8]), "unclassified residuals")
        summary.append(dict(owners=len(z), positions=int(valid[s].sum()), seconds=perf_counter() - before))
    print(role, "loaded", loaded, "blocks", summary, usage.process(), flush=True)
    require(proof == contract(role), "sources changed")
    if profile:
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as temp:
        d = Path(temp) / "issued"
        d.mkdir()
        files = {}
        for name, x in (("counts", counts), ("change", change)):
            values = x.transpose(2, 0, 1).copy()
            files[name] = data.sha(values)
            values.tofile(d / name)
        doc = dict(
            binding=proof,
            shape=list(valid.shape),
            files=files,
            loaded=loaded,
            summary=summary,
            scope=scope.report(),
            process=usage.process(),
        )
        (d / "issue.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        d.rename(root)
    print("Issued", role, data.digest(root / "issue.json"), scope.report(), usage.process(), flush=True)


def read(role, pin):
    root = ROOT / role
    receipt = root / "issue.json"
    require(
        root.absolute() == root.resolve()
        and {x.name for x in root.iterdir()} == {"issue.json", "counts", "change"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir())
        and data.digest(receipt) == pin,
        "altered opportunity release",
    )
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"] == contract(role), "wrong exposure contract")
    n, k = doc["shape"]

    def get(name, dtype, length):
        path = root / name
        require(
            data.digest(path) == doc["files"][name]
            and path.stat().st_size == length * n * k * np.dtype(dtype).itemsize,
            "altered tape",
        )
        return np.memmap(path, dtype=dtype, mode="r", shape=(length, n, k))

    return doc, get("change", "<f4", len(ARMS)), get("counts", "<u2", len(COUNTS))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["profile", "issue"])
    p.add_argument("--role", choices=list(PINS))
    args = p.parse_args()
    with usage.Scope() as scope:
        for role in [args.role] if args.role else (["receiver"] if args.mode == "profile" else list(PINS)):
            run(role, args.mode == "profile", scope)
