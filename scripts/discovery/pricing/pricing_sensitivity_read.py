"""Supply and uncertainty diagnostics from receipts 37708 and 37722, without owner access."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi import receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import pricing_sensitivity as calculator

ROOT = Path("data/tmp")
OUT = ROOT / "discovery_pricing_sensitivity_20261211/report.json"
PRICING = "e1f117d5d3895a2b1bc317df493f1c687c37bbcf9404f73a7f9c1f72349b045c"
CENSUS = "37e22e15e4a5a0c843fe4e2ee8e17c35025bfd77c6cd2d3c860768c1d345c9c5"
SLATE = "c564e246a23ce1e9e962bcd26ac325f42ae9565d9cfd014a3054ae0a367d5c91"
FIELDS = ("gross_gain", "gross_loss", "wins", "harms", "first_saved", "first_lost", "paid_saved", "paid_lost")
EPS = 1e-10


@dataclass(frozen=True)
class Cell:
    n: int
    retained: int
    totals: dict

    def __post_init__(self):
        z = self.totals
        require(
            0 <= self.retained <= self.n
            and all(np.isfinite(v) and -EPS <= v <= self.retained + EPS for v in z.values()),
            "invalid cell size or retained mass",
        )
        require(
            z["wins"] + z["harms"] <= self.retained
            and z["gross_gain"] <= z["wins"] + EPS
            and z["gross_loss"] <= z["harms"] + EPS
            and abs(z["both"] - z["direct"] - z["gross_gain"] + z["gross_loss"]) < EPS,
            "unbalanced or duplicated changes",
        )
        for key in ("paid", "first"):
            require(
                z["both_" + key] - z["direct_" + key] == z[key + "_saved"] - z[key + "_lost"],
                "broken transition counts",
            )

    @classmethod
    def read(cls, trial, label):
        group = trial["changes"][label]
        a = group["arms"]
        totals = {k: a["both"][k] for k in FIELDS}
        for name in ("direct", "both"):
            totals[name] = a[name]["rr"] * group["n"]
            for key in ("paid", "first"):
                totals[name + "_" + key] = a[name][key]
        return cls(group["n"], trial["attribution"].get(label, {}).get("n", 0), totals)

    def subtract(self, other):
        return Cell(
            self.n - other.n,
            self.retained - other.retained,
            {k: x - other.totals[k] for k, x in self.totals.items()},
        )

    @property
    def delta(self):
        return (self.totals["gross_gain"] - self.totals["gross_loss"]) / self.n

    def rates(self):
        require(self.n > 0, "empty response cell")
        return {
            **{k: x / self.n for k, x in self.totals.items()},
            "rr_change": self.delta,
            "missing": 1 - self.retained / self.n,
        }

    def split_missing(self):
        yield "retained", Cell(self.retained, self.retained, self.totals)
        if self.n > self.retained:
            yield "missing", Cell(self.n - self.retained, 0, dict.fromkeys(self.totals, 0))

    def describe(self):
        return dict(
            n=self.n, retained=self.retained, absent=self.n - self.retained, delta=self.delta, **self.totals
        )


def require_partition(parent, children):
    rest = parent
    for cell in children:
        rest = rest.subtract(cell)
    require(rest.n == 0, "incomplete partition")


def pressure(all_cases, exclusive):
    """All other changes stay frozen. Fractional RR changes do not assume a reachable policy."""
    rest = all_cases.subtract(exclusive)
    frac = exclusive.n / all_cases.n
    required = -rest.n * rest.delta / exclusive.n
    rate = exclusive.totals["direct"] / exclusive.n
    return dict(
        n=all_cases.n,
        observed_share=frac,
        exclusive=exclusive.describe(),
        rest=rest.describe(),
        net_if_exclusive_neutral=(1 - frac) * rest.delta,
        required_exclusive_delta=required,
        required_exclusive_rr=rate + required,
        feasible_in_score_range=(0 <= rate + required <= 1),
        max_if_perfect_exclusive=(1 - frac) * rest.delta + frac * (1 - rate),
        exclusive_share=calculator.crossing(rest.delta, exclusive.delta),
    )


def supply(trial, variant):
    receiving = trial["fits"]["enveda-180"]
    np_fit = trial["fits"]["enveda-np-examples"]
    cases = trial["changes"]
    prior = variant == "full"
    held_pos = 28
    np_pos = 4 if prior else 3
    require(
        receiving["train"] == (416 if prior else 410)
        and receiving["test"] == 300
        and receiving["purged"] == 129
        and np_fit["test"] == cases["library/enveda-np-examples"]["n"]
        and cases["writer_only"]["n"] == held_pos + np_pos
        and cases["np_writer_only"]["n"] == np_pos
        and cases["e180_writer_only"]["n"] == held_pos,
        "37722 counts do not reconcile",
    )
    # 37722 verified that none of the purged relatives in this split was an exclusive positive.
    p = np_pos / receiving["train"]
    q = held_pos / receiving["test"]
    return dict(
        train=receiving["train"],
        held=receiving["test"],
        purged=receiving["purged"],
        train_positives=np_pos,
        held_positives=held_pos,
        train_rate=p,
        held_rate=q,
        rate_ratio=q / p,
        odds_ratio=(q / (1 - q)) / (p / (1 - p)),
        enveda_positive_share=28 / (28 + np_pos),
        effective_source_count=(28 + np_pos) ** 2 / (28**2 + np_pos**2) if not prior else None,
    )


def composition(cells, p, fixed=None):
    require(all(v.n > 0 for v in cells.values()), "missing comparison support")
    rates = {k: c.rates() for k, c in cells.items()}
    nominal = calculator.mix(rates, p)
    interval = calculator.envelope([c.delta for c in cells.values()], [p[k] for k in cells], fixed)
    require(abs(nominal["rr_change"] - interval["reference"]) < EPS, "inconsistent reference")
    return dict(cells={k: c.describe() for k, c in cells.items()}, weights=p, point=nominal, bounds=interval)


def analyze(trial, libraries):
    def read(label):
        return Cell.read(trial, label)

    member, masked, writer = map(read, ("v13_C1C2", "c3", "writer_only"))
    whole = read("all")
    require_partition(whole, [member, masked])
    membershared = read("member_shared")
    require(
        membershared.n == membershared.retained and "member_writer_only" not in trial["changes"],
        "unexpected member channels",
    )
    roles = {"member/shared": membershared}
    for role, cell in member.subtract(membershared).split_missing():
        roles["member/" + role] = cell
    sources = {"np": read("NP97"), "e180": read("masked_e180")}
    require_partition(masked, sources.values())
    exclusive = {k: read(k + "_writer_only") for k in sources}
    require_partition(writer, exclusive.values())
    for k, source in sources.items():
        shared = read(k + "_shared")
        added = exclusive[k]
        require(shared.n == shared.retained and added.n == added.retained, "misclassified role")
        roles[k + "/writer"] = added
        roles[k + "/shared"] = shared
        for role, cell in source.subtract(shared).subtract(added).split_missing():
            roles[k + "/" + role] = cell
    require_partition(whole, roles.values())
    # No owner-level claim equating a library to a masked pool. These are alternative partitions.
    library = {"library/" + k: read("library/" + k) for k in libraries}
    require_partition(whole, library.values())
    for k, row in libraries.items():
        require(library["library/" + k].n == row["masked"] + row["members"], "wrong library counts")
    require(sum(v["masked"] for v in libraries.values()) == masked.n, "wrong class totals")
    by_library = composition(library, {k: v.n / whole.n for k, v in library.items()})
    class_member = np.array([k.startswith("member/") for k in roles])
    weights = {
        k: v.n * (0.85 / member.n if k.startswith("member/") else 0.15 / masked.n) for k, v in roles.items()
    }
    by_role = composition(roles, weights, class_member)
    nominal = by_role["point"]
    for arm in ("direct", "both"):
        require(abs(nominal[arm] - trial["scores"]["exact"][arm]) < EPS, "fails published exact RR")
    threshold = calculator.crossing(member.delta, masked.delta)
    q = sources["e180"].n / masked.n
    r = writer.n / masked.n
    t = exclusive["e180"].n / masked.n
    cells = calculator.MaskedPools(
        sources["np"].subtract(exclusive["np"]).delta,
        exclusive["np"].delta,
        sources["e180"].subtract(exclusive["e180"]).delta,
        exclusive["e180"].delta,
    )
    require(abs(cells.effect(q, r, t) - masked.delta) < EPS, "wrong source-role table")

    def mixed(d):
        return 0.85 * member.delta + 0.15 * d

    other = masked.subtract(writer)
    return dict(
        whole=whole.describe(),
        members=member.describe(),
        masked=masked.describe(),
        pressure={
            "all": pressure(masked, writer),
            **{k: pressure(v, exclusive[k]) for k, v in sources.items()},
        },
        break_even=dict(
            masked=threshold,
            e180_at_15=calculator.crossing(mixed(sources["np"].delta), mixed(sources["e180"].delta)),
            writer_at_15=calculator.crossing(mixed(other.delta), mixed(writer.delta)),
            gross_gain_retention=nominal["gross_loss"] / nominal["gross_gain"],
        ),
        scenario=dict(
            member_effect=member.delta,
            enveda=q,
            writer=r,
            joint=t,
            rates=vars(cells),
            fixed_marginals=cells.bounds(member.delta, 0.15, q, r),
        ),
        role_mix=by_role,
        library_mix=by_library,
    )


def run():
    census_path = Path("docs/experiments/2026-12-11_discovery_free-pricing.md")
    marker = "### 2026-12-11 · Support census 37722\n"
    section = census_path.read_text().split(marker, 1)[1].split("\n###", 1)[0].strip()
    require(hashlib.sha256(section.encode()).hexdigest() == CENSUS, "changed 37722 support account")
    log = json.loads(checked(ROOT / "discovery_free_pricing_20261211/receipt.json", PRICING).read_bytes())
    pop = json.loads(checked(ROOT / "v34_slate_controls_20261211/report.json", SLATE).read_bytes())
    require(
        log["primary"] == "refit/libraries/both - direct/exact"
        and log["allow_promotion"] is False
        and pop["allow_promotion"] is False,
        "unexpected comparison",
    )
    result = {}
    for variant, trial in log["trials"].items():
        libs = pop[variant]["libraries"]
        result[variant] = dict(
            supply=supply(trial["libraries"], variant),
            library_counts=libs,
            splits={split: analyze(table, libs) for split, table in trial.items()},
        )
    return result


def main():
    require(not OUT.exists(), "refusing to overwrite a sensitivity report")
    with usage.Scope(whole=True) as scope:
        result = run()
    doc = dict(
        schema="casmi.discovery.pricing-sensitivity.v1",
        allow_promotion=False,
        source=dict(aggregate=PRICING, census_record_section=CENSUS, library_counts=SLATE),
        comparison="Both minus Direct, refit/library primary. Conditional means are fixed.",
        code=[receipt.file_digest(Path(code)) for code in (__file__, calculator.__file__)],
        results=result,
        scope=scope.report(),
        usage=usage.process(),
    )
    json.dumps(doc, allow_nan=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(OUT, doc)
    print(receipt.file_digest(OUT), doc["scope"], doc["usage"])
    print(result["refit"]["splits"]["libraries"]["break_even"])


if __name__ == "__main__":
    main()
