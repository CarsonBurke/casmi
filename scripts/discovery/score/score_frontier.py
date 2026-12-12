from dataclasses import dataclass
from fractions import Fraction

F = Fraction


def _unit(value: Fraction) -> Fraction:
    if not 0 <= value <= 1:
        raise ValueError("expected a value in [0, 1]")
    return value


def score(reach: Fraction, ordering: Fraction) -> Fraction:
    return _unit(reach) * _unit(ordering)


@dataclass(frozen=True)
class Frontier:
    baseline: Fraction
    target: Fraction
    weight: Fraction

    def __post_init__(self) -> None:
        if not 0 < self.weight < 1 or not 0 <= self.baseline <= self.target <= 1:
            raise ValueError("need two nonempty groups and 0 <= baseline <= target <= 1")

    def member_needed(self, absent: Fraction) -> Fraction:
        return max(F(0), (self.target - self.weight * _unit(absent)) / (1 - self.weight))

    @property
    def absent_range(self) -> tuple[Fraction, Fraction]:
        w = self.weight
        return max(F(0), (self.baseline + w - 1) / w), min(F(1), self.baseline / w)

    @property
    def absent_gain(self) -> Fraction:
        return (self.target - self.baseline) / self.weight

    def absent_only(self) -> tuple[Fraction, Fraction] | None:
        low, high = self.absent_range
        upper = min(high, 1 - self.absent_gain)
        return (low, upper) if low <= upper else None

    def member_gain_bounds(self, cap: Fraction) -> tuple[Fraction, Fraction] | None:
        low, high = self.absent_range
        low = max(low, (self.target + self.weight - 1) / self.weight - _unit(cap))
        if low > high:
            return None

        def required(absent: Fraction) -> Fraction:
            residual = self.target - self.baseline - self.weight * min(cap, 1 - absent)
            return max(F(0), residual / (1 - self.weight))

        return required(low), required(high)


def table() -> str:
    def display(bounds: tuple[Fraction, Fraction] | None) -> str:
        return "impossible" if bounds is None else "–".join(f"{x:.4f}" for x in bounds)

    rows = [
        "| w | T | ΔA alone | Eligible A₀ | ΔM if ΔA ≤ .30 | ΔM if A₁ = 1 | M₁ if A₁ = .30 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    absent_final = score(F(3, 5), F(1, 2))
    for weight in (15, 25, 39):
        for target in (65, 70):
            f = Frontier(F(529, 1000), F(target, 100), F(weight, 100))
            rows.append(
                f"| {weight}% | {f.target:.2f} | {f.absent_gain:.4f} | {display(f.absent_only())} "
                f"| {display(f.member_gain_bounds(F(3, 10)))} "
                f"| {display(f.member_gain_bounds(F(1)))} | {f.member_needed(absent_final):.4f} |"
            )
    return "\n".join(rows)


if __name__ == "__main__":
    print(table())
