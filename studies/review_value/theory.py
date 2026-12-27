"""Exact finite examples for theory.md. No fitted models, data access or scoring pipeline."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

type Exact = int | Fraction


def _rational(value: Exact) -> Fraction:
    if type(value) not in (int, Fraction):
        raise ValueError("Use an integer or Fraction for exact calculations")
    return Fraction(value)


def allocate(
    gains: Sequence[Exact],
    budget: Exact,
    *,
    costs: Sequence[Exact] | None = None,
    at_most: bool = False,
) -> tuple[Fraction, ...]:
    """Marginal selection probabilities for a *total* budget on equal-weight valid cases.

    Costs are positive expected increments known at the decision point. Equal ratios
    share a common selection probability. By default spend exactly the stated budget.
    Under an upper bound leave zero and negative gains unselected.
    """
    remaining = _rational(budget)
    prices = tuple(map(_rational, costs)) if costs is not None else (Fraction(1),) * len(gains)
    if len(prices) != len(gains) or any(price <= 0 for price in prices):
        raise ValueError("Need one positive cost per case")
    if remaining < 0 or (not at_most and remaining > sum(prices)):
        raise ValueError("Infeasible budget")
    levels: dict[Fraction, list[int]] = {}
    for index, (gain, price) in enumerate(zip(gains, prices, strict=True)):
        levels.setdefault(_rational(gain) / price, []).append(index)
    result = [Fraction(0)] * len(gains)
    for ratio in sorted(levels, reverse=True):
        if remaining == 0 or (at_most and ratio <= 0):
            break
        block = levels[ratio]
        block_cost = sum(prices[i] for i in block)
        probability = min(Fraction(1), remaining / block_cost)
        for i in block:
            result[i] = probability
        remaining -= probability * block_cost
    return tuple(result)


@dataclass(frozen=True)
class Assignments:
    """Outcomes relative to one valid writer majority, counted across six permutations."""

    flips: int
    deferrals: int

    def __post_init__(self) -> None:
        if (
            type(self.flips) is not int
            or type(self.deferrals) is not int
            or min(self.flips, self.deferrals) < 0
            or self.flips + self.deferrals > 6
            or self.deferrals == 1
        ):
            raise ValueError("Impossible counts for a three-by-three review grid")

    def gain(self, *, writer_wrong: bool) -> Fraction:
        """Expected change in correct decisions when buying one distributed review."""
        if type(writer_wrong) is not bool:
            raise ValueError("Specify whether the valid writer majority was wrong")
        return Fraction(self.flips if writer_wrong else -self.flips - self.deferrals, 6)


def label_bounds(
    grids: Sequence[Assignments], weights: Sequence[Exact], errors: int
) -> tuple[Fraction, Fraction]:
    """Sharp extrema of a weighted *sum*, given exactly 'errors' wrong majorities.

    One free binary reference per input. Use a single writer and a single triple.
    Include any desired normalization in the signed, label-independent weights.
    """
    if type(errors) is not int or not 0 <= errors <= len(grids):
        raise ValueError("Infeasible writer error count")
    base = Fraction(0)
    increments = []
    for grid, weight in zip(grids, weights, strict=True):
        h = _rational(weight)
        base -= h * (grid.flips + grid.deferrals) / 6
        increments.append(h * (2 * grid.flips + grid.deferrals) / 6)
    increments.sort()
    return base + sum(increments[:errors]), base + sum(increments[len(grids) - errors :])
