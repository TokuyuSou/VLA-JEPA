"""Precharged skip scheduling shared by closed-loop evaluation and tests."""

from __future__ import annotations

import math
from fractions import Fraction


class PrechargedStepWeightedSkipPolicy:
    """Evenly distribute local decisions while accounting for block lengths.

    This is the step-weighted error-diffusion scheduler used by Isaac-GR00T's
    closed loop.  ``precharge=True`` charges the mandatory first cloud block to
    the requested budget.  Call :meth:`decide` only when a local transition is
    actually available; the first decision of an episode is therefore handled
    as cloud by the caller and does not advance this scheduler.
    """

    def __init__(
        self,
        skip_rate: float | str | Fraction,
        cloud_horizon: int = 7,
        local_horizon: int = 7,
        precharge: bool = True,
        max_denominator: int = 1000,
    ) -> None:
        rate = (
            skip_rate.limit_denominator(max_denominator)
            if isinstance(skip_rate, Fraction)
            else Fraction(float(skip_rate)).limit_denominator(max_denominator)
        )
        if not 0 <= rate <= 1:
            raise ValueError(f"skip_rate must be in [0, 1], got {skip_rate}")
        if cloud_horizon <= 0 or local_horizon <= 0:
            raise ValueError("cloud_horizon and local_horizon must be positive")

        common = math.gcd(cloud_horizon, local_horizon)
        self.rate = rate
        self.cloud_units = cloud_horizon // common
        self.local_units = local_horizon // common
        self.precharge = bool(precharge)
        self.reset()

    def reset(self) -> None:
        self.accumulator = self.rate.numerator * self.cloud_units if self.precharge else 0
        self.decisions = 0
        self.local_decisions = 0

    def decide(self) -> bool:
        """Return ``True`` for local/skip and ``False`` for cloud/exact."""

        numerator = self.rate.numerator
        denominator = self.rate.denominator
        self.accumulator += numerator * self.local_units
        use_local = self.accumulator >= denominator * self.local_units
        if use_local:
            self.accumulator -= denominator * self.local_units
            self.local_decisions += 1
        else:
            self.accumulator += numerator * (self.cloud_units - self.local_units)
        self.decisions += 1
        return use_local

    @property
    def requested_rate(self) -> float:
        return float(self.rate)
