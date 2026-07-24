"""Fast invariants for the precharged closed-loop schedule."""

from __future__ import annotations

import json

from .closed_loop import PrechargedStepWeightedSkipPolicy


def sequence(rate: float, decisions: int, cloud_horizon: int = 7, local_horizon: int = 7):
    policy = PrechargedStepWeightedSkipPolicy(rate, cloud_horizon, local_horizon, precharge=True)
    # The mandatory first exact query is outside decide().
    return ["exact"] + ["local" if policy.decide() else "exact" for _ in range(decisions - 1)]


def main() -> None:
    assert sequence(0.0, 6) == ["exact"] * 6
    assert sequence(0.5, 6) == ["exact", "local", "exact", "local", "exact", "local"]
    assert sequence(1.0, 6) == ["exact", "local", "local", "local", "local", "local"]

    unequal = sequence(0.5, 7, cloud_horizon=14, local_horizon=7)
    assert unequal == ["exact", "local", "local", "exact", "local", "local", "exact"]

    policy = PrechargedStepWeightedSkipPolicy("0.3")
    generated = sequence(0.3, 1000)
    local_steps = generated.count("local") * 7
    assert abs(local_steps / (len(generated) * 7) - 0.3) <= 1 / len(generated)
    assert policy.decisions == 0  # construction/reset itself does not consume a decision

    print(json.dumps({"status": "ok", "rate_0.5": sequence(0.5, 8), "unequal": unequal}, indent=2))


if __name__ == "__main__":
    main()
