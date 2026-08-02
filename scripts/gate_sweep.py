#!/usr/bin/env python3
"""What the validation gate costs.

A gate discards the largest innovations, so accepted innovations are a truncated
sample. Two consequences, both measured here across gate probability:

  * NIS reads low. The naive reference of 1.0 flags a *correct* filter; the
    truncated chi-square mean is the right one and is exact, since both the
    threshold and the measurement dimension are known.
  * NEES rises. The correction fixes the innovation baseline and **not**
    state-space consistency, because the state estimate is conditioned on the
    same selection event.

    python3 scripts/gate_sweep.py [--runs N]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from kf2 import Scenario, evaluate, run_monte_carlo  # noqa: E402
from kf2.config import replace  # noqa: E402
from kf2.montecarlo import nis_reference  # noqa: E402

GATE_GRID = (0.9999, 0.999, 0.997, 0.99, 0.95, 0.90)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--p0", type=float, default=300.0)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results"))
    a = ap.parse_args()

    base = replace(Scenario(name="gate", mc_runs=a.runs, steps=a.steps), p0_pos=a.p0)
    rows = []
    print(f"{a.runs} runs x {a.steps} steps, p0_pos {a.p0:.0f} m, EKF\n")
    header = (
        f"{'gate':>8} {'accepted':>9} | {'NIS':>7} {'trunc ref':>10} {'naive':>7} "
        f"| {'NEES':>8} | {'loss':>6}"
    )
    print(header)
    print("-" * len(header))

    for gp in GATE_GRID:
        sc = replace(base, gate_prob=gp)
        mc = run_monte_carlo(sc, estimator="ekf")
        rep = evaluate(mc)
        nees = next(c for c in rep.consistency.criteria if c.name.startswith("NEES bias"))
        nis = next(c for c in rep.consistency.criteria if c.name.startswith("NIS bias"))
        ref = nis_reference(sc)
        accepted = float(mc.accepted[:, 1:].mean())

        rows.append(
            dict(
                gate_prob=gp, accepted=accepted,
                nis=nis.statistic, nis_lo=nis.ci_lo, nis_hi=nis.ci_hi,
                nis_truncated_ref=ref, nis_naive_ref=1.0,
                nees=nees.statistic, nees_lo=nees.ci_lo, nees_hi=nees.ci_hi,
                nees_res=nees.resolution,
                track_loss=rep.robustness.divergence_rate,
                n_runs=nees.n_samples,
            )
        )
        print(
            f"{gp:8.4f} {accepted:9.4f} | {nis.statistic:7.3f} {ref:10.4f} {1.0:7.1f} "
            f"| {nees.statistic:8.3f} | {100 * rep.robustness.divergence_rate:5.1f}%",
            flush=True,
        )

    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "gate_sweep.json"
    path.write_text(json.dumps({"scenario": base.to_dict(), "rows": rows}, indent=2) + "\n")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
