#!/usr/bin/env python3
"""What does assuming a constant R cost?

In a real passive receiver, angular accuracy is set by SNR: it falls off with
range and drops further during a fade. Holding ``R`` fixed is a modelling
assumption, and this prices it.

Three filter configurations against identical data:

    true    the filter tracks the SNR it measures (realistic -- a receiver knows
            its own SNR, no ground truth needed)
    mean    one constant R, the RMS sigma over the nominal geometry
    best    one constant R, the best-case sigma. The optimistic choice.

Run at the benign ``p0_pos`` where the filter is otherwise consistent, so that
any NEES departure is attributable to the R assumption rather than to the
linearisation mechanism studied elsewhere.

    python3 scripts/snr_sweep.py [--runs N]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from kf2 import Scenario, datagen, evaluate, run_monte_carlo  # noqa: E402
from kf2.config import replace  # noqa: E402
from kf2.evaluation import survivor_mask  # noqa: E402
from kf2.snr import bearing_sigma_series, nominal_ranges  # noqa: E402

FADES_DB = (0.0, 3.0, 6.0, 10.0, 15.0)
ASSUMPTIONS = ("true", "mean", "best")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--p0", type=float, default=300.0)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results"))
    a = ap.parse_args()

    base = replace(
        Scenario(name="snr", mc_runs=a.runs, steps=a.steps), p0_pos=a.p0, snr_enabled=True
    )
    own = datagen.ownship_track(base)

    # Control: the same scenario with the SNR model off.
    off = evaluate(run_monte_carlo(replace(base, snr_enabled=False)))
    off_nees = next(c for c in off.consistency.criteria if c.name.startswith("NEES bias")).statistic
    print(f"{a.runs} runs x {a.steps} steps, p0_pos {a.p0:.0f} m, EKF")
    print(f"constant-R control (SNR model off): NEES {off_nees:.3f}\n")

    rows = []
    header = (
        f"{'fade dB':>8} {'sigma deg':>16} | "
        + " ".join(f"{k + '  NEES/NIS':>22}" for k in ASSUMPTIONS)
    )
    print(header)
    print("-" * len(header))

    for fade in FADES_DB:
        sc_f = replace(base, snr_fade_depth_db=fade)
        sig = bearing_sigma_series(sc_f, nominal_ranges(sc_f, own.xy, own.t), own.t)
        span = f"{np.degrees(sig.min()):.3f} - {np.degrees(sig.max()):.3f}"
        cells = []
        for assumption in ASSUMPTIONS:
            sc = replace(sc_f, r_assumption=assumption)
            mc = run_monte_carlo(sc, estimator="ekf")
            rep = evaluate(mc)
            c = next(x for x in rep.consistency.criteria if x.name.startswith("NEES bias"))
            sn = next(x for x in rep.consistency.criteria if x.name.startswith("NIS bias"))
            alive = survivor_mask(
                mc.pos_err,
                settle_index=sc.settle_index,
                divergence_pos_error=sc.divergence_pos_error,
            )
            rows.append(
                dict(
                    fade_db=fade, r_assumption=assumption,
                    nees=c.statistic, nees_lo=c.ci_lo, nees_hi=c.ci_hi,
                    nees_res=c.resolution, verdict=c.verdict.value,
                    nis=sn.statistic, nis_res=sn.resolution, nis_verdict=sn.verdict.value,
                    nis_target=sn.target,
                    track_loss=rep.robustness.divergence_rate,
                    sigma_min_deg=float(np.degrees(sig.min())),
                    sigma_max_deg=float(np.degrees(sig.max())),
                    n_survivors=int(alive.sum()),
                )
            )
            cells.append(f"{c.statistic:8.3f}/{sn.statistic:6.3f} {c.verdict.value:>5}")
        print(f"{fade:8.0f} {span:>20} | " + " ".join(cells), flush=True)

    by = {(r["fade_db"], r["r_assumption"]): r for r in rows}
    print("\nDeparture from target. Unlike the linearisation mechanism, a wrong R")
    print("enters S directly, so NIS *can* see this one:")
    print(f"{'fade dB':>8} | " + " ".join(f"{k + ' NEES/NIS':>20}" for k in ASSUMPTIONS))
    print("-" * 76)
    for fade in FADES_DB:
        cells = []
        for k in ASSUMPTIONS:
            r = by[(fade, k)]
            cells.append(
                f"{100 * (r['nees'] - 4.0) / 4.0:9.1f}%"
                f"{100 * (r['nis'] - r['nis_target']) / r['nis_target']:9.1f}%"
            )
        print(f"{fade:8.0f} | " + " ".join(cells))

    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "snr_sweep.json"
    path.write_text(
        json.dumps(
            {"scenario": base.to_dict(), "control_nees": off_nees, "rows": rows}, indent=2
        )
        + "\n"
    )
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
