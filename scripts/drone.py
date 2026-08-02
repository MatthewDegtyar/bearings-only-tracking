#!/usr/bin/env python3
"""Drone observation sweep: does an unmodelled target manoeuvre hide from NIS?

The report in report/ concerns an error in the *measurement* model: the EKF
linearises an arctangent and the discarded curvature makes it overconfident.
This sweep asks the same question of an error in the *motion* model. The filter
assumes the target flies a straight line at constant velocity. A hostile drone
does not.

Both are state-space errors, so the attenuation argument predicts the same
outcome: the estimation error should depart from what the filter claims while
the innovation check, the only one available without ground truth, barely moves.

Three estimators run on byte-identical measurement streams:

    ekf     first-order linearisation at the running estimate
    ckf     cubature update -- the fix for the *measurement* nonlinearity
    oracle  Jacobian evaluated at ground truth. NOT IMPLEMENTABLE.

The last two are the control. Both repair the measurement linearisation and
neither touches the motion model, so if the manoeuvre is genuinely a motion-model
fault they should leave it untouched. If instead they remove it, the effect was
mis-attributed and this script says so.

    python3 scripts/drone.py [--runs N] [--estimators ekf,ckf,oracle]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from kf2 import evaluate, run_monte_carlo  # noqa: E402
from kf2.config import replace  # noqa: E402
from kf2.montecarlo import ESTIMATORS  # noqa: E402
from kf2.scenarios import DRONE  # noqa: E402

# 0 is the control: the target flies the straight line the filter assumes, so
# any departure at 0 is a property of the geometry rather than of the manoeuvre.
AMP_GRID = (0.0, 2.0, 4.0, 6.0, 8.0)
DEFAULT_ESTIMATORS = ("ekf", "ckf", "oracle")


def pick(report, prefix):
    return next(c for c in report.criteria if c.name.startswith(prefix))


def lateral_accel(sc) -> float:
    """Commanded lateral acceleration at the peak of the turn [m/s^2].

    The manoeuvre is a heading oscillation, so the acceleration it demands is
    speed times peak heading rate. Reported because it is the quantity that can
    be compared against the filter's assumed process noise, and the comparison
    is what says whether a setting is a perturbation or a kill.
    """
    return sc.tgt_speed * np.radians(sc.tgt_manoeuvre_amp_deg) * 2 * np.pi * sc.tgt_manoeuvre_periods / sc.duration


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--estimators", type=str, default=",".join(DEFAULT_ESTIMATORS))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results"))
    a = ap.parse_args()

    ests = [e.strip() for e in a.estimators.split(",") if e.strip()]
    unknown = [e for e in ests if e not in ESTIMATORS]
    if unknown:
        sys.exit(f"unknown estimator(s) {unknown}; have {sorted(ESTIMATORS)}")

    base = replace(DRONE, mc_runs=a.runs)
    print(base.summary())
    print(f"  sensor fov {base.sensor_fov_deg:.0f} deg, pd {base.pd} "
          f"halving at {base.pd_half_range:.0f} m\n")
    print(f"{a.runs} runs x {base.steps} steps ({base.duration:.0f} s at "
          f"{1 / base.dt:.0f} Hz); estimators: {', '.join(ests)}\n")

    header = (
        f"{'amp':>5} {'accel':>7} {'est':>7} | {'NEES surv':>10} {'dep':>9} {'res':>7} "
        f"| {'NIS':>6} {'dep':>7} {'res':>6} | {'loss':>6}"
    )
    print(header)
    print("-" * len(header))

    rows = []
    for amp in AMP_GRID:
        sc = replace(base, tgt_manoeuvre_amp_deg=amp)
        acc = lateral_accel(sc)
        for est in ests:
            t0 = time.perf_counter()
            rep = evaluate(run_monte_carlo(sc, estimator=est))
            n_all = pick(rep.consistency, "NEES bias")
            s_all = pick(rep.consistency, "NIS bias")
            n_sur = pick(rep.consistency_survivors, "NEES bias") if rep.consistency_survivors else None

            nees_s = n_sur.statistic if n_sur else float("nan")
            nees_dep = 100.0 * (nees_s - 4.0) / 4.0
            nis_dep = 100.0 * (s_all.statistic - s_all.target) / s_all.target

            rows.append(dict(
                manoeuvre_amp_deg=amp, lateral_accel=acc, estimator=est,
                nees=n_all.statistic, nees_res=n_all.resolution, nees_verdict=n_all.verdict.value,
                nees_survivors=(nees_s if np.isfinite(nees_s) else None),
                nees_survivors_res=(n_sur.resolution if n_sur else None),
                n_survivors=(n_sur.n_samples if n_sur else 0), n_runs=n_all.n_samples,
                nis=s_all.statistic, nis_target=s_all.target, nis_res=s_all.resolution,
                nis_verdict=s_all.verdict.value,
                track_loss=rep.robustness.divergence_rate,
                seconds=time.perf_counter() - t0,
            ))
            print(
                f"{amp:5.1f} {acc:7.3f} {est:>7} | {nees_s:10.3f} {nees_dep:+8.1f}% "
                f"{100 * (n_sur.resolution if n_sur else float('nan')):6.1f}% "
                f"| {s_all.statistic:6.3f} {nis_dep:+6.1f}% {100 * s_all.resolution:5.1f}% "
                f"| {100 * rep.robustness.divergence_rate:5.1f}%",
                flush=True,
            )

    # --- the comparison the script exists to make -------------------------
    by = {(r["manoeuvre_amp_deg"], r["estimator"]): r for r in rows}
    print("\nDeparture of each check from its expected value, EKF:")
    print(f"{'amp':>5} | {'NEES':>9} {'NIS':>9} | {'ratio':>7}")
    print("-" * 36)
    for amp in AMP_GRID:
        r = by.get((amp, "ekf"))
        if not r or r["nees_survivors"] is None:
            continue
        nd = 100.0 * (r["nees_survivors"] - 4.0) / 4.0
        sd = 100.0 * (r["nis"] - r["nis_target"]) / r["nis_target"]
        ratio = f"{nd / sd:7.1f}" if abs(sd) > 1e-9 else f"{'--':>7}"
        print(f"{amp:5.1f} | {nd:+8.1f}% {sd:+8.1f}% | {ratio}")

    print("\nControl: do the measurement-side fixes touch a motion-model error?")
    print(f"{'amp':>5} | " + " ".join(f"{e:>10}" for e in ests))
    print("-" * (8 + 11 * len(ests)))
    for amp in AMP_GRID:
        cells = []
        for e in ests:
            r = by.get((amp, e))
            v = r["nees_survivors"] if r else None
            cells.append(f"{100 * (v - 4.0) / 4.0:+9.1f}%" if v else f"{'--':>10}")
        print(f"{amp:5.1f} | " + " ".join(cells))

    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / "drone_sweep.json"
    out.write_text(json.dumps({"scenario": base.to_dict(), "rows": rows}, indent=2) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
