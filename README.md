# Observability-aware consistency monitoring for passive AOA tracking

Implementation of [`plan.md`](plan.md). Design rationale lives there; this file
covers what exists, how to run it, and what is and is not established.

**Status: all three steps done.** A mechanical cause of filter error was
identified, shown to be visible in NEES and invisible in NIS, and partially
corrected. Numbers in [The result](#the-result-python3-scriptssweeppy).

**For a step-by-step, auditable record — what was done, what came out, why, and
what could still be wrong — see [`docs/`](docs/00-index.md).**

## The drone scenario

The same 2-D bearings-only machinery, at drone kinematics: a 25 m/s observer
with a 120 degree gimballed camera, a manoeuvring target at 16 m/s, 60 seconds
at 10 Hz, range 330 to 1030 m. The target does not fly the straight line the
filter assumes, so it exercises an error in the *motion* model rather than the
measurement model.

The result is the same decoupling, at a ratio near 20. An unmodelled manoeuvre
displaces NEES by 43 per cent while NIS moves 2 per cent. Running the diagnostic
filter alongside splits the error: it removes a near-constant 12 points at every
manoeuvre setting, which is the measurement linearisation, and everything above
that is the motion model, growing from 17 to 81 per cent of the total as the
manoeuvre hardens.

```sh
python3 scripts/drone.py                                    # the sweep
python3 scripts/export_sim.py --scenario drone --stride 2   # one run, as JSON
python3 scripts/make_viz.py --serve                         # interactive plan view
```

`viz/drone_sim.html` is self-contained and opens from the filesystem with no
server and no network.

## Run it

```sh
pip install numpy scipy pytest

python3 -m pytest -q                                     # 158 tests, ~3 min
python3 scripts/run_scenario.py scenarios/baseline.json  # one scenario + gate
python3 scripts/sweep.py                                 # the main result, ~13 min
python3 scripts/drone.py                                 # drone scenario, ~6 min
python3 scripts/gate_sweep.py                            # gating bias, ~2 min
python3 scripts/snr_sweep.py                             # constant-R cost, ~4 min
python3 scripts/plot.py                                  # figures from the above
```

`run_scenario.py` exits non-zero if the gate fails, so it drops into CI directly.
A 500-run baseline takes about 20 s.

## Components

Each is independently testable; `montecarlo` owns no models and no statistics.

| Module | Responsibility |
|---|---|
| `kf2/config.py` | `Scenario` — every result-affecting quantity, frozen, JSON round-trip |
| `kf2/rng.py` | named, order-independent noise streams |
| `kf2/datagen.py` | ownship track, target truth, sensor detections |
| `kf2/ekf.py` | bearings-only EKF |
| `kf2/ckf.py` | cubature update — the fix; same interface, so comparisons are paired |
| `kf2/gating.py` | validation gate, nearest-neighbour association, truncated-χ² reference |
| `kf2/evaluation.py` | consistency statistics and the gate — operates on plain arrays |
| `kf2/montecarlo.py` | orchestration only |

`datagen` and `ekf` must never share code. `datagen` integrates the continuous
system with fine substeps; `ekf` propagates a coarse exact-discrete model. Merging
the shared-looking arithmetic would remove the model mismatch and make every
consistency result optimistic.

## Phase 1 result

500 runs × 600 s, matched `Q`, `pd = 1`, no clutter, 35° ownship weave.

```
consistency: 14 tests, family-wise alpha 0.050, per-test z 2.906
  [PASS] NEES bias (whole run)     4.132  CI [3.924, 4.340]  target 4.000  res 5.2%
  [PASS] NIS  bias (whole run)     1.002  CI [0.994, 1.009]  target 0.998  res 0.7%
  [PASS] 6 NEES windows            3.960 – 4.293                          res ~7.6%
  [PASS] 6 NIS  windows            0.995 – 1.011                          res ~1.9%
  [PASS] robustness   track loss 0.00%, NEES coverage 1.0000
  GATE: PASS
```

**`res` is the point.** It is the smallest relative bias each test could have
rejected. A PASS means "no bias larger than 5.2% was detected", not "no bias".
That distinction matters here because **the null is not exactly true**: a
bearings-only EKF carries an intrinsic linearisation bias, so a large enough run
count will eventually reject any baseline. Phase 2 effects must be large compared
to the resolution quoted, and the resolution must be quoted.

Measured NEES sits at 4.13 — about 3% high, inside the resolution but visibly
one-sided across windows 0–2. Section below says what that is.

## What the harness is known to get right

A linear-measurement control (`tests/test_harness_control.py`) shares everything
with the real pipeline except the measurement model: same truth generator, same
consistent initialisation, same prediction and Joseph update, same NEES
computation. With a linear measurement the Kalman filter is exactly optimal, so
NEES must be exactly 4.

It measures **4.0017**, flat in time.

That rules out a systematic defect in any shared component and attributes the
bearings-only residual to the bearing nonlinearity. Without this control the
residual is unattributable, and the plan's rule — *a Phase 1 gate failure is a
bug, not a phenomenon* — cannot be applied.

The residual was chased before that conclusion was accepted. It is **not**
initialisation (identical curves at `p0_pos` = 300, 150, 60 m), **not** the
observability knob (4.176 → 4.128 across manoeuvre amplitudes 0–70°), and **not**
the truth/filter process-noise mismatch (raising substeps 40× moves it less than
the resolution). It *is* strongly measurement-noise dependent: at
`sigma_bearing = 0.05°` NEES reaches 8.85 on the very first update, where the
initial estimate is 47.7 bearing-sigmas off and the EKF linearises `arctan`
across a 48σ arc.

## Three things this design exists to prevent

**A criterion that cannot reject is not a pass.** Verdicts are three-valued. Once
tracks diverge, per-run NEES is heavy-tailed enough that the confidence interval
brackets the target by width alone; that reports `INCONCLUSIVE`, with the median
alongside since it stays interpretable when the mean does not.

**Multiple tests need family-wise control.** The gate runs `2 + 2*n_windows` = 14
tests. Uncorrected at 5% each, the probability that *some* test fires on a correct
filter is `1 - 0.95^14` = 51%. An earlier C++ version of this project did exactly
that and failed **14 of 24 seeds on a filter correct by construction**. Every test
now uses a Šidák-corrected level. Because `evaluation` takes plain arrays, the
false-alarm rate is measured directly against a synthetic null rather than
inferred: **6.5%** for independent samples (residual CLT skew at small window
sizes) and **0.4%** under realistic within-run correlation, which makes the
correction conservative — the safe direction.

**Perturbation knobs default off.** `pd = 1`, `clutter_rate = 0`, and
`gate_prob = 0.9999`. The gate defaulting *on* is a trap worth naming: a
validation gate rejects the largest innovations, so it truncates the accepted
sample even with no clutter. At a 99.7% gate that is a 2.9% optimistic bias in
NIS, and it inflates NEES too — 4.13 → 4.17 at 99.7%, → 4.31 at 99%, → 6.46 at
90%. Building `gating` as a real component in Phase 1 surfaced this immediately:
the baseline "failed" against a naive NIS reference of 1.0 when the filter was
correct and measured 0.971 against a truncated-χ² prediction of 0.9709.

The gate-aware correction fixes the innovation baseline and **not** state-space
consistency — NEES stays inflated — which is exactly what `plan.md` §3.3 predicts.

## Other decisions worth knowing

**Track loss is judged over the run, after a settling period** — not at the final
step. A track lost at t = 400 that drifts back inside the threshold by t = 600 has
still been lost. The settling period keeps a wide prior from scoring as divergence
on its own initial error.

**The initial estimate is drawn from `P0`.** Seeding at truth would start NEES at
zero and report consistency the filter has not earned.

**Streams are keyed, never sequential.** A stream is a pure function of
`(seed, run, stream id)`, so runs execute in any order — serial, parallel, or
individually — and give identical data, and adding a noise source in Phase 3
cannot shift the streams that already exist. Never renumber `Stream`.

**Reproducibility is scoped to a pinned environment.** NumPy's NEP 19 allows
`Generator` streams to change between releases. Reproducible from a seed and a
scenario file, on pinned numpy — that is the honest claim, and no stronger one is
made anywhere.

**`scenarios/branch_cut.json` is the baseline rotated 105.35°.** Baseline bearings
span 34°–116° and never approach ±π, leaving the innovation wrap untested
end-to-end. Rotating ownship heading, target position and target velocity through
one angle preserves observability exactly (rotation-covariant dynamics, isotropic
`P0`), so the rotated scenario sits on the discontinuity while being held to the
same standard. It passes.

## The result (`python3 scripts/sweep.py`)

400 runs × 600 s per point. `p0_pos` is initial position uncertainty — the knob
that controls how hard the bearing nonlinearity is exercised.

| p0_pos | EKF NEES | EKF NIS | CKF NEES | iCKF NEES | recovered | track loss EKF→CKF |
|---|---|---|---|---|---|---|
| 300 m | +3.4% | +0.4% | +3.1% | +12.8% | 7% | 0.0% → 0.0% |
| 450 m | +8.2% | +0.4% | +5.9% | +20.8% | 28% | 0.0% → 0.0% |
| 600 m | +19.2% | +0.4% | +8.7% | +23.3% | 55% | 0.0% → 0.0% |
| 800 m | +43.0% | +0.6% | +8.6% | +23.4% | 80% | 2.0% → 1.5% |
| 1000 m | +81.8% | +0.9% | +6.8% | +23.4% | 92% | 7.0% → 5.0% |

(Departure from each metric's own target, **surviving tracks**. NIS resolution is
0.8%; NEES 5.8–11.9%. All-runs NEES and track loss are in `results/sweep.json`.)

**Step 2 — the decoupling.** The EKF's state error grows to **82%** worse than its
covariance claims among tracks it never lost, while NIS moves **0.9%** — at its own
0.8% resolution, so consistent with zero. The ratio is a **lower bound of ≥ 90**:
NIS is at its noise floor, so the denominator caps an effect that may be nil. NIS
returns PASS at every point except the last, where it is confounded by 7% track
loss. Through 600 m track loss is exactly zero, so in that range this is
unambiguously quiet overconfidence rather than divergence in disguise.

**Step 3 — the fix.** A cubature measurement update recovers 55–92% of the error
across the regime, on byte-identical measurement streams, and reduces track loss.
At 450 m it flips the verdict outright: EKF FAIL → CKF PASS. NIS is unchanged
throughout — it was never the signal. **Iterating that update makes things worse**
at every level and costs 36% track loss at the wide end; see `docs/09`.

**The residual is real and stated.** The CKF still fails the gate at ≥600 m, with
+6.8–8.7% remaining against an oracle floor of +1.7–4.1%. A partial fix with a
measured remainder, not a cure.

### How the mechanism was pinned down

An **oracle diagnostic** — the Jacobian evaluated at ground truth, not
implementable, purely to isolate cause:

| p0_pos | Jacobian at estimate | at ground truth | CKF |
|---|---|---|---|
| 600 m | 4.552 | **3.979** | 4.192 |
| 1000 m | 8.386 | 8.193 | **4.465** |

At 600 m the oracle removes the entire error, so the mechanism is the
linearisation *point*. At 1000 m the oracle does nothing while the CKF works, so
there the mechanism is linearisation *itself* — no single point is good enough.
Two failures under one heading, separated by experiment.

**FEJ, the planned fix, failed** — NEES 4926. It assumes SLAM's static landmarks:
a linearisation trajectory that measurements never correct stays near truth. With
a moving target and 1.5 m/s of initial velocity error it drifts ~900 m and the
Jacobian becomes worse than the one it replaced. An iterated EKF was also worse
(5.06 at 600 m) and unstable at 1000 m. Both chase a better *point*; the oracle
result says that can only ever work in part of the regime.

## Not yet built

Plotting is not ported from the earlier prototype. Results go to `.npz` and
`sweep.json` alongside the exact scenario that produced them.

Open: **the CKF residual.** It is largest where the prior is widest, and track
loss is non-zero there, so part of it may be divergence rather than linearisation.
Separating those would be the next thing worth doing.
