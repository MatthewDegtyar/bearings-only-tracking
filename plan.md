# Plan

*(Trimmed. The original five-phase version is in [`plan-full.md`](plan-full.md) —
nothing there is wrong, it was just more project than the question needs.)*

---

## The question

Find a **mechanical** cause of filter error — something structural, not a tuning
choice — that shows up in **NEES but not NIS**, then correct it.

That asymmetry is the whole point:

- **NEES needs ground truth.** Simulation only. It is the reference signal.
- **NIS needs nothing.** It is what you actually have on real data.

So if a real failure mode is invisible to NIS, no amount of online monitoring
will find it, and any correction has to be **calibrated in simulation and applied
without truth at runtime**. That constraint is what makes this worth doing rather
than a tuning exercise.

RMSE cannot see this at all: it does not distinguish "large error, honestly
reported" from "large error, confidently denied". Only the second is a failure.

---

## Steps

### 1. Harness and baseline — **done**

Bearings-only EKF, constant-velocity target, manoeuvring ownship. Truth generated
independently of the filter's model. Baseline passes a consistency gate at 5.2%
resolution, and a linear-measurement control confirms the harness itself is
unbiased (NEES 4.0017 against 4.000).

### 2. Make NEES diverge while NIS stays nominal

One knob, one mechanism, measured as a rate over Monte Carlo runs.

**Primary candidate — Jacobians at the latest estimate.** Linearising at the
current estimate inflates the observable subspace of the linearised system
relative to the true nonlinear one, so the covariance shrinks in a direction that
carries no information. Range is unobservable until the ownship manoeuvres, so
the error grows where the bearing measurements never constrain it — and therefore
never reaches the innovation sequence. **Result:** at wide initial range
uncertainty the state error reaches 82% worse than the covariance claims while NIS
moves 0.9% — at its own resolution, so the ratio is a lower bound of >= 90.

**Already banked — gate truncation.** A validation gate discards the largest
innovations, so accepted innovations are a truncated sample. At a 95% gate the
state error was 34% worse than the covariance claimed while NIS sat 1.5% off its
(gate-aware) reference — roughly 20× less signal in the observable quantity.
Found while building Phase 1; it stands as a second instance of the same
asymmetry and needs no further work unless step 3 stalls.

**Deliverable:** one plot — NEES and NIS against the knob, tracking each other in
the benign regime and separating as the mechanism bites. If only one figure
survives, this is it.

### 3. Correct it — **done**

Planned fix was **FEJ**. It failed, and the reason is worth keeping: FEJ was
designed for SLAM, where landmarks are *static*, so a linearisation trajectory
that measurements never correct stays near truth. Here the target moves and the
initial velocity is uncertain, so that trajectory drifts ~900 m over the run and
the Jacobian becomes worse than the one it replaced (NEES 4926 against a baseline
of 4.55). An iterated EKF was also worse, and unstable at wide priors.

Both of those try to find a better *point* to linearise at. That is the right
diagnosis — evaluating the Jacobian at ground truth restores consistency at every
uncertainty level among tracks that survive (4.07–4.17 against a target of 4) — but
it is not something any implementable estimator can reach: the measurement drags
the linearisation point along the very direction it cannot observe, which is
exactly why both attempts failed. The fix therefore has to stop depending on a
single point at all.

**Shipped fix: a cubature (sigma-point) measurement update.** Cubature rather than
unscented because its weights are strictly positive by construction, so a non-PSD
covariance cannot come from the weighting. Prediction stays linear and shared, so
exactly one thing differs from the EKF. No truth needed at runtime.

This is not the filter bake-off the long plan rejected: it is the fix for an
identified mechanism, and it is reported against that mechanism rather than on
RMSE.

---

## Metrics

| Metric | Role | Needs truth |
|---|---|---|
| NEES | reference signal — the thing being corrected | yes |
| NIS | runtime proxy — the thing that fails to see it | no |
| Track loss rate | divergence as a rate, judged over the run | yes |
| RMSE | reported, never the headline | yes |

Every criterion reports its **resolution** — the smallest effect it could have
rejected. A pass means "no effect larger than X detected", not "no effect". This
matters because the null is not exactly true: a bearings-only EKF carries an
intrinsic linearisation bias, so enough runs will eventually reject any baseline.

---

## Ground rules

- **No inverse crime.** Truth generation shares no code with the filter.
- **One knob per experiment.** Every perturbation defaults off — including the
  validation gate, which is a perturbation and was accidentally left on once.
- **Monte Carlo throughout.** Divergence is a rate; consistency is a distribution.
- **Common random numbers.** Seeds attach to the scenario, not the estimator.
- **Deterministic replay.** Any failure reproduces from a seed and a scenario file.

---

## Explicitly out of scope

Dropped from the original plan because they do not serve the question:

- The runtime monitor and its ROC / detection-vs-false-alarm characterisation.
  **Superseded rather than dropped:** step 3 found a fix needing neither truth nor
  runtime instrumentation, and a structural fix that requires no monitor dominates
  a monitor. It remains open for the residual, and for divergence, which the fix
  does not address.
- The full clutter, `Pd < 1` and association study. The gating instance in step 2
  already demonstrates the asymmetry.
- Filter comparisons (CKF, UKF, invariant EKF). The claim is about a mechanism,
  not a bake-off.
- Observability-constrained EKF. FEJ captures most of the benefit for a few lines;
  only worth it if FEJ works and the residual matters.
- IMM, track swap, multi-target, float32 numerics, latency benchmarking.
- Tail-quantile error bounds.

---

## Risks

| Risk | Mitigation |
|---|---|
| The mechanism is too weak to measure at the baseline | Resolved: it needs wide initial range uncertainty, and a clean window exists at p0 = 450–600 m with zero track loss. |
| Scope creep back toward the full plan | Steps 2 and 3 are the deliverable. Everything else is in `plan-full.md` for a reason. |
| FEJ does not help | Realised. Reported as a finding with its mechanism, which turned out to be worth more than the fix would have been. |

## References

- Huang, Mourikis & Roumeliotis, *Observability-based Rules for Designing
  Consistent EKF SLAM Estimators*, IJRR 29(5), 2010 — the mechanism and FEJ.
- Bar-Shalom, Li & Kirubarajan, *Estimation with Applications to Tracking and
  Navigation* — NEES/NIS consistency testing.
