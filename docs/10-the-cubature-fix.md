# 10 — The cubature fix

## What we did

Replaced the linearised measurement update with a **spherical-radial cubature**
update: `2n = 8` sigma points with strictly positive equal weights `1/(2n)`,
sampling the nonlinearity instead of expanding it.

Prediction stays linear and shared with the EKF, so **exactly one thing differs**.
No truth needed at runtime.

## Result

400 runs × 600 s, departures among surviving tracks:

| p0_pos | EKF | **CKF** | oracle floor | recovered | track loss EKF → CKF |
|---|---|---|---|---|---|
| 300 m | +3.4% | +3.1% | +1.7% | 7% | 0.0% → 0.0% |
| 450 m | +8.2% | +5.9% | +1.7% | 28% | 0.0% → 0.0% |
| 600 m | +19.2% | +8.7% | +2.3% | 55% | 0.0% → 0.0% |
| 800 m | +43.0% | +8.6% | +2.2% | 80% | 2.0% → 1.5% |
| 1000 m | +81.8% | +6.8% | +4.1% | 92% | 7.0% → 5.0% |

- Recovers **55–92%** across the regime, on byte-identical measurement streams.
- **Reduces track loss** as well as overconfidence.
- At 450 m it flips the verdict outright: EKF **FAIL** → CKF **PASS**.
- **NIS is unchanged throughout** — it was never the signal.

## Why

**Why sampling works where a better point does not.** The neglected term is
quadratic in the covariance ([08](08-the-fourth-power-law.md)). A first-order
expansion cannot represent it from any single point, however well chosen — which is
why FEJ and iteration failed ([09](09-fixes-that-failed.md)). Eight points spread
over the prior do represent it.

**Why cubature and not unscented.** At these state dimensions the UKF's centre
weight goes negative under common parameterisations, which can produce a non-PSD
covariance — a tuning-dependent failure that would confound the result with a
numerical artefact. The cubature rule has strictly positive weights by construction
and no free parameters. Same accuracy class, one fewer thing to defend.

**Why prediction stays linear.** The constant-velocity dynamics are exactly linear,
so sigma points there would add cost and sampling noise while changing nothing. It
also keeps the comparison one-variable.

**Why this is not the filter bake-off the plan rejected.** The plan explicitly ruled
out comparing estimators as a horse race. This is not that: the mechanism was
identified first, the two point-based fixes were tried and failed for a stated
reason, and cubature is reported against *that mechanism* — not on RMSE, and not as
"CKF beats EKF".

## The residual is real

The CKF still **fails the gate at ≥ 600 m**, with +6.8–8.7% remaining against an
oracle floor of +1.7–4.1%. So it lands within a factor of ~2–4 of the best any
improved linearisation point could achieve, and does not reach nominal.

This is a partial fix with a measured remainder, not a cure.

## An honest scope limit

At `p0 = 300 m` the CKF and EKF are **indistinguishable** — 4.126 vs 4.136, a mean
gap of 0.006. The advantage is a property of the operating point, not of the
estimator in general. [08](08-the-fourth-power-law.md) gives the dependence:
`(σ_pos/r)⁴`.

## Verify

```sh
python3 scripts/sweep.py --runs 400 --estimators ekf,ckf,oracle
python3 -m pytest tests/test_ckf.py -q
```

- `test_cubature_points_reproduce_the_moments_they_encode` — the 8 points have
  exactly the mean and covariance they were built from.
- `test_matches_the_ekf_when_uncertainty_is_small` — where linearisation is valid
  the two agree; disagreement there would mean a bug, not a method.
- `test_diverges_from_the_ekf_when_uncertainty_is_large` — and must *not* agree
  where it is invalid, or it is an expensive way to reproduce the bug.
- `test_ckf_reduces_nees_inflation_where_the_ekf_is_inconsistent`
- `test_ckf_does_not_break_the_benign_baseline`

## Audit notes

- **One asymmetry worth naming.** The validation gate is applied to each filter's
  *own* `S`, and the CKF's `S` is larger early — so its gate is slightly wider in
  angle. At the default `gate_prob = 0.9999` that is ~1 in 10⁴ and negligible, but
  it is not structurally zero and would matter at a tight gate.
- **Is the CKF just being conservative rather than correct?** Evidence that it is
  correct: it does *not* inflate where there is nothing to inflate (300 m case
  above), and it does not overshoot below nominal anywhere. But no direct test was
  run against, say, an EKF with `R` inflated to match — that would settle it.
- **The covariance update `P − K Pzz Kᵀ` has no Joseph form** and can lose
  positive-definiteness in the last bits. `_safe_cholesky` clips eigenvalues as a
  safeguard; it did not trigger on any scenario here, and if it ever does that is a
  finding rather than a fix.
