# 08 — The fourth-power law

## What we did

Asked what, in the way the test data is generated, sets the size of the EKF–CKF
gap — and answered it with a falsifiable prediction rather than a story.

**The prediction.** The EKF keeps the first-order term of `atan2`. The leading
*neglected* contribution to the innovation variance `S` is **quadratic in the
covariance Σ**. Since the relevant scale is the prior's angular extent at the
sensor, `σ_pos / r`, the gap should scale as **`(σ_pos/r)⁴`**.

## Result

Gap between EKF and CKF mean NEES at the first update, 400 runs per point:

| p0_pos | measured gap | predicted by ⁴, scaled from p0 = 300 |
|---|---|---|
| 300 m | 0.062 | 0.062 |
| 450 m | 0.320 | 0.316 |
| 600 m | 0.975 | 0.998 |
| 800 m | 2.970 | 3.156 |
| 1000 m | 7.360 | 7.704 |

Agreement to within a few percent out to 800 m, ~5% at 1000 m where higher-order
terms and divergence begin.

At `p0 = 600 m` and `r ≈ 7.2 km` the prior subtends **4.8°**, which is about **9.6
bearing-sigmas** of arc. That is the arc the first-order expansion is being asked
to cover.

## Why

**Why fourth power and not second.** The EKF's error is not the neglected second-
order *term* directly — it is that term's contribution to the innovation
*variance*, which is quadratic in Σ. Two factors of Σ, each `∝ σ²`, gives `σ⁴`.
Doubling the prior therefore multiplies the gap by sixteen, which is what the
table shows.

**Why the gap is set at the opening and only decays afterwards.** Measured at
`p0 = 600 m`:

| step k | 1 | 50 | 100 | 200 | 300 | 400 | 600 |
|---|---|---|---|---|---|---|---|
| EKF − CKF | 0.81 | 0.55 | 0.53 | 0.51 | 0.29 | 0.20 | 0.05 |

At `k = 1` the prior is still isotropic — 600 m in *both* directions — so the
neglected term is at its largest. After a single bearing update the cross-range
component collapses to ~78 m, and by `k = 50` to 15.6 m. Critically, that
cross-range value is **identical for `p0` = 300 and 600** (15.6 vs 15.6 at k = 50;
9.4 vs 9.3 at k = 200), because cross-range is pinned by the sensor, not by the
prior. So no new differential accumulates after the opening. What is visible
mid-run is the early error still sitting in the covariance, decaying only once the
manoeuvre supplies enough genuine range information to swamp it.

**A hypothesis that failed on the way, recorded because it is the obvious one.**
The first proposed controlling parameter was the prior's angular spread measured
by `√(trace P_pos)/r`. It correlates 0.85 with the gap *within* a scenario — but
it does not transfer: at `p0 = 300 m` that spread still reaches 9.1σ at k = 200
while the gap is **zero**. The reason is that trace is dominated by the along-range
direction, and `atan2` is exactly flat along the line of sight — moving directly
toward the sensor never changes the bearing, at any order. A covariance that is
large only in range contributes nothing.

## Verify

Not currently a committed script — this was an ad-hoc measurement. To reproduce:

```python
import numpy as np
from kf2 import Scenario, run_monte_carlo
from kf2.config import replace
for p0 in (300., 450., 600., 800., 1000.):
    sc = replace(Scenario(mc_runs=400, steps=3), p0_pos=p0)
    g = {e: np.nanmean(run_monte_carlo(sc, estimator=e).nees, axis=0)[1]
         for e in ("ekf", "ckf")}
    print(p0, g["ekf"] - g["ckf"])
```

## Audit notes

- **This is the weakest-linked result in the project** — it has no committed script
  and no regression test. It should get both.
- **The derivation is heuristic.** "Leading neglected term is quadratic in Σ" was
  not derived symbolically here; it was proposed and then confirmed numerically
  across a 3.3× range of `p0`. A symbolic derivation via the Hessian of `atan2`
  would make it solid.
- **Measured at `k = 1` only.** The scaling law is established for the first
  update, where the prior is isotropic and clean. The claim that later behaviour is
  "the early error persisting" is supported by the monotone decay of the gap, but
  was not tested directly — e.g. by restarting one filter from the other's state.
- The 4.8° / 9.6σ figures use the mean initial range; individual runs vary.
