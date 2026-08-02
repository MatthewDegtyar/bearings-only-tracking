# 06 — Finding the regime

## What we did

Swept initial position uncertainty `p0_pos` to locate an operating point where the
mechanism is strong, measurable, and **not confounded by divergence**.

This step was redone from scratch after the rewrite, because an earlier
measurement suggesting the interesting regime sat at `p0 ≈ 1000 m` predated
several fixes and could not be trusted.

## Result

400 runs × 600 s per point, EKF:

| p0_pos | NEES | NIS | track loss | verdict |
|---|---|---|---|---|
| 300 m | 4.136 (res 5.8%) | 1.002 (res 0.8%) | 0.0% | PASS / PASS |
| 450 m | 4.328 (res 7.0%) | 1.002 | 0.0% | **FAIL** / PASS |
| 600 m | 4.770 (res 11.1%) | 1.003 | 0.0% | **FAIL** / PASS |
| 800 m | 6.076 (res 26.1%) | 1.004 | 2.0% | INCO / PASS |
| 1000 m | 8.878 (res 61.0%) | 1.007 | 7.0% | INCO / FAIL |

**The usable window is 450–600 m.** NEES fails decisively, NIS is indistinguishable
from nominal, and **track loss is exactly zero** — so the effect is quiet
overconfidence, not divergence in disguise.

## Why

**Why not below 450 m.** At 300 m the effect (+3.4%) is smaller than the test's
resolution (5.8%). There is nothing to measure.

**Why not above 800 m.** Divergence takes over. Once tracks are lost, the NEES mean
is dominated by a handful of enormous outliers and the criterion goes
`INCONCLUSIVE` — the statistic drifts from measuring overconfidence to measuring
the divergence rate. At 1000 m NIS also starts to fail, but that is confounded by
7% track loss rather than being a clean detection.

**Why zero track loss matters so much.** It is the difference between "the filter is
quietly wrong" and "the filter fell over". Only the first is the phenomenon under
study. Through 600 m the all-runs and survivors-only NEES columns are *identical*
because nothing is lost — see [11](11-divergence-vs-overconfidence.md).

**Why the earlier measurement was not trusted.** The pre-rewrite numbers (4.04 at
300 m, 4.51 at 600, 7.58 at 1000) came from a build with a mis-calibrated gate, a
final-step-only divergence rule, and a validation gate accidentally left on. They
happened to point at roughly the right place, but re-deriving them was cheap and
the alternative was building three more steps on an unverified foundation.

## Verify

```sh
python3 scripts/sweep.py --runs 400 --estimators ekf
```

Writes `results/sweep.json`. The table above is the `ekf` rows.

## Audit notes

- **The regime is a choice, not a discovery.** We selected an operating point where
  the measurement is nonlinear over the prior. That is the point of the experiment,
  but it means "the EKF is badly overconfident" is a statement about this regime,
  not about bearings-only tracking in general. At 300 m the filter is fine.
  [08](08-the-fourth-power-law.md) makes the dependence quantitative, which is the
  honest way to state the scope.
- **Resolution grows with `p0`** (5.8% → 61%) because the per-run NEES distribution
  gets heavier-tailed. So the wide end has both a larger effect *and* a much weaker
  test. The 450–600 m window is where effect and power are both adequate.
- Only `p0_pos` was swept. `p0_vel` was held at 1.5 m/s throughout, which is ~45%
  of the target's speed — a large relative velocity uncertainty that was never
  varied independently.
