# 04 — The gate

## What we did

Built the consistency verdict in `kf2/evaluation.py`, operating on **plain arrays**
rather than on a result object.

Criteria, all applied to per-run statistics because runs are independent while
time steps within a run are not:

| Criterion | Statistic | Target |
|---|---|---|
| NEES bias (whole run) | mean of per-run mean NEES | 4 |
| NIS bias (whole run) | mean of per-run mean NIS | truncated-χ² mean ([12](12-the-validation-gate-bias.md)) |
| NEES windows × 6 | same, per contiguous time window | 4 |
| NIS windows × 6 | same | truncated-χ² mean |
| Robustness | track loss, NEES coverage | ≤ 1%, = 1.0 |

That is `2 + 2 × 6 = 14` statistical tests.

## Result

A three-valued verdict (`PASS` / `FAIL` / `INCONCLUSIVE`) with family-wise error
control, and a **resolution** reported on every criterion.

Measured family-wise false-alarm rate against a synthetic null: **6.5%**
(independent samples) and **0.4%** (with realistic within-run correlation), against
a nominal 5%. Uncorrected it would be 51%.

## Why

**Why plain arrays.** It means the statistics can be exercised against samples
drawn from the distribution a *correct* filter produces, with no EKF in the loop.
The false-alarm rate is then measurable directly over thousands of trials rather
than inferred. An earlier version could only test the gate *through* the filter,
and shipped a gate that failed 58% of seeds on a filter correct by construction —
see [05](05-what-the-gate-got-wrong.md).

**Why three-valued.** Once tracks diverge, per-run NEES is heavy-tailed enough that
the sample variance explodes and the confidence interval brackets the target *by
width alone*. That is ignorance, not evidence. A criterion whose interval is wider
than half the target reports `INCONCLUSIVE`, with the median alongside since it
stays interpretable when the mean does not.

**Why family-wise control.** Fourteen tests at 5% each gives
`1 − 0.95¹⁴ = 51%` chance that *some* test fires on a correct filter. Every test
uses a Šidák-corrected level: `z = 2.906` instead of 1.960, widening intervals by
48%. The correction is conservative here because the window statistics are
positively correlated with each other and with the whole-run statistic —
conservative is the safe direction, and the measured rate confirms it.

**Why windows.** A whole-run average dilutes an excursion confined to part of the
run. For an excursion of relative size `d` in one of `W` windows, the whole-run
mean moves by `d/W` while the window mean moves by `d`; the window interval is only
`√W` wider for having `W` times fewer samples. Net sensitivity advantage `√W` —
measured at 1.5–3.5× for `W = 6`. Not blindness versus sight; a quantified factor.

**Why resolution is reported.** The null is not exactly true. A bearings-only EKF
carries an intrinsic linearisation bias, so enough runs will eventually reject any
baseline. "Passed" therefore has to mean "no effect larger than X detected", and X
has to be stated.

## Verify

```sh
python3 -m pytest tests/test_evaluation.py -q
```

- `test_family_wise_false_alarm_rate_is_controlled` — 600 trials against a
  synthetic null, both with and without run-level correlation.
- `test_uncorrected_gate_would_have_failed_this_test` — pins the 51% arithmetic so
  the correction cannot be quietly removed.
- `test_wide_interval_is_inconclusive_not_a_pass` — the heavy-tail trap.
- `test_windowed_sensitivity_advantage_is_about_sqrt_n_windows` — measures both
  detection thresholds rather than asserting a story about them.

## Audit notes

- **6.5% exceeds the nominal 5%.** The excess is residual CLT skew at small window
  sizes — per-run window means over ~20 chi-square samples are not quite normal.
  Under realistic within-run correlation the rate drops to 0.4%, so the practical
  direction is conservative. The test asserts ≤ 8.5%, which is a deliberately loose
  ceiling.
- **`gate_windows = 6` is arbitrary.** It trades time resolution against
  per-window power and against multiplicity. No principled choice was made.
- **Several thresholds remain hand-set**: the 0.5 CI-width limit for
  `INCONCLUSIVE`, the 1% divergence limit, the 10% settling fraction. Only the
  Šidák level is derived.
- The gate verdict uses the **all-runs** NEES column, not survivors — see
  [11](11-divergence-vs-overconfidence.md) for why.
