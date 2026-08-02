# 03 — Validating the harness

## What we did

Built a **linear-measurement control**: the same pipeline with the measurement
model swapped for a linear one.

Everything else is shared with the real experiment — same truth generator, same
consistent initialisation, same constant-velocity prediction, same Joseph-form
update, same NEES computation. Only the measurement changes, from `atan2` to a
direct position observation.

With a linear measurement the Kalman filter is exactly optimal, so NEES **must** be
exactly 4.

## Result

**4.0017** against a target of 4.000, and flat in time — no structure across the
run (thirds all within 0.12 of nominal).

Separately, at `k = 0` the initial NEES is **4.04** over 3000 samples, with
variance 8 as chi-square(4) requires. That is a pure check on the sampler: the
estimate is drawn from `P0`, so the number tests initialisation and nothing else.

## Why

**This is what makes every other number attributable.** The bearings-only filter
shows a residual NEES bias. Without the control, that residual could be the
nonlinearity or it could be a defect in the truth generator, the initialisation,
the prediction step, the covariance update, or the NEES computation itself. The
control rules out all of the shared components at once and leaves exactly one
candidate: the bearing measurement.

The plan's rule — *a Phase 1 gate failure is a bug, not a phenomenon* — is
unusable without a way to tell those apart. This is that way.

**It was needed.** Before the control existed, the residual was chased through
three wrong hypotheses:

| Hypothesis | Test | Outcome |
|---|---|---|
| Bad initialisation | identical NEES curves at `p0` = 300, 150, 60 m | ruled out |
| Observability / manoeuvre | 4.176 → 4.128 across amplitudes 0–70° | ruled out |
| Truth/filter `Q` mismatch | substeps 50 → 2000 moves it < resolution | ruled out |

What did move it was measurement noise: at `sigma_bearing = 0.05°` NEES reaches
**8.85 on the very first update**, where the initial estimate is 47.7
bearing-sigmas off and the EKF linearises `arctan` across a 48σ arc. That pointed
at the measurement model, and the control confirmed it.

## Verify

```sh
python3 -m pytest tests/test_harness_control.py -q
```

- `test_linear_measurement_filter_is_exactly_consistent` — mean 4.0 ± 0.06, and no
  structure in time.
- `test_initial_nees_is_exactly_dim_by_construction` — 4.0 ± 0.12, variance 8.
- `test_process_noise_mismatch_is_below_the_resolution_floor` — justifies
  `truth_substeps = 50`.

## Audit notes

- **The control shares the prediction step**, so a defect there would be invisible
  to it *only if* it happened to affect linear and nonlinear measurements
  identically. That is unlikely but not impossible.
- **4.0017 is one sample.** The standard error at 400 runs is roughly 0.05, so
  this establishes "no bias larger than ~1.5%", not "no bias". A systematic error
  below that floor would not be caught.
- The control is run at the default `p0_pos = 300 m`. It has not been run at wide
  priors, where the nonlinear filter is worst — though with a linear measurement
  there is no reason to expect prior width to matter.
