# 02 — The harness

## What we did

Built the simulator so that **truth generation shares no code with the filter**,
and quantified the resulting mismatch rather than tolerating it.

- `kf2/datagen.py` integrates the continuous-time system with 50 substeps per
  interval, injecting noise per substep (Euler–Maruyama).
- `kf2/ekf.py` propagates a coarse exact-discrete model with a closed-form `Q`.

Separately: named RNG streams keyed by `(seed, run, stream)`, and an initial
estimate **drawn from `P0`** rather than seeded at truth.

## Result

The Euler–Maruyama step covariance has a closed form. For `n` substeps of size
`h = dt/n`:

```
Var(p)    = q h³ (n−1)n(2n−1)/6     →  q dt³/3   as n → ∞
Cov(p, v) = q h² n(n−1)/2           →  q dt²/2
Var(v)    = q h n = q dt            (exact for every n)
```

At 50 substeps the truth is **2.98% quieter in position variance** and **2.0% in
cross-covariance** than the filter assumes, and **exact** in velocity variance.

That mismatch is below what the harness can resolve: raising substeps 50 → 2000
moves the linear-measurement control by less than 0.15, against a standard error
of ~0.05 per estimate.

## Why

**Why no shared code.** Handing the filter the same `f(x)` and `Q` that generated
the data assumes away model mismatch. Consistency results then look excellent and
mean nothing — the filter is being tested against its own assumptions. The
duplication between the two modules is deliberate and must not be refactored away.

**Why the mismatch is checked against the closed form, not against the filter.**
An earlier version compared the generator directly to the filter's `Q` with a 4%
tolerance. Since the scheme is analytically 2.98% away, that left roughly 1% of
headroom to detect an actual bug. Checking the generator against *its own* closed
form restores the margin (tolerance 1.5%, ≈5σ of Monte Carlo error at 200 000
trials) and pins the intentional mismatch separately.

**Why the initial estimate is drawn from `P0`.** Seeding the filter at truth with
a non-trivial `P0` makes NEES start at zero and reports a consistency the filter
has not earned.

**Why streams are keyed, not sequential.** A stream is a pure function of
`(seed, run, stream id)`. Runs therefore execute in any order — serial, parallel,
or individually — and give identical data. Adding a noise source later cannot
shift the streams that already exist.

## Verify

```sh
python3 -m pytest tests/test_datagen.py tests/test_rng.py -q
```

Key assertions:

- `test_vectorised_integrator_equals_the_explicit_substep_loop` — the fast path is
  algebraically identical to a naive substep loop on the same noise array.
- `test_em_step_covariance_closed_form_matches_the_weight_sums` — the
  `(n−1)n(2n−1)/6` collapse is checked against explicit sums.
- `test_the_intentional_mismatch_with_the_filter_is_pinned` — 0.9702 / 0.9800 /
  1.0000. If someone makes truth share the filter's `Q`, these become 1.
- `test_the_mismatch_vanishes_as_substeps_grow` — it must be a discretisation
  artefact, not a bug.
- `test_run_order_does_not_matter` — guards the parallel-safety property.

## Audit notes

- **The duplication looks like a refactoring opportunity and is not.** This is the
  most likely thing for a future contributor to "clean up" and thereby invalidate
  every consistency number in the project.
- **Reproducibility is scoped to a pinned numpy.** NumPy's NEP 19 allows
  `Generator` streams to change between releases. The claim is "reproducible from
  a seed and a scenario file, on a pinned environment" — no stronger.
- **The 2.98% mismatch is one-sided** (truth is quieter, so the filter is
  marginally conservative). Any story about the filter being biased *high* has to
  account for this pulling the other way.
