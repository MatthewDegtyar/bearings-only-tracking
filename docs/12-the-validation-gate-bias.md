# 12 — The validation-gate bias

## What we did

Built the validation gate as a **real component from the start** (`kf2/gating.py`),
even though Phase 1 has `pd = 1` and no clutter and every scan holds exactly one
bearing.

That decision paid off immediately: it surfaced a bias that would otherwise have
been discovered much later, or not at all.

## Result

**The baseline "failed" against a naive NIS reference of 1.0 — and the filter was
correct.** Measured NIS at a 99.7% gate: **0.974**. Truncated-χ² prediction:
**0.9709**. The reference was wrong, not the filter.

Sweeping gate tightness, 300 runs, `p0 = 300 m`:

| gate | accepted | NIS | truncated ref | naive ref | NEES |
|---|---|---|---|---|---|
| 0.9999 | 0.9999 | 1.004 | 0.9984 | 1.0 | 3.996 |
| 0.999 | 0.9989 | 0.992 | 0.9883 | 1.0 | 4.013 |
| 0.997 | 0.9967 | 0.974 | 0.9709 | 1.0 | 4.024 |
| 0.99 | 0.9868 | 0.927 | 0.9248 | 1.0 | 4.191 |
| 0.95 | 0.9422 | 0.770 | 0.7588 | 1.0 | **5.367** |
| 0.90 | 0.8729 | 0.637 | 0.6230 | 1.0 | **6.641** |

## Why

**Why gating biases NIS low.** A gate discards the *largest* innovations, so the
accepted set is a truncated sample. The naive expectation of 1.0 applies to the
untruncated distribution.

**Why the correction is exact rather than estimated.** Both the threshold and the
measurement dimension are known, so the truncated moments follow in closed form
from `x f_k(x) = k f_{k+2}(x)`:

```
E[X | X ≤ T]   = k F_{k+2}(T) / F_k(T)
E[X² | X ≤ T]  = k(k+2) F_{k+4}(T) / F_k(T)
```

**The size of the bias is strongly gate-dependent**, which is the practical point —
negligible at a loose gate, dominant at a tight one:

| gate | 0.9999 | 0.997 | 0.99 | 0.95 | 0.90 |
|---|---|---|---|---|---|
| E[NIS \| gated] | 0.998 | 0.971 | 0.925 | 0.759 | 0.623 |
| optimistic by | 0.2% | 2.9% | 7.5% | 24.1% | 37.7% |

## Two consequences that matter more than the correction

**1. The correction fixes the innovation baseline and *not* state-space
consistency.** NEES rises from 3.996 to 6.641 as the gate tightens, and the
gate-aware NIS reference does nothing about it. The state estimate is conditioned
on the same selection event, and that conditioning is not undone by re-referencing
the innovations. This is exactly what `plan.md` predicts for Phase 3, appearing
early.

**2. The loop is self-reinforcing.** Tightening the gate improves apparent NIS.
Anything adaptive built on raw NIS will walk itself into a confident, tightly-gated,
wrong filter.

At the 95% gate the state error is 34% worse than claimed while NIS sits 1.5% from
its *corrected* reference — a ~20× signal ratio, the same asymmetry as the main
result arriving by a different mechanism.

## Why the gate now defaults to effectively open

`gate_prob = 0.9999`. Every perturbation knob defaults off so each experiment moves
exactly one, and **a tight gate is a perturbation**. At 0.997 the gate rejects 0.3%
of true measurements — always the largest innovations — and measurably biases the
baseline. Phase 1 must not inherit that by accident. It stays finite rather than
infinite so the gating code path is always exercised.

Getting this wrong was a real error in an earlier build: the gate was left at 0.997
by default, and the resulting NIS bias was initially misread as a filter problem.

## Verify

```sh
python3 scripts/gate_sweep.py --runs 300
python3 -m pytest tests/test_gating.py -q
```

- `test_truncated_moments_match_monte_carlo` — closed form against 400 000 samples,
  four (dim, gate) combinations.
- `test_gating_biases_nis_downwards` — pins the table above.
- `test_gate_acceptance_rate_matches_the_gate_probability`
- `test_nis_matches_the_gate_aware_reference_not_the_naive_one` (end-to-end)

## Audit notes

- **The truncated reference assumes the pre-truncation innovations are χ²(1)** —
  i.e. that the filter is otherwise consistent. At tight gates that assumption
  fails: measured NIS sits *above* the reference (0.770 vs 0.7588 at 0.95), because
  the gate has by then broken the filter and inflated the pre-truncation
  innovations. So the correction **partially cancels the very signal it is meant to
  expose**. It is a diagnostic aid, not a repair.
- The gate sweep is run at `p0 = 300 m`, where the filter is otherwise consistent,
  so NEES departures are attributable to gating. It has not been run at wide priors
  where the two mechanisms would compound.
- Nearest-neighbour association is implemented and tested but barely exercised:
  with `pd = 1` and no clutter there is one candidate per scan.
