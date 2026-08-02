# 01 — The question

## What we did

Framed the problem as an asymmetry between two consistency diagnostics, and
chose a domain where that asymmetry occurs naturally.

**NEES** (normalised estimation error squared) compares the filter's actual state
error to the uncertainty it claims. For a consistent filter with an `n`-dimensional
state, `E[NEES] = n` — here 4. It **requires ground truth**, so it exists only in
simulation.

**NIS** (normalised innovation squared) compares measurement residuals to their
predicted spread. `E[NIS] = 1` for a scalar measurement. It **requires nothing**
beyond what the filter already computes, so it is what you have on real data.

The goal: find one *mechanical* cause — structural, not a tuning choice — that
moves NEES and not NIS, then fix it.

**Domain: passive bearings-only tracking.** A manoeuvring ownship observes a
constant-velocity target using angle measurements alone.

## Result

The frame is the right one, and the domain choice is load-bearing.

## Why

**Why the asymmetry matters.** If a real failure mode moves NEES but not NIS, then
nothing computable at runtime will detect it. Any correction must be calibrated in
simulation and deployed without truth. That constraint is what makes this an
engineering question rather than a tuning exercise.

**Why not RMSE.** RMSE cannot distinguish "large error, honestly reported" from
"large error, confidently denied". Only the second is a filter failure. A filter
with a wide but accurate covariance still responds correctly to new data; a filter
with a small covariance and large error has locked out its own correction channel.
RMSE is blind to that distinction, which is the entire subject.

**Why bearings-only.** Range is unobservable from a single bearing and becomes
observable only after an ownship manoeuvre. So the failure mode occurs *natively*
rather than having to be manufactured — one geometry parameter sweeps the system
from well-conditioned to badly conditioned without touching the noise model. A
range-bearing radar is fully observable from one measurement and the interesting
failure would have to be constructed, which makes for a weaker demonstration.

**Why simulation.** NEES requires truth, and truth is the entire instrument.
Without it there is no way to establish that a runtime-available quantity fails to
track the real error — which is the central claim.

## Verify

The state dimension and expected values are asserted directly:

```sh
python3 -m pytest tests/test_evaluation.py -q
```

`test_n_gate_tests_matches_what_evaluate_runs` pins the NEES target at 4 and the
NIS target at 1 (before gate correction — see [12](12-the-validation-gate-bias.md)).

## Audit notes

- **This is simulation only.** A correction calibrated in simulation inherits the
  simulator's assumptions. The mitigation is that the mechanism found here is
  *geometric* — it depends on uncertainty relative to range, which transfers —
  rather than on a noise model, which does not. That is an argument, not a proof.
- **"Mechanical" is doing work in the problem statement.** The result would be far
  weaker if the cause turned out to be a tuning choice. See
  [07](07-the-mechanism.md) for how that was ruled out.
