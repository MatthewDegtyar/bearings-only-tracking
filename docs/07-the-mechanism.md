# 07 — The mechanism

## What we did

Built an **oracle diagnostic**: an EKF whose Jacobian is evaluated at ground truth
instead of at its own estimate. Everything else is identical — same prediction,
same gate, same measurement stream.

It is **not implementable**. It exists solely to answer one question: if you gave
the filter a perfect linearisation point, would the error go away?

## Result

400 runs × 600 s, surviving tracks:

| p0_pos | EKF | **oracle** | CKF | oracle track loss |
|---|---|---|---|---|
| 300 m | 4.136 | **4.069** | 4.126 | 0.0% |
| 450 m | 4.328 | **4.069** | 4.236 | 0.0% |
| 600 m | 4.770 | **4.091** | 4.350 | 0.0% |
| 800 m | 5.719 | **4.090** | 4.343 | 3.0% |
| 1000 m | 7.273 | **4.165** | 4.271 | 6.0% |

**Among surviving tracks the oracle sits at 4.07–4.17 at every uncertainty level.**
A correct Jacobian restores consistency everywhere the track is held. So the
mechanism is the **linearisation point**.

Two things the oracle does *not* do:

- It does not prevent divergence — still 6% track loss at 1000 m against the EKF's
  7%. Divergence is a separate mechanism.
- When an oracle track *is* lost, it is lost badly: its 24 lost runs average NEES
  97 (max 499), which drags its all-runs figure to 9.736, *past* the EKF's 8.878.

## Why

**Why an oracle at all.** "The EKF is overconfident because of linearisation" is a
story until something separates the *linearisation point* from *linearisation
itself*. The oracle does exactly that: it removes the point error while keeping the
first-order approximation. If consistency returns, the point was the problem.

**Why the mechanism is structural, not a tuning choice.** The Jacobian is evaluated
at the filter's own estimate because that is the only point the filter has. No
setting of `q`, `R`, or `P0` changes that. The oracle shows the cost is real and
bounded; nothing available at runtime collects it.

---

## A correction: this document previously claimed two mechanisms

An earlier version of `SUMMARY.md` stated that at 1000 m *"the oracle does nothing
while cubature works"*, concluding there were two distinct mechanisms — a wrong
point at moderate uncertainty, inadequate linearisation at wide.

**That was wrong.** It was an artefact of averaging over diverged runs:

| est @ 1000 m | all runs | survivors | median | lost | mean NEES of lost |
|---|---|---|---|---|---|
| EKF | 8.878 | 7.273 | 4.77 | 28 | 30.2 |
| CKF | 4.591 | 4.271 | 3.97 | 20 | 10.7 |
| **oracle** | **9.736** | **4.165** | **3.97** | 24 | **97.0** (max 499) |

The oracle's all-runs figure was 24 catastrophic runs, not a failure to fix
overconfidence. Separating survival (see [11](11-divergence-vs-overconfidence.md))
shows **one** mechanism plus a separate divergence problem.

A second, smaller error compounded it: the original oracle numbers came from a
300-run ad-hoc script while the tables came from a 400-run sweep, and the two
disagreed by 0.2 in NEES for no stated reason. Taking the sweep's 400 per-run means
and averaging only the first 300 reproduced the old numbers to three decimals
(4.552 / 4.192 / 4.465), confirming run count as the whole difference. The oracle
is now a first-class estimator inside the harness so both cannot drift apart again.

## Verify

```sh
python3 scripts/sweep.py --runs 400 --estimators ekf,ckf,oracle
python3 -m pytest tests/test_ckf.py -q -k oracle
```

- `test_oracle_is_registered_and_uses_truth`
- `test_oracle_beats_the_ekf_where_the_point_is_the_mechanism`

## Audit notes

- **The oracle is a bound, not a target.** It requires truth. Quoting it as
  "achievable" would be wrong; it is what *no* implementable estimator can beat by
  improving the linearisation point alone.
- **The oracle is not perfectly consistent either** (4.07–4.17, i.e. +1.7–4.1%).
  Some residual survives even a perfect Jacobian. That residue is unexplained — it
  may be higher-order terms, or the process-noise mismatch, or the settling of the
  wide prior. It has not been chased.
- **The all-runs vs survivors distinction was the difference between a right and a
  wrong conclusion here.** Any future estimator comparison at wide priors must
  report both.
