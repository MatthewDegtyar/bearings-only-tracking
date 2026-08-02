# 09 — Fixes that failed

Three attempts, all negative, all for the same underlying reason. They are
reported as findings because the pattern they share is the most transferable
thing in the project.

**The pattern:** each tries to find a *better linearisation point*. In a geometry
where one direction supplies no information, there is nothing to find it with —
and the measurement actively drags the point in the direction it cannot see.

---

## 9.1 — FEJ (first-estimates Jacobian): catastrophic

**What.** The planned fix, from the SLAM literature: evaluate Jacobians along a
linearisation trajectory propagated from the first estimate, which measurements
never correct.

**Result.** NEES **4926**, against an EKF baseline of 4.55 at `p0 = 600 m`.

**Why.** FEJ assumes SLAM's setting, where landmarks are **static**, so an
uncorrected linearisation trajectory stays near truth. Here the target *moves* and
its initial velocity is uncertain by 1.5 m/s — over 600 s that trajectory drifts
~900 m, and the Jacobian ends up evaluated somewhere worse than where the EKF was
evaluating it.

A lagged variant (linearise at the estimate from N steps ago) was also tried:
NEES 20.2 at lag 50, 3521 at lag 200. Same failure, scaled by the lag.

---

## 9.2 — Iterated EKF: worse, and unstable

**What.** Relinearise the update at the posterior and iterate, so the Jacobian ends
up evaluated closer to where the state actually is.

**Result.** 5.055 at `p0 = 600 m` against the EKF's 4.552 — worse. At
`p0 = 1000 m`, NEES 2.6 × 10⁶ — unstable.

**Why.** Iterating moves the linearisation point toward the posterior, and the
posterior has been displaced along the range direction by a measurement that
carries no range information. Each pass pushes it further.

---

## 9.3 — Iterated cubature: worse everywhere, catastrophic at the wide end

**What.** The reasonable objection to 9.2 is that IEKF iterates a *first-order*
linearisation, which the oracle diagnostic says is the wrong object. Iterating a
*sigma-point* update is a different thing. Implemented as iterated posterior
linearisation: the prior stays fixed, only the sampling distribution moves.
`iterations = 1` reduces algebraically to plain cubature — asserted exactly in a
test — so the comparison isolates iteration and nothing else.

**Result.** 400 runs per point, surviving tracks:

| p0_pos | CKF | iCKF | CKF loss | **iCKF loss** |
|---|---|---|---|---|
| 300 m | 4.126 | 4.511 | 0.0% | 0.0% |
| 450 m | 4.236 | 4.830 | 0.0% | 0.2% |
| 600 m | 4.350 | 4.931 | 0.0% | **5.5%** |
| 800 m | 4.343 | 4.936 | 1.5% | **19.0%** |
| 1000 m | 4.271 | 4.935 | 5.0% | **35.5%** |

**Why.** The damage is not gradual — the first extra pass does all of it, and
further passes change nothing:

| passes @ 1000 m | NEES (surv) | track loss |
|---|---|---|
| 1 (= plain CKF) | 4.060 | 5.3% |
| 2 | 4.881 | 40.7% |
| 3 | 4.789 | 41.3% |
| 5 | 4.829 | 41.3% |

So the iteration converges quickly to a **fixed point that is worse than where it
started**. A single pass linearises about the *prior*, which is where the prior's
information actually is. Iterating moves the linearisation point to the posterior,
which along the weakly observable range direction has been displaced by a
measurement carrying no information there. The fixed point sits somewhere the data
never justified, and the bearing supplies no restoring force to pull it back. The
prior would regularise this, except the prior covariance is largest in exactly that
direction — so the gain is largest there too.

**A hypothesis that was wrong, recorded because it was the obvious one.** The
expectation was a confidence spiral: sampling from a shrinking posterior makes the
bearing look more linear, the linearisation-error term Ω falls, `S` falls, the
covariance contracts further. So the alternative was implemented — hold the
sampling spread at the prior, move only the point. Result: 4.457 and 41.0% loss
against 4.457 and 39.5%. **No meaningful difference.** The failure is about where
the point goes, not how wide the sampling is. Both variants are kept behind
`ckf_sample_from` precisely because the distinction is what rules the hypothesis
out.

---

## Verify

```sh
python3 -m pytest tests/test_ckf.py -q -k "iterat or sample_from"
python3 scripts/sweep.py --runs 400 --estimators ckf,ickf
```

- `test_one_iteration_reduces_exactly_to_plain_cubature` — makes the comparison
  clean.
- `test_iterating_degrades_rather_than_improves`
- `test_sample_from_mode_does_not_explain_the_failure`

## Audit notes

- **FEJ and IEKF results are ad-hoc measurements**, made before those variants were
  built into the harness, at 300 runs. Neither is a committed estimator and neither
  has a regression test. The iterated *cubature* result is committed and tested.
- **The iteration count was not tuned per uncertainty level.** The 1/2/3/5 sweep is
  reported in full precisely so that a favourable cherry-pick is visible if
  attempted.
- **"Same underlying reason" is an interpretation.** The three failures are
  consistent with it, but only the iterated-cubature case has the fixed-point
  evidence. FEJ's failure is adequately explained by trajectory drift alone.
