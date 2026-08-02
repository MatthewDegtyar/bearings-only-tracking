# 05 — What the gate got wrong

The gate was wrong three times. All three errors biased the same way: **toward
passing filters that should have failed**. One of them caused the implementation
to be scrapped and rewritten.

This document exists because the failures are more instructive than the successes,
and because an auditor should know the machinery has been wrong before.

---

## Bug 1 — a criterion that could not reject was reported as a pass

**Symptom.** The gate reported `PASS` on a filter with mean NEES of **7.5 million**.

**Cause.** Once tracks diverge, per-run NEES is heavy-tailed. The sample variance
explodes, the CLT interval widens to `[−7.3e6, 2.2e7]`, and that interval brackets
the target of 4 *by width alone*. The criterion asked "does the interval contain the
target" and never asked whether the interval could have excluded anything.

**Fix.** Three-valued verdicts. An interval wider than half the target reports
`INCONCLUSIVE`, which is not a pass. The median is reported beside the mean — 42.9
against an expected 4, in that case, which is the actual story.

**Pinned by** `test_wide_interval_is_inconclusive_not_a_pass`.

---

## Bug 2 — whole-run averages could not see a late-onset failure

**Symptom.** A filter grossly inconsistent for its entire final quarter passed.

**Cause.** The old shape criterion allowed 25% of steps outside the band — 150 of
601 — and the whole-run bias test diluted such an excursion 4:1. That is precisely
the signature of observability degrading over a run, i.e. the thing the project
exists to measure.

**Fix.** The run is split into contiguous windows and the bias test applied to
each; the criterion is the worst window. The band-exit fraction survives as a
printed diagnostic, because as a pass/fail it needs a threshold nobody can derive.

**Pinned by** `test_windowed_criterion_catches_what_the_whole_run_test_misses`,
which builds runs clean for five sixths and overconfident in the last sixth, and
asserts the whole-run criterion is fooled while the windowed one is not.

---

## Bug 3 — track loss was judged at the final step only

**Symptom.** A track that lost lock at t = 400 and drifted back inside the
threshold by t = 600 counted as healthy.

**Cause.** `diverged = final_pos_err > threshold`. The per-run maximum was computed
and written to CSV, but never used in the verdict.

**Scale of the error.** On a wide-prior scenario the old rule reported **5.5%**
divergence where the true rate is **54%** — 97 of 200 runs lost lock and recovered.
A tenfold under-report of a headline metric.

**Fix.** Track loss is "position error ever exceeded the threshold after a settling
period", with the final-step figure reported alongside. The settling period keeps a
wide prior from scoring as divergence on its own initial error.

**Pinned by** `test_divergence_is_not_final_step_only` and `survivor_mask`, which is
the single definition of survival shared with the consistency reports.

---

## Bug 4 — the one that caused the rewrite

**Symptom.** After fixing bugs 1–3, the gate **failed 14 of 24 seeds on a filter
that was correct by construction** — a 58% false-alarm rate.

**Cause.** The windowed criterion (bug 2's fix) added 12 tests. With the 2 whole-run
tests that is 14, each at α = 0.05, with **no multiplicity correction**. Predicted
family-wise rate `1 − 0.95¹⁴ = 51%`; observed 58%.

The breakdown confirmed it was the windows specifically:

| criterion | seeds failed / 24 | nominal |
|---|---|---|
| NIS windows | 9 | — |
| NEES windows | 8 | — |
| NEES bias (whole run) | 2 | ~1.2 |
| NIS bias (whole run) | 1 | ~1.2 |

The whole-run criteria were correctly calibrated. The baseline passing was seed
luck, not a property of the filter.

**The deeper miss.** Nothing measured the gate's own false-alarm rate. The tests all
passed; they simply all assumed the same wrong thing.

**Fix.** Šidák correction across all 14 tests, *and* a structural change: the
evaluation layer was rewritten to take plain arrays so its false-alarm rate can be
measured against a synthetic null with no filter in the loop. See
[04](04-the-gate.md).

**This is why the project was rewritten from C++ to Python.** The C++
implementation had been reported as verified when it was not. The rewrite was not
about the language; it was about restructuring so that the claim "this gate is
calibrated" became directly testable.

---

## Verify

```sh
python3 -m pytest tests/test_evaluation.py -q
```

Every bug above has a named regression test. `test_uncorrected_gate_would_have_failed_this_test`
pins the 51% arithmetic specifically so the correction cannot be silently removed.

## Audit notes

- **All four bugs biased toward passing.** That is not a coincidence worth
  ignoring — a gate is written by someone who wants it to pass. Any new criterion
  should be assumed to have the same bias until measured against a null.
- The 58% figure came from a 24-seed sweep of the old C++ build, which no longer
  exists. It is not reproducible from this repository; the *arithmetic* behind it
  is, and is pinned in a test.
- Bugs 1–3 were found by inspection and adversarial probing. Bug 4 was found only
  by running the gate repeatedly on known-good data. That technique is cheap and
  was not applied until late.
