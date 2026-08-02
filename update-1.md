# Agent task: kf2 follow-up

## Context

`kf2` is a bearings-only tracking study. A manoeuvring ownship observes a
constant-velocity target using angle measurements only. The finding is that the
EKF becomes badly overconfident as initial position uncertainty widens — NEES
departs from its target by up to 122% while NIS moves under 1% — and that a
cubature measurement update recovers 55–88% of that error.

Read `SUMMARY.md`, `plan.md`, and `README.md` before starting. `SUMMARY.md` is
the current account of findings and is the document most of these tasks update.

Work through the tasks in order. Tasks 1 and 2 are correctness issues and block
the rest. Report after each task rather than at the end.

---

## Invariants — do not break these

These are load-bearing for the project's credibility. If a task appears to
require violating one, stop and report instead.

1. **The linear-measurement control must still read ~3.990 (target 4.000).**
   This is what makes the residual attributable to the bearing nonlinearity. Any
   change to shared components — truth generator, initialisation, prediction,
   Joseph update, NEES computation — must leave it intact. Re-run it after every
   change to a shared component.
2. **No inverse crime.** Truth generation shares no code with the filter (fine
   substep integration vs. coarse exact-discrete model). Do not refactor these
   toward a common implementation, however tempting the duplication looks.
3. **Common random numbers.** Seeds attach to the scenario, not the estimator.
   Every estimator sees byte-identical measurement streams. Comparisons are
   paired.
4. **Šidák correction stays**, and the measured false-alarm rate against the
   synthetic null (currently 6.5% independent / 0.4% correlated) must be
   re-measured if the number of tests in the gate changes.
5. **Every reported result carries its resolution** — the smallest effect the
   test could have rejected. A pass means "no effect larger than X detected".
6. **Perturbation knobs default off**, including the validation gate.
7. **Config stays frozen with JSON round-trip.** Every result-affecting quantity
   lives in the scenario. New parameters go in `config.py`, not as literals.
8. **`evaluation.py` operates on plain arrays** and owns no models.
   `montecarlo.py` orchestrates and owns no statistics. Keep those boundaries.
9. All 105 existing tests keep passing. New behaviour gets new tests.

---

## Task 1 — Reconcile the NEES tables (blocker)

`SUMMARY.md` reports different NEES values for the same conditions in different
sections:

| Condition | Finding 1 | Finding 2 / 4 |
|---|---|---|
| EKF @ 600 m | 4.552 | +19.2% → 4.768 |
| Cubature @ 600 m | 4.192 | +8.7% → 4.348 |
| Cubature @ 1000 m | 4.465 | +14.8% → 4.592 |

Finding 3 anchors to 4.55 at 600 m, agreeing with Finding 1 and not Finding 2.

**Do:** determine why. Likely candidates are a different run count, a different
time window (terminal vs. time-averaged NEES), a different seed set, or the
oracle experiment predating a change to the harness.

**Then either:**
- re-run whichever table is stale so both derive from the same harness state,
  and note in `SUMMARY.md` that they do; or
- if the difference is intentional (e.g. terminal vs. time-averaged), label both
  tables explicitly with which statistic they report and add one sentence
  explaining why they differ.

**Acceptance:** no two tables in `SUMMARY.md` report different numbers for the
same condition without an explicit stated reason. Record what the cause was.

---

## Task 2 — Separate divergence from overconfidence (blocker)

Currently unstated: how diverged runs enter the NEES average. Track loss is 2.0%
at 800 m and 7.0% at 1000 m. If lost tracks are included, NEES at the wide end is
dominated by a few enormous outliers and is really measuring divergence rate. If
excluded, the statistic is conditioned on success and optimistically biased.

**Do:**
1. Determine and document the current behaviour.
2. Report **both**: NEES over all runs, and NEES conditional on track survival,
   alongside the existing track-loss rate. Add both to `results/sweep.json` and
   to the sweep table.
3. Use the survival criterion already implemented for track loss — do not invent
   a second one.

**Acceptance:** the sweep table has separate columns for all-runs NEES,
survivors-only NEES, and track loss. `SUMMARY.md` open item 1 is either resolved
or restated precisely in terms of the new numbers.

This likely changes the headline percentages. That is fine — update them
everywhere they appear, including Findings 2 and 4 and the interview narrative if
`plan.md` carries one.

---

## Task 3 — Iterated cubature update (new result)

The oracle diagnostic in Finding 1 shows two distinct mechanisms:

- at 600 m the oracle (Jacobian at ground truth) removes the whole error → the
  linearisation **point** is wrong
- at 1000 m the oracle does nothing while cubature works → linearisation
  **itself** is inadequate

Cubature addresses the second. Nothing currently addresses the first — which is
why the CKF residual is largest at 600 m relative to what the oracle shows is
achievable. IEKF was tried and failed, but IEKF iterates a *linearisation*, which
Finding 1 says is the wrong tool at wide priors. Iterating a sigma-point update
is a different object.

**Do:** implement an iterated cubature measurement update in `kf2/ckf.py`
(or a sibling module if that keeps the diff clean). Regenerate the sigma-point
set around the updated estimate and repeat the update, 1–3 passes, with the
iteration count as a scenario parameter.

Design notes:
- Use the standard IEKF-style formulation adapted to sigma points: the prior stays
  fixed at the predicted mean and covariance across iterations; only the
  linearisation/sampling point moves. Do not re-apply the prior each pass.
- Convergence criterion on the state delta, with a hard iteration cap.
- Keep prediction unchanged and shared with the EKF so exactly one thing differs.

**Acceptance:** sweep results for EKF / CKF / iterated CKF at every uncertainty
level, on identical streams, with the oracle column alongside as the achievable
target. State plainly whether iteration closes the 600 m gap toward the oracle,
and whether it costs stability at 1000 m.

**A negative result is a fine outcome** and should be reported as one, with the
mechanism if you can identify it. Do not tune the iteration count per
uncertainty level to manufacture a win.

---

## Task 4 — SNR-dependent measurement noise (new failure mode)

Currently `R` is constant. In a real passive sensor, angular accuracy is set by
SNR, so `R` varies with range and with fades. This adds a nameable failure mode —
constant-`R` assumption breaking during low-SNR periods — and connects the study
to the signal-processing layer it currently omits.

**Do:**
1. Add an SNR time series to the measurement model: range-dependent
   (`SNR ∝ 1/r²` for a passive receiver, parameterised so the scenario controls
   the reference SNR at a reference range), plus optional fades.
2. Map SNR to angular standard deviation via the CRLB for angle estimation. Put
   the mapping in one clearly-named function with the constant factored into a
   scenario parameter, and document the assumed array/estimator in a docstring
   comment. Exact array geometry does not matter here — what matters is that
   `σ_θ` falls out of SNR rather than being a free constant.
3. Run three filter configurations: constant `R` at the mean SNR, constant `R` at
   the best-case SNR, and true time-varying `R`. Report NEES for each.

**Default off.** With the knob off, all existing results must reproduce exactly.

**Acceptance:** a table showing the consistency cost of assuming constant `R`,
with fade depth as the sweep variable. Existing results bit-identical when the
knob is off.

---

## Task 5 — Plots

The sweep table is the headline result and currently exists only as numbers.

**Do:** add `scripts/plot.py` reading `results/sweep.json` and the `.npz` files,
writing to `results/figures/`. Matplotlib only, no seaborn, no styling
dependencies.

Figures, in priority order:

1. **The headline.** NEES and NIS vs. initial position uncertainty on one axis,
   both as departure from their own targets, with confidence intervals and the
   NIS resolution band shaded. The visual point is the divergence between the two
   curves.
2. **The fix.** EKF vs. CKF vs. iterated CKF NEES vs. uncertainty, with the
   oracle as a dashed floor and the pass threshold as a horizontal line.
3. **NEES vs. time** for a representative uncertainty, showing when the filter
   goes overconfident and whether it recovers.
4. **The gate effect.** Accepted-NIS and NEES vs. gate probability, with the
   naive 1.0 reference and the truncated-χ² reference both drawn.

Every figure: axis labels with units, and a caption in the filename or an
adjacent `.txt`. No figure without a stated N.

**Acceptance:** `python3 scripts/plot.py` regenerates all figures from committed
results with no manual steps.

---

## Task 6 — Reframe the narrative

`SUMMARY.md` Section 6 lists the runtime monitor and its ROC characterisation
under "deliberately not done", which reads as a shortfall against the original
plan. It is the opposite.

The plan's logic was: the error is unmeasurable at runtime, so detect the
*condition* and flag it. What the project actually found is a fix needing neither
truth nor runtime instrumentation — swap the measurement update. **A structural
fix that requires no monitor strictly dominates a monitor.** The monitor was a
workaround for not having a fix.

**Do:**
- Add this as the opening framing of Section 2, before Finding 1.
- Rewrite the Section 6 entry for the monitor to say it was superseded, not
  dropped. The other Section 6 items are correctly listed as out of scope.
- In Finding 2, restate the NIS ratio as a **lower bound**: NIS moved 0.9%
  against a resolution of 0.8%, so the effect is consistent with zero and the
  ratio is `≥135`, not `≈135`. Apply the same treatment anywhere else a ratio is
  computed against a value at the noise floor.
- Update all numbers changed by Tasks 1–4 wherever they appear across
  `SUMMARY.md`, `plan.md`, and `README.md`.

---

## Out of scope

Do not add: the runtime observability monitor and ROC, clutter and association
studies beyond the existing gate, IMM, multi-target or track swap, float32
numerics, latency benchmarking, tail-quantile bounds, or additional estimators
as a bake-off. These were considered and dropped deliberately; see `plan-full.md`.

Do not refactor for its own sake. Diffs should be traceable to a task above.

---

## Reporting

After each task, report:
- what changed, at file granularity
- which numbers moved, old → new
- test count and pass state
- the linear-measurement control value
- anything that surprised you, especially results that contradict `SUMMARY.md`

If a task produces a negative result, report it as a finding with its mechanism.
Do not adjust parameters to convert it into a positive one — the project's main
existing result (that the planned FEJ fix failed and why) came from reporting a
failure honestly, and that pattern is worth more than another win.