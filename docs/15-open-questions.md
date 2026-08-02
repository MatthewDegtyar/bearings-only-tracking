# 15 — Open questions

What is unresolved, roughly in order of how much it would change the conclusions.

---

## 1. Divergence is unaddressed, and it is the harder problem

At `p0 = 1000 m`: 7% track loss for the EKF, 5% for the CKF, **6% for the oracle**.
A perfect Jacobian barely helps, so divergence is **not** a symptom of the
linearisation mechanism — it is a separate failure with its own cause, and nothing
here addresses it.

**What would resolve it.** The same treatment the linearisation mechanism got: find
a diagnostic that separates "lost because the geometry was ambiguous" from "lost
because the filter was overconfident", then an oracle-style intervention to test
whether any implementable estimator could prevent it.

---

## 2. The fourth-power law has no committed script or test

[08](08-the-fourth-power-law.md) is the quantitative core of the result and the
weakest-linked part of the repository: an ad-hoc measurement, a heuristic
derivation, and no regression test.

**What would resolve it.** A symbolic derivation from the Hessian of `atan2`, a
committed `scripts/scaling.py`, and a test asserting the exponent over a range of
`p0`.

---

## 3. The oracle is not perfectly consistent either

It sits at +1.7–4.1%, not 0%. Some residual survives even a perfect linearisation
point. Candidates: higher-order terms, the 2.98% process-noise mismatch, or the
settling of a wide prior. Not chased.

**What would resolve it.** Run the oracle with `truth_substeps` raised and `q`
matched exactly, and see how much of the residual closes.

---

## 4. Whether the CKF is correct or merely conservative

It reduces NEES toward nominal without overshooting below it, and it does not
inflate where there is nothing to inflate (300 m: 4.126 vs the EKF's 4.136). That
is suggestive but not decisive.

**What would resolve it.** Compare against an EKF with `R` inflated to match the
CKF's `S`. If the inflated EKF reproduces the CKF's NEES, the mechanism is
conservatism; if it does not, the cubature update is capturing real structure.

---

## 5. Several thresholds are still hand-set

`gate_windows = 6`, the 0.5 CI-width limit for `INCONCLUSIVE`, the 1% divergence
limit, the 10% settling fraction, and `divergence_pos_error = 2000 m` as an absolute
distance. Only the Šidák level is derived.

The track-loss threshold is the one that matters most: it is **not scale-free**, and
on the wide-prior test the settling period excluded 65 of 200 runs, so the reported
rate moves with a knob unrelated to filter quality.

**What would resolve it.** Express track loss relative to initial uncertainty or to
the filter's own predicted σ.

---

## 6. Gate multiplicity is controlled but the window count is arbitrary

The Šidák correction delivers a measured 6.5% family-wise rate against a nominal 5%
(and 0.4% under realistic correlation). But `W = 6` was chosen, not derived, and it
trades time resolution against per-window power against multiplicity.

**What would resolve it.** Sweep `W` and measure detection power against a
known localised excursion at fixed family-wise α.

---

## 7. Interactions between the failure modes are unexplored

Every experiment moves one knob. So:

- gating × wide prior — the gate bias and the linearisation bias both inflate NEES;
  no measurement of how they compound
- mis-specified `R` × wide prior — [13](13-snr-and-the-control.md) is run only at
  `p0 = 300 m`
- clutter and `pd < 1` are implemented and tested but never exercised in a result

The one-knob discipline is correct for attribution, but it means nothing is known
about the combinations, which is what a real system faces.

---

## 8. Scope limits worth restating

- **Simulation only.** A correction calibrated in simulation inherits the
  simulator's assumptions. The mitigation — that the mechanism is geometric and so
  transfers — is an argument, not a proof.
- **One geometry.** A single ownship manoeuvre law, one target trajectory, one
  range regime. The branch-cut scenario is a rotation of the same problem, not an
  independent one.
- **The regime is chosen.** "The EKF is badly overconfident" is true at
  `p0 ≳ 450 m` and false at 300 m. The fourth-power law is the honest statement of
  scope.
- **Reproducibility is pinned to a numpy version.** NEP 19 permits `Generator`
  streams to change between releases.
