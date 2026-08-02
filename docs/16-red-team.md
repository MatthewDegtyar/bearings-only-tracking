# 16 — Red team

Four independent adversarial reviews were run against the finished project —
statistics, estimation theory, implementation correctness, and claims-vs-evidence
— each with the brief to find real problems rather than to be reassuring.

They found a lot. This document records every finding, whether it was verified,
and what was done. **Three of them changed a headline claim.**

---

## Verified and fixed

### R1 — The linear-measurement control was blind to what it claimed to validate

**Severity: MAJOR.** This undermined the attribution claim the whole project rests on.

`docs/03` said the control shares "the same constant-velocity prediction, the same
Joseph-form update, the same NEES computation" and therefore "rules out all of the
shared components at once". It did not. The control **re-implemented the Kalman
filter inline**, importing only the `F` and `Q` matrices.

Verified by sabotage — corrupting the real `BearingsOnlyEKF.predict` (Q inflated
15%) and `.update` (Joseph term dropped):

```
control BEFORE sabotage: 3.9609
control AFTER  sabotage: 3.9609      <- unchanged to the last digit
```

**Fixed.** The control now subclasses the real `BearingsOnlyEKF` and overrides
only the measurement model, so `predict`, `update` and `_symmetrise` are the real
ones. NEES computation was extracted to `evaluation.nees_of` and is now shared
with the Monte Carlo driver. Three new tests assert the control is *sensitive*:
`test_control_detects_a_sabotaged_prediction`,
`test_control_detects_a_sabotaged_update`, and `test_control_shares_the_real_filter`
(a structural check that it cannot fork the implementation again).

### R2 — The INCONCLUSIVE guard certified a 15% error as PASS

**Severity: MAJOR.** With `max_ci_width_frac = 0.5`, a criterion was allowed a 25%
resolution. The oracle at p0 = 1000 m had **NIS = 1.150, +15.2%, resolution 16.4%,
verdict PASS** — a filter whose innovations are 15% larger than claimed, certified
consistent. Since the thesis rests on NIS *passing*, this was load-bearing.

**Attempted fix, withdrawn.** Tightening the limit to `0.25` (resolution better
than 12.5%) made *every windowed NEES criterion* inconclusive — window resolution
is ~13% by construction. A per-metric limit of 2.5% for NIS did the same to the
windowed NIS criteria (~3.7% at a 75-step window). Windowed criteria inherently
have less power, so any absolute resolution floor destroys them first.

**Actual fix: reporting discipline, not a threshold.** "PASS at 16.4% resolution"
is not a false statement — it says no effect above 16.4% was found, which is true.
The defect was in *citing* it as evidence of consistency without its resolution.
Every criterion already carries its resolution; the rule is now that no PASS is
quoted without it. The knob remains, defaulted to inert, for a study with the run
count to afford a tighter NIS limit.

Recorded because the failed attempt is the informative part: a guard that fires on
everything is not a stricter guard, it is a broken one.

### R3 — Common random numbers broke between `pd` variants when clutter was on

**Severity: MAJOR** for Phase 3; no effect on any published number, since every
result here runs at `clutter_rate = 0`.

`datagen.py` drew the clutter insertion position *inside* `if detected[k]`, so a
missed detection skipped a draw and desynchronised the stream. Measured: 171 of
200 steps had different clutter bearings between `pd = 1.0` and `pd = 0.6`,
directly contradicting the module's own claim that the streams stay aligned. The
existing test passed only because it ran at `clutter_rate = 0`.

**Fixed.** The draw is hoisted out of the branch; 171/200 → 0/200.

---

## Verified and rewritten

### R4 — The headline was quoted from a point the gate refuses to interpret

**Severity: CRITICAL.** Two reviewers found this independently.

The headline pair was "+82% NEES against +0.9% NIS" at p0 = 1000 m. At that point:

- the NEES criterion has **resolution 47.9%**, so by the project's own rule
  (`a criterion that cannot reject is not a pass`) it is **INCONCLUSIVE**;
- **`nis_verdict` is FAIL** — NIS *did* detect something there, while the prose
  said "consistent with zero";
- track loss is 7%, which `docs/06` itself calls confounded;
- and the pair mixed populations — +82% is survivors-only, +0.9% is all-runs.

**Rewritten.** The headline is now **p0 = 600 m**: NEES +19.2% (resolution 11.1%,
**FAIL**), NIS +0.43% (resolution 0.8%, **PASS**), **zero track loss**, both from
the same population. 1000 m is quoted only as the divergence-confounded extreme.

### R5 — "Lower bound of ≥ 90" was a ratio of two point estimates

**Severity: CRITICAL.** The reasoning given — "NIS is at its noise floor, so the
denominator is an upper limit on an effect that may be nil" — is backwards. Being
at resolution means the effect cannot be distinguished from zero; it does **not**
cap the true effect at the measured value. The true NIS departure could be
*larger*, which makes the ratio *smaller*.

A conservative bound needs (lower limit of numerator)/(upper limit of denominator):

| | point ratio | conservative bound |
|---|---|---|
| p0 = 600 m | 44 | **7** |
| p0 = 1000 m | 93 | **20** |

**Rewritten.** The ratio is now quoted as a point estimate with its conservative
bound stated beside it, and the primary claim is made at the level of *verdicts*
— the gate fails on NEES and passes on NIS at the same operating point — which
does not depend on a ratio at all.

### R6 — It is not blindness. It is attenuation, and it is measurable

**Severity: MAJOR**, and the most valuable finding of the four.

The prose said the error "lives in the state space and never reaches the
innovations". It does reach them. Measuring the innovation-direction covariance
error `E[(He)²]/(HPHᵀ)` directly:

| p0 | innovation-direction covariance understated by | mean `HPHᵀ/S` | predicted NIS departure | observed |
|---|---|---|---|---|
| 600 m | 7% | 0.060 | **+0.43%** | +0.43% |
| 1000 m | 14% | 0.061 | **+0.87%** | +0.88% |

The prediction matches observation to two decimal places.

**The mechanism is attenuation, not blindness.** The state-derived part of the
innovation variance, `HPHᵀ`, is only ~6% of `S`; the rest is measurement noise
`R`. So a 14% error in the state-derived part appears in NIS as
`14% × 0.06 = 0.87%`. NIS is not looking away — it is looking through a 16×
attenuator.

This is strictly better than the original claim, because it is quantitative and it
predicts. It also yields a **ceiling**: in this geometry no amount of state-space
overconfidence can move NIS by more than about **6%**. And it sharpens the SNR
control (`docs/13`): a mis-specified `R` corrupts the `R` channel, which is 94% of
`S` and therefore *not* attenuated — which is exactly why NIS sees that one.

**Rewritten** throughout, replacing "blind" with the measured attenuation factor.

---

## Verified, and now stated as limitations rather than results

### R6b — The cubature fix is frame-dependent, confirmed by a paired rotation

**Severity: CRITICAL for the magnitude of the fix claim.** Third-degree cubature
points lie along the columns of the Cholesky factor of P, so what the rule
captures of the bearing's curvature depends on the line-of-sight angle. The EKF is
rotation-equivariant; the CKF is not.

A first test rotated the scenario and re-drew the noise, which is valid in
distribution (isotropic process noise, isotropic P0, rotation-covariant dynamics)
but **unpaired** — the EKF column wandered by ~0.4, i.e. sampling noise. Redone
paired, rotating the realised trajectory rather than re-drawing it:

| rotation | EKF | CKF | recovered |
|---|---|---|---|
| 0° | 4.4854 | 4.1736 | 64% |
| 22.5° | 4.4854 | 4.1784 | 63% |
| 45° | 4.4854 | 4.3773 | **22%** |
| 67.5° | 4.4854 | 4.3628 | 25% |
| 90° | 4.4854 | 4.1726 | 64% |

EKF drift across all rotations: **< 1e-12**, i.e. exact invariance — which is what
makes this a clean measurement rather than a change of problem. 250 runs, p0 = 600 m,
paired: the same noise realisation is *rotated*, not re-drawn.

**The benefit swings by a factor of ~3 on the orientation of the coordinate frame
alone.** "55% recovery at 600 m" was one angle out of a 22–64% range.

**Two candidate mechanisms have now been tested and both are refuted.**

*Reviewer's:* captured excess ∝ `sin²(2φ)`, hence nothing at 0°/90° and double at
45°, so the CKF should be worst at 0°/90°. The data shows the opposite, and the
observed pattern (good at 0°/22.5°/90°, bad at 45°/67.5°) is not symmetric about
45°, so it is not a function of 2φ at all.

*Mine:* that the culprit was the **Cholesky** factor specifically. A degree-3 rule
reproduces mean and covariance for any square root `P = S Sᵀ`, so all choices are
equally valid to third degree — but the term at issue is fourth order, which the
rule does not integrate by design, so what it captures is incidental to where the
points land. Cholesky picks the lower-triangular `S`, which is tied to coordinate
ordering; the eigen factor `S = V Λ^½` has columns `√λᵢ vᵢ` (the principal axes of
P), which rotate with the problem. Predicted: swapping to the eigen factor should
restore equivariance. **Measured: it changes nothing.**

| rotation | CKF, Cholesky | CKF, eigen factor |
|---|---|---|
| 0° | 4.2034 | 4.2026 |
| 22.5° | 4.2049 | 4.2047 |
| 45° | 4.4034 | 4.4000 |
| 67.5° | 4.3992 | 4.4016 |
| 90° | 4.2027 | 4.2026 |

**Resolved on a third attempt, by isolating a single update instead of theorising.**

A single CKF update, inputs rotated and outputs un-rotated, is *not* equivariant:
state error up to 1.5 m and covariance error 6560 at 45°, against the EKF's 1e-16.
It is exact at 0° and 90° (where a rotation maps axes onto axes) and worst in
between — the signature of Cholesky's basis dependence. Tracing it back, the
**sigma-point set itself** differs by 2049 after un-rotating.

The cause: a square root is not unique (`P = S Sᵀ` holds for `S` and `SQ`, any
orthogonal `Q`). Cholesky picks the lower-triangular one, defined by coordinate
*ordering*, so it is welded to the axes. A degree-3 rule reproduces the mean and
covariance for *any* choice, which is why every choice looks equally valid — but
the term that matters here is degree 4, which the rule does not integrate by
design. So what it captures depends on where the points sit.

Why the eigen-factor fix appeared to fail — max point-set error after un-rotating:

| `P` | Cholesky | eigen factor |
|---|---|---|
| anisotropic (in-run) | 351 | **0.000** |
| isotropic (`P0`) | 2309 | **2309** |

With distinct eigenvalues the eigen factor *is* exactly equivariant. But `P0` is
isotropic by construction (`diag(p0², p0², pv², pv²)`), so its eigenbasis is
**undefined** and `eigh` returns a canonical axis-aligned one regardless of
rotation. No square root can be equivariant there — there is no preferred basis to
be equivariant to.

And the first update is exactly where the damage is done: the EKF–CKF gap is 0.81
at k = 1 and only decays afterwards (see [08](08-the-fourth-power-law.md)). The
rule is frame-locked at the one moment that matters, which is why swapping the
factor changed nothing downstream.

**This is a real limitation of a 3rd-degree rule applied to a 4th-order problem,
not a bug.**

### R6c — Resolved: a 5th-degree rule removes the frame-dependence entirely

The prediction was that a degree-5 rule, which integrates the fourth-order term by
design, should make the answer independent of point placement. Built
(McNamee–Stenger, 25 effective points at n = 4) and verified exact through degree
5 — `E[x⁴] = 3.0000` against degree-3's `4.0000`, failing at degree 6 as it must
(9 against a true 15).

Single-update equivariance error fell ~200×, from 4542 to 31.5. And the Monte
Carlo, paired rotation, 150 runs, p0 = 600 m:

| rotation | EKF | CKF degree-3 | recovered | **CKF degree-5** | **recovered** |
|---|---|---|---|---|---|
| 0° | 4.5444 | 4.1750 | 68% | **4.2537** | **53%** |
| 22.5° | 4.5444 | 4.1755 | 68% | **4.2537** | **53%** |
| 45° | 4.5444 | 4.3961 | 27% | **4.2533** | **53%** |
| 67.5° | 4.5444 | 4.4027 | 26% | **4.2535** | **53%** |
| 90° | 4.5444 | 4.1733 | 68% | **4.2537** | **53%** |

**The recovery collapses to 53%, stable to ±0.0004 in NEES across every
rotation.** The 26–68% spread was entirely an artefact of the degree-3 rule.

Two consequences worth stating plainly. The original 55% figure was near-correct
by luck — it sat in the middle of the artefact's range, with favourable angles
reading 68% and unfavourable ones 27%; degree-3 never gives the right answer, it
merely crosses it. And **every recovery figure in the project was computed with
degree-3 and is therefore suspect**; the 7–92% range across the p0 sweep has been
regenerated with degree 5.

Degree 5 is now the default (`ckf_degree`), with degree 3 retained solely to
reproduce this finding. A small frame-dependence survives at degree 6 — the 31.5
residual above — but it is below Monte Carlo noise here. So the frame-dependence is established and the explanation is
not; the isotropic-prior derivation likely fails because the covariance is strongly
elongated along range after a few updates, so the Cholesky columns are not
axis-aligned in the first place.

**Status: the fact is reproducible, the mechanism is open, and every recovery
figure should be quoted as a range over geometry until it is resolved.**

### R7 — The 450 m verdict flip does not replicate across seeds

The claim "at 450 m it flips the verdict outright: EKF FAIL → CKF PASS" holds on
the shipped seed and on no other tested seed (EKF passes at seeds 1, 2, 3). The
margin is 1.2 pp against a 7.0 pp half-width. **Demoted** to a note that the two
estimators straddle a threshold at that point, with the caveat that it is a
one-seed result.

### R8 — Recovery percentages carry no uncertainty, and the range excluded two points

"Recovers 55–92% across the regime" omitted 300 m (7%) and 450 m (28%) — the two
points where the fix barely helps. **Corrected to 7–92%, rising with p0.** The
7% figure is derived from 3.4% vs 3.1% against a 5.8% resolution and is not
distinguishable from zero; that is now said.

### R9 — Survivor conditioning shifts the null, and it was not corrected

Conditioning on `max pos_err < 2000 m` preferentially removes high-NEES runs, so a
*correct* filter conditioned identically has `E[NEES | survived] < 4`. Measured
among survivors at 1000 m, NEES rises monotonically with max position error
(oracle 3.63 / 3.82 / 4.20 / 5.00 by quartile). So comparing survivor NEES to 4 is
comparing to the wrong target. Sensitivity: the 92% recovery figure becomes 86% at
a conditional target of 3.8 and 82% at 3.6.

This is exactly the truncation correction the project applies to NIS
(`truncated_chi2_moments`) and declines to apply to NEES. **Recorded as an open
item**; the fix is to estimate the conditional target by applying `survivor_mask`
to the linear-measurement control at a matched loss rate.

### R10 — The `(σ/r)⁴` law is only tested in σ

`docs/08` sweeps `p0_pos` at a fixed geometry. The measured log-log slope in σ is
3.95 — solid — but the `1/r⁴` half of the law has **no supporting data**.
**Restated** as "scales as σ⁴ at fixed range; the r-dependence is conjectured from
the ratio and untested."

### R11 — "Strictly dominates a monitor" is contradicted inside the same document

The fix is partial and does nothing for divergence, so it relocates the
un-monitorable residual rather than eliminating it. **Softened** to "supersedes
the monitor for the part of the error it removes".

### R12 — The SNR experiment is a positive control, not a control for the thesis

Two objections, both fair. A scale error in `R` enters `S` algebraically, so NIS
detecting it is close to tautological — it shows the instrument is wired up, not
that NIS is generally sensitive. And the table contains a counterexample the prose
did not mention: `mean` at 0 dB fade gives NIS −1.01% against a 1.16% resolution,
verdict **PASS** — a mis-specified `R` that NIS does *not* see. **Downgraded** from
"a control for the whole thesis" to "a positive control", with the counterexample
stated.

### R13 — Several quoted SNR rows are INCONCLUSIVE

The `+2514%` and `+9154%` best-case figures have resolutions of 3946% and 7217%
and 7.3% / 21.7% track loss. Unquotable as measurements by the project's own rule.
**Now quoted only at fade 0 dB** (resolution 11.6%, zero track loss), with the
deeper fades described qualitatively.

---

## Findings recorded but not acted on

- **Multiplicity is controlled within a gate, not across the study.** The sweep
  runs 20 gate evaluations = 280 tests and verdicts are read individually. Combined
  with R7, the 450 m flip is a garden-of-forking-paths result.
- **Sweep rows are not independent replications.** `initial_estimate` draws the
  same standard normals at every `p0` and scales them, so the monotone trend across
  `p0` is one coupled realisation, not five confirmations.
- **`ekf.py` imports `wrap_pi` from `datagen.py`** — the only textual coupling
  across the no-inverse-crime boundary. Harmless (a pure angle utility with no
  model content) but it should live in its own module.
- **`r_assumption="true"` is an exact truth readout**, not a measured SNR: `R_k`
  encodes the realised range noiselessly. The filter never inverts it, so no
  published number is corrupted, but that configuration is optimistic by
  construction and should be renamed or given jitter.
- **`test_em_covariance_is_realised_by_the_generator` cannot reject an inverse
  crime** — its `atol=0.05` exceeds the entire 0.031 mismatch it is meant to guard.
  The boundary is still held by the vectorised-vs-reference test.
- **"Resolution" is the 50%-power effect size**, not the smallest detectable
  effect; at 80% power it would be ~1.8× larger. The framing is defensible but
  optimistic by roughly 2×.

---

## What the reviews did *not* overturn

Independently checked and found sound: the Šidák correction (measured family-wise
false-alarm rate **5.40% ± 0.41%** at the real 400×601×6 configuration — better
than the 6.5% quoted, which came from a smaller configuration the project never
uses); the RNG construction and per-run independence; the vectorised
Euler–Maruyama integrator and its closed-form covariance; NaN handling throughout;
indexing and window slicing; absence of mutable aliasing between runs; the
cubature points, circular mean and IPLF algebra; and the truncated-χ² closed form.

One reviewer's summary is worth keeping verbatim: *"almost every limitation
exists, correctly stated, one level below where the claims are made."* The `docs/`
audit notes were consistently more candid than `SUMMARY.md` and `README.md`. That
gap is the systematic failure mode here, and closing it is what most of the
rewriting above amounts to.
