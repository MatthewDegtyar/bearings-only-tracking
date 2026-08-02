# Observability-Aware Consistency Monitoring for Passive AOA Tracking

**Project plan and design rationale**

---

## 1. Thesis

A tracking filter can be simultaneously *self-consistent* and *badly wrong*. When a state direction is unobservable, the estimation error in that direction grows without ever appearing in the innovation sequence — so every online diagnostic reports health while the estimate diverges.

This project characterises that failure in passive angle-of-arrival tracking, and demonstrates a fix that respects the constraint which makes the failure hard: **the error itself is unmeasurable at runtime, but the geometric condition that produces it is not.**

The deliverable is a detection-rate / false-alarm characterisation of an observability monitor, plus a structural mitigation (FEJ / observability-constrained Jacobians), validated against ground-truth NEES in simulation.

**What this is not.** It is not a filter bake-off. "UKF beat EKF by 12% RMSE" is a weak result that depends entirely on tuning and says nothing transferable. The claim here is about a failure *mechanism* and the limits of a class of diagnostics — which holds regardless of which filter sits underneath.

---

## 2. Scope decisions

### 2.1 Domain: passive AOA-only tracking

**Chosen** because bearings-only target motion analysis produces the target failure mode natively rather than by construction. Range is observable only after an ownship manoeuvre, so a single geometry parameter sweeps the system from fully observable to unobservable without touching the noise model. Observability also links formally to the Fisher information matrix, giving a principled scalar to plot against.

**Rejected: range-bearing radar tracking.** Fully observable from a single measurement. The interesting failure has to be manufactured rather than discovered, which makes it a weaker demonstration.

**Rejected: visual-inertial odometry / SLAM.** The right domain scientifically — this is where the OC-EKF literature lives — but it means competing against fifteen years of specialists on their own benchmark, and the four-unobservable-directions structure is well-trodden. Applying the pattern to passive RF is the part that is actually new.

### 2.2 Simulation, not recorded data

**Chosen** because NEES requires ground truth, and ground truth is the entire instrument. Without it there is no way to establish the correlation between the observable proxy and the actual inconsistency — which is the project's central claim.

**Rejected: public datasets.** No dataset provides truth for the passive-RF geometry of interest, and any real sensor data in this domain carries export-control questions that are not worth inheriting for a portfolio project.

The limitation is real and gets stated explicitly: a monitor calibrated in simulation inherits the simulator's assumptions. Mitigation is to calibrate the monitor against *geometry* rather than noise statistics wherever possible. Geometry transfers between simulation and reality; noise models do not.

### 2.3 Minimal simulator, one knob per failure mode

**Chosen** because the goal is attribution. If clutter, missed detections, model mismatch, and bias are all active simultaneously, a NEES excursion cannot be traced to any of them. Every knob defaults off; each experiment perturbs exactly one.

**Rejected: high-fidelity RF simulation** (multipath, antenna patterns, propagation, correlated clutter). Adds variance and implementation risk without adding a single nameable failure mode. Fidelity that does not change a conclusion is cost.

### 2.4 No IQ / array-processing layer

**Chosen** to inject at the measurement level: model SNR as a scalar time series, map it to angular variance through the CRLB, and feed the result in as `R(t)`.

**Rejected: implementing MUSIC or beamforming.** The only thing the front end contributes to this project is a physically-grounded, time-varying `R`. The CRLB mapping delivers that at a small fraction of the cost. The writeup states where `R` would come from in a real system; implementing the estimator would not change any result.

This is a deliberate reduction in apparent scope in exchange for depth on the actual question. It should be defended as such rather than hidden.

### 2.5 Out of scope, explicitly

- Tail-quantile error bounds (p99+). Estimating them needs 10^5–10^6 runs, the tail is where the simulator is least validated, and — decisively — track error is *multimodal*: the tail is dominated by the mixture weight of the mis-associated mode, not by anything in `P`. The right output is `P(track valid)` plus the error distribution conditional on validity: two numbers, two mechanisms.
- Learned filters. Data-hungry, no consistency guarantees, and orthogonal to the thesis.
- Multi-target scaling beyond two targets. One crossing pair is enough to demonstrate track swap.

---

## 3. Methodology

### 3.1 Metrics

| Metric | Role | Requires truth |
|---|---|---|
| NEES | Ground-truth consistency; the reference signal | Yes |
| NIS (gate-aware) | Online proxy under test | No |
| Innovation whiteness | Secondary online proxy | No |
| Observability Gramian condition number | Primary monitor feature | No |
| Track loss rate | Divergence frequency over Monte Carlo | Yes |
| RMSE | Reported, not headline | Yes |

**Why NEES over RMSE as the primary metric.** RMSE cannot distinguish "large error, honestly reported" from "large error, confidently denied." Only the second is a filter failure. A filter with wide but accurate covariance still responds correctly to new data; a filter with small covariance and large error has locked out its own correction channel. That distinction is the subject of the project and RMSE is blind to it.

**Why both moments of NIS.** Mean NIS alone is insufficient — a mistuned filter can match the correct mean while its variance is badly off. Both are checked against chi-square references.

**Why gate-aware NIS.** Accepted innovations are a *truncated* sample: the gate rejects exactly the large-innovation events that would signal overconfidence. Naive NIS therefore reads artificially healthy after gating, and a naive adaptive scheme built on it shrinks `R`, which tightens the gate, which improves apparent NIS further — a self-reinforcing loop toward a confident, tightly-gated, wrong filter. The monitor tests against truncated-chi-square moments instead. Threshold and dimension are both known, so the correction is analytic.

### 3.2 Statistical design

**Common random numbers.** Seeds attach to the *scenario*, not the filter. All estimators see byte-identical measurement streams, and comparisons are made on paired differences. Standard variance reduction; resolves real differences with hundreds of runs where independent sampling would need thousands.

**No inverse crime.** Truth generation and the filter share no code. Truth is produced by fine-step integration in a separate implementation; the filter uses its own coarse discrete model. Sharing `f(x)` and `F` between them assumes away model mismatch and yields optimistically clean results that will not survive contact with anything real.

**Monte Carlo throughout.** Single-run trajectory plots hide every effect of interest. Divergence is reported as a *rate*; consistency as a distribution against chi-square bounds.

### 3.3 Estimators

Baseline EKF, then CKF, then FEJ-EKF, then observability-constrained.

**Why CKF over UKF.** At the state dimensions in play the UKF's centre weight can go negative under common parameterisations, producing non-PSD covariances — a tuning-dependent failure that would confound the results. The cubature rule has strictly positive weights by construction. Same accuracy class, one fewer thing to defend.

**Why FEJ before OC-EKF.** FEJ is a few lines — evaluate Jacobians at first estimates rather than latest — and captures most of the consistency benefit. It establishes whether the mechanism is present before investing in the constrained-optimisation version.

**Why not invariant EKF as the primary fix.** It is the more elegant answer and gets a comparison section, but its advantage is cleanest on Lie-group states (attitude, `SE(3)`). For a planar position-velocity target the symmetry argument is less load-bearing, and FEJ/OC map more directly onto the observability framing the project is built around.

### 3.4 Implementation

Core in C++ or Rust; Python for analysis and plotting only.

**Why.** The role is software engineering. A notebook demonstrates the mathematics; a streaming implementation with bounded memory, deterministic replay, and per-update latency percentiles demonstrates that the mathematics can be shipped. Report p50/p99 per update, not means.

**Deterministic replay is a requirement, not a nicety.** Any failure must be reproducible from a seed and a scenario file. In this domain "I can reproduce any failure exactly" is a stronger claim than most accuracy numbers.

**Tests.** Property tests that `P` remains PSD, that NEES stays within bounds on the baseline scenario, that track counts are correct under known clutter rates.

---

## 4. Phase plan

### Phase 1 — Baseline and harness

2D ownship, constant-velocity target, `atan2` bearing measurement with Gaussian noise. Matched `Q` and `R`, `Pd = 1`, no clutter, manoeuvring ownship.

**Gate: NEES must sit inside chi-square bounds.** If it does not, the cause is a bug, not a phenomenon. Nothing proceeds until this passes — every later experiment is a deviation from this known-good state, and attribution depends on the baseline being trustworthy.

Deliverable: Monte Carlo harness, NEES/NIS plots, passing baseline.

### Phase 2 — Observability sweep

Sweep ownship manoeuvre amplitude from vigorous to zero. Plot NEES-consistency and NIS-consistency against the Gramian condition number.

**Expected result:** the two track each other in well-observed geometry and decouple as observability degrades — NEES diverging while NIS remains nominal.

This is the headline. It requires no noise modelling, no clutter, no association. Built second for exactly that reason.

Deliverable: the decoupling plot. If only one figure survives, this is it.

### Phase 3 — Clutter, gating, and the NIS bias

Introduce clutter density and `Pd < 1`. Add validation gating and nearest-neighbour association.

Show naive NIS reading artificially healthy post-gate; implement the truncated-chi-square reference; show it restores the correct innovation baseline. State explicitly that it does *not* restore NEES consistency — state-space consistency is conditioned on the selection event and remains a separate problem.

Deliverable: the gate-bias result and correction.

### Phase 4 — Monitor and mitigation

Calibrate a mapping from observable features (Gramian condition number, `P` eigenvalue spread, innovation autocorrelation, ownship manoeuvre history, track age, SNR history) to NEES-inconsistency risk. Deploy as a runtime monitor; validate on held-out scenarios not used for calibration.

Report as an ROC: "flagged degraded" against "actually inconsistent." Then add FEJ/OC Jacobians and show prevention alongside detection.

**Why both detection and prevention.** Detection alone leaves the system degraded but honest; prevention alone leaves it silent about residual risk. The RAIM precedent is the model — a system that declares itself unavailable is more valuable than one that is marginally more accurate and silent about when it is not.

Deliverable: ROC curve, monitor implementation, OC-EKF comparison.

### Phase 5 — Optional

Sensor bias, IMM for manoeuvring targets, track swap on crossing targets, float32 numerical study (Joseph vs. UD), latency benchmarking at scale.

**Phases 1–4 constitute a complete project.** Phase 5 is additive; nothing is missing without it.

---

## 5. Risks

| Risk | Mitigation |
|---|---|
| Baseline never passes NEES | Budget real time for Phase 1. Most likely causes are discretisation mismatch and `Q` construction. |
| Monitor overfits the simulator | Calibrate on geometry, not noise statistics. Hold out scenarios. State the limitation. |
| Adaptive loop oscillates | Rate-limit inflation. NIS-driven feedback is a closed loop: inflating `P` changes `K`, which changes future innovations. |
| Scope creep into a filter zoo | The thesis is the mechanism, not the comparison. Additional estimators only earn a place if they test the mechanism. |
| Phase 4 produces a negative result | Acceptable and arguably preferable. A characterised limit with a mechanism behind it is stronger than a marginal improvement. |

---

## 6. Prior work

The mechanism is established, not novel. Huang, Mourikis and Roumeliotis proved that evaluating Jacobians at the latest estimates inflates the observable subspace of the linearised system relative to the true nonlinear system, causing covariance reduction in directions carrying no information. That is the failure this project instruments, and the FEJ and OC-EKF fixes are theirs.

The contribution claimed here is narrower and honest: applying the observability-monitor pattern to passive AOA tracking, characterising the detection/false-alarm tradeoff of a runtime proxy, and documenting the interaction between association gating and innovation-based diagnostics.

**Core references**

- Huang, Mourikis & Roumeliotis, *Observability-based Rules for Designing Consistent EKF SLAM Estimators*, IJRR 29(5), 2010
- Mehra, *On the Identification of Variances and Adaptive Kalman Filtering*, IEEE TAC 15(2), 1970
- Barrau & Bonnabel, *An EKF-SLAM Algorithm with Consistency Properties*, arXiv:1510.06263
- Bar-Shalom, Li & Kirubarajan, *Estimation with Applications to Tracking and Navigation*
- Blackman & Popoli, *Design and Analysis of Modern Tracking Systems*
- Ristic, Arulampalam & Gordon, *Beyond the Kalman Filter*
- ESA Navipedia, *RAIM Fundamentals*

---

## 7. Interview narrative

Two minutes, shaped as decision → tradeoff → measurement:

> Passive AOA tracking of a manoeuvring emitter. The baseline EKF diverged on a third of runs at wide initial range uncertainty — but the more interesting result was that on the runs where it *didn't* diverge, NEES showed it was several times overconfident while NIS looked perfectly healthy. That decoupling turned out to be observability: range error grows in a direction the bearing measurements never constrain, so it never reaches the innovation sequence.
>
> The runtime constraint is that you can't measure the error. But you *can* measure the geometry that produces it — the observability Gramian is built from quantities you already have. So I calibrated a monitor in simulation against ground-truth NEES and deployed the geometric proxy, which is the same pattern GNSS RAIM uses for protection levels.
>
> The complication was that my NIS monitor was biased by the association gate — accepted innovations are truncated, so NIS reads artificially good exactly when the filter is overconfident. Traced it, applied a gate-aware reference, and documented that it fixes the innovation baseline but not state-space consistency.

The elements that matter: a measured problem, an alternative rejected for a stated reason, a constraint acknowledged rather than engineered around, and a limitation stated without prompting.