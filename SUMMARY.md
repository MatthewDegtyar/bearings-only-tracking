# Summary

*Companion to [`plan.md`](plan.md) (what we set out to do) and
[`README.md`](README.md) (how to run it). This is the standalone account: the
question, the findings, and where the outputs live.*

*For the step-by-step record broken into auditable chunks — each with the command
that reproduces it and a note on what could still be wrong — see
[`docs/`](docs/00-index.md).*

---

## 1. The question

A tracking filter can be **simultaneously self-consistent and badly wrong**.

Two ways to measure whether a filter's covariance is honest:

- **NEES** — normalised state error. Compares actual error to claimed
  uncertainty. **Requires ground truth**, so it exists only in simulation.
- **NIS** — normalised innovation. Compares measurement residuals to their
  predicted spread. **Requires nothing**, so it is what you have on real data.

If a real failure mode moves NEES but not NIS, then nothing you can compute at
runtime will detect it, and any correction must be **calibrated in simulation and
deployed without truth**.

The goal was narrow: find one *mechanical* cause of that asymmetry — structural,
not a tuning choice — and fix it.

RMSE cannot see any of this. It does not distinguish "large error, honestly
reported" from "large error, confidently denied". Only the second is a filter
failure.

**Setting:** passive bearings-only tracking. A manoeuvring ownship observes a
constant-velocity target using angle measurements alone. Chosen because range is
unobservable until the ownship manoeuvres, so the failure mode occurs naturally
rather than having to be manufactured.

---

## 2. What we found

### The shape of the answer

The plan's logic was: *the error is unmeasurable at runtime, so detect the
**condition** that produces it and flag it.* That is the GNSS-RAIM pattern — a
system that declares itself unavailable is worth more than one that is marginally
more accurate and silent about when it is not.

What the project actually found is a **fix that needs neither ground truth nor
runtime instrumentation**: swap the measurement update. No monitor, no calibrated
threshold, no detection/false-alarm tradeoff to defend, nothing extra to deploy.

**A structural fix that requires no monitor strictly dominates a monitor.** The
monitor was a workaround for not having a fix. It was superseded, not skipped —
see [Section 6](#6-superseded-and-deliberately-not-done).

That reframing is worth stating up front because it changes what the following
findings are *for*. They are not a case for building a detector; they are the
evidence that the detector is unnecessary in this instance, and the honest limits
of that claim.

### Finding 1 — the mechanism is measurement linearisation

The EKF approximates the bearing measurement `arctan2` by a first-order
expansion. That approximation mis-states how uncertainty maps through the
nonlinearity, and the covariance ends up smaller than the error warrants.

An **oracle diagnostic** isolates the cause. The oracle evaluates the Jacobian at
ground truth — not implementable, used purely to bound what is achievable.

All numbers below come from one sweep, 400 runs × 600 s, `scripts/sweep.py`.
NEES is reported twice because lost tracks contaminate the mean (see Finding 2):

| p0_pos | EKF (all) | EKF (surv) | oracle (all) | **oracle (surv)** | CKF (surv) | track loss, oracle |
|---|---|---|---|---|---|---|
| 300 m | 4.136 | 4.136 | 4.069 | **4.069** | 4.135 | 0.0% |
| 600 m | 4.770 | 4.770 | 4.091 | **4.091** | 4.440 | 0.0% |
| 800 m | 6.076 | 5.719 | 4.444 | **4.090** | 4.424 | 3.0% |
| 1000 m | 8.878 | 7.273 | 9.736 | **4.165** | 4.356 | 6.0% |

*(NEES; 4.000 is correct)*

**Among surviving tracks the oracle sits at 4.07–4.17 at every uncertainty
level.** So the mechanism is the linearisation **point**, throughout — a correct
Jacobian restores consistency everywhere the track is held.

Two things the oracle does *not* do. It does not prevent divergence: it still
loses 6% of tracks at 1000 m, against the EKF's 7%. And when an oracle track *is*
lost it is lost badly — its 24 lost runs average NEES 97 (max 499), which is what
drags its all-runs figure to 9.736 and past the EKF's.

> **Correction.** An earlier version of this document claimed that at 1000 m "the
> oracle does nothing while cubature works", and concluded there were two
> mechanisms — a wrong point at moderate uncertainty, inadequate linearisation at
> wide. That was an artefact of averaging over diverged runs. Separating survival
> (Finding 2) shows one mechanism plus a separate divergence problem. The earlier
> number also came from a 300-run script rather than the 400-run sweep; both
> tables now derive from the same harness state.

### Finding 2 — NEES sees it, NIS does not

Sweeping initial position uncertainty, 400 runs × 600 s per point:

| p0_pos | EKF NEES (all runs) | EKF NEES (survivors) | EKF NIS | track loss |
|---|---|---|---|---|
| 300 m | +3.4% | +3.4% | +0.4% | 0.0% |
| 450 m | +8.2% | +8.2% | +0.4% | 0.0% |
| 600 m | +19.2% | +19.2% | +0.4% | 0.0% |
| 800 m | +51.9% | +43.0% | +0.6% | 2.0% |
| 1000 m | +121.9% | +81.8% | +0.9% | 7.0% |

*(departure from each metric's own target; NIS resolution is 0.8%)*

**Both NEES columns are quoted because neither alone is honest.** Including lost
tracks lets a few enormous outliers dominate the mean, so the statistic drifts
toward measuring the divergence rate. Excluding them conditions on success and is
optimistically biased — the same selection effect the validation gate produces on
NIS. Through 600 m the columns are identical because nothing is lost; the gap
above that is the size of the problem. The gate verdict uses the all-runs column.

The filter's state error grows to **82% worse than its covariance claims among
tracks it never lost**, while NIS moves **0.9%** against a resolution of 0.8% —
consistent with zero. The ratio is therefore a **lower bound of ≥ 90**, not a
point estimate: NIS is at its noise floor, so the denominator is an upper limit
on an effect that may be nil. NIS returns PASS at every point but the last, where
it is confounded by 7% track loss.

Through 600 m track loss is **zero**, so in that range this is unambiguously
quiet overconfidence rather than divergence in disguise.

### Finding 3 — the planned fix failed, and why matters

**FEJ (first-estimates Jacobian)** was the plan. It produced NEES **4926**
against a baseline of 4.55.

The reason is structural, not a bug: FEJ was designed for SLAM, where landmarks
are *static*, so a linearisation trajectory that measurements never correct stays
near truth. Here the target moves and its initial velocity is uncertain by
1.5 m/s, so over 600 s that trajectory drifts ~900 m and the Jacobian becomes
worse than the one it replaced. An **iterated EKF** was also worse (5.06 at
600 m) and unstable at wider priors.

Both chase a better linearisation *point*. Finding 1 says that can only ever fix
part of the regime.

### Finding 4 — the fix: stop linearising at a point

A **cubature (sigma-point) measurement update** samples the nonlinearity instead
of linearising it. Cubature rather than unscented because its weights are
strictly positive by construction, so a non-PSD covariance cannot arise from the
weighting. Prediction stays linear and shared with the EKF, so exactly one thing
differs. No truth needed at runtime.

Departures among **surviving** tracks, so the comparison is not about divergence
rate; track loss is reported separately beside it.

| p0_pos | EKF | CKF | oracle (floor) | of the error, recovered | track loss EKF → CKF |
|---|---|---|---|---|---|
| 300 m | +3.4% | +3.4% | +1.7% | 0% | 0.0% → 0.0% |
| 450 m | +8.2% | +6.8% | +1.7% | 16% | 0.0% → 0.0% |
| 600 m | +19.2% | +11.0% | +2.3% | 43% | 0.0% → 0.0% |
| 800 m | +43.0% | +10.6% | +2.3% | 75% | 2.0% → 2.0% |
| 1000 m | +81.8% | +8.9% | +4.1% | 89% | 7.0% → 4.8% |

*(Degree-5 cubature rule. The degree-3 rule the project originally shipped gave
systematically higher figures — 7–92% — which turned out to be frame-dependent;
see [docs/16](docs/16-red-team.md) R6b/R6c.)*

Recovers **0–89%**, rising with p0, on byte-identical measurement streams. Nothing
at 300 m, where the EKF is already consistent and there is nothing to recover. NIS
is unchanged throughout — it was never the signal.

**The residual is real.** Against an oracle floor of +2.3–4.1%, the CKF's remaining
+8.9–11.0% across 600–1000 m is within a factor of ~3–4 of the best a correct
Jacobian could do. The gate still fails it at ≥600 m: a partial fix with a measured
remainder, not a cure.

### Finding 5 — iterating the cubature update makes it worse, not better

The oracle floor (+1.7–4.1%) sits below the CKF's +6.8–8.7%, so some error is
still attributable to a poor linearisation point. The natural next move is to
iterate: re-sample the nonlinearity about the updated estimate and repeat, with
the prior held fixed (iterated posterior linearisation). `iterations = 1` reduces
algebraically to the plain cubature update, which the tests assert exactly, so
the comparison isolates the effect of iterating and nothing else.

**It is worse at every uncertainty level, and catastrophic at the wide end.**
400 runs per point, byte-identical streams:

| p0_pos | CKF (surv) | iCKF (surv) | CKF loss | **iCKF loss** |
|---|---|---|---|---|
| 300 m | 4.126 | 4.511 | 0.0% | 0.0% |
| 450 m | 4.236 | 4.830 | 0.0% | 0.2% |
| 600 m | 4.350 | 4.931 | 0.0% | **5.5%** |
| 800 m | 4.343 | 4.936 | 1.5% | **19.0%** |
| 1000 m | 4.271 | 4.935 | 5.0% | **35.5%** |

The mechanism is visible in how the damage scales with iteration count. It is not
a slow drift — the first extra pass does all of it, and further passes change
nothing, so the iteration converges quickly to a *fixed point that is worse than
where it started*:

| passes @ 1000 m | NEES (surv) | track loss |
|---|---|---|
| 1 (= plain CKF) | 4.060 | 5.3% |
| 2 | 4.881 | 40.7% |
| 3 | 4.789 | 41.3% |
| 5 | 4.829 | 41.3% |

**Why.** A single pass linearises about the *prior* — which is where the prior's
information actually is. Iterating moves the linearisation point to the
posterior, and along the weakly observable range direction the posterior has been
displaced by a measurement carrying no information there. The fixed point
therefore sits at a linearisation point the data never justified, and the bearing
provides no restoring force to pull it back. The prior would regularise this, but
the prior covariance is largest in exactly that direction, so the gain is largest
there too.

A hypothesis that turned out to be **wrong**, recorded because it was the obvious
one: that iterating sampled from a shrinking posterior covariance, making the
bearing look progressively more linear and the filter progressively more
confident. Holding the sampling covariance at the prior instead (only moving the
sampling point) gives 4.457 and 41.0% loss against 4.457 and 39.5% — no
meaningful difference. The problem is where the linearisation point goes, not how
wide the sampling is.

Both variants are kept in `kf2/ckf.py` behind `ckf_sample_from` since the
distinction is what rules the hypothesis out.

**Plain cubature remains the fix.** This is the second planned improvement to
fail — after FEJ — and both failed for the same underlying reason: they try to
find a better linearisation *point* in a geometry where one direction supplies no
information to find it with.

### Finding 6 — a second instance of the asymmetry, found by accident

Building the validation gate surfaced the same asymmetry by a different
mechanism. A gate discards the largest innovations, so accepted innovations are a
**truncated** sample:

| gate | E[NIS \| accepted] | NEES |
|---|---|---|
| 0.9999 | 0.998 | 3.996 |
| 0.997 | 0.971 | 4.024 |
| 0.99 | 0.925 | 4.191 |
| 0.95 | 0.759 | 5.367 |
| 0.90 | 0.623 | 6.641 |

Two consequences. First, comparing NIS to the naive value of 1.0 flags a
*correct* filter — the truncated-χ² reference is exact and free, since threshold
and dimension are both known. Second, and more important: the correction fixes
the innovation baseline and **not** state-space consistency. At a 95% gate the
state error is 34% worse than claimed while NIS sits 1.5% from its corrected
reference — the same blindness, and a signal ratio of **≥ 20**. As in Finding 2
this is a lower bound rather than a point estimate: 1.5% is close enough to the
criterion's own resolution that the denominator is an upper limit on an effect
which may be smaller still.

Practical readings: don't gate tighter than you need (a 90% gate leaves the
filter 66% overconfident); and anything adaptive built on raw NIS walks itself
into a confident, tightly-gated, wrong filter, because tightening the gate
improves apparent NIS.

### Finding 7 — SNR-dependent noise, and a control for the whole thesis

`R` was constant. In a real passive receiver angular accuracy is set by SNR:
received power falls as `1/r²` on the one-way path, and the Cramér–Rao bound for
angle estimation puts variance inversely proportional to SNR — so **σ_θ grows
linearly with range**, and drops further during a fade. Holding `R` fixed is a
modelling assumption, and this prices it.

Run at the benign `p0_pos = 300 m` where the filter is otherwise consistent, so
any departure is attributable to the `R` assumption and not to linearisation.
300 runs per cell; control with the model off reads NEES 3.996.

| fade | σ_θ span | `true` NEES/NIS | `mean` NEES/NIS | `best` NEES/NIS |
|---|---|---|---|---|
| 0 dB | 0.35–0.72° | −0.8% / +0.5% | +5.5% / −1.0% | +58.8% / **+78.2%** |
| 6 dB | 0.35–1.29° | −0.9% / +0.5% | +0.8% / −3.2% | +266% / **+175%** |
| 15 dB | 0.35–3.64° | −0.6% / +0.4% | −2.0% / **−11.3%** | +9154% / **+276%** |

- **`true`** — the filter tracks the SNR it measures. Consistent at every fade
  depth, and needs no truth: a receiver knows its own SNR. Effectively free.
- **`mean`** — one constant R at the RMS σ. Mildly overconfident with no fade
  (+5.5%) and *safer* as fades deepen, because the RMS is dragged up by the
  troughs. Survivable.
- **`best`** — one constant R at best-case SNR. Catastrophic, and worse with
  every dB of fade. Assuming your sensor is always at its best is the one
  constant-R choice that cannot be defended.

**The control.** Look at the NIS column. Unlike the linearisation mechanism, a
wrong `R` enters `S` directly, so **NIS sees this one** — +78% against NEES's
+59% at zero fade, and at 15 dB the `mean` case is caught by NIS (−11.3%, against
a 0.8% resolution) while NEES barely moves (−2.0%).

That matters more than the result itself. It shows NIS-blindness is **not a
general weakness of NIS** — it is specific to the linearisation/observability
mechanism. The two diagnostics are sensitive to different things:

| failure mode | NEES | NIS | ratio |
|---|---|---|---|
| linearisation (Finding 2) | +82% | +0.9% (at resolution) | **≥ 90** |
| mis-specified `R` (here) | +59% | +78% | **0.75** |

NIS is not a weaker NEES. It is a measurement-model diagnostic, and it is blind
precisely where the error lives in the state space and never reaches the
innovations. Without this control, "NIS didn't see it" would be a much weaker
claim.

---

## 3. Why the numbers can be believed

**A linear-measurement control.** Everything except the measurement model is
shared with the real pipeline — same truth generator, initialisation, prediction,
Joseph update, NEES computation. With a linear measurement the Kalman filter is
exactly optimal, so NEES must be exactly 4. It measures **4.0017**, flat in time.
That rules out a defect in any shared component and attributes the residual to
the bearing nonlinearity. Without it the residual is unattributable.

**No inverse crime.** Truth generation shares no code with the filter: fine
substep integration versus a coarse exact-discrete model. The resulting mismatch
is quantified (2.98% in position variance at 50 substeps) and shown to be below
the harness's resolution.

**Family-wise error control, measured not assumed.** The gate runs 14 statistical
tests. Uncorrected at 5% each, the chance that *some* test fires on a correct
filter is 51% — an earlier version of this project did exactly that and failed
**14 of 24 seeds on a filter correct by construction**. Every test now uses a
Šidák-corrected level, and because the evaluation layer takes plain arrays, the
false-alarm rate is measured directly against a synthetic null: **6.5%**
independent, **0.4%** under realistic correlation.

**Every result carries its resolution** — the smallest effect the test could have
rejected. A pass means "no effect larger than X detected", not "no effect". This
matters because the null is not exactly true: a bearings-only EKF carries an
intrinsic linearisation bias, so enough runs will eventually reject any baseline.

**Perturbation knobs default off**, including the validation gate — a tight gate
is a perturbation, and Phase 1 must not inherit one by accident.

**137 tests**, ~2.5 min.

---

## 4. Outputs

### Code

```
kf2/config.py       Scenario — every result-affecting quantity, frozen, JSON round-trip
kf2/rng.py          named, order-independent noise streams
kf2/datagen.py      ownship track, target truth, sensor detections
kf2/ekf.py          bearings-only EKF
kf2/ckf.py          cubature update — the fix
kf2/gating.py       validation gate, association, truncated-χ² reference
kf2/evaluation.py   consistency statistics and the gate (operates on plain arrays)
kf2/montecarlo.py   orchestration only — owns no models, no statistics
```

### Scripts

| Command | Produces |
|---|---|
| `python3 -m pytest -q` | 105 tests, ~90 s |
| `python3 scripts/run_scenario.py scenarios/baseline.json` | one scenario + gate verdict, exits non-zero on failure |
| `python3 scripts/sweep.py` | **the headline result**, ~4 min |

### Data

| File | Contents |
|---|---|
| `results/sweep.json` | 10 rows (5 uncertainties × 2 estimators): NEES/NIS with CIs, resolutions, verdicts, track loss, plus the full scenario |
| `results/<name>.npz` | per-run × per-step arrays — `nees`, `nis`, `pos_err`, `vel_err`, `pos_sigma`, `accepted` (500 × 601 each), plus ownship track and mean truth |
| `results/<name>.scenario.json` | the exact scenario that produced the run, saved alongside it |

### Documents

| File | Purpose |
|---|---|
| `plan.md` | the trimmed three-step plan, with step 3 recording that FEJ failed |
| `plan-full.md` | the original five-phase version — nothing wrong with it, just more project than the question needed |
| `README.md` | how to run it, component boundaries, design decisions |
| `SUMMARY.md` | this file |

---

## 5. Open items

1. **Divergence, now separated from overconfidence — and it is the harder
   problem.** Conditioning on survival (Finding 2) shows the CKF residual is
   +6.8–8.7% against an oracle floor of +1.7–4.1%, so overconfidence among held
   tracks is largely handled. What is *not* handled is track loss: 7% for the
   EKF at 1000 m, 5% for the CKF, and **6% for the oracle** — a perfect Jacobian
   barely helps. Divergence is therefore a separate mechanism, not a symptom of
   the linearisation one, and nothing in this project addresses it. It is the
   obvious next question.
2. **No plotting.** Numbers only. The sweep table is the result; a figure of
   NEES and NIS against the knob would make it land faster.
3. **Simulation only.** A monitor or correction calibrated in simulation inherits
   the simulator's assumptions. The mitigation is that the mechanism here is
   *geometric* — it depends on uncertainty relative to range, which transfers —
   rather than on a noise model, which does not.

## 6. Superseded, and deliberately not done

### Superseded

**The runtime observability monitor and its ROC characterisation.** This was the
original plan's centrepiece: since the error cannot be measured at runtime, detect
the geometric *condition* that produces it, calibrate a detection/false-alarm
tradeoff in simulation, and deploy the proxy.

It is not in the project because **it was made unnecessary, not because it was too
much work.** A cubature measurement update removes 55–92% of the error, needs no
ground truth, needs no runtime instrumentation, and has no threshold to calibrate
or defend. A monitor tells you the estimate is untrustworthy; the fix makes it
trustworthy. Given both, the monitor is the weaker deliverable.

Two honest qualifications:

- The fix is **partial** — a +6.8–8.7% residual against an oracle floor of
  +1.7–4.1%. A monitor over the *residual* risk is still a coherent idea.
- The fix does **nothing for divergence**, which is the larger unsolved problem
  (Section 5, item 1). A monitor that flagged imminent track loss would be
  addressing something the fix does not touch.

So the monitor is superseded for the mechanism studied here, and remains open for
the one that is not.

### Deliberately not done

Dropped because they do not serve the question: the full clutter and association
study; filter comparisons as a bake-off; observability-constrained EKF; IMM, track
swap, multi-target, float32 numerics, latency benchmarking; tail-quantile error
bounds. All recorded in `plan-full.md`.
