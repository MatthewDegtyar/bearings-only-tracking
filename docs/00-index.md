# Index

A step-by-step record of what was done, what came out, and why. Written to be
**audited**: every document states its claim, the number behind it, the command
that reproduces it, and what could still be wrong with it.

Companion documents: [`../plan.md`](../plan.md) (what we set out to do),
[`../SUMMARY.md`](../SUMMARY.md) (the findings as a narrative),
[`../README.md`](../README.md) (how to run it).

## Reading order

| # | Document | The claim it makes |
|---|---|---|
| 01 | [The question](01-the-question.md) | Why NEES-vs-NIS is the right frame, and why RMSE is not |
| 02 | [The harness](02-the-harness.md) | Truth generation shares no code with the filter, and the mismatch is quantified |
| 03 | [Validating the harness](03-validating-the-harness.md) | The harness itself is unbiased — 4.0017 against a target of 4 |
| 04 | [The gate](04-the-gate.md) | How a consistency verdict is reached, and what "pass" is allowed to mean |
| 05 | [What the gate got wrong](05-what-the-gate-got-wrong.md) | Three bugs, all biased toward passing; one caused a full rewrite |
| 06 | [Finding the regime](06-finding-the-regime.md) | The mechanism lives at p0 ≈ 450–1000 m, with zero track loss below 800 |
| 07 | [The mechanism](07-the-mechanism.md) | It is the linearisation *point*, isolated by an oracle diagnostic |
| 08 | [The fourth-power law](08-the-fourth-power-law.md) | The effect size is `(σ_pos/r)⁴`, predicted and confirmed |
| 09 | [Fixes that failed](09-fixes-that-failed.md) | FEJ, iterated EKF, iterated CKF — all for the same reason |
| 10 | [The cubature fix](10-the-cubature-fix.md) | Recovers 55–92%, residual stated |
| 11 | [Divergence vs overconfidence](11-divergence-vs-overconfidence.md) | Two failure modes that were being averaged together |
| 12 | [The validation-gate bias](12-the-validation-gate-bias.md) | Gating biases NIS low; the correction does not fix NEES |
| 13 | [SNR, and the control](13-snr-and-the-control.md) | A failure mode NIS *can* see — which is what makes the main result mean something |
| 14 | [The figures](14-the-figures.md) | What each shows, and the defects found while making them |
| 15 | [Open questions](15-open-questions.md) | What is unresolved, and what would resolve it |
| 16 | [Red team](16-red-team.md) | Four adversarial reviews: what they found, what changed, what was withdrawn |

## How to audit this

Run everything from the project root.

```sh
python3 -m pytest -q          # 137 tests, ~2.5 min
python3 scripts/sweep.py      # the main table, ~13 min
python3 scripts/gate_sweep.py # the gating result, ~2 min
python3 scripts/snr_sweep.py  # the SNR result, ~4 min
python3 scripts/plot.py       # figures from the above
```

Each document's **Verify** block gives the specific command and the number to
expect. Where a number was produced by an ad-hoc measurement rather than a
committed script, the document says so — those are the weakest links and are
called out individually.

## Three conventions that run through everything

**Every result carries its resolution.** The smallest effect the test could have
rejected. A pass means "no effect larger than X was detected", never "no effect".
This matters because the null is not exactly true here: a bearings-only EKF
carries an intrinsic linearisation bias, so a large enough run count will
eventually reject any baseline.

**Comparisons are paired.** Seeds attach to the scenario, not the estimator, so
every filter sees byte-identical measurements. A difference between two
estimators is the estimator.

**Both statistics, or neither.** Where diverged runs exist, NEES is reported over
all runs *and* over survivors. Including lost tracks lets outliers dominate;
excluding them conditions on success. See [11](11-divergence-vs-overconfidence.md).
