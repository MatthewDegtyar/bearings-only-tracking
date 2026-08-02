# 11 — Divergence vs overconfidence

## What we did

Discovered that diverged runs were being folded into the NEES average with no
statement of the fact, and split the reporting.

`survivor_mask()` is now the **single definition of survival** in the project — a
track is lost if position error exceeds the threshold at any step after a settling
period. The track-loss rate is its complement, and the survivors-only consistency
report is conditioned on it, so the two can never disagree about which runs were
lost.

Both statistics are reported. The gate verdict uses **all runs**.

## Result

Reporting both immediately **overturned a documented conclusion**.

At `p0 = 1000 m`, 400 runs:

| est | all runs | survivors | median | lost | mean NEES of lost |
|---|---|---|---|---|---|
| EKF | 8.878 | 7.273 | 4.77 | 28 | 30.2 |
| CKF | 4.591 | 4.271 | 3.97 | 20 | 10.7 |
| **oracle** | **9.736** | **4.165** | **3.97** | 24 | **97.0** (max 499) |

`SUMMARY.md` had claimed that at 1000 m *"the oracle does nothing while cubature
works"*, concluding there were **two** mechanisms. The oracle's all-runs figure of
9.736 was 24 catastrophic runs; its 376 survivors sit at **4.165**, essentially
nominal. There is **one** mechanism plus a separate divergence problem.

Headline numbers that moved:

| | before (all runs) | after (survivors) |
|---|---|---|
| EKF @ 800 m | +51.9% | +43.0% |
| EKF @ 1000 m | +121.9% | **+81.8%** |
| CKF @ 800 m | +11.6% | +8.6% |
| CKF @ 1000 m | +14.8% | **+6.8%** |
| CKF recovery @ 1000 m | 88% | **92%** |

## Why

**Why neither statistic alone is honest.** Including lost tracks lets a handful of
enormous outliers dominate the mean, so the statistic drifts from measuring
overconfidence toward measuring the divergence rate. Excluding them conditions on
success and is optimistically biased — the *same selection effect* the validation
gate produces on NIS ([12](12-the-validation-gate-bias.md)). Quoting both, with the
track-loss rate beside them, says which regime a number came from.

**Why the gate verdict uses all runs.** Conditioning on success is the optimistic
choice, and a gate should not be optimistic. Survivors are reported, never used for
the verdict.

**Why track loss must be judged over the run.** A track that loses lock at t = 400
and drifts back inside the threshold by t = 600 has still been lost. The earlier
final-step-only rule under-reported divergence by a factor of ten — see
[05](05-what-the-gate-got-wrong.md), bug 3.

**Why a settling period.** Without one, a wide prior scores as divergence on its own
initial error rather than on any filter behaviour.

## The finding this leaves behind

**Divergence is the harder, unaddressed problem.** At 1000 m: 7% loss for the EKF,
5% for the CKF, and **6% for the oracle**. A perfect Jacobian barely helps. So
divergence is not a symptom of the linearisation mechanism — it is a separate
failure, and nothing in this project addresses it.

## Verify

```sh
python3 scripts/sweep.py --runs 400
python3 -m pytest tests/test_evaluation.py -q -k "survivor or track_loss or lost"
```

- `test_survivor_mask_is_the_single_definition_of_track_loss` — mask and rate are
  exact complements.
- `test_lost_tracks_dominate_the_all_runs_mean` — synthetic demonstration.
- `test_settling_period_excludes_initial_transient`

## Audit notes

- **The track-loss definition is not scale-free.** `divergence_pos_error` is an
  absolute 2000 m and the settling fraction is a hand-set 10%. On the wide-prior
  test the settling period excluded 65 of 200 runs — it is load-bearing, so the
  reported rate moves with a knob unrelated to filter quality. A threshold relative
  to initial uncertainty or to predicted σ would be scale-free.
- **Survivor conditioning is itself a selection effect.** It is reported *because*
  it is one, not because it is unbiased. Reading only that column reintroduces the
  problem.
- Through 600 m the two columns are identical because nothing is lost. All
  conclusions in the 450–600 m window are unaffected by this choice.
