# 14 — The figures

## What we did

`scripts/plot.py` regenerates four figures plus a caption file each, from
committed results, with no manual steps. Matplotlib only.

Every caption states its `N` and how the intervals were constructed. A figure whose
inputs are missing is skipped with the command that would produce them, rather than
failing the run.

## The figures

### 1 — `1_headline_decoupling.png`

NEES and NIS departure from their own targets versus initial position uncertainty.
NEES climbs to **+82%**; NIS sits at **+0.9%**, inside its own 0.8% resolution.

Built as **two stacked panels sharing an x-axis**, not one. At a scale that shows
+82%, both the NIS curve and its resolution band are invisible — and "flat" versus
"flat *within its own noise floor*" are different claims, only the second of which
the data supports. Same units, aligned zeros, so this is a split scale, not a dual
axis.

### 2 — `2_the_fix.png`

EKF / CKF / iterated CKF NEES versus uncertainty, with the oracle as a dashed floor.
Symlog, because the iterated variant leaves the linear range.

**A second panel was added after the first draft.** Plotting only survivor NEES
showed the iCKF as a flat 23% and **hid its actual damage** — 36% track loss.
Reporting just the survivor panel would have been precisely the selection effect
[11](11-divergence-vs-overconfidence.md) complains about.

### 3 — `3_nees_vs_time.png`

Mean NEES against time at `p0 = 600 m`, EKF vs CKF vs oracle.

**This figure corrected its own caption.** The draft text said the overconfidence
"does not fully recover". The data says otherwise: the EKF peaks at **5.66 near
t = 197 s** and decays back to ~4.1 by the end.

The shape *is* the mechanism. Overconfidence appears within the first few updates,
holds while range is poorly observed, peaks mid-run, then decays as the ownship
manoeuvre accumulates enough parallax to resolve range. **The filter recovers on its
own once the geometry supplies the missing information.** The ordering
EKF > CKF > oracle holds at every instant, not just on average.

### 4 — `4_gate_effect.png`

Accepted NIS and NEES versus gate probability, with both the naive 1.0 and the
truncated-χ² references drawn. Measured NIS tracks the truncated reference; NEES
rises from 4.00 to 6.64.

Plotted with **log spacing in rejection rate** — linear in gate probability crushed
0.99 through 0.9999 into the last few percent of the width, which is the
operational range.

## Why captions are files, not just titles

The acceptance rule was "no figure without a stated N". Putting that in the title
makes the title unreadable; putting it in a `.txt` beside the PNG keeps the figure
clean and makes the provenance auditable. Each caption states run count, interval
construction, which NEES column is plotted, and any scale choice that could mislead.

## Verify

```sh
python3 scripts/plot.py
python3 -m pytest tests/test_plots.py -q
```

`test_all_figures_regenerate` runs the script against a copy of the committed
results in a temp directory and asserts four PNGs and four captions appear, each
caption stating its `N`. `test_missing_inputs_are_skipped_not_crashed` checks the
degradation path.

## Audit notes

- **Two figures were materially wrong on the first draft** — figure 2 hid the
  iCKF's track loss, figure 3 had a caption contradicting its own data. Both were
  caught by rendering and looking. Neither would have been caught by a test.
- **Figure 1 plots survivor NEES**, figure 2 plots survivor NEES, figure 4 plots
  all-runs NEES. This is stated in each caption but is an inconsistency a reader
  could trip over.
- The palette is three validated categorical slots plus ink tokens; the oracle is
  drawn as a neutral dashed reference rather than a fourth series, which keeps the
  categorical set inside its validated range.
- **No dark-mode variant.** These are research figures rendered on a light surface
  only.
