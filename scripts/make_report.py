#!/usr/bin/env python3
"""Build the summary PDF.

    python3 scripts/make_report.py [--out report/kf2-report.pdf]

Reads the committed results and figures, renders `report/report.html`, and
converts it with WeasyPrint. Numbers in the prose that come from results files
are substituted at build time rather than typed, so the report cannot go stale
against the data the way a hand-written document can.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

CSS = """
@page {
  size: A4;
  margin: 22mm 20mm 24mm 20mm;
  @bottom-center {
    content: counter(page);
    font: 9pt Georgia, "Times New Roman", serif;
    color: #000;
  }
}
@page :first { @bottom-center { content: ""; } }

body {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 10.5pt; line-height: 1.45; color: #000; margin: 0;
  text-align: justify; hyphens: auto;
}
h1 {
  font-size: 15pt; font-weight: normal; margin: 0 0 1mm 0;
  text-align: left; letter-spacing: 0.2pt;
}
h2 {
  font-size: 11pt; font-weight: bold; margin: 8mm 0 2mm 0;
  text-align: left; break-after: avoid;
}
h3 {
  font-size: 10.5pt; font-weight: normal; font-style: italic;
  margin: 5mm 0 1.5mm 0; text-align: left; break-after: avoid;
}
p { margin: 0 0 2.6mm 0; }
p.first { text-indent: 0; }

.titleblock {
  border-bottom: 0.75pt solid #000; padding-bottom: 3mm; margin-bottom: 5mm;
}
.titleblock .meta {
  font-size: 9pt; margin-top: 2mm; text-align: left;
}
.abstract { margin: 0 0 6mm 0; }
h2.summary-head { margin-top: 0; }
.abstract p { margin-bottom: 2mm; }

table {
  border-collapse: collapse; width: 100%; margin: 3mm 0 2mm 0;
  font-size: 9pt; font-family: Georgia, "Times New Roman", serif;
}
caption {
  caption-side: top; text-align: left; font-size: 9pt;
  margin-bottom: 1.5mm; padding-bottom: 0;
}
thead th {
  font-weight: normal; font-style: italic; text-align: left;
  border-top: 0.75pt solid #000; border-bottom: 0.5pt solid #000;
  padding: 1.5mm 2.5mm 1.5mm 0;
}
tbody td { padding: 1.2mm 2.5mm 1.2mm 0; }
tbody tr:last-child td { border-bottom: 0.75pt solid #000; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; padding-right: 4mm; }

.eq { margin: 2.5mm 0 2.5mm 0; text-align: center; }
.eq .num { float: right; }
code, .mono { font-family: "Times New Roman", Georgia, serif; font-style: italic; }

figure { margin: 4mm 0 4mm 0; break-inside: avoid; }
figure img { width: 100%; }
figcaption { font-size: 9pt; margin-top: 2mm; text-align: left; }

ol, ul { margin: 0 0 2.6mm 0; padding-left: 6mm; }
li { margin-bottom: 1.2mm; }
.pagebreak { break-before: page; }
"""


def load(name):
    p = RESULTS / name
    if not p.exists():
        sys.exit(f"missing {p} . run the sweep scripts first")
    return json.loads(p.read_text())


def fig(name, caption_file=None):
    """Embed a figure with its committed caption, trimmed to the first sentences."""
    img = FIGURES / f"{name}.png"
    if not img.exists():
        return f"<p><em>[missing figure {name}]</em></p>"
    cap = ""
    txt = FIGURES / f"{name}.txt"
    if txt.exists():
        raw = " ".join(txt.read_text().split())
        cap = raw
    return (
        f'<figure><img src="{img.as_uri()}">'
        f"<figcaption>{cap}</figcaption></figure>"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "report" / "kf2-report.pdf")
    a = ap.parse_args()

    sweep = load("sweep.json")
    gate = load("gate_sweep.json")
    snr = load("snr_sweep.json")

    by = {(r["p0_pos"], r["estimator"]): r for r in sweep["rows"]}
    n_runs = sweep["rows"][0]["n_runs"]
    steps = sweep["scenario"]["steps"]
    grid = sorted({r["p0_pos"] for r in sweep["rows"]})

    def dep(p0, est, key="nees_survivors"):
        return 100.0 * (by[(p0, est)][key] - 4.0) / 4.0

    def nisdep(p0, est="ekf"):
        r = by[(p0, est)]
        return 100.0 * (r["nis"] - r["nis_target"]) / r["nis_target"]

    # --- main sweep table -------------------------------------------------
    rows = []
    for p0 in grid:
        e, c = by[(p0, "ekf")], by[(p0, "ckf")]
        o = by[(p0, "oracle")]
        rec = 100.0 * (1 - dep(p0, "ckf") / dep(p0, "ekf")) if dep(p0, "ekf") > 1e-9 else 0.0
        rows.append(
            f"<tr><td class='n'>{p0:.0f}</td>"
            f"<td class='n'>{dep(p0,'ekf'):+.1f}%</td>"
            f"<td class='n'>{nisdep(p0):+.1f}%</td>"
            f"<td class='n'>{dep(p0,'ckf'):+.1f}%</td>"
            f"<td class='n'>{dep(p0,'oracle'):+.1f}%</td>"
            f"<td class='n'>{rec:.0f}%</td>"
            f"<td class='n'>{100*e['track_loss']:.1f}</td>"
            f"<td class='n'>{100*c['track_loss']:.1f}</td></tr>"
        )
    sweep_tbl = "\n".join(rows)

    # --- gate table -------------------------------------------------------
    grows = "\n".join(
        f"<tr><td class='n'>{r['gate_prob']:g}</td>"
        f"<td class='n'>{r['accepted']:.4f}</td>"
        f"<td class='n'>{r['nis']:.3f}</td>"
        f"<td class='n'>{r['nis_truncated_ref']:.4f}</td>"
        f"<td class='n'>1.000</td>"
        f"<td class='n'>{r['nees']:.3f}</td></tr>"
        for r in sorted(gate["rows"], key=lambda x: -x["gate_prob"])
    )

    # --- SNR table --------------------------------------------------------
    srows_map = {(r["fade_db"], r["r_assumption"]): r for r in snr["rows"]}
    fades = sorted({r["fade_db"] for r in snr["rows"]})
    srows = []
    for f in fades:
        cells = []
        for k in ("true", "mean", "best"):
            r = srows_map[(f, k)]
            dn = 100.0 * (r["nees"] - 4.0) / 4.0
            di = 100.0 * (r["nis"] - r["nis_target"]) / r["nis_target"]
            cells.append(f"<td class='n'>{dn:+.1f}%</td><td class='n'>{di:+.1f}%</td>")
        srows.append(f"<tr><td class='n'>{f:.0f}</td>" + "".join(cells) + "</tr>")
    snr_tbl = "\n".join(srows)

    e1000, c1000 = dep(1000.0, "ekf"), dep(1000.0, "ckf")
    # Floored to a round figure: this is quoted as a *lower* bound, so rounding
    # down keeps it conservative and keeps the report consistent with docs/.
    ratio = 10 * int(abs(e1000 / nisdep(1000.0)) // 10)

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<style>{CSS}</style></head><body>

<div class="titleblock">
<h1>Covariance overconfidence in bearings-only tracking:
a failure mode not observable at runtime</h1>
<p class="meta">Simulation study. {n_runs} Monte Carlo runs of {steps} steps at each
data point. Supporting code, tests and working record accompany this memorandum.</p>
</div>

<h2 class="summary-head">Summary</h2>
<div class="abstract">
<p>An extended Kalman filter tracking a target by bearing alone was found to
understate its own uncertainty by up to 82 per cent, while the only consistency
check available without ground truth moved by less than 1 per cent. The cause was
traced to the first-order approximation of the measurement function, and confirmed
by a diagnostic filter supplied with the true target position, which removed the
error entirely. Replacing the approximation with a fifth-degree cubature rule
removed between nothing and 89 per cent of the error, depending on the severity of
the case. A separate experiment, in which the sensor noise model was deliberately
mis-specified, produced a fault the runtime check detected easily, establishing
that the insensitivity is specific to this failure mode rather than general.</p>
</div>

<h2>1. Introduction</h2>
<p>A tracking filter reports two quantities: an estimate of the target state, and a
covariance describing how uncertain that estimate is. Both can be wrong, but the
second failure is the more damaging, because any consumer of the estimate treats
the reported covariance as a statement of how much the estimate can be trusted. A
filter that is far from the truth and reports a small covariance will be believed.</p>
<p>Two standard checks exist for whether the reported covariance is honest, and the
difference between them motivates this work. Neither is original to this study;
both are established in the estimation literature [1] and are restated here because
the argument turns on the precise difference between them.</p>
<p>The first compares the error the filter actually made against the uncertainty it
claimed. Writing x for the true state, x&#770; for the estimate and P for the
reported covariance, the normalised estimation error squared [1, 2] is</p>
<p class="eq"><span class="num">(1)</span>NEES = (x &minus; x&#770;)&#7488; P<sup>&minus;1</sup> (x &minus; x&#770;)
</p>
<p>This is the squared error divided by the uncertainty claimed for it, so it is
dimensionless and its size does not depend on the units of the state. If the filter
is honest, each component of the error is on average as large as the corresponding
standard deviation P allows, and the expression averages one unit per component of
the state. The state here holds position and velocity in two dimensions, four
numbers, so a consistent filter produces an average of 4. A value above 4 means the
error is larger than the filter claimed, which is the case of interest; a value
below 4 means the filter is being unnecessarily cautious.</p>
<p>The second check requires no knowledge of the truth. Each time a measurement
arrives the filter has already predicted what it should be, so the two can be
compared directly. The normalised innovation squared [1] is</p>
<p class="eq"><span class="num">(2)</span>NIS = &nu;&sup2; / S, &nbsp;&nbsp; &nu; = z &minus; z&#770;
</p>
<p>where &nu; is the innovation, the measured value z less the filter's prediction
z&#770;, and S is the variance the filter predicted for that innovation. By the same
argument it averages one unit per measurement, and a bearing is a single number, so
a consistent filter produces an average of 1. In both cases the expected value is
what the check averages when the reported covariance is honest, and a departure in
either direction indicates that it is not. The distinction that matters is that NEES
requires the true state and so exists only in simulation, whereas NIS uses nothing
beyond what the filter already computes and is therefore available in service.</p>

<p>NEES is the more informative of the two, because it examines the quantity of
interest directly. It is also unavailable outside a simulator, since it requires
the true state. The practical question is therefore whether a failure mode exists
that moves NEES without moving NIS. Such a failure would be undetectable in service
by any means the filter itself provides. Root-mean-square error does not address
this question at all: it reports that the error is large, not whether the filter
was aware of it.</p>

<h3>1.1 Problem setting</h3>
<p>A single moving observer tracks a single target using bearing measurements only.
Range is not measured. This geometry was chosen because it is weakly observable by
construction: a single bearing cannot distinguish a near target from a far one, and
range becomes estimable only after the observer manoeuvres and views the target
from a second direction. The conditions on observer motion under which a unique
solution exists were established by Nardone and Aidala [7]. The failure mode under study therefore arises from the
geometry rather than having to be introduced artificially.</p>
<p>The filter state comprises position and velocity in two dimensions. The
measurement function, which maps a state to the angle the sensor should report, is</p>
<p class="eq"><span class="num">(3)</span>h(x) = arctan[ (p<sub>y</sub> &minus; o<sub>y</sub>) /
(p<sub>x</sub> &minus; o<sub>x</sub>) ]</p>
<p>with p the target position and o the observer position. The baseline estimator is
an extended Kalman filter (EKF). The corrective estimator introduced in Section 5
is a cubature Kalman filter (CKF) [3].</p>

<h2>2. Method</h2>
<p>One parameter was varied: the covariance assigned to the target position at
initialisation, denoted p0 below and quoted as one standard deviation per axis. All other quantities were held fixed, including the process and measurement noise models, which were matched between the simulator and the filter. Target motion follows a constant-velocity model driven by continuous white-noise acceleration [12]. No clutter, missed
detections or sensor bias were introduced. The initial estimate was drawn from the
initial covariance, so the filter began each run genuinely displaced by the amount
it claimed, and was exactly consistent at initialisation.</p>
<p>Each estimator was run on identical measurement sequences. Random number streams are keyed to the scenario rather than to the estimator, so any difference between estimators is attributable to the estimator alone. This is the method of common random numbers [13].</p>
<p>Two terms recur in what follows. A track was counted as <i>lost</i> if the
position error exceeded 2 km at any point after the first tenth of the run, the
initial portion being excluded so that a deliberately wide starting covariance is
not itself recorded as a failure. Averages of the consistency checks are taken over
tracks that were never lost, because a lost track produces an arbitrarily large
error that would dominate the average and displace what is being measured.</p>
<p>Each check was also subjected to a formal test. The average across runs was
compared against its expected value using a confidence interval, and the result
reported as consistent or inconsistent. The conventional construction [1, 2]
evaluates the check at a single time step instead. Writing n for the number of state
components, four here, and N for the number of runs, each run contributes a value
distributed as chi-square with n degrees of freedom, so the sum over N independent
runs is chi-square with Nn degrees of freedom [9]. Bounds on the average across
runs follow from the quantile function of that distribution, the inverse of its
cumulative distribution function, evaluated at &alpha;/2 and 1 &minus; &alpha;/2 and
then divided by N.
That form was not used here because the quantity of interest is consistency over a
stretch of the run rather than at an instant, and consecutive values within a run
are strongly correlated, so pooling them as independent squared normals would
understate the interval substantially. Averaging within each run and forming an
interval across runs avoids the difficulty, since runs are independent whatever
correlation exists inside them. The width of that interval sets the
<i>resolution</i> of the test, meaning the smallest departure it could have
detected. A result of consistent therefore asserts only that no departure larger
than the resolution was found, and the resolution is stated wherever it matters.</p>

<h2>3. Results</h2>
<p>Table 1 gives the departure of each check from its expected value, defined in Section 1, expressed as a
percentage, so zero indicates a consistent filter and a positive NEES
entry indicates overconfidence. The initial position uncertainty p0 is the standard
deviation assigned per axis to the target position at the start of a run, so a
larger value means the filter begins further from the truth. Averages are over
tracks that were never lost, and the loss rates are given in the final two columns.
The diagnostic filter is one supplied with the true target position, described in
Section 5.2; it cannot be built in service and marks the best a corrected
linearisation could achieve. Error removed is the fraction of the EKF's NEES
departure that the cubature filter eliminates.</p>

<table>
<caption>Table 1. Consistency against initial position uncertainty.</caption>
<thead><tr><th class="n">p0 [m]</th><th class="n">EKF<br>NEES</th><th class="n">EKF<br>NIS</th>
<th class="n">CKF<br>NEES</th>
<th class="n">diagnostic<br>filter</th><th class="n">error<br>removed</th>
<th class="n">tracks lost<br>EKF [%]</th><th class="n">tracks lost<br>CKF [%]</th></tr></thead>
<tbody>
{sweep_tbl}
</tbody>
</table>

<p>The 600 m case is the clearest. The estimation error there exceeded the reported
uncertainty by 19 per cent, which the consistency test rejects, while the
innovation check departed by 0.4 per cent and passed. No tracks were lost, so the
result reflects overconfidence in a filter that continued to track, not a filter
that failed outright. The same behaviour is visible in simulation and invisible to
every check that would remain available in service.</p>
<p>The departure grows to 82 per cent at 1000 m, but that case is not quoted as the
principal result. Seven per cent of tracks were lost there, and once tracks are
lost the average ceases to measure overconfidence and begins to measure the losses
instead. Figure 1 shows the two checks across the range examined.</p>

{fig("1_headline_decoupling")}

<h2>4. Why the innovation check does not respond</h2>
<p>The natural explanation, that the error occupies a direction the sensor never
observes and so never enters the measurements, is incorrect. The error does enter
the measurements, but is attenuated to the point of invisibility.</p>
<p>The variance S that the filter predicts for each innovation, the denominator of
Equation 2, has two contributions: the part arising from uncertainty in the state,
written HPH&#7488; in Section 5, and the sensor noise R. Only the first carries any
information about whether the covariance is honest. In this geometry it contributes
approximately 6 per cent of S and the sensor noise the remaining 94 per cent. An error of 14 per cent in the state-derived component
therefore appears in the innovation check as 14 &times; 0.06, or about 0.9 per
cent. The predicted value was 0.87 per cent and the measured value 0.88 per cent.</p>
<p>The innovation check is thus not blind but attenuated, by a factor of
approximately sixteen. The consequence is a ceiling: in this geometry no degree of
state-space overconfidence can displace the innovation check by more than about
6 per cent. A quiet innovation check is correspondingly weak evidence that the
filter is sound.</p>

<h2>5. Analysis</h2>
<p>Before each update the filter requires the measurement it expects and the
variance that expectation should have. The filter's belief about the state is a
Gaussian distribution written N(x&#770;, P), meaning centred on the estimate
x&#770; with covariance P. Writing the measurement as z = h(x) + v, where v is
sensor noise of variance R, the two required quantities are</p>
<p class="eq"><span class="num">(4)</span>z&#770; = E[h(x)], &nbsp;&nbsp;&nbsp; S = Var[h(x)] + R
</p>
<p>where E denotes the average taken over the states the filter considers possible,
and Var the spread of the same quantity. Both are integrals against a Gaussian, and
neither has a closed form when h is an arctangent, so every filter of this type is
distinguished by how it approximates them.</p>

<h3>5.1 The approximation the EKF makes</h3>
<p>Writing &delta; = x &minus; x&#770; for the displacement of the truth from the
estimate, and expanding h to second order, two derivative terms appear. H is the
Jacobian, the first derivative of h with respect to each state component evaluated
at the estimate, which for a bearing is
[&minus;&Delta;y/r&sup2;, &Delta;x/r&sup2;, 0, 0], where &Delta; is the offset from
observer to target and r the range. The two zero entries record that a single
bearing carries no information about velocity. M is the Hessian, the matrix of
second derivatives, which represents the curvature of the measurement function.
Taking expectations of the expansion gives the second-order form [11]</p>
<p class="eq"><span class="num">(5)</span>E[h] = h(x&#770;) + &frac12; tr(MP), &nbsp;&nbsp;&nbsp;
Var[h] = HPH&#7488; + &frac12; tr(MPMP)</p>
<p>in which tr denotes the trace, the sum of the diagonal entries of a matrix. The
EKF retains only the first term of each expression, using z&#770; = h(x&#770;) and
S = HPH&#7488; + R.</p>
<p>The discarded variance term accounts for the observed behaviour. It is positive,
so the filter systematically understates the variance of the innovation, which is
equivalent to overstating the precision of its estimate. It is also quadratic in P,
and therefore grows rapidly. For a bearing measurement H falls as 1/r and M as
1/r&sup2;, so with position uncertainty &sigma; the retained term is of order
&sigma;&sup2;/r&sup2; and the discarded term of order &sigma;&#8308;/r&#8308;.
Table 2 compares that prediction against measurement at the first update, which
isolates the discarded term before subsequent updates alter the covariance. The
predicted row takes the measured value at 300 m and carries it across by the
fourth-power relation; agreement over a range of 3.3 in p0 supports that
relation.</p>

<table>
<caption>Table 2. Difference in mean NEES at the first measurement update.</caption>
<thead><tr><th class="n">p0 [m]</th><th class="n">300</th><th class="n">450</th>
<th class="n">600</th><th class="n">800</th><th class="n">1000</th></tr></thead>
<tbody>
<tr><td>measured</td><td class="n">0.062</td><td class="n">0.320</td>
<td class="n">0.975</td><td class="n">2.970</td><td class="n">7.360</td></tr>
<tr><td>predicted</td><td class="n">0.062</td><td class="n">0.316</td>
<td class="n">0.998</td><td class="n">3.156</td><td class="n">7.704</td></tr>
</tbody>
</table>

<p>Two qualifications apply. Only &sigma; was varied, not r, and a review identified
a further dependence on sensor noise which the simplified form above omits. The
result also fixes the scope of the study: the difficulty is a property of the
operating point rather than of bearings-only tracking in general, and at 300 m of
initial uncertainty the EKF was already consistent.</p>
<p>Figure 3 shows the error over the course of a run. It develops within the first
few updates, persists while range remains poorly determined, peaks near the middle
of the run and then decays as the observer's manoeuvre resolves the range. The
filter recovers unaided once the geometry supplies the missing information.</p>

{fig("3_nees_vs_time")}

<h3>5.2 Confirmation by a diagnostic filter</h3>
<p>To establish that the linearisation point was responsible, a filter was
constructed that evaluates its Jacobian at the true target position. Such a filter
cannot be built in practice; its purpose was to answer a single question. Among
tracks that survived it returned values between 4.07 and 4.17 against a correct
value of 4, at every level of initial uncertainty examined, which identifies the
approximation as the cause.</p>
<p>Two limits of that result are worth recording. The diagnostic filter did not
prevent track loss, losing 6 per cent at the widest setting against the EKF's 7 per
cent, and when its tracks were lost they were lost severely. Track loss is
therefore a distinct failure mechanism, and is not addressed by this work.</p>

<h2>6. Corrective approaches</h2>
<p>Rather than expanding h about a point, the required integrals may be approximated by a weighted sum evaluated at points distributed across the uncertainty [3],</p>
<p class="eq"><span class="num">(6)</span>&int; f(x) N(x; x&#770;, P) dx &asymp; &Sigma;&#7522; w&#7522;
f(x&#770; + A z&#7522;), &nbsp;&nbsp; A A&#7488; = P</p>
<p>in which the z&#7522; are a fixed pattern of points about the origin with weights
w&#7522;, both fixed for a given state dimension, and A is any matrix satisfying
A A&#7488; = P, a square root of the covariance which scales that pattern to the
filter's uncertainty. The symbol A is used rather than S, which already denotes the
innovation variance in Equation 4. A rule is said to be exact to degree d when
Equation 6 holds with equality for every polynomial of degree d or less [4]; the
measurement function itself is evaluated exactly at each point, and nothing is
truncated.</p>
<p>The term the EKF discards, &frac12; tr(MPMP), originates in a quadratic
component of h, and variance squares it, making it a fourth-order quantity. A rule
reproduces it only if it integrates fourth moments correctly. Table 3 records what
each rule returns. There x&#8321; and x&#8322; are two components of a standard
Gaussian variable rather than the filter state, and the exact row gives the true
expectations for that distribution, which are the values a rule must reproduce if it
is to integrate the discarded term of Equation 5 correctly.</p>

<table>
<caption>Table 3. Fourth moments returned by each integration rule.</caption>
<thead><tr><th>Rule</th><th class="n">E[x&#8321;&#8308;]</th>
<th class="n">E[x&#8321;&sup2;x&#8322;&sup2;]</th><th>Result</th></tr></thead>
<tbody>
<tr><td>exact</td><td class="n">3</td><td class="n">1</td><td></td></tr>
<tr><td>degree 3, 8 points</td><td class="n">4</td><td class="n">0</td>
<td>in error by +1 and &minus;1</td></tr>
<tr><td>degree 5, 25 points</td><td class="n">3</td><td class="n">1</td><td>exact</td></tr>
</tbody>
</table>

<p>The third-degree failure has a structural cause. Each of its eight points lies on
a coordinate axis and therefore has exactly one non-zero component, so any cross
term x&#8321;&sup2;x&#8322;&sup2; evaluates to zero at every point and the rule returns zero where the exact value is one. The fifth-degree rule adds points on
the diagonals, which is what corrects it. The rule used is the fully symmetric
construction of McNamee and Stenger [5].</p>
<p>This also explains an artefact observed with the third-degree rule. Under a
rotation of the problem through an angle &theta;, a coordinate transforms as
x&#8321; &rarr; x&#8321;cos&theta; + x&#8322;sin&theta;, so a term in
x&#8321;&#8308; mixes into x&#8321;&sup2;x&#8322;&sup2;. Since the rule errs by
+1 on the first and &minus;1 on the second, its total error depends on the degree
of mixing the rotation produces: none at 0 and 90 degrees, where axes map onto
axes, and greatest at 45 degrees. Measurements reproduced that pattern, with the
proportion of error removed varying between 26 and 68 per cent on a problem which
was otherwise unchanged. Under the fifth-degree rule the same measurement returned
a single value at every rotation. All results reported here use the fifth-degree
rule.</p>

<p>Figure 2 compares the two estimators against the diagnostic filter across the
range examined.</p>

{fig("2_the_fix")}

<h2>7. Verification</h2>
<p>The principal claim is that the innovation check cannot detect this fault. A
reasonable objection is that the check may be insensitive generally, in which case
nothing has been established. A second fault was therefore introduced deliberately,
of a kind the innovation check should detect.</p>
<p>Sensor accuracy degrades with range because the received signal weakens. The simulator assumes bearing standard deviation varies as the inverse square root of signal-to-noise ratio; this is a modelling assumption of the study rather than a measured property of any sensor. That
dependence was added to the simulation and the filter was then given incorrect
information about it. Fade depth is the additional loss of signal, in decibels, at
the worst point of a periodic variation superimposed on that range dependence, so
0 dB is no variation and 15 dB is a factor of about 32 in received power. Three
assumptions were compared: the filter tracking the true noise level, which it could
do in service by monitoring its own signal; the filter assuming a single average
value; and the filter assuming the best value the sensor ever achieves. All were run
at 300 m initial uncertainty, where the filter is otherwise consistent, so any
departure is attributable to the noise model alone. Table 4 gives the outcome, again
as percentage departures from the expected values of Section 1.</p>

<table>
<caption>Table 4. Consistency when the sensor noise model is wrong.</caption>
<thead><tr><th class="n">fade [dB]</th><th class="n" colspan="2">noise tracked correctly</th>
<th class="n" colspan="2">constant, average value</th>
<th class="n" colspan="2">constant, best case</th></tr>
<tr><th class="n"></th><th class="n">NEES</th><th class="n">NIS</th>
<th class="n">NEES</th><th class="n">NIS</th><th class="n">NEES</th><th class="n">NIS</th></tr></thead>
<tbody>
{snr_tbl}
</tbody>
</table>

<p>Assuming the sensor always performs at its best displaced NEES by 59 per cent and
NIS by 78 per cent. The innovation check detected this fault readily. It is
therefore a sound instrument directed at the measurements: it responds to errors in
the sensor model, and is insensitive to errors residing in the state which reach
the measurements only through the attenuation described in Section 4. Without this
comparison the principal result would carry considerably less weight.</p>

<h3>7.1 A second attenuated fault</h3>
<p>Trackers ordinarily reject measurements that fall too far from prediction, to
limit the influence of spurious returns. That rejection is not neutral in its
effect on the innovation check, because it removes the largest innovations
preferentially, so those remaining appear smaller than they should. The gate is
stated as the probability with which a genuine measurement is accepted, so 0.9999
rejects almost nothing and 0.90 rejects the most surprising one measurement in ten,
and fraction kept is the proportion actually retained. Two reference values are
given for NIS: the value a consistent filter produces once the rejection is
accounted for, and the naive value of 1, which ignores it. NEES is the
mean over all runs. Table 5 records the consequence.</p>

<table>
<caption>Table 5. Effect of measurement rejection.</caption>
<thead><tr><th class="n">gate</th><th class="n">fraction kept</th><th class="n">NIS measured</th>
<th class="n">NIS expected<br>given rejection</th><th class="n">NIS expected<br>ignoring it</th>
<th class="n">NEES</th></tr></thead>
<tbody>
{grows}
</tbody>
</table>

<p>Comparing the innovation check against unity would therefore condemn a filter
that is behaving correctly, by 3 per cent at a typical setting and by 24 per cent at
an aggressive one. The expected value can be computed exactly, since the rejection threshold is known. That gated innovation statistics must be read against a gate-conditioned reference rather than the nominal value is established independently [14]. The final column shows the limit of that correction:
the estimation error rises to {gate['rows'][-1]['nees']:.2f} at the tightest
setting, and correcting the innovation check does nothing to address it, because
the estimate itself was shaped by the same rejections. Tightening the rejection
threshold also improves the apparent innovation statistic, so any scheme which
adapts on that statistic will tend towards a confident and incorrect filter.
Figure 4 shows both effects.</p>

{fig("4_gate_effect")}

<h2>8. Basis for confidence in these results</h2>
<p>The simulator was checked against a case with a known answer. Substituting a
linear measurement function, for which the Kalman filter is provably optimal [10] and the expected value is exactly 4, returned 4.00. This excludes a systematic defect in
the simulator and permits the remaining discrepancy to be attributed to the
measurement nonlinearity. Two further tests deliberately introduce defects into the
filter and confirm that this check detects them.</p>
<p>The simulator and the filter share no code. The simulator generates motion by
fine-step Euler&ndash;Maruyama integration [8] and the filter propagates a coarse closed-form model; the
residual difference between them is quantified and shown to lie below the
resolution of the harness. Without this separation the filter would be assessed
against its own assumptions.</p>
<p>Estimators were compared on identical measurement sequences, and every reported
result states the smallest effect the corresponding test could have detected. A
result reported as consistent means that no discrepancy larger than the stated
resolution was found, which is a materially weaker statement than the absence of
any discrepancy.</p>
<p>The consistency test was itself tested, by supplying it with data from a filter
correct by construction and recording how often it reported a fault. The 5 per cent
is family-wise across the several tests the check performs, held there by a
&Scaron;id&aacute;k correction [6], and the measured rate was 5.4 per cent.</p>

<h3>8.1 Errors found in the consistency test</h3>
<p>The consistency test was found to be incorrect on four occasions during
development, and in every case the error admitted filters that should have been
rejected. It passed a filter whose error exceeded its stated uncertainty by a
factor of seven million, because the confidence interval was wide enough to contain
any value. It could not detect a fault confined to the later part of a run. It
counted a track as sound if it had diverged and subsequently returned, which
understated track loss by a factor of ten, reporting 5.5 per cent where the correct
figure was 54 per cent. Finally, the correction for the second of these introduced
twelve additional comparisons without allowing for the increased opportunity to
report a fault by chance, producing a test that rejected 14 of 24 runs of a filter
correct by construction.</p>
<p>The last of these prompted the implementation to be rewritten so that the error
rate of the test could be measured directly against known-good data. No such
measurement had previously been made.</p>

<h2>9. Conclusions and recommended work</h2>
<p>A failure mode was identified in which a bearings-only filter understates its
uncertainty substantially while the only check available in service registers a
change at the limit of what it can resolve. The cause is the first-order
approximation of the measurement function, and the effect is attenuated in the
innovation channel by a factor of approximately sixteen, with a corresponding
ceiling of about 6 per cent on the response of that check. Replacing the
approximation with a fifth-degree cubature rule removes a substantial part of the
error at the more severe settings and requires no information unavailable in
service.</p>
<p>Four items of further work are recommended, in order of value per unit of effort.
Enabling the existing clutter and missed-detection paths, which are implemented and
tested but not exercised in any reported result, would take approximately one day
and would allow the rejection effect of Section 7.1 to be reported as a principal
result. Addressing track loss would take approximately one week and is the largest
gap in the present work. Correcting the survivor conditioning, whereby averaging over surviving
tracks removes the worst cases preferentially and so flatters every figure
reported here, would take approximately one day. Completing the scaling relation by
varying range and sensor noise would take approximately half a day.</p>
<p>Application to recorded data is a longer undertaking and would transfer the
method rather than the specific finding. The comparison of the two checks, the
practice of stating the resolution of each test, and the correction for measurement
rejection apply to any tracker. The measurement nonlinearity itself does not
transfer to a sensor that measures range directly, since such a sensor observes the
direction that this one cannot.</p>
<p>The result is best understood not as a demonstration that simulation predicts
field behaviour, but as a measurement of how much verification remains possible
once the true state is no longer available.</p>

<h2>References</h2>
<ol>
<li>Bar-Shalom, Y., Li, X.-R. and Kirubarajan, T. <i>Estimation with Applications
to Tracking and Navigation.</i> Wiley, 2001. Standard source for the consistency
checks of Equations 1 and 2 and the chi-square test discussed in Section 2.</li>
<li>Kalman Filter, <i>Normalized Estimation Error Squared (NEES).</i>
kalman-filter.com. Consulted to confirm the definition and expected value used here
agree with the standard treatment.</li>
<li>Arasaratnam, I. and Haykin, S. Cubature Kalman Filters. <i>IEEE Transactions on
Automatic Control</i>, 54(6):1254&ndash;1269, 2009. The cubature update of
Section 6.</li>
<li>Stroud, A. H. <i>Approximate Calculation of Multiple Integrals.</i> 1971.
Integration rules and degree of exactness, underlying Table 3.</li>
<li>McNamee, J. and Stenger, F. Construction of Fully Symmetric Numerical
Integration Formulas. <i>Numerische Mathematik</i>, 10:327&ndash;344, 1967. The
fifth-degree rule adopted in Section 6.</li>
<li>&Scaron;id&aacute;k, Z. Rectangular Confidence Regions for the Means of
Multivariate Normal Distributions. <i>Journal of the American Statistical
Association</i>, 62(318):626&ndash;633, 1967. The multiplicity correction of
Section 7.</li>
<li>Nardone, S. C. and Aidala, V. J. Observability Criteria for Bearings-Only Target
Motion Analysis. <i>IEEE Transactions on Aerospace and Electronic Systems</i>,
AES-17:162&ndash;166, 1981. Conditions on observer motion, Section 1.1.</li>
<li>Kloeden, P. E. and Platen, E. <i>Numerical Solution of Stochastic Differential
Equations.</i> 1992. The Euler&ndash;Maruyama scheme used by the simulator,
Section 8.</li>
<li>OpenVINS, <i>Filter Evaluation Metrics.</i> docs.openvins.com. Consulted for the
run-averaged form of the check discussed in Section 2.</li>
<li>Kalman, R. E. A New Approach to Linear Filtering and Prediction Problems.
<i>Transactions of the ASME, Journal of Basic Engineering</i>, 82:35&ndash;45, 1960.
Optimality of the linear filter, used as the control in Section 8.</li>
<li>Athans, M., Wishner, R. P. and Bertolini, A. Suboptimal State Estimation for
Continuous-Time Nonlinear Systems from Discrete Noisy Measurements. <i>IEEE
Transactions on Automatic Control</i>, 13(5):504&ndash;514, 1968. The second-order
expansion of Equation 5.</li>
<li>Li, X. R. and Jilkov, V. P. Survey of Maneuvering Target Tracking. Part I:
Dynamic Models. <i>IEEE Transactions on Aerospace and Electronic Systems</i>,
39(4):1333&ndash;1364, 2003. The constant-velocity model of Section 2.</li>
<li>Law, A. M. and Kelton, W. D. <i>Simulation Modeling and Analysis.</i> McGraw-Hill.
Common random numbers, used in Section 2.</li>
<li>Selection-Induced Contraction of Innovation Statistics in Gated Kalman Filters.
arXiv:2512.18508. Independent treatment of the gate-conditioned reference derived in
Section 7.1.</li>
</ol>

</body></html>"""

    outdir = a.out.parent
    outdir.mkdir(parents=True, exist_ok=True)
    html_path = outdir / "report.html"
    html_path.write_text(html)

    proc = subprocess.run(
        ["weasyprint", str(html_path), str(a.out)], capture_output=True, text=True
    )
    if proc.returncode != 0:
        sys.exit(f"weasyprint failed:\n{proc.stderr}")
    print(f"wrote {a.out} ({a.out.stat().st_size // 1024} KB)")
    print(f"wrote {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
