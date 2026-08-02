"""Monte Carlo orchestration.

Nothing here reports a single run: single-run trajectory plots hide every effect
this project cares about, so divergence is a rate and consistency is a
distribution.

This module is glue. It owns no models and no statistics -- it wires
:mod:`kf2.datagen`, :mod:`kf2.ekf` and :mod:`kf2.gating` together and hands plain
arrays to :mod:`kf2.evaluation`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import datagen
from .config import Scenario
from .ckf import BearingsOnlyCKF, IteratedCKF
from .ekf import BearingsOnlyEKF
from .evaluation import (
    GateReport,
    evaluate_consistency,
    evaluate_robustness,
    nees_of,
    survivor_mask,
)
from .gating import associate, gate_threshold, truncated_chi2_moments
from .snr import assumed_sigma


@dataclass(frozen=True)
class RunResult:
    """One Monte Carlo trial. Arrays are indexed by time step 0..steps."""

    run: int
    nees: np.ndarray
    """NaN where the covariance was not positive definite."""
    nis: np.ndarray
    """NaN at k=0 and wherever no measurement was accepted."""
    pos_err: np.ndarray
    vel_err: np.ndarray
    pos_sigma: np.ndarray
    """sqrt(trace of the position block of P) -- what the filter claims."""
    accepted: np.ndarray
    n_candidates: np.ndarray
    misassociated: int
    """Accepted a clutter bearing instead of the target's. Zero in Phase 1."""
    truth: np.ndarray
    """(steps+1, 4). Carried so callers never have to regenerate it."""


@dataclass(frozen=True)
class McResult:
    scenario: Scenario
    ownship: datagen.OwnshipTrack
    nees: np.ndarray  # (n_runs, steps+1)
    nis: np.ndarray  # (n_runs, steps+1)
    pos_err: np.ndarray
    vel_err: np.ndarray
    pos_sigma: np.ndarray
    accepted: np.ndarray
    truth_mean: np.ndarray  # (steps+1, 4) mean truth, for plotting geometry
    misassociation_rate: float
    estimator: str = "ekf"

    @property
    def n_runs(self) -> int:
        return self.nees.shape[0]

    @property
    def t(self) -> np.ndarray:
        return self.ownship.t


#: Estimators are interchangeable by construction: they share an interface, and
#: the noise streams do not depend on which one runs. So a comparison between
#: them is *paired* -- every estimator sees byte-identical measurements.
#:
#: Values are factories taking the Scenario, so estimator options live in the
#: scenario like everything else that can change a number.
ESTIMATORS = {
    "ekf": lambda sc: BearingsOnlyEKF(sc.filter_q, sc.sigma_bearing),
    "ckf": lambda sc: BearingsOnlyCKF(sc.filter_q, sc.sigma_bearing, sc.ckf_degree),
    "ickf": lambda sc: IteratedCKF(
        sc.filter_q,
        sc.sigma_bearing,
        sc.ckf_iterations,
        sc.ckf_iteration_tol,
        sc.ckf_sample_from,
        sc.ckf_degree,
    ),
}

#: Estimators that are handed ground truth as their linearisation point.
#: **Not implementable.** These exist only to bound what is achievable: if the
#: oracle removes an error, the linearisation *point* is the mechanism; if it
#: does not, the linearisation itself is. Keeping them in the same harness is
#: what stops the diagnostic and the headline tables drifting apart -- an earlier
#: version ran the oracle as a separate script at a different run count and the
#: two disagreed by 0.2 in NEES for no stated reason.
ORACLE_ESTIMATORS = {"oracle"}
ESTIMATORS["oracle"] = ESTIMATORS["ekf"]


def run_trial(
    sc: Scenario,
    run: int,
    own: datagen.OwnshipTrack | None = None,
    estimator: str = "ekf",
) -> RunResult:
    """Execute one trial. Pure in ``(scenario, run, estimator)`` -- no shared state."""
    own = datagen.ownship_track(sc) if own is None else own
    truth = datagen.target_truth(sc, run)
    detections = datagen.generate_detections(sc, truth, own, run)
    threshold = gate_threshold(sc.gate_prob, dim=1)

    try:
        factory = ESTIMATORS[estimator]
    except KeyError:
        raise ValueError(f"unknown estimator {estimator!r}; have {sorted(ESTIMATORS)}") from None
    ekf = factory(sc)
    ekf.initialise(datagen.initial_estimate(sc, truth[0], run), datagen.initial_covariance(sc))

    n = sc.steps + 1
    nees = np.full(n, np.nan)
    nis = np.full(n, np.nan)
    pos_err = np.zeros(n)
    vel_err = np.zeros(n)
    pos_sigma = np.zeros(n)
    accepted = np.zeros(n, dtype=bool)
    n_candidates = np.zeros(n, dtype=int)
    misassociated = 0

    def record(k: int) -> None:
        e = truth[k] - ekf.state
        P = ekf.covariance
        pos_err[k] = float(np.hypot(e[0], e[1]))
        vel_err[k] = float(np.hypot(e[2], e[3]))
        pos_sigma[k] = float(np.sqrt(P[0, 0] + P[1, 1]))
        # NaN when P is unusable: a broken covariance is reported, not absorbed.
        nees[k] = nees_of(e, P)

    oracle = estimator in ORACLE_ESTIMATORS

    # What R the filter assumes each step. None means "leave it alone", which is
    # the path taken whenever the SNR model is off -- so results stay identical.
    filter_sigma = None
    if sc.snr_enabled:
        assumed = assumed_sigma(sc, own.xy, own.t)
        # "true" means the filter tracks the SNR it measures, which needs the
        # realised range. A receiver does measure its own SNR, so this is
        # available at runtime without ground truth.
        filter_sigma = datagen.measurement_sigma(sc, truth, own) if assumed is None else assumed

    record(0)
    for k in range(1, n):
        ekf.predict(sc.dt)
        if filter_sigma is not None:
            ekf.set_measurement_noise(filter_sigma[k])
        x_lin = truth[k] if oracle else None
        assoc = associate(ekf, own.xy[k], detections.per_step[k], threshold, x_lin)
        n_candidates[k] = assoc.n_candidates
        if assoc.accepted:
            ekf.update(assoc.z, own.xy[k], x_lin)
            nis[k] = assoc.nis
            accepted[k] = True
            if detections.truth_index[k] is not None and assoc.picked_index != detections.truth_index[k]:
                misassociated += 1
        record(k)

    return RunResult(
        run=run,
        nees=nees,
        nis=nis,
        pos_err=pos_err,
        vel_err=vel_err,
        pos_sigma=pos_sigma,
        accepted=accepted,
        n_candidates=n_candidates,
        misassociated=misassociated,
        truth=truth,
    )


def run_monte_carlo(sc: Scenario, progress: bool = False, estimator: str = "ekf") -> McResult:
    own = datagen.ownship_track(sc)
    results = []
    truth_sum = np.zeros((sc.steps + 1, 4))
    for run in range(sc.mc_runs):
        r = run_trial(sc, run, own, estimator)
        results.append(r)
        truth_sum += r.truth
        if progress and (run + 1) % max(1, sc.mc_runs // 10) == 0:
            print(f"  {run + 1}/{sc.mc_runs} runs", flush=True)

    stack = lambda attr: np.vstack([getattr(r, attr) for r in results])  # noqa: E731
    total_updates = sum(int(r.accepted.sum()) for r in results)
    misassoc = sum(r.misassociated for r in results)

    return McResult(
        scenario=sc,
        ownship=own,
        nees=stack("nees"),
        nis=stack("nis"),
        pos_err=stack("pos_err"),
        vel_err=stack("vel_err"),
        pos_sigma=stack("pos_sigma"),
        accepted=stack("accepted"),
        truth_mean=truth_sum / sc.mc_runs,
        misassociation_rate=(misassoc / total_updates) if total_updates else 0.0,
        estimator=estimator,
    )


def nis_reference(sc: Scenario) -> float:
    """Expected NIS of accepted innovations under this scenario's gate.

    The validation gate is always on -- even in Phase 1, where it rejects ~0.3%
    of true measurements at the default 99.7% gate. Those rejections are not
    random: the gate removes exactly the largest innovations, so the accepted
    sample is truncated and reads low. Testing against the naive value of 1
    would flag a correct filter.
    """
    return truncated_chi2_moments(gate_threshold(sc.gate_prob, dim=1), dim=1)[0]


def evaluate(mc: McResult) -> GateReport:
    """Apply the consistency gate to a Monte Carlo result.

    Consistency is computed twice: over all runs (the verdict) and over surviving
    runs only (reported). See :class:`kf2.evaluation.GateReport` for why neither
    is sufficient alone.
    """
    sc = mc.scenario
    kw = dict(
        n_windows=sc.gate_windows,
        alpha=sc.gate_alpha,
        max_ci_width_frac=sc.max_ci_width_frac,
        max_ci_width_frac_nis=sc.max_ci_width_frac_nis,
        nis_target=nis_reference(sc),
    )
    alive = survivor_mask(
        mc.pos_err,
        settle_index=sc.settle_index,
        divergence_pos_error=sc.divergence_pos_error,
    )
    survivors = (
        evaluate_consistency(mc.nees[alive], mc.nis[alive], **kw) if alive.any() else None
    )
    return GateReport(
        consistency=evaluate_consistency(mc.nees, mc.nis, **kw),
        robustness=evaluate_robustness(
            mc.pos_err,
            mc.nees,
            settle_index=sc.settle_index,
            divergence_pos_error=sc.divergence_pos_error,
        ),
        consistency_survivors=survivors,
    )
