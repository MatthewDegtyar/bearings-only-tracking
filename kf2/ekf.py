"""Bearings-only extended Kalman filter over a planar constant-velocity target.

State ``[px, py, vx, vy]`` in the inertial frame. The ownship trajectory is a
known input, so the state is the target's absolute state rather than a relative
one -- this keeps the unobservable direction (range along the line of sight)
expressed in the same coordinates the observability Gramian will be built in.

This module must not share dynamics code with :mod:`kf2.datagen`. See that
module's docstring.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .datagen import wrap_pi


def cv_transition(dt: float) -> np.ndarray:
    """Constant-velocity state transition."""
    F = np.eye(4)
    F[0, 2] = dt
    F[1, 3] = dt
    return F


def cwna_process_noise(q: float, dt: float) -> np.ndarray:
    """Exact discrete-time covariance for continuous white-noise acceleration.

    This is the filter's model. It is deliberately *not* what the truth
    generator produces -- compare :func:`kf2.datagen.em_step_covariance`.
    """
    t2, t3 = dt * dt, dt**3
    Q = np.zeros((4, 4))
    Q[0, 0] = Q[1, 1] = q * t3 / 3.0
    Q[2, 2] = Q[3, 3] = q * dt
    Q[0, 2] = Q[2, 0] = q * t2 / 2.0
    Q[1, 3] = Q[3, 1] = q * t2 / 2.0
    return Q


@dataclass(frozen=True)
class Innovation:
    nu: float
    """Wrapped innovation [rad]."""
    S: float
    """Innovation covariance."""

    @property
    def nis(self) -> float:
        return self.nu * self.nu / self.S


class BearingsOnlyEKF:
    """Single-track EKF. One object per track, per run.

    Deliberately not vectorised across Monte Carlo runs. Association in Phase 3
    branches per run, so a batched implementation would have to be unwound
    again; and after this session's experience, readable beats fast until the
    numbers are trusted.
    """

    def __init__(self, q: float, sigma_bearing: float):
        self.q = float(q)
        self.R = float(sigma_bearing) ** 2
        self._x = np.zeros(4)
        self._P = np.eye(4)

    def initialise(self, x0: np.ndarray, P0: np.ndarray) -> None:
        self._x = np.array(x0, dtype=float).reshape(4)
        self._P = _symmetrise(np.array(P0, dtype=float).reshape(4, 4))

    @property
    def state(self) -> np.ndarray:
        return self._x.copy()

    @property
    def covariance(self) -> np.ndarray:
        return self._P.copy()


    def set_measurement_noise(self, sigma_bearing: float) -> None:
        """Set the measurement noise the filter *assumes* for the next update.

        Used by the SNR model. Separate from the noise actually applied to the
        data, which lives in kf2.datagen -- the whole point of the experiment is
        that those two can disagree.
        """
        self.R = float(sigma_bearing) ** 2

    # --- prediction -------------------------------------------------------
    def predict(self, dt: float) -> None:
        F = cv_transition(dt)
        self._x = F @ self._x
        self._P = _symmetrise(F @ self._P @ F.T + cwna_process_noise(self.q, dt))

    # --- measurement ------------------------------------------------------
    def predicted_bearing(self, own_xy: np.ndarray) -> float:
        d = self._x[:2] - np.asarray(own_xy)
        return float(np.arctan2(d[1], d[0]))

    def jacobian(self, own_xy: np.ndarray, x_lin: np.ndarray | None = None) -> np.ndarray:
        """d(bearing)/dx, shape (1, 4).

        ``x_lin`` overrides the point the Jacobian is evaluated at; the default
        is the filter's own current estimate. That default is precisely the
        choice this project is about -- linearising at the running estimate
        inflates the observable subspace of the linearised system relative to
        the true nonlinear one, so the covariance shrinks in a direction that
        carries no information.

        The override is the single hook every alternative needs: FEJ passes a
        linearisation trajectory that measurements never correct, and a
        diagnostic can pass ground truth to isolate whether the linearisation
        point is the mechanism at all.
        """
        point = self._x if x_lin is None else np.asarray(x_lin, dtype=float)
        dx, dy = point[:2] - np.asarray(own_xy)
        r2 = dx * dx + dy * dy
        H = np.zeros((1, 4))
        if r2 > 0.0:
            H[0, 0] = -dy / r2
            H[0, 1] = dx / r2
        return H

    def innovation(
        self, z: float, own_xy: np.ndarray, x_lin: np.ndarray | None = None
    ) -> Innovation:
        """Innovation and its covariance, without applying the update.

        Gating needs this before deciding whether to use the measurement, which
        is why it is separate from :meth:`update`.

        Note the asymmetry: the *predicted measurement* always uses the filter's
        own estimate -- that is the estimate's job -- while only the *Jacobian*
        respects ``x_lin``. Moving the predicted measurement too would be a
        different (and, without truth, unimplementable) filter.
        """
        H = self.jacobian(own_xy, x_lin)
        S = float((H @ self._P @ H.T)[0, 0]) + self.R
        # The innovation must be wrapped: a target near the +/-pi branch cut
        # otherwise produces a ~2 pi innovation and destroys the track.
        nu = float(wrap_pi(z - self.predicted_bearing(own_xy)))
        return Innovation(nu=nu, S=S)

    def update(self, z: float, own_xy: np.ndarray, x_lin: np.ndarray | None = None) -> Innovation:
        """Apply a measurement. Returns the innovation that was used."""
        H = self.jacobian(own_xy, x_lin)
        inn = self.innovation(z, own_xy, x_lin)
        if not np.isfinite(inn.S) or inn.S <= 0.0:
            raise FloatingPointError("non-positive innovation covariance")

        K = (self._P @ H.T) / inn.S  # (4, 1)
        self._x = self._x + (K * inn.nu).reshape(4)

        # Joseph form. The symmetric-difference update is cheaper but loses
        # positive-definiteness under the small-S / large-P conditions this
        # project deliberately drives the filter into, and an indefinite
        # covariance would confound an observability result with a numerical one.
        IKH = np.eye(4) - K @ H
        self._P = _symmetrise(IKH @ self._P @ IKH.T + self.R * (K @ K.T))
        return inn


def _symmetrise(P: np.ndarray) -> np.ndarray:
    """Force exact symmetry.

    Covariance updates accumulate asymmetry in the last bits; left alone it
    eventually surfaces as a spurious negative eigenvalue in the PSD test rather
    than as a real numerical problem.
    """
    return 0.5 * (P + P.T)
