"""Named scenarios.

A scenario is the complete description of an experiment: geometry, kinematics,
sensor and noise. Keeping them here rather than in the scripts means a result
can be reproduced from a name and a seed, and that two scripts cannot silently
disagree about what "the drone case" means.

Every scenario states its own reasoning. The numbers are not arbitrary and the
comments record why each was chosen, because a reader who disagrees with a
choice needs to know what it was standing in for.
"""

from __future__ import annotations

import math

from .config import DEG, Scenario

# ---------------------------------------------------------------------------
# Maritime / long-range: the geometry every result in report/ was produced with.
# ---------------------------------------------------------------------------

BASELINE = Scenario(name="baseline")


# ---------------------------------------------------------------------------
# Drone observation, plan view
# ---------------------------------------------------------------------------


def _velocity(speed: float, heading_deg: float) -> tuple[float, float]:
    psi = heading_deg * DEG
    return speed * math.cos(psi), speed * math.sin(psi)


_TGT_VX, _TGT_VY = _velocity(16.0, 35.0)

DRONE = Scenario(
    name="drone",
    # --- timing ---------------------------------------------------------
    # An engagement is over in about a minute, and a camera runs far faster
    # than a marine radar. 10 Hz for 60 s. The filter therefore gets many more
    # measurements than in the maritime case, but over a far shorter baseline,
    # which is the interesting difference: geometry diversity, not measurement
    # count, is what makes range observable.
    dt=0.1,
    steps=600,
    truth_substeps=20,
    mc_runs=400,
    # --- observer -------------------------------------------------------
    # A small fixed-wing or fast quadcopter. The weave is what buys range
    # observability, and it is deliberately fast enough to complete more than
    # one cycle inside the engagement.
    own_speed=25.0,
    own_psi0_deg=0.0,
    own_manoeuvre_amp_deg=25.0,
    own_manoeuvre_periods=1.5,
    # --- target ---------------------------------------------------------
    # Opens at 1031 m on a shallow crossing course. Chosen by scanning the
    # geometry rather than by taste: the requirement was that range stay inside
    # 300-1100 m, that the target be detected on most steps with no blackout
    # longer than a few seconds, and that the bearing sweep enough over the run
    # for range to become observable at all. Head-on gives no bearing rate and
    # is unobservable; a close beam pass is trivially observable and lets the
    # target through at 40 m. This sits between them.
    tgt_x0=1000.0,
    tgt_y0=250.0,
    tgt_vx0=_TGT_VX,
    tgt_vy0=_TGT_VY,
    # A hostile drone does not fly straight. This is the model error that
    # matters: the filter assumes constant velocity and the target does not
    # obey it. Unlike the measurement nonlinearity, this is a fault in the
    # motion model, and whether the innovation check can see it is the question
    # the scenario exists to answer.
    #
    # The amplitude was chosen by measurement, not by taste. 40 degrees over two
    # cycles commands 2.34 m/s^2 of lateral acceleration against a filter that
    # admits 0.32, and loses 100% of tracks -- that is not a perturbation, it is
    # a kill, and nothing can be measured through it. 6 degrees over one cycle
    # commands 0.175 m/s^2, displaces NEES by about 47% and loses 5% of tracks,
    # so the effect is large enough to measure and the filter still tracks.
    tgt_manoeuvre_amp_deg=6.0,
    tgt_manoeuvre_periods=1.0,
    # --- noise ----------------------------------------------------------
    # q is the acceleration PSD, so over a run of length T the unmodelled
    # velocity wander is sqrt(qT) and the position wander sqrt(qT^3/3). At
    # q = 0.1 that is 2.5 m/s and 85 m over 60 s: a manoeuvrable airframe, not a
    # ship, and not so wild that the geometry stops meaning anything. Detection
    # rate is insensitive to this choice (83% across two decades of q), so it is
    # set on physical grounds rather than to make the scenario behave.
    q=0.1,
    # A camera is a far better angle sensor than a radar. 0.25 deg is a few
    # pixels on a narrow-field sensor.
    sigma_bearing_deg=0.25,
    # --- initialisation -------------------------------------------------
    # Drone-scale, not ship-scale. Swept by the drone script.
    p0_pos=60.0,
    p0_vel=8.0,
    # --- sensor ---------------------------------------------------------
    # A gimballed camera with a wide aperture, pointed along the airframe
    # heading. An airframe-fixed narrow camera was tried first and is the wrong
    # model: at 60 degrees the weave sweeps the sensor off the target for 40 s
    # of a 60 s engagement, which no fielded system would accept. At 120 the
    # constraint still bites -- it produces blackouts of a few seconds when the
    # weave and the target's motion work against each other -- without
    # dominating every other effect.
    sensor_fov_deg=120.0,
    pd=0.95,
    pd_half_range=2000.0,
    pd_falloff_exponent=4.0,
    # Clutter shares the aperture: a false detection can only appear where the
    # sensor is actually looking.
    clutter_fov_deg=120.0,
    clutter_rate=0.0,
    # --- evaluation -----------------------------------------------------
    # 2 km is meaningless at this scale. A track 300 m adrift on an 800 m
    # engagement is lost in any sense that matters.
    divergence_pos_error=300.0,
)

SCENARIOS = {sc.name: sc for sc in (BASELINE, DRONE)}


def get(name: str) -> Scenario:
    try:
        return SCENARIOS[name]
    except KeyError:
        raise ValueError(f"unknown scenario {name!r}; have {sorted(SCENARIOS)}") from None
