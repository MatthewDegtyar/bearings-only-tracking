# 13 — SNR, and the control for the whole thesis

## What we did

Made the measurement noise follow SNR instead of being a constant, then compared
three things a filter might assume about it.

The chain, all scenario-controlled (`kf2/snr.py`):

```
SNR(t)   = SNR_ref · (r_ref / r(t))²  · fade(t)      one-way, passive receiver
σ_θ(t)   = k_crlb / √SNR(t)                          Cramér–Rao form for angle
```

Together: **σ_θ grows linearly with range**. `k_crlb` absorbs array aperture,
element count, snapshot count and beam-broadening — the point is that `σ_θ` *falls
out of* SNR rather than being a free constant. By default it is calibrated so
`σ(SNR_ref) = sigma_bearing`, so the knob varies the noise without relocating it.

Three filter configurations, on identical data:

- **`true`** — the filter tracks the SNR it measures. Realistic: a receiver knows
  its own SNR, no ground truth needed.
- **`mean`** — one constant `R`, the RMS σ over the *nominal* geometry.
- **`best`** — one constant `R`, the best-case σ. The optimistic choice.

**Default off**, and verified bit-identical with the knob off even when every SNR
parameter is set to absurd values.

## Result

300 runs per cell at `p0 = 300 m`, where the filter is otherwise consistent so
departures are attributable to `R`. Control with the model off: NEES 3.996.

| fade | σ_θ span | `true` NEES/NIS | `mean` NEES/NIS | `best` NEES/NIS |
|---|---|---|---|---|
| 0 dB | 0.35–0.72° | −0.8% / +0.5% | +5.5% / −1.0% | +58.8% / **+78.2%** |
| 3 dB | 0.35–0.92° | −0.9% / +0.5% | +2.6% / −1.4% | +116% / **+127%** |
| 6 dB | 0.35–1.29° | −0.9% / +0.5% | +0.8% / −3.2% | +266% / **+175%** |
| 10 dB | 0.35–2.05° | −0.8% / +0.5% | −0.3% / −6.5% | +2514% / **+226%** |
| 15 dB | 0.35–3.64° | −0.6% / +0.4% | −2.0% / **−11.3%** | +9154% / **+276%** |

- **`true`** is consistent at every fade depth, and costs nothing.
- **`mean`** is mildly overconfident with no fade and gets *safer* as fades deepen,
  because the RMS is dragged up by the troughs.
- **`best`** is catastrophic and worse with every dB. Assuming your sensor is always
  at its best is the one constant-`R` choice that cannot be defended.

## Why this is the most important result in the project

**Look at the NIS column. NIS sees this one.**

A wrong `R` enters `S` directly, so the innovation diagnostic detects it — +78%
against NEES's +59% at zero fade. And at 15 dB the reverse asymmetry appears: the
`mean` case is caught by NIS (−11.3%, against a 0.8% resolution) while NEES barely
moves (−2.0%).

| failure mode | NEES | NIS | ratio |
|---|---|---|---|
| linearisation ([07](07-the-mechanism.md)) | +82% | +0.9% (at resolution) | **≥ 90** |
| mis-specified `R` (here) | +59% | +78% | **0.75** |

This is a **control**. It shows that NIS-blindness is not a general weakness of NIS
— it is specific to the linearisation/observability mechanism. NIS is a
*measurement-model* diagnostic, and it is blind precisely where the error lives in
the state space and never reaches the innovations.

Without this, "NIS didn't see it" would be a much weaker claim: it could have meant
NIS is simply a poor instrument. It isn't. It is a good instrument pointed at the
wrong thing.

## Verify

```sh
python3 scripts/snr_sweep.py --runs 300
python3 -m pytest tests/test_snr.py -q
```

- `test_disabled_reproduces_bit_identical_results` — the load-bearing one: with the
  knob off, no SNR parameter may change any number.
- `test_passive_receiver_spreading_is_one_way` — 20 dB per decade, not 40.
- `test_crlb_variance_is_inversely_proportional_to_snr`
- `test_sigma_is_proportional_to_range`
- `test_assumptions_use_the_nominal_geometry_not_the_realised_one`

## Audit notes

- **`k_crlb` is a lumped constant, not a modelled array.** No beamformer, no array
  geometry, no snapshots. The claim is about the *shape* of the dependence
  (`σ ∝ 1/√SNR`, `SNR ∝ 1/r²`), not about any particular front end.
- **The fade is deterministic and periodic**, not a random process. That keeps a
  scenario reproducible from its parameters and stops the fade being confused with
  the measurement noise it modulates — but real fading is stochastic and this does
  not model that.
- **`mean` and `best` are computed from the nominal geometry**, not per-run truth,
  because a design-time constant `R` would be chosen from an expected geometry.
  Deriving them from each run's truth would flatter them.
- **`true` uses the realised range.** Justified because a receiver measures its own
  SNR — but it is worth noting this is the one place a filter configuration touches
  a truth-derived quantity, and the justification is physical rather than structural.
- Run only at `p0 = 300 m`. The interaction between a mis-specified `R` and the
  linearisation mechanism at wide priors is unexplored.
