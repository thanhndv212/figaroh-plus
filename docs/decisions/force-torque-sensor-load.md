# Decision: Identify the load and bias of a force/torque sensor

- Status: Accepted 2027-01-02 (maintainer, on [PR #380](https://github.com/thanhndv212/figaroh-plus/pull/380))
- Date: 2027-01-02
- Issue: [#304](https://github.com/thanhndv212/figaroh-plus/issues/304), package F6
  ([tracker #339](https://github.com/thanhndv212/figaroh-plus/issues/339)). Planned for 1.8.0.
- Supersedes / superseded by: None. Shares the single-body fit of
  [payload-identification.md](payload-identification.md) and returns the result type of
  [result-file-and-script-api.md](result-file-and-script-api.md).

## Context

A six-axis force/torque sensor reads the weight and inertia of what is mounted on
it, plus a bias. Both must be known before contact forces can be read. FIGAROH had
no way to find them: its external-wrench mode is for the base of a floating-base
robot, and the key `external_wrench_offsets` had no effect.

## Decision

- `SensorMotion` describes the motion of the sensor frame, from joints and a robot
  model or from measured poses.
- `identify_sensor_load()` fits the ten inertial parameters of the load and the six
  bias values together, and returns an `EstimationResult`.
- `compensate_wrench()` removes the load and the bias, and returns the contact
  wrench at a chosen frame with its uncertainty.

| Choice | Why | Rejected |
|---|---|---|
| The motion is separate from the fit | A sensor that is not on a modelled robot has poses but no joints | One function with two sets of arguments |
| `direction` has no default | Sensors differ, and a wrong sign gives a plausible but wrong answer | Assuming one, or silently keeping the one that fits best |
| The contact wrench is always what the environment applies to the load | Users need not think about the sign of the sensor again | Keeping the sign of the sensor |
| Tilts below 0.05 rad (RMS) about an axis do not separate weight from bias | Noise, pose errors or bias drift would decide the result | Relying on `std`, which does not include drift |
| Undetermined parameters have no value, and a reason | A minimum-norm number looks like a result | Returning that number |
| Compensation refuses a motion that needs an unknown parameter | Taking it as zero would look like a contact | Silent zero |
| `external_wrench_offsets` gives a warning when set, and is removed in 2.0 | It never had an effect | Giving it one, which would change the floating-base mode |

## Evidence

The acceptance criteria are tested in `tests/unit/test_force_torque.py`, on readings
simulated with Newton–Euler equations written separately from the regressor.

Recordings of a real TIAGo wrist sensor, 2027-01-02:

| Recording | Mass beyond the sensor |
|---|---|
| `calibration_slow` | 0.793 ± 0.002 kg |
| `dynamic`, same hand | 0.795 ± 0.003 kg |
| `calibration_weight`, with a payload | 1.267 ± 0.004 kg |

With the wrong direction, the force residual is about ten times larger.

## Limits

- Nobody weighed the TIAGo hand or payload: the recordings agree with each other,
  which does not prove accuracy.
- The bias moved by about 0.3 N between those recordings. `std` does not include
  drift, so the bias must be identified again in each session.
- `std` assumes noise that is independent between samples. Filtered signals need a
  `mask` that keeps about one sample per filter period.
- Cross-talk, temperature drift and moving loads are not modelled.

## Consequences

The new names are experimental. The numerical results of the floating-base mode and
of `identify_payload()` are unchanged.
