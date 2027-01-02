# Decision: Identify only the payload of a robot

- Status: Accepted 2027-01-02 (maintainer, on [PR #379](https://github.com/thanhndv212/figaroh-plus/pull/379))
- Date: 2027-01-02
- Issue: [#303](https://github.com/thanhndv212/figaroh-plus/issues/303), package F6
  ([tracker #339](https://github.com/thanhndv212/figaroh-plus/issues/339)). Planned for 1.8.0.
- Supersedes / superseded by: None. Returns the result type of
  [result-file-and-script-api.md](result-file-and-script-api.md).

The record covers the payload from joint torques. Load and bias from a
force/torque sensor ([#304](https://github.com/thanhndv212/figaroh-plus/issues/304))
are decided in [force-torque-sensor-load.md](force-torque-sensor-load.md).

## Context

Users need the mass, centre of mass and inertia of what a robot carries. Fitting
the whole robot for this needs long exciting motions, and puts the errors of the
arm into the payload. The existing known-payload functions go the other way: they
use a known mass to improve the robot model.

## Decision

1. **One function.** `identify_payload(robot, loaded, frame, ...)` takes
   `TrajectoryData` and returns an `EstimationResult`, like `identify()`. It is
   experimental, and writes nothing.
2. **The robot model is held fixed.** Only the ten parameters of one body at
   `frame` are estimated, and joint friction on request.
3. **Two recordings are one fit.** With `unloaded`, a second body at the same
   frame is present in both recordings and absorbs the error of the robot model.
   The payload is present in `loaded` only.
4. **What the data does not determine has no value.** It is listed with a reason.
   Postures at rest (`static=True`) give the mass and the centre of mass only.
5. **Physical limits apply only when needed.** The unconstrained answer is kept
   when a real body can have it. Otherwise the fit is repeated with a positive
   mass and a valid inertia, and `physical.limit_active` is 1. The covariance is
   that of the unconstrained fit in both cases.
6. **The uncertainty has two parts.** The effort noise is always included. The
   error of the robot model is added only when the user gives its size with
   `link_mass_std`.
7. **The result has two forms:** at `frame`, and at the centre of mass, which most
   robot controllers ask for.

The regressor and the fit of a single body are private modules, so that #304 can
share them before their interface is fixed.

## Alternatives rejected

| Alternative | Reason |
|---|---|
| A subclass of `BaseIdentification` | It needs a configuration and a full regressor to estimate one body |
| Subtract the torques of the two recordings | It needs identical motions, or interpolation |
| Minimum-norm values for undetermined parameters | They look like results |
| Always solve the fit with physical limits | Slower, and its covariance is not that of a linear fit |
| A default size for the robot model error | It differs between robots, and the residual does not show it |

## Evidence and limits

Simulation of a 6-joint arm: 2 kg payload, 5 % random error on each link mass,
0.02 N·m of noise, `link_mass_std=0.05`, 12 seeds.

| Recording | RMS mass error | Reported standard deviation |
|---|---|---|
| One, with the payload | 39.6 g | 61 g |
| Two different motions | 4.8 g | 5.6 g |
| The same motion twice | 0.026 g | 1.4 g |

- With the same motion twice the standard deviation is too large: the residual
  still contains the model error that cancels in the payload.
- The noise is assumed independent between samples. Filtered signals make the
  standard deviation too small.
- No result on a real arm supports this record.
