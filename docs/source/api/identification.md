# Identification

The identification module provides tools for dynamic parameter
identification of robots, including the
[reporting & verification suite](../reporting_and_verification.md)
(`print_quality_report()`, `export_html_report()`, `verify()`,
`export_verification_report()`) attached directly to `BaseIdentification`.

To run it from a script without a subclass, see `identify()` in
[Use FIGAROH from a script](../workflows/script.md). To identify only what a
robot carries, see `identify_payload()` in
[Identify a payload](../workflows/payload.md). For a force/torque sensor, see
`identify_sensor_load()` in
[Calibrate a force/torque sensor](../workflows/force-torque.md).

## base_identification

::: figaroh.identification.base_identification
    options:
      show_root_heading: false

## identification_tools

::: figaroh.identification.identification_tools
    options:
      show_root_heading: false

## config

::: figaroh.identification.config
    options:
      show_root_heading: false

## parameter

::: figaroh.identification.parameter
    options:
      show_root_heading: false

## physical_fit

Direct LMI effort fit over all standard parameters (public since #61;
`figaroh.identification._physical_comparator` remains as a deprecated alias
until 2.0).

::: figaroh.identification.physical_fit
    options:
      show_root_heading: false

## inertial_parameterization

Experimental (not re-exported from `figaroh.identification`). Log-Cholesky
coordinates for one link's inertial parameters (#23): exact
maps between `p10`, the pseudo-inertia and `z`, the Jacobian `d p10 / d z`,
an opt-in reported repair and per-joint dictionary helpers. It is a
representation for estimators to build on, not an estimator, and imports
neither PICOS nor CVXOPT. See the
[boundary-aware log-Cholesky decision](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/log-cholesky-boundary-aware.md).

::: figaroh.identification.inertial_parameterization
    options:
      show_root_heading: false

## log_cholesky_fit

Experimental (not re-exported from `figaroh.identification`). Opt-in,
boundary-aware log-Cholesky fit (#24) for a `ComparatorProblem`. It first
checks the regularised unconstrained optimum. If every link stays inside the
pseudo-inertia margin and the mass bounds, it minimises the direct-fit
objective in log-Cholesky coordinates from a feasible start (the
unidentifiable directions are pinned to that optimum). Otherwise it solves
the same objective as the direct-fit SDP. `notes` records the branch, the
detection, the start (and any opt-in repair) and why the iteration stopped.
Identifiability (`detection["rank"]`) is reported separately from physical
feasibility. Statuses such as `invalid_start`, `time_budget`,
`nonfinite_trial` and `max_nfev` come back unaccepted with no estimate.
`BaseIdentification` runs it for `physical_fit: {method: log_cholesky}`
(#25), with options from `physical_fit.log_cholesky` and the SDP solver from
`physical_fit.solver`; `result["physical_fit"]["log_cholesky"]` carries the
branch, rank, pinned null-space dimension, start repairs and interior stop
reason. See the
[boundary-aware log-Cholesky decision](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/log-cholesky-boundary-aware.md).

::: figaroh.identification.log_cholesky_fit
    options:
      show_root_heading: false

## selection

::: figaroh.identification.selection
    options:
      show_root_heading: false

## Physical inertial conventions

Physical-consistency utilities use Pinocchio dynamic-parameter order:
`[m, mx, my, mz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz]`. The first moments are
`h = m*c`; the six tensor entries describe rotational inertia `I_O` about
the link-frame origin. They are distinct from inertia `I_C` about the centre
of mass: `I_O = I_C + m * ((c.T*c)*eye(3) - c*c.T)`.

The physical constraint is positive semidefiniteness of the pseudo-inertia
`P = [[Sigma, h], [h.T, m]]`, with
`Sigma = 0.5*trace(I_O)*eye(3) - I_O`. Projection uses this second-moment
block as its decision variable and converts back using
`I_O = trace(Sigma)*eye(3) - Sigma`. Its objective and weights apply to the
ten dynamic parameters. SDP reconstruction imposes the same pseudo-inertia
constraint while preserving its base-parameter equalities.

The existing CAD `com_bounds` option bounds first moments `h`, in kg*m,
rather than CoM coordinates in metres. Physical feasibility does not establish
identifiability or complete inertial URDF export.
