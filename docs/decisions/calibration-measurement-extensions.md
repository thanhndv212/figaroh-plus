# Decision: Calibration with compliance, payloads, sessions and per-posture noise

- Status: Accepted (2026-12-24, by maintainer approval of
  [PR #305](https://github.com/thanhndv212/figaroh-plus/pull/305)); #293 to #297 implemented
- Date: 2026-12-24
- Issue: [#293](https://github.com/thanhndv212/figaroh-plus/issues/293),
  [#294](https://github.com/thanhndv212/figaroh-plus/issues/294),
  [#295](https://github.com/thanhndv212/figaroh-plus/issues/295),
  [#296](https://github.com/thanhndv212/figaroh-plus/issues/296),
  [#297](https://github.com/thanhndv212/figaroh-plus/issues/297)
  (package F2 of the
  [delivery plan](../plans/identification-calibration-delivery.md#field-request-packages-f1f6)).
- Supersedes / superseded by: None. Extends
  [calibration-estimation-methods.md](calibration-estimation-methods.md)
  (which lists `include_non_geometric` as unsupported outside `structural`)
  and [data-result-contract.md](data-result-contract.md).

## Context

Five requests extend the same calibration path. Each can be built alone, but
they share the per-posture data, the cross-validation slicing and the prior
groups. Deciding these once avoids five incompatible conventions.

What the code does today (`devel` `62a0884`):

- `estimation.configure()` refuses `non_geom` for every method except
  `structural`. `prior_group()` returns `joint_offset` for any name it does
  not know, so removing the refusal alone would give a compliance gain
  `k_*` a prior of 0.02 "rad" without an error.
- `calc_updated_fkm()` computes one gravity torque per posture from a single
  model, and finds base-frame parameters by substring, so a second base
  frame named `base_px_s2` would be taken for `base_px`.
- `whiten()` uses one `sigma` per measurement component for all postures.
- `_samples()` slices the measured data for each cross-validation fold, plus
  the attributes a calibrator names in `per_sample_attributes`.
- `calc_stddev()` scales the covariance by the residual variance for a free
  fit. A prior-based fit takes the noise it was given as absolute.
- `_sample_position_errors()` ignores orientation when it excludes outliers.
- `PoseObservations` already carries `session`, `mask` and `sample_index`.

## Decision

**Common rule.** Everything that varies between postures is one value (or
row) per posture, carried by `PoseObservations` and sliced by `_samples()`
in every fold. The same rules apply to `validation_data_file`. When a new
key is absent, results are numerically unchanged.

1. **Compliance (#293).** A new prior group `compliance`, in rad/(N·m) for
   revolute and m/N for prismatic joints. It has **no default size**: a
   plausible value depends on the robot, so `map` and `map_cv` raise when it
   is missing. `excitation` and `cv_subset` rank parameters by their expected
   size, so they need it too. Gains are candidates for removal like the
   joint parameters, since a joint that carries no varying gravity torque
   does not determine one. The report gives the correlation between each
   gain and the offset of the same joint. A name `prior_group()` does not
   recognise becomes an error.
2. **Payloads (#294).** A payload label per posture (CSV column `payload`)
   and a configuration table giving mass, centre of mass and attachment
   frame. The payload's static gravity torque is added to the robot's; the
   model is not rebuilt per payload. Inertia is accepted but has no effect
   on a static deflection. An unknown label is an error naming the CSV row.
   Both backends are tested, or the untested one is refused.
3. **Sessions (#295).** Configuration names which frames are per session
   (`base`, `tool`); the default stays one frame each. Session frames get
   the session in their name, and frame parameters are matched by **exact
   name**. They are nuisance parameters: free, without a prior. Every
   training fold contains every session. A validation session that was not in
   the fit is refused unless the configuration states which of its postures
   estimate its frames; those postures are not scored.
4. **Attitude outliers (#296).** An optional
   `parameters.outlier_threshold_rotation` in radians, compared with the
   angle of the residual rotation, worst marker first. The position threshold
   is unchanged and the two act independently; the report states which one a
   sample exceeded. It is refused when only one or two rotation components
   are measured, because the angle is then not observed.
5. **Noise per posture (#297).** Standard deviations per posture and
   component, as extra CSV columns. Full covariances are not accepted;
   `noise_rotation` still turns the diagonal one. Each method keeps its
   present scaling: the residual variance scales a free fit's covariance, and
   a prior-based fit takes the values as absolute. The report always gives
   the ratio of observed to stated noise, so optimistic values are visible.

## Alternatives and consequences

- *A default compliance prior.* Rejected: a wrong size is silent, and 10×
  errors are where prior-based estimation is known to do poorly. The cost is
  one more key the user must set.
- *One Pinocchio model per payload.* Rejected: more state to keep aligned
  with the parameters being fitted, for the same static torque.
- *Full covariance per posture.* Deferred: standard deviations with
  `noise_rotation` cover most cases. It can be added later without changing
  the columns.
- *Always estimating one noise scale.* Rejected: it would change the
  `map` results of an existing configuration with `noise_std` given, which
  #297 requires to stay equal.
- *Measured components only for the attitude threshold.* Rejected: the
  threshold would then mean something different for each sensor.

## Validation and implementation

Each issue keeps its own acceptance criteria and pull request, and adds a
test that results are unchanged when its key is absent. #293 also reruns the
TIAGo Pro `diagnostics.py` compliance fit, which uses `structural`. In addition:

- #297: the repeated-draw test (normalised errors with a standard deviation
  between 0.9 and 1.1) is required for `structural` and for a prior-based
  method, because the two scale the covariance differently.
- The last of the five to merge adds one simulated case combining two
  sessions, two payloads, compliance and unequal noise.

#293 to #297 are implemented. For #294 the MuJoCo backend was refused until
#313, which made poses and gravity torques independent of the backend. For #295
the frames of a validation session outside the fit are an unweighted
least-squares fit on its stated postures, with the joint parameters and shared
frames held at their fitted values. For #296 a round that
finds a wrong attitude excludes only the samples whose error, relative to its
threshold, is at least half of the largest: in simulation two attitudes wrong by
20 degrees among 20 bent the fit enough to put good samples above the threshold.
Rounds without a wrong attitude are as before. The threshold is also refused
when no rotation component is measured, and the reported reason is judged on the
final fit. For #297 the columns (`std_x1`, ...) are read only with
`estimation.noise_std: per_posture`, so that extra columns in a file cannot
change a fit. That setting also weights `structural`, which reads no other
`noise_std`. The ratio of observed to stated noise is given whenever the fit
used a stated noise; its degrees of freedom are the sum of one minus the
leverage of each row, because a prior takes less than one per parameter.
Validation errors, and the fit of a validation session's frames, are not
weighted. "What the code does today" describes `devel` before #293.
