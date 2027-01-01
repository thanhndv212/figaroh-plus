# Calibration

The calibration module provides tools for geometric calibration of robots,
including the [reporting & verification suite](../reporting_and_verification.md)
(`print_quality_report()`, `export_html_report()`, `verify()`,
`export_verification_report()`) attached directly to `BaseCalibration`.

To run it from a script without a subclass, see `calibrate()` and `calibrated_model()` in
[Use FIGAROH from a script](../workflows/script.md).

## base_calibration

::: figaroh.calibration.base_calibration
    options:
      show_root_heading: false

## calibration_tools

::: figaroh.calibration.calibration_tools
    options:
      show_root_heading: false

## estimation

Parameter selection and estimation methods; see
[Calibration estimation methods](../concepts/calibration_estimation.md).

::: figaroh.calibration.estimation
    options:
      show_root_heading: false

## config

::: figaroh.calibration.config
    options:
      show_root_heading: false

## parameter

::: figaroh.calibration.parameter
    options:
      show_root_heading: false

## data_loader

::: figaroh.calibration.data_loader
    options:
      show_root_heading: false
