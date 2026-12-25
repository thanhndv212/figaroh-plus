"""Known payloads that differ between calibration postures (#294).

A payload adds its static gravity torque to the robot's, which changes the
joint deflections ``k * tau`` of the compliance model. The table comes from
``measurements.payloads`` and the label of each posture from the CSV column
``payload``. See docs/decisions/calibration-measurement-extensions.md.
"""

from typing import Dict, Optional

import numpy as np
import pinocchio as pin

from ..backends.pinocchio import PinocchioBackend
from ..utils.error_handling import CalibrationError, ConfigurationError

_KEYS = ("mass", "center_of_mass", "frame", "inertia")


class PayloadError(CalibrationError):
    """The payload labels of the measurements do not match the table."""


def _numbers(value, size, where):
    """``size`` finite floats; numbers written as strings (``1e-3``) are read."""
    try:
        if np.ndim(value) != 1 or any(isinstance(v, bool) for v in value):
            raise ValueError
        out = np.array([float(v) for v in value])
        if out.shape != (size,) or not np.isfinite(out).all():
            raise ValueError
    except (TypeError, ValueError):
        raise ConfigurationError(f"{where} must be {size} finite numbers, got {value}")
    return out


def parse_payload_table(table, model, active_joints) -> Optional[Dict[str, dict]]:
    """Validate ``measurements.payloads``; ``None`` when there is no table.

    Args:
        table: ``{label: {mass, center_of_mass, frame, inertia}}``: kg, m in
            ``frame``, a frame of the model, and optionally ``[ixx, ixy, ixz,
            iyy, iyz, izz]`` (checked, but without effect on a static
            deflection). ``{mass: 0}`` alone describes the unloaded robot.
        model (pin.Model): Robot model
        active_joints: Joint ids of the calibration

    Returns:
        ``{label: {"mass", "center_of_mass", "frame"}}``; the last two are
        ``None`` for a zero mass given without them.

    Raises:
        ConfigurationError: naming the payload and the key.
    """
    if table is None:
        return None
    if not isinstance(table, dict) or not table:
        raise ConfigurationError(
            "measurements.payloads must map each payload label to its mass, "
            f"center_of_mass and frame, got {table!r}"
        )
    out = {}
    for key, entry in table.items():
        label, where = str(key), f"measurements.payloads.{key}"
        if label in out:
            raise ConfigurationError(f"{where} is defined twice")
        if not isinstance(entry, dict):
            raise ConfigurationError(f"{where} must be a mapping, got {entry!r}")
        unknown = sorted(str(k) for k in set(entry) - set(_KEYS))
        if unknown:
            raise ConfigurationError(
                f"{where}: unknown keys {unknown}, expected {list(_KEYS)}"
            )
        mass = float(_numbers([entry.get("mass")], 1, f"{where}.mass")[0])
        if mass < 0:
            raise ConfigurationError(f"{where}.mass must not be negative, got {mass}")
        com, frame = entry.get("center_of_mass"), entry.get("frame")
        if mass > 0 and (com is None or frame is None):
            raise ConfigurationError(f"{where} needs center_of_mass and frame")
        if com is not None:
            com = _numbers(com, 3, f"{where}.center_of_mass").tolist()
        if frame is not None:
            if not model.existFrame(str(frame)):
                raise ConfigurationError(f"{where}.frame '{frame}' does not exist")
            joint = model.frames[model.getFrameId(str(frame))].parentJoint
            if not set(model.supports[joint]) & set(active_joints):
                raise ConfigurationError(
                    f"{where}.frame '{frame}' is not carried by any active joint"
                )
        if entry.get("inertia") is not None:
            _numbers(entry["inertia"], 6, f"{where}.inertia")
        out[label] = {"mass": mass, "center_of_mass": com, "frame": frame}
    return out


def posture_payloads(observations, table, path) -> Optional[np.ndarray]:
    """Payload label of each valid posture; ``None`` without a table.

    Raises:
        PayloadError: there is no label, or one that is not in the table. CSV
            rows are counted from 0 after the header, like ``del_list``.
    """
    if not table:
        return None
    if observations.payload is None:
        raise PayloadError(
            f"{path}: measurements.payloads is set but the file has no "
            "'payload' column"
        )
    keep = observations.mask
    labels = observations.payload[keep]
    unknown = [
        f"row {row}: {label!r}"
        for row, label in zip(observations.sample_index[keep], labels)
        if label not in table
    ]
    if unknown:
        more = f" and {len(unknown) - 10} more" if len(unknown) > 10 else ""
        raise PayloadError(
            f"{path}: unknown payload in CSV {', '.join(unknown[:10])}{more} "
            f"(rows counted from 0 after the header); measurements.payloads "
            f"defines {sorted(table)}"
        )
    return labels


def posture_payload_entries(calib_config, backend=None) -> Optional[list]:
    """The payload of each evaluated posture, or ``None`` without a table.

    Raises:
        PayloadError: ``sample_payload`` does not give one label per posture.
        NotImplementedError: ``backend`` is not Pinocchio, the only one whose
            payload torque is implemented and tested.
    """
    table = calib_config.get("payloads")
    if not table or not calib_config.get("non_geom"):
        return None
    if backend is not None and not isinstance(backend, PinocchioBackend):
        raise NotImplementedError(
            "measurements.payloads needs the Pinocchio backend, not "
            f"{type(backend).__name__}"
        )
    n_samples = calib_config["NbSample"]
    labels = calib_config.get("sample_payload")
    if labels is None or len(labels) != n_samples:
        raise PayloadError(
            f"calib_config['payloads'] is set: calib_config['sample_payload'] "
            f"must give the label of each of the {n_samples} postures, got "
            f"{None if labels is None else len(labels)}"
        )
    return [table[label] for label in labels]


def payload_gravity_torque(model, data, q, payload) -> np.ndarray:
    """Generalized gravity ``dU/dq`` of a payload at ``q``, size ``nv``.

    Same sign as ``pin.computeGeneralizedGravity``, to which it is added.
    Gravity is ``model.gravity``, in the model's world frame.
    """
    if payload["mass"] == 0:
        return np.zeros(model.nv)
    frame = model.getFrameId(payload["frame"])
    J = pin.computeFrameJacobian(
        model, data, q, frame, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    )
    # velocity of the centre of mass: v + w x r
    r = data.oMf[frame].rotation @ np.asarray(payload["center_of_mass"])
    J_com = J[:3] - pin.skew(r) @ J[3:]
    return -payload["mass"] * J_com.T @ model.gravity.linear
