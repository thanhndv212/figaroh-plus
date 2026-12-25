"""
URDF exporter for identified/calibrated robot parameters.

Reads a nominal URDF and produces a modified URDF by applying parameter
overlays. Parameter names encode the semantics: ``d_px_joint2`` is additive
(geometric offset), ``m_link1`` is absolute (mass override).

This is used after identification or calibration to materialize results
into a tangible URDF file for downstream use (simulation, visualization,
model-based control).

**Two parameter categories**

Joint-level parameters (auto-applied to the URDF):
    These directly modify the URDF's joint origins, link inertias, and
    dynamics attributes. They come from figaroh's identification or
    calibration solvers and can be applied automatically:

    - Joint placement (in the joint frame): ``d_px_{joint}``,
      ``d_py_{joint}``, ``d_pz_{joint}``, ``d_phix_{joint}``,
      ``d_phiy_{joint}``, ``d_phiz_{joint}``; a joint's six values are
      composed as ``origin * SE3(exp3(d_phi), d_p)``
    - Joint offset / calibration (additive): ``offsetPX_{joint}``,
      ``offsetPY_{joint}``, ``offsetPZ_{joint}``, ``offsetRX_{joint}``,
      ``offsetRY_{joint}``, ``offsetRZ_{joint}``
    - Mass (absolute): ``m_{link}``
    - Standard inertial parameters (absolute, all ten per link):
      ``m_``, ``mx_``, ``my_``, ``mz_``, ``Ixx_``, ``Ixy_``, ``Iyy_``,
      ``Ixz_``, ``Iyz_``, ``Izz_`` + ``{link}``; see
      :func:`_apply_standard_inertial` for the conventions
    - Viscous/static friction (absolute): ``fv_{joint}``, ``fs_{joint}``
    - Armature (absolute): ``Ia_{joint}``
    - Joint elasticity (additive): ``k_PX_{joint}``, ..., ``k_RZ_{joint}``,
      stored as a custom ``<dynamics elasticity>`` attribute that URDF
      parsers ignore: it does not change the reloaded kinematics

    Inertial targets (``m_`` ... ``Izz_``) name a link, or a moving joint
    as identification does (``get_standard_parameters`` keys by Pinocchio
    joint); a joint resolves to its child link.

    Refused (``ValueError``, nothing written): legacy ``off_{joint}``; names
    targeting a joint or link the URDF does not have; a joint carrying both
    ``offset*`` and ``d_*``; a partial inertial set (first moments or tensor
    entries without all ten parameters); a joint target whose child link has
    massive links attached by fixed joints (Pinocchio merges them into the
    joint's body, so the estimate does not belong to one URDF link); a set
    with ``m <= 0``; and, unless ``allow_infeasible=True``, a set that is not
    physically consistent.

Metrology frame parameters (user-defined, not auto-applied):
    These define the transformation between the robot (URDF) and the
    external measurement system (mocap, camera, chessboard, etc.).
    They depend on the **calibration setup**, not on the URDF itself.
    ``export_urdf()`` will **not** auto-apply them; instead it logs a
    reminder and returns them as metadata for the user to configure::

        base_px, base_py, base_pz, base_phix, base_phiy, base_phiz
            Transform from the **metrology frame** (e.g. mocap world,
            Vicon origin) to the robot's ``base_link``.
            Default: identity (no offset from origin).

        pEEx_{frame}, pEEy_{frame}, pEEz_{frame}
        phiEEx_{frame}, phiEEy_{frame}, phiEEz_{frame}
            Transform from the last robot joint (e.g. ``arm_7_joint``,
            ``head_2_link``) to the **measurement frame** mounted on the
            end-effector. What this frame is depends on calibration type:

            - **Mocap calibration**: optical marker cluster frame
              (markers attached to the end-effector).
            - **Eye-hand calibration**: camera optical frame
              (e.g. ``xtion_rgb_optical_frame``) or chessboard frame
              (pattern on the gripper).
            Default: identity (measurement frame coincides with the joint).

    A frame fitted per measurement session has the session at the end of its
    name (``base_px_{session}``, ``pEEx_{frame}_{session}``).

Typical usage::

    from figaroh.tools.urdf_exporter import export_urdf, frame_settings_doc

    # Joint-level params (auto-applied to URDF)
    params = {
        "d_px_joint2": 0.05,
        "m_link1": 2.5,
        "fv_joint1": 0.2,
    }
    modified_path = export_urdf("robot.urdf", params, verbose=True)

    # Metrology frames (user-defined — see frame_settings_doc())
    defaults = frame_settings_doc()
    # → prints descriptions + default values for base and EE frame params
"""

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Union, List

import numpy as np

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


# ── Parameter-name registries ────────────────────────────────────
#
# Two registries:
#   1. _PARAM_REGISTRY     — joint-level params (auto-applied to URDF)
#   2. _METROLOGY_REGISTRY — base/EE frame params (user-defined, see
#      frame_settings_doc() — not auto-applied)
#
# Each entry: (prefix, lookup_style, category, sub_idx)
#   lookup_style:
#     "exact"       — param name IS the prefix (e.g. "base_px")
#     "prefix"      — param starts with f"{prefix}_" — rest is joint/link name
#     "prefix_nosep" — param starts with prefix directly (e.g. "m_" → "m_link1")

_PARAM_REGISTRY: List[tuple] = [
    # ── JOINT PLACEMENT (additive, format: d_px_{joint}) ──
    ("d_px", "prefix", "joint_placement", 0),
    ("d_py", "prefix", "joint_placement", 1),
    ("d_pz", "prefix", "joint_placement", 2),
    ("d_phix", "prefix", "joint_placement", 3),
    ("d_phiy", "prefix", "joint_placement", 4),
    ("d_phiz", "prefix", "joint_placement", 5),
    # ── JOINT OFFSET / CALIBRATION (additive, format: offsetRX_{joint}) ──
    ("offsetPX", "prefix", "joint_offset", 0),
    ("offsetPY", "prefix", "joint_offset", 1),
    ("offsetPZ", "prefix", "joint_offset", 2),
    ("offsetRX", "prefix", "joint_offset", 3),
    ("offsetRY", "prefix", "joint_offset", 4),
    ("offsetRZ", "prefix", "joint_offset", 5),
    # get_joint_offset keeps the shortname when no coordinate axis fits.
    ("offsetRevoluteUnaligned", "prefix", "unaligned_offset", None),
    ("offsetPrismaticUnaligned", "prefix", "unaligned_offset", None),
    # ── ELASTICITY (additive, format: k_PX_{joint}) ──
    ("k_PX", "prefix", "elasticity", 0),
    ("k_PY", "prefix", "elasticity", 1),
    ("k_PZ", "prefix", "elasticity", 2),
    ("k_RX", "prefix", "elasticity", 3),
    ("k_RY", "prefix", "elasticity", 4),
    ("k_RZ", "prefix", "elasticity", 5),
    # ── ABSOLUTE: MASS (format: m_{link}) ──
    ("m_", "prefix_nosep", "mass", None),
    # ── ABSOLUTE: FIRST MOMENTS (format: mx_{link}, my_{link}, mz_{link}) ──
    ("mx_", "prefix_nosep", "first_moment", 0),
    ("my_", "prefix_nosep", "first_moment", 1),
    ("mz_", "prefix_nosep", "first_moment", 2),
    # ── ABSOLUTE: INERTIA TENSOR (format: Ixx_{link}, etc.) ──
    ("Ixx_", "prefix_nosep", "inertia", (0, 0)),
    ("Ixy_", "prefix_nosep", "inertia", (0, 1)),
    ("Ixz_", "prefix_nosep", "inertia", (0, 2)),
    ("Iyy_", "prefix_nosep", "inertia", (1, 1)),
    ("Iyz_", "prefix_nosep", "inertia", (1, 2)),
    ("Izz_", "prefix_nosep", "inertia", (2, 2)),
    # ── ABSOLUTE: DYNAMICS (format: fv_{joint}, fs_{joint}, Ia_{joint}) ──
    ("fv_", "prefix_nosep", "viscous_friction", None),
    ("fs_", "prefix_nosep", "static_friction", None),
    ("Ia_", "prefix_nosep", "armature", None),
    # ── ABSOLUTE: LEGACY JOINT OFFSET (format: off_{joint}) ──
    ("off_", "prefix_nosep", "legacy_offset", None),
]

_METROLOGY_REGISTRY: List[tuple] = [
    # ── BASE FRAME (metrology-frame → robot base) ──
    # Transform from the external measurement origin (mocap world, Vicon,
    # etc.) to the robot's base_link.  NOT intrinsic to the URDF — users
    # must define these based on their calibration setup.
    ("base_px", "exact", "base_frame", 0),
    ("base_py", "exact", "base_frame", 1),
    ("base_pz", "exact", "base_frame", 2),
    ("base_phix", "exact", "base_frame", 3),
    ("base_phiy", "exact", "base_frame", 4),
    ("base_phiz", "exact", "base_frame", 5),
    # ── EE MEASUREMENT FRAME (last joint → sensor/marker/chessboard) ──
    # Transform from the last robot joint (e.g. arm_7_joint, head_2_link)
    # to the measurement frame mounted on the end-effector.
    # For mocap: optical marker frame.  For eye-hand: camera optical frame
    # or chessboard frame.
    ("pEEx", "prefix_nosep", "ee_measurement_frame", 0),
    ("pEEy", "prefix_nosep", "ee_measurement_frame", 1),
    ("pEEz", "prefix_nosep", "ee_measurement_frame", 2),
    ("phiEEx", "prefix_nosep", "ee_measurement_frame", 3),
    ("phiEEy", "prefix_nosep", "ee_measurement_frame", 4),
    ("phiEEz", "prefix_nosep", "ee_measurement_frame", 5),
]

# ── Registry: is_additive flags ─────────────────────────────

_ADDITIVE_PREFIXES = frozenset(
    {
        "d_px",
        "d_py",
        "d_pz",
        "d_phix",
        "d_phiy",
        "d_phiz",
        "offsetPX",
        "offsetPY",
        "offsetPZ",
        "offsetRX",
        "offsetRY",
        "offsetRZ",
        "k_PX",
        "k_PY",
        "k_PZ",
        "k_RX",
        "k_RY",
        "k_RZ",
    }
)


# ── Joint-param lookup maps (auto-apply) ─────────────────────

_EXACT_MAP: dict = {}
_PREFIX_MAP: list = []
_PREFIX_NOSEP_MAP: list = []

for prefix, style, cat, idx in _PARAM_REGISTRY:
    entry = (cat, idx, prefix in _ADDITIVE_PREFIXES)
    if style == "exact":
        _EXACT_MAP[prefix] = entry
    elif style == "prefix":
        _PREFIX_MAP.append((prefix, entry))
    elif style == "prefix_nosep":
        _PREFIX_NOSEP_MAP.append((prefix, entry))


# ── Frame-param lookup maps (user-defined, not auto-applied) ─

_FRAME_PREFIX_MAP: list = []
_FRAME_PREFIX_NOSEP_MAP: list = []
_FRAME_EXACT_MAP: dict = {}

for prefix, style, cat, idx in _METROLOGY_REGISTRY:
    entry = (cat, idx)
    if style == "exact":
        _FRAME_EXACT_MAP[prefix] = entry
    elif style == "prefix":
        _FRAME_PREFIX_MAP.append((prefix, entry))
    elif style == "prefix_nosep":
        _FRAME_PREFIX_NOSEP_MAP.append((prefix, entry))


__all__ = [
    "export_urdf",
    "frame_settings_doc",
]


def _parse_param_name(name: str) -> Optional[tuple]:
    """Parse a joint-level parameter name.

    Returns ``(category, target, sub_idx, is_additive)``, or ``None``
    if the name is unknown (including metrology frame params).
    """
    # 1. Exact
    if name in _EXACT_MAP:
        cat, idx, is_add = _EXACT_MAP[name]
        return (cat, "_base_", idx, is_add)
    # 2. Prefix + separator
    for prefix, (cat, idx, is_add) in _PREFIX_MAP:
        sep = prefix + "_"
        if name.startswith(sep):
            target = name[len(sep) :]
            if target:
                return (cat, target, idx, is_add)
    # 3. Prefix, no separator
    for prefix, (cat, idx, is_add) in _PREFIX_NOSEP_MAP:
        if name.startswith(prefix):
            target = name[len(prefix) :]
            if target:
                return (cat, target, idx, is_add)
    return None


def _parse_frame_param_name(name: str) -> Optional[tuple]:
    """Parse a metrology frame parameter name.

    Returns ``(category, target, sub_idx)``, or ``None`` if the name is
    a joint-level param or unknown.
    """
    # 1. Exact (base_*)
    if name in _FRAME_EXACT_MAP:
        cat, idx = _FRAME_EXACT_MAP[name]
        return (cat, "_base_", idx)
    # one base frame per session: base_*_{session} (#295)
    for base, (cat, idx) in _FRAME_EXACT_MAP.items():
        if name.startswith(base + "_") and len(name) > len(base) + 1:
            return (cat, "_base_", idx)
    # 2. Prefix + separator
    for prefix, (cat, idx) in _FRAME_PREFIX_MAP:
        sep = prefix + "_"
        if name.startswith(sep):
            target = name[len(sep) :]
            if target:
                return (cat, target, idx)
    # 3. Prefix, no separator (pEEx{frame}, phiEEx{frame})
    for prefix, (cat, idx) in _FRAME_PREFIX_NOSEP_MAP:
        if name.startswith(prefix):
            target = name[len(prefix) :]
            if target:
                return (cat, target, idx)
    return None


def is_kinematic_correction(name: str) -> bool:
    """Whether ``name`` is a joint correction that changes the reloaded
    kinematics: a ``full_params`` placement (``d_*``) or a joint offset
    (``offset*``). Frame, elastic and dynamic parameters are not."""
    parsed = _parse_param_name(name)
    return parsed is not None and parsed[0] in ("joint_placement", "joint_offset")


# ── XML helpers ──────────────────────────────────────────────────


def _find_joint(doc: ET.ElementTree, name: str) -> Optional[ET.Element]:
    """Find the robot's <joint> by name.

    Only direct children of <robot>: <transmission> blocks also contain
    <joint name=...> elements, and writing there leaves the model unchanged
    (figaroh-plus#114).
    """
    for joint in doc.findall("joint"):
        if joint.get("name") == name:
            return joint
    return None


def _find_link(doc: ET.ElementTree, name: str) -> Optional[ET.Element]:
    """Find the robot's <link> by name (direct children of <robot>)."""
    for link in doc.findall("link"):
        if link.get("name") == name:
            return link
    return None


def _require_joint(doc: ET.ElementTree, name: str) -> ET.Element:
    """The robot's <joint> ``name``; a correction for a missing joint is an
    error, not a skip, or the exported model silently differs (#62)."""
    joint = _find_joint(doc, name)
    if joint is None:
        raise ValueError(f"Joint '{name}' not found in the URDF")
    return joint


def _require_link(doc: ET.ElementTree, name: str) -> ET.Element:
    """The robot's <link> ``name``; see :func:`_require_joint`."""
    link = _find_link(doc, name)
    if link is None:
        raise ValueError(f"Link '{name}' not found in the URDF")
    return link


def _get_or_create_element(parent: ET.Element, tag: str) -> ET.Element:
    """Get existing child element by tag, or create a new one."""
    child = parent.find(tag)
    if child is None:
        child = ET.SubElement(parent, tag)
    return child


def _get_xyz_array(elem: ET.Element, attr: str = "xyz") -> List[float]:
    """Parse a space-separated triple attribute into a float list."""
    val = elem.get(attr, "0 0 0")
    return [float(v) for v in val.split()]


def _joint_axis(joint: ET.Element) -> Optional[List[float]]:
    """The joint's motion axis as written in the URDF, or ``None``.

    A moving joint without an ``<axis>`` element has the URDF default
    ``1 0 0``; a fixed or floating joint has no axis.
    """
    if joint.get("type") not in ("revolute", "continuous", "prismatic"):
        return None
    axis = joint.find("axis")
    text = axis.get("xyz", "1 0 0") if axis is not None else "1 0 0"
    return [float(v) for v in text.split()]


def _joint_offset_axis_sign(axis, idx: int, *, joint_name: str = "") -> float:
    """Sign with which a ``joint_offset`` value acts on the joint's origin.

    The offset ``d`` is the configuration ``q + d`` about the joint's own axis,
    but ``<origin>`` is written about the fixed frame axes, so a negative
    coordinate axis needs ``-d``.

    Args:
        axis: The joint's axis vector as written, or ``None`` (fixed joint).
        idx: Sub-index of the offset parameter (0-2 along, 3-5 about x/y/z).
        joint_name: Joint to identify in the error for a tilted axis.
    """
    if axis is None:
        return 1.0
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    # Match _determine_axis_motion on the unit axis. Raw URDF axes may
    # have a different length. Eligibility is independent of the requested idx.
    if axis.shape != (3,) or not np.isfinite(norm) or norm == 0.0:
        raise ValueError(f"joint_offset: invalid axis {axis.tolist()} on {joint_name}")
    hits = np.flatnonzero(np.isclose(np.abs(axis / norm), 1.0))
    if len(hits) != 1:
        raise ValueError(
            f"joint_offset: joint {joint_name!r} has axis {axis.tolist()} "
            "which is not a coordinate axis"
        )
    return -1.0 if hits[0] == idx % 3 and axis[idx % 3] < 0 else 1.0


def _set_xyz_array(elem: ET.Element, values: List[float], attr: str = "xyz") -> None:
    """Set a space-separated triple attribute from a float list.

    Uses a clean format: up to 12 significant digits, no trailing zeros.
    """
    elem.set(attr, " ".join(_fmt(v) for v in values))


def _fmt(v: float) -> str:
    """Format a float for URDF output — compact, no scientific notation."""
    if v == 0.0:
        return "0"
    # 12 significant digits: a reloaded model matches the calibrated one to
    # ~1e-12, well below any measurement (6 digits left ~1e-6 rad, #62)
    s = f"{v:.12g}"
    # Ensure we don't get scientific notation
    if "e" in s or "E" in s:
        s = f"{v:.16f}".rstrip("0").rstrip(".")
    return s


# ── Handlers ─────────────────────────────────────────────────────


def _apply_joint_placement(doc: ET.ElementTree, target: str, xyz_rpy) -> None:
    """Apply one joint's ``full_params`` placement error to its origin.

    ``xyz_rpy`` holds ``d_px, d_py, d_pz, d_phix, d_phiy, d_phiz`` for
    ``target``. They act in the joint frame, matching
    :func:`figaroh.calibration.calibration_tools.update_joint_placement`:
    ``origin <- origin * SE3(exp3(d_phi), d_p)``. The six values are applied
    together because the rotation vector does not split into independent
    per-axis rotations.
    """
    joint = _require_joint(doc, target)

    xyz_rpy = np.asarray(xyz_rpy, dtype=float)
    origin = _get_or_create_element(joint, "origin")
    xyz = np.array(_get_xyz_array(origin, "xyz"), dtype=float)
    rot = _rpy_to_matrix(_get_xyz_array(origin, "rpy"))
    xyz = xyz + rot @ xyz_rpy[0:3]
    rot = rot @ _rotvec_to_matrix(xyz_rpy[3:6])
    _set_xyz_array(origin, xyz.tolist(), "xyz")
    _set_xyz_array(origin, _matrix_to_rpy(rot), "rpy")


def _rotvec_to_matrix(rotvec) -> np.ndarray:
    """Rotation vector to rotation matrix (Rodrigues, Pinocchio's ``exp3``)."""
    rotvec = np.asarray(rotvec, dtype=float)
    angle = np.linalg.norm(rotvec)
    if angle < 1e-12:
        return np.eye(3)
    k = rotvec / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _rpy_to_matrix(rpy: List[float]) -> np.ndarray:
    """URDF roll-pitch-yaw to rotation matrix, ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (
        np.cos(r),
        np.sin(r),
        np.cos(p),
        np.sin(p),
        np.cos(y),
        np.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _matrix_to_rpy(rot: np.ndarray) -> List[float]:
    """Rotation matrix to URDF roll-pitch-yaw (inverse of :func:`_rpy_to_matrix`)."""
    pitch = np.arctan2(-rot[2, 0], np.hypot(rot[0, 0], rot[1, 0]))
    if np.isclose(np.cos(pitch), 0.0, atol=1e-12):
        # gimbal lock: only roll - yaw (pitch > 0) or roll + yaw is defined
        yaw = 0.0
        roll = np.arctan2(np.sign(-rot[2, 0]) * rot[0, 1], rot[1, 1])
    else:
        roll = np.arctan2(rot[2, 1], rot[2, 2])
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
    return [float(roll), float(pitch), float(yaw)]


def _apply_joint_offset(
    doc: ET.ElementTree, target: str, idx: int, value: float, is_additive: bool
) -> None:
    """Apply a joint offset (offsetPX_* … offsetRZ_*) to the joint origin.

    The offset acts in the joint's own frame, matching
    :func:`figaroh.calibration.calibration_tools.apply_joint_offset`:
    ``origin <- origin * offset``. ``idx`` 0-2 translates along the joint
    frame's x/y/z (prismatic offset), 3-5 rotates about its x/y/z (revolute
    offset), so the reloaded model at ``q`` equals the nominal model at
    ``q + value``. The offset is written into ``<origin>`` because URDF
    parsers (Pinocchio, robot_state_publisher) ignore ``<calibration>``.
    Joint offsets are always additive.
    """
    joint = _require_joint(doc, target)
    sign = _joint_offset_axis_sign(_joint_axis(joint), idx, joint_name=target)
    value = value * sign

    origin = _get_or_create_element(joint, "origin")
    xyz = np.array(_get_xyz_array(origin, "xyz"), dtype=float)
    rot = _rpy_to_matrix(_get_xyz_array(origin, "rpy"))
    if idx < 3:
        xyz = xyz + rot[:, idx] * value
    else:
        delta = [0.0, 0.0, 0.0]
        delta[idx - 3] = value
        rot = rot @ _rpy_to_matrix(delta)
    _set_xyz_array(origin, xyz.tolist(), "xyz")
    _set_xyz_array(origin, _matrix_to_rpy(rot), "rpy")


def _apply_mass(
    doc: ET.ElementTree, target: str, _idx, value: float, _is_additive: bool = False
) -> None:
    """Replace link mass (m_* — always absolute)."""
    link = _require_link(doc, target)
    inertial = _get_or_create_element(link, "inertial")
    mass = _get_or_create_element(inertial, "mass")
    mass.set("value", _fmt(value))


def _apply_viscous_friction(
    doc: ET.ElementTree, target: str, _idx, value: float, _is_additive: bool = False
) -> None:
    """Replace joint dynamics damping (fv_* — always absolute)."""
    joint = _require_joint(doc, target)
    dyn = _get_or_create_element(joint, "dynamics")
    dyn.set("damping", _fmt(value))


def _apply_static_friction(
    doc: ET.ElementTree, target: str, _idx, value: float, _is_additive: bool = False
) -> None:
    """Replace joint dynamics friction (fs_* — always absolute)."""
    joint = _require_joint(doc, target)
    dyn = _get_or_create_element(joint, "dynamics")
    dyn.set("friction", _fmt(value))


def _apply_armature(
    doc: ET.ElementTree, target: str, _idx, value: float, _is_additive: bool = False
) -> None:
    """Replace joint armature inertia (Ia_* — always absolute)."""
    joint = _require_joint(doc, target)
    dyn = _get_or_create_element(joint, "dynamics")
    dyn.set("armature", _fmt(value))


def _apply_elasticity(
    doc: ET.ElementTree, target: str, idx: int, value: float, is_additive: bool
) -> None:
    """Apply joint stiffness (k_* — additive).

    URDF doesn't have a native elasticity element — we store it as
    a custom ``<dynamics elasticity="..."/>`` attribute.
    """
    joint = _require_joint(doc, target)
    dyn = _get_or_create_element(joint, "dynamics")
    # We use a single elasticity value; for multi-DOF joints more
    # sophisticated handling would be needed.
    current = dyn.get("elasticity")
    if current is not None:
        new_val = float(current) + value if is_additive else value
    else:
        new_val = value
    dyn.set("elasticity", _fmt(new_val))


# Pinocchio ``toDynamicParameters()`` order, the order of identification's
# standard parameters
_INERTIAL_KEYS = ("m", "mx", "my", "mz", "Ixx", "Ixy", "Iyy", "Ixz", "Iyz", "Izz")
_INERTIAL_CATEGORIES = frozenset({"mass", "first_moment", "inertia"})


def _inertial_key(name: str, target: str) -> str:
    """``"mx"`` for ``"mx_link1"`` with target ``"link1"``."""
    return name[: -len(target) - 1]


def _has_mass(link: ET.Element) -> bool:
    mass = link.find("inertial/mass")
    return mass is not None and float(mass.get("value", "0")) != 0.0


def _resolve_inertial_target(doc: ET.ElementTree, target: str):
    """``(link, merged)``: the link written and the fixed-attached massive
    links Pinocchio merges into the same body (empty for a link name)."""
    link = _find_link(doc, target)
    joint = _find_joint(doc, target)
    if link is not None:
        if joint is not None and joint.find("child").get("link") != target:
            raise ValueError(
                f"Inertial target '{target}' names both a link and a joint "
                f"with another child link; rename one"
            )
        return target, []
    if joint is None:
        raise ValueError(f"Link or joint '{target}' not found in the URDF")
    if joint.get("type") == "fixed":
        raise ValueError(
            f"Inertial target '{target}' is a fixed joint, not a Pinocchio "
            f"joint body; name the link instead"
        )
    child = joint.find("child").get("link")

    children: dict = {}
    for j in doc.findall("joint"):
        if j.get("type") == "fixed":
            children.setdefault(j.find("parent").get("link"), []).append(
                j.find("child").get("link")
            )
    merged, stack = [], list(children.get(child, []))
    while stack:
        name = stack.pop()
        if _has_mass(_require_link(doc, name)):
            merged.append(name)
        stack.extend(children.get(name, []))
    return child, sorted(merged)


def _child_p10(doc: ET.ElementTree, link_name: str) -> np.ndarray:
    """A URDF link's own inertial as ten standard parameters in its frame.

    Inverse of :func:`_apply_standard_inertial`: mass, ``m*c`` and the
    inertia about the link-frame origin, in link-frame axes.
    """
    inertial = _require_link(doc, link_name).find("inertial")
    if inertial is None or inertial.find("mass") is None:
        return np.zeros(10)
    m = float(inertial.find("mass").get("value", "0"))
    origin = inertial.find("origin")
    c = (
        np.asarray(_get_xyz_array(origin, "xyz"), dtype=float)
        if origin is not None
        else np.zeros(3)
    )
    rot = (
        np.asarray(_rpy_to_matrix(_get_xyz_array(origin, "rpy")), dtype=float)
        if origin is not None
        else np.eye(3)
    )
    tensor = inertial.find("inertia")
    g = (lambda k: float(tensor.get(k, "0"))) if tensor is not None else (lambda k: 0.0)
    I_urdf = np.array(
        [
            [g("ixx"), g("ixy"), g("ixz")],
            [g("ixy"), g("iyy"), g("iyz")],
            [g("ixz"), g("iyz"), g("izz")],
        ]
    )
    I_O = rot @ I_urdf @ rot.T + m * (c @ c * np.eye(3) - np.outer(c, c))
    return np.array(
        [m, *(m * c), I_O[0, 0], I_O[0, 1], I_O[1, 1], I_O[0, 2], I_O[1, 2], I_O[2, 2]]
    )


def _subtract_fixed(
    doc: ET.ElementTree, nominal_model, target: str, child: str, p10_est
) -> np.ndarray:
    """The child link's parameters when the body also holds fixed links.

    The identified ``p10_est`` is that of Pinocchio's whole body of joint
    ``target``. Fixed-attached links keep their CAD values, so the child
    link receives ``p10_est - (p10_body_nominal - p10_child_nominal)``, all
    in the joint frame.
    """
    jid = nominal_model.getJointId(target)
    body_nominal = np.asarray(nominal_model.inertias[jid].toDynamicParameters())
    return np.asarray(p10_est, dtype=float) - (body_nominal - _child_p10(doc, child))


def _apply_standard_inertial(
    doc: ET.ElementTree,
    link_name: str,
    p10,
    allow_infeasible: bool = False,
    psd_eig_tol: float = -1e-10,
) -> None:
    """Write one link's ten standard inertial parameters into ``<inertial>``.

    ``p10`` follows Pinocchio ``toDynamicParameters()``:
    ``[m, mx, my, mz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz]``, the first moments
    ``m*c`` and the inertia ``I_O`` about the link-frame origin, in link-frame
    axes. URDF stores the mass, the centre of mass ``c = h/m`` as
    ``<origin xyz>``, and the inertia about ``c`` (parallel axis,
    ``I_C = I_O - m (|c|^2 E - c c^T)``) in the axes of ``<origin rpy>``.
    An existing ``rpy`` is kept and the tensor rotated into it,
    ``R^T I_C R``, so the reloaded model is the same either way.

    Raises ``ValueError`` for ``m <= 0`` (no centre of mass) and, unless
    ``allow_infeasible``, for a set whose pseudo-inertia is not positive
    semidefinite (smallest pseudo-inertia eigenvalue below ``psd_eig_tol``).
    The verdict is logged per link either way.
    """
    from figaroh.identification.physical_consistency import check_p10_feasibility

    p10 = np.asarray(p10, dtype=float)
    m = p10[0]
    if not m > 0.0:
        raise ValueError(
            f"Link '{link_name}': mass {m} is not positive, so its inertial "
            f"parameters have no centre of mass"
        )
    verdict = check_p10_feasibility(p10, psd_eig_tol=psd_eig_tol)
    if verdict.status != "feasible":
        message = (
            f"Link '{link_name}': inertial parameters are not physically "
            f"consistent (min pseudo-inertia eigenvalue {verdict.min_eig:.3g}); "
            f"project them (physical_consistency.project_link) first"
        )
        if not allow_infeasible:
            raise ValueError(message + " or pass allow_infeasible=True")
        logger.warning("%s; exported anyway (allow_infeasible=True)", message)
    else:
        logger.info(
            "Link '%s': inertial parameters physically consistent "
            "(min pseudo-inertia eigenvalue %.3g)",
            link_name,
            verdict.min_eig,
        )

    c = p10[1:4] / m
    Ixx, Ixy, Iyy, Ixz, Iyz, Izz = p10[4:10]
    I_O = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])
    I_C = I_O - m * (c @ c * np.eye(3) - np.outer(c, c))

    link = _require_link(doc, link_name)
    inertial = _get_or_create_element(link, "inertial")
    origin = _get_or_create_element(inertial, "origin")
    rot = _rpy_to_matrix(_get_xyz_array(origin, "rpy"))
    I_urdf = rot.T @ I_C @ rot
    _set_xyz_array(origin, c.tolist(), "xyz")
    if origin.get("rpy") is None:
        origin.set("rpy", "0 0 0")
    _get_or_create_element(inertial, "mass").set("value", _fmt(m))
    tensor = _get_or_create_element(inertial, "inertia")
    for attr, (i, j) in (
        ("ixx", (0, 0)),
        ("ixy", (0, 1)),
        ("ixz", (0, 2)),
        ("iyy", (1, 1)),
        ("iyz", (1, 2)),
        ("izz", (2, 2)),
    ):
        tensor.set(attr, _fmt(I_urdf[i, j]))


def _apply_inertials(
    doc: ET.ElementTree,
    inertials: dict,
    allow_infeasible: bool,
    merged_bodies: str = "refuse",
    nominal_urdf_path=None,
    psd_eig_tol: float = -1e-10,
) -> None:
    """Apply inertial parameters collected per target (``{target: {key: v}}``).

    A lone ``m`` replaces the mass and keeps the URDF centre of mass and
    tensor; anything else needs all ten parameters, so identified and CAD
    values are never mixed within one link.
    """
    by_link: dict = {}
    subtract: dict = {}  # child link -> (joint target, fixed-attached links)
    for target, values in inertials.items():
        link_name, fixed = _resolve_inertial_target(doc, target)
        if fixed:
            if merged_bodies != "subtract_fixed":
                raise ValueError(
                    f"Inertial parameters of joint '{target}' cover link "
                    f"'{link_name}' and the fixed-attached links {fixed}; "
                    f"they cannot be written into one URDF link "
                    f"(merged_bodies='subtract_fixed' removes the fixed "
                    f"links' nominal share)"
                )
            subtract[link_name] = (target, fixed)
        merged = by_link.setdefault(link_name, {})
        for key, value in values.items():
            if key in merged:
                raise ValueError(
                    f"Link '{link_name}' receives '{key}' from several targets"
                )
            merged[key] = value

    nominal_model = None
    for link_name, values in by_link.items():
        if set(values) == {"m"}:
            if link_name in subtract:
                raise ValueError(
                    f"Joint '{subtract[link_name][0]}': a lone mass cannot be "
                    f"split between the child and its fixed-attached links; "
                    f"give all ten standard parameters"
                )
            _apply_mass(doc, link_name, None, values["m"])
            continue
        missing = [k for k in _INERTIAL_KEYS if k not in values]
        if missing:
            raise ValueError(
                f"Link '{link_name}': partial inertial set, missing "
                f"{[f'{k}_*' for k in missing]}; give all ten standard "
                f"parameters or only m_*"
            )
        p10 = [values[k] for k in _INERTIAL_KEYS]
        if link_name in subtract:
            target, fixed = subtract[link_name]
            import pinocchio as pin

            if nominal_model is None:
                nominal_model = pin.buildModelFromUrdf(str(nominal_urdf_path))
            p10 = _subtract_fixed(doc, nominal_model, target, link_name, p10)
            logger.info(
                "Joint '%s': fixed-attached links %s keep their CAD values; "
                "link '%s' receives the remainder",
                target,
                fixed,
                link_name,
            )
        _apply_standard_inertial(doc, link_name, p10, allow_infeasible, psd_eig_tol)


# Map category to handler
# joint_placement is collected per joint and applied by _apply_joint_placement;
# mass, first_moment and inertia are collected per link and applied by
# _apply_inertials
_HANDLERS = {
    "joint_offset": _apply_joint_offset,
    "viscous_friction": _apply_viscous_friction,
    "static_friction": _apply_static_friction,
    "armature": _apply_armature,
    "elasticity": _apply_elasticity,
}

# Recognised but not written: refusing them keeps the URDF from silently
# differing from the estimate (#62)
_UNSUPPORTED = {
    "unaligned_offset": "offsets whose joint axis is not a coordinate axis",
    "legacy_offset": "legacy joint offsets (off_*); use offsetR*_/offsetP*_",
}


_FRAME_PARAM_DESCRIPTIONS = {
    "base_frame": "Base frame: transform from metrology origin (e.g. mocap world, "
    "Vicon origin) to robot ``base_link``.",
    "ee_measurement_frame": "EE measurement frame: transform from the last robot "
    "joint (e.g. ``arm_7_joint``, ``head_2_link``) to the "
    "measurement device frame (marker cluster, camera "
    "optical frame, or chessboard frame).",
}


def frame_settings_doc(
    *, calibration_type: Optional[str] = None, verbose: bool = True
) -> dict:
    """Return default metrology-frame parameter values with explanations.

    These parameters define the transformation between the robot and the
    external measurement system.  They are **not** intrinsic to the URDF
    and must be configured by the user for each calibration setup.

    Args:
        calibration_type: Optional hint for context-specific defaults.
            ``"mocap"``, ``"eye_hand"``, or ``None`` (generic).
        verbose: If True (default), prints descriptions to stderr.

    Returns:
        dict with default values for all base-frame and EE-frame params::

            {
                "base_px": 0.0, ...
                "pEEx_arm_7_link": 0.0, ...
            }
    """
    defaults: dict = {}

    # Base frame defaults — identity (metrology origin = robot base)
    for name, _, _, _ in _METROLOGY_REGISTRY:
        if name.startswith("base_"):
            defaults[name] = 0.0

    # EE frame defaults — identity (sensor/marker frame = last joint)
    if verbose:
        if calibration_type == "mocap":
            target = "arm_7_link"
            note = (
                "Mocap calibration: EE measurement frame is the optical marker "
                "cluster attached to the end-effector (e.g. arm_7_link)."
            )
        elif calibration_type == "eye_hand":
            target = "head_2_link"
            note = (
                "Eye-hand calibration: EE measurement frame is the camera "
                "optical frame (relative to head_2_link) or the chessboard "
                "attached to the gripper."
            )
        else:
            target = "<frame_name>"
            note = (
                "EE measurement frame: typically a marker cluster, camera "
                "optical frame, or chessboard attached to the end-effector.  "
                "Replace ``<frame_name>`` with the actual robot joint/link name."
            )
        logger.info(
            "Metrology frame defaults (see frame_settings_doc()):\n"
            "  Base frame : metrology origin → robot base_link\n"
            "              default = identity (no offset)\n"
            "  EE frame   : last joint → measurement frame\n"
            "              default = identity\n"
            "  %s\n"
            "  To customize, pass e.g. pEEx_%s = <value> to export_urdf() "
            "and configure your\n"
            "  controller or calibration pipeline accordingly.",
            note,
            target,
        )

    return defaults


# ── Public API ───────────────────────────────────────────────────


def export_urdf(
    nominal_urdf_path: Union[str, Path],
    params: dict,
    *,
    output_path: Optional[Union[str, Path]] = None,
    verbose: bool = False,
    allow_infeasible: bool = False,
    merged_bodies: str = "refuse",
    psd_eig_tol: float = -1e-10,
) -> str:
    """Apply identified/calibrated **joint-level** parameters to a nominal URDF.

    This function **auto-applies** parameters that modify the URDF directly
    (joint placements, mass, inertias, friction, etc. — see module docstring).
    It does **not** apply metrology frame parameters (``base_*``, ``pEE*``,
    ``phiEE*``); those depend on the calibration setup and must be
    configured by the user — see :func:`frame_settings_doc`.

    Args:
        nominal_urdf_path: Path to the nominal (reference) URDF file.
        params: Dictionary of ``{parameter_name: value}`` pairs.
            **Joint-level params** are applied automatically.
            **Metrology frame params** (``base_*``, ``pEE*``, ``phiEE*``)
            are logged and collected for the caller but **not** auto-applied
            to the URDF — see :func:`frame_settings_doc`.
        output_path: Path for the modified URDF. If ``None`` (default),
            writes to ``<stem>_modified.urdf`` beside the nominal URDF.
        verbose: If True, log which params were applied.
        allow_infeasible: Write a complete inertial set whose pseudo-inertia
            is not positive semidefinite, with a warning, instead of raising.
        merged_bodies: What to do when an inertial set names a joint whose
            Pinocchio body also holds massive links attached by fixed joints.
            ``"refuse"`` (default) raises. ``"subtract_fixed"`` writes the
            child link ``p10_est - p10_fixed_nominal`` (the fixed links'
            nominal share, from the nominal model, removed; they keep their
            CAD values) and refuses a remainder that is not physical.
        psd_eig_tol: Smallest pseudo-inertia eigenvalue still accepted as
            feasible. Pass the tolerance the estimate was accepted with, so
            an estimate accepted upstream is not refused here.

    Returns:
        Absolute path to the modified URDF file (joint params applied).  Use
        :func:`frame_settings_doc` to configure metrology frame params
        separately.

    Raises:
        FileNotFoundError: If *nominal_urdf_path* does not exist.
        ValueError: If a parameter name is unknown, names a joint or link
            the URDF does not have, belongs to a category the exporter does
            not write (legacy ``off_*``), an offset targets a non-coordinate
            axis, a joint carries both ``offset*``
            and ``d_*`` corrections, or an inertial set is partial, targets
            a merged Pinocchio body, has ``m <= 0`` or (unless
            *allow_infeasible*) is physically inconsistent. Nothing is
            written then.
    """
    if merged_bodies not in ("refuse", "subtract_fixed"):
        raise ValueError(
            f"merged_bodies must be 'refuse' or 'subtract_fixed', "
            f"not {merged_bodies!r}"
        )
    nominal_path = Path(nominal_urdf_path)
    if not nominal_path.exists():
        raise FileNotFoundError(f"URDF not found: {nominal_path}")

    # Determine output path
    if output_path is None:
        output_path = nominal_path.with_stem(nominal_path.stem + "_modified")
    output_path = Path(output_path)

    # Parse URDF
    tree = ET.parse(str(nominal_path))
    doc = tree.getroot()

    # Separate joint params (auto-apply) from frame params (user-defined)
    frame_params: dict = {}
    placements: dict = {}
    inertials: dict = {}
    offsets: set = set()

    for name, value in params.items():
        parsed = _parse_param_name(name)
        if parsed is not None:
            category, target, idx, is_additive = parsed
            if category == "joint_placement":
                placements.setdefault(target, np.zeros(6))[idx] += value
                if verbose:
                    logger.info("%s → joint_placement.%s (%.4f)", name, target, value)
                continue
            if category in _INERTIAL_CATEGORIES:
                inertials.setdefault(target, {})[_inertial_key(name, target)] = value
                if verbose:
                    logger.info("%s → inertial.%s (%.4f)", name, target, value)
                continue
            handler = _HANDLERS.get(category)
            if handler is None:
                raise ValueError(
                    f"Parameter '{name}': the exporter does not write "
                    f"{_UNSUPPORTED.get(category, category)}"
                )
            if category == "joint_offset":
                offsets.add(target)
            if verbose:
                action = "additive" if is_additive else "absolute"
                logger.info(
                    "%s → %s.%s %s (%.4f)", name, category, target, action, value
                )
            handler(doc, target, idx, value, is_additive)
            continue

        # Check if it's a metrology frame param (base_*, pEE*, phiEE*)
        frame_parsed = _parse_frame_param_name(name)
        if frame_parsed is not None:
            cat, f_target, idx = frame_parsed
            frame_params[name] = value
            desc = _FRAME_PARAM_DESCRIPTIONS.get(cat, cat)
            logger.info(
                "Metrology frame param '%s' = %.4f — not auto-applied to URDF.  "
                "This defines: %s  See frame_settings_doc() for defaults and "
                "explanations.",
                name,
                value,
                desc,
            )
            continue

        raise ValueError(
            f"Unknown parameter '{name}'. "
            f"Recognized joint-level categories: joint placement (d_px_*), "
            f"joint offset (offsetRX_*), mass (m_*), friction (fv_*, fs_*), "
            f"armature (Ia_*), elasticity (k_*), inertial (mx_*, Ixx_*).  "
            f"Metrology frame params: base_*, pEE*, phiEE*."
        )

    both = sorted(offsets & set(placements))
    if both:
        # the fit never produces both; their order would be a guess
        raise ValueError(
            f"Joint(s) {both} carry both offset* and d_* corrections; "
            f"use one calibration level per joint"
        )
    for target, xyz_rpy in placements.items():
        _apply_joint_placement(doc, target, xyz_rpy)
    _apply_inertials(
        doc, inertials, allow_infeasible, merged_bodies, nominal_path, psd_eig_tol
    )

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(output_path), xml_declaration=True, encoding="utf-8")

    if frame_params and verbose:
        logger.info(
            "The following metrology frame parameters were **not** applied "
            "to the URDF:\n  %s\nUse frame_settings_doc() to review defaults.",
            "  ".join(f"{k}={v}" for k, v in frame_params.items()),
        )

    return str(output_path.resolve())
