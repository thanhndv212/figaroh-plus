# Copyright [2021-2026] Thanh Nguyen
# Copyright [2022-2024] [CNRS, Toward SAS]

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Calibration tools and algorithms for robot kinematic calibration.

This module contains the implementation of calibration algorithms including:
- Forward kinematics update functions
- Levenberg-Marquardt optimization
- Base regressor calculation
- Data loading and processing utilities
"""

import logging
import numpy as np
import pinocchio as pin

from ..tools.regressor import eliminate_non_dynaffect
from ..tools.rng import resolve_rng
from ..tools.qrdecomposition import (
    QRDecomposer,
    build_baseRegressor,
    ordered_column_basis,
)

# Import configuration functions and constants from config module
from .closed_loops import require_open_chain
from .payload import payload_gravity_torque, posture_payload_entries
from .sessions import frame_labels, posture_sessions, session_groups, session_name
from .config import (
    unified_to_legacy_config,
    get_sup_joints,
)

# Import parameter management functions and constants from parameter module
from .parameter import (
    get_joint_offset,
    get_fullparam_offset,
    add_base_name,
    add_pee_name,
    add_eemarker_frame,
    base_frame_names,
    FULL_PARAMTPL,
    JOINT_OFFSETTPL,
    ELAS_TPL,
    EE_TPL,
    BASE_TPL,
)

# Import data loading functions from data_loader module
from .data_loader import (
    read_config_data,
    load_data,
    get_idxq_from_jname,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Constants for calibration
TOL_QR = 1e-8
# Re-export for backward compatibility
__all__ = [
    "unified_to_legacy_config",
    "get_sup_joints",
    "get_joint_offset",
    "get_fullparam_offset",
    "add_base_name",
    "add_pee_name",
    "add_eemarker_frame",
    "read_config_data",
    "load_data",
    "get_idxq_from_jname",
    "cartesian_to_SE3",
    "xyzquat_to_SE3",
    "get_rel_transform",
    "get_rel_kinreg",
    "get_rel_jac",
    "initialize_variables",
    "calc_updated_fkm",
    "update_joint_placement",
    "apply_joint_offset",
    "random_joint_configuration",
    "estimate_frames_closed_form",
    "measurement_jacobian",
    "select_identifiable_parameters",
    "drop_calibration_parameters",
    "calculate_kinematics_model",
    "calculate_identifiable_kinematics_model",
    "calculate_base_kinematics_regressor",
]


# COMMON TOOLS


def cartesian_to_SE3(X):
    """Convert cartesian coordinates to SE3 transformation.

    Args:
        X (ndarray): (6,) array with [x,y,z,rx,ry,rz] coordinates

    Returns:
        pin.SE3: SE3 transformation with:
            - translation from X[0:3]
            - rotation matrix from RPY angles X[3:6]
    """
    X = np.array(X)
    X = X.flatten("C")
    translation = X[0:3]
    rot_matrix = pin.rpy.rpyToMatrix(X[3:6])
    placement = pin.SE3(rot_matrix, translation)
    return placement


def xyzquat_to_SE3(xyzquat):
    """Convert XYZ position and quaternion orientation to SE3 transformation.

    Takes a 7D vector containing XYZ position and WXYZ quaternion and creates
    an SE3 transformation matrix.

    Args:
        xyzquat (ndarray): (7,) array containing:
            - xyzquat[0:3]: XYZ position coordinates
            - xyzquat[3:7]: WXYZ quaternion orientation

    Returns:
        pin.SE3: Rigid body transformation with:
            - Translation from XYZ position
            - Rotation matrix from normalized quaternion

    Example:
        >>> pos_quat = np.array([0.1, 0.2, 0.3, 1.0, 0, 0, 0])
        >>> transform = xyzquat_to_SE3(pos_quat)
    """
    xyzquat = np.array(xyzquat)
    xyzquat = xyzquat.flatten("C")
    translation = xyzquat[0:3]
    rot_matrix = pin.Quaternion(xyzquat[3:7]).normalize().toRotationMatrix()
    placement = pin.SE3(rot_matrix, translation)
    return placement


def get_rel_transform(model, data, start_frame, end_frame):
    """Get relative transformation between two frames.

    Calculates the transform from start_frame to end_frame in the kinematic chain.
    Assumes forward kinematics has been updated.

    Args:
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        start_frame (str): Starting frame name
        end_frame (str): Target frame name

    Returns:
        pin.SE3: Relative transformation sMt from start to target frame

    Raises:
        ValueError: If frame names don't exist in model
    """
    frames = [f.name for f in model.frames]
    for frame in (start_frame, end_frame):
        if frame not in frames:
            raise ValueError("{} does not exist.".format(frame))
    start_frameId = model.getFrameId(start_frame)
    oMsf = data.oMf[start_frameId]
    end_frameId = model.getFrameId(end_frame)
    oMef = data.oMf[end_frameId]
    sMef = oMsf.actInv(oMef)
    return sMef


def get_rel_kinreg(model, data, start_frame, end_frame, q, backend=None):
    """Calculate relative kinematic regressor between frames.

    Computes frame Jacobian-based regressor matrix mapping small joint displacements
    to spatial velocities.

    Args:
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        start_frame (str): Starting frame name
        end_frame (str): Target frame name
        q (ndarray): Joint configuration vector
        backend (DynamicsBackend, optional): Accepted for a uniform signature
            and without effect: the regressor is built from the placements
            of ``model`` (#313).

    Returns:
        ndarray: (6, 6n) regressor matrix for n joints
    """
    sup_joints = get_sup_joints(model, start_frame, end_frame)
    pin.framesForwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    kinreg = np.zeros((6, 6 * (model.njoints - 1)))
    frame = model.frames[model.getFrameId(end_frame)]
    oMf = data.oMi[frame.parentJoint] * frame.placement
    for p in sup_joints:
        oMp = data.oMi[model.parents[p]] * model.jointPlacements[p]
        fMp = oMf.actInv(oMp)
        fXp = fMp.toActionMatrix()
        kinreg[:, 6 * (p - 1) : 6 * p] = fXp
    return kinreg


def get_rel_jac(model, data, start_frame, end_frame, q, backend=None):
    """Calculate relative Jacobian matrix between two frames.

    Computes the difference between Jacobians of end_frame and start_frame,
    giving the differential mapping from joint velocities to relative spatial velocity.

    Args:
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        start_frame (str): Starting frame name
        end_frame (str): Target frame name
        q (ndarray): Joint configuration vector
        backend (DynamicsBackend, optional): If provided, computes the
            Jacobians; it must know both frames.

    Returns:
        ndarray: (6, n) relative Jacobian matrix where:
            - Rows represent [dx,dy,dz,wx,wy,wz] spatial velocities
            - Columns represent joint velocities
            - n is number of joints

    Note:
        Updates forward kinematics before computing Jacobians
    """
    if backend is not None:
        # compute_jacobian updates FK internally
        J_start = backend.compute_jacobian(q, start_frame)
        J_end = backend.compute_jacobian(q, end_frame)
    else:
        start_frameId = model.getFrameId(start_frame)
        end_frameId = model.getFrameId(end_frame)

        # update frameForwardKinematics and updateFramePlacements
        pin.framesForwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)

        # relative Jacobian
        J_start = pin.computeFrameJacobian(model, data, q, start_frameId, pin.LOCAL)
        J_end = pin.computeFrameJacobian(model, data, q, end_frameId, pin.LOCAL)
    J_rel = J_end - J_start
    return J_rel


# LEVENBERG-MARQUARDT TOOLS


def initialize_variables(calib_config, mode=0, seed=0, rng=None):
    """Initialize variables for Levenberg-Marquardt optimization.

    Creates initial parameter vector either as zeros or random values within bounds.

    Args:
        calib_config (dict): Parameter dictionary containing:
            - param_name: List of parameter names to initialize
        mode (int, optional): Initialization mode:
            - 0: Zero initialization
            - 1: Random uniform initialization. Defaults to 0.
        seed (float, optional): Half-width of the range [-seed, seed] for
            random init (not a random seed). Defaults to 0.
        rng (optional): Random source for ``mode=1``: ``None`` (NumPy's
            global state, as before), a seed or an ``np.random.Generator``;
            see :mod:`figaroh.tools.rng`.

    Returns:
        tuple:
            - var (ndarray): Initial parameter vector
            - nvar (int): Number of parameters

    Example:
        >>> var, n = initialize_variables(params, mode=1, seed=0.1)
        >>> print(var.shape)
        (42,)
    """
    # initialize all variables at zeros
    nvar = len(calib_config["param_name"])
    if mode == 0:
        var = np.zeros(nvar)
    elif mode == 1:
        var = resolve_rng(rng).uniform(-seed, seed, nvar)
    return var, nvar


def calc_updated_fkm(model, data, var, q, calib_config, verbose=0, backend=None):
    """Update forward kinematics with world frame transformations.

    Single, unified FK-update function for calibration: composes the full
    chain of transformations::

        wMf = wMo * oMee * eeMf

    where:
        - ``wMo``: world (measurement) frame to the kinematic chain's start
          frame. Estimated directly when ``BASE_TPL`` params are present in
          ``param_name`` (unknown base frame, e.g. ``known_baseframe=False``),
          estimated via a known camera/ref-frame anchor when
          ``calib_config["base_to_ref_frame"]``/``"ref_frame"`` are set (e.g.
          eye-hand calibration), or identity otherwise. The anchor chain
          from ``start_frame`` to ``base_to_ref_frame`` is evaluated at each
          sample, so it may move (e.g. a head camera).
        - ``oMee``: start frame to end frame, through the updated kinematic
          chain (``full_params``/``joint_offset`` geometric error
          parameters), optionally including joint elasticity when
          ``calib_config["non_geom"]`` is set — a per-joint compliance
          parameter (``ELAS_TPL``) that adds a gravity-torque-proportional
          deflection about that joint's own motion axis, then reverts it,
          on every sample.
        - ``eeMf``: end frame to the measured marker frame (``EE_TPL``
          params), or identity if not estimated. With several markers
          (``NbMarkers`` > 1, e.g. the points of one rigid body), each
          marker ``k`` has its own ``eeMf_k`` (``pEEx_k`` ... ``phiEEz_k``)
          on the same tool frame, and its rows follow marker ``k - 1``'s
          (figaroh-plus#119).

    With ``calib_config["sessions"]`` (#295), ``wMo`` and/or ``eeMf`` are
    those of the sample's session, whose parameters are named
    ``base_px_<session>`` ... and ``pEEx_<marker>_<session>`` ...

    Args:
        model (pin.Model): Robot model to update
        data (pin.Data): Robot data
        var (ndarray): Parameter vector matching calib_config["param_name"]
        q (ndarray): Joint configurations matrix (n_samples, n_joints)
        calib_config (dict): Calibration parameters containing:
            - calib_model: "full_params" or "joint_offset"
            - start_frame, end_frame: Frame names
            - base_to_ref_frame, ref_frame: Optional camera-style known
              chain anchor (eye-hand calibration); None to disable
            - non_geom: Whether to apply joint elasticity
            - actJoint_idx: Active joint indices
            - measurability: Active DOFs
            - NbMarkers: Number of markers on the tool frame
            - payloads, sample_payload: Optional payload table and the label
              of each sample; their gravity torque is added to the robot's
              (joint elasticity only, #294)
            - sessions, session_labels, sample_session: Optional frames per
              session, the sessions with parameters, and the session of each
              sample (#295)
        verbose (int, optional): Print update info. Defaults to 0.
        backend (DynamicsBackend, optional): Accepted for a uniform signature
            and without effect: the calibration parameters are applied to
            ``model``, which a backend does not see, so poses and gravity
            torques are computed from ``model`` (#313).

    Returns:
        ndarray: Flattened marker measurements in world frame, ordered
        marker, then measured component, then sample (as ``load_data``)

    Notes:
        - Requires base or end-effector parameters in param_name to
          estimate wMo / eeMf; otherwise they default to identity.
        - Validates all parameters in param_name are consumed exactly once.
    """
    require_open_chain(calib_config, "calc_updated_fkm()")

    # name reference of calibration parameters
    if calib_config["calib_model"] == "full_params":
        axis_tpl = FULL_PARAMTPL

    elif calib_config["calib_model"] == "joint_offset":
        axis_tpl = JOINT_OFFSETTPL

    # order of joint in variables are arranged as in calib_config['actJoint_idx']
    if len(var) != len(calib_config["param_name"]):
        raise ValueError(
            "Length of variables != length of params "
            f"({len(var)} != {len(calib_config['param_name'])})"
        )
    param_dict = dict(zip(calib_config["param_name"], var))
    # payload of each sample (#294); checked before the model is modified
    payloads = posture_payload_entries(calib_config)
    # session of each sample (#295); None when the frames are shared
    sessions = posture_sessions(calib_config, calib_config["NbSample"])

    # store parameter updated to the model
    updated_params = []

    def frame_from(names):
        """SE3 of six parameters matched by exact name, absent ones being 0."""
        found = [n for n in names if n in param_dict]
        updated_params.extend(found)
        if verbose == 1 and found:
            logger.debug("Updating frame with {}".format(found))
        if not found:
            # known frame, or nominal FK without parameters (#129)
            return pin.SE3.Identity()
        return cartesian_to_SE3([param_dict.get(n, 0.0) for n in names])

    # kinematic chain
    start_f = calib_config["start_frame"]
    end_f = calib_config["end_frame"]

    # 1/ calc transformation from the world frame to start frame: wMo,
    # one per session or a single one under the label None
    base_frames = {
        s: frame_from([session_name(n, s) for n in BASE_TPL])
        for s in frame_labels(calib_config, "base")
    }
    base_per_session = None not in base_frames
    base_to_ref_frame = calib_config.get("base_to_ref_frame")
    if base_to_ref_frame is not None:
        # known chain anchor + unknown camera/ref pose (e.g. eye-hand calib);
        # wMo = b_to_cam * cam_to_ref is formed per sample below, since the
        # chain to the camera can move between samples (head camera, #217)
        start_f = calib_config["ref_frame"]
        cams_to_ref = {
            s: ref_to_cam.actInv(pin.SE3.Identity())
            for s, ref_to_cam in base_frames.items()
        }

    # 2/ calculate transformation from the end frame to each marker frame,
    # if not known: eeMf (one per marker, identity when not estimated)
    n_markers = calib_config["NbMarkers"]
    tool_frames = {
        s: [
            frame_from([session_name(f"{e}_{k + 1}", s) for e in EE_TPL])
            for k in range(n_markers)
        ]
        for s in frame_labels(calib_config, "tool")
    }
    tool_per_session = None not in tool_frames

    # 3/ calculate transformation from start frame to end frame of kinematic chain using updated model: oMee

    # placements are restored from this copy once the samples are evaluated
    saved_placements = {
        j_id: model.jointPlacements[j_id].copy()
        for j_id in calib_config["actJoint_idx"]
    }

    # update model.jointPlacements with kinematic error parameter
    for j_id in calib_config["actJoint_idx"]:
        xyz_rpy = np.zeros(6)
        j_name = model.names[j_id]

        # update xyz_rpy with kinematic errors based on identifiable axis;
        # names are "<template>_<joint>", matched exactly (a substring match
        # gives joint_1 the parameters of joint_10, #206)
        for axis_id, axis in enumerate(axis_tpl):
            key = f"{axis}_{j_name}"
            if key in param_dict:
                if verbose == 1:
                    logger.debug(
                        "Updating [{}] joint placement at axis {} with [{}]".format(
                            j_name, axis, key
                        )
                    )
                value = param_dict[key]
                if calib_config["calib_model"] == "joint_offset":
                    # an unaligned joint about -z moves by -q about z (#205)
                    value *= _axis_sign(model, j_id, axis_id)
                xyz_rpy[axis_id] += value
                updated_params.append(key)
        # get_joint_offset keeps the shortname of an unaligned joint whose
        # axis is tilted: no frame axis to offset it about
        shortname = model.joints[j_id].shortname()
        if (
            calib_config["calib_model"] == "joint_offset"
            and shortname.endswith("Unaligned")
            and f"{shortname.replace('JointModel', 'offset')}_{j_name}" in param_dict
        ):
            raise ValueError(
                f"joint_offset: {j_name} is a {shortname} whose axis is not "
                "a coordinate axis; its offset is not supported (#205)"
            )

        # update joint placement: full_params perturb the placement in the
        # parent frame; joint offsets act about the joint's own axes (q + offset)
        if calib_config["calib_model"] == "joint_offset":
            model = apply_joint_offset(model, j_id, xyz_rpy)
        else:
            model = update_joint_placement(model, j_id, xyz_rpy)

    # joint elasticity: one compliance parameter per active joint (ELAS_TPL,
    # see _build_elastic_param_names), matched once here since the mapping
    # joint -> param is static; the deflection itself is gravity-torque
    # dependent and recomputed per sample below.
    # Names are matched exactly: a substring match would give joint_1 the
    # gain of joint_10 (#206).
    elastic_map = {}
    if calib_config.get("non_geom"):
        for j_id in calib_config["actJoint_idx"]:
            j_name = model.names[j_id]
            for elas_id, elas in enumerate(ELAS_TPL):
                key = f"{elas}_{j_name}"
                if key in param_dict:
                    if verbose == 1:
                        logger.debug(
                            "Joint [{}] elastic gain [{}] on axis {}".format(
                                j_name, key, elas
                            )
                        )
                    elastic_map[j_id] = (key, elas_id, _axis_sign(model, j_id, elas_id))
                    updated_params.append(key)

    # check if all parameters are updated to the model
    if len(updated_params) != len(param_dict):
        raise RuntimeError(
            "Not all parameters are updated {} and {}".format(
                updated_params, list(param_dict.keys())
            )
        )

    # pose vector of the markers: rows are marker-major, then component
    n_dofs = calib_config["calibration_index"]
    PEE = np.zeros((n_markers * n_dofs, calib_config["NbSample"]))

    q_ = np.copy(q)
    for i in range(calib_config["NbSample"]):

        pin.framesForwardKinematics(model, data, q_[i, :])
        pin.updateFramePlacements(model, data)

        if elastic_map:
            tau = pin.computeGeneralizedGravity(model, data, q_[i, :])
            if payloads:
                tau = tau + payload_gravity_torque(model, data, q_[i, :], payloads[i])

            geometric_placements = {
                j_id: model.jointPlacements[j_id].copy() for j_id in elastic_map
            }
            for j_id, (key, elas_id, sign) in elastic_map.items():
                xyz_rpy = np.zeros(6)
                # the joint's velocity index, not j_id - 1: they differ after
                # a free-flyer or any multi-DOF joint (#206). The deflection
                # k * tau is along the joint axis, i.e. q -> q + k * tau, so
                # k is the physical compliance; sign maps it to the joint
                # frame axis apply_joint_offset acts on.
                tau_j = tau[model.joints[j_id].idx_v]
                xyz_rpy[elas_id] = sign * param_dict[key] * tau_j
                model = apply_joint_offset(model, j_id, xyz_rpy)

            # jointPlacements changed: data.oMf is stale until FK is redone
            pin.framesForwardKinematics(model, data, q_[i, :])
            pin.updateFramePlacements(model, data)

            oMee = get_rel_transform(model, data, start_f, end_f)

            # revert model back to origin from the added joint elastic error
            for j_id, placement in geometric_placements.items():
                model.jointPlacements[j_id] = placement
        else:
            oMee = get_rel_transform(model, data, start_f, end_f)

        # camera anchor from this sample's kinematics, the same data.oMf
        # as oMee (#217)
        base_session = sessions[i] if base_per_session else None
        if base_to_ref_frame is not None:
            b_to_cam = get_rel_transform(
                model, data, calib_config["start_frame"], base_to_ref_frame
            )
            wMo = b_to_cam * cams_to_ref[base_session]
        else:
            wMo = base_frames[base_session]

        # calculate transformation from world frame to each marker frame
        wMee = wMo * oMee
        eeMf = tool_frames[sessions[i] if tool_per_session else None]
        for k, eeMf_k in enumerate(eeMf):
            wMf = wMee * eeMf_k
            trans = wMf.translation.tolist()
            orient = pin.rpy.matrixToRpy(wMf.rotation).tolist()
            loc = trans + orient
            measure = [
                loc[mea_id]
                for mea_id, mea in enumerate(calib_config["measurability"])
                if mea
            ]
            PEE[k * n_dofs : (k + 1) * n_dofs, i] = np.array(measure)

    # final result of updated fkm
    PEE = PEE.flatten("C")

    # revert model back to original
    for j_id, placement in saved_placements.items():
        model.jointPlacements[j_id] = placement

    return PEE


def update_joint_placement(model, joint_idx, xyz_rpy):
    """Apply a ``full_params`` placement error in the joint frame.

    ``M <- M * SE3(exp3(xyz_rpy[3:6]), xyz_rpy[0:3])``: the translation is
    expressed in the joint frame and the rotation is a rotation vector. This
    is the convention of Pinocchio's kinematic regressor
    (``computeFrameKinematicRegressor(..., LOCAL)``), from which the base
    parameters and the base-mapping matrix are derived, so the fitted model
    has exactly the dependencies that selection assumed (figaroh-plus#110).
    Earlier versions added the translation in the parent frame and the
    rotation to the placement's RPY angles, which disagrees with the
    regressor wherever the nominal placement is rotated.

    Args:
        model (pin.Model): Robot model to modify
        joint_idx (int): Index of joint to update
        xyz_rpy (ndarray): (6,) ``d_px, d_py, d_pz`` (m) and ``d_phix,
            d_phiy, d_phiz`` (rad, rotation vector), in the joint frame

    Returns:
        pin.Model: Updated robot model

    Side Effects:
        Modifies model.jointPlacements[joint_idx] in place
    """
    xyz_rpy = np.asarray(xyz_rpy, dtype=float)
    delta = pin.SE3(pin.exp3(xyz_rpy[3:6]), xyz_rpy[0:3])
    model.jointPlacements[joint_idx] = model.jointPlacements[joint_idx] * delta
    return model


def _axis_sign(model, j_id, elas_id):
    """Sign of a joint's motion axis along the frame axis of ``ELAS_TPL[elas_id]``.

    +1 for aligned joints. An unaligned joint about ``[0, 0, -1]`` moves by
    ``-q`` about the joint frame z, so its deflection is applied with -1 (#206).
    """
    axis = getattr(model.joints[j_id].extract(), "axis", None)
    if axis is None:
        return 1.0
    sign = float(np.sign(axis[elas_id % 3]))
    if sign == 0.0:
        raise ValueError(
            f"joint elasticity: {ELAS_TPL[elas_id]} is not the axis "
            f"{np.asarray(axis).tolist()} of joint {model.names[j_id]}"
        )
    return sign


def apply_joint_offset(model, joint_idx, offset):
    """Offset a joint about its own axes (joint-angle / joint-position offset).

    Composes the offset on the child side of the joint placement,
    ``M <- M * SE3(R(offset[3:6]), offset[0:3])``, so that it is expressed in
    the joint frame. For a revolute joint about z, ``offset[5] = d`` is then
    exactly the configuration ``q + d``; for a prismatic joint along x,
    ``offset[0] = d`` is ``q + d``. This is the meaning of the
    ``offset{PX,PY,PZ,RX,RY,RZ}_<joint>`` parameters (``JOINT_OFFSETTPL``,
    axis taken from the joint's ``shortname()``) and of the elastic
    deflections (``ELAS_TPL``).

    :func:`update_joint_placement` composes on the same side for the
    ``full_params`` (``d_p*``, ``d_phi*``) placement errors, with all three
    rotation components as one rotation vector.

    Args:
        model (pin.Model): Robot model to modify
        joint_idx (int): Index of joint to update
        offset (ndarray): (6,) translation (x, y, z) and rotation (roll,
            pitch, yaw) offsets, expressed in the joint frame

    Returns:
        pin.Model: Updated robot model

    Side Effects:
        Modifies model.jointPlacements[joint_idx] in place
    """
    offset = np.asarray(offset, dtype=float)
    delta = pin.SE3(pin.rpy.rpyToMatrix(offset[3:6]), offset[0:3])
    model.jointPlacements[joint_idx] = model.jointPlacements[joint_idx] * delta
    return model


# BASE REGRESSOR TOOLS


def calculate_kinematics_model(q_i, model, data, calib_config, backend=None):
    """Calculate Jacobian and kinematic regressor for single configuration.

    Computes frame Jacobian and kinematic regressor matrices for tool frame
    at given joint configuration.

    Args:
        q_i (ndarray): Joint configuration vector
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        calib_config (dict): Parameters containing "IDX_TOOL" frame index
        backend (DynamicsBackend, optional): If provided, computes the
            Jacobian; it must know the tool frame. The regressor always comes
            from ``model`` (#313).

    Returns:
        tuple:
            - model (pin.Model): Updated model
            - data (pin.Data): Updated data
            - R (ndarray): (6,6n) Kinematic regressor matrix
            - J (ndarray): (6,n) Frame Jacobian matrix
    """
    # also with a backend: the regressor below reads the placements in data
    pin.forwardKinematics(model, data, q_i)
    pin.updateFramePlacements(model, data)
    if backend is not None:
        # Convert frame ID to name for backend Jacobian
        frame_name = model.frames[calib_config["IDX_TOOL"]].name
        J = backend.compute_jacobian(q_i, frame_name)
    else:
        J = pin.computeFrameJacobian(
            model, data, q_i, calib_config["IDX_TOOL"], pin.LOCAL
        )

    # computeFrameKinematicRegressor has no backend equivalent
    R = pin.computeFrameKinematicRegressor(
        model, data, calib_config["IDX_TOOL"], pin.LOCAL
    )
    return model, data, R, J


def calculate_identifiable_kinematics_model(q, model, data, calib_config, backend=None):
    """Calculate identifiable Jacobian and regressor matrices.

    Builds aggregated Jacobian and regressor matrices from either:
    1. Given set of configurations, or
    2. Random configurations if none provided

    Args:
        q (ndarray, optional): Joint configurations matrix. If empty, uses random configs.
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        calib_config (dict): Parameters containing:
            - NbSample: Number of configurations
            - calibration_index: Number of active DOFs
            - start_frame, end_frame: Frame names
            - calib_model: Model type
        backend (DynamicsBackend, optional): If provided, computes the
            Jacobians.

    Returns:
        ndarray: Either:
            - Joint offset case: Frame Jacobian matrix
            - Full params case: Kinematic regressor matrix

    Note:
        Removes rows corresponding to inactive DOFs and zero elements
    """
    q_temp = np.copy(q)
    # Note if no q id given then use random generation of q to determine the
    # minimal kinematics model
    if np.any(q):
        MIN_MODEL = 0
    else:
        MIN_MODEL = 1

    # obtain aggreated Jacobian matrix J and kinematic regressor R
    R = np.zeros([6 * calib_config["NbSample"], 6 * (model.njoints - 1)])
    J = np.zeros([6 * calib_config["NbSample"], model.njoints - 1])
    # seeded, so the selected parameter set does not depend on global RNG
    # state (figaroh-plus#99)
    rng = np.random.default_rng(calib_config.get("random_seed", 0))
    for i in range(calib_config["NbSample"]):
        if MIN_MODEL == 1:
            q_rand = random_joint_configuration(model, rng)
            # a copy: q0 is robot.q0 and must not be overwritten (#125)
            q_i = calib_config["q0"].copy()
            q_i[calib_config["config_idx"]] = q_rand[calib_config["config_idx"]]
        else:
            q_i = q_temp[i, :]
        if calib_config["start_frame"] == "universe":
            model, data, Ri, Ji = calculate_kinematics_model(
                q_i, model, data, calib_config, backend=backend
            )
        else:
            Ri = get_rel_kinreg(
                model,
                data,
                calib_config["start_frame"],
                calib_config["end_frame"],
                q_i,
                backend=backend,
            )
            # Ji = np.zeros([6, model.njoints-1]) ## TODO: get_rel_jac
            Ji = get_rel_jac(
                model,
                data,
                calib_config["start_frame"],
                calib_config["end_frame"],
                q_i,
                backend=backend,
            )
        for j, state in enumerate(calib_config["measurability"]):
            if state:
                R[calib_config["NbSample"] * j + i, :] = Ri[j, :]
                J[calib_config["NbSample"] * j + i, :] = Ji[j, :]
    # remove zero rows
    zero_rows = []
    for r_idx in range(R.shape[0]):
        if np.linalg.norm(R[r_idx, :]) < 1e-6:
            zero_rows.append(r_idx)
    R = np.delete(R, zero_rows, axis=0)
    zero_rows = []
    for r_idx in range(J.shape[0]):
        if np.linalg.norm(J[r_idx, :]) < 1e-6:
            zero_rows.append(r_idx)
    J = np.delete(J, zero_rows, axis=0)

    # select regressor matrix based on calibration model
    if calib_config["calib_model"] == "joint_offset":
        return J
    elif calib_config["calib_model"] == "full_params":
        return R


def calculate_base_kinematics_regressor(
    q, model, data, calib_config, tol_qr=TOL_QR, backend=None
):
    """Calculate base regressor matrix for calibration parameters.

    Identifies base (identifiable) parameters by:
    1. Computing regressors with random/given configurations
    2. Eliminating unidentifiable parameters
    3. Finding independent regressor columns

    Args:
        q (ndarray): Joint configurations matrix
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        calib_config (dict): Contains calibration settings:
            - free_flyer: Whether base is floating
            - calib_model: Either "joint_offset" or "full_params"
        tol_qr (float, optional): QR decomposition tolerance. Defaults to TOL_QR.
        backend (DynamicsBackend, optional): If provided, forwards backend to
            called functions for backend-aware computation.

    Returns:
        tuple:
            - Rrand_b (ndarray): Base regressor from random configs
            - R_b (ndarray): Base regressor from given configs
            - R_e (ndarray): Full regressor after eliminating unidentifiable params
            - paramsrand_base (list): Names of base parameters from random configs
            - paramsrand_e (list): Names of identifiable parameters

    Side Effects:
        - Updates calib_config["param_name"] with identified base parameters
        - Prints regressor matrix shapes
    """
    # obtain joint names
    joint_names = [name for i, name in enumerate(model.names[1:])]
    geo_params = get_fullparam_offset(joint_names)
    joint_offsets = get_joint_offset(model, joint_names)

    # Several markers of one body (figaroh-plus#119) observe the tool
    # frame's orientation, even when each marker's position alone is
    # measured: the structural regressor then uses every component.
    # Dependencies the actual points leave are removed at the data level.
    reg_config = calib_config
    if calib_config.get("NbMarkers", 1) > 1:
        reg_config = dict(calib_config, measurability=[True] * 6, calibration_index=6)

    # calculate kinematic regressor with random configs
    if not calib_config["free_flyer"]:
        Rrand = calculate_identifiable_kinematics_model(
            [], model, data, reg_config, backend=backend
        )
    else:
        Rrand = calculate_identifiable_kinematics_model(
            q, model, data, reg_config, backend=backend
        )
    # calculate kinematic regressor with input configs
    if np.any(np.array(q)):
        R = calculate_identifiable_kinematics_model(
            q, model, data, reg_config, backend=backend
        )
    else:
        R = Rrand

    # only joint offset parameters
    if calib_config["calib_model"] == "joint_offset":
        geo_params_sel = joint_offsets

        # select columns corresponding to joint_idx
        Rrand_sel = Rrand

        # select columns corresponding to joint_idx
        R_sel = R

    # full 6 parameters
    elif calib_config["calib_model"] == "full_params":
        geo_params_sel = geo_params
        Rrand_sel = Rrand
        R_sel = R

    # remove non affect columns from random data => reduced regressor
    Rrand_e, paramsrand_e = eliminate_non_dynaffect(
        Rrand_sel, geo_params_sel, tol_e=1e-6
    )

    # indices of independent columns (base param) w.r.t the reduced
    # regressor, and the base-mapping matrix M s.t. phi_base = M @ theta_r
    # (theta_r ordered as paramsrand_e) -- one QR pass on the structural
    # (random-config) regressor covers both, since the base/dependent
    # column split is a property of the kinematic chain, not of any
    # particular dataset.
    # LAPACK pivoting by default: calibration selection is made deterministic
    # in #113, not here, so calibration results stay as they were.
    # ``estimation.structural_selection: ordered`` takes the first
    # independent columns in joint order instead, so the selected names do
    # not depend on the random draw (#204).
    selection = (calib_config.get("estimation") or {}).get(
        "structural_selection", "lapack"
    )
    if selection not in ("lapack", "ordered"):
        raise ValueError(
            f"estimation.structural_selection '{selection}' not in lapack, ordered"
        )
    decomposer = QRDecomposer(
        tolerance=tol_qr, deterministic=False, ordered=selection == "ordered"
    )
    M, paramsrand_base, idx_base, _ = decomposer.get_base_mapping_matrix_double(
        Rrand_e, paramsrand_e
    )

    # get base regressor from random data
    Rrand_b = build_baseRegressor(Rrand_e, idx_base)

    # remove non affect columns from GIVEN data
    R_e, _ = eliminate_non_dynaffect(R_sel, geo_params_sel, tol_e=1e-6)

    # get base regressor from GIVEN data
    R_b = build_baseRegressor(R_e, idx_base)

    # update calibrating calib_config['param_name']/calibrating parameters
    # -- record the slice these base entries land at (param_name may
    # already carry earlier entries, e.g. elastic-gain params) so callers
    # can locate the corresponding values in a solved variable vector
    # (which is built one-to-one, in order, from param_name) regardless of
    # any later in-place renaming (add_base_name) or appending (add_pee_name).
    _base_slice_start = len(calib_config["param_name"])
    for j in idx_base:
        calib_config["param_name"].append(paramsrand_e[j])
    _base_slice_end = len(calib_config["param_name"])

    # Structural base-mapping, stashed for optional downstream
    # redistribution (see figaroh.tools.qrdecomposition.redistribute_min_norm
    # and BaseCalibration.redistribute_parameters). base_mapping_row_names
    # is a snapshot of the base-parameter name order *before*
    # add_base_name/add_pee_name may rename/prepend entries in
    # calib_config["param_name"], so callers should locate fitted values by
    # base_mapping_slice (positional), not by re-looking-up these names.
    calib_config["base_mapping_matrix"] = M
    calib_config["base_mapping_param_names"] = list(paramsrand_e)
    calib_config["base_mapping_row_names"] = [paramsrand_e[j] for j in idx_base]
    calib_config["base_mapping_slice"] = (_base_slice_start, _base_slice_end)
    if calib_config["calib_model"] == "full_params":
        calib_config["base_frame_absorbed_rows"] = rows_absorbed_by_base_frame(
            Rrand_sel,
            list(geo_params_sel),
            Rrand_b,
            calib_config["base_mapping_row_names"],
            paramsrand_e,
            tol=tol_qr,
        )

    return Rrand_b, R_b, R_e, paramsrand_base, paramsrand_e


def rows_absorbed_by_base_frame(R, names, R_b, base_rows, params_e, tol=TOL_QR):
    """Base parameters that an unknown base frame replaces at full_params.

    The base frame moves the placement of the chain's first joint, so its
    six directions are that joint's six placement columns. Put first, ahead
    of the base columns, they make as many base columns dependent: those
    are the parameters the base frame replaces. They are the first joint's
    own parameters when the selection kept them, or columns equal to them
    (on TIAGo the prismatic torso's ``d_px`` is ``arm_1``'s). Picking the
    first six base parameters instead dropped an independent one when the
    selection grouped a first-joint parameter with a later joint (#204).

    Args:
        R (ndarray): Structural regressor, one column per name in ``names``.
        names (list): Parameter names of the columns of ``R``.
        R_b (ndarray): Base regressor, one column per ``base_rows`` entry.
        base_rows (list): Base parameter names.
        params_e (list): Parameters left after elimination, in joint order;
            the first one's joint is the chain's first joint.
        tol (float): Absolute rank threshold.

    Returns:
        list: Base parameter names the base frame replaces, in base order.
    """
    first = None
    for name in params_e:
        tpl = next((t for t in FULL_PARAMTPL if name.startswith(t + "_")), None)
        if tpl is not None:
            first = name[len(tpl) + 1 :]
            break
    if first is None:
        return []
    own = [names.index(f"{tpl}_{first}") for tpl in FULL_PARAMTPL]
    P, rank = ordered_column_basis(np.hstack([R[:, own], R_b]), tol=tol)
    kept = set(P[:rank].tolist())
    return [row for k, row in enumerate(base_rows) if len(own) + k not in kept]


# FRAME INITIALISATION AND DATA-LEVEL IDENTIFIABILITY


def random_joint_configuration(model, rng):
    """Draw a configuration uniformly within joint limits from ``rng``.

    One-DoF joints are drawn within their position limits, or within
    [-pi, pi] when the limits are missing or wider than a turn; other joints
    stay at the neutral configuration. Unlike ``pin.randomConfiguration``,
    the draw depends only on ``rng``, not on Pinocchio's global generator.

    Args:
        model (pin.Model): Robot model
        rng (np.random.Generator): Random generator

    Returns:
        ndarray: (nq,) configuration
    """
    q = pin.neutral(model)
    for joint in model.joints[1:]:
        if joint.nq != 1:
            continue
        lo = model.lowerPositionLimit[joint.idx_q]
        hi = model.upperPositionLimit[joint.idx_q]
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi - lo > 2 * np.pi:
            lo, hi = -np.pi, np.pi
        q[joint.idx_q] = rng.uniform(lo, hi)
    return q


def _kabsch(source, target):
    """Rotation R minimising sum |R (s - s_mean) - (t - t_mean)|^2."""
    H = (source - source.mean(0)).T @ (target - target.mean(0))
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def _chordal_mean(rotations):
    """Rotation closest (Frobenius) to the mean of ``rotations``."""
    U, _, Vt = np.linalg.svd(np.sum(rotations, axis=0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def estimate_frames_closed_form(model, data, q, PEE, calib_config, n_iter=50):
    """Closed-form initial guess for the unknown base and tip frames.

    With nominal joint parameters, the measured marker satisfies
    ``P_i = R_b (p_i + R_i t_tip) + t_b`` (and ``R_meas_i = R_b R_i R_tip``
    when orientation is measured), where ``(R_i, p_i)`` is the nominal
    start-to-end frame transform. Rotations are estimated by Kabsch
    (positions) or chordal averaging (orientations), alternated with a linear
    least-squares solve for ``t_b`` and ``t_tip``. When both rotations are
    unknown, the alternation is run from two starts (#368): no tip rotation,
    and the base frame fitted to the positions alone. The better fit is kept.

    With several markers (``NbMarkers`` > 1, points of one rigid body,
    figaroh-plus#119), each has its own ``t_tip_k`` and the base frame is
    fitted to all of them; orientations, if measured, are not used then and
    tip rotations are guessed as zero.

    With frames per session (#295), each base (tip) frame is fitted to its
    own session's samples, and a shared one to all of them.

    Only applies to markers whose position is fully measured, with the
    base frame estimated directly (``base_*`` parameters, no camera
    ``base_to_ref_frame`` anchor). Otherwise returns an empty dict.

    Args:
        model (pin.Model): Robot model (nominal joint placements)
        data (pin.Data): Robot data
        q (ndarray): (NbSample, nq) joint configurations
        PEE (ndarray): Flattened DOF-major measurements, as from ``load_data``
        calib_config (dict): Calibration configuration
        n_iter (int): Alternation iterations

    Returns:
        dict: Initial values keyed by the ``base_*``, ``pEE*``/``phiEE*``
        names present in ``calib_config["param_name"]``.
    """
    names = list(calib_config["param_name"])
    meas = list(calib_config["measurability"])
    n_markers = calib_config.get("NbMarkers", 1)
    if (
        not any(n in names for n in base_frame_names(calib_config))
        or calib_config.get("base_to_ref_frame") is not None
        or not all(meas[:3])
    ):
        return {}
    n = len(q)
    # one group of samples per base frame and per tip frame
    bases = session_groups(calib_config, "base", n)
    tools = session_groups(calib_config, "tool", n)
    M = np.asarray(PEE, dtype=float).reshape(n_markers, sum(meas), n)
    P = np.transpose(M[:, :3], (0, 2, 1))  # (n_markers, n, 3)
    orient = n_markers == 1 and len(meas) == 6 and all(meas[3:6])
    if orient:
        R_meas = np.array([pin.rpy.rpyToMatrix(M[0, 3:6, i]) for i in range(n)])

    R, p = np.empty((n, 3, 3)), np.empty((n, 3))
    for i in range(n):
        pin.framesForwardKinematics(model, data, q[i])
        T = get_rel_transform(
            model, data, calib_config["start_frame"], calib_config["end_frame"]
        )
        R[i], p[i] = T.rotation, T.translation

    def tip_name(e, k, h):
        return session_name(f"{e}_{k + 1}", tools[h][0])

    tip_rot = orient and any(tip_name(e, 0, 0) in names for e in EE_TPL[3:])
    free = [
        (h, k)
        for h in range(len(tools))
        for k in range(n_markers)
        if any(tip_name(e, k, h) in names for e in EE_TPL[:3])
    ]
    tool_of = np.zeros(n, dtype=int)
    for h, (_, idx) in enumerate(tools):
        tool_of[idx] = h

    def rotate_by_base(R_b):
        """Nominal chain placements expressed in the measurement frame."""
        bR, bp = np.empty((n, 3, 3)), np.empty((n, 3))
        for g, (_, idx) in enumerate(bases):
            bR[idx], bp[idx] = R_b[g] @ R[idx], p[idx] @ R_b[g].T
        return bR, bp

    def fit_tip_rotations(bR):
        return np.array(
            [
                _chordal_mean(np.transpose(bR[idx], (0, 2, 1)) @ R_meas[idx])
                for _, idx in tools
            ]
        )

    def alternate(R_tip, use_orientation):
        """Frames after ``n_iter`` iterations: (R_b, t_b, R_tip, t_tip)."""
        # per base group g, and per tip group h and marker k
        R_b = np.empty((len(bases), 3, 3))
        t_tip = np.zeros((len(tools), n_markers, 3))
        for _ in range(n_iter):
            for g, (_, idx) in enumerate(bases):
                if use_orientation:
                    RT = R[idx] @ R_tip[tool_of[idx]]
                    R_b[g] = _chordal_mean(R_meas[idx] @ np.transpose(RT, (0, 2, 1)))
                else:
                    source = [
                        p[idx] + (R[idx] @ t_tip[tool_of[idx], k, :, None])[..., 0]
                        for k in range(n_markers)
                    ]
                    R_b[g] = _kabsch(np.concatenate(source), P[:, idx].reshape(-1, 3))
            bR, bp = rotate_by_base(R_b)
            if tip_rot and use_orientation:
                R_tip = fit_tip_rotations(bR)
            # P_k,i - R_b p_i = R_b R_i t_tip_k + t_b, linear in (t_tip_k, t_b);
            # tips not estimated stay at 0
            rhs = (P - bp[None]).reshape(-1)
            A = np.zeros((n_markers, n, 3, 3 * (len(free) + len(bases))))
            for col, (h, k) in enumerate(free):
                idx = tools[h][1]
                A[k, idx, :, 3 * col : 3 * col + 3] = bR[idx]
            for g, (_, idx) in enumerate(bases):
                col = 3 * (len(free) + g)
                A[:, idx, :, col : col + 3] = np.eye(3)
            sol = np.linalg.lstsq(A.reshape(-1, A.shape[-1]), rhs, rcond=None)[0]
            sol = sol.reshape(-1, 3)
            for col, (h, k) in enumerate(free):
                t_tip[h, k] = sol[col]
            t_b = sol[len(free) :]
        return R_b, t_b, R_tip, t_tip

    def misfit(frames):
        """Squared pose error, each part relative to its own scale."""
        R_b, t_b, R_tip, t_tip = frames
        bR, bp = rotate_by_base(R_b)
        position = P[0] - bp - (bR @ t_tip[tool_of, 0, :, None])[..., 0]
        for g, (_, idx) in enumerate(bases):
            position[idx] -= t_b[g]
        rotation = bR @ R_tip[tool_of] - R_meas
        spread = np.sum((P[0] - P[0].mean(0)) ** 2)
        return np.sum(position**2) / max(spread, 1e-12) + np.sum(rotation**2) / n

    identity = np.tile(np.eye(3), (len(tools), 1, 1))
    frames = alternate(identity, orient)
    if tip_rot:
        # Alternating two unknown rotations can settle on wrong ones when the
        # tip is turned far from the identity start. Positions do not depend
        # on the tip rotation: also start from the base frame they give, and
        # keep that result when it fits better.
        by_position = alternate(identity, False)
        R_tip = fit_tip_rotations(rotate_by_base(by_position[0])[0])
        other = alternate(R_tip, True)
        if misfit(other) < 0.999 * misfit(frames) - 1e-12:
            frames = other
    R_b, t_b, R_tip, t_tip = frames

    guess = {}
    for g, (s, _) in enumerate(bases):
        values = np.concatenate([t_b[g], pin.rpy.matrixToRpy(R_b[g])])
        guess.update({session_name(e, s): v for e, v in zip(BASE_TPL, values)})
    for h in range(len(tools)):
        for k in range(n_markers):
            tip = np.concatenate([t_tip[h, k], pin.rpy.matrixToRpy(R_tip[h])])
            guess.update({tip_name(e, k, h): v for e, v in zip(EE_TPL, tip)})
    return {name: v for name, v in guess.items() if name in names}


def measurement_jacobian(model, data, var, q, calib_config, step=1e-6):
    """Central-difference Jacobian of ``calc_updated_fkm`` w.r.t. ``var``.

    Rows follow the flattened, DOF-major measurement vector; columns follow
    ``calib_config["param_name"]``.
    """
    var = np.asarray(var, dtype=float)
    cfg = dict(calib_config, NbSample=len(q))
    cols = []
    for j in range(len(var)):
        dv = np.zeros_like(var)
        dv[j] = step
        hi = calc_updated_fkm(model, data, var + dv, q, cfg)
        lo = calc_updated_fkm(model, data, var - dv, q, cfg)
        cols.append((hi - lo) / (2 * step))
    return np.column_stack(cols)


def chain_jacobian(model, data, var, q, calib_config):
    """Exact Jacobian of the chain placement w.r.t. ``full_params`` parameters.

    The chain placement is ``oMee``, the ``start_frame`` -> ``end_frame``
    transform of :func:`calc_updated_fkm` with the joint corrections in
    ``var`` applied (base and tool frames excluded). Its variation is the
    twist in the end frame (Pinocchio ``LOCAL``): ``oMee(x + dx) ~= oMee(x) *
    exp6(J dx)``, rows linear then angular. Built on
    ``pin.computeFrameKinematicRegressor(..., LOCAL)`` and, per joint, the
    derivative of ``SE3(exp3(phi), p)`` (:func:`update_joint_placement`):
    ``exp3(phi)^T`` for the translation and ``Jexp3(phi)`` for the rotation
    vector (figaroh-plus#210). A calibrator measuring something composed on
    ``oMee`` chains its own derivative onto this one.

    Args:
        model (pin.Model): Robot model (restored on return)
        data (pin.Data): Robot data
        var (ndarray): Values of ``calib_config["param_name"]``
        q (ndarray): (n_samples, nq) joint configurations
        calib_config (dict): ``calib_model`` must be ``full_params``

    Returns:
        ndarray: (n_samples, 6, len(var)). Columns of names that are not
        joint parameters of an active joint (e.g. base, tool or the
        calibrator's own parameters) are zero.
    """
    if calib_config["calib_model"] != "full_params":
        raise ValueError("chain_jacobian supports calib_model 'full_params' only")
    if calib_config.get("non_geom"):
        raise ValueError("chain_jacobian does not support joint elasticity")
    names = list(calib_config["param_name"])
    var = np.asarray(var, dtype=float)
    if len(var) != len(names):
        raise ValueError(
            f"Length of variables != length of params ({len(var)} != {len(names)})"
        )
    index = {n: i for i, n in enumerate(names)}
    q = np.atleast_2d(q)

    saved = {j: model.jointPlacements[j].copy() for j in calib_config["actJoint_idx"]}
    blocks = []  # (joint id, axis ids, column ids, 6x6 local derivative)
    try:
        for j_id in calib_config["actJoint_idx"]:
            j_name = model.names[j_id]
            xyz_rpy = np.zeros(6)
            axes, cols = [], []
            for axis_id, axis in enumerate(FULL_PARAMTPL):
                key = f"{axis}_{j_name}"
                if key in index:
                    xyz_rpy[axis_id] = var[index[key]]
                    axes.append(axis_id)
                    cols.append(index[key])
            update_joint_placement(model, j_id, xyz_rpy)
            if cols:
                d = np.zeros((6, 6))
                d[:3, :3] = pin.exp3(xyz_rpy[3:6]).T
                d[3:, 3:] = pin.Jexp3(xyz_rpy[3:6])
                blocks.append((j_id, axes, cols, d))

        start_id = model.getFrameId(calib_config["start_frame"])
        end_id = model.getFrameId(calib_config["end_frame"])
        J = np.zeros((len(q), 6, len(var)))
        for i, qi in enumerate(q):
            pin.forwardKinematics(model, data, qi)
            pin.updateFramePlacements(model, data)
            reg_e = pin.computeFrameKinematicRegressor(model, data, end_id, pin.LOCAL)
            if start_id == 0:  # universe: does not move, and Pinocchio rejects it
                reg_s = np.zeros_like(reg_e)
            else:
                reg_s = pin.computeFrameKinematicRegressor(
                    model, data, start_id, pin.LOCAL
                )
            # oMee = oMs^-1 oMe: its local twist is d_e - Ad(eMs) d_s
            eMs = data.oMf[end_id].actInv(data.oMf[start_id])
            reg = reg_e - eMs.action @ reg_s
            for j_id, axes, cols, d in blocks:
                J[i][:, cols] = reg[:, 6 * (j_id - 1) : 6 * j_id] @ d[:, axes]
    finally:
        for j_id, placement in saved.items():
            model.jointPlacements[j_id] = placement
    return J


def select_identifiable_parameters(jacobian, names, always_keep=(), tol=1e-4):
    """Split parameters into identifiable and absorbed ones, deterministically.

    Columns are normalised to unit length (so units do not matter) and taken
    in order: first ``always_keep`` (e.g. base and tip frames), then the rest
    of ``names`` in order. A column is kept when its component orthogonal to
    the columns already kept exceeds ``tol``; otherwise it is a combination of
    them and is reported as absorbed. ``always_keep`` columns are never
    dropped.

    Args:
        jacobian (ndarray): (n_meas, n_params) measurement Jacobian
        names (list): Parameter names, one per column
        always_keep (iterable): Names kept unconditionally and tested first
        tol (float): Threshold on the orthogonal residual of a unit column.
            Exact dependencies give ~1e-10 (finite-difference noise); the
            default 1e-4 also drops near-dependencies whose column alone
            would have a condition number above 1e4 (a direction the data
            barely excites).

    Returns:
        tuple: (kept names in original order, absorbed names in original order)
    """
    names = list(names)
    always_keep = [n for n in names if n in set(always_keep)]
    order = always_keep + [n for n in names if n not in set(always_keep)]
    basis = np.zeros((jacobian.shape[0], 0))
    kept = set()
    for name in order:
        col = jacobian[:, names.index(name)]
        norm = np.linalg.norm(col)
        if norm > 0:
            r = col / norm
            for _ in range(2):  # re-orthogonalise for numerical stability
                r = r - basis @ (basis.T @ r)
            res = np.linalg.norm(r)
        else:
            res = 0.0
        if name in always_keep or res > tol:
            kept.add(name)
            if res > tol:
                basis = np.column_stack([basis, r / res])
    return [n for n in names if n in kept], [n for n in names if n not in kept]


def drop_calibration_parameters(calib_config, dropped):
    """Remove parameters from ``param_name``, keeping the base mapping aligned.

    A dropped name inside ``base_mapping_slice`` also loses its row of
    ``base_mapping_matrix`` / ``base_mapping_row_names``; names before the
    slice shift it left.
    """
    names = list(calib_config["param_name"])
    for idx in sorted((names.index(n) for n in dropped), reverse=True):
        if "base_mapping_slice" in calib_config:
            start, end = calib_config["base_mapping_slice"]
            if start <= idx < end:
                row = idx - start
                calib_config["base_mapping_matrix"] = np.delete(
                    calib_config["base_mapping_matrix"], row, axis=0
                )
                rows = list(calib_config["base_mapping_row_names"])
                del rows[row]
                calib_config["base_mapping_row_names"] = rows
                calib_config["base_mapping_slice"] = (start, end - 1)
            elif idx < start:
                calib_config["base_mapping_slice"] = (start - 1, end - 1)
        del names[idx]
    calib_config["param_name"] = names
