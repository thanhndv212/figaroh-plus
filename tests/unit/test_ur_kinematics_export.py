"""Kinematics file of the Universal Robots ROS driver (#298).

``_urdf`` stands in for the UR description's ``ur_macro.xacro``, which writes
each group of the file into the ``<origin>`` of one joint.
"""

import numpy as np
import pytest
import yaml

try:
    import pinocchio as pin
except ImportError:
    pytest.skip("Pinocchio not available", allow_module_level=True)

from figaroh.calibration.base_calibration import BaseCalibration
from figaroh.calibration.parameter import BASE_TPL, EE_TPL
from figaroh.tools.export_validation import verify_calibration_export
from figaroh.tools.ur_kinematics_export import (
    build_ur_kinematics,
    export_ur_kinematics_yaml,
)
from figaroh.utils.error_handling import CalibrationError

# UR10e values; wrist_3 has the rpy branch ur_calibration writes
NOMINAL = """\
kinematics:
  shoulder: {x: 0, y: 0, z: 0.1807, roll: 0, pitch: 0, yaw: 0}
  upper_arm: {x: 0, y: 0, z: 0, roll: 1.570796327, pitch: 0, yaw: 0}
  forearm: {x: -0.6127, y: 0, z: 0, roll: 0, pitch: 0, yaw: 0}
  wrist_1: {x: -0.57155, y: 0, z: 0.17415, roll: 0, pitch: 0, yaw: 0}
  wrist_2: {x: 0, y: -0.11985, z: -2.458164590756244e-11,
            roll: 1.570796327, pitch: 0, yaw: 0}
  wrist_3: {x: 0, y: 0.11655, z: -2.390480459346185e-11,
            roll: 1.570796326589793, pitch: 3.141592653589793,
            yaw: 3.141592653589793}
  hash: calib_5119701370761913513
"""
CHAIN = [
    ("shoulder", "shoulder_pan_joint", "base_link_inertia", "shoulder_link"),
    ("upper_arm", "shoulder_lift_joint", "shoulder_link", "upper_arm_link"),
    ("forearm", "elbow_joint", "upper_arm_link", "forearm_link"),
    ("wrist_1", "wrist_1_joint", "forearm_link", "wrist_1_link"),
    ("wrist_2", "wrist_2_joint", "wrist_1_link", "wrist_2_link"),
    ("wrist_3", "wrist_3_joint", "wrist_2_link", "wrist_3_link"),
]
JOINTS = [joint for _, joint, _, _ in CHAIN]
PLACEMENT = ["d_px", "d_py", "d_pz", "d_phix", "d_phiy", "d_phiz"]
FRAMES = list(BASE_TPL) + [f"{e}_1" for e in EE_TPL]
RAIL = """<link name="rail"/>
<joint name="rail_joint" type="prismatic"><parent link="{parent}"/>
<child link="rail"/><axis xyz="1 0 0"/>
<limit lower="-1" upper="1" effort="1" velocity="1"/></joint>"""


def _urdf(path, kinematics, prefix="", rail=False):
    """The URDF the UR description generates from a kinematics file."""
    groups = yaml.safe_load(kinematics.read_text())["kinematics"]
    fixed = [
        ("base_link", "base_link_inertia", "0 0 3.141592653589793"),
        ("wrist_3_link", "flange", "0 -1.5707963267948966 -1.5707963267948966"),
        ("flange", "tool0", "1.5707963267948966 0 1.5707963267948966"),
    ]
    links = ["base_link", "base_link_inertia", "flange", "tool0"]
    links += [child for *_, child in CHAIN]
    xml = [f'<link name="{prefix}{n}"/>' for n in links]
    if rail:
        xml += ['<link name="world"/>', RAIL.format(parent="world")]
        fixed.append(("rail", "base_link", "0 0 0"))
    for parent, child, rpy in fixed:
        parent = parent if parent == "rail" else prefix + parent
        xml.append(
            f'<joint name="{parent}-{child}" type="fixed"><parent link="{parent}"/>'
            f'<child link="{prefix}{child}"/><origin rpy="{rpy}"/></joint>'
        )
    for group, joint, parent, child in CHAIN:
        g = groups[group]
        xml.append(
            f'<joint name="{prefix}{joint}" type="revolute">'
            f'<parent link="{prefix}{parent}"/><child link="{prefix}{child}"/>'
            f'<origin xyz="{g["x"]!r} {g["y"]!r} {g["z"]!r}" '
            f'rpy="{g["roll"]!r} {g["pitch"]!r} {g["yaw"]!r}"/>'
            f'<axis xyz="0 0 1"/>'
            f'<limit lower="-6.28" upper="6.28" effort="1" velocity="1"/></joint>'
        )
    path.write_text(f'<robot name="ur">{"".join(xml)}</robot>')
    return path


class _Fit(BaseCalibration):
    """A solved calibration with chosen values; the export gate is real."""

    def cost_function(self, var):
        raise NotImplementedError

    def redistribute_parameters(self):
        frames = set(self._frame_param_names())
        return {
            n: {"value": float(v), "std_dev": 1e-5}
            for n, v in zip(self.calib_config["param_name"], self.var_)
            if n not in frames
        }


def _fit(urdf, corrections, calib_model="full_params", prefix=""):
    fit = _Fit.__new__(_Fit)
    fit.model = pin.buildModelFromUrdf(str(urdf))
    fit.data = fit.model.createData()
    names = FRAMES[:6] + list(corrections) + FRAMES[6:]
    frames = [0.4, -0.2, 0.9, 0.02, -0.01, 1.5, 0.01, 0.02, 0.24, 0.1, 0.0, 0.05]
    fit.calib_config = dict(
        calib_model=calib_model,
        param_name=names,
        actJoint_idx=[fit.model.getJointId(prefix + j) for j in JOINTS],
        config_idx=list(range(6)),
        start_frame="universe",
        end_frame=f"{prefix}wrist_3_link",
        NbMarkers=1,
        measurability=[True] * 6,
        calibration_index=6,
        known_baseframe=False,
        known_tipframe=False,
    )
    fit.var_ = np.r_[frames[:6], list(corrections.values()), frames[6:]]
    return fit


def _placements(prefix="", seed=0):
    rng = np.random.default_rng(seed)
    return {
        f"{p}_{prefix}{j}": float(v)
        for j in JOINTS
        for p, v in zip(PLACEMENT, rng.normal(0, [2e-3] * 3 + [5e-3] * 3))
    }


def _offsets(prefix=""):
    values = [0.01, -0.02, 0.015, 0.005, -0.03, 0.02]
    return {f"offsetRZ_{prefix}{j}": v for j, v in zip(JOINTS, values)}


@pytest.fixture
def nominal(tmp_path):
    path = tmp_path / "nominal_kinematics.yaml"
    path.write_text(NOMINAL)
    return path


def _groups(path):
    return yaml.safe_load(path.read_text())["kinematics"]


@pytest.mark.parametrize("prefix", ["", "left_"])
@pytest.mark.parametrize(
    "corrections, calib_model",
    [(_placements, "full_params"), (_offsets, "joint_offset")],
)
def test_generated_urdf_reproduces_the_calibrated_arm(
    tmp_path, nominal, corrections, calib_model, prefix
):
    urdf = _urdf(tmp_path / "nominal.urdf", nominal, prefix)
    fit = _fit(urdf, corrections(prefix), calib_model, prefix)
    out = tmp_path / "calibrated.yaml"
    export_ur_kinematics_yaml(fit, out, nominal_kinematics=nominal, tf_prefix=prefix)

    generated = _urdf(tmp_path / "generated.urdf", out, prefix)
    result = verify_calibration_export(
        fit,
        exported_urdf=generated,
        nominal_urdf=urdf,
        ur_kinematics=out,
        ur_tf_prefix=prefix,
        n_samples=100,
    )
    assert result.passed and result.n_samples == 100
    for check in (result.urdf, result.ur):  # the file itself, well below 1e-9
        assert check.max_position < 1e-11 and check.max_orientation < 1e-11
    nominal_check = verify_calibration_export(fit, exported_urdf=urdf)
    assert nominal_check.urdf.max_position > 1e-3  # the corrections matter


def test_complete_origins_next_to_the_input_values(tmp_path, nominal):
    """Not a difference, and the same rpy branch as the input."""
    fit = _fit(_urdf(tmp_path / "n.urdf", nominal), _placements())
    before = _groups(nominal)
    after = build_ur_kinematics(fit, nominal)["kinematics"]
    for group, *_ in CHAIN:
        assert list(after[group]) == list(before[group])
        for field, value in after[group].items():
            assert value != before[group][field]
            assert value == pytest.approx(before[group][field], abs=0.03)


def test_nominal_model_reproduces_the_input(tmp_path, nominal):
    corrections = dict.fromkeys(_placements(), 0.0)
    fit = _fit(_urdf(tmp_path / "n.urdf", nominal), corrections)
    out = tmp_path / "out.yaml"
    export_ur_kinematics_yaml(fit, out, nominal_kinematics=nominal)
    assert yaml.safe_load(out.read_text()) == yaml.safe_load(NOMINAL)


def test_one_correction_changes_one_group(tmp_path, nominal):
    fit = _fit(_urdf(tmp_path / "n.urdf", nominal), {"d_px_elbow_joint": 1e-3})
    before, after = _groups(nominal), build_ur_kinematics(fit, nominal)["kinematics"]
    assert after.pop("forearm")["x"] == pytest.approx(before.pop("forearm")["x"] + 1e-3)
    assert after == before


def test_hash_header_and_frames(tmp_path, nominal):
    fit = _fit(_urdf(tmp_path / "n.urdf", nominal), _placements())
    out = tmp_path / "out.yaml"
    path = export_ur_kinematics_yaml(
        fit, out, nominal_kinematics=nominal, header_comment="session A\n40 poses"
    )
    assert path == str(out)
    text = out.read_text()
    header = [line for line in text.splitlines() if line.startswith("#")]
    assert "Further calibration" in header[0]
    assert "nominal_kinematics.yaml" in header[1]
    assert header[-2:] == ["# session A", "# 40 poses"]
    data = yaml.safe_load(text)
    assert list(data) == ["kinematics"]
    # nothing about the base or measurement frames, which stay available
    assert set(data["kinematics"]) == {g for g, *_ in CHAIN} | {"hash"}
    assert data["kinematics"]["hash"] == "calib_5119701370761913513"
    assert set(fit.metrology_frames()) == set(FRAMES)


def test_input_file_is_required_and_kept(tmp_path, nominal):
    fit = _fit(_urdf(tmp_path / "n.urdf", nominal), _placements())
    out = tmp_path / "out.yaml"
    with pytest.raises(FileNotFoundError):
        export_ur_kinematics_yaml(fit, out, nominal_kinematics=tmp_path / "no.yaml")
    with pytest.raises(ValueError, match="overwrite"):
        export_ur_kinematics_yaml(fit, nominal, nominal_kinematics=nominal)
    assert not out.exists() and nominal.read_text() == NOMINAL


@pytest.mark.parametrize(
    "old, new, match",
    [
        ("  hash: calib_5119701370761913513\n", "", "hash"),
        ("x: -0.6127, ", "", "forearm"),
        ("z: 0.1807", "z: .nan", "shoulder"),
        ("z: 0.1807", "z: high", "shoulder"),
        ("kinematics:", "other:", "'kinematics' mapping"),
    ],
)
def test_incomplete_input_file(tmp_path, nominal, old, new, match):
    fit = _fit(_urdf(tmp_path / "n.urdf", nominal), _placements())
    bad = tmp_path / "bad.yaml"
    assert old in NOMINAL
    bad.write_text(NOMINAL.replace(old, new))
    with pytest.raises(ValueError, match=match):
        build_ur_kinematics(fit, bad)


def test_file_of_another_arm_is_refused(tmp_path, nominal):
    """A fit on the default URDF can't correct the robot's own file."""
    fit = _fit(_urdf(tmp_path / "n.urdf", nominal), _placements())
    factory = tmp_path / "factory.yaml"
    factory.write_text(NOMINAL.replace("x: -0.6127", "x: -0.6131"))
    with pytest.raises(ValueError, match="kinematics.forearm.*0.0004 m"):
        build_ur_kinematics(fit, factory)
    with pytest.raises(ValueError, match="tf_prefix='right_'"):
        build_ur_kinematics(fit, nominal, tf_prefix="right_")


def test_compliance_needs_consent(tmp_path, nominal):
    corrections = {**_placements(), "k_RZ_elbow_joint": 1e-4}
    fit = _fit(_urdf(tmp_path / "n.urdf", nominal), corrections)
    with pytest.raises(CalibrationError, match="k_RZ_elbow_joint"):
        build_ur_kinematics(fit, nominal)
    kept = build_ur_kinematics(fit, nominal, drop_unsupported=True)
    rigid = _fit(tmp_path / "n.urdf", _placements())
    assert kept == build_ur_kinematics(rigid, nominal)


def test_joint_outside_the_arm_needs_consent(tmp_path, nominal, caplog):
    urdf = _urdf(tmp_path / "rail.urdf", nominal, rail=True)
    fit = _fit(urdf, {**_placements(), "d_pz_rail_joint": 1e-3})
    with pytest.raises(ValueError, match="d_pz_rail_joint"):
        build_ur_kinematics(fit, nominal)
    with caplog.at_level("WARNING", logger="figaroh.tools.ur_kinematics_export"):
        kept = build_ur_kinematics(fit, nominal, drop_unsupported=True)
    assert "d_pz_rail_joint" in caplog.text
    assert kept == build_ur_kinematics(_fit(urdf, _placements()), nominal)


def test_export_leaves_the_fitted_model_alone(tmp_path, nominal):
    fit = _fit(_urdf(tmp_path / "n.urdf", nominal), _placements())
    before = fit.model.copy()
    build_ur_kinematics(fit, nominal)
    assert fit.model == before


def test_verification_reads_the_file(tmp_path, nominal):
    urdf = _urdf(tmp_path / "n.urdf", nominal)
    fit = _fit(urdf, _placements())
    out = tmp_path / "out.yaml"
    export_ur_kinematics_yaml(fit, out, nominal_kinematics=nominal)
    data = yaml.safe_load(out.read_text())
    data["kinematics"]["wrist_1"]["z"] += 1e-6
    out.write_text(yaml.safe_dump(data))
    result = verify_calibration_export(fit, nominal_urdf=urdf, ur_kinematics=out)
    assert not result.passed and result.urdf is None and result.pal is None
    assert result.ur.max_position == pytest.approx(1e-6, rel=1e-3)
    assert fit.stages[-1].status == "failed" and "ur" in fit.stages[-1].reason
    with pytest.raises(ValueError, match="nominal_urdf"):
        verify_calibration_export(fit, ur_kinematics=out)
    with pytest.raises(ValueError, match="left_shoulder_pan_joint"):
        verify_calibration_export(
            fit, nominal_urdf=urdf, ur_kinematics=out, ur_tf_prefix="left_"
        )
