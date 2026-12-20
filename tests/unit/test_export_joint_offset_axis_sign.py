"""Joint offsets are exported with the joint's axis sign.

A ``joint_offset`` parameter ``d`` on a joint is the configuration ``q + d``
about the joint's *own* axis (#205: ``calc_updated_fkm`` multiplies it by the
sign of the axis). Both exporters turn it into a change of the URDF
``<origin>``, which is expressed about the fixed +X/+Y/+Z axes, so for a joint
whose axis is a negative coordinate axis the exported value needs that same
sign. The reference here is the exporter's own contract, written without
either implementation: the reloaded model at ``q`` equals the nominal model at
``q + d``.
"""

import numpy as np
import pytest

try:
    import pinocchio as pin
except ImportError:
    pytest.skip("Pinocchio not available", allow_module_level=True)

from figaroh.tools.geometric_calibration_export import (
    build_geometric_calibration,
    export_geometric_calibration_yaml,
)
from figaroh.tools.urdf_exporter import export_urdf
from test_geometric_calibration_export import _bare_calibration, apply_pal_yaml

_URDF = """<?xml version="1.0"?>
<robot name="chain">
  <link name="world"/><link name="base"/><link name="l1"/><link name="l2"/>
  <link name="l3"/><link name="tool"/>
  <joint name="mount" type="fixed">
    <parent link="world"/><child link="base"/>
    <origin xyz="0 0 0.9" rpy="0 0 1.5707963267948966"/>
  </joint>
  <joint name="a_joint" type="revolute">
    <parent link="base"/><child link="l1"/>
    <origin xyz="0.1 0 0.2" rpy="0.3 0 0"/>
    <axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
  <joint name="b_joint" type="{kind}">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0.4 0" rpy="0.2 -0.1 0.4"/>
    {axis}<limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
  <joint name="c_joint" type="revolute">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0.3 0 0.05" rpy="0 0.1 0"/>
    <axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
  <joint name="tool_joint" type="fixed">
    <parent link="l3"/><child link="tool"/>
    <origin xyz="0.1 0.05 0.05" rpy="0 0 0"/>
  </joint>
</robot>
"""

_NAME = {"x": 0, "y": 1, "z": 2}
# (axis of b_joint as written, parameter that offsets it)
REVOLUTE = [
    ("1 0 0", "offsetRX_b_joint"),
    ("0 1 0", "offsetRY_b_joint"),
    ("0 0 1", "offsetRZ_b_joint"),
    ("-1 0 0", "offsetRX_b_joint"),
    ("0 -1 0", "offsetRY_b_joint"),
    ("0 0 -1", "offsetRZ_b_joint"),
]
PRISMATIC = [
    ("1 0 0", "offsetPX_b_joint"),
    ("-1 0 0", "offsetPX_b_joint"),
    ("0 -1 0", "offsetPY_b_joint"),
    ("0 0 -1", "offsetPZ_b_joint"),
]
OFFSET = 0.06
TOL = 1e-9  # the URDF writer keeps 12 significant digits


def _write(tmp_path, axis, kind="revolute"):
    path = tmp_path / "chain.urdf"
    path.write_text(_URDF.format(kind=kind, axis=f'<axis xyz="{axis}"/>'))
    return path


def _assert_shifted_configuration(nominal, reloaded, value):
    """``reloaded`` at q must equal ``nominal`` at q + value on b_joint."""
    shifted = pin.buildModelFromUrdf(str(nominal))
    reloaded = pin.buildModelFromUrdf(str(reloaded))
    b = shifted.joints[shifted.getJointId("b_joint")].idx_q
    fid = shifted.getFrameId("tool")
    sd, rd = shifted.createData(), reloaded.createData()
    for q in np.random.default_rng(0).uniform(-1.5, 1.5, (8, shifted.nq)):
        q_shifted = q.copy()
        q_shifted[b] += value
        pin.framesForwardKinematics(shifted, sd, q_shifted)
        pin.framesForwardKinematics(reloaded, rd, q)
        err = pin.log6(sd.oMf[fid].inverse() * rd.oMf[fid]).vector
        assert np.abs(err).max() < TOL


@pytest.mark.parametrize("axis,param", REVOLUTE + PRISMATIC)
class TestUrdfExport:
    def test_reload_equals_shifted_configuration(self, tmp_path, axis, param):
        kind = "prismatic" if "offsetP" in param else "revolute"
        nominal = _write(tmp_path, axis, kind)
        out = export_urdf(
            str(nominal), {param: OFFSET}, output_path=str(tmp_path / "out.urdf")
        )
        _assert_shifted_configuration(nominal, out, OFFSET)


@pytest.mark.parametrize("axis,param", REVOLUTE + PRISMATIC)
class TestPalYamlExport:
    def test_reload_equals_shifted_configuration(self, tmp_path, axis, param):
        kind = "prismatic" if "offsetP" in param else "revolute"
        nominal = _write(tmp_path, axis, kind)
        calib = _bare_calibration(
            {param: {"value": OFFSET, "std_dev": 1e-4}}, {"known_baseframe": True}
        )
        calib.model = pin.buildModelFromUrdf(str(nominal))
        gc = build_geometric_calibration(calib, nominal_urdf=str(nominal))[
            "robot_state_publisher"
        ]["geometric_calibration"]
        out = apply_pal_yaml(nominal, gc, tmp_path / "pal.urdf")
        _assert_shifted_configuration(nominal, out, OFFSET)

    def test_axis_is_read_from_the_model_without_a_urdf(self, tmp_path, axis, param):
        """Without ``nominal_urdf`` the origin, and so the axis, come from the
        calibrator's model. Nothing is merged ahead of ``b_joint``, so its
        origin is the one in the URDF and the same reload check applies."""
        kind = "prismatic" if "offsetP" in param else "revolute"
        nominal = _write(tmp_path, axis, kind)
        calib = _bare_calibration(
            {param: {"value": OFFSET, "std_dev": 1e-4}}, {"known_baseframe": True}
        )
        calib.model = pin.buildModelFromUrdf(str(nominal))
        gc = build_geometric_calibration(calib)["robot_state_publisher"][
            "geometric_calibration"
        ]
        out = apply_pal_yaml(nominal, gc, tmp_path / "pal.urdf")
        _assert_shifted_configuration(nominal, out, OFFSET)


@pytest.mark.parametrize("axis,param", REVOLUTE + PRISMATIC)
def test_sign_rule_matches_the_calibration(tmp_path, axis, param):
    """The exporters and ``calc_updated_fkm`` must apply one rule."""
    from figaroh.calibration.calibration_tools import _axis_sign
    from figaroh.calibration.parameter import JOINT_OFFSETTPL
    from figaroh.tools.urdf_exporter import _joint_axis, _joint_offset_axis_sign

    kind = "prismatic" if "offsetP" in param else "revolute"
    nominal = _write(tmp_path, axis, kind)
    idx = JOINT_OFFSETTPL.index(param.rsplit("_b_joint", 1)[0])
    model = pin.buildModelFromUrdf(str(nominal))
    import xml.etree.ElementTree as ET

    joint = next(
        j
        for j in ET.parse(str(nominal)).getroot().iter("joint")
        if j.get("name") == "b_joint"
    )
    assert _joint_offset_axis_sign(_joint_axis(joint), idx) == _axis_sign(
        model, model.getJointId("b_joint"), idx
    )


@pytest.mark.parametrize(
    "kind,axis,param",
    [
        ("revolute", "0.6 0.8 0", "offsetRY_b_joint"),
        ("revolute", "0 0.6 -0.8", "offsetRZ_b_joint"),
        ("prismatic", "0.6 0.8 0", "offsetPX_b_joint"),
        ("prismatic", "0 0.6 -0.8", "offsetPZ_b_joint"),
        ("revolute", "0.6 0.8 0", "offsetRevoluteUnaligned_b_joint"),
        ("prismatic", "0.6 0.8 0", "offsetPrismaticUnaligned_b_joint"),
    ],
)
class TestTiltedJointOffsetsRejected:
    def test_urdf(self, tmp_path, kind, axis, param):
        nominal = _write(tmp_path, axis, kind)
        output = tmp_path / "out.urdf"
        with pytest.raises(ValueError, match="b_joint.*not a coordinate axis"):
            export_urdf(str(nominal), {param: OFFSET}, output_path=str(output))
        assert not output.exists()

    @pytest.mark.parametrize("with_urdf", [True, False])
    def test_pal(self, tmp_path, kind, axis, param, with_urdf):
        nominal = _write(tmp_path, axis, kind)
        calib = _bare_calibration(
            {param: {"value": OFFSET, "std_dev": 1e-4}}, {"known_baseframe": True}
        )
        calib.model = pin.buildModelFromUrdf(str(nominal))
        output = tmp_path / "out.yaml"
        output.write_text("existing")
        with pytest.raises(ValueError, match="b_joint.*not a coordinate axis"):
            export_geometric_calibration_yaml(
                calib, str(output), nominal_urdf=str(nominal) if with_urdf else None
            )
        assert output.read_text() == "existing"


def test_tilted_joint_allows_placement_and_filtered_pal_offset(tmp_path):
    nominal = _write(tmp_path, "0.6 0.8 0")
    placement = "d_px_b_joint"
    output = export_urdf(
        str(nominal), {placement: OFFSET}, output_path=str(tmp_path / "out.urdf")
    )
    calib = _bare_calibration(
        {
            placement: {"value": OFFSET, "std_dev": 1e-4},
            "offsetRY_b_joint": {"value": OFFSET, "std_dev": 1.0},
        },
        {"known_baseframe": True},
    )
    gc = build_geometric_calibration(calib, nominal_urdf=str(nominal), min_sigma=2.0)
    corrections = gc["robot_state_publisher"]["geometric_calibration"]
    assert corrections
    pal = apply_pal_yaml(nominal, corrections, tmp_path / "pal.urdf")
    _assert_shifted_configuration(output, pal, 0.0)


@pytest.mark.parametrize("axis", [[0, 0, 0], [np.nan, 0, 0], [1, 0]])
def test_invalid_offset_axis(axis):
    from figaroh.tools.urdf_exporter import _joint_offset_axis_sign

    with pytest.raises(ValueError, match="invalid axis.*b_joint"):
        _joint_offset_axis_sign(axis, 3, joint_name="b_joint")


def test_axis_sign_uses_normalized_direction():
    from figaroh.tools.urdf_exporter import _joint_offset_axis_sign

    assert _joint_offset_axis_sign([1e-8, 0, -2], 5) == -1.0
    with pytest.raises(ValueError, match="not a coordinate axis"):
        _joint_offset_axis_sign([1, 1, 0], 3)


class TestOtherCoordinateAxesUnchanged:
    def test_value_is_written_unchanged(self, tmp_path):
        axis, param = "0 0 -1", "offsetRX_b_joint"
        from figaroh.tools.urdf_exporter import _joint_axis, _joint_offset_axis_sign
        from figaroh.calibration.parameter import JOINT_OFFSETTPL

        nominal = _write(tmp_path, axis)
        idx = JOINT_OFFSETTPL.index(param.rsplit("_b_joint", 1)[0])
        import xml.etree.ElementTree as ET

        joint = next(
            j
            for j in ET.parse(str(nominal)).getroot().iter("joint")
            if j.get("name") == "b_joint"
        )
        assert _joint_offset_axis_sign(_joint_axis(joint), idx) == 1.0
        # and the export itself does not raise
        export_urdf(
            str(nominal), {param: OFFSET}, output_path=str(tmp_path / "out.urdf")
        )


class TestAlignedJointsAreUnchanged:
    """A default axis (URDF: ``1 0 0``) keeps the sign +1, as the positive
    coordinate axes already covered above do."""

    def test_missing_axis_element_defaults_to_x(self, tmp_path):
        path = tmp_path / "chain.urdf"
        path.write_text(_URDF.format(kind="revolute", axis=""))
        out = export_urdf(
            str(path),
            {"offsetRX_b_joint": OFFSET},
            output_path=str(tmp_path / "out.urdf"),
        )
        _assert_shifted_configuration(path, out, OFFSET)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
