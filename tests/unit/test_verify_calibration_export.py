"""Verify artifacts against a fit, including the mirrored offset from #283."""

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

try:
    import pinocchio as pin
except ImportError:
    pytest.skip("Pinocchio not available", allow_module_level=True)

from figaroh.tools.export_validation import verify_calibration_export
from figaroh.tools.urdf_exporter import export_urdf


URDF = """<robot name="chain">
  <link name="base"/><link name="arm"/><link name="tool"/>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="arm"/>
    <axis xyz="0 0 -1"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
  <joint name="tip" type="fixed">
    <parent link="arm"/><child link="tool"/>
    <origin xyz="0.5 0 0"/>
  </joint>
</robot>"""


@pytest.fixture
def chain(tmp_path):
    nominal = tmp_path / "nominal.urdf"
    nominal.write_text(URDF)
    model = pin.buildModelFromUrdf(str(nominal))
    cfg = dict(
        calib_model="joint_offset",
        param_name=["offsetRZ_j1"],
        actJoint_idx=[model.getJointId("j1")],
        start_frame="universe",
        end_frame="tool",
        NbMarkers=1,
        measurability=[True] * 3 + [False] * 3,
        calibration_index=3,
    )
    fit = SimpleNamespace(
        model=model,
        calib_config=cfg,
        var_=np.array([0.1]),
        metrology_frames=dict,
        require_exportable=lambda: None,
    )
    return fit, nominal


def _write_pal(path, corrections):
    data = {"robot_state_publisher": {"geometric_calibration": corrections}}
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("bad_urdf", [False, True])
@pytest.mark.parametrize("bad_pal", [False, True])
def test_mirrored_sign(chain, tmp_path, bad_urdf, bad_pal):
    fit, nominal = chain
    exported = export_urdf(
        str(nominal),
        {"offsetRZ_j1": -0.1 if bad_urdf else 0.1},
        output_path=str(tmp_path / "out.urdf"),
    )
    pal = _write_pal(tmp_path / "pal.yaml", {"j1_dyaw": 0.1 if bad_pal else -0.1})
    q = np.linspace(-1, 1, 5)[:, None]
    result = verify_calibration_export(
        fit,
        exported_urdf=exported,
        nominal_urdf=nominal,
        pal_yaml=pal,
        configurations=q,
    )
    assert result.passed == (not bad_urdf and not bad_pal)
    for check, bad in [(result.urdf, bad_urdf), (result.pal, bad_pal)]:
        assert check.max_position == pytest.approx(np.sin(0.1) if bad else 0.0)
        assert check.max_orientation == pytest.approx(0.2 if bad else 0.0)
    assert fit.stages[-1].status == ("ok" if result.passed else "failed")
    assert nominal.read_text() == URDF
    assert fit.calib_config["calibration_index"] == 3


def test_orientation_only_and_seed(chain):
    fit, nominal = chain
    fit.calib_config["end_frame"] = "arm"
    a, b = [
        verify_calibration_export(fit, exported_urdf=nominal, n_samples=4, seed=7)
        for _ in range(2)
    ]
    assert not a.passed and a.pal is None
    assert a.urdf.max_position == pytest.approx(0.0)
    assert a.urdf.max_orientation == pytest.approx(0.1)
    assert len(a.urdf.per_sample) == 4
    for x, y in zip(a.urdf.per_sample, b.urdf.per_sample):
        np.testing.assert_array_equal(x.q, y.q)


@pytest.mark.parametrize("q", [[], [[0, 0]], [[np.nan]]])
def test_bad_postures(chain, q):
    fit, nominal = chain
    with pytest.raises(ValueError, match="configurations"):
        verify_calibration_export(fit, exported_urdf=nominal, configurations=q)


def test_invalid_pal_cannot_leave_success(chain, tmp_path):
    fit, nominal = chain
    pal = _write_pal(tmp_path / "pal.yaml", {"j1_dyaw": -0.1})
    assert verify_calibration_export(fit, nominal_urdf=nominal, pal_yaml=pal).passed
    _write_pal(pal, {"missing_dyaw": -0.1})
    with pytest.raises(ValueError, match="missing_dyaw"):
        verify_calibration_export(fit, nominal_urdf=nominal, pal_yaml=pal)
    assert fit.stages[-1].status == "failed"
