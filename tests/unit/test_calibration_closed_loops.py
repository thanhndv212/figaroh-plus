# Copyright [2021-2026] Thanh Nguyen

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration and data loading of ``kinematics.closed_loops`` (#299).

An invented planar four-bar, loaded from a URDF cut at the rocker's tip.
"""

import copy
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pinocchio as pin
import pytest
import yaml

from figaroh.calibration.base_calibration import BaseCalibration
from figaroh.calibration.calibration_tools import calc_updated_fkm
from figaroh.calibration.closed_loops import parse_closed_loops
from figaroh.optimal.base_optimal_calibration import BaseOptimalCalibration
from figaroh.utils.error_handling import CalibrationError, ConfigurationError

POSE = ["x1", "y1", "z1", "phix1", "phiy1", "phiz1"]
LENGTHS = {"crank": 0.3, "coupler": 0.5, "rocker": 0.3, "ground": 0.5}


def _urdf(rocker="revolute"):
    def joint(name, kind, parent, child, x):
        limit = '<limit lower="-3" upper="3" effort="1" velocity="1"/>'
        return (
            f'<joint name="{name}" type="{kind}"><parent link="{parent}"/>'
            f'<child link="{child}"/><origin xyz="{x} 0 0"/><axis xyz="0 0 1"/>'
            f'{limit if kind == "revolute" else ""}</joint>'
        )

    links = ["ground", "crank_l", "coupler_l", "rocker_l", "tip_a", "tip_b", "marker"]
    return (
        '<robot name="four_bar">'
        + "".join(f'<link name="{n}"/>' for n in links)
        + joint("crank", "revolute", "ground", "crank_l", 0)
        + joint("coupler", "revolute", "crank_l", "coupler_l", LENGTHS["crank"])
        + joint("rocker", rocker, "ground", "rocker_l", LENGTHS["ground"])
        + joint("fix_a", "fixed", "rocker_l", "tip_a", LENGTHS["rocker"])
        + joint("fix_b", "fixed", "coupler_l", "tip_b", LENGTHS["coupler"])
        + joint("fix_m", "fixed", "coupler_l", "marker", 0.25)
        + "</robot>"
    )


def _robot(rocker="revolute"):
    model = pin.buildModelFromXML(_urdf(rocker))
    return SimpleNamespace(model=model, data=model.createData(), q0=pin.neutral(model))


def _config(crank=1.0):
    return {
        "robot": {"name": "four_bar"},
        "tasks": {
            "calibration": {
                "type": "kinematic_calibration",
                "joints": {"active_joints": ["crank"]},
                "kinematics": {
                    "tool_frame": "marker",
                    "closed_loops": {
                        "reference_posture": {
                            "crank": crank,
                            "coupler": -crank,
                            "rocker": crank,
                        },
                        "loops": [
                            {
                                "name": "bar",
                                "frame_a": "tip_a",
                                "frame_b": "tip_b",
                                "axes": ["x", "y"],
                            }
                        ],
                    },
                },
                "measurements": {"markers": [{"measurable_dof": [True] * 6}]},
                "parameters": {},
                "data": {"source_file": "data.csv"},
            }
        },
    }


def _csv(path, angles):
    # the coupler of this parallelogram moves without turning
    data = pd.DataFrame(np.zeros((len(angles), 6)), columns=POSE)
    data["x1"] = LENGTHS["crank"] * np.cos(angles) + 0.25
    data["y1"] = LENGTHS["crank"] * np.sin(angles)
    data["crank"] = angles
    data.to_csv(path, index=False)
    return str(path)


def _calibrator(
    tmp_path, angles=(0.8, 1.2), config=None, validation=None, robot=None, **kwargs
):
    config = config or _config()
    data = config["tasks"]["calibration"]["data"]
    data["source_file"] = _csv(tmp_path / "data.csv", angles)
    if validation is not None:
        data["validation_data_file"] = _csv(tmp_path / "val.csv", validation)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    cls = kwargs.pop("cls", BaseCalibration)
    return cls(robot or _robot(), str(path), **kwargs)


def _angles(model, q):
    """Joint angles, whether a joint is stored as an angle or as cos, sin."""
    out = []
    for joint in list(model.joints)[1:]:
        v = q[:, joint.idx_q : joint.idx_q + joint.nq]
        out.append(v[:, 0] if joint.nq == 1 else np.arctan2(v[:, 1], v[:, 0]))
    names = list(model.names)[1:]
    return dict(zip(names, out))


@pytest.mark.parametrize("rocker", ["revolute", "continuous"])
def test_passive_joints_are_solved(tmp_path, rocker):
    angles = np.array([0.8, 2.2, 1.2])
    calib = _calibrator(tmp_path, angles, robot=_robot(rocker), validation=[0.9, 1.6])
    calib.load_data_set()
    for q, crank in ((calib.q_measured, angles), (calib._q_val, [0.9, 1.6])):
        found = _angles(calib.model, q)
        np.testing.assert_allclose(found["crank"], crank, atol=1e-12)
        np.testing.assert_allclose(found["coupler"], -np.array(crank), atol=1e-9)
        np.testing.assert_allclose(found["rocker"], crank, atol=1e-9)
    stage = calib.stages[0]
    assert stage.status == "ok" and "loops closed" in stage.reason
    # sin(2.2) / sin(1.0): regularity of a parallelogram goes with its area
    assert 0.2 < stage.metrics["smallest_loop_regularity"]["value"] <= 1.0


def test_coupled_reading(tmp_path):
    config = _config()
    table = config["tasks"]["calibration"]["kinematics"]["closed_loops"]
    table["couplings"] = {"crank": {"joint": "rocker", "ratio": -0.15}}
    calib = _calibrator(tmp_path, [1.38], config)
    calib.load_data_set()
    np.testing.assert_allclose(
        [v[0] for v in _angles(calib.model, calib.q_measured).values()],
        [1.2 if n != "coupler" else -1.2 for n in list(calib.model.names)[1:]],
        atol=1e-9,
    )


def test_unusable_postures_name_their_rows(tmp_path):
    # rows 1 and 4 are nearly flat; row 0 is removed, so an index into the
    # remaining postures would name 0 and 3
    angles = [0.02, 0.05, 0.9, 1.0, 0.01, 1.3]
    calib = _calibrator(tmp_path, angles, del_list=[0])
    with pytest.raises(CalibrationError) as error:
        calib.load_data_set()
    text = str(error.value)
    assert "CSV rows [1, 4]" in text and "del_list" in text
    assert "row 1: " in text and "singular" in text and "No posture" not in text
    assert calib.stages[0].status == "failed"

    calib = _calibrator(tmp_path, angles, del_list=[0, 1, 4])
    calib.load_data_set()
    np.testing.assert_allclose(
        _angles(calib.model, calib.q_measured)["crank"], [0.9, 1.0, 1.3]
    )


def test_many_unusable_postures(tmp_path):
    calib = _calibrator(tmp_path, [0.01] * 12)
    with pytest.raises(CalibrationError) as error:
        calib.load_data_set()
    text = str(error.value)
    assert str(list(range(12))) in text
    assert "row 9: " in text and "row 10: " not in text and "and 2 more" in text
    assert "No posture can be used" in text


def test_unusable_validation_posture_is_an_error(tmp_path):
    calib = _calibrator(tmp_path, validation=[1.0, 0.01])
    with pytest.raises(CalibrationError, match=r"val\.csv.*rows \[1\].*remove them"):
        calib.load_data_set()


@pytest.mark.parametrize("crank, warned", [(1.0, False), (0.1, True)])
def test_nearly_singular_reference_warns(tmp_path, caplog, crank, warned):
    calib = _calibrator(tmp_path, [1.0, 1.5, 2.0], _config(crank))
    with caplog.at_level(logging.WARNING):
        calib.load_data_set()
    found = [r for r in caplog.records if "reference_posture is nearly" in r.message]
    assert bool(found) == warned


def test_open_chain_functions_refuse(tmp_path):
    calib = _calibrator(tmp_path)
    calib.load_data_set()
    with pytest.raises(CalibrationError, match="calc_updated_fkm"):
        calc_updated_fkm(
            calib.model, calib.data, [], calib.q_measured, calib.calib_config
        )
    with pytest.raises(CalibrationError, match="optimal calibration does not"):
        _calibrator(tmp_path, cls=BaseOptimalCalibration)


def test_unsolvable_mechanism_is_refused_when_loading_the_config(tmp_path):
    config = _config()
    loops = config["tasks"]["calibration"]["kinematics"]["closed_loops"]["loops"]
    loops[0]["axes"] = ["x", "y", "z"]
    with pytest.raises(CalibrationError, match="3 equations for 2 passive"):
        _calibrator(tmp_path, config=config)


def _parse(path, value):
    task = copy.deepcopy(_config()["tasks"]["calibration"])
    *parents, key = path.split(".")
    node = task
    for p in parents:
        node = node[int(p)] if isinstance(node, list) else node.setdefault(p, {})
    if value is KeyError:
        del node[key]
    else:
        node[key] = value
    return parse_closed_loops(task, _robot().model)


LOOPS = "kinematics.closed_loops"


@pytest.mark.parametrize(
    "path, value, message",
    [
        (LOOPS, [], "must be a mapping"),
        (LOOPS, {}, "missing keys"),
        (f"{LOOPS}.typo", 1, r"unknown keys \['typo'\]"),
        (f"{LOOPS}.parameter", ["d_px_crank"], "unknown keys"),
        (f"{LOOPS}.loops", [], "list of loops"),
        (f"{LOOPS}.loops.0.frame_a", "nowhere", "frame_a: unknown frame 'nowhere'"),
        (f"{LOOPS}.loops.0.axes", ["x", "x"], "distinct axes"),
        (f"{LOOPS}.loops.0.axes", ["w"], "distinct axes"),
        (f"{LOOPS}.loops.0.axes", KeyError, "missing keys"),
        (f"{LOOPS}.reference_posture", None, "must map joints"),
        (f"{LOOPS}.reference_posture.elbow", 1.0, "unknown joint 'elbow'"),
        (f"{LOOPS}.reference_posture.crank", [1, 2], "needs 1 values, got 2"),
        (f"{LOOPS}.reference_posture.crank", "far", "finite numbers"),
        (f"{LOOPS}.couplings", {"rocker": {"joint": "coupler", "ratio": 1}}, "active"),
        (f"{LOOPS}.couplings", {"crank": {"joint": "no", "ratio": 1}}, "unknown joint"),
        (f"{LOOPS}.couplings", {"crank": {"joint": "rocker"}}, "missing keys"),
        (
            f"{LOOPS}.couplings",
            {"crank": {"joint": "rocker", "ratio": None}},
            "finite numbers",
        ),
        ("joints.active_joints", ["crank", "cruank"], "unknown joint 'cruank'"),
        ("joints.active_joints", [], "list of measured joints"),
        ("parameters.calibration_level", "joint_offset", "joint_offset"),
        ("parameters.include_non_geometric", True, "joint compliance"),
        ("measurements.payloads", {"a": {}}, "payloads"),
        ("measurements.sessions", {"per_session": ["base"]}, "sessions"),
        ("measurements.markers", [{}, {}], "several markers"),
        ("measurements.markers", [{"measurable_dof": [False] * 6}], "measurable"),
        ("eye_hand", {"enabled": True}, "eye-hand"),
        ("kinematics.base_frame", "crank_l", "base_frame"),
        ("kinematics.free_flying_base", True, "free_flying_base"),
    ],
)
def test_wrong_configuration(path, value, message):
    with pytest.raises(ConfigurationError, match=message):
        _parse(path, value)


def test_repeated_loop_name():
    loop = _config()["tasks"]["calibration"]["kinematics"]["closed_loops"]["loops"][0]
    with pytest.raises(ConfigurationError, match="used twice"):
        _parse(f"{LOOPS}.loops", [loop, loop])


def test_absent_section_is_an_open_chain():
    assert _parse(LOOPS, KeyError) is None


def test_axes_belong_to_frame_a():
    model = _robot().model
    parsed = _parse(f"{LOOPS}.loops.0.axes", ["y", "rz"])
    ids = [model.getFrameId(name) for name in ("tip_a", "tip_b")]
    assert parsed["loops"] == [("bar", *ids, [1, 5])]
    assert parsed["measured"] == [model.getJointId("crank")]


def test_the_documented_example_loads(tmp_path):
    page = Path(__file__).parents[2] / "docs/source/concepts/closed_loops.md"
    example = yaml.safe_load(page.read_text().split("```yaml\n")[1].split("```")[0])
    config = _config()
    task = config["tasks"]["calibration"]
    documented = example["tasks"]["calibration"]
    task["joints"], task["kinematics"] = documented["joints"], documented["kinematics"]
    calib = _calibrator(tmp_path, config=config)
    calib.load_data_set()
    rocker = _angles(calib.model, calib.q_measured)["rocker"]
    np.testing.assert_allclose(rocker, [0.8, 1.2], atol=1e-9)
