"""The unit of a joint's motion, as the result file states it (#302)."""

from types import SimpleNamespace

import numpy as np
import pytest

pin = pytest.importorskip("pinocchio")

from figaroh.results import _common  # noqa: E402


def test_units_of_revolute_and_prismatic_joints():
    model = pin.Model()
    parent = 0
    for name, joint in (
        ("turn", pin.JointModelRX()),
        ("slide", pin.JointModelPZ()),
        ("wheel", pin.JointModelRUBZ()),
        ("rail", pin.JointModelPrismaticUnaligned(np.array([0.6, 0.0, 0.8]))),
    ):
        parent = model.addJoint(parent, joint, pin.SE3.Random(), name)
    units = {n: _common.joint_motion(model, n) for n in list(model.names)[1:]}
    assert units == {"turn": "rad", "slide": "m", "wheel": "rad", "rail": "m"}


def test_the_joint_gets_the_whole_configuration(monkeypatch):
    # JointModel.calc() reads q at the joint's idx_q without a bounds check:
    # with only the joint's own part it read past the array and could crash.
    seen = []
    joint = SimpleNamespace(
        idx_q=4,
        nq=1,
        createData=lambda: SimpleNamespace(S=np.eye(6)[:, 5:]),
        calc=lambda data, q: seen.append(len(q)),
    )
    model = SimpleNamespace(getJointId=lambda name: 0, joints=[joint])
    monkeypatch.setattr(_common.pin, "neutral", lambda m: np.zeros(7))
    assert _common.joint_motion(model, "j") == "rad"
    assert seen == [7]
