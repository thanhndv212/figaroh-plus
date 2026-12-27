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


"""Synthetic mechanisms for the internal loop solver."""

import numpy as np
import pinocchio as pin
import pytest

from figaroh.calibration._loop_solver import LoopError, LoopSolver


def offset(x):
    return pin.SE3(np.eye(3), np.array([x, 0.0, 0.0]))


def frame(model, name, joint, x=0.0):
    return model.addFrame(pin.Frame(name, joint, 0, offset(x), pin.OP_FRAME))


def linkage(axes=(0, 1), coupling=None):
    """Parallelogram with known angles (a, -a, a) on one assembly."""
    m = pin.Model()
    m.addJoint(0, pin.JointModelRZ(), offset(0), "crank")
    m.addJoint(1, pin.JointModelRZ(), offset(0.3), "coupler")
    m.addJoint(0, pin.JointModelRZ(), offset(0.5), "rocker")
    a = frame(m, "a", 3, 0.3)
    b = frame(m, "b", 2, 0.5)
    frame(m, "marker", 2, 0.25)
    return LoopSolver(m, [("bar", a, b, axes)], [1], coupling)


def test_tracking_and_singularity():
    solver = linkage()
    with pytest.raises(LoopError, match="reference"):
        solver.follow([1])
    with pytest.raises(LoopError, match="rank 1 of 2"):
        solver.set_reference(np.zeros(3))
    with pytest.raises(LoopError, match="nearly close"):
        solver.set_reference([1, 0, 0])
    solver.set_reference([1, -0.99, 1])
    for angle in [2.4, 0.7, 2.4]:
        q, quality, problem = solver.follow([angle])
        assert problem is None and quality > 0.2
        np.testing.assert_allclose(q, [angle, -angle, angle], atol=1e-10, rtol=0)
        assert np.max(np.abs(solver.error(q))) < 1e-11
    q, ratio, problem = solver.follow([0.01])
    assert q is None and ratio < 0.2 and "singular" in problem
    assert not solver.quality(np.array([-1.0, 1.0, -1.0]))[1]
    with pytest.raises(LoopError, match="finite"):
        solver.follow([np.nan])
    solver.model.frames[2].placement = offset(3.0)
    assert solver.close(solver.reference) is None


@pytest.mark.parametrize("axes", [[0], [0, 1, 2]])
def test_wrong_dimensions(axes):
    with pytest.raises(LoopError, match=f"{len(axes)} equations for 2 passive"):
        linkage(axes)


def test_invalid_inputs():
    with pytest.raises(LoopError, match="axis"):
        linkage([0, 0])
    with pytest.raises(LoopError, match="passive"):
        linkage(coupling={1: (1, 0.1)})
    with pytest.raises(LoopError, match="normalized"):
        linkage().close([1, 2])


def test_implicit_derivatives():
    solver = linkage(coupling={1: (3, -0.15)})
    solver.set_reference([1.0, -1.0, 1.0])
    q, _, problem = solver.follow([1.38])
    assert problem is None
    np.testing.assert_allclose(q, [1.2, -1.2, 1.2])
    m = solver.model
    marker = m.getFrameId("marker")
    joint = np.eye(6)[:, [0, 5]]
    tip = np.eye(6)[:, [1, 0]]
    geometry, sensor = solver.frame_derivatives(q, marker, {2: joint}, {1: tip})
    solver.update(q)
    origin = solver.data.oMf[marker].copy()

    def pose(dx, dr):
        m.jointPlacements[2] = offset(0.3) * pin.exp6(joint @ dx)
        m.frames[1].placement = offset(0.3) * pin.exp6(tip @ dx)
        closed = solver.close(solver.with_readings(q, np.array([1.38 + dr])))
        solver.update(closed)
        return pin.log6(origin.actInv(solver.data.oMf[marker])).vector.copy()

    for col, delta in zip(np.hstack([geometry, sensor]).T, np.eye(3) * 1e-6):
        diff = pose(delta[:2], delta[2]) - pose(-delta[:2], -delta[2])
        np.testing.assert_allclose(col, diff / 2e-6, atol=2e-8, rtol=0)


def test_rigid_loop():
    m = pin.Model()
    m.addJoint(0, pin.JointModelFreeFlyer(), offset(0), "floating")
    m.addJoint(0, pin.JointModelRZ(), offset(0), "motor")
    a, b = frame(m, "a", 1), frame(m, "b", 2, 0.5)
    solver = LoopSolver(m, [("weld", a, b, range(6))], [2])
    q = pin.neutral(m)
    q[0] = 0.5
    solver.set_reference(q)
    closed, _, problem = solver.follow([0.8])
    assert problem is None
    np.testing.assert_allclose(
        closed[:2], 0.5 * np.array([np.cos(0.8), np.sin(0.8)]), atol=1e-10
    )
    _, sensor = solver.frame_derivatives(closed, a, {}, {})
    np.testing.assert_allclose(sensor[:, 0], [0, 0.5, 0, 0, 0, 1], atol=1e-10)
    for angle in [2.3e-8, 0.3]:
        displaced = pin.integrate(m, q, np.array([0, 0.1, 0, angle, 0, 0, 0]))
        J = solver.jacobian(displaced)
        for col, d in zip(J.T, np.eye(m.nv) * 1e-6):
            diff = solver.error(pin.integrate(m, displaced, d)) - solver.error(
                pin.integrate(m, displaced, -d)
            )
            np.testing.assert_allclose(col, diff / 2e-6, atol=1e-8, rtol=0)


def test_point_loop_against_pinocchio():
    m = pin.Model()
    for i, kind in enumerate([pin.JointModelPX, pin.JointModelPY, pin.JointModelPZ]):
        m.addJoint(i, kind(), offset(0), str(i))
    m.addJoint(0, pin.JointModelRZ(), offset(0), "motor")
    a, b = frame(m, "a", 4, 0.3), frame(m, "b", 3)
    solver = LoopSolver(m, [("point", a, b, range(3))], [4])
    solver.set_reference([0.3, 0, 0, 0])
    q, _, problem = solver.follow([0.9])
    assert problem is None
    J = solver.jacobian(q)
    c = pin.RigidConstraintModel(
        pin.ContactType.CONTACT_3D, m, 4, offset(0.3), 3, offset(0), pin.LOCAL
    )
    data = c.createData()
    if hasattr(c, "calc"):
        c.calc(m, solver.data, data)
    reference = pin.getConstraintsJacobian(m, solver.data, [c], [data])
    np.testing.assert_allclose(J, -np.asarray(reference), atol=1e-10)


def test_multiple_loops_on_one_serial_chain():
    m = pin.Model()
    m.addJoint(0, pin.JointModelRZ(), offset(0), "base")
    loops = []
    parent = 1
    for i in range(2):
        crank = m.addJoint(parent, pin.JointModelRZ(), offset(0), f"crank{i}")
        bar = m.addJoint(crank, pin.JointModelRZ(), offset(0.3), f"bar{i}")
        rocker = m.addJoint(parent, pin.JointModelRZ(), offset(0.5), f"rocker{i}")
        loops.append(
            (
                str(i),
                frame(m, f"a{i}", rocker, 0.3),
                frame(m, f"b{i}", bar, 0.5),
                [0, 1],
            )
        )
        parent = rocker
    solver = LoopSolver(m, loops, [1, 2, 5])
    solver.set_reference([0, 1, -1, 1, 1, -1, 1])
    q, _, problem = solver.follow([0.4, 0.8, 1.3])
    assert problem is None
    np.testing.assert_allclose(
        q, [0.4, 0.8, -0.8, 0.8, 1.3, -1.3, 1.3], atol=1e-10, rtol=0
    )
