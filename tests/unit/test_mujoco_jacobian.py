"""MuJoCo Jacobian: several joints, same reference frame as Pinocchio (#312)."""

import numpy as np
import pinocchio as pin
import pytest

from figaroh.backends.mujoco import MUJOCO_AVAILABLE, MuJoCoBackend
from figaroh.backends.pinocchio import PinocchioBackend

pytestmark = pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")

_BODY = (
    '<inertial><mass value="1"/><inertia ixx="1" ixy="0" ixz="0" '
    'iyy="1" iyz="0" izz="1"/></inertial>'
)
_LIMIT = '<limit lower="-3" upper="3" effort="9" velocity="9"/>'

# Revolute joints about different axes with rotated origins, and a prismatic
# one: the frame axes then differ from the world axes at every posture.
URDF = f"""<robot name="r">
<link name="base">{_BODY}</link><link name="l1">{_BODY}</link>
<link name="l2">{_BODY}</link><link name="tool">{_BODY}</link>
<joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>
  <origin xyz="0 0 0.1" rpy="0.3 0 0"/><axis xyz="0 0 1"/>{_LIMIT}</joint>
<joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/>
  <origin xyz="0.3 0 0" rpy="0 -0.2 0.5"/><axis xyz="0 1 0"/>{_LIMIT}</joint>
<joint name="j3" type="prismatic"><parent link="l2"/><child link="tool"/>
  <origin xyz="0 0.2 0.1" rpy="0.1 0.4 0"/><axis xyz="1 0 0"/>{_LIMIT}</joint>
</robot>"""

# The same kind of chain in MJCF, with a site turned and moved off its body.
MJCF = """<mujoco><worldbody><body name="l1" pos="0 0 0.1">
  <joint name="j1" axis="0 0 1"/><geom size="0.05" mass="1"/>
  <body name="l2" pos="0.3 0 0"><joint name="j2" axis="0 1 0"/>
    <geom size="0.05" mass="1"/>
    <site name="tcp" pos="0.1 0.05 0.2" quat="0.8 0.6 0 0"/>
  </body></body></worldbody></mujoco>"""

POSTURES = [
    np.array([0.5, 0.2, 0.1]),
    np.array([-1.1, 0.9, -0.3]),
    np.zeros(3),
]


@pytest.mark.parametrize("q", POSTURES)
@pytest.mark.parametrize("frame", ["l1", "l2", "tool"])
def test_jacobian_matches_pinocchio(tmp_path, q, frame):
    path = tmp_path / "robot.urdf"
    path.write_text(URDF)
    expected = PinocchioBackend(str(path)).compute_jacobian(q, frame)
    got = MuJoCoBackend(str(path)).compute_jacobian(q, frame)
    assert got.shape == (6, 3)
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_site_jacobian_is_the_velocity_in_the_site_frame(tmp_path):
    """Central differences of the site pose; the site axes are not its body's."""
    path = tmp_path / "robot.xml"
    path.write_text(MJCF)
    backend = MuJoCoBackend(str(path))
    site = backend.model.site("tcp").id

    def pose(q):
        backend.compute_forward_kinematics(q)
        rotation = backend.data.site_xmat[site].reshape(3, 3).copy()
        return pin.SE3(rotation, backend.data.site_xpos[site].copy())

    q, eps = np.array([0.5, 0.2]), 1e-5
    expected = np.zeros((6, 2))
    for j in range(2):
        step = eps * np.eye(2)[j]
        # body velocity: log of the relative motion, in the site's own frame
        moved = pose(q - step).actInv(pose(q + step))
        expected[:, j] = pin.log6(moved).vector / (2 * eps)
    np.testing.assert_allclose(backend.compute_jacobian(q, "tcp"), expected, atol=1e-8)


def test_unknown_frame_is_an_error(tmp_path):
    path = tmp_path / "robot.urdf"
    path.write_text(URDF)
    with pytest.raises(ValueError, match="not found"):
        MuJoCoBackend(str(path)).compute_jacobian(np.zeros(3), "nowhere")
