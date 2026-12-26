"""The first waypoint of a trajectory is one the robot can rest at (#327)."""

import logging
from types import SimpleNamespace

import numpy as np
import pinocchio as pin
import pytest

from figaroh.optimal.base_optimal_trajectory import BaseOptimalTrajectory
from figaroh.utils.cubic_spline import CubicSpline, WaypointsGeneration

N_WPS = 4


class _Trajectory(BaseOptimalTrajectory):
    """Only what drawing the waypoints needs, on a sample manipulator."""

    def __init__(self, seed, clear=lambda q0: True, effort=1e6):
        model = pin.buildSampleModelManipulator()
        model.effortLimit[:] = effort
        self.robot = SimpleNamespace(
            model=model,
            data=model.createData(),
            q0=pin.neutral(model),
            v0=np.zeros(model.nv),
        )
        joints = list(model.names[1:4])
        self.rng = np.random.default_rng(seed)
        self.logger = logging.getLogger("test.first_waypoint")
        self.trajectory_config = {
            "n_wps": N_WPS,
            "t_s": 2.0,
            "freq": 10,
            "max_attempts": 50,
        }
        self.CB = CubicSpline(self.robot, N_WPS, joints)
        self.WP = WaypointsGeneration(self.robot, N_WPS, joints, rng=self.rng)
        self.WP.gen_rand_pool(np.full((3, len(joints)), 0.1))
        self.checked = []

        def trajectory_clear(tps, wps, vel_wps, acc_wps):
            self.checked.append(np.array(wps))
            return clear(wps[0, 0])

        self.constraint_manager = SimpleNamespace(trajectory_clear=trajectory_clear)

    def create_ipopt_problem(self, *args):
        raise NotImplementedError


def _plain_draw(seed):
    """The unchecked draw used up to 1.4.0."""
    trajectory = _Trajectory(seed)
    pool, rng = trajectory.WP.pool_q, trajectory.rng
    return np.array([rng.choice(pool[:, i], 1)[0] for i in range(pool.shape[1])])


def _seed_with_first_joint(positive):
    return next(s for s in range(50) if (_plain_draw(s)[0] > 0) == positive)


def test_feasible_first_draw_is_kept():
    seed = _seed_with_first_joint(positive=False)
    trajectory = _Trajectory(seed, clear=lambda q0: q0 <= 0)

    first = trajectory._draw_first_waypoint()

    np.testing.assert_array_equal(first, _plain_draw(seed))
    # Checked while standing still, and with no extra random draw.
    np.testing.assert_array_equal(
        trajectory.checked, [np.tile(first[:, None], (1, N_WPS))]
    )
    reference = np.random.default_rng(seed)
    for i in range(len(first)):
        reference.choice(trajectory.WP.pool_q[:, i], 1)
    assert trajectory.rng.random() == reference.random()


def test_first_waypoint_in_collision_is_redrawn():
    seed = _seed_with_first_joint(positive=True)
    trajectory = _Trajectory(seed, clear=lambda q0: q0 <= 0)

    first = trajectory._draw_first_waypoint()

    assert first[0] <= 0
    assert len(trajectory.checked) > 1


def test_first_waypoint_beyond_an_effort_limit_is_not_accepted(caplog):
    trajectory = _Trajectory(0, effort=1e-9)

    with caplog.at_level(logging.WARNING, logger="test.first_waypoint"):
        trajectory._draw_first_waypoint()

    assert "feasible first waypoint after 50 draws" in caplog.text


@pytest.mark.parametrize("positive", [True, False])
def test_solve_starts_from_the_checked_waypoint(monkeypatch, positive):
    trajectory = _Trajectory(_seed_with_first_joint(positive), clear=lambda q0: q0 <= 0)
    trajectory.soft_lim_pool = np.full((3, 3), 0.1)
    trajectory.results = {"T_F": []}
    used = []
    monkeypatch.setattr(
        trajectory, "_solve_segment", lambda s, wp, *args: used.append(wp) or False
    )

    trajectory.solve(stack_reps=1)

    assert used[0][0] <= 0
