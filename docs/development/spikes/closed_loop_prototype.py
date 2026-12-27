"""Go criteria of the closed-loop calibration record (#299), on a prototype.

Four invented mechanisms, each a tree model and a configuration, go through
``closed_loop_calibrator.ClosedLoopCalibration``. Everything about a mechanism
is in this file; nothing about one is in the calibrator.

Run one mechanism, or compare the results of several Pinocchio versions::

    python closed_loop_prototype.py ball_platform --json ball-3.7.json
    python closed_loop_prototype.py compare a.json b.json c.json
"""

import argparse
import json
import logging
import tempfile
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pinocchio as pin
import yaml
from closed_loop_calibrator import AXES, ClosedLoopCalibration, LoopError, LoopSolver
from scipy.optimize import least_squares

from figaroh.calibration import estimation
from figaroh.calibration.calibration_tools import cartesian_to_SE3
from figaroh.calibration.parameter import BASE_TPL, EE_TPL

POSE_COLUMNS = ["x1", "y1", "z1", "phix1", "phiy1", "phiz1"]
POSE_STD = np.array([1e-4] * 3 + [3e-4] * 3)  # m, rad
JOINT_STD = 5e-5  # m or rad: large enough for its propagation to matter
ERROR_STD = 2e-3  # true geometric errors, m or rad
# The library's default, 1e-7, keeps a combination on the serial chain that the
# noise leaves uncertain by 0.35 rad.
DEPENDENCY_TOL = 1e-4


# ── model helpers ──


def at(*p):
    return pin.SE3(np.eye(3), np.array(p, dtype=float))


def add(model, parent, kind, placement, name):
    parent = model.getJointId(parent) if parent else 0
    return model.addJoint(parent, getattr(pin, f"JointModel{kind}")(), placement, name)


def add_frame(model, name, joint, placement):
    kind = pin.FrameType.OP_FRAME
    parent = model.getJointId(joint)
    model.addFrame(pin.Frame(name, parent, 0, placement, kind))


def config(active, loops, reference, **more):
    return {
        "robot": {"name": "invented"},
        "tasks": {
            "calibration": {
                "type": "kinematic_calibration",
                "joints": {"active_joints": active},
                "kinematics": {
                    "base_frame": "universe",
                    "tool_frame": "marker",
                    "closed_loops": {
                        "reference_posture": reference,
                        "loops": loops,
                        **more,
                    },
                },
                "parameters": {"calibration_level": "full_params"},
                "measurements": {
                    "markers": [{"measurable_dof": [True] * 6}],
                },
                "data": {"source_file": "", "number_of_samples": 1},
            }
        },
    }


# ── mechanisms: model, configuration, regular postures ──


def six_legs(offset=None, lead=0.0):
    """Six legs and a floating platform. ``offset`` None: a ball joint at the
    top of each leg. Otherwise universal joints with that distance between
    their axes at both ends, and a rod that turns; with ``lead`` the reading
    is the motor's, and the turning rod changes the length."""
    rng = np.random.default_rng(3)
    a, c = np.radians([-15, 15, 105, 135, 225, 255]), np.radians(
        [-45, 45, 75, 165, 195, 285]
    )
    b = np.c_[0.6 * np.cos(a), 0.6 * np.sin(a), 0 * a] + rng.normal(0, 0.02, (6, 3))
    p = np.c_[0.35 * np.cos(c), 0.35 * np.sin(c), 0 * c] + rng.normal(0, 0.02, (6, 3))
    m = pin.Model()
    add(m, None, "FreeFlyer", pin.SE3.Identity(), "platform")
    loops, wanted, couplings = [], [], {}
    for i in range(6):
        add(m, None, "RX", at(*b[i]), f"rx{i}")
        add(m, f"rx{i}", "RY", at(0, 0, offset or 0), f"ry{i}")
        add(m, f"ry{i}", "PZ", at(0, 0, 0), f"slide{i}")
        tip = f"slide{i}"
        if offset is not None:
            add(m, tip, "RZ", at(0, 0, 0), f"spin{i}")
            add(m, f"spin{i}", "RX", at(0, 0, 0), f"ux{i}")
            add(m, f"ux{i}", "RY", at(0, 0, offset), f"uy{i}")
            tip = f"uy{i}"
            if lead:
                ratio = lead / (2 * np.pi)
                couplings[f"slide{i}"] = {"joint": f"spin{i}", "ratio": ratio}
        add_frame(m, f"rod{i}", tip, at(0, 0, 0))
        add_frame(m, f"top{i}", "platform", at(*p[i]))
        axes = ["x", "y", "z"] + ([] if offset is None else ["rx", "ry", "rz"])
        loops.append(
            {
                "name": f"leg{i}",
                "frame_a": f"rod{i}",
                "frame_b": f"top{i}",
                "axes": axes,
            }
        )
        wanted += [f"d_p{k}_rx{i}" for k in "xyz"]
        wanted += [f"d_p{k}_loop_b_leg{i}" for k in "xyz"] + [f"d_pz_slide{i}"]
    add_frame(m, "marker", "platform", at(0.1, 0.05, 0.03))

    def leg_posture(solver, T):
        """Joint values with the platform held at ``T``."""
        q = pin.neutral(m)
        q[:7] = pin.SE3ToXYZQUAT(T)
        for i in range(6):
            d = T.act(p[i]) - b[i]
            for name, value in (
                (f"rx{i}", np.arctan2(-d[1], d[2])),
                (f"ry{i}", np.arcsin(d[0] / np.linalg.norm(d))),
                (f"slide{i}", np.linalg.norm(d) - 2 * (offset or 0)),
            ):
                q[m.joints[m.getJointId(name)].idx_q] = value
        for _ in range(60):  # nothing to do for ball joints
            e = solver.error(q)
            if np.abs(e).max() < 1e-13:
                break
            v = np.zeros(m.nv)
            v[6:] = -np.linalg.lstsq(solver.jacobian(q)[:, 6:], e, rcond=1e-10)[0]
            q = pin.integrate(m, q, v * min(1, 0.3 / np.abs(v).max()))
        return q

    def regular(solver, n, rng):
        out = []
        for _ in range(n):
            t = [0, 0, 0.7] + rng.uniform(-1, 1, 3) * [0.15, 0.15, 0.12]
            out.append(
                leg_posture(solver, pin.SE3(pin.exp3(rng.uniform(-0.35, 0.35, 3)), t))
            )
        return out

    home = leg_posture(_bare_solver(m, loops), at(0, 0, 0.7))
    reference = {
        m.names[j]: home[
            m.joints[j].idx_q : m.joints[j].idx_q + m.joints[j].nq
        ].tolist()
        for j in range(1, m.njoints)
    }
    reference = {k: v if len(v) > 1 else v[0] for k, v in reference.items()}
    cfg = config(
        [f"slide{i}" for i in range(6)],
        loops,
        reference,
        parameters=wanted,
        known_base_frame=True,
        known_tool_frame=True,
        **({"couplings": couplings} if couplings else {}),
    )
    return SimpleNamespace(model=m, config=cfg, regular=regular, b=b, p=p)


def _bare_solver(model, loops):
    """Loop error and derivatives only, to place the legs of a platform."""
    ids = [
        (
            x["name"],
            model.getFrameId(x["frame_a"]),
            model.getFrameId(x["frame_b"]),
            [AXES.index(a) for a in x["axes"]],
        )
        for x in loops
    ]
    return LoopSolver(model, ids, [])


def by_readings(low, high):
    """Regular postures sampled in the range of the measured joints."""

    def regular(solver, n, rng):
        out = []
        while len(out) < n:
            q, _, problem = solver.follow(rng.uniform(low, high))
            assert problem is None, problem
            out.append(q)
        return out

    return regular


def four_bar():
    """A crank, a coupler that carries the marker, and a rocker, about z. The
    coupler and rocker align at a crank angle of 116 deg: it cannot turn fully."""
    m = pin.Model()
    add(m, None, "RZ", at(0, 0, 0), "crank")
    add(m, "crank", "RZ", at(0.4, 0, 0), "coupler")
    add(m, None, "RZ", at(0.45, 0, 0), "rocker")
    add_frame(m, "rocker_tip", "rocker", at(0.35, 0, 0))
    add_frame(m, "coupler_tip", "coupler", at(0.37, 0, 0))
    add_frame(m, "marker", "coupler", at(0.2, 0.1, 0.02))
    loop = {
        "name": "bar",
        "frame_a": "rocker_tip",
        "frame_b": "coupler_tip",
        "axes": ["x", "y"],
    }
    B, D = 0.4 * np.array([np.cos(1.0), np.sin(1.0)]), np.array([0.45, 0])
    d = np.linalg.norm(D - B)
    along = (0.37**2 - 0.35**2 + d**2) / (2 * d)
    u = (D - B) / d
    C = B + along * u + np.sqrt(0.37**2 - along**2) * np.array([-u[1], u[0]])
    reference = {
        "crank": 1.0,
        "coupler": float(np.arctan2(*(C - B)[::-1]) - 1.0),
        "rocker": float(np.arctan2(*(C - D)[::-1])),
    }
    cfg = config(
        ["crank"], [loop], reference, known_base_frame=True, known_tool_frame=True
    )
    return SimpleNamespace(model=m, config=cfg, regular=by_readings([0.3], [1.7]))


def serial_with_loop():
    """Yaw, hip, a knee driven through a rod by a crank on the thigh, ankle.
    The crank is longer than the lever, so the knee has a singular limit."""
    m = pin.Model()
    add(m, None, "RZ", at(0, 0, 0.9), "yaw")
    add(m, "yaw", "RY", at(0.05, 0, 0), "hip")
    add(m, "hip", "RY", at(-0.02, 0.03, -0.06), "crank")
    add(m, "crank", "RY", at(0.07, 0, 0), "rod")
    add(m, "hip", "RY", at(0, 0, -0.4), "knee")
    add(m, "knee", "RX", at(0.01, 0, -0.38), "ankle")
    add_frame(m, "lever", "knee", at(0.05, 0.03, 0.01))
    add_frame(m, "rod_tip", "rod", at(0, 0, -0.33))
    add_frame(m, "marker", "ankle", at(0, 0, 0))
    loop = {"name": "rod", "frame_a": "lever", "frame_b": "rod_tip", "axes": ["x", "z"]}
    reference = {"yaw": 0.0, "hip": 0.0, "crank": 0.0, "rod": -0.09, "knee": 0.0}
    cfg = config(["yaw", "hip", "crank", "ankle"], [loop], reference)
    regular = by_readings([-1.0, -0.8, -0.4, -0.5], [1.0, 0.8, 0.4, 0.5])
    return SimpleNamespace(model=m, config=cfg, regular=regular)


MECHANISMS = {
    "ball_platform": six_legs,
    "universal_platform": lambda: six_legs(offset=10e-3, lead=5e-3),
    "intersecting_universal_platform": lambda: six_legs(offset=0.0),
    "four_bar": four_bar,
    "serial_with_loop": serial_with_loop,
}


# ── running the calibrator ──


class Bench:
    """Writes configurations and data files, and builds calibrators."""

    def __init__(self, name, folder):
        self.name, self.folder, self.mech = name, Path(folder), MECHANISMS[name]()
        self.count = 0

    def calibrator(self, readings=None, poses=None, method=None, joint_noise=None,
                   del_list=None, load=True):  # fmt: skip
        self.count += 1
        cfg = json.loads(json.dumps(self.mech.config))
        task = cfg["tasks"]["calibration"]
        task["parameters"]["estimation"] = {"dependency_tol": DEPENDENCY_TOL}
        if method:
            task["parameters"]["estimation"].update(
                method=method, noise_std="per_posture"
            )
        if joint_noise is not None:
            task["kinematics"]["closed_loops"]["joint_noise_std"] = joint_noise
        csv = self.folder / f"{self.count}.csv"
        task["data"]["source_file"] = str(csv)
        if poses is not None:
            rows = [
                np.r_[M.translation, pin.rpy.matrixToRpy(M.rotation)] for M in poses
            ]
            data = pd.DataFrame(np.array(rows), columns=POSE_COLUMNS)
            data[task["joints"]["active_joints"]] = readings
            data[[f"std_{c}" for c in POSE_COLUMNS]] = np.tile(POSE_STD, (len(rows), 1))
            data.to_csv(csv, index=False, float_format="%.17g")
        path = self.folder / f"{self.count}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        model = self.mech.model.copy()
        robot = SimpleNamespace(
            model=model, data=model.createData(), q0=pin.neutral(model)
        )
        calib = ClosedLoopCalibration(robot, str(path), del_list)
        if load and poses is not None:
            calib.load_data_set()
            calib.create_param_list()
        return calib

    def measure(self, calib, names, x, qs):
        """Poses and closed postures of the robot whose true errors are ``x``,
        at the readings of ``qs``."""
        calib.q_measured = np.array(qs)
        calib.calib_config["NbSample"] = len(qs)
        with estimation._params(calib, names):
            out = calib.evaluate(np.asarray(x))
        return out["poses"], np.array(out["q"])


def truth(calib, names, rng, size=ERROR_STD):
    x = rng.normal(0, size, len(names))
    for k, name in enumerate(names):
        if name in BASE_TPL:
            x[k] = [0.3, -0.2, 0.1, 0.05, -0.1, 0.4][BASE_TPL.index(name)]
        elif name[:-2] in EE_TPL:
            x[k] = [0.02, 0.05, -0.08, 0.2, 0.1, -0.3][EE_TPL.index(name[:-2])]
    return x


def pose_errors(poses, reference):
    e = [pin.log6(b.actInv(a)).vector for a, b in zip(poses, reference)]
    e = np.array(e)
    return (
        1e3 * np.sqrt((e[:, :3] ** 2).sum(1).mean()),
        1e3 * np.sqrt((e[:, 3:] ** 2).sum(1).mean()),
    )


def noisy(poses, rng):
    return [M * pin.exp6(pin.Motion(rng.normal(0, POSE_STD))) for M in poses]


def readings_of(calib, qs):
    return np.array([calib.solver.readings(q) for q in qs])


def set_up(bench, n_train=40, n_test=30):
    """Identifiable parameters, true errors, and noise-free data."""
    blank = bench.calibrator(load=False)
    rng = np.random.default_rng(0)
    train = bench.mech.regular(blank.solver, n_train, rng)
    test = bench.mech.regular(blank.solver, n_test, rng)
    nominal = truth(blank, blank.nuisance_param_names(), rng, 0)
    frames = blank.nuisance_param_names()
    poses, _ = bench.measure(blank, frames, nominal, train)
    names = bench.calibrator(readings_of(blank, train), poses).calib_config[
        "param_name"
    ]
    x = truth(blank, names, rng)
    out = SimpleNamespace(names=names, x=x, blank=blank, train_q=train, test_q=test)
    out.readings, out.test_readings = readings_of(blank, train), readings_of(
        blank, test
    )
    out.poses, out.true_q = bench.measure(blank, names, x, train)
    out.test_poses, _ = bench.measure(blank, names, x, test)
    return out


def held_out(bench, d, x):
    poses, _ = bench.measure(d.blank, d.names, x, d.test_q)
    return pose_errors(poses, d.test_poses)


def before(bench, d):
    """Held-out error with nominal joints and loops, and the true frames."""
    keep = [n in d.blank.nuisance_param_names() for n in d.names]
    return held_out(bench, d, np.where(keep, d.x, 0.0))


# ── criteria ──


def derivatives(bench, d):
    """Exact derivatives against finite differences, at the true errors."""
    calib = d.blank
    qs = np.array(d.train_q[:3])
    calib.q_measured, calib.calib_config["NbSample"] = qs, 3
    with estimation._params(calib, d.names):
        Jx, Jm = calib.evaluate(d.x, derivatives=True)["jacobians"]
        at_x, step = calib.evaluate(d.x)["poses"], 1e-6
        worst = 0.0
        for k in range(len(d.names) + Jm.shape[2]):
            sides = []
            for s in (step, -step):
                x = d.x.copy()
                if k < len(d.names):
                    x[k] += s
                else:
                    r = np.array([calib.solver.readings(q) for q in qs])
                    r[:, k - len(d.names)] += s
                    calib.q_measured = np.array(
                        [calib.solver.with_readings(q, v) for q, v in zip(qs, r)]
                    )
                sides.append(calib.evaluate(x)["poses"])
                calib.q_measured = qs
            for i, (hi, lo) in enumerate(zip(*sides)):
                fd = (
                    pin.log6(at_x[i].actInv(hi)).vector
                    - pin.log6(at_x[i].actInv(lo)).vector
                )
                exact = np.hstack([Jx[i], Jm[i]])[:, k]
                worst = max(worst, np.abs(fd / (2 * step) - exact).max())
    return worst


def direct_fit(mech, d):
    """Leg length = distance of two points, on the measured platform pose."""
    marker = mech.model.frames[mech.model.getFrameId("marker")].placement
    tops = [M * marker.inverse() for M in d.poses]
    x0 = {n: 0.0 for n in d.names}

    def residual(x):
        v = dict(zip(x0, x))
        r = []
        for i in range(6):
            b = mech.b[i] + [v[f"d_p{k}_rx{i}"] for k in "xyz"]
            p = mech.p[i] + [v[f"d_p{k}_loop_b_leg{i}"] for k in "xyz"]
            for T, reading in zip(tops, d.readings):
                length = np.linalg.norm(T.act(p) - b)
                r.append(length - v[f"d_pz_slide{i}"] - reading[i])
        return np.array(r)

    fit = least_squares(
        residual, np.zeros(len(x0)), method="lm", xtol=1e-15, ftol=1e-15
    )
    return fit.x


def recovery(bench, d, out):
    print("-- noise-free recovery, and the library's own solve()")
    calib = bench.calibrator(d.readings, d.poses)
    names = calib.calib_config["param_name"]
    print(f"identifiable at the measured postures: {len(names)} of "
          f"{len(calib.places) + len(calib.nuisance_param_names())} candidates")  # fmt: skip
    assert names == d.names
    exact = calib.fit_exact()
    print(f"exact Jacobian: max |x - x_true| {np.abs(exact.x - d.x).max():.1e}")
    t0 = time.perf_counter()
    result = calib.solve(max_iterations=1, enable_logging=False, report=False)
    print(
        f"solve(): {calib.STATUS}, max |x - x_true| {np.abs(result.x - d.x).max():.1e}, "
        f"{result.nfev} evaluations, {time.perf_counter() - t0:.1f} s"
    )
    out["exact"], out["solve"] = exact.x.tolist(), result.x.tolist()
    if hasattr(bench.mech, "b") and "universal_platform" != bench.name:
        direct = direct_fit(bench.mech, d)
        print(
            f"direct length formula: max difference {np.abs(direct - exact.x).max():.1e}"
        )
        out["direct"] = float(np.abs(direct - exact.x).max())


def bad_postures(bench, d, rng, each=8):
    """Postures that must be reported, made without the calibrator's checks."""
    calib = d.blank
    solver, bad = calib.solver, []
    with estimation._params(calib, d.names):
        start = solver.readings(solver.reference)
        spread = d.readings.std(axis=0) + 1e-9
        tries = 0
        while len(bad) < 2 * each and tries < 60:
            tries += 1
            # walk away from the reference until the loops stop closing
            u = rng.normal(size=len(start)) * spread
            q, far, step = solver.reference, 0.0, 0.25
            while step > 1e-7 and far < 40:
                v = solver.tangent(q, step * u)
                new = None
                if np.abs(v).max() < 0.3:
                    guess = pin.integrate(solver.model, q, v)
                    new = solver.close(
                        solver.with_readings(guess, start + (far + step) * u)
                    )
                if (
                    new is None
                    or np.abs(pin.difference(solver.model, guess, new)).max() > 0.1
                ):
                    step /= 2
                else:
                    q, far = new, far + step
            if step > 1e-7:
                continue
            bad.append(("singular", q))
            beyond = solver.with_readings(q, start + 1.05 * far * u)
            bad.append(("does not close", beyond))
        found = 0
        for q in d.train_q:  # the same readings, assembled differently
            for _ in range(30):
                v = solver.S @ rng.uniform(-2, 2, solver.S.shape[1])
                other = solver.close(pin.integrate(solver.model, q, v), 60)
                if other is None or solver.quality(other)[0] < 0.2:
                    continue
                solver.update(other)
                here = solver.data.oMf[calib.calib_config["IDX_TOOL"]].copy()
                solver.update(q)
                there = solver.data.oMf[calib.calib_config["IDX_TOOL"]]
                if np.linalg.norm(pin.log6(there.actInv(here)).vector) > 0.05:
                    bad.append(("other assembly", other))
                    found += 1
                    break
            if found == each:
                break
    return bad


def reports(bench, d, out):
    report(bench, d, out)
    out["larger"] = {}
    for size in (5e-3, 1e-2):  # how far the thresholds carry
        for seed in range(100, 120):
            big = SimpleNamespace(**vars(d))
            big.x = truth(d.blank, d.names, np.random.default_rng(seed), size)
            try:
                big.poses, _ = bench.measure(d.blank, d.names, big.x, d.train_q)
                break
            except LoopError:
                continue
        print(f"nominal errors of {1e3 * size:.0f} mm/mrad std:")
        report(bench, big, out["larger"].setdefault(str(size), {}))


def report(bench, d, out):
    print("-- singular and other-assembly postures, mixed with regular ones")
    rng = np.random.default_rng(7)
    bad = bad_postures(bench, d, rng)
    calib, poses, readings = d.blank, list(d.poses), list(d.readings)
    kinds = {}
    for kind, q in bad:
        row = int(rng.integers(0, len(poses) + 1))
        kinds = {r + (r >= row): k for r, k in kinds.items()}
        kinds[row] = kind
        with estimation._params(calib, d.names):
            with calib._geometry(d.x) as (_, (base, tool)):
                closed = calib.solver.close(q) if kind == "other assembly" else None
                calib.solver.update(q if closed is None else closed)
                M = calib.solver.data.oMf[calib.calib_config["IDX_TOOL"]].copy()
                M = cartesian_to_SE3(base) * M * cartesian_to_SE3(tool)
        poses.insert(row, M)
        readings.insert(row, calib.solver.readings(q))
    checked = bench.calibrator(np.array(readings), poses, load=False)
    try:
        checked.load_data_set()
        checked.problems = {}
    except LoopError:
        pass
    regular = [r for r in range(len(poses)) if r not in kinds]
    for kind in ("singular", "does not close", "other assembly"):
        rows = sorted(r for r, k in kinds.items() if k == kind)
        hit = [r for r in rows if r in checked.problems]
        example = checked.problems.get(hit[0]) if hit else ""
        print(f"{kind}: {len(hit)} of {len(rows)} reported. e.g. {example}")
        missed = [r for r in rows if r not in hit]
        for r in missed:
            print(f"  missed: quality {checked.path_quality[r]:.3f}, "
                  f"pose ratio {checked.pose_ratio[r]:.1f}")  # fmt: skip
    wrong = [r for r in regular if r in checked.problems]
    print(
        f"regular: {len(wrong)} of {len(regular)} reported {[checked.problems[r] for r in wrong[:3]]}"
    )
    good = checked.path_quality[regular]
    ratio = checked.pose_ratio[regular]
    others = [checked.pose_ratio[r] for r, k in kinds.items() if k == "other assembly"]
    singular = [checked.path_quality[r] for r, k in kinds.items() if k == "singular"]
    print(
        f"smallest singular value over reference: regular >= {good.min():.3f}, singular "
        f"<= {max(singular, default=np.nan):.4f}; pose ratio: regular <= "
        f"{np.nanmax(ratio):.1f}, other assembly >= {np.nanmin(others or [np.nan]):.0f}"
    )
    out["reports"] = {
        "missed": len(kinds) - sum(r in checked.problems for r in kinds),
        "false": len(wrong),
        "kinds": {k: list(kinds.values()).count(k) for k in set(kinds.values())},
        "regular_quality": float(good.min()),
        "singular_quality": float(max(singular, default=np.nan)),
        "regular_ratio": float(np.nanmax(ratio)),
        "other_ratio": float(np.nanmin(others or [np.nan])),
    }


def noise(bench, d, out):
    print("-- noise on the pose and on the measured joints")
    base = before(bench, d)

    def data(rng):
        r = d.readings + rng.normal(0, JOINT_STD, d.readings.shape)
        return r, noisy(d.poses, rng)

    readings, poses = data(np.random.default_rng(12))
    after = {}
    for method in ("structural", "map", "excitation"):
        t0 = time.perf_counter()
        calib = bench.calibrator(readings, poses, method=method, joint_noise=JOINT_STD)
        result = calib.solve(max_iterations=1, enable_logging=False, report=False)
        x = dict(zip(calib.calib_config["param_name"], result.x))
        test, _ = bench.measure(d.blank, list(x), list(x.values()), d.test_q)
        after[method] = pose_errors(test, d.test_poses)
        extra = ""
        if method == "structural":
            gap = np.abs(calib.fit_exact().x - result.x) / np.array(calib.std_dev)
            extra = f", {gap.max():.0e} std from the exact-Jacobian fit"
            out["noisy"] = result.x.tolist()
        print(
            f"{method}: {len(x)} parameters, held-out {base[0]:.2f} mm, {base[1]:.2f} mrad"
            f" -> {after[method][0]:.3f} mm, {after[method][1]:.3f} mrad"
            f" ({time.perf_counter() - t0:.0f} s{extra})"
        )
    out["held_out"] = {"before": base, "after": after}

    # true errors on every candidate, also those the fit cannot tell apart
    blank = d.blank
    every = blank.nuisance_param_names() + list(blank.places)
    x_all = truth(blank, every, np.random.default_rng(21))
    poses, _ = bench.measure(blank, every, x_all, d.train_q)
    target, _ = bench.measure(blank, every, x_all, d.test_q)
    frames = [n in blank.nuisance_param_names() for n in every]
    test, _ = bench.measure(blank, every, np.where(frames, x_all, 0.0), d.test_q)
    base_all, after_all = pose_errors(test, target), {}
    poses = noisy(poses, np.random.default_rng(22))
    for method in ("structural", "map", "excitation"):
        calib = bench.calibrator(readings, poses, method=method, joint_noise=JOINT_STD)
        x = calib.solve(max_iterations=1, enable_logging=False, report=False).x
        test, _ = bench.measure(blank, calib.calib_config["param_name"], x, d.test_q)
        after_all[method] = pose_errors(test, target)
    print(
        f"errors on all {len(every)} parameters: held-out {base_all[0]:.2f} mm -> "
        + ", ".join(f"{k} {v[0]:.3f} mm" for k, v in after_all.items())
    )
    out["held_out_all"] = {"before": base_all, "after": after_all}


def repeated(bench, d, out, draws):
    print("-- repeated draws of the noise")
    rng = np.random.default_rng(11)
    base = before(bench, d)

    def data(rng):
        r = d.readings + rng.normal(0, JOINT_STD, d.readings.shape)
        return r, noisy(d.poses, rng)

    for propagate in (True, False):
        z, better = [], 0
        calib = bench.calibrator(d.readings, d.poses, method="structural",
                                 joint_noise=JOINT_STD if propagate else None)  # fmt: skip
        nominal_q = calib.q_measured
        for _ in range(draws):
            readings, poses = data(rng)
            # same path as the noise-free posture: only the last step moves
            calib.q_measured = np.array(
                [
                    calib.solver.close(calib.solver.with_readings(q, r))
                    for q, r in zip(nominal_q, readings)
                ]
            )
            rows = [
                np.r_[M.translation, pin.rpy.matrixToRpy(M.rotation)] for M in poses
            ]
            calib.PEE_measured = np.array(rows).T.flatten()
            fit = calib.fit_exact()
            stated = calib.calib_config["measurement_noise_stated"]
            cov = stated**2 * np.linalg.inv(fit.jac.T @ fit.jac)
            z.append((fit.x - d.x) / np.sqrt(np.diag(cov)))
            better += held_out(bench, d, fit.x)[0] < base[0]
        z = np.array(z)
        each = z.std(axis=0, ddof=1)
        label = "joint noise propagated" if propagate else "joint noise ignored"
        print(
            f"{label}: {draws} draws, std of normalised errors {np.sqrt((z**2).mean()):.3f}"
            f" (by parameter {each.min():.2f} to {each.max():.2f}), held-out better "
            f"in {better}"
        )
        out[f"z_{'on' if propagate else 'off'}"] = float(np.sqrt((z**2).mean()))
        out[f"better_{'on' if propagate else 'off'}"] = f"{better}/{draws}"


def closing(bench, d, out, tries=5):
    print("-- loops during the fit, from larger nominal errors")
    out["closing"] = {}
    for size in (2e-3, 5e-3, 1e-2, 2e-2):
        ok, why, done, impossible, rejected = 0, [], 0, 0, 0
        for seed in range(100, 200):
            if done == tries:
                break
            x = truth(d.blank, d.names, np.random.default_rng(seed), size)
            try:
                poses, _ = bench.measure(d.blank, d.names, x, d.train_q)
            except LoopError:  # no such robot reaches these readings
                impossible += 1
                continue
            done += 1
            try:
                calib = bench.calibrator(d.readings, poses)
                fit = calib.fit_exact()
                rejected += calib.rejected_steps
                if calib.calib_config["param_name"] == d.names and (
                    np.abs(fit.x - x).max() < 1e-6
                ):
                    ok += 1
                else:
                    why.append("other minimum or parameters")
            except Exception as e:
                why.append(str(e).splitlines()[-1][:110])
        print(f"errors of {1e3 * size:.0f} mm/mrad std: {ok} of {done} recovered, {rejected} "
              f"trial steps rejected, {impossible} impossible robots skipped {why[:2]}")  # fmt: skip
        out["closing"][str(size)] = f"{ok}/{done}"


def refusals(bench):
    """Points 5 and 7 of the record: wrong configurations are refused."""
    print("-- configurations that must be refused")
    good = bench.mech.config

    def loops(c):
        return c["tasks"]["calibration"]["kinematics"]["closed_loops"]

    def unknown(c):
        c["tasks"]["calibration"]["joints"]["active_joints"][0] = "nothing"

    def extra_axis(c):
        loops(c)["loops"][0]["axes"] = ["x", "y", "z"]

    def missing_axis(c):
        loops(c)["loops"][0]["axes"] = ["x"]

    def open_reference(c):
        loops(c)["reference_posture"]["crank"] = 2.5

    for change in (unknown, extra_axis, missing_axis, open_reference):
        bench.mech.config = json.loads(json.dumps(good))
        change(bench.mech.config)
        try:
            bench.calibrator(load=False)
            print(f"{change.__name__}: ACCEPTED")
        except Exception as e:
            print(f"{change.__name__}: {e}")
    bench.mech.config = good


PARTS = ("recovery", "reports", "noise", "repeated", "closing")


def run(name, parts, draws):
    out = {"mechanism": name, "pinocchio": pin.__version__}
    print(f"== {name}, Pinocchio {pin.__version__}")
    with tempfile.TemporaryDirectory() as folder:
        bench = Bench(name, folder)
        d = set_up(bench)
        out["names"] = d.names
        for part in parts:
            t0 = time.perf_counter()
            if part == "recovery":
                out["derivatives"] = float(derivatives(bench, d))
                print(f"derivatives vs finite differences: {out['derivatives']:.1e}")
                recovery(bench, d, out)
                if name == "four_bar":
                    refusals(bench)
            elif part == "repeated":
                repeated(bench, d, out, draws)
            else:
                {"reports": reports, "noise": noise, "closing": closing}[part](
                    bench, d, out
                )
            print(f"   ({time.perf_counter() - t0:.0f} s)", flush=True)
    return out


def compare(paths):
    """Largest difference between versions, for each mechanism and part."""
    runs = {}
    for p in paths:
        r = json.loads(Path(p).read_text())
        runs.setdefault(r["mechanism"], {}).setdefault(r["pinocchio"], {}).update(r)
    for name, versions in runs.items():
        rs = list(versions.values())
        assert all(r["names"] == rs[0]["names"] for r in rs)
        line = [f"{name} ({', '.join(versions)})"]
        for key in ("exact", "solve", "noisy"):
            if all(key in r for r in rs):
                x = np.array([r[key] for r in rs])
                line.append(f"{key} {np.ptp(x, axis=0).max():.1e}")
        for key in ("reports", "closing"):
            if all(key in r for r in rs):
                keep = ("missed", "false", "kinds") if key == "reports" else None
                v = [{k: r[key][k] for k in keep or r[key]} for r in rs]
                line.append(f"same {key}: {all(x == v[0] for x in v)}")
        print("; ".join(line))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=[*MECHANISMS, "compare"])
    parser.add_argument("files", nargs="*")
    parser.add_argument("--json")
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    parser.add_argument("--draws", type=int, default=60)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    if args.what == "compare":
        compare(args.files)
    else:
        result = run(args.what, args.parts, args.draws)
        if args.json:
            Path(args.json).write_text(json.dumps(result))
