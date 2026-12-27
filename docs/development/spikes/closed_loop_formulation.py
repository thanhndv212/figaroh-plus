"""Formulation check for the closed-loop calibration decision record (#299).

Synthetic mechanisms with invented dimensions; not library code and not the
prototype the go decision needs. It checks the claims that the record
``docs/decisions/closed-loop-calibration.md`` rests on: passive joints solved
at each posture, derivatives from the implicit function theorem, and only
Pinocchio calls that exist in both 3.7 and 4.1.

Run: ``python docs/development/spikes/closed_loop_formulation.py``
"""

import time

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares

TOL = 1e-12  # loop error at convergence, m


class Mechanism:
    """A tree, point loops between two anchor frames, and an output frame."""

    def __init__(self, model, loops, axes, measured, output, params):
        self.model, self.data = model, model.createData()
        self.loops, self.axes = loops, list(axes)
        self.idx_m = np.array(measured)  # velocity indices, 1-DoF joints
        self.idx_p = np.setdiff1d(np.arange(model.nv), self.idx_m)
        self.output = output
        self.params = params  # (kind, joint or frame id, axis 0..5)
        self.place0 = [model.jointPlacements[j].copy() for j in range(model.njoints)]
        self.frame0 = {
            f: model.frames[f].placement.copy()
            for kind, f, _ in params
            if kind == "frame"
        }

    def set_params(self, x):
        d = {}
        for (kind, i, axis), v in zip(self.params, x):
            d.setdefault((kind, i), np.zeros(6))[axis] = v
        for (kind, i), v in d.items():
            delta = pin.SE3(pin.exp3(v[3:]), v[:3])
            if kind == "joint":
                self.model.jointPlacements[i] = self.place0[i] * delta
            else:
                self.model.frames[i].placement = self.frame0[i] * delta

    def error(self, q):
        """Loop errors ``R_a^T (p_b - p_a)`` on the constrained axes."""
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return np.concatenate(
            [
                self.data.oMf[a].actInv(self.data.oMf[b]).translation[self.axes]
                for a, b in self.loops
            ]
        )

    def _loop_rows(self, twist_of):
        rows = []
        for a, b in self.loops:
            aMb = self.data.oMf[a].actInv(self.data.oMf[b])
            Ta, Tb = twist_of(a), twist_of(b)
            d = aMb.rotation @ Tb[:3] - Ta[:3] + pin.skew(aMb.translation) @ Ta[3:]
            rows.append(d[self.axes])
        return np.vstack(rows)

    def loop_jacobian(self, q):
        """Derivative of :meth:`error` with respect to every joint."""
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return self._loop_rows(
            lambda f: pin.getFrameJacobian(self.model, self.data, f, pin.LOCAL)
        )

    def _param_twist(self, f):
        """Local twist of frame ``f`` per parameter (parameters near zero)."""
        reg = pin.computeFrameKinematicRegressor(self.model, self.data, f, pin.LOCAL)
        out = np.zeros((6, len(self.params)))
        for k, (kind, i, axis) in enumerate(self.params):
            if kind == "joint":
                out[:, k] = reg[:, 6 * (i - 1) + axis]
            elif i == f:
                out[axis, k] = 1.0
        return out

    def newton(self, q, max_iter=30):
        """Close the loops with the passive joints; None when it fails."""
        q = q.copy()
        for _ in range(max_iter):
            e = self.error(q)
            if np.abs(e).max() < TOL:
                return q
            Jp = self.loop_jacobian(q)[:, self.idx_p]
            dv = np.zeros(self.model.nv)
            dv[self.idx_p] = -np.linalg.lstsq(Jp, e, rcond=1e-10)[0]
            norm = np.abs(dv).max()
            q = pin.integrate(self.model, q, dv * min(1.0, 0.3 / norm))
        return None

    def with_measured(self, q, qm):
        q = q.copy()
        for v, value in zip(self.idx_m, qm):
            joint = next(j for j in self.model.joints if j.idx_v == v and j.nv)
            q[joint.idx_q] = value
        return q

    def measured(self, q):
        by_v = {j.idx_v: j.idx_q for j in self.model.joints if j.nv}
        return np.array([q[by_v[v]] for v in self.idx_m])

    def follow(self, q_ref, qm, steps=20):
        """Newton along a straight path of the measured joints."""
        start, q = self.measured(q_ref), q_ref
        for s in np.linspace(0, 1, steps + 1)[1:]:
            q = self.newton(self.with_measured(q, start + s * (qm - start)))
            if q is None:
                return None
        return q

    def pose(self, q):
        self.error(q)
        return self.data.oMf[self.output].copy()

    def pose_jacobian(self, q):
        """Pose derivative with the loops kept closed (implicit theorem)."""
        J = self.loop_jacobian(q)[:, self.idx_p]
        Rx = self._loop_rows(self._param_twist)
        dqp = -np.linalg.lstsq(J, Rx, rcond=1e-10)[0]
        Jo = pin.getFrameJacobian(self.model, self.data, self.output, pin.LOCAL)
        return Jo[:, self.idx_p] @ dqp + self._param_twist(self.output)


def frame(model, name, joint, placement):
    parent = model.joints[joint].id if joint else 0
    kind = pin.FrameType.OP_FRAME
    return model.addFrame(pin.Frame(name, parent, 0, placement, kind))


def translation(*p):
    return pin.SE3(np.eye(3), np.array(p, dtype=float))


def platform(frames=False):
    """Six legs (two revolutes, one prismatic) and a free platform."""
    m = pin.Model()
    top = m.addJoint(0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "platform")
    ang_b = np.radians([-15, 15, 105, 135, 225, 255])
    ang_p = np.radians([-45, 45, 75, 165, 195, 285])
    rng = np.random.default_rng(3)
    b = np.c_[0.6 * np.cos(ang_b), 0.6 * np.sin(ang_b), np.zeros(6)]
    p = np.c_[0.35 * np.cos(ang_p), 0.35 * np.sin(ang_p), np.zeros(6)]
    b, p = b + rng.normal(0, 0.02, b.shape), p + rng.normal(0, 0.02, p.shape)
    loops, params, slides = [], [], []
    for i in range(6):
        rx = m.addJoint(0, pin.JointModelRX(), translation(*b[i]), f"rx{i}")
        ry = m.addJoint(rx, pin.JointModelRY(), pin.SE3.Identity(), f"ry{i}")
        pz = m.addJoint(ry, pin.JointModelPZ(), pin.SE3.Identity(), f"pz{i}")
        fa = frame(m, f"leg{i}", pz, pin.SE3.Identity())
        fb = frame(m, f"top{i}", top, translation(*p[i]))
        loops.append((fa, fb))
        slides.append(m.joints[pz].idx_v)
        params += [("joint", rx, k) for k in range(3)]
        params += [("frame", fb, k) for k in range(3)]
        params += [("joint", pz, 2)]
    out = frame(m, "marker", top, translation(0.1, 0.05, 0.03))
    if frames:  # a marker frame on the platform; the base one is added below
        params += [("frame", out, k) for k in range(6)]
    mech = Mechanism(m, loops, (0, 1, 2), slides, out, params)
    return mech, b, p


def platform_posture(mech, b, p, T):
    """Joint values that close the nominal legs on platform pose ``T``."""
    q = pin.neutral(mech.model)
    q[:7] = pin.SE3ToXYZQUAT(T)
    for i in range(6):
        d = T.act(p[i]) - b[i]
        length = np.linalg.norm(d)
        q[7 + 3 * i : 10 + 3 * i] = (
            np.arctan2(-d[1], d[2]),
            np.arcsin(d[0] / length),
            length,
        )
    return q


def random_poses(n, rng, scale=1.0):
    out = []
    for _ in range(n):
        t = np.array([0, 0, 0.7]) + scale * rng.uniform(-1, 1, 3) * [0.15, 0.15, 0.12]
        out.append(pin.SE3(pin.exp3(scale * rng.uniform(-0.35, 0.35, 3)), t))
    return out


def relative_rank(J, tol=1e-7):
    s = np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False)
    return int((s > tol * s[0]).sum()), s


def relative_rank_nonzero(J):
    return relative_rank(J[:, np.linalg.norm(J, axis=0) > 1e-9])


def fd_jacobian(fun, x, step=1e-6):
    cols = []
    for k in range(len(x)):
        d = np.zeros_like(x)
        d[k] = step
        cols.append((fun(x + d) - fun(x - d)) / (2 * step))
    return np.column_stack(cols)


def check_platform():
    print("== six-leg platform")
    mech, b, p = platform()
    rng = np.random.default_rng(0)
    q0 = [platform_posture(mech, b, p, T) for T in random_poses(24, rng)]
    J = mech.loop_jacobian(q0[0])
    print(
        f"nv {mech.model.nv}, constraint rank {np.linalg.matrix_rank(J)}, "
        f"passive {len(mech.idx_p)}, passive rank "
        f"{np.linalg.matrix_rank(J[:, mech.idx_p])}"
    )

    # frame Jacobians against finite differences, then RigidConstraintModel,
    # which has the opposite sign and on 4.x needs calc() first (not in 3.7)
    cols = []
    for dv in 1e-6 * np.eye(mech.model.nv):
        hi = mech.error(pin.integrate(mech.model, q0[0], dv))
        cols.append((hi - mech.error(pin.integrate(mech.model, q0[0], -dv))) / 2e-6)
    print(f"max |J_frames - J_fd| = {np.abs(J - np.array(cols).T).max():.1e}")
    m = mech.model
    cs = [
        pin.RigidConstraintModel(
            pin.ContactType.CONTACT_3D,
            m,
            m.frames[a].parentJoint,
            m.frames[a].placement,
            m.frames[c].parentJoint,
            m.frames[c].placement,
            pin.ReferenceFrame.LOCAL,
        )
        for a, c in mech.loops
    ]
    ds = [c.createData() for c in cs]
    for calc in (False, True):
        if calc and not hasattr(cs[0], "calc"):
            continue
        pin.computeJointJacobians(m, mech.data, q0[0])
        if calc:
            for c, d in zip(cs, ds):
                c.calc(m, mech.data, d)
        Jc = np.asarray(pin.getConstraintsJacobian(m, mech.data, cs, ds))
        print(
            f"max |J_frames + J_RigidConstraintModel| = {np.abs(J + Jc).max():.1e} "
            f"(rank {np.linalg.matrix_rank(Jc)}, calc() called: {calc})"
        )

    # reference fit: true parameters, leg lengths measured, pose measured
    x_true = rng.normal(0, 2e-3, len(mech.params))
    mech.set_params(x_true)
    q_true = [mech.newton(q) for q in q0]
    T_true = [mech.pose(q) for q in q_true]

    def errors(x, targets):
        """Pose error of every posture, loops closed for parameters ``x``."""
        mech.set_params(x)
        now = [mech.pose(mech.newton(q)) for q in q0]
        return np.concatenate(
            [pin.log6(T.actInv(n)).vector for T, n in zip(targets, now)]
        )

    x0 = np.zeros(len(x_true))
    mech.set_params(x0)
    T_nominal = [mech.pose(mech.newton(q)) for q in q0]
    t0 = time.perf_counter()
    J_exact = np.vstack([mech.pose_jacobian(mech.newton(q)) for q in q0])
    t1 = time.perf_counter()
    J_fd = fd_jacobian(lambda x: errors(x, T_nominal), x0)
    t2 = time.perf_counter()
    print(
        f"implicit vs finite-difference Jacobian: max {np.abs(J_exact - J_fd).max():.1e}"
        f" (time {t1 - t0:.2f} s vs {t2 - t1:.2f} s)"
    )
    rank, s = relative_rank(J_exact)
    print(f"rank {rank} of {J_exact.shape[1]}, condition {s[0] / s[-1]:.0f}")

    fit = least_squares(errors, x0, method="lm", xtol=1e-15, ftol=1e-15, args=(T_true,))
    print(
        f"noise-free fit through the loops: max |x - x_true| = "
        f"{np.abs(fit.x - x_true).max():.1e} m, {fit.nfev} evaluations"
    )

    # direct formula: length = |T p - b| - offset on the measured pose
    marker = mech.model.frames[mech.output].placement
    L = np.array([mech.measured(q) for q in q_true])
    tops = [T * marker.inverse() for T in T_true]

    def direct(x):
        x = x.reshape(6, 7)
        r = []
        for T, lengths in zip(tops, L):
            for i in range(6):
                d = T.act(p[i] + x[i, 3:6]) - (b[i] + x[i, :3])
                r.append(np.linalg.norm(d) - x[i, 6] - lengths[i])
        return np.array(r)

    print(f"direct formula at x_true: max {np.abs(direct(x_true)).max():.1e} m")
    fit_d = least_squares(direct, x0, method="lm", xtol=1e-15, ftol=1e-15)
    print(f"loop fit vs direct fit: max {np.abs(fit.x - fit_d.x).max():.1e} m")

    # every placement error of the leg joints, and both ends of each loop
    wide, b, p = platform()
    wide.params = [("joint", j, k) for j in range(2, 20) for k in range(6)]
    wide.params += [
        ("frame", f, k) for loop in wide.loops for f in loop for k in (0, 1, 2)
    ]
    poses = random_poses(60, np.random.default_rng(1))
    qs = [platform_posture(wide, b, p, T) for T in poses]
    rank, _ = relative_rank_nonzero(np.vstack([wide.pose_jacobian(q) for q in qs]))
    print(
        f"all leg joint placements and loop anchors: rank {rank} of {len(wide.params)}"
    )

    # base and marker frames free as well
    mech54, b, p = platform(frames=True)
    for scale in (1.0, 1 / 3):
        rows42, rows54 = [], []
        for T in random_poses(40, np.random.default_rng(1), scale):
            q = platform_posture(mech54, b, p, T)
            Jq = mech54.pose_jacobian(q)
            base = mech54.pose(q).inverse().action
            rows42.append(Jq[:, :42])
            rows54.append(np.hstack([Jq, base]))
        r42, s42 = relative_rank(np.vstack(rows42))
        r54, _ = relative_rank(np.vstack(rows54))
        print(
            f"range x{scale:.2f}: rank {r42} of 42 (condition "
            f"{s42[0] / s42[-1]:.0f}), with both frames {r54} of 54"
        )


def four_bar(axes, lengths=(0.2, 0.5, 0.4, 0.45)):
    """Crank (measured), coupler and rocker (passive) about parallel z axes."""
    crank, coupler, rocker, ground = lengths
    m = pin.Model()
    j1 = m.addJoint(0, pin.JointModelRZ(), pin.SE3.Identity(), "crank")
    j2 = m.addJoint(j1, pin.JointModelRZ(), translation(crank, 0, 0), "coupler")
    j3 = m.addJoint(0, pin.JointModelRZ(), translation(ground, 0, 0), "rocker")
    fa = frame(m, "a", j3, translation(rocker, 0, 0))
    fb = frame(m, "b", j2, translation(coupler, 0, 0))
    out = frame(m, "marker", j2, translation(0.25, 0.1, 0))
    params = [("joint", j, k) for j in (j1, j2, j3) for k in range(6)]
    params += [("frame", fa, k) for k in range(3)]
    params += [("frame", fb, k) for k in range(3)]
    return Mechanism(m, [(fa, fb)], axes, [m.joints[j1].idx_v], out, params)


def four_bar_reference(mech, lengths=(0.2, 0.5, 0.4, 0.45), angle=1.0, sign=1):
    crank, coupler, rocker, ground = lengths
    B = crank * np.array([np.cos(angle), np.sin(angle)])
    D = np.array([ground, 0.0])
    d = np.linalg.norm(D - B)
    along = (coupler**2 - rocker**2 + d**2) / (2 * d)
    h = np.sqrt(coupler**2 - along**2)
    u = (D - B) / d
    C = B + along * u + sign * h * np.array([-u[1], u[0]])
    q2 = np.arctan2(*(C - B)[::-1]) - angle
    q3 = np.arctan2(*(C - D)[::-1])
    return np.array([angle, q2, q3])


def check_four_bar():
    print("== planar four-bar")
    planar, spatial = four_bar((0, 1)), four_bar((0, 1, 2))
    q_ref = four_bar_reference(planar)
    print(f"reference loop error {np.abs(spatial.error(q_ref)).max():.1e} m")
    x = np.zeros(len(planar.params))
    x[planar.params.index(("joint", 3, 2))] = 1e-3  # rocker pivot 1 mm along z
    for name, mech in (("3 axes", spatial), ("x, y only", planar)):
        mech.set_params(x)
        q = mech.newton(q_ref)
        print(f"rocker pivot 1 mm along z, {name}: closed = {q is not None}")
        mech.set_params(0 * x)

    angles = np.linspace(-3.0, 3.0, 40)
    qs = [planar.follow(q_ref, [a]) for a in angles]
    J = np.vstack([planar.pose_jacobian(q) for q in qs])
    norms = np.linalg.norm(J, axis=0)
    J, used = J[:, norms > 1e-9], np.flatnonzero(norms > 1e-9)
    kept = []
    for k in range(J.shape[1]):  # greedy, as select_identifiable_parameters
        if relative_rank(J[:, kept + [k]])[0] > len(kept):
            kept.append(k)
    kept = used[kept]
    print(f"identifiable from the marker pose: {len(kept)} of {len(planar.params)}")

    x_true = np.zeros(len(planar.params))
    x_true[kept] = np.random.default_rng(2).normal(0, 2e-3, len(kept))
    planar.set_params(x_true)
    sols = [planar.newton(q) for q in qs]
    T_true = [planar.pose(q) for q in sols]
    worst = max(np.abs(planar.error(q)).max() for q in sols)

    def residual(v):
        full = np.zeros(len(planar.params))
        full[kept] = v
        planar.set_params(full)
        return np.concatenate(
            [
                pin.log6(T.actInv(planar.pose(planar.newton(q)))).vector
                for q, T in zip(qs, T_true)
            ]
        )

    fit = least_squares(
        residual, np.zeros(len(kept)), method="lm", xtol=1e-15, ftol=1e-15
    )
    print(
        f"noise-free fit: max |x - x_true| = {np.abs(fit.x - x_true[kept]).max():.1e}, "
        f"loop error {worst:.1e} m"
    )
    planar.set_params(0 * x_true)

    # assembly mode: Newton in one go against following the path
    ref_sign = np.sign(np.linalg.det(planar.loop_jacobian(q_ref)[:, planar.idx_p]))
    grid = np.linspace(-np.pi, np.pi, 181)
    for name, solve in (
        ("one Newton solve", lambda a: planar.newton(planar.with_measured(q_ref, [a]))),
        ("path of 20 steps", lambda a: planar.follow(q_ref, [a])),
    ):
        other = failed = 0
        for a in grid:
            q = solve(a)
            if q is None:
                failed += 1
                continue
            det = np.linalg.det(planar.loop_jacobian(q)[:, planar.idx_p])
            truth = four_bar_reference(planar, angle=a)
            wrong = np.linalg.norm(planar.pose(q).translation) - np.linalg.norm(
                planar.pose(truth).translation
            )
            assert (abs(wrong) > 1e-6) == (np.sign(det) != ref_sign)
            other += np.sign(det) != ref_sign
        print(f"{name}: {other} of {len(grid)} in the other assembly, {failed} failed")

    # a parallelogram passes through a singular posture when it is flat
    dims = (0.2, 0.45, 0.2, 0.45)
    para = four_bar((0, 1), dims)
    for a in (1.0, 0.1, 0.01, 0.0):
        q = np.array([a, -a, a])  # closed: coupler parallel to the ground link
        # side "a" sits on the rocker tip, side "b" on the coupler tip
        Jp = para.loop_jacobian(q)[:, para.idx_p]
        s = np.linalg.svd(Jp, compute_uv=False)
        print(
            f"parallelogram at {a:4.2f} rad: loop error "
            f"{np.abs(para.error(q)).max():.0e} m, smallest/largest singular "
            f"value {s[-1] / s[0]:.1e}"
        )

    # a crank that cannot turn fully: the unreachable posture must be reported
    short = (0.4, 0.3, 0.3, 0.45)
    rocking = four_bar((0, 1), short)
    ref = four_bar_reference(rocking, short, angle=0.6)
    print(f"unreachable posture returns {rocking.follow(ref, [2.5])}")


if __name__ == "__main__":
    print(f"pinocchio {pin.__version__}")
    check_platform()
    check_four_bar()
