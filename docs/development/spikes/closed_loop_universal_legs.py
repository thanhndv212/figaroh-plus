"""Check of the closed-loop design on legs with universal joints at both ends.

Companion of ``closed_loop_formulation.py`` for the decision record of #299.
Each leg is a universal joint, a ball screw whose rod can turn, and another
universal joint, closed on the platform by a rigid connection. Dimensions and
noise levels are invented; not library code and not the prototype.

Run: ``python docs/development/spikes/closed_loop_universal_legs.py``
"""

import numpy as np
import pinocchio as pin
from closed_loop_formulation import (
    Mechanism,
    frame,
    platform,
    random_poses,
    relative_rank,
    translation,
)

LEAD = 5e-3  # m per turn
OFFSET = 10e-3  # distance between the two axes of a universal joint, m


def log3_derivative(R):
    """``pin.Jlog3``, which returned NaN for one rotation of 2.3e-8 rad on
    3.7.0, 4.1.0 and 4.2.0. Newton passes such angles as a loop closes."""
    w = pin.log3(R)
    if np.linalg.norm(w) > 1e-4:
        return pin.Jlog3(R)
    W = pin.skew(w)
    return np.eye(3) + W / 2 + W @ W / 12


class RigidMechanism(Mechanism):
    """Loops on all six axes: translation, then the rotation vector."""

    def error(self, q):
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        out = []
        for a, b in self.loops:
            aMb = self.data.oMf[a].actInv(self.data.oMf[b])
            out += [aMb.translation, pin.log3(aMb.rotation)]
        return np.concatenate(out)

    def _loop_rows(self, twist_of):
        rows = []
        for a, b in self.loops:
            aMb = self.data.oMf[a].actInv(self.data.oMf[b])
            Ta, Tb, R = twist_of(a), twist_of(b), aMb.rotation
            rows.append(R @ Tb[:3] - Ta[:3] + pin.skew(aMb.translation) @ Ta[3:])
            rows.append(log3_derivative(R) @ (Tb[3:] - R.T @ Ta[3:]))
        return np.vstack(rows)

    def sensitivities(self, q):
        """Pose derivative by parameters and by measured joints, loops closed."""
        J = self.loop_jacobian(q)
        Rx = self._loop_rows(self._param_twist)
        solved = -np.linalg.solve(J[:, self.idx_p], np.hstack([Rx, J[:, self.idx_m]]))
        Jo = pin.getFrameJacobian(self.model, self.data, self.output, pin.LOCAL)
        out = Jo[:, self.idx_p] @ solved
        n = Rx.shape[1]
        return (
            out[:, :n] + self._param_twist(self.output),
            out[:, n:] + Jo[:, self.idx_m],
        )


def universal_platform(lead=0.0, offset=OFFSET):
    """``lead`` 0: the slide is the true extension, as a linear scale reads it.
    Otherwise the slide is the motor angle times the lead, and turning the rod
    changes the length: the spin is then a helical joint."""
    _, b, p = platform()
    m = pin.Model()
    top = m.addJoint(0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "platform")
    loops, params, slides, spins = [], [], [], []
    here = pin.SE3.Identity()
    for i in range(6):
        rx = m.addJoint(0, pin.JointModelRX(), translation(*b[i]), f"rx{i}")
        ry = m.addJoint(rx, pin.JointModelRY(), translation(0, 0, offset), f"ry{i}")
        pz = m.addJoint(ry, pin.JointModelPZ(), here, f"pz{i}")
        kind = pin.JointModelHZ(lead / (2 * np.pi)) if lead else pin.JointModelRZ()
        last = m.addJoint(pz, kind, here, f"spin{i}")
        spins.append(m.joints[last].idx_q)
        ux = m.addJoint(last, pin.JointModelRX(), here, f"ux{i}")
        uy = m.addJoint(ux, pin.JointModelRY(), translation(0, 0, offset), f"uy{i}")
        fa = frame(m, f"leg{i}", uy, here)
        fb = frame(m, f"top{i}", top, translation(*p[i]))
        loops.append((fa, fb))
        slides.append(m.joints[pz].idx_v)
        params += [("joint", rx, k) for k in range(3)]
        params += [("frame", fb, k) for k in range(3)]
        params += [("joint", pz, 2)]
    out = frame(m, "marker", top, translation(0.1, 0.05, 0.03))
    mech = RigidMechanism(m, loops, range(6), slides, out, params)
    mech.spins = spins
    return mech


def posture(mech, T):
    """Close the legs with the platform held at pose ``T``."""
    q = pin.neutral(mech.model)
    q[:7] = pin.SE3ToXYZQUAT(T)
    q[mech.measured_q] = 0.6
    passive, mech.idx_p = mech.idx_p, np.arange(6, mech.model.nv)
    q = mech.newton(q, max_iter=60)
    mech.idx_p = passive
    return q


def prepare(mech):
    by_v = {j.idx_v: j.idx_q for j in mech.model.joints if j.nv}
    mech.measured_q = [by_v[v] for v in mech.idx_m]
    return mech


def fit(mech, starts, lengths, poses, iterations=6):
    """Gauss-Newton on the pose error, loops closed with ``lengths``."""
    x = np.zeros(len(mech.params))
    for _ in range(iterations):
        mech.set_params(x)
        J, r = [], []
        for q0, qm, T in zip(starts, lengths, poses):
            q = mech.newton(mech.with_measured(q0, qm))
            r.append(pin.log6(T.actInv(mech.pose(q))).vector)
            J.append(mech.sensitivities(q)[0])
        x = x - np.linalg.lstsq(np.vstack(J), np.concatenate(r), rcond=None)[0]
    mech.set_params(x)
    return x


def held_out(mech, starts, lengths, poses):
    e = []
    for q0, qm, T in zip(starts, lengths, poses):
        q = mech.newton(mech.with_measured(q0, qm))
        e.append(np.linalg.norm(T.actInv(mech.pose(q)).translation))
    return 1e3 * np.sqrt(np.mean(np.square(e)))


def check_mobility(poses):
    print("== mobility and derivatives")
    mech = prepare(universal_platform())
    q = posture(mech, poses[0])
    Jp = mech.loop_jacobian(q)[:, mech.idx_p]
    print(
        f"rod turns: {Jp.shape[0]} equations, {Jp.shape[1]} passive velocities, "
        f"rank {np.linalg.matrix_rank(Jp)}"
    )
    # a rod that cannot turn: the same closed posture without its spin columns
    J = mech.loop_jacobian(q)
    spin = [j.idx_v for j in mech.model.joints if j.nv and j.idx_q in mech.spins]
    J = np.delete(J, spin, axis=1)
    print(
        f"rod fixed: {J.shape[0]} equations, {J.shape[1]} joint velocities with "
        f"the slides, rank {np.linalg.matrix_rank(J)}, "
        f"mobility {J.shape[1] - np.linalg.matrix_rank(J)}"
    )
    q = mech.newton(posture(mech, poses[0]))
    Jx, Jm = mech.sensitivities(q)
    T0, qm, step = mech.pose(q), mech.measured(q), 1e-6
    fd = []
    for k in range(42 + 6):
        hi = []
        for s in (step, -step):
            x, dq = np.zeros(42), np.zeros(6)
            if k < 42:
                x[k] = s
            else:
                dq[k - 42] = s
            mech.set_params(x)
            T = mech.pose(mech.newton(mech.with_measured(q, qm + dq)))
            hi.append(pin.log6(T0.actInv(T)).vector)
        fd.append((hi[0] - hi[1]) / (2 * step))
    mech.set_params(np.zeros(42))
    print(
        f"implicit vs finite-difference derivatives: "
        f"{np.abs(np.hstack([Jx, Jm]) - np.array(fd).T).max():.1e}"
    )


def check_models(train, test):
    print(f"== noise-free fits of 42 parameters ({len(train)} postures)")
    x_true = np.random.default_rng(5).normal(0, 2e-3, 42)
    truth = prepare(universal_platform(lead=LEAD))
    data = {}
    for name, poses in (("train", train), ("test", test)):
        truth.set_params(np.zeros(42))
        starts = [posture(truth, T) for T in poses]
        truth.set_params(x_true)
        qs = [truth.newton(q) for q in starts]
        motor = [truth.measured(q) for q in qs]
        spin = np.array([q[truth.spins] for q in qs])
        scale = [m + LEAD * s / (2 * np.pi) for m, s in zip(motor, spin)]
        data[name] = poses, motor, scale, [truth.pose(q) for q in qs], spin
    spin = np.degrees(data["train"][4])
    print(
        f"rod rotation {spin.min():.0f} to {spin.max():.0f} deg, i.e. "
        f"{np.ptp(spin) / 360 * LEAD * 1e3:.2f} mm of length"
    )
    cases = (
        ("motor reading, helical spin", LEAD, OFFSET, 1),
        ("scale reading, free spin", 0.0, OFFSET, 2),
        ("motor reading, rotation ignored", 0.0, OFFSET, 1),
        ("scale reading, joint offsets ignored", 0.0, 0.0, 2),
    )
    for name, lead, offset, column in cases:
        mech = prepare(universal_platform(lead=lead, offset=offset))
        starts = [posture(mech, T) for T in data["train"][0]]
        x = fit(mech, starts, data["train"][column], data["train"][3])
        mech.set_params(np.zeros(42))
        starts = [posture(mech, T) for T in data["test"][0]]
        before = held_out(mech, starts, data["test"][column], data["test"][3])
        mech.set_params(x)
        after = held_out(mech, starts, data["test"][column], data["test"][3])
        print(
            f"{name}: held-out {before:.3f} -> {after:.2e} mm, "
            f"max |x - x_true| {1e3 * np.abs(x - x_true).max():.1e} mm"
        )


def check_noise(train, test):
    """First-order covariance of the fit; no random draws."""
    print("== noise, first order")
    mech = prepare(universal_platform())
    parts = {}
    for name, poses in (("train", train), ("test", test)):
        rows = []
        for T in poses:
            q = posture(mech, T)
            Jx, Jm = mech.sensitivities(q)
            rows.append((np.hstack([Jx, Jm * mech.measured(q)]), Jm))
        parts[name] = rows
    for n in (42, 48):
        rank, s = relative_rank(np.vstack([J[:, :n] for J, _ in parts["train"]]))
        print(f"{n} parameters: rank {rank}, condition {s[0] / s[-1]:.0f}")
    print(
        "pose noise / leg noise: held-out position error from the fit, "
        "leg noise ignored -> propagated; 48 parameters; std of a leg gain"
    )
    for pos, rot, leg in (
        (3e-4, 1e-3, 5e-6),
        (1e-4, 5e-4, 5e-6),
        (1e-4, 5e-4, 5e-5),
        (1e-5, 5e-5, 5e-5),
    ):
        pose = np.diag([pos**2] * 3 + [rot**2] * 3)
        covs = {}
        for n, propagate in ((42, False), (42, True), (48, True)):
            A, B = np.zeros((n, n)), np.zeros((n, n))
            for J, Jm in parts["train"]:
                S = pose + leg**2 * Jm @ Jm.T
                W = np.linalg.inv(S if propagate else pose)
                JW = J[:, :n].T @ W
                A += JW @ J[:, :n]
                B += JW @ S @ JW.T
            Ai = np.linalg.inv(A)
            covs[n, propagate] = Ai @ B @ Ai
        rms = {
            key: 1e6
            * np.sqrt(
                np.mean(
                    [
                        np.trace(J[:3, : key[0]] @ C @ J[:3, : key[0]].T)
                        for J, _ in parts["test"]
                    ]
                )
            )
            for key, C in covs.items()
        }
        gain = np.sqrt(np.diag(covs[48, True])[42:].max())
        print(
            f"{1e6 * pos:.0f} um, {1e3 * rot:g} mrad / {1e6 * leg:.0f} um: "
            f"{rms[42, False]:.1f} -> {rms[42, True]:.1f} um; "
            f"{rms[48, True]:.1f} um; {100 * gain:.3f} %"
        )


if __name__ == "__main__":
    print(f"pinocchio {pin.__version__}")
    rng = np.random.default_rng(0)
    train, test = random_poses(60, rng), random_poses(30, rng)
    check_mobility(train)
    check_models(train, test)
    check_noise(train, test)
