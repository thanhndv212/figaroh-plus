# Copyright [2021-2027] Thanh Nguyen

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configurations of a model from the recorded joints only (#303, #304)."""

import numpy as np
import pinocchio as pin


def one_dof_joint(model, name):
    if not model.existJointName(name):
        raise ValueError(
            f"joint '{name}' is not in the model, which has {list(model.names)[1:]}"
        )
    joint = model.joints[model.getJointId(name)]
    if joint.nv != 1:
        raise ValueError(f"joint '{name}' has {joint.nv} degrees of freedom, not 1")
    return joint


def joint_states(model, q0, joint_names, q, dq, ddq):
    """A function that gives ``(q, v, a)`` of the model for one sample.

    Arrays are (n_samples, n_joints). Joints without data stay at ``q0``.
    """
    moving = [one_dof_joint(model, name) for name in joint_names]
    base = np.array(q0, dtype=float)
    neutral = pin.neutral(model)
    for joint in moving:
        part = slice(joint.idx_q, joint.idx_q + joint.nq)
        base[part] = neutral[part]
    index = [joint.idx_v for joint in moving]
    pose, v, a = (np.zeros((len(q), model.nv)) for _ in range(3))
    pose[:, index], v[:, index], a[:, index] = q, dq, ddq
    return lambda i: (pin.integrate(model, base, pose[i]), v[i], a[i])
