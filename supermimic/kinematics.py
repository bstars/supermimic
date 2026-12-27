import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_from_angle_axis,
    quat_mul,
)

"""
In MuJoCo, a joint is defined inside the child body and specifies its motion relative to its parent.

"""

class ForwardKinematics(nn.Module):
    """
    Differentiable forward kinematics for a floating-based robot
    with hinge joints.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        body_names,
        namespace="",
    ):
        super().__init__()
        prefix = f"{namespace}/" if namespace else ""
        body_ids = [model.body(prefix + name).id for name in body_names]

        #
        # root joint information
        #
        root_joint_id = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE).item()

        self.root_body_id = int(model.jnt_bodyid[root_joint_id])
        self.root_qpos_addr = int(model.jnt_qposadr[root_joint_id])
        self.root_qvel_addr = int(model.jnt_dofadr[root_joint_id])

        

        #
        # Construct the kinematic tree
        #
        # Conceptually, we construct a table where
        #   1. Rows are bodies
        #   2. Cols are joints
        #   3. each row contains the joints between a body and its parent
        #
        # Row information:
        #   row_of:         body id -> row index
        #   body_order:     row index -> body id
        #   parent_rows:    row index -> parent row index
        #
        # Col information:
        #   joint_order:    col index -> joint id
        #   joint_cols:     row -> column index between body and its parent
        #
        self.row_of = {self.root_body_id: 0}
        self.body_order = [self.root_body_id]
        self.parent_rows = [-1]

        self.joint_order = []
        self.joint_cols = [[]]

        for body_id in range(self.root_body_id+1, model.nbody):

            #
            # Row information
            #
            parent_id = int(model.body_parentid[body_id])
            if parent_id not in self.row_of: continue

            self.row_of[body_id] = len(self.body_order)
            self.body_order.append(body_id)
            self.parent_rows.append(self.row_of[parent_id])

            #
            # Col information
            #
            first = int(model.body_jntadr[body_id]) # first joint id between body_id and its parent
            count = int(model.body_jntnum[body_id]) # num of joints between body_id and its parent
            col = len(self.joint_order)

            self.joint_order.extend(range(first, first+count))
            self.joint_cols.append(range(col, col+count))

        if (model.jnt_type[self.joint_order] != mujoco.mjtJoint.mjJNT_HINGE).any():
            raise ValueError("Only hinge joints are supported below the root")

        #
        # Tracked bodies
        #
        self.output_rows = [self.row_of[i] for i in body_ids]

        #
        # Joint addr, indexed by column
        #
        self.register_buffer("joint_qpos_addr", torch.tensor(model.jnt_qposadr[self.joint_order], dtype=torch.long))
        self.register_buffer("joint_qvel_addr", torch.tensor(model.jnt_dofadr[self.joint_order], dtype=torch.long))

        #
        # Body information, indexed by row
        #   body_pos:   the position of the child body's origin relative to its parent body's origin, 
        #   body_quat:  the orientation of the child body relative to its parent body
        # Both expressed in the parent frame, at the reference joint configuration
        #
        self.register_buffer("body_pos", torch.tensor(model.body_pos[self.body_order], dtype=torch.float32))    # [num_robot_bodies, 3]
        self.register_buffer("body_quat", torch.tensor(model.body_quat[self.body_order], dtype=torch.float32))  # [num_robot_bodies, 3]

        #
        # Joint information, indexed by column
        #   joint_axis: unit rotation axis, expressed in the child body frame.
        #   joint_anchor: position of the joint pivot relative to the child body origin, expressed in the child body frame
        #
        self.register_buffer("joint_axis", torch.tensor(model.jnt_axis[self.joint_order], dtype=torch.float32))
        self.register_buffer("joint_anchor", torch.tensor(model.jnt_pos[self.joint_order], dtype=torch.float32))
        self.register_buffer("joint_ref", torch.tensor(model.qpos0[model.jnt_qposadr[self.joint_order]], dtype=torch.float32))

        


if __name__ == "__main__":
    import g1
    model, data, _ = g1.create_g1_scene()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    fk = ForwardKinematics(
        model, g1.G1_TRACKED_BODY_NAMES
    ).to(device)
