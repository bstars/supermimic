import mujoco
import numpy as np
import torch
from torch import nn

from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_from_angle_axis, quat_inv, quat_mul, quat_apply, quat_apply_inverse, yaw_quat


class ForwardKinematics(nn.Module):
    #
    # Differentiable forward kinematics for a single floating-based robot with hinge joints
    # qpos contains: [root_pos_w, root_quat_w, joint_pos], shape [nq,]=[3+4+num_joints,]
    # qvel contains: [root_lin_vel_w, root_ang_vel_w, joint_vel], shape [nv,]=[3+3+num_joints,]
    #

    def __init__(
        self, 
        mj_model: mujoco.MjModel,
        root_joint_name: str,
        body_ids: np.array,
        device="cpu"
    ):
        """
        :param mj_model: The description of the robot
        :param root_joint_name: Name of the free joint
        :param body_ids: [num_bodies, ], which body to compute forward kinematics
        """

        super().__init__()

        root_joint_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, root_joint_name)
        assert root_joint_id != -1
        self.root_body_id = int(mj_model.jnt_bodyid[root_joint_id])
        self.root_body_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, self.root_body_id)
        self.root_qpos_addr = int(mj_model.jnt_qposadr[root_joint_id])

        self.joint_ids = np.flatnonzero(mj_model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        self.joint_qpos_addr = torch.as_tensor(mj_model.jnt_qposadr[self.joint_ids], dtype=torch.long).to(device)
        self.joint_qvel_addr = torch.as_tensor(mj_model.jnt_dofadr[self.joint_ids], dtype=torch.long).to(device)


        #
        # Spiritually, we construct a table where
        #   1. rows are bodies, row_of maps from body_id to row index
        #   2. columns are joints, col_of maps from joint_id to column index
        #   3. each row contains the joints between a body and its parent
        # 
        # The rows information:
        #   1. self.body_order maps row index to body id, also the order to compute and store each body
        #   2. self.parent_rows is the parent row index of each row
        #
        # The columns information
        #   1. self.joint_order maps column index to joint id
        #   2. self.joint_cols maps row index to joints between the row and its parent
        #
        self.row_of = {self.root_body_id: 0}
        self.body_order = [self.root_body_id]
        self.parent_rows = [-1]

        self.col_of = {joint_id : col for col, joint_id in enumerate(self.joint_ids)}
        self.joint_order = [joint_id for joint_id in self.joint_ids]
        self.joint_cols = [[]]  

        for body_id in range(self.root_body_id + 1, mj_model.nbody):

            # 
            # Row information
            #
            parent_id = int(mj_model.body_parentid[body_id])
            if parent_id not in self.row_of.keys(): continue
            self.parent_rows.append(self.row_of[parent_id])
            self.row_of[body_id] = len(self.body_order)
            self.body_order.append(body_id)

            #
            # Column information
            #
            first = int(mj_model.body_jntadr[body_id]) # first joint between body_id and its parent
            count = int(mj_model.body_jntnum[body_id]) # num of joints between body_id and its parent
            joint_ids = range(first, first+count)
            self.joint_cols.append(
                [self.col_of[j] for j in joint_ids]
            )

        #
        # Body geometry under mj_model.qpos0, indexed by row
        #   default_body_pos: body position relative to its parent
        #   default_body_quat: body orientation relative to its parent
        # 
        # Joint geometry, indexed by column
        #   default_joint_anchor: pivot position relative to child
        #   default_joint_axis: joint rotation axis relative to child
        #
        self.default_body_pos = torch.tensor(mj_model.body_pos[self.body_order], dtype=torch.float32, device=device)
        self.default_body_quat = torch.tensor(mj_model.body_quat[self.body_order], dtype=torch.float32, device=device)
        self.default_joint_anchor = torch.tensor(mj_model.jnt_pos[self.joint_order], dtype=torch.float32, device=device)
        self.default_joint_axis = torch.tensor(mj_model.jnt_axis[self.joint_order], dtype=torch.float32, device=device)
        self.default_joint_angle = torch.tensor(mj_model.qpos0[mj_model.jnt_qposadr[self.joint_order]], dtype=torch.float32, device=device)

    def forward(self, qpos: torch.Tensor, qvel: torch.Tensor):
        """
        :param qpos: [batch, nq]
        :param qvel: [batch, nv]
        """
        batch = qpos.shape[0]
        addr = self.root_qpos_addr
        joint_angle = qpos[:, self.joint_qpos_addr] - self.default_joint_angle

        body_pos = [qpos[:, addr:addr+3]]
        body_quat = [
            torch.nn.functional.normalize(qpos[:, addr+3:addr+7], dim=-1)
        ]

        for row in range(1, len(self.body_order)):
            parent_row = self.parent_rows[row]
            parent_pos = body_pos[parent_row]
            parent_quat = body_quat[parent_row]

            # apply child's default pose relative to parent
            pos = parent_pos + quat_apply(parent_quat, self.default_body_pos[row].expand(batch, -1))
            quat = quat_mul(parent_quat, self.default_body_quat[row].expand(batch, -1))

            # apply hinge joints
            for col in self.joint_cols[row]:
                anchor = self.default_joint_anchor[col].expand(batch, -1)
                axis = self.default_joint_axis[col].expand(batch, -1)

                # Find the joint pivot in the world frame before rotation.
                anchor_w = pos + quat_apply(quat, anchor)

                # Rotate the body about the joint's local axis.
                rotation = quat_from_angle_axis(joint_angle[:, col], axis)
                quat = quat_mul(quat, rotation)

                # Move the body origin so the joint pivot stays fixed.
                pos = anchor_w - quat_apply(quat, anchor)