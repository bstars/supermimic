
import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mjlab.utils.lab_api.math import quat_apply, quat_from_angle_axis, quat_mul



"""
In MuJoCo, a joint is defined inside the child body and specifies its motion relative to its parent.

When two bodies are connected by multiple joints (), it works as a chain:

  ● P : Parent body (fixed)
  ● C : Child body (moving)
  ⊗ A : First hinge joint
  ⊗ B : Second hinge joint
  --- : Conceptual kinematic connection

-----------------------------------------------------------------------------
Step 1: Initial configuration (q_A = 0°, q_B = 0°)
-----------------------------------------------------------------------------

      ⊗ A----------⊗ B----------● C
    (0,0)        (1,0)        (2,0)
      |
      |
      ● P
    (0,-1)

-----------------------------------------------------------------------------
Step 2: Rotate around A by +90° (q_A = 90°, q_B = 0°)
-----------------------------------------------------------------------------

      ● C (0,2)
      |
      |
      ⊗ B (0,1)
      |
      |
      ⊗ A (0,0)
      |
      |
      ● P (0,-1)

  Joint A rotates everything downstream, including joint B and body C.

-----------------------------------------------------------------------------
Step 3: Rotate around B by -90° (q_A = 90°, q_B = -90°)
-----------------------------------------------------------------------------

      ⊗ B----------● C
    (0,1)        (1,1)
      |
      |
      ⊗ A (0,0)
      |
      |
      ● P (0,-1)

After step 3, the pivot position of joint A relative to body C has changed !
"""

class ForwardKinematics(nn.Module):
    def __init__(
        self,
        model: mujoco.MjModel,
        body_names, 
        namespace=""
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
        #   3. Each row contains the joints between a body and its parent
        #
        # Row information:
        #   row_of:         body id -> row index
        #   body_order:     row index -> body id
        #   parent_rows:    row index -> parent row index
        #
        # Col information:
        #   joint_order:    col index -> joint id
        #   joint_cols:     row index-> column index between body and its parent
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
        self.register_buffer("joint_ref", torch.tensor(model.qpos0[model.jnt_qposadr[self.joint_order]], dtype=torch.float32)) # [num_robot_joints]


        #
        # Body information, indexed by row
        #   body_offset_pb:  body's origin position relative to its parent body's origin
        #   body_quat_pb:    body's frame orientation relative to its parent body's frame
        # Both expressed in parent body's frame at default joint configuration, _pb stands for "parent body"
        #
        body_offset_pb = torch.tensor(model.body_pos[self.body_order], dtype=torch.float32)  # [num_robot_bodies, 3]
        body_quat_pb = torch.tensor(model.body_quat[self.body_order], dtype=torch.float32)   # [num_robot_bodies, 4]

        #
        # Joint information, indexed by column
        #   joint_axis_cb:  joint's unit rotation axis
        #   joint_pivot_cb: joint's pivot position relative to child body's origin
        # Both expressed in child body's frame at default joint configuration, _cb stands for "child body"
        #
        joint_axis_cb = torch.tensor(model.jnt_axis[self.joint_order], dtype=torch.float32)  # [num_robot_joints, 3]
        joint_pivot_cb = torch.tensor(model.jnt_pos[self.joint_order], dtype=torch.float32)  # [num_robot_joints, 3]


        #
        # Construct a frame at each joint pivot
        #
        # At default configuration, each joint frame has the same orientation as child body frame
        # Precompute fixed transform along the chain
        #   Parent body -> 1st joint -> 2nd joint -> ... -> Nth joint -> Child body
        #
        # joint_offset_pf:  joint's pivot position relative to its parent body's origin or previous joint's pivot
        # joint_quat_pf:    joint's frame orientation relative to its parent body's frame or previous joint's frame
        # body_offset_pf:   body's origin position relative to its parent body's origin or previous joint's pivot
        # body_quat_pf:     body's frame orientation relative to its parent body's frame or previous joint's frame
        # joint_axis_pf:    joint's rotation axis
        # All expressed in previous frame at default joint configuration, _pf stands for "previous frame"
        #
        identity = torch.tensor([1., 0., 0., 0.], dtype=torch.float32)
        joint_offset_pf = torch.zeros_like(joint_pivot_cb)          # [num_robot_joints, 3]
        joint_quat_pf = identity.repeat(len(self.joint_order), 1)   # [num_robot_joints, 4]
        body_offset_pf = body_offset_pb.clone()                     # [num_robot_bodies, 3]
        body_quat_pf = body_quat_pb.clone()                         # [num_robot_bodies, 4]

        for row, cols in enumerate(self.joint_cols):

            if not cols: continue

            #
            # parent body frame -> first joint frame
            #
            first = cols[0]
            joint_offset_pf[first] = body_offset_pb[row] + quat_apply(body_quat_pb[row], joint_pivot_cb[first])
            joint_quat_pf[first] = body_quat_pb[row]

            #
            # previous joint frame -> current joint frame
            #
            for prev, curr in zip(cols[:-1], cols[1:]):
                joint_offset_pf[curr] = joint_pivot_cb[curr] - joint_pivot_cb[prev]

            #
            # last joint frame -> child body frame
            #
            last = cols[-1]
            body_offset_pf[row] = -joint_pivot_cb[last]
            body_quat_pf[row] = identity

        joint_axis_pf = quat_apply(joint_quat_pf, joint_axis_cb)

        #
        # Fixed transform at default joint configuration
        #
        self.register_buffer("joint_offset_pf", joint_offset_pf)
        self.register_buffer("joint_quat_pf", joint_quat_pf)
        self.register_buffer("body_offset_pf", body_offset_pf)
        self.register_buffer("body_quat_pf", body_quat_pf)
        self.register_buffer("joint_axis_pf", joint_axis_pf)


    def forward(self, qpos: torch.Tensor, qvel: torch.Tensor):
        pos = qpos[..., 0:3]    # [..., 3]
        quat = qpos[..., 3:7]   # [..., 4]
        angle = qpos[..., self.joint_qpos_addr] # [..., num_robot_joints]

        vel = qvel[..., 0:3]    # [..., 3]
        omega = qvel[..., 3:6]   # [..., 3]
        speed = qvel[..., self.joint_qvel_addr] # [..., num_robot_joints]

        #
        # Initialize root state
        #
        quat = F.normalize(quat, dim=-1)
        states = [(pos, quat, vel, omega)]

        #
        # Joint rotation and velocity and current joint configuration
        #
        angle = angle - self.joint_ref
        delta = quat_from_angle_axis(
            angle, # [..., num_robot_joints]
            self.joint_axis_pf.expand(*angle.shape, -1) # [..., num_robot_joints, 3]
        ) # [..., num_robot_joints, 4]

        joint_quat = quat_mul(
            delta, # [..., num_robot_joints, 4]
            self.joint_quat_pf.expand(*delta.shape) # [..., num_robot_joints, 4]
        ) # [..., num_robot_joints, 4]

        joint_omega = speed[..., None] * self.joint_axis_pf # [..., num_robot_joints, 3]


        #
        # Forworld kinematics in world frame
        #
        for row in range(1, len(self.body_order)):

            #
            # initialize from parent body state
            #
            parent = self.parent_rows[row]
            pos, quat, vel, omega = states[parent]

            #
            # Parent body -> 1st joint -> 2nd joint -> ... -> Nth joint
            #
            cols = self.joint_cols[row]
            for col in cols:

                # previous frame origin -> current joint pivot
                offset = quat_apply(
                    quat, # [..., 4]
                    self.joint_offset_pf[col].expand_as(pos) # [..., 3]
                )

                # joint pivot position and linear velocity
                pos = pos + offset
                vel = vel + torch.linalg.cross(omega, offset)


                # joint frame orientation and angular velocity
                omega = omega + quat_apply(quat, joint_omega[..., col, :]) # [..., 3]
                quat = quat_mul(quat, joint_quat[..., col, :]) # [..., 4]

            #
            # Nth joint -> Child body
            #
            offset = quat_apply(
                quat, # [..., 4]
                self.body_offset_pf[row].expand_as(pos) # [..., 3]
            )
            # child body origin position and linear velocity
            pos = pos + offset
            vel = vel + torch.linalg.cross(omega, offset)

            # child body orientation and angular velocity, angular velocity does not need computation
            # The child body is rigidly attached to either the last joint frame
            # or the parent body frame (if there are no joints), so it shares
            # the same world-frame angular velocity as the previous frame,
            # even if their orientations differ.
            quat = quat_mul(
                quat, # [..., 4]
                self.body_quat_pf[row].expand_as(quat),
            )

            # Save child body state
            states.append((pos, quat, vel, omega))

        #
        # Collect tracked body states
        #
        selected = [states[row] for row in self.output_rows]

        pos, quat, vel, omega = [ torch.stack(x, dim=-2) for x in zip(*selected) ]

        return pos, quat, vel, omega

        


if __name__ == "__main__":

    import os
    from mjlab.envs import ManagerBasedRlEnv
    from scipy.io import loadmat

    from tasks.motion_tracking.env import make_env_cfg
    import g1

    device = "cuda:0"
    cfg = make_env_cfg(
        num_envs=4,
        env_spacing=2.0,
        motions=["walk1_subject1", "dance1_subject2", "dance1_subject3"],
        num_future_frames=5,
        num_future_spacing=10,
        data_num_frames=2000,
        debug_vis=False,
    )
    env = ManagerBasedRlEnv(cfg, device=device, render_mode=None)

    fk = ForwardKinematics(
        env.sim.mj_model,
        body_names=g1.G1_TRACKED_BODY_NAMES,
        namespace="robot"
    ).to(device)


    motion = "walk1_subject2"
    path = os.path.join(g1.LAFAN1_INTERPOLATED_PATH, motion+".mat")
    mat = loadmat(path)
    start_frame, end_frame = 500, 4000
    q_hist, qdot_hist, poses_hist, vels_hist = mat["q_hist"], mat["qdot_hist"], mat["poses_hist"], mat["vels_hist"]
    q_hist = mat["q_hist"][start_frame:end_frame]
    qdot_hist = mat["qdot_hist"][start_frame:end_frame]
    poses_hist = mat["poses_hist"][start_frame:end_frame]
    vels_hist = mat["vels_hist"][start_frame:end_frame]


    q_hist = torch.tensor(q_hist, dtype=torch.float32, device=device)
    qdot_hist = torch.tensor(qdot_hist, dtype=torch.float32, device=device)
    poses_hist = torch.tensor(poses_hist, dtype=torch.float32, device=device)
    vels_hist = torch.tensor(vels_hist, dtype=torch.float32, device=device)
    qdot_hist[:, 3:6] = quat_apply(q_hist[:, 3:7], qdot_hist[:, 3:6])


    print(q_hist.shape, qdot_hist.shape, poses_hist.shape, vels_hist.shape)

    body_pos_pred, body_quat_pred, body_lin_vel_pred, body_ang_vel_pred = fk(q_hist, qdot_hist)
    print(
        torch.max(torch.abs(body_pos_pred - poses_hist[..., 0:3])).item(),
        torch.max(torch.abs(body_quat_pred - poses_hist[..., 3:7])).item(),
        torch.max(torch.abs(body_lin_vel_pred - vels_hist[..., 0:3])).item(),
        torch.max(torch.abs(body_ang_vel_pred - vels_hist[..., 3:6])).item()
    )