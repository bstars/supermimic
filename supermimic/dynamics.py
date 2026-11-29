import torch
from torch import nn


from mjlab.utils.lab_api.math import quat_inv, quat_mul, axis_angle_from_quat
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat, quat_mul, quat_inv



class GenCoordDynamics(nn.Module):
    """
    Full state: 
        1. qpos: [root_pos_w, root_quat_w, joint_pos]
        2. qvel: [root_lin_vel_w, root_ang_vel_w, joint_vel]
    
    Rep state: [root_z, projected_gravity, root_lin_vel_b, root_ang_vel_b, joint_pos, joint_vel]
    Prediction: [delta_v_b, delta_w_b, delta_joint_vel] (acceleration in generalized coordinate)

    https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/representations.py#L453
    """