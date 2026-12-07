from __future__ import annotations
import os


from scipy.io import loadmat
import numpy as np
import torch
import mujoco
import copy

from dataclasses import dataclass
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.entity import Entity

from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat, quat_mul, quat_inv
from mjlab.viewer.debug_visualizer import DebugVisualizer

import g1

from mjlab.tasks.tracking.mdp.commands import MotionCommand