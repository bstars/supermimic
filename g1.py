LAFAN1_PATH = "/home/jiarui/Desktop/Dataset/LAFAN1/g1"
LAFAN1_INTERPOLATED_PATH = "/home/jiarui/Desktop/Dataset/LAFAN1/g1_interpolated"
LAFAN1_FPS = 30
LAFAN1_INTERPOLATED_FPS = 50

G1_ANCHOR_BODY_NAME = "torso_link"

G1_TRACKED_BODY_NAMES = [
    "torso_link", # anchor body

    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]

G1_END_EFFECTORS_BODY_NAMES = [
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
]

G1_END_EFFECTORS_BODY_IDX = [4, 7, 10, 13] # the index of end-effectors in tracked bodies


G1_TRACKED_BODY_IDS = [
    16, 
    1, 3, 5, 7, 9, 11, 13, 18, 20, 23, 25, 27, 30
]


G1_MJ_END_EFFECTOR_BODY_IDS = [7, 13, 23, 30]


G1_JOINT_NAMES = [
    # pelvis position (3) + quaternion (4)
    # index [0:7]
    # "floating_base_joint",

    # left leg (6), index [7:13]
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", 
    "left_knee_joint", 
    "left_ankle_pitch_joint", "left_ankle_roll_joint",

    # right leg (6), index [13:19]
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", 
    "right_ankle_pitch_joint", "right_ankle_roll_joint",

    # waist (3), index [19:22]
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",

    # left arm (7), index [22:29]
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",

    # right arm (7), index [29:36]
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", 
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"
]

from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import Entity
import mujoco

def create_g1_scene():
    cfg = get_g1_robot_cfg()
    robot = Entity(cfg)
    spec = robot.spec

    # Equivalent to <statistic .../>
    spec.stat.center = (0.0, 0.0, 0.5)
    spec.stat.extent = 2.0

    # Equivalent to <visual>...</visual>
    spec.visual.headlight.diffuse = (0.6, 0.6, 0.6)
    spec.visual.headlight.ambient = (0.3, 0.3, 0.3)
    spec.visual.headlight.specular = (0.0, 0.0, 0.0)

    spec.visual.rgba.haze = (0.15, 0.25, 0.35, 1.0)
    spec.visual.global_.azimuth = -130.0
    spec.visual.global_.elevation = -20.0

    # Skybox texture.
    spec.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=(0.3, 0.5, 0.7),
        rgb2=(0.0, 0.0, 0.0),
        width=512,
        height=3072,
    )

    # Checkerboard floor texture.
    spec.add_texture(
        name="groundplane_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=(0.2, 0.3, 0.4),
        rgb2=(0.1, 0.2, 0.3),
        markrgb=(0.8, 0.8, 0.8),
        width=300,
        height=300,
    )

    # Floor material.
    ground_material = spec.add_material(
        name="groundplane_mat",
        texuniform=True,
        texrepeat=(5.0, 5.0),
        reflectance=0.2,
    )
    ground_material.textures[
        mujoco.mjtTextureRole.mjTEXROLE_RGB.value
    ] = "groundplane_tex"

    # Directional light.
    spec.worldbody.add_light(
        name="scene_light",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=(0.0, 0.0, 1.5),
        dir=(0.0, 0.0, -1.0),
    )

    # Ground plane.
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0.0, 0.0, 0.05),
        material="groundplane_mat",
    )

    # Compile only after the scene has been constructed.
    model = spec.compile()
    data = mujoco.MjData(model)

    return model, data, cfg.init_state


if __name__ == '__main__':
    
    """
    Get the body ids in TrackingConfig. Only run once
    """
    import mujoco
    model, data, _ = create_g1_scene()
    

    print("--------------- Tracked Bodies ---------------")
    for body_name in G1_TRACKED_BODY_NAMES:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        print(body_name, body_id)

    print("--------------- End-Effectors ---------------")
    for body_name in G1_END_EFFECTORS_BODY_NAMES:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        print(body_name, body_id)