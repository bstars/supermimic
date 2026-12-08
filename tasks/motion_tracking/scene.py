from mjlab.scene import SceneCfg, Scene
from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

def make_scene_cfg(
    num_envs: int, 
    env_spacing: float
):  
    terrain = TerrainEntityCfg(terrain_type="plane")

    # entities
    robot = get_g1_robot_cfg()
    entities = { "robot": robot }

    scene = SceneCfg(
        num_envs=num_envs,
        env_spacing=env_spacing,
        terrain=terrain,
        entities=entities
    )

    return scene