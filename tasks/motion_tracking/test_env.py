from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.viewer import ViewerConfig



import tasks.motion_tracking.events as mt_events
import tasks.motion_tracking.scene as mt_scene
import tasks.motion_tracking.commands as mt_commands
import tasks.motion_tracking.observations as mt_observations
import tasks.motion_tracking.actions as mt_actions
import tasks.motion_tracking.terminations as mt_terminations

def make_env_cfg(
    num_envs, 
    env_spacing, 
    motions,
    num_future_frames, 
    data_num_frames=2000,
    debug_vis=False
):
    scene = mt_scene.make_scene_cfg(num_envs, env_spacing)
    events = mt_events.make_events_cfg()
    commands = mt_commands.make_commands_cfg(
        motions,
        num_future_frames=num_future_frames,
        num_future_spacing=10,
        data_start_frame=0,
        data_num_frames=data_num_frames,
        play_start_idx=None,
        debug_vis=debug_vis
    )
    observations = mt_observations.make_observations_cfg()
    actions = mt_actions.make_actions_cfg()
    terminations = mt_terminations.make_termination_cfg()

    sim = SimulationCfg(
        nconmax=50,
        njmax=250,
        mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=10)
    )
    decimation = 4
    episode_length_s = 10.0
    viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.ASSET_BODY,
        entity_name="robot",
        body_name="torso_link",
        distance=3.0,
        elevation=-10.0,
        azimuth=135.0
    )

    env_cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        events=events,
        commands=commands,
        observations=observations,
        actions=actions,
        terminations=terminations,
        sim=sim,
        decimation=decimation,
        episode_length_s=episode_length_s,
        viewer=viewer
    )
    return env_cfg

    


def run_env():
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.viewer import ViserPlayViewer

    device = "cuda:0"
    env_cfg = make_env_cfg(
        num_envs=4, 
        env_spacing=2.0, 
        motions=["walk1_subject1"], 
        num_future_frames=5, 
        data_num_frames=2000, 
        debug_vis=True
    )
    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(raw_env)

    zero_action = torch.zeros(
        (
            env.num_envs,
            raw_env.action_manager.total_action_dim,
        ),
        dtype=torch.float32,
        device=env.device,
    )

    def zero_policy(_observation: object) -> torch.Tensor:
        return zero_action

    try:
        viewer = ViserPlayViewer(
            env=env,
            policy=zero_policy,
            frame_rate=60.0,
        )
        viewer.run()
    finally:
        viewer.close()
        env.close()


if __name__ == "__main__":
    run_env()