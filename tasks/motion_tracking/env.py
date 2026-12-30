import time
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.viewer import ViewerConfig
from mjlab.viewer import ViserPlayViewer



import tasks.motion_tracking.events as mt_events
import tasks.motion_tracking.scene as mt_scene
import tasks.motion_tracking.commands as mt_commands
import tasks.motion_tracking.observations as mt_observations
import tasks.motion_tracking.actions as mt_actions
import tasks.motion_tracking.rewards as mt_rewards
import tasks.motion_tracking.terminations as mt_terminations

def make_env_cfg(
    num_envs, 
    env_spacing,
    motions, 
    num_future_frames,
    num_future_spacing,
    data_num_frames=2000, 
    play_start_idx=None,
    debug_vis=False
) -> ManagerBasedRlEnvCfg:
    scene = mt_scene.make_scene_cfg(num_envs, env_spacing)
    events = mt_events.make_events_cfg()
    commands = mt_commands.make_commands_cfg(
        motions,
        num_future_frames=num_future_frames,
        num_future_spacing=num_future_spacing,
        data_start_frame=0,
        data_num_frames=data_num_frames,
        play_start_idx=play_start_idx,
        debug_vis=debug_vis
    )
    observations = mt_observations.make_observations_cfg()
    actions = mt_actions.make_actions_cfg()
    rewards = mt_rewards.make_rewards_cfg()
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
        rewards=rewards,
        terminations=terminations,
        sim=sim,
        decimation=decimation,
        episode_length_s=episode_length_s,
        viewer=viewer
    )
    return env_cfg

@torch.no_grad()
def run_env(num_steps=100, enable_viewer=False):
    
    cfg = make_env_cfg(
        num_envs=4,
        env_spacing=2.0,
        motions=["walk1_subject1", "dance1_subject2", "dance1_subject3"],
        num_future_frames=5,
        num_future_spacing=10,
        data_num_frames=2000,
        debug_vis=enable_viewer,
    )
    env = ManagerBasedRlEnv(cfg, device="cuda:0", render_mode=None)

    obs, extras = env.reset()
    action = torch.zeros(
        (env.num_envs, env.action_manager.total_action_dim),
        device=env.device,
    )

    try:
        if enable_viewer:
            viewer = ViserPlayViewer(
                env=env,
                policy=lambda _: action,
            )
            viewer.setup()
        else:
            viewer = None

        for step in range(num_steps):
            start = time.perf_counter()

            # Replace action here with your policy's output.
            obs, reward, terminated, truncated, extras = env.step(action)
            # print(f"Step {step}: {list(obs.keys())}, {reward}")
            # print(obs["full_state"].shape, obs["sim_ctx"].shape, obs["motion"].shape)
            print(reward)
            # print(obs.shape)

            if viewer is not None:
                viewer.sync_env_to_viewer()

                # Limit playback to approximately real time.
                remaining = env.step_dt - (time.perf_counter() - start)
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        if viewer is not None: viewer.close()
        env.close()

if __name__ == "__main__":
    run_env(num_steps=1000, enable_viewer=True)
