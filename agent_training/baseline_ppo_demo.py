from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel, HitObjectSideChannel
from stable_baselines3 import PPO
from gym_unity.envs import UnityToGymWrapper


def demo_baseline(env, model, max_steps):
    env.reset()
    obs = env.reset()
    for step in range(max_steps):
        action, _ = model.predict(obs)
        obs, rewards, dones, infos = env.step(action)
        """if any(dones):
            break"""


def main():
    environment_paths = [
        "UnityProjectBuilds/mac-arm_evaluationNeu_inferencing.app",
        "UnityProjectBuilds/mac-arm_ComplexOhneBuckel_inferencing.app",
        "UnityProjectBuilds/mac-arm_KartingChallenge_inferencing.app",
        "UnityProjectBuilds/mac-arm_Oval_inferencing.app",
        "UnityProjectBuilds/mac-arm_winding_inferencing.app"
    ]

    # For demonstration purposes, we'll limit to these two environments
    environment_paths = [
        "UnityProjectBuilds/mac-arm_KartingChallenge_inferencing.app",
        "UnityProjectBuilds/mac-arm_winding_inferencing.app"
    ]


    for i, path in enumerate(environment_paths):
        # Create an instance of your custom side channels
        position_side_channel = GlobalPositionSideChannel()
        checkpoint_sidechannel = CheckpointIndexSideChannel()
        hit_object_side_channel = HitObjectSideChannel()
        engine_configuration_channel = EngineConfigurationChannel()
        engine_configuration_channel.set_configuration_parameters(time_scale=10.0)

        # Initialize environment
        unity_env = UnityEnvironment(file_name=path, worker_id=i,
                               side_channels=[engine_configuration_channel, position_side_channel,
                                              checkpoint_sidechannel, hit_object_side_channel])
        env = UnityToGymWrapper(unity_env, uint8_visual=False)
        model_path = "DataStorage/Baseline_PPO/ppo_unity_2000e_1000s.zip"
        model = PPO.load(model_path, device="cpu")

        # Demonstrate performance
        demo_baseline(env, model,max_steps=10000)

        env.close()


if __name__ == "__main__":
    main()
