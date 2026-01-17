import os
import json
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from gym_unity.envs import UnityToGymWrapper
from agent_training.Helpers.logging_helpers import LoggingHelpers
from agent_training.Helpers.export_helpers import export_to_onnx
from agent_training.Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel

def main():

    max_steps = 1000

    environment_paths = [
        "UnityProjectBuilds/mac-arm_ComplexOhneBuckel_training.app",
        "UnityProjectBuilds/mac-arm_KartingChallenge_training.app",
        "UnityProjectBuilds/mac-arm_Oval_training.app",
        "UnityProjectBuilds/mac-arm_winding_training.app"
    ]

    model = None
    train_episode_number_strings = ["50", "100", "200", "500", "1000", "2000"]
    train_episode_number = [50, 50, 100, 300, 500, 1000]

    i = 0
    for training_episodes in train_episode_number:
        for j, path in enumerate(environment_paths):
            position_side_channel = GlobalPositionSideChannel()
            checkpoint_sidechannel = CheckpointIndexSideChannel()
            engine_configuration_channel = EngineConfigurationChannel()
            engine_configuration_channel.set_configuration_parameters(time_scale=100.0)

            unity_env = None
            env = None
            vec_env = None

            try:
                # Initialize Unity Environment with a unique worker_id
                unity_env = UnityEnvironment(
                    file_name=path,
                    worker_id=j,
                    side_channels=[engine_configuration_channel, position_side_channel, checkpoint_sidechannel]
                )

                env = UnityToGymWrapper(unity_env, uint8_visual=False)
                vec_env = make_vec_env(lambda: env, n_envs=4)

                if model is None:
                    # Initialize model if it hasn't been initialized yet
                    model = PPO("MlpPolicy", vec_env, verbose=1, device='cpu')  # Ensure CPU is used
                else:
                    # Set the new environment to the existing model
                    model.set_env(vec_env)

                vec_env.reset()

                # Train the model
                print(f"Number of episodes: {training_episodes}")
                print(f"Start training for environment: {path}")
                model.learn(total_timesteps=(training_episodes * max_steps) / 4)
                print(f"Finished training for environment: {path}")
                print("---------------------------------------------------------------")

            finally:
                # Close the Gym wrapper if it exists
                if vec_env is not None:
                    try:
                        vec_env.close()
                    except Exception as e:
                        print(f"Error closing vec_env: {e}")
                if env is not None:
                    try:
                        env.close()
                    except Exception as e:
                        print(f"Error closing env: {e}")
                # Close the Unity environment if it exists
                if unity_env is not None:
                    try:
                        unity_env.close()
                    except Exception as e:
                        print(f"Error closing unity_env: {e}")

        # Save the model after training on all environments
        model_save_path = f"DataStorage/Baseline_PPO/ppo_unity_{train_episode_number_strings[i]}e_{max_steps}s"
        model.save(model_save_path)
        onnx_save_path = os.path.join("TrainedModels", f"ppo_unity_{train_episode_number_strings[i]}e_{max_steps}s.onnx")
        LoggingHelpers.export_ppo_to_onnx(model_save_path, onnx_save_path, vec_env)
        i=i+1
        print("Finished with training")


if __name__ == "__main__":
    main()
