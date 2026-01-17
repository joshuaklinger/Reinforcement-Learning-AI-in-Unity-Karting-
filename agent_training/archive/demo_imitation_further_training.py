import torch
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from LearningAlgorithms.DDPG import DDPG, train_ddpg
from Helpers.karting_helpers import load_config
from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel

def main():
    config_path = "config.json"
    config = load_config(config_path)
    unity_path = config["unity_path"]

    # Configure Unity environment settings
    position_side_channel = GlobalPositionSideChannel()
    checkpoint_sidechannel = CheckpointIndexSideChannel()
    engine_configuration_channel = EngineConfigurationChannel()
    engine_configuration_channel.set_configuration_parameters(time_scale=1.0)
    env = UnityEnvironment(file_name=unity_path, worker_id=1, side_channels=[engine_configuration_channel,position_side_channel, checkpoint_sidechannel])
    env.reset()

    state_dim = 15  # Adjust according to your state dimension
    action_dim = 3  # Adjust according to your action dimension
    max_action = 1  # Adjust according to your action limits

    ddpg_agent = DDPG(state_dim, action_dim, max_action)

    # Load pretrained models if available
    pretrained_actor_path = "DataStorage/imi_pretrained_actor.pth"
    pretrained_critic_path = "DataStorage/imi_pretrained_critic.pth"
    replaybuffer_path = "DataStorage/imi_buffer.pkl"
    ddpg_agent.load_pretrained_models(pretrained_actor_path, pretrained_critic_path, replaybuffer_path)

    try:
        train_ddpg(env, ddpg_agent, num_episodes=100, max_steps=1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
