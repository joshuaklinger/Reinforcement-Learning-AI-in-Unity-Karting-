import json
import torch
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from LearningAlgorithms.DDPG_pretrained import DDPG, device, train_ddpg
from Helpers.karting_helpers import load_config

def main():
    config_path = "config.json"
    config = load_config(config_path)
    unity_path = config["unity_path"]
    unity_path2 = config["unity_path_inferencing"]

    # Configure Unity environment settings
    engine_configuration_channel = EngineConfigurationChannel()
    env = UnityEnvironment(file_name=unity_path, side_channels=[engine_configuration_channel], worker_id=1)
    env.reset()

    # Get behavior name
    # behavior_name = list(env.behavior_specs)[0]

    # Set time scale to speed up training
    engine_configuration_channel.set_configuration_parameters(time_scale=1.0)

    state_dim = 12  # Adjust according to your state dimension
    action_dim = 3  # Adjust according to your action dimension
    max_action = [0.6, 0.4, 0.055]  # Adjust according to your action limits

    # Initialize the DDPG agent
    ddpg_agent = DDPG(state_dim, action_dim, max_action)

    path_imitation_actor = "DataStorage/imitation_actor_save.pth"
    ddpg_agent.actor.load_state_dict(torch.load(path_imitation_actor, map_location=device))

    train_ddpg(env, ddpg_agent)


if __name__ == "__main__":
    main()
