import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel
import time
from Helpers.karting_helpers import print_observation, parse_observation12sensors, load_config, print_actions, print_reward
from LearningAlgorithms.replaybuffer import ReplayBuffer

from LearningAlgorithms.expert import collect_expert_data_buffer

def main():
    dir = "UnityProjectBuilds/"
    filename = ["mac-arm_Oval_inferencing.app", "mac-arm_KartingChallenge_inferencing.app" , "mac-arm_winding_inferencing.app", "mac-arm_ComplexOhneBuckel_inferencing.app"]
    names = ["Oval", "Standard", "Winding", "MountainNoHumps"]

    environment_paths_config1 = [
        {"path": dir+filename[0], "name": names[0], "acceleration_sensity": 20, "steering_sensity": 25, "max_steps": 20000}
    ]

    environment_paths_config2 = [
        {"path": dir+filename[0], "name": names[0], "acceleration_sensity": 20, "steering_sensity": 25, "max_steps": 10000},
        {"path": dir+filename[1], "name": names[1], "acceleration_sensity": 20, "steering_sensity": 25, "max_steps": 10000}
    ]

    environment_paths_config3 = [
        {"path": dir+filename[0], "name": names[0], "acceleration_sensity": 20, "steering_sensity": 25, "max_steps": 6666},
        {"path": dir+filename[1], "name": names[1], "acceleration_sensity": 20, "steering_sensity": 25, "max_steps": 6666},
        {"path": dir+filename[2], "name": names[2], "acceleration_sensity": 20, "steering_sensity": 25, "max_steps": 6668}
    ]
   
    environment_paths_config4 = [
        {"path": dir+filename[0], "name": names[0], "acceleration_sensity": 24, "steering_sensity": 25, "max_steps": 5000},
        {"path": dir+filename[1], "name": names[1], "acceleration_sensity": 24, "steering_sensity": 25, "max_steps": 5000},
        {"path": dir+filename[2], "name": names[2], "acceleration_sensity": 24, "steering_sensity": 25, "max_steps": 5000},
        {"path": dir+filename[3], "name": names[3], "acceleration_sensity": 24, "steering_sensity": 25, "max_steps": 5000}
    ]

    environment_configs = [environment_paths_config1, environment_paths_config2,
                          environment_paths_config3,environment_paths_config4]
    
    environment_configs = [environment_paths_config4]
    
    
    for environment_config in environment_configs:
        buffer: ReplayBuffer = ReplayBuffer(buffer_size=20000, batch_size=64, seed=0)
        savepath_name = ""
        for config in environment_config:
            path = config["path"]
            name = config["name"]
            max_steps =config["max_steps"]
            steering_sensity = config["steering_sensity"]
            acceleration_sensity = config["acceleration_sensity"]
            savepath_name = savepath_name + "_"+name+str(max_steps)

            # Create an instance of your custom side channel
            position_side_channel = GlobalPositionSideChannel()
            checkpoint_sidechannel = CheckpointIndexSideChannel()
            engine_configuration_channel = EngineConfigurationChannel()
            engine_configuration_channel.set_configuration_parameters(time_scale=10.0)

            env = UnityEnvironment(file_name=path, worker_id=1, side_channels=[engine_configuration_channel,position_side_channel, checkpoint_sidechannel])
            env.reset()
            collect_expert_data_buffer(env, buffer , position_side_channel,checkpoint_sidechannel,steering_sensity=steering_sensity, accelartion_sensity=acceleration_sensity, obs_dim=15,max_steps=max_steps)
            env.close()

        buffer_save_path = "DataStorage/Expert/imi_buffer" +savepath_name+".pkl"
        # buffer.save_memory(buffer_save_path)

if __name__ == "__main__":
    main()
