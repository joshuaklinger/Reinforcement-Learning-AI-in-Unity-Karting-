import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from Helpers.logging_helpers import LoggingHelpers, LoggingDataObject

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from gym_unity.envs import UnityToGymWrapper

from typing import Tuple, List
import numpy as np
import json
import csv
import time
import datetime
import os

from LearningAlgorithms.replaybuffer import ReplayBuffer
from LearningAlgorithms.actor import Actor
from LearningAlgorithms.critic import Critic
from agent_training.archive.DDPG import DDPG

from LearningAlgorithms.ddpg_agent2 import DDPGAgent

from Helpers.karting_helpers import load_config

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.base_env import ActionTuple

from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel, HitObjectSideChannel

# Device configuration
device = torch.device("cpu")

def evaluate_baseline(env: UnityToGymWrapper, 
                      model: PPO, 
                      position_side_channel: GlobalPositionSideChannel,
                      checkpoint_sidechannel: CheckpointIndexSideChannel, 
                      hit_object_sidechannel: HitObjectSideChannel, 
                      max_steps=5000):
    
    return_data = np.empty((max_steps), dtype=LoggingDataObject)
    obs = env.reset()
    
    for step in range(max_steps):
        start_time = time.perf_counter()
        actions, _ = model.predict(obs)
        
        action_temp = actions.reshape(1, -1).flatten()
        set_steering = action_temp[0]
        #print(f"action_temp: {action_temp}")
        set_acceleration = action_temp[1]
        set_braking = action_temp[2]

        obs, rewards, done, infos = env.step(actions)
        #TODO: check if obs[0] makes sense
        speed, direction, acceleration, sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_135, sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90, sensor_neg135, sensor_neg180, steering = LoggingHelpers.parse_observation(
            obs[0])
        step_duration = time.perf_counter() - start_time

        """stamp = datetime.now()
        timestamp_with_s = int(stamp.timestamp())
        timestamp_with_ms = int(stamp.timestamp() * 1000) + int(stamp.microsecond / 1000)"""
        timestamp = 0
        #timestamp = timestamp_with_ms

        global_position = position_side_channel.get_global_position()
        checkpoint_index = checkpoint_sidechannel.get_last_hit_checkpoint_index()
        #TODO: hit_detected = hit_object_sidechannel.get_current_hit_status()
        
        data_entry = LoggingDataObject(
            step = step,
            set_steering=  set_steering,
            set_acceleration= set_acceleration,
            set_braking= set_braking,
            reward = rewards,
            global_position= global_position,
            last_hit_checkpoint=checkpoint_index,
            speed = speed,
            direction = direction,
            acceleration= acceleration,
            sensor_0=sensor_0,
            sensor_30=sensor_30,
            sensor_45=sensor_45,
            sensor_60=sensor_60,
            sensor_90=sensor_90,
            sensor_135=sensor_135,
            sensor_neg30=sensor_neg30,
            sensor_neg45=sensor_neg45,
            sensor_neg60=sensor_neg60,
            sensor_neg90=sensor_neg90,
            sensor_neg135=sensor_neg135,
            sensor_neg180=sensor_neg180,
            step_duration=step_duration,
            timestamp = 0)
        
        return_data[step] = data_entry
    
    return return_data


def main():
    # Initialize vars
    state_dim = 15
    action_dim = 3
    max_action = 1  
    
    # Configure Unity environment settings
    config_path = "config.json"
    config = load_config(config_path)
    unity_path = config["unity_path"]
    unity_path = "UnityProjectBuilds/mac-arm_evaluationNeu_inferencing.app"

    position_side_channel = GlobalPositionSideChannel()
    checkpoint_sidechannel = CheckpointIndexSideChannel()
    engine_configuration_channel = EngineConfigurationChannel()
    hit_object_sidechannel = HitObjectSideChannel()
    engine_configuration_channel.set_configuration_parameters(time_scale=0.5)
    env = UnityEnvironment(file_name=unity_path, worker_id=1, side_channels=[engine_configuration_channel,position_side_channel, checkpoint_sidechannel, hit_object_sidechannel])
    env.reset()

    # Load actor trained with imitation learning
    actor3 = Actor(state_dim, action_dim, seed=0)
    pretrained_actor_path = "DataStorage/imi_actoronly_v1.0.pth"
    actor3.load_model(pretrained_actor_path)

    # Load actor trained with gym basline
    model_path = "ppo_unity.zip"
    model = PPO.load(model_path, device="cpu")

    # Wrap the Gym environment to use with stable-baselines3
    gym_env = UnityToGymWrapper(env, uint8_visual=False)
    gym_env = make_vec_env(lambda: gym_env, n_envs=1)
    
    # Load actor trained with MADDPG
    # ddpg_agent = DDPGAgent(state_dim, action_dim, int(0))
    # pretrained_actor_path = "ma_actor_v1.0.pth"
    # pretrained_critic_path = "ma_critic_v1.0.pth"
    # pretrained_replaybuffer = "ma_replaybuffer_v1.0.pkl"
    # ddpg_agent.load_pretrained_model(pretrained_actor_path, pretrained_critic_path, pretrained_replaybuffer)
    # ma_ddpg_actor = ddpg_agent.actor_local
    

    own_agents: List[Actor] = [actor3] #  [actor3, ma_ddpg_actor]

    try:
        # sample evaluation data
        results = []
        evaluation_steps = 500 #5000
        result_baseline = evaluate_baseline(env=gym_env, 
                                            model=model, 
                                            position_side_channel=position_side_channel,
                                            checkpoint_sidechannel=checkpoint_sidechannel,
                                            hit_object_sidechannel=hit_object_sidechannel,
                                            max_steps=evaluation_steps)
        results.append(result_baseline)
        for agent in own_agents:
            result = agent.evaluate(env,
                                    position_side_channel,
                                    checkpoint_sidechannel,
                                    hit_object_sidechannel ,
                                    device, 
                                    obs_dim=15, 
                                    max_steps=evaluation_steps)
            results.append(result)
        
        # Define the log directory and log file base name
        log_directory = 'Logs'
        if not os.path.exists(log_directory):
            os.makedirs(log_directory)

        # Logging of evaluation data
        logfile_baseline = 'PPO_evaluation'
        logfile_baseline = LoggingHelpers.get_next_log_file_name(log_directory, logfile_baseline)
        logfile_maddpg = 'MADDPG_evaluation'
        logfile_maddpg = LoggingHelpers.get_next_log_file_name(log_directory, logfile_maddpg)
        logfile_imitation = 'Imitation_evaluation'
        logfile_imitation = LoggingHelpers.get_next_log_file_name(log_directory, logfile_imitation)
        #logfiles_own_models = [logfile_baseline,logfile_maddpg,logfile_imitation]
        logfiles_own_models = [logfile_baseline, logfile_imitation]

        counter = 0
        for file in logfiles_own_models:
            LoggingHelpers.create_log_file(file)
            print(f"len(results[counter]): {len(results[counter])}")
            for i in range(len(results[counter])):
                #print(i)
                ds: LoggingDataObject = result_baseline[i]
                log_entry = [1, -1, ds.reward, ds.reward, ds.step, ds.global_position, ds.last_hit_checkpoint, ds.speed,
                        ds.direction, ds.acceleration, ds.sensor_0, ds.sensor_30, ds.sensor_45, ds.sensor_60, ds.sensor_90, ds.sensor_135,
                        ds.sensor_neg30, ds.sensor_45,ds.sensor_neg60 ,ds.sensor_90, ds.sensor_neg135, ds.sensor_neg180,
                        ds.set_steering, ds.set_acceleration, ds.set_braking,ds.step_duration]
                LoggingHelpers.write_log_to_csv(log_entry, file)
            counter = counter +1
    finally:
        env.close()

if __name__ == "__main__":
    main()

