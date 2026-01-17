import torch
import torch.nn as nn
import numpy as np
import time
from datetime import datetime

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple

from Helpers.logging_helpers import LoggingDataObject, LoggingHelpers
from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel, HitObjectSideChannel
from Helpers.karting_helpers import print_observation, parse_observation12sensors,print_actions, print_reward
from LearningAlgorithms.replaybuffer import ReplayBuffer

class ExpertModel(nn.Module):
    def __init__(self):
        super(ExpertModel, self).__init__()
        version_number = torch.Tensor([3])
        self.version_number = nn.Parameter(version_number, requires_grad=False)

    def forward(self, observation):
        speed, direction, acceleration, sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_135, sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90, sensor_neg135, sensor_neg180 = parse_observation12sensors_export(observation)
        
        sensors_right = sensor_30 + sensor_45 + sensor_60 + sensor_90
        sensors_left = sensor_neg30 + sensor_neg45 + sensor_neg60 + sensor_neg90
        steering = (sensors_right - sensors_left) / 40
        steering = torch.clamp(steering, -1, 1)
        
        SENSOR_FRONT_MAX = 24.46
        accelerating = torch.clamp(sensor_0 / SENSOR_FRONT_MAX, 0, 1)
        
        braking = torch.zeros_like(accelerating)
        accelerating = torch.where(accelerating > braking, accelerating, torch.zeros_like(accelerating))
        braking = torch.where(braking > accelerating, braking, torch.zeros_like(braking))
        
        action = torch.stack([steering, accelerating, braking], dim=1)
        return action
    
def expert_algorithm(observation, steering_sensity = 40, acceleration_sensity=24.46) -> np.ndarray:
    
    #region DataPreparation
    # Sample meaniguful data from unity observation
    speed, direction, acceleration ,sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_135,sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90, sensor_neg135, sensor_neg180 = parse_observation12sensors(observation)
    #endregion

    #region LateralControlImplementation
    sensors_right = sensor_30 + sensor_45 + sensor_60 + sensor_90
    sensors_left = sensor_neg30 + sensor_neg45 + sensor_neg60 + sensor_neg90
    steering = (sensors_right - sensors_left) / steering_sensity # steering_sesity is empirical determined
    steering = max(-1, min(1, steering)) 
    #endregion

    #region LogitudinalControlImplementation
    accelerating = max(0, min(1, sensor_0/acceleration_sensity))  
    braking = 0 #TODO: at the moment not necessary, further improvement possible e.g. reaction to obstacles 

    # Ensure one of accelerating or braking is zero
    if accelerating > braking:
        braking = 0
    else:
        accelerating = 0
    #endregion

    #region Printing
    print_observation(observation)
    print_actions(steering, accelerating, braking)
    #endregion

    return np.array([steering, accelerating, braking])

def collect_expert_data_buffer(env: UnityEnvironment,
                               buffer: ReplayBuffer, 
                               position_side_channel:GlobalPositionSideChannel , 
                               checkpoint_sidechannel:CheckpointIndexSideChannel, 
                               steering_sensity = 40,
                               accelartion_sensity = 24.46,
                               obs_dim = 15, 
                               max_steps=1000,
                               printing = False) -> ReplayBuffer:
    
    behavior_name = list(env.behavior_specs)[0]
    
    env.reset()
    decision_steps, terminal_steps = env.get_steps(behavior_name)
    state = decision_steps.obs[0][0][-obs_dim:]

    for step in range(max_steps):
        #region AgentControllingUnity
        action = expert_algorithm(state, steering_sensity, accelartion_sensity)
        action_tuple = ActionTuple(continuous=action.reshape(1, -1))  # Reshape to match the expected shape

        env.set_actions(behavior_name, action_tuple)
        env.step()

        decision_steps, terminal_steps = env.get_steps(behavior_name)

        if len(decision_steps) > 0:
            next_state = decision_steps.obs[0][0][-obs_dim:]
            reward = decision_steps.reward[0]
            done = False
        elif len(terminal_steps) > 0:
            next_state = terminal_steps.obs[0][0][-obs_dim:]
            reward = terminal_steps.reward[0]
            done = True
        #endregion

        #region Printing
        if printing:
            print_observation(observation=state)
            print_actions(steering=action[0], accelerating=action[1], braking=action[2])
            print_reward(reward)
            # Receive side channel information
            global_position = position_side_channel.get_global_position()
            checkpoint_index = checkpoint_sidechannel.get_last_hit_checkpoint_index()
            print(f"Global Position: {global_position}")
            print(f"Checkpoint index: {checkpoint_index}")
        #endregion
        
        #region Manage Data and ControlFlow
        buffer.add(state, action, reward, next_state, done)
        state = next_state
        if done: 
            env.reset()
            time.sleep(1)
            decision_steps, terminal_steps = env.get_steps(behavior_name)
            state = decision_steps.obs[0][0][-obs_dim:]
        #endregion

def demo(env: UnityEnvironment,
         obs_dim = 15,
         max_steps=1000,
         steering_sensity = 20,
         accelartion_sensity = 24.46,
         printing = False):
    behavior_name = list(env.behavior_specs)[0]
    
    env.reset()
    decision_steps, terminal_steps = env.get_steps(behavior_name)
    state = decision_steps.obs[0][0][-obs_dim:]

    for step in range(max_steps):
        #region AgentControllingUnity
        action = expert_algorithm(state, steering_sensity, accelartion_sensity)
        action_tuple = ActionTuple(continuous=action.reshape(1, -1))  # Reshape to match the expected shape

        env.set_actions(behavior_name, action_tuple)
        env.step()

        decision_steps, terminal_steps = env.get_steps(behavior_name)

        if len(decision_steps) > 0:
            next_state = decision_steps.obs[0][0][-obs_dim:]
            reward = decision_steps.reward[0]
            done = False
        elif len(terminal_steps) > 0:
            next_state = terminal_steps.obs[0][0][-obs_dim:]
            reward = terminal_steps.reward[0]
            done = True
        #endregion

        #region Printing
        if printing:
            print_observation(observation=state)
            print_actions(steering=action[0], accelerating=action[1], braking=action[2])
            print_reward(reward)
        #endregion
        
        #region Manage Data and ControlFlow
        state = next_state
        if done: 
            env.reset()
            time.sleep(1)
            decision_steps, terminal_steps = env.get_steps(behavior_name)
            state = decision_steps.obs[0][0][-obs_dim:]
        #endregion


def evaluate(   env: UnityEnvironment,
                position_side_channel: GlobalPositionSideChannel,
                checkpoint_sidechannel: CheckpointIndexSideChannel, 
                hit_object_sidechannel: HitObjectSideChannel,
                acceleration_sensity = 25,
                steering_sensity = 25,
                obs_dim=15,
                max_steps=1000):
    behavior_name = list(env.behavior_specs)[0]
    return_data = np.empty((max_steps), dtype=LoggingDataObject)
    env.reset()
    decision_steps, terminal_steps = env.get_steps(behavior_name)
    state = decision_steps.obs[0][0][-obs_dim:]

    for step in range(max_steps):
        #region AgentControllingUnity
        action = expert_algorithm(state, steering_sensity, acceleration_sensity)
        action_tuple = ActionTuple(continuous=action.reshape(1, -1))  # Reshape to match the expected shape

        start_time = time.perf_counter()
        env.set_actions(behavior_name, action_tuple)
        env.step()
        step_duration = time.perf_counter() - start_time

        decision_steps, terminal_steps = env.get_steps(behavior_name)
        
        if len(decision_steps) > 0:
            next_state = decision_steps.obs[0][0][-obs_dim:]
            reward = decision_steps.reward[0]
            done = False
        elif len(terminal_steps) > 0:
            next_state = terminal_steps.obs[0][0][-obs_dim:]
            reward = terminal_steps.reward[0]
            done = True
        #endregion
        
        #region Data Collection
        set_steering = action[0]
        set_acceleration = action[1]
        set_braking = action[2]

        global_position = position_side_channel.get_global_position()
        #print(f"Position {global_position}")

        last_hit_checkpoint = checkpoint_sidechannel.get_last_hit_checkpoint_index()
        #print(f"Last Checkpoint ID {last_hit_checkpoint}")

        hit_detected =hit_object_sidechannel.get_current_hit_status()
        #print(f"Hit detected {hit_detected}")

        speed, direction, acceleration ,sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_135,sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90, sensor_neg135, sensor_neg180, steering = LoggingHelpers.parse_observation(state)

        stamp = datetime.now()
        timestamp_with_s = int(stamp.timestamp())
        timestamp_with_ms = int(stamp.timestamp() * 1000) + int(stamp.microsecond / 1000)
        timestamp = timestamp_with_ms

        #print(f"Timestamp {timestamp}")

        data_entry = LoggingDataObject(
            step = step,
            set_steering=  set_steering,
            set_acceleration= set_acceleration,
            set_braking= set_braking,
            reward = reward,
            global_position= global_position,
            last_hit_checkpoint=last_hit_checkpoint,
            current_hit=hit_detected,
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
            timestamp = timestamp )
        
        return_data[step] = data_entry
        #endregion

        #region Manage Data and ControlFlow
        state = next_state
        if done: 
            env.reset()
            time.sleep(1)
            decision_steps, terminal_steps = env.get_steps(behavior_name)
            state = decision_steps.obs[0][0][-obs_dim:]
        #endregion

    return return_data