import torch
import torch.nn as nn
import torch.nn.functional as F

from Helpers.logging_helpers import LoggingDataObject, LoggingHelpers

import numpy as np

from datetime import datetime
import time

from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel, HitObjectSideChannel

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple

class Actor(nn.Module):
    """Actor (Policy) Model."""

    def __init__(self, state_size, action_size, seed, fc1_units=400, fc2_units=300):
        """Initialize parameters and build model.
        Params
        ======
            state_size (int): Dimension of each state
            action_size (int): Dimension of each action
            seed (int): Random seed
            fc1_units (int): Number of nodes in first hidden layer
            fc2_units (int): Number of nodes in second hidden layer
        """
        super(Actor, self).__init__()
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, action_size)

    def forward(self, state):
        """Build an actor (policy) network that maps states -> actions."""
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))
    
    def load_model(self, pretrained_actor_path):
        pretrained_actor = torch.load(pretrained_actor_path)
        self.load_state_dict(pretrained_actor)
        

    def save_model(self, trained_actor_path):
        #print(f"Weights before saving:")
        #for name, param in self.state_dict().items():
            #print(f"{name}: {param}")
        torch.save(self.state_dict(),trained_actor_path)

    def evaluate_rewards(self, env: UnityEnvironment, device, obs_dim ,num_episodes=5, max_steps=1000):
        behavior_name = list(env.behavior_specs)[0]
        
        # Create a NumPy array filled with zeros
        episode_rewards = np.zeros((num_episodes, max_steps))

        for episode in range(num_episodes):
            env.reset()
            decision_steps, terminal_steps = env.get_steps(behavior_name)
            state = decision_steps.obs[0][0][-obs_dim:]
            self.eval()
            for step in range(max_steps):
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                with torch.no_grad():
                    action = self(state_tensor).cpu().data.numpy().flatten()
                action_tuple = ActionTuple(continuous=action.reshape(1, -1))
                print(f"Action {action}")
                
                env.set_actions(behavior_name, action_tuple)
                env.step()

                decision_steps, terminal_steps = env.get_steps(behavior_name)
                if len(decision_steps) > 0:
                    next_state = decision_steps.obs[0][0][-obs_dim:]
                    reward = decision_steps.reward[0]
                    episode_rewards[episode, step] = reward
                    done = False
                elif len(terminal_steps) > 0:
                    next_state = terminal_steps.obs[0][0][-obs_dim:]
                    reward = terminal_steps.reward[0]
                    episode_rewards[episode, step] = reward
                    done = True
                
                state = next_state
                
                if done:
                    break

        return episode_rewards
    
    def evaluate(self, 
                 env: UnityEnvironment,
                 position_side_channel:GlobalPositionSideChannel,
                 checkpoint_sidechannel:CheckpointIndexSideChannel, 
                 hit_object_sidechannel: HitObjectSideChannel,
                 device, 
                 obs_dim,
                 max_steps=5000):
        behavior_name = list(env.behavior_specs)[0]
        
        return_data = np.empty((max_steps), dtype=LoggingDataObject)

        env.reset()
        self.eval()
        decision_steps, terminal_steps = env.get_steps(behavior_name)
        state = decision_steps.obs[0][0][-obs_dim:]
        for step in range(max_steps):
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                action = self(state_tensor).cpu().data.numpy().flatten()
            action = action.reshape(1, -1)
            action_tuple = ActionTuple(continuous=action)
            # print(f"Action {action}")
            temp_action = action.flatten()
            set_steering = temp_action[0]
            set_acceleration = temp_action[1]
            set_braking = temp_action[2]
            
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

    
            state = next_state
            
            if done:
                break

        return return_data