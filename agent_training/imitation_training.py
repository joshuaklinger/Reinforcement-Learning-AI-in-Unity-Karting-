import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import numpy as np

from LearningAlgorithms.replaybuffer import ReplayBuffer
from LearningAlgorithms.actor import Actor
from LearningAlgorithms.critic import Critic
from agent_training.archive.DDPG import DDPG

from Helpers.karting_helpers import load_config

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.base_env import ActionTuple

from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel, HitObjectSideChannel

# Device configuration
device = torch.device("cpu")

class ReplayBufferDataset(Dataset):
    def __init__(self, replay_buffer):
        self.replay_buffer = replay_buffer

    def __len__(self):
        return len(self.replay_buffer)

    def __getitem__(self, idx):
        experience = self.replay_buffer.memory[idx]
        state = torch.FloatTensor(experience.state)
        action = torch.FloatTensor(experience.action)
        reward = torch.FloatTensor([experience.reward])
        next_state = torch.FloatTensor(experience.next_state)
        done = torch.FloatTensor([experience.done])
        return state, action, reward, next_state, done
    
def pretrain_actor_from_replay_buffer(actor, replay_buffer, batch_size=64, epochs=10) -> Actor:
    dataset = ReplayBufferDataset(replay_buffer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-4)
    criterion = nn.MSELoss()

    actor.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for batch in dataloader:
            states, actions, rewards, next_states, dones = batch 
            predicted_actions = actor(states)
            loss = criterion(predicted_actions, actions)
            # for i in range(0,len(states)-1):
                # print(f"Prediction: {predicted_actions[i]} and Expetation: {actions[i]}")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch + 1}, Loss: {avg_loss}")

    return actor

def pretrain_critic_from_replay_buffer(critic, replay_buffer, batch_size=64, epochs=10) -> Critic:
    dataset = ReplayBufferDataset(replay_buffer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    # set model to training mode
    critic.train()

    # perform training
    for epoch in range(epochs):
        critic_epoch_loss = 0
        for batch in dataloader:
            states, actions, rewards, next_states, dones = batch

            # Predict Q-values for the current states and actions
            predicted_q_values = critic(states, actions)
            
            with torch.no_grad():
                # Compute the target Q-values for the next states and actions
                next_q_values = critic(next_states, actions) # Note: Ideally, use a target network or actor for next_actions
                target_q_values = rewards + (0.99 * next_q_values * (1 - dones))

            # Compute critic loss
            critic_loss = criterion(predicted_q_values, target_q_values)

            # Optimize the critic
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()
            critic_epoch_loss += critic_loss.item()

        avg_critic_loss = critic_epoch_loss / len(dataloader)
        print(f"Epoch {epoch + 1}, Critic Loss: {avg_critic_loss}")

    return critic

def main():
    # Initialize the replay buffer and load the expert data
    buffer_size = 20000
    batch_size = 64
    replay_buffer = ReplayBuffer(buffer_size, batch_size, seed=0)
    buffer_path1 = "DataStorage/Expert/imi_buffer_Oval10000.pkl"
    buffer_path2 = "DataStorage/Expert/imi_buffer_Oval5000_Standard5000.pkl"
    buffer_path3 = "DataStorage/Expert/imi_buffer_Oval3333_Standard3333_Winding3334.pkl"
    buffer_path4 = "DataStorage/Expert/imi_buffer_Oval2500_Standard2500_Winding2500_MountainNoHumps2500.pkl"
    buffer_path5 = "DataStorage/Expert/imi_buffer_Oval20000.pkl"
    buffer_path6 = "DataStorage/Expert/imi_buffer_Oval10000_Standard10000.pkl"
    buffer_path7 = "DataStorage/Expert/imi_buffer_Oval6666_Standard6666_Winding6668.pkl"
    buffer_path8 = "DataStorage/Expert/imi_buffer_Oval5000_Standard5000_Winding5000_MountainNoHumps5000.pkl"
    buffer_path8 = "DataStorage/imi_buffer_neu2.pkl"

    buffer_paths = [buffer_path1, buffer_path2, buffer_path3, buffer_path4, buffer_path5, buffer_path6, buffer_path7, buffer_path8]
    buffer_paths = [buffer_path8]

    names = ["Oval10000", "Oval5000_Standard5000", "Oval3333_Standard3333_Winding3334", "Oval2500_Standard2500_Winding2500_MountainNoHumps2500",
             "Oval20000", "Oval10000_Standard10000", "Oval6666_Standard6666_Winding6668", "Oval5000_Standard5000_Winding5000_MountainNoHumps5000"]
    names = ["Oval5000_Standard5000_Winding5000_MountainNoHumps5000"]

    state_dim = 15
    action_dim = 3
    max_action = 1

    counter = 0

    for buffer_path in buffer_paths:
        replay_buffer.load_memory(buffer_path)

        ## Pretrain the actor and critic separately using data from the replay buffer
        actor = Actor(state_dim, action_dim, seed=0)
        #critic = Critic(state_dim, action_dim, seed=0)
        #critic = pretrain_critic_from_replay_buffer(critic,replay_buffer,batch_size=64,epochs=20)
        actor = pretrain_actor_from_replay_buffer(actor,replay_buffer,batch_size=64,epochs=50)
   
        ## Save the pre-trained actor and critic
        actor_only_path = "DataStorage/ImitationActor/imi_actor_" + names[counter] +".pth"
        #critic_only_path = "DataStorage/ImitationCritic/imi_critic_" + names[counter] +".pth"
        actor.save_model(actor_only_path)
        #critic.save_model(critic_only_path)
        counter = counter+1

if __name__ == "__main__":
    main()