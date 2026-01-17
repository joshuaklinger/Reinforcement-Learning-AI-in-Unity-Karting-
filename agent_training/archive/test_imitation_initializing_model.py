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

from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel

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

def pretrain_actor_critic_from_replay_buffer(actor, critic, replay_buffer, batch_size=64, epochs=10):
    dataset = ReplayBufferDataset(replay_buffer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=1e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    # set models to training mode
    actor.train()
    critic.train()

    # perform training
    for epoch in range(epochs):
        actor_epoch_loss = 0
        critic_epoch_loss = 0
        for batch in dataloader:
            states, actions, rewards, next_states, dones = batch 
            # in toal 312 batches with 20k replaybuffer and 64 batchsize

            # Train the Critic
            predicted_q_values = critic(states, actions)
            with torch.no_grad():
                next_actions = actor(next_states)
                next_q_values = critic(next_states, next_actions)
                target_q_values = rewards + (0.99 * next_q_values * (1 - dones))
            critic_loss = criterion(predicted_q_values, target_q_values)

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()
            critic_epoch_loss += critic_loss.item()

            # Train the Actor
            predicted_actions = actor(states)
            actor_loss = -critic(states, predicted_actions).mean()

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()
            actor_epoch_loss += actor_loss.item()
            
            # predicted_actions = actor(states)
            # loss = criterion(predicted_actions, actions)
            # actor_optimizer.zero_grad()
            # loss.backward()
            # actor_optimizer.step()
            # epoch_loss += loss.item()

        avg_actor_loss = actor_epoch_loss / len(dataloader)
        avg_critic_loss = critic_epoch_loss / len(dataloader)
        print(f"Epoch {epoch + 1}, Actor Loss: {avg_actor_loss}, Critic Loss: {avg_critic_loss}")

    return actor, critic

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

def evaluate_actor_only(env, actor: Actor,obs_dim ,num_episodes=100, max_steps=1000):
    behavior_name = list(env.behavior_specs)[0]
    for episode in range(num_episodes):
        env.reset()
        decision_steps, terminal_steps = env.get_steps(behavior_name)
        state = decision_steps.obs[0][0][-obs_dim:]
        episode_reward = 0
        actor.eval()
        for step in range(max_steps):
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                action = actor(state_tensor).cpu().data.numpy().flatten()
            action_tuple = ActionTuple(continuous=action.reshape(1, -1))
            print(f"Action {action}")
            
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
            
            state = next_state
            
            if done:
                break

        print(f"Episode {episode + 1}, Reward: {episode_reward}")

def evaluate_ddpg(env, ddpg:DDPG, obs_dim ,num_episodes=100, max_steps=1000 ):
    behavior_name = list(env.behavior_specs)[0]
    total_rewards = []
    
    for episode in range(num_episodes):
        env.reset()
        decision_steps, terminal_steps = env.get_steps(behavior_name)
        state = decision_steps.obs[0][0][-obs_dim:]
        episode_reward = 0
        
        for step in range(max_steps):
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                action = ddpg.actor(state_tensor).cpu().data.numpy().flatten()
            action_tuple = ActionTuple(continuous=action.reshape(1, -1))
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
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        total_rewards.append(episode_reward)
        print(f"Episode {episode + 1}, Reward: {episode_reward}")

    avg_reward = np.mean(total_rewards)
    print(f"Average Reward over {num_episodes} episodes: {avg_reward}")
    return avg_reward

def train_ddpg(env, ddpg_agent:DDPG, num_episodes=1000, max_steps=1000):
    behavior_name = list(env.behavior_specs)[0]
    for episode in range(num_episodes):
        env.reset()
        decision_steps, terminal_steps = env.get_steps(behavior_name)
        state = decision_steps.obs[0][0][-ddpg_agent.state_dim:]
        episode_reward = 0

        for step in range(max_steps):
            # Select an action using the DDPG agent
            action = ddpg_agent.select_action(state)
            action_tuple = ActionTuple(continuous=action.reshape(1, -1))
            env.set_actions(behavior_name, action_tuple)
            env.step()

            # Get the next state, reward, and done signal
            decision_steps, terminal_steps = env.get_steps(behavior_name)
            if len(decision_steps) > 0:
                next_state = decision_steps.obs[0][0][-ddpg_agent.state_dim:]
                reward = decision_steps.reward[0]
                done = False
            elif len(terminal_steps) > 0:
                next_state = terminal_steps.obs[0][0][-ddpg_agent.state_dim:]
                reward = terminal_steps.reward[0]
                done = True

            # Store the experience in the replay buffer
            ddpg_agent.replay_buffer.add(state, action, reward, next_state, done)

            # Update the state and accumulate the reward
            state = next_state
            episode_reward += reward

            # Train the DDPG agent
            ddpg_agent.train(batch_size=ddpg_agent.replay_buffer.batch_size)

            if done:
                break

        print(f"Episode {episode + 1}, Reward: {episode_reward}")

    # Save the trained models
    ddpg_agent.actor.save_model("DataStorage/ddpg_trained_actor.pth")
    ddpg_agent.critic.save_model("DataStorage/ddpg_trained_critic.pth")
    ddpg_agent.replay_buffer.save_memory("DataStorage/ddpg_trained_replay_buffer.pkl")


def main():
    # Initialize the replay buffer and load the expert data
    buffer_size = int(20000)
    batch_size = 64
    replay_buffer = ReplayBuffer(buffer_size, batch_size, seed=0)

    # Load expert data into the replay buffer (Assuming data is stored in a file named 'expert_data.pkl')
    replay_buffer_path = "DataStorage/imi_buffer_neu2.pkl"
    replay_buffer.load_memory(replay_buffer_path)

    # Initialize the actor and critic
    state_dim = 15
    action_dim = 3
    max_action = 1  
    
    ## Pretrain the actor and critic together using data from the replay buffer
    # actor = Actor(state_dim, action_dim, seed=0)
    # critic = Critic(state_dim, action_dim, seed=0)
    # actor, critic = pretrain_actor_critic_from_replay_buffer(actor, critic, replay_buffer,batch_size=64,epochs=5)
    # actor.save_model("DataStorage/imi_pretrained_actor.pth")
    # critic.save_model("DataStorage/imi_pretrained_critic.pth")

    ## Pretrain the actor and critic separately using data from the replay buffer
    # actor2 = Actor(state_dim, action_dim, seed=0)
    # critic2 = Critic(state_dim, action_dim, seed=0)
    # critic2 = pretrain_critic_from_replay_buffer(critic2,replay_buffer,batch_size=64,epochs=5)
    # actor2 = pretrain_actor_from_replay_buffer(actor2,replay_buffer,batch_size=64,epochs=5)
   
    ## Save the pre-trained actor and critic
    actor_only_path = "DataStorage/imi_actoronly.pth"
    critic_only_path = "DataStorage/imi_criticronly.pth"
    # actor2.save_model(actor_only_path)
    # critic2.save_model(critic_only_path)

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

    # Load pretrained models if available
    actor3 = Actor(state_dim, action_dim, seed=0)
    pretrained_actor_path = "DataStorage/imi_actoronly_v1.0.pth"
    pretrained_critic_path = "DataStorage/imi_criticonly_v1.0.pth"
    actor3.load_model(pretrained_actor_path)

    ddpg_agent = DDPG(state_dim, action_dim, max_action)
    ddpg_agent.load_pretrained_models(pretrained_actor_path, pretrained_critic_path, replay_buffer_path)
    
 
    try:
        # evaluate_actor_only(env, actor3, obs_dim=15, num_episodes=100, max_steps=1000)
        avg_reward = evaluate_ddpg(env, ddpg_agent, obs_dim=15, num_episodes=2, max_steps=1000)
        print(f"Average Reward after evaluation: {avg_reward}")
    finally:
        env.close()

if __name__ == "__main__":
    main()