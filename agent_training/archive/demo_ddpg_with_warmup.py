import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
import json

class ReplayBuffer:
    def __init__(self, max_size):
        self.buffer = deque(maxlen=max_size)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)

    def size(self):
        return len(self.buffer)

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.l1 = nn.Linear(state_dim, 400)
        self.l2 = nn.Linear(400, 300)
        self.l3 = nn.Linear(300, action_dim)
        self.max_action = max_action

    def forward(self, state):
        x = torch.relu(self.l1(state))
        x = torch.relu(self.l2(x))
        x = torch.tanh(self.l3(x)) * self.max_action
        return x

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.l1 = nn.Linear(state_dim + action_dim, 400)
        self.l2 = nn.Linear(400, 300)
        self.l3 = nn.Linear(300, 1)

    def forward(self, state, action):
        x = torch.relu(self.l1(torch.cat([state, action], 1)))
        x = torch.relu(self.l2(x))
        x = self.l3(x)
        return x

class DDPG:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action)
        self.actor_target = Actor(state_dim, action_dim, max_action)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)

        self.critic = Critic(state_dim, action_dim)
        self.critic_target = Critic(state_dim, action_dim)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)

        self.replay_buffer = ReplayBuffer(max_size=1000000)
        self.max_action = max_action
        self.discount = 0.99
        self.tau = 0.005
        self.exploration_noise = 0.1  # Noise scale for exploration

    def select_action(self, state, explore=True):
        state = torch.FloatTensor(state.reshape(1, -1))
        action = self.actor(state).cpu().data.numpy().flatten()
        if explore:
            action = action + np.random.normal(0, self.exploration_noise, size=action.shape)
        return np.clip(action, -self.max_action, self.max_action)

    def train(self, batch_size=100):
        if self.replay_buffer.size() < batch_size:
            return

        state, action, reward, next_state, done = self.replay_buffer.sample(batch_size)
        
        state = torch.FloatTensor(state)
        action = torch.FloatTensor(action)
        reward = torch.FloatTensor(reward).reshape(-1, 1)
        next_state = torch.FloatTensor(next_state)
        done = torch.FloatTensor(done).reshape(-1, 1)

        # Compute the target Q value
        with torch.no_grad():
            next_action = self.actor_target(next_state)
            target_Q = self.critic_target(next_state, next_action)
            target_Q = reward + ((1 - done) * self.discount * target_Q)

        # Get current Q estimate
        current_Q = self.critic(state, action)

        # Compute critic loss
        critic_loss = nn.MSELoss()(current_Q, target_Q)

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Compute actor loss
        actor_loss = -self.critic(state, self.actor(state)).mean()

        # Optimize the actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update the frozen target models
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

def guided_exploration(state, decision_steps):
    steering = np.random.uniform(-1, 1, size=(len(decision_steps), 1))
    if np.random.rand() > 0.2:  # 80% chance to accelerate
        accelerating = np.random.uniform(0, 1, size=(len(decision_steps), 1))
        braking = np.zeros((len(decision_steps), 1))
    else:  # 20% chance to brake
        accelerating = np.zeros((len(decision_steps), 1))
        braking = np.random.uniform(0, 1, size=(len(decision_steps), 1))
    action = np.hstack((steering, accelerating, braking))
    return action

def train_ddpg(env, ddpg, num_episodes=1000, max_steps=1000, batch_size=100, guided_exploration_episodes=10):
    behavior_name = list(env.behavior_specs)[0]
    
    for episode in range(num_episodes):
        env.reset()
        decision_steps, terminal_steps = env.get_steps(behavior_name)
        state = decision_steps.obs[0][0][-12:]  # Extract the last 12 dimensions

        episode_reward = 0

        for step in range(max_steps):
            if episode < guided_exploration_episodes:
                action = guided_exploration(state, decision_steps)
            else:
                action = ddpg.select_action(np.array(state))
            
            action_tuple = ActionTuple(continuous=action.reshape(1, -1))
            print(f"Actions: {action_tuple.continuous}")
            env.set_actions(behavior_name, action_tuple)
            env.step()

            decision_steps, terminal_steps = env.get_steps(behavior_name)

            if len(decision_steps) > 0:
                next_state = decision_steps.obs[0][0][-12:]  # Extract the last 12 dimensions
                reward = decision_steps.reward[0]
                done = False
            elif len(terminal_steps) > 0:
                next_state = terminal_steps.obs[0][0][-12:]  # Extract the last 12 dimensions
                reward = terminal_steps.reward[0]
                done = True

            ddpg.replay_buffer.add(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward

            if done:
                break

            ddpg.train(batch_size)

        print(f"Episode {episode + 1}, Reward: {episode_reward}")

def load_config(config_path):
    with open(config_path, 'r') as file:
        config = json.load(file)
    return config

def main():
    config_path = "config.json"
    config = load_config(config_path)
    unity_path = config["unity_path"]
    env = UnityEnvironment(file_name=unity_path, worker_id=1)
    env.reset()

    behavior_name = list(env.behavior_specs)[0]
    print(f"Behavior name: {behavior_name}")

    spec = env.behavior_specs[behavior_name]
    print(f"Action space: {spec.action_spec}")
    print(f"Observation space: {spec.observation_specs}")

    state_dim = 12 # a 12 dimensional observation which is stacked 4 times 
    action_dim = 3 # steering in [-1;1] braking in [0;1] accelerating [0;1] all continuous 
    num_agents = 3

    ddpg = DDPG(state_dim,
                action_dim,
                max_action=1)

    try:
        train_ddpg(env, ddpg, num_episodes=100, max_steps=100, guided_exploration_episodes=10)
    finally:
        env.close()

if __name__ == "__main__":
    main()
