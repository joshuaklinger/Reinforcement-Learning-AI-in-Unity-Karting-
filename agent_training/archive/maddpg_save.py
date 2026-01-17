import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from mlagents_envs.environment import UnityEnvironment
from gym_unity.envs import UnityToGymWrapper

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, state, action):
        x = torch.cat([state, action], 1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class MADDPG:
    def __init__(self, state_dim, action_dim, num_agents):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_agents = num_agents

        self.actors = [Actor(state_dim, action_dim) for _ in range(num_agents)]
        self.critics = [Critic(state_dim, action_dim) for _ in range(num_agents)]
        self.target_actors = [Actor(state_dim, action_dim) for _ in range(num_agents)]
        self.target_critics = [Critic(state_dim, action_dim) for _ in range(num_agents)]

        self.actor_optimizers = [optim.Adam(actor.parameters(), lr=0.001) for actor in self.actors]
        self.critic_optimizers = [optim.Adam(critic.parameters(), lr=0.001) for critic in self.critics]

        self.gamma = 0.95
        self.tau = 0.01
        self.memory = deque(maxlen=100000)
        self.batch_size = 64
        self.update_every = 4
        self.timestep = 0

    def update_targets(self, target, source):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, states):
        actions = []
        for i, actor in enumerate(self.actors):
            if i < len(states):
                state = torch.tensor(states[i], dtype=torch.float32).unsqueeze(0)
                print(f"State {i} shape before passing to actor: {state.shape}")  # Debug statement
                action = actor(state).detach().numpy()[0]
                actions.append(action)
            else:
                print(f"Invalid state index {i}. Skipping...")
        return np.array(actions)

    def replay(self):
        if len(self.memory) < self.batch_size:
            return

        minibatch = random.sample(self.memory, self.batch_size)

        for i in range(self.num_agents):
            states, actions, rewards, next_states, dones = zip(*minibatch)
            states = np.array(states)
            actions = np.array(actions)
            rewards = np.array(rewards)
            next_states = np.array(next_states)
            dones = np.array(dones)

            print(f"Shapes - states: {states.shape}, actions: {actions.shape}, rewards: {rewards.shape}, next_states: {next_states.shape}, dones: {dones.shape}")

            state_batch = torch.tensor(states[:, i, :], dtype=torch.float32)
            action_batch = torch.tensor(actions[:, i, :], dtype=torch.float32)
            reward_batch = torch.tensor(rewards[:, i], dtype=torch.float32).unsqueeze(1)
            next_state_batch = torch.tensor(next_states[:, i, :], dtype=torch.float32)
            done_batch = torch.tensor(dones[:, i], dtype=torch.float32).unsqueeze(1)

            next_actions = self.target_actors[i](next_state_batch)
            next_q_values = self.target_critics[i](next_state_batch, next_actions).detach()
            target_q_values = reward_batch + (self.gamma * next_q_values * (1 - done_batch))

            q_values = self.critics[i](state_batch, action_batch)
            critic_loss = nn.MSELoss()(q_values, target_q_values)

            self.critic_optimizers[i].zero_grad()
            critic_loss.backward()
            self.critic_optimizers[i].step()

            actor_loss = -self.critics[i](state_batch, self.actors[i](state_batch)).mean()

            self.actor_optimizers[i].zero_grad()
            actor_loss.backward()
            self.actor_optimizers[i].step()

            self.update_targets(self.target_actors[i], self.actors[i])
            self.update_targets(self.target_critics[i], self.critics[i])

    def train(self, env, num_episodes):
        for e in range(num_episodes):
            states = env.reset()
            print(f"Initial state shape: {np.array(states).shape}")  # Debug statement
            for time in range(500):  # Limit each episode to 500 timesteps
                actions = self.act(states)
                print(f"Shape of actions before returning: {actions.shape}")  # Debug statement
                next_states, rewards, dones, _ = env.step(actions)
                self.remember(states, actions, rewards, next_states, dones)
                self.replay()
                states = next_states

def main():
    env = UnityToGymWrapper(UnityEnvironment(file_name=None), allow_multiple_obs=True)
    state_dim = 48
    action_dim = 3
    num_agents = 2
    maddpg_agent = MADDPG(state_dim, action_dim, num_agents)
    maddpg_agent.train(env, num_episodes=1000)

if __name__ == "__main__":
    main()
