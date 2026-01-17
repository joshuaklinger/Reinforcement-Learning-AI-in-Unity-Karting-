import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from mlagents_envs.base_env import ActionTuple
from LearningAlgorithms.actor import Actor
from LearningAlgorithms.critic import Critic
from LearningAlgorithms.replaybuffer import ReplayBuffer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DDPG:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, seed=0).to(device)
        self.actor_target = Actor(state_dim, action_dim, seed=0).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)

        self.critic = Critic(state_dim, action_dim, seed=0).to(device)
        self.critic_target = Critic(state_dim, action_dim, seed=0).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)

        self.replay_buffer = ReplayBuffer(buffer_size=1000000, batch_size=64, seed=0)
        self.max_action = max_action
        self.discount = 0.99
        self.tau = 0.005
        self.exploration_noise = 0.1
        self.state_dim = 15
        self.action_dim = 3

    def select_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state).cpu().data.numpy().flatten()
        self.actor.train()
        return (action + np.random.normal(0, self.exploration_noise, size=self.max_action)).clip(-self.max_action, self.max_action)

    def train(self, batch_size=64):
        if len(self.replay_buffer) < batch_size:
            return

        states, actions, rewards, next_states, dones = self.replay_buffer.sample()

        # Critic loss
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q = rewards + (1 - dones) * self.discount * self.critic_target(next_states, next_actions)
        current_q = self.critic(states, actions)
        critic_loss = nn.MSELoss()(current_q, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Actor loss
        predicted_actions = self.actor(states)
        actor_loss = -self.critic(states, predicted_actions).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Soft update
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def load_pretrained_models(self, pretrained_actor_path, pretrained_critic_path, replaybuffer_path):
        self.actor.load_model(pretrained_actor_path)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic.load_model(pretrained_critic_path)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.replay_buffer.load_memory(replaybuffer_path)

def train_ddpg(env, ddpg_agent: DDPG, num_episodes=100, max_steps=1000):
    behavior_name = list(env.behavior_specs)[0]
    obs_dim = ddpg_agent.state_dim
    for episode in range(num_episodes):
        env.reset()
        decision_steps, terminal_steps = env.get_steps(behavior_name)
        state = decision_steps.obs[0][0][-obs_dim:]
        episode_reward = 0

        for step in range(max_steps):
            action = ddpg_agent.select_action(state)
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

            ddpg_agent.replay_buffer.add(state, action, reward, next_state, done)
            ddpg_agent.train()

            state = next_state
            episode_reward += reward

            if done:
                break

        print(f"Episode {episode + 1}, Reward: {episode_reward}")
