import numpy as np #type: ignore
import random
import copy
import torch #type: ignore
import torch.nn.functional as F #type: ignore
import torch.optim as optim #type: ignore
from LearningAlgorithms.actor import Actor #type: ignore
from LearningAlgorithms.critic import Critic #type: ignore
from LearningAlgorithms.replaybuffer import ReplayBuffer #type: ignore
from typing import List

device = torch.device("cpu")

class MADDPG:
    def __init__(self, num_agents, state_size, action_size, random_seed):
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random_seed
        self.num_agents = num_agents
        self.critic = Critic(state_size, action_size, random_seed).to(device)
        self.actors: List[Actor] = []
        self.target_actors : List[Actor] = []
        self.actor_optimizers : List[optim.Adam] = []
        for i in range(num_agents):
            self.actors.append(Actor(state_size,action_size,random_seed))
            self.target_actors.append(Actor(state_size,action_size,random_seed))
            self.actor_optimizers.append(optim.Adam(self.actors[i].parameters(), lr=1e-4))

        self.critic_target = Critic(state_size, action_size, random_seed).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3, weight_decay=0)

        self.noise = OUNoise(action_size, random_seed)
        self.memory = ReplayBuffer(buffer_size=int(1e6), batch_size=64, seed=random_seed)
    
    def load_pretrained_model(self, pretrained_actor_paths:List[str], pretrained_critic_path, pretrained_replaybuffer_path):
        try:
            if len(pretrained_actor_paths) != self.num_agents: assert "actors != num_agents"
            for i in range(self.num_agents):
                self.actors[i].load_model(pretrained_actor_paths[i])
            self.critic.load_model(pretrained_critic_path)
            self.memory.load_memory(pretrained_replaybuffer_path)

            # self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
            # self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
            print("Pretrained model loaded successfully.")
        except Exception as e:
            print(f"An error occurred while loading the pre-trained model: {e}")

    def save_model(self, actor_file_path, critic_file_path, replaybuffer_path):
        for i in range(self.num_agents):
            self.actors[i].save_model(actor_file_path+str(i)+".pth")
        self.critic.save_model(critic_file_path)
        self.memory.save_memory(replaybuffer_path)
        print("Saved actor, critic and replaybuffer")


    def act(self, state, add_noise=True):
        state = torch.from_numpy(state).float().to(device)
        self.actor.eval()
        with torch.no_grad():
            action = self.actor_local(state).cpu().data.numpy()
        self.actor.train()
        if add_noise:
            action += self.noise.sample()
        return np.clip(action, -1, 1)

    def step(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)
        if len(self.memory) > self.memory.batch_size:
            experiences = []
            for i in range(self.num_agents):
                experiences.append(self.memory.sample())
            self.learn(experiences, gamma=0.99)

    def learn(self, experiences, gamma):

        # Update critic
        for i, target_actor in enumerate(self.target_actors):
            states, actions, rewards, next_states, dones = experiences[i]
            actions_next = target_actor(next_states)
            Q_targets_next = self.critic_target(next_states, actions_next)
            Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))
            Q_expected = self.critic(states, actions)
            critic_loss = F.mse_loss(Q_expected, Q_targets)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

        # Update actors
        for i, actor in enumerate(self.actors):
            states, actions, rewards, next_states, dones = experiences[i]
            actions_pred = actor(states)
            actor_loss = -self.critic(states, actions_pred).mean()
            self.actor_optimizers[i].zero_grad()
            actor_loss.backward()
            self.actor_optimizers[i].step()

        # Update target networks
        self.soft_update(self.critic, self.critic_target, tau=1e-3)
        for actor, target_actor in zip(self.actors, self.target_actors):
            self.soft_update(actor, target_actor, tau=1e-3)

    def soft_update(self, local_model, target_model, tau):
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)


class OUNoise:
    def __init__(self, size, seed, mu=0., theta=0.15, sigma=0.2):
        self.size = size
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.seed = random.seed(seed)
        self.reset()

    def reset(self):
        self.state = copy.copy(self.mu)

    def sample(self):
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.array([random.random() for i in range(len(x))])
        self.state = x + dx
        return self.state
