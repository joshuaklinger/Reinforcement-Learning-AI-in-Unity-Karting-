import numpy as np #type: ignore
import random
import copy
import torch #type: ignore
import torch.nn.functional as F #type: ignore
import torch.optim as optim #type: ignore
from LearningAlgorithms.actor import Actor #type: ignore
from LearningAlgorithms.critic import Critic #type: ignore
from LearningAlgorithms.replaybuffer import ReplayBuffer #type: ignore

device = torch.device("cpu")

class DDPGAgent:
    def __init__(self, state_size, action_size, random_seed, shared_critic):
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(random_seed)

        if shared_critic is None:
            self.critic_local = Critic(state_size, action_size, random_seed).to(device)
        else:
            self.critic_local = shared_critic

        self.actor_local = Actor(state_size, action_size, random_seed).to(device)
        self.actor_target = Actor(state_size, action_size, random_seed).to(device)
        self.actor_optimizer = optim.Adam(self.actor_local.parameters(), lr=1e-4)

        self.critic_target = Critic(state_size, action_size, random_seed).to(device)
        self.critic_optimizer = optim.Adam(self.critic_local.parameters(), lr=1e-3, weight_decay=0)

        self.noise = OUNoise(action_size, random_seed)
        self.memory = ReplayBuffer(buffer_size=int(1e6), batch_size=64, seed=random_seed)
    
    def load_pretrained_model(self, pretrained_actor_path, pretrained_critic_path, pretrained_replaybuffer):
        try:
            self.actor_local.load_model(pretrained_actor_path)
            self.critic_local.load_model(pretrained_critic_path)
            self.memory.load_memory(pretrained_replaybuffer)

            # self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
            # self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
            print("Pretrained model loaded successfully.")
        except Exception as e:
            print(f"An error occurred while loading the pre-trained model: {e}")

    def save_model(self, actor_file_path, critic_file_path, replaybuffer_path):
        """ checkpoint = {
            'actor_state_dict': self.actor_local.state_dict(),
            'critic_state_dict': self.critic_local.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict()
        } """

        self.actor_local.save_model(actor_file_path)
        self.critic_local.save_model(critic_file_path)
        self.memory.save_memory(replaybuffer_path)
        print("Saved actor, critic and replaybuffer")


    def act(self, state, add_noise=True):
        state = torch.from_numpy(state).float().to(device)
        self.actor_local.eval()
        with torch.no_grad():
            action = self.actor_local(state).cpu().data.numpy()
        self.actor_local.train()
        if add_noise:
            action += self.noise.sample()
        return np.clip(action, -1, 1)

    def step(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)
        if len(self.memory) > self.memory.batch_size:
            experiences = self.memory.sample()
            self.learn(experiences, gamma=0.99)

    def learn(self, experiences, gamma):
        states, actions, rewards, next_states, dones = experiences

        # Update critic
        actions_next = self.actor_target(next_states)
        Q_targets_next = self.critic_target(next_states, actions_next)
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))
        Q_expected = self.critic_local(states, actions)
        critic_loss = F.mse_loss(Q_expected, Q_targets)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Update actor
        actions_pred = self.actor_local(states)
        actor_loss = -self.critic_local(states, actions_pred).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update target networks
        self.soft_update(self.critic_local, self.critic_target, tau=1e-3)
        self.soft_update(self.actor_local, self.actor_target, tau=1e-3)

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
