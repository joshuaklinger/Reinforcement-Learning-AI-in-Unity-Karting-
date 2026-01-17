import random
import numpy as np #type: ignore
import torch #type: ignore
import traceback
import json
import time
from Helpers.unity_env_wrapper import UnityEnvWrapper
from LearningAlgorithms.ddpg_agent2 import DDPGAgent
from LearningAlgorithms.critic import Critic
from LearningAlgorithms.replaybuffer import ReplayBuffer
from Helpers.export_helpers import export_to_onnx, save_checkpoint

def load_config(config_path):
    with open(config_path, 'r') as file:
        config = json.load(file)
    return config

device = torch.device("cpu")  # Ensure CPU is used

#config_path = "config.json"
#config = load_config(config_path)
env_path = "UnityProjectBuilds/Complex_Multi_Windows_Training/KartingChallenge.exe"
pretrained_actor_path = "DataStorage/MADDPG/ma_actor_v1.0.pth"
pretrained_critic_path = "DataStorage/MADDPG/ma_critic_v1.0.pth"
pretrained_replaybuffer_path = "DataStorage/MADDPG/ma_replaybuffer_v1.0.pkl"

#train_episode=[50 100 200 500 1000 2000]

try:
    env = UnityEnvWrapper(env_path=env_path, worker_id=1, time_scale=1)
    print("Environment initialized")

    num_agents = env.num_agents
    print(f"Number of agents: {num_agents}")

    shared_critic = Critic(state_size=env.observation_space, action_size=env.action_space, seed=0).to(device)
    shared_critic.load_model(pretrained_critic_path)

    agent_scores = [0.0 for _ in range(num_agents)]

    # Create a single agent instance for centralized learning
    agents = [DDPGAgent(state_size=env.observation_space, action_size=env.action_space, random_seed=i, shared_critic=shared_critic) for i in range(num_agents)]
    print("Agent initialized")

    for agent in agents:
        agent.load_pretrained_model(pretrained_actor_path, pretrained_critic_path, pretrained_replaybuffer_path)

    shared_memory = ReplayBuffer(buffer_size=int(1e6), batch_size=64, seed=0)

    n_episodes = 1
    max_steps_per_episode = 1000

    # Start training loop
    for i_episode in range(1, n_episodes + 1):
        start_time = time.perf_counter()

        # Reset environment and get initial states
        states = env.reset() # states = 3*observations
        scores = np.zeros(num_agents)
        step_count = 0
        done = [False] * num_agents

        # Execute episode loop
        while not any(done) and step_count < max_steps_per_episode:
            # Batched action computation using a single agent's policy
            actions = [agent.act(state) for state in states]
            print(actions)
            next_states, rewards, dones = env.step(np.vstack(actions))

            # Agent learning using the centralized agent
            for state, action, reward, next_state, done_flag in zip(states, actions, rewards, next_states, dones):
                agent.step(state, action, reward, next_state, done_flag)

            # Update states and scores
            states = next_states
            scores += rewards
            step_count += 1
            done = dones

        for i in range(num_agents):
            agent_scores[i] += np.sum(scores[i])

        episode_duration = time.perf_counter() - start_time
        print(f"Episode {i_episode}, Rewards: {scores}, Total Reward: {np.sum(scores)}, Steps: {step_count}, Duration: {episode_duration:.2f}s")

        average_scores = [score / n_episodes for score in agent_scores]

    best_agent_index = np.argmax(average_scores)
    best_agent = agents[best_agent_index]
    print(f"Best average agent: {best_agent_index} with average score: {average_scores[best_agent_index]}")

    best_actor_path = "DataStorage/MADDPG/ma_actor"
    best_critic_path = "DataStorage/MADDPG/ma_critic.pth"
    replaybuffer_path = "DataStorage/MADDPG/ma_replaybuffer.pkl"

    best_agent.save_model(best_actor_path, best_critic_path, replaybuffer_path)

    # Export model after training
    export_to_onnx(best_agent.actor_local, opset_version=11, file="TrainedModels/maddpg_agent.onnx")
    #save_checkpoint(combined_actor, filename='ddpg_agent.pth')

except Exception as e:
    print(f"An error occurred: {e}")
    traceback.print_exc()

finally:
    if env is not None:
        env.close()
    print("Training finished, returning to terminal.")