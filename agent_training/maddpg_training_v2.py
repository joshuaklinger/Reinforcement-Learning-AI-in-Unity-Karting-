import random
import numpy as np #type: ignore
import torch #type: ignore
import traceback
import json
import time
from Helpers.unity_env_wrapper import UnityEnvWrapper
from LearningAlgorithms.maddpg import MADDPG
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
pretrained_actor_path1 = "DataStorage/MADDPG/ma_actor0.pth"
pretrained_actor_path2 = "DataStorage/MADDPG/ma_actor1.pth"
pretrained_actor_path3 = "DataStorage/MADDPG/ma_actor2.pth"
pretrained_critic_path = "DataStorage/MADDPG/ma_critic_v1.0.pth"
pretrained_replaybuffer_path = "DataStorage/MADDPG/ma_replaybuffer_v1.0.pkl"

#train_episode=[50 100 200 500 1000 2000]

try:
    env = UnityEnvWrapper(env_path=env_path, worker_id=1, time_scale=1)
    print("Environment initialized")

    num_agents = env.num_agents
    print(f"Number of agents: {num_agents}")

    agent_scores = [0.0 for _ in range(num_agents)]

    # Create a single agent instance for centralized learning
    agent = MADDPG(num_agents=num_agents, state_size=env.observation_space, action_size=env.action_space, random_seed=0)
    print("Agent initialized")

    agent.load_pretrained_model(pretrained_actor_paths=[pretrained_actor_path1,pretrained_actor_path2,pretrained_actor_path3],
                                pretrained_critic_path=pretrained_critic_path,
                                pretrained_replaybuffer_path=pretrained_replaybuffer_path)

    n_episodes = 1
    max_steps_per_episode = 1000

    # Start training loop
    for i_episode in range(1, n_episodes + 1):
        start_time = time.perf_counter()

        # Reset environment and get initial states
        states = env.reset() # states = 3 agents * observations
        scores = np.zeros(num_agents)
        step_count = 0
        done = [False] * num_agents

        # Execute episode loop
        while not any(done) and step_count < max_steps_per_episode:
            # Batched action computation using a single agent's policy
            actions = []
            for i in range(num_agents):
                obs = states[i]
                agent.actors[i].eval()
                state_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)
                with torch.no_grad():
                    action = agent.actors[i](state_tensor).cpu().data.numpy().flatten()
                actions.append(action)
                #action_tuple = ActionTuple(continuous=action.reshape(1, -1))
            #actions = [agent.act(state) for state in states]
            actions_neu = [np.array(coord, dtype=np.float32) for coord in actions]

            # Beispielhafte Anpassung (da das Beispiel hier nur ein einzelnes Array zeigt, könnte es mehrere enthalten)
            # Nehmen wir an, dass wir aus dem gegebenen Array 3 verschiedene Arrays machen müssen, müssen wir zufällige Arrays erstellen
            env_input = []
            for action_neu in actions_neu:
                np.array(action_neu, dtype=np.float32)
                env_input.append(action_neu)
            next_states, rewards, dones = env.step(np.vstack(env_input))
            #next_states, rewards, dones = env.step(np.vstack(actions))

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
    best_agent = agent.actors[best_agent_index]
    print(f"Best average agent: {best_agent_index} with average score: {average_scores[best_agent_index]}")

    best_actor_path = "DataStorage/MADDPG/ma_actor"
    best_critic_path = "DataStorage/MADDPG/ma_critic.pth"
    replaybuffer_path = "DataStorage/MADDPG/ma_replaybuffer.pkl"

    agent.save_model(best_actor_path, best_critic_path, replaybuffer_path)
    best_agent.save_model("DataStorage/MADDPG/ma_actor_best.pth")

    # Export model after training
    #export_to_onnx(best_agent.actor, opset_version=11, file="TrainedModels/maddpg_agent.onnx")
    #save_checkpoint(combined_actor, filename='ddpg_agent.pth')

except Exception as e:
    print(f"An error occurred: {e}")
    traceback.print_exc()

finally:
    if env is not None:
        env.close()
    print("Training finished, returning to terminal.")