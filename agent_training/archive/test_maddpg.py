import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from maddpg import MADDPG

def main():
    unity_path2="/Users/nickwiele/Desktop/Master Informatik/03 SS 2024/Praktikum_AutonomeSysteme/Projekt/reinforcedracers/agent_training/UnityProject/project.app"

    env = UnityEnvironment(file_name=unity_path2)
    env.reset()

    behavior_name = list(env.behavior_specs)[0]
    print(f"Behavior name: {behavior_name}")

    spec = env.behavior_specs[behavior_name]
    print(f"Action space: {spec.action_spec}")
    print(f"Observation space: {spec.observation_specs}")

    state_dim = 48
    action_dim = 3
    num_agents = 3
    maddpg_agent = MADDPG(state_dim, action_dim, num_agents)
    
    try:
        maddpg_agent.train(env, num_episodes=1000)
    finally:
        # Ensure the environment is closed properly
        env.close()

if __name__ == "__main__":
    main()