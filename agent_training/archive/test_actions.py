import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
import json
import time

def load_config(config_path):
    with open(config_path, 'r') as file:
        config = json.load(file)
    return config

def test_action(env, behavior_name, num_agents, action_index, action_value, duration=5):
    """
    Test a single action by setting a specific action index to a given value and the rest to zero.
    """
    action_array = np.zeros((num_agents, 3))
    action_array[:, action_index] = action_value
    action_tuple = ActionTuple(discrete=np.zeros((num_agents, 0)), continuous=action_array)
    
    start_time = time.time()
    while time.time() - start_time < duration:
        env.set_actions(behavior_name, action_tuple)
        env.step()
        decision_steps, terminal_steps = env.get_steps(behavior_name)
        done = len(terminal_steps) > 0
        if done:
            break

        if len(decision_steps) > 0:
            obs = decision_steps.obs[0][0]
            reward = decision_steps.reward[0]
        elif len(terminal_steps) > 0:
            obs = terminal_steps.obs[0][0]
            reward = terminal_steps.reward[0]
        else:
            continue

        lidar_readings = obs[:9]
        current_speed = obs[9]
        direction = obs[10]
        distance_to_next_collider = obs[11]

        # print(f"Observation shape: {obs.shape}")
        # print(f"Reward: {reward}")
        # print(f"Lidar readings: {lidar_readings}")
        # print(f"Current speed: {current_speed}")
        # print(f"Direction: {direction}")
        # print(f"Distance to next collider: {distance_to_next_collider}")
        time.sleep(0.1)  # Adding a small delay to better observe changes

def main():
    try:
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

        num_agents = 1  # Adjust this based on your environment's number of agents
        action_size = spec.action_spec.continuous_size
        if action_size != 3:
            raise ValueError("Expected a continuous action space of size 3")

        action_labels = ["steering", "accelerating", "braking"]
        action_values = {
            "steering": [-1, 1],  # Test extremes for steering
            "accelerating": [0, 1],  # Test extremes for accelerating
            "braking": [0, 1]    # Test extremes for braking
        }

        for episode in range(1):
            env.reset()
            decision_steps, terminal_steps = env.get_steps(behavior_name)

            for action_index, action_label in enumerate(action_labels):
                for action_value in action_values[action_label]:
                    print(f"Testing {action_label} with value {action_value}")
                    test_action(env, behavior_name, num_agents, action_index, action_value, duration=5)

    finally:
        env.close()

if __name__ == "__main__":
    main()
