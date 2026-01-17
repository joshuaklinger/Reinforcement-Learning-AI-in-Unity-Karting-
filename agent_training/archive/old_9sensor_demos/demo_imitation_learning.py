import numpy as np
import json
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
import pickle
from Helpers.karting_helpers import print_observation, parse_observation, parse_observation_history, load_config, print_actions, print_reward

def expert_algorithm(observation) -> np.ndarray:
    # Implement your manually designed expert algorithm here
    speed, direction, acceleration, sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90 = parse_observation(observation)
    # print_observation(observation)

    # Steering control using weighted average
    sensors_right = sensor_30 + sensor_45 + sensor_60 + sensor_90
    sensors_left = sensor_neg30 + sensor_neg45 + sensor_neg60 + sensor_neg90
    steering = (sensors_right - sensors_left) / 40  # Normalized steering value
    steering = max(-1, min(1, steering))  # Ensure steering value is within [-1, 1]

    # Accelerate more when there are no obstacles close by, and less when obstacles are near
    SENSOR_FRONT_MAX = 24.46 # MAX sensing distance front
    accelerating = max(0, min(1, sensor_0/SENSOR_FRONT_MAX))  # Normalize based on front distance
    
    # No nee for braking
    braking = 0 #braking = max(0, min(1, 1 - sensor_0)) 
    
    # Ensure one of accelerating or braking is zero
    if accelerating > braking:
        braking = 0
    else:
        accelerating = 0
    
    # print_actions(steering, accelerating, braking)

    action = np.array([steering, accelerating, braking]) #.reshape(1, -1)
    return action

def expert_algorithm_history(observation) -> np.ndarray:
    # Implement your manually designed expert algorithm here
    steering = np.clip(observation[10], -1, 1)
    accelerating = np.clip(1 - observation[9], 0, 1)
    braking = 0 if accelerating > 0.5 else 1
    
    action = np.array([steering, accelerating, braking]).reshape(1, -1)
    return action

def collect_expert_data(env, num_episodes=100, max_steps=1000):
    behavior_name = list(env.behavior_specs)[0]
    data = []

    for episode in range(num_episodes):
        env.reset()
        decision_steps, terminal_steps = env.get_steps(behavior_name)
        
        state = decision_steps.obs[0][0][-12:]
        # state_history = decision_steps.obs[0][0]

        for step in range(max_steps):
            print(f"Episode {episode} and step {step}")
            action = expert_algorithm(state)
            # action_history = expert_algorithm_history(state_history)

            action_tuple = ActionTuple(continuous=action.reshape(1, -1))  # Reshape to match the expected shape

            # action_tuple_history = ActionTuple(continuous=action_history)

            env.set_actions(behavior_name, action_tuple)
            env.step()

            decision_steps, terminal_steps = env.get_steps(behavior_name)

            if len(decision_steps) > 0:
                next_state = decision_steps.obs[0][0][-12:]
                state_new2 = decision_steps.obs[0][0]
                print(f"State: {state_new2}\nDimension {state_new2.shape}")
                # next_state_history = decision_steps.obs[0][0]
                reward = decision_steps.reward[0]
                done = False
            elif len(terminal_steps) > 0:
                next_state = terminal_steps.obs[0][0][-12:]
                # next_state_history = decision_steps.obs[0][0]
                reward = terminal_steps.reward[0]
                done = True

            print_reward(reward)
            
            data.append((state, action, reward))
            state = next_state
            # state_history = next_state_history

            if done:
                break

    return data

def main():
    config_path = "config.json"
    config = load_config(config_path)
    unity_path = config["unity_path"]
    env = UnityEnvironment(file_name=unity_path, worker_id=1)
    env.reset()

    expert_data = collect_expert_data(env, num_episodes=10, max_steps=400)
    print(expert_data)
    print("done")
    # np.save("expert_data.npy", expert_data, allow_pickle=True)
    with open("expert_data.pkl", "wb") as f:
        pickle.dump(expert_data, f)

    env.close()

if __name__ == "__main__":
    main()
