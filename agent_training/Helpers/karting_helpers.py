import json

def parse_observation(observation):
    speed = observation[0]
    direction = observation[1]
    sensor_0 = observation[2]
    sensor_30 = observation[3]
    sensor_60 = observation[4]
    sensor_90 = observation[5]
    sensor_neg30 = observation[6]
    sensor_neg60 = observation[7]
    sensor_neg90 = observation[8]
    sensor_45 = observation[9]
    sensor_neg45 = observation[10]
    acceleration = observation[11]
    return speed, direction, acceleration ,sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90

def parse_observation_history(observation):
    speeds = [observation[i] for i in [0, 12, 24, 36]]
    directions = [observation[i] for i in [1, 13, 25, 37]]
    
    sensors_0 = [observation[i] for i in [2, 14, 26, 38]]
    sensors_30 = [observation[i] for i in [3, 15, 27, 39]]
    sensors_60 = [observation[i] for i in [4, 16, 28, 40]]
    sensors_90 = [observation[i] for i in [5, 17, 29, 41]]
    sensors_neg30 = [observation[i] for i in [6, 18, 30, 42]]
    sensors_neg60 = [observation[i] for i in [7, 19, 31, 43]]
    sensors_neg90 = [observation[i] for i in [8, 20, 32, 44]]
    sensors_45 = [observation[i] for i in [9, 21, 33, 45]]
    sensors_neg45 = [observation[i] for i in [10, 22, 34, 46]]
    
    accelerations = observation[11]
    
    return speeds, directions, accelerations, sensors_0, sensors_30, sensors_45, sensors_60, sensors_90, sensors_neg30, sensors_neg45, sensors_neg60, sensors_neg90

def print_observation(observation) -> None:
    speed, direction, acceleration, sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90 = parse_observation(observation)
    print(f"Speed: {speed}")
    print(f"Direction: {direction}")
    print(f"Acceleration: {acceleration}")
    print(f"Sensor 0: {sensor_0}")
    print(f"Sensor 30: {sensor_30}")
    print(f"Sensor -30: {sensor_neg30}")
    print(f"Sensor 45: {sensor_45}")
    print(f"Sensor -45: {sensor_neg45}")
    print(f"Sensor 60: {sensor_60}")
    print(f"Sensor -60: {sensor_neg60}")
    print(f"Sensor 90: {sensor_90}")
    print(f"Sensor -90: {sensor_neg90}")

def print_actions(steering, accelerating, braking) -> None:
    print(f"Steering: {steering}")
    print(f"Accelerating: {accelerating}")
    print(f"Braking: {braking}")

def print_reward(reward) -> None:
    print(f"Reward: {reward}")

def load_config(config_path):
    with open(config_path, 'r') as file:
        config = json.load(file)
    return config

def parse_observation12sensors(observation):
    speed = observation[0]
    direction = observation[1]
    sensor_0 = observation[2]
    sensor_30 = observation[3]
    sensor_45 = observation[4]
    sensor_60 = observation[5]
    sensor_90 = observation[6]
    sensor_135 = observation[7]
    sensor_neg30 = observation[8]
    sensor_neg45 = observation[9]
    sensor_neg60 = observation[10]
    sensor_neg90 = observation[11]
    sensor_neg135 = observation[12]
    sensor_neg180 = observation[13]
    acceleration = observation[14]
    return speed, direction, acceleration ,sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_135,sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90, sensor_neg135, sensor_neg180

def parse_observation12sensors_export(observation):
    assert observation.dim() == 2, "Expected observation to have 2 dimensions (batch_size, obs_dim)"
    speed = observation[:, 0]
    direction = observation[:, 1]
    sensor_0 = observation[:, 2]
    sensor_30 = observation[:, 3]
    sensor_45 = observation[:, 4]
    sensor_60 = observation[:, 5]
    sensor_90 = observation[:, 6]
    sensor_135 = observation[:, 7]
    sensor_neg30 = observation[:, 8]
    sensor_neg45 = observation[:, 9]
    sensor_neg60 = observation[:, 10]
    sensor_neg90 = observation[:, 11]
    sensor_neg135 = observation[:, 12]
    sensor_neg180 = observation[:, 13]
    acceleration = observation[:, 14]
    return speed, direction, acceleration, sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_135, sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90, sensor_neg135, sensor_neg180
