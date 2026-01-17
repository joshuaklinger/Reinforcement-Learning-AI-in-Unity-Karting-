import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
import json

def load_config(config_path):
    with open(config_path, 'r') as file:
        config = json.load(file)
    return config

def main():
    try:
        config_path = "config.json"
        config = load_config(config_path)

        # Pfad zur Unity-Build-Datei
        unity_path = config["unity_path"]
        
        # Unity Environment initialisieren
        env = UnityEnvironment(file_name=unity_path, worker_id=1)
        env.reset()

        behavior_name = list(env.behavior_specs)[0]
        print(f"Behavior name: {behavior_name}")

        spec = env.behavior_specs[behavior_name]
        print(f"Action space: {spec.action_spec}")
        print(f"Observation space: {spec.observation_specs}")

        # Beispiel für die Nutzung der ML-Agents API
        for episode in range(5):  # Führe 5 Episoden aus
            env.reset()
            decision_steps, terminal_steps = env.get_steps(behavior_name)
            done = False
            while not done:
                if spec.action_spec.is_continuous() and spec.action_spec.continuous_size == 3:
                    # Generate a single random number for steering
                    steering = np.random.uniform(-1, 1)
                    # Favor acceleration over braking
                    if np.random.rand() > 0.2:  # 80% chance to accelerate
                        accelerating = np.random.uniform(0, 1)
                        braking = 0.0
                    else:  # 20% chance to brake
                        accelerating = 0.0
                        braking = np.random.uniform(0, 1)

                    print(f"Steering: {steering}\nAccelerating: {accelerating}\nBraking: {braking}")

                    # Combine the steering, accelerating, and braking into a single array
                    action = np.array([steering, accelerating, braking]).reshape(1, -1)
                    # Create the action tuple, discrete = [] because of no discrete actions exist
                    action_tuple = ActionTuple(discrete=np.zeros((1, 0)), continuous=action)

                else:
                    raise ValueError("Expected a continuous action space of size 3")

                env.set_actions(behavior_name, action_tuple)
                env.step()

                decision_steps, terminal_steps = env.get_steps(behavior_name)
                done = len(terminal_steps) > 0
                if done:
                    reward = terminal_steps.reward[0]
                    obs = terminal_steps.obs[0][0]
                else:
                    reward = decision_steps.reward[0]
                    obs = decision_steps.obs[0][0]
                # Teilen Sie die Beobachtungen in einzelne Variablen auf
                lidar_readings = obs[:9]  # 9 Lidar-Sensoren
                current_speed = obs[9]    # aktuelle Geschwindigkeit
                direction = obs[10]       # Richtung
                distance_to_next_collider = obs[11]  # Entfernung zum nächsten Collider

                # Überprüfen Sie die Größe und Form der Beobachtung
                observation_shape = obs.shape
                print(f"Observation shape: {observation_shape}")
                print(f"Observation size: {len(obs)}")
                print(f"Observation values: {obs}")
                if len(obs) == 48:
                    most_recent_obs = obs[-12:]  # Nehmen Sie die letzten 12 Werte, die die jüngste Beobachtung darstellen
                else:
                    most_recent_obs = obs  # Falls keine Stapel vorhanden sind, verwenden Sie die gesamte Beobachtung

                # Teilen Sie die jüngste Beobachtung in einzelne Variablen auf
                lidar_readings = most_recent_obs[:9]  # 9 Lidar-Sensoren
                current_speed = most_recent_obs[9]    # aktuelle Geschwindigkeit
                direction = most_recent_obs[10]       # Richtung
                distance_to_next_collider = most_recent_obs[11]  # Entfernung zum nächsten Collider

                # Ausgabe der einzelnen Beobachtungsvariablen
                print(f"Reward: {reward}")
                print(f"Lidar readings: {lidar_readings}")
                print(f"Current speed: {current_speed}")
                print(f"Direction: {direction}")
                print(f"Distance to next collider: {distance_to_next_collider}")
    finally:
        env.close()
    

if __name__ == "__main__":
    main()
