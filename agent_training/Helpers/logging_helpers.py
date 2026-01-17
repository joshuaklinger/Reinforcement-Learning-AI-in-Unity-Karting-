import os
import csv
import torch
from stable_baselines3 import PPO
import time
import os
from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from typing import List
# from gym_unity.envs import UnityToGymWrapper

#from agent_training.train import position_side_channel, checkpoint_sidechannel
from Helpers.export_helpers import export_to_onnx, save_checkpoint
#from sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel


EVALUATION_HEADER = ['Steps', 'Reward',  'Global Position (x,y,z)', 'Last Hit Checkpoint', 'Current Hit','Speed', 'Direction', 'Acceleration',
                'Sensor_0', 'Sensor_30', 'Sensor_45', 'Sensor_60', 'Sensor_90', 'Sensor_135', 'Sensor_neg30', 'Sensor_neg45',
                'Sensor_neg60', 'Sensor_neg90', 'Sensor_neg135', 'Sensor_neg180', 'Set Steering', 'Set Accleration', 'Set Braking', 'Timestamp', 'Step Duration']
    

class LoggingHelpers:
    def parse_observation(observation):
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
        sensors_right = sensor_30 + sensor_45 + sensor_60 + sensor_90
        sensors_left = sensor_neg30 + sensor_neg45 + sensor_neg60
        steering = (sensors_right - sensors_left) / 40  # Normalized steering value
        return speed, direction, acceleration, sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_135, sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90, sensor_neg135, sensor_neg180, steering

    def create_log_file(log_file):
        #file_exists = os.path.isfile(log_file)
        with open(log_file, 'w', newline='') as csvfile:
            log_writer = csv.writer(csvfile, delimiter=';')
            # CSV-Header
            log_writer.writerow(
                ['NumAgents', 'Episode', 'Scores', 'Rewards', 'Steps',  'global_position', 'checkpoint_index', 'speed', 'direction', 'acceleration',
                 'sensor_0', 'sensor_30', 'sensor_45', 'sensor_60', 'sensor_90', 'sensor_135', 'sensor_neg30', 'sensor_neg45',
                 'sensor_neg60', 'sensor_neg90', 'sensor_neg135', 'sensor_neg180', 'steering', 'accleration', 'braking', 'step_duration'])
    
    def create_log_file2(log_file, header: List[str]):
        #file_exists = os.path.isfile(log_file)
        with open(log_file, 'w', newline='') as csvfile:
            log_writer = csv.writer(csvfile, delimiter=';')
            # CSV-Header
            log_writer.writerow(header)
    

    def create_log_file_mddpg_train(log_file):
        #file_exists = os.path.isfile(log_file)
        with open(log_file, 'w', newline='') as csvfile:
            log_writer = csv.writer(csvfile, delimiter=';')
            # CSV-Header
            log_writer.writerow(
                ['Env_nr', 'Episode', 'Scores', 'Rewards', 'Steps',  'global_position', 'checkpoint_index', 'speed', 'direction', 'acceleration',
                 'sensor_0', 'sensor_30', 'sensor_45', 'sensor_60', 'sensor_90', 'sensor_135', 'sensor_neg30', 'sensor_neg45',
                 'sensor_neg60', 'sensor_neg90', 'sensor_neg135', 'sensor_neg180', 'steering', 'accleration', 'braking', 'step_duration'])

    # Funktion, um Log-Einträge in eine CSV-Datei zu schreiben
    def write_log_to_csv(log_entry, log_file):
        #file_exists = os.path.isfile(log_file)
        with open(log_file, 'a', newline='') as csvfile:
            log_writer = csv.writer(csvfile, delimiter=';')
            log_writer.writerow(log_entry)
            #print(f"Write to log file {log_entry}")


    # Function to get the next available log file name
    def get_next_log_file_name(directory, base_name):
        existing_files = os.listdir(directory)
        log_files = [
            f for f in existing_files
            if f.startswith(base_name) and f.endswith('.csv') and f[len(base_name) + 1:-4].isdigit()
        ]
        if not log_files:
            return os.path.join(directory, f'{base_name}_1.csv')

        # Extract the highest number and increment it
        highest_number = max(
            [int(f[len(base_name) + 1:-4]) for f in log_files]
        )
        next_number = highest_number + 1
        return os.path.join(directory, f'{base_name}_{next_number}.csv')

    def trigger_logfile_creation(log_directory, base_log_file_name):

        # Create the log directory if it does not exist
        if not os.path.exists(log_directory):
            os.makedirs(log_directory)

        # Get the next log file name
        log_file = LoggingHelpers.get_next_log_file_name(log_directory, base_log_file_name)

        # Now log_file will have the path to the next available log file with incremented number
        print(f'Log file will be created at: {log_file}')

        # Open the log file for writing (or do any other operations)
        with open(log_file, 'w') as file:
            file.write('Time,Event\n')
            # Add log entries here

    # Funktion zum Exportieren des Modells als ONNX
    # Funktion zur Konvertierung und Exportierung des Modells nach ONNX
    def export_ppo_to_onnx(model_path, output_path, env):
        # Laden des trainierten PPO-Modells von Stable Baselines 3
        model = PPO.load(model_path, device='cpu')  # Lade das Modell auf der CPU

        # Beispielhafte Dummy-Eingabe, die der Form der Eingabe des Modells entspricht
        dummy_input = torch.randn(1, *env.observation_space.shape).to('cpu')  # Anpassen der Eingabegröße nach Bedarf

        # Exportiere das Modell nach ONNX
        torch.onnx.export(model.policy,  # Annahme: `policy` enthält das Modell in Stable Baselines 3
                          dummy_input,
                          output_path,
                          input_names=['obs'],
                          output_names=['actions'],
                          verbose=True)

        print(f"Modell erfolgreich als {output_path} exportiert")

    def evaluate_ppo(self, env, model, num_episodes=10, max_steps=128):
        position_side_channel = GlobalPositionSideChannel()
        checkpoint_sidechannel = CheckpointIndexSideChannel()
        # Define the log directory and log file base name
        base_log_file_name = 'PPO_log'
        log_directory = 'Logs'
        log_file = LoggingHelpers.get_next_log_file_name(log_directory, base_log_file_name)
        if not os.path.exists(log_directory):
            os.makedirs(log_directory)
        LoggingHelpers.create_log_file(log_file)
        # Evaluate the model
        for i_episode in range(1, num_episodes + 1):
            print(f"Evaluating episode {i_episode}")
            obs = env.reset()
            scores = 0
            step_count = 0
            done = False

            for step in range(max_steps):
                start_time = time.perf_counter()
                global_position = position_side_channel.get_global_position()
                checkpoint_index = checkpoint_sidechannel.get_last_hit_checkpoint_index()
                # print(f"Global Position: {global_position}, Checkpoint Index: {checkpoint_index}")
                actions, _ = model.predict(obs)
                obs, rewards, done, infos = env.step(actions)
                scores += rewards
                step_count += 1
                # Logging
                step_duration = time.perf_counter() - start_time
                speed, direction, acceleration, sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_135, sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90, sensor_neg135, sensor_neg180, steering = LoggingHelpers.parse_observation(
                    obs[0])
                log_entry = [1, i_episode, scores, rewards, step_count, global_position, checkpoint_index, speed,
                             direction, acceleration, sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_135,
                             sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90, sensor_neg135, sensor_neg180,
                             steering, step_duration]
                LoggingHelpers.write_log_to_csv(log_entry, log_file)
                if done:
                    break

class LoggingDataObject:
     def __init__(self,
                  step, 
                  set_steering,
                  set_acceleration,
                  set_braking,
                  reward, 
                  global_position, 
                  last_hit_checkpoint,
                  current_hit,
                  speed,
                  direction,
                  acceleration,
                  sensor_0,
                  sensor_30,
                  sensor_45,
                  sensor_60,
                  sensor_90,
                  sensor_135,
                  sensor_neg30,
                  sensor_neg45,
                  sensor_neg60,
                  sensor_neg90,
                  sensor_neg135,
                  sensor_neg180,
                  step_duration,
                  timestamp):
        self.step = step
        self.set_steering = set_steering
        self.set_acceleration = set_acceleration
        self.set_braking = set_braking
        self.reward = reward
        self.global_position = global_position
        self.last_hit_checkpoint = last_hit_checkpoint
        self.current_hit = current_hit
        self.speed = speed
        self.direction = direction
        self.acceleration = acceleration
        self.sensor_0 = sensor_0
        self.sensor_30 = sensor_30
        self.sensor_45 = sensor_45
        self.sensor_60 = sensor_60
        self.sensor_90 = sensor_90
        self.sensor_135 = sensor_135
        self.sensor_neg30 = sensor_neg30
        self.sensor_neg45 = sensor_neg45
        self.sensor_neg60 = sensor_neg60
        self.sensor_neg90 = sensor_neg90
        self.sensor_neg135 = sensor_neg135
        self.sensor_neg180 = sensor_neg180
        self.step_duration = step_duration
        self.timestamp = timestamp