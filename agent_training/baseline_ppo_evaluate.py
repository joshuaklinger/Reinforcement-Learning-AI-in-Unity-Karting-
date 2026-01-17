import torch
from Helpers.logging_helpers import LoggingHelpers, LoggingDataObject
from stable_baselines3 import PPO
from datetime import datetime
from Helpers.logging_helpers import LoggingHelpers, LoggingDataObject, EVALUATION_HEADER
from stable_baselines3.common.env_util import make_vec_env
from gym_unity.envs import UnityToGymWrapper
import os
import numpy as np
import time
from Helpers.karting_helpers import load_config
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel, HitObjectSideChannel

device = torch.device("cpu")


def evaluate_baseline(env: UnityToGymWrapper,
                      model: PPO,
                      position_side_channel: GlobalPositionSideChannel,
                      checkpoint_sidechannel: CheckpointIndexSideChannel,
                      hit_object_sidechannel: HitObjectSideChannel,
                      max_steps=5000):

    return_data = np.empty((max_steps), dtype=LoggingDataObject)
    obs = env.reset()

    for step in range(max_steps):
        start_time = time.perf_counter()

        # Ensure observation has the correct shape
        if len(obs.shape) == 1:  # If observation is flat (15,)
            obs = np.expand_dims(obs, axis=0)  # Add batch dimension

        actions, _ = model.predict(obs)

        action_temp = actions.reshape(1, -1).flatten()
        set_steering = action_temp[0]
        set_acceleration = action_temp[1]
        set_braking = action_temp[2]

        obs, reward, done, infos = env.step(actions)

        speed, direction, acceleration, sensor_0, sensor_30, sensor_45, sensor_60, sensor_90, sensor_135, sensor_neg30, sensor_neg45, sensor_neg60, sensor_neg90, sensor_neg135, sensor_neg180, steering = LoggingHelpers.parse_observation(
            obs)

        step_duration = time.perf_counter() - start_time

        stamp = datetime.now()
        timestamp_with_s = int(stamp.timestamp())
        timestamp_with_ms = int(stamp.timestamp() * 1000) + int(stamp.microsecond / 1000)
        timestamp = timestamp_with_ms

        global_position = position_side_channel.get_global_position()
        last_hit_checkpoint = checkpoint_sidechannel.get_last_hit_checkpoint_index()
        hit_detected = hit_object_sidechannel.get_current_hit_status()

        data_entry = LoggingDataObject(
            step=step,
            set_steering=set_steering,
            set_acceleration=set_acceleration,
            set_braking=set_braking,
            reward=reward,
            global_position=global_position,
            last_hit_checkpoint=last_hit_checkpoint,
            current_hit=hit_detected,
            speed=speed,
            direction=direction,
            acceleration=acceleration,
            sensor_0=sensor_0,
            sensor_30=sensor_30,
            sensor_45=sensor_45,
            sensor_60=sensor_60,
            sensor_90=sensor_90,
            sensor_135=sensor_135,
            sensor_neg30=sensor_neg30,
            sensor_neg45=sensor_neg45,
            sensor_neg60=sensor_neg60,
            sensor_neg90=sensor_neg90,
            sensor_neg135=sensor_neg135,
            sensor_neg180=sensor_neg180,
            step_duration=step_duration,
            timestamp=timestamp)

        return_data[step] = data_entry

    return return_data


def sample_evaluation_data(env: UnityEnvironment, model: PPO, agent_name: str, steps: int, position_side_channel,
                           checkpoint_sidechannel, hit_object_sidechannel):
    print(f"Run evaluation of {agent_name} for {steps} steps")
    result_data_array = evaluate_baseline(env,
                                          model,
                                          position_side_channel,
                                          checkpoint_sidechannel,
                                          hit_object_sidechannel,
                                          max_steps=steps)

    # Define the log directory and log file base name
    log_directory = 'Logs/Baseline_PPO'
    if not os.path.exists(log_directory):
        os.makedirs(log_directory)

    # Logging of evaluation data
    logfile_expert = agent_name
    logfile_expert = LoggingHelpers.get_next_log_file_name(log_directory, logfile_expert)

    # Assuming EVALUATION_HEADER is defined in logging_helpers.py
    LoggingHelpers.create_log_file2(logfile_expert, EVALUATION_HEADER)

    for i in range(len(result_data_array)):
        ds: LoggingDataObject = result_data_array[i]
        log_entry = [ds.step, ds.reward, ds.global_position, ds.last_hit_checkpoint, ds.current_hit, ds.speed,
                     ds.direction, ds.acceleration, ds.sensor_0, ds.sensor_30, ds.sensor_45, ds.sensor_60, ds.sensor_90,
                     ds.sensor_135, ds.sensor_neg30, ds.sensor_neg45, ds.sensor_neg60, ds.sensor_neg90,
                     ds.sensor_neg135,
                     ds.sensor_neg180, ds.set_steering, ds.set_acceleration, ds.set_braking, ds.timestamp,
                     ds.step_duration]
        LoggingHelpers.write_log_to_csv(log_entry, logfile_expert)


def main():
    unity_path = "UnityProjectBuilds/mac-arm_evaluationNeu_inferencing.app"
    train_episode_number_strings = ["50", "100", "200", "500", "1000", "2000"]
    max_steps = 1000

    for episodes in train_episode_number_strings:
        position_side_channel = GlobalPositionSideChannel()
        checkpoint_sidechannel = CheckpointIndexSideChannel()
        hit_object_sidechannel = HitObjectSideChannel()
        engine_configuration_channel = EngineConfigurationChannel()
        engine_configuration_channel.set_configuration_parameters(time_scale=1.0)

        unity_env = UnityEnvironment(file_name=unity_path, worker_id=1,
                                     side_channels=[engine_configuration_channel, position_side_channel,
                                                    checkpoint_sidechannel, hit_object_sidechannel])
        env = UnityToGymWrapper(unity_env, uint8_visual=False)

        model_path = f"DataStorage/Baseline_PPO/ppo_unity_{episodes}e_1000s.zip"
        model = PPO.load(model_path, device="cpu")

        env.reset()

        sample_evaluation_data(env, model, f"ppo_{episodes}e_{max_steps}s", max_steps, position_side_channel,
                               checkpoint_sidechannel, hit_object_sidechannel)

        env.close()


if __name__ == "__main__":
    main()
