import torch
import os

from Helpers.logging_helpers import LoggingHelpers, LoggingDataObject, EVALUATION_HEADER
from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel, HitObjectSideChannel

from LearningAlgorithms.actor import Actor

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

# Device configuration
device = torch.device("cpu")

def sample_evaluation_data(env:UnityEnvironment,actor_imitation: Actor, agent_name,steps,position_side_channel,checkpoint_sidechannel, hit_object_sidechannel):
    print(f"Run evaluation of {agent_name} for {steps} steps")
    result_data_array = actor_imitation.evaluate(env,
                    position_side_channel,checkpoint_sidechannel, 
                    hit_object_sidechannel,
                    device,
                    obs_dim=15,
                    max_steps=steps)
    
    # Define the log directory and log file base name
    log_directory = 'Logs/ImitationActor'
    if not os.path.exists(log_directory):
        os.makedirs(log_directory)

    # Logging of evaluation data
    logfile_imitation = agent_name
    logfile_imitation = LoggingHelpers.get_next_log_file_name(log_directory, logfile_imitation)
    
    LoggingHelpers.create_log_file2(logfile_imitation, EVALUATION_HEADER)

    for i in range(len(result_data_array)):
        ds: LoggingDataObject = result_data_array[i]
        log_entry = [ds.step, ds.reward, ds.global_position, ds.last_hit_checkpoint, ds.current_hit,ds.speed,
                ds.direction, ds.acceleration, ds.sensor_0, ds.sensor_30, ds.sensor_45, ds.sensor_60, ds.sensor_90, ds.sensor_135,
                ds.sensor_neg30, ds.sensor_45,ds.sensor_neg60 ,ds.sensor_90, ds.sensor_neg135, ds.sensor_neg180,
                ds.set_steering, ds.set_acceleration, ds.set_braking,ds.timestamp, ds.step_duration]
        LoggingHelpers.write_log_to_csv(log_entry, logfile_imitation)

def main():
    # Initialize vars
    state_dim = 15
    action_dim = 3 
    
    # Configure Unity environment settings
    unity_path = "UnityProjectBuilds/mac-arm_evaluationNeu_inferencing.app"
    
    names = ["Oval10000", "Oval5000_Standard5000", "Oval3333_Standard3333_Winding3334", "Oval2500_Standard2500_Winding2500_MountainNoHumps2500",
             "Oval20000", "Oval10000_Standard10000", "Oval6666_Standard6666_Winding6668", "Oval5000_Standard5000_Winding5000_MountainNoHumps5000"]
    names = ["imitator"]

    for name in names:
        max_steps = 10000
        actor = Actor(state_dim, action_dim, seed=0)
        actor_path = "DataStorage/ImitationActor/imi_actor_"+name+".pth"
        actor_path = "DataStorage/ImitationActor/imi_actoronly_v1.0.pth"

        actor.load_model(actor_path)
        position_side_channel = GlobalPositionSideChannel()
        checkpoint_sidechannel = CheckpointIndexSideChannel()
        engine_configuration_channel = EngineConfigurationChannel()
        hit_object_sidechannel = HitObjectSideChannel()
        engine_configuration_channel.set_configuration_parameters(time_scale=50.0)
        env = UnityEnvironment(file_name=unity_path, worker_id=1, side_channels=[engine_configuration_channel,position_side_channel, checkpoint_sidechannel, hit_object_sidechannel])
        env.reset()
        sample_evaluation_data(env, actor,name+"_"+str(max_steps)+"Steps",max_steps,position_side_channel,checkpoint_sidechannel,hit_object_sidechannel)
        env.close()

if __name__ == "__main__":
    main() 

