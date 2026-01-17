import torch
from LearningAlgorithms.actor import Actor
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel, HitObjectSideChannel

# Device configuration
device = torch.device("cpu")

def main():
    # Initialize vars
    state_dim = 15
    action_dim = 3 
    
    # Configure Unity environment settings
    unity_path = "UnityProjectBuilds/mac-arm_evaluationNeu_inferencing.app"
    
    # Current best trained maddpg actor path
    # actor_path = "DataStorage/ImitationActor/imi_actor_Oval5000_Standard5000_Winding5000_MountainNoHumps5000.pth"
    actor_path = "DataStorage/ImitationActor/imi_actoronly_v1.0.pth"

    max_steps = 1000

    actor = Actor(state_dim, action_dim, seed=0)
    actor.load_model(actor_path)
    position_side_channel = GlobalPositionSideChannel()
    checkpoint_sidechannel = CheckpointIndexSideChannel()
    engine_configuration_channel = EngineConfigurationChannel()
    hit_object_sidechannel = HitObjectSideChannel()
    engine_configuration_channel.set_configuration_parameters(time_scale=2.0)
    env = UnityEnvironment(file_name=unity_path, worker_id=1, side_channels=[engine_configuration_channel,position_side_channel, checkpoint_sidechannel, hit_object_sidechannel])
    env.reset()
    actor.evaluate(env,position_side_channel,checkpoint_sidechannel,hit_object_sidechannel,device,15,max_steps)
    env.close()

if __name__ == "__main__":
    main() 

