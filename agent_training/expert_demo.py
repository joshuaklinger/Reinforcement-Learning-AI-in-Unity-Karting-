from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel, HitObjectSideChannel
from LearningAlgorithms.expert import demo

def main():
    enviroment_paths = ["UnityProjectBuilds/mac-arm_evaluationNeu_inferencing.app",
                        "UnityProjectBuilds/mac-arm_ComplexOhneBuckel_inferencing.app",
                        "UnityProjectBuilds/mac-arm_KartingChallenge_inferencing.app",
                        "UnityProjectBuilds/mac-arm_Oval_inferencing.app",
                        "UnityProjectBuilds/mac-arm_winding_inferencing.app"
                       ]
    enviroment_paths = ["UnityProjectBuilds/mac-arm_KartingChallenge_inferencing.app",
                        "UnityProjectBuilds/mac-arm_winding_inferencing.app"
                       ]
    
    steering_sensities = 25
    accelartion_sensity = 26

    i = 0
    for path in enviroment_paths:
        # Create an instance of your custom side channel
        position_side_channel = GlobalPositionSideChannel()
        checkpoint_sidechannel = CheckpointIndexSideChannel()
        hit_object_side_channel = HitObjectSideChannel()
        engine_configuration_channel = EngineConfigurationChannel()
        engine_configuration_channel.set_configuration_parameters(time_scale=5.0)
        
        # Initialze environment
        env = UnityEnvironment(file_name=path, worker_id=1, side_channels=[engine_configuration_channel,position_side_channel, checkpoint_sidechannel,hit_object_side_channel])
        env.reset()

        # Demonstrate performance
        demo(env,steering_sensity=steering_sensities, accelartion_sensity=accelartion_sensity, obs_dim=15,max_steps=1000)
        
        i = i +1
        env.close()

if __name__ == "__main__":
    main()
