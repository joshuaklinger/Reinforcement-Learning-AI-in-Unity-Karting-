import torch
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from agent_training.archive.DDPG import DDPG, train_ddpg
from LearningAlgorithms.actor import Actor
from mlagents_envs.base_env import ActionTuple
from Helpers.karting_helpers import load_config
from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel

# Device configuration
device = torch.device("cpu")

def evaluate_actor(env, actor: Actor,obs_dim ,num_episodes=100, max_steps=1000):
    behavior_name = list(env.behavior_specs)[0]
    for episode in range(num_episodes):
        env.reset()
        decision_steps, terminal_steps = env.get_steps(behavior_name)
        state = decision_steps.obs[0][0][-obs_dim:]
        episode_reward = 0
        actor.eval()
        for step in range(max_steps):
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                action = actor(state_tensor).cpu().data.numpy().flatten()
            action_tuple = ActionTuple(continuous=action.reshape(1, -1))
            print(f"Action {action}")
            
            env.set_actions(behavior_name, action_tuple)
            env.step()

            decision_steps, terminal_steps = env.get_steps(behavior_name)
            if len(decision_steps) > 0:
                next_state = decision_steps.obs[0][0][-obs_dim:]
                reward = decision_steps.reward[0]
                done = False
            elif len(terminal_steps) > 0:
                next_state = terminal_steps.obs[0][0][-obs_dim:]
                reward = terminal_steps.reward[0]
                done = True
            
            state = next_state
            
            if done:
                break

        print(f"Episode {episode + 1}, Reward: {episode_reward}")


def main():
    config_path = "config.json"
    config = load_config(config_path)
    unity_path = config["unity_path"]

    # Configure Unity environment settings
    position_side_channel = GlobalPositionSideChannel()
    checkpoint_sidechannel = CheckpointIndexSideChannel()
    engine_configuration_channel = EngineConfigurationChannel()
    engine_configuration_channel.set_configuration_parameters(time_scale=1.0)
    env = UnityEnvironment(file_name=unity_path, worker_id=1, side_channels=[engine_configuration_channel,position_side_channel, checkpoint_sidechannel])
    env.reset()

    state_dim = 15  # Adjust according to your state dimension
    action_dim = 3  # Adjust according to your action dimension
    max_action = 1  # Adjust according to your action limits

    # Load pretrained models if available
    pretrained_actor_path = "DataStorage/imi_pretrained_actor.pth"
    pretrained_critic_path = "DataStorage/imi_pretrained_critic.pth"
    replaybuffer_path = "DataStorage/imi_buffer.pkl"
    actor:Actor = Actor(state_dim, action_dim, seed=0)
    print(actor.state_dict())
    actor.load_model(pretrained_actor_path)
    print(actor.state_dict())

   
    #ddpg_agent.load_pretrained_models(pretrained_actor_path, pretrained_critic_path, replaybuffer_path)

    try:
        evaluate_actor(env, actor, obs_dim=15, num_episodes=100, max_steps=1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
