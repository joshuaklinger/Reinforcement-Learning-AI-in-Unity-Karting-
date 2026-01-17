from mlagents_envs.environment import UnityEnvironment, ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
import numpy as np
from Helpers.sidechannels import GlobalPositionSideChannel, CheckpointIndexSideChannel

class UnityEnvWrapper:
    def __init__(self, env_path,worker_id=1, time_scale=1.0):
        self.channel = EngineConfigurationChannel()
        self.channel.set_configuration_parameters(time_scale=time_scale)
        self.position_sidechannel: GlobalPositionSideChannel = GlobalPositionSideChannel()
        self.checkpoint_sidechannel:CheckpointIndexSideChannel = CheckpointIndexSideChannel()

        self.env = UnityEnvironment(file_name=env_path, worker_id=worker_id, side_channels=[self.channel, self.position_sidechannel, self.checkpoint_sidechannel])
        self.env.reset()
        self.behavior_name = list(self.env.behavior_specs.keys())[0]
        self.spec = self.env.behavior_specs[self.behavior_name]
        self.observation_space = self.spec.observation_specs[0].shape[0]
        self.action_space = self.spec.action_spec.discrete_branches[0] if self.spec.action_spec.is_discrete() else self.spec.action_spec.continuous_size
        self.num_agents = self.get_num_agents()
        print(f"Number of agents: {self.num_agents}")

    def get_num_agents(self):
        decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)
        return len(decision_steps.agent_id)

    def reset(self):
        self.env.reset()
        decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)
        return [decision_steps.obs[0][i] for i in range(self.num_agents)]  # Returning observations for all agents

    def step(self, actions):
        actions = np.vstack(actions)  # Ensuring actions are correctly shaped
        action_tuple = ActionTuple(continuous=actions) if self.spec.action_spec.is_continuous() else ActionTuple(discrete=actions)
        self.env.set_actions(self.behavior_name, action_tuple)
        self.env.step()
        decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)

        next_states = []
        rewards = []
        dones = []

        for i in range(self.num_agents):
            if i in decision_steps.agent_id:
                next_states.append(decision_steps.obs[0][i])
                rewards.append(decision_steps.reward[i])
                dones.append(False)
            else:
                # Check if terminal_steps.obs[0] exists and has a valid size
                if terminal_steps and len(terminal_steps.obs[0]) > i:
                    next_states.append(terminal_steps.obs[0][i])
                    rewards.append(terminal_steps.reward[i])
                    dones.append(True)
                else:
                    # Handle the case where terminal_steps.obs[0] doesn't have enough elements
                    # This might occur if terminal_steps.obs[0] has a size of 0 or 1 unexpectedly
                    next_states.append(np.zeros_like(next_states[-1]))  # Replace with appropriate default value
                    rewards.append(0.0)  # Replace with appropriate default value
                    dones.append(True)

        return next_states, rewards, dones

    def close(self):
        self.env.close()