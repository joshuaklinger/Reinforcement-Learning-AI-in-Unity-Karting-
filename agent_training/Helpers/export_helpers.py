import torch as th #type: ignore

class WrapperNet(th.nn.Module):
    def __init__(self, net, continuous_output_sizes):
        super(WrapperNet, self).__init__()
        self.net = net
        version_number = th.Tensor([3])
        self.version_number = th.nn.Parameter(version_number, requires_grad=False)
        memory_size = th.Tensor([0])
        self.memory_size = th.nn.Parameter(memory_size, requires_grad=False)
        output_shape = th.Tensor([continuous_output_sizes])
        self.continuous_shape = th.nn.Parameter(output_shape, requires_grad=False)

    def forward(self, obs: th.tensor):
        net_result = self.net(obs)
        return net_result, self.continuous_shape, self.version_number, self.memory_size


def export_to_onnx(net, opset_version=11, file="ddpg_agent.onnx"):
    dummy_input = th.randn(1, 15).to(th.device("cpu"))  # Adjust input size accordingly
    wrapped_model = WrapperNet(net, [3])  # Adjust output size accordingly
    th.onnx.export(
        wrapped_model,
        dummy_input,
        file,
        opset_version=opset_version,
        input_names=["obs_0"],
        output_names=["continuous_actions", "continuous_action_output_shape", "version_number", "memory_size"],
        dynamic_axes={
            "obs_0": {0: "batch"},
            "continuous_actions": {0: "batch"},
            "continuous_action_output_shape": {0: "batch"},
        },
    )

def save_checkpoint(agent, filename='ddpg_agent.pth'):
    checkpoint = {
        'actor_state_dict': agent.actor_local.state_dict(),
        'critic_state_dict': agent.critic_local.state_dict(),
        'actor_optimizer_state_dict': agent.actor_optimizer.state_dict(),
        'critic_optimizer_state_dict': agent.critic_optimizer.state_dict()
    }
    th.save(checkpoint, filename)


def save_checkpoint(agent, filename='ddpg_agent.pth'):
    checkpoint = {
        'actor_state_dict': agent.actor_local.state_dict(),
        'critic_state_dict': agent.critic_local.state_dict(),
        'actor_optimizer_state_dict': agent.actor_optimizer.state_dict(),
        'critic_optimizer_state_dict': agent.critic_optimizer.state_dict()
    }
    th.save(checkpoint, filename)
