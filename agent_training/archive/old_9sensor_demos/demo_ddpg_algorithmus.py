from mlagents_envs.environment import UnityEnvironment
from agent_training.archive.DDPG import DDPG, train_ddpg
import json
import torch

def load_config(config_path):
    with open(config_path, 'r') as file:
        config = json.load(file)
    return config

def save_model_to_onnx(model, filepath, state_dim):
    dummy_input = torch.randn(1, state_dim)
    torch.onnx.export(model, dummy_input, filepath, export_params=True, opset_version=11,
                      do_constant_folding=True, input_names=['input'], output_names=['output'])
    
    print(f"Model saved to {filepath}")
    
def main():
    config_path = "config.json"
    config = load_config(config_path)
    unity_path = config["unity_path"]
    print(unity_path)
    env = UnityEnvironment(file_name=unity_path, worker_id=1)
    env.reset()

    behavior_name = list(env.behavior_specs)[0]
    print(f"Behavior name: {behavior_name}")

    spec = env.behavior_specs[behavior_name]
    print(f"Action space: {spec.action_spec}")
    print(f"Observation space: {spec.observation_specs}")

    state_dim = 12 # a 12 dimensal observation which is stacked 4 times 
    action_dim = 3 # steering in [-1;1] braking in [0;1] accelerating [0;1] all continuous 

    # trainer = Trainer(state_dim, action_dim)
    ddpg = DDPG(state_dim,
                action_dim,
                max_action=1)

    try:
        train_ddpg(env, ddpg, num_episodes=10, max_steps=100)
        # Save the trained actor model to an ONNX file
        modelname = "ddpg_actor.onnx"
        save_model_to_onnx(ddpg.actor, "TrainedModels/"+modelname, state_dim)
    finally:
        env.close()


if __name__ == "__main__":
    main()