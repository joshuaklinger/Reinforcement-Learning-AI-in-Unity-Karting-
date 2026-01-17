# TODO: move to agent_training folder if you want to use it 

import torch
from LearningAlgorithms.Expert import ExpertModel

# Instantiate the model
model = ExpertModel()

# Dummy input to trace the model
dummy_input = torch.zeros((1, 12))

# Export the model to ONNX
onnx_path = "TrainedModels/expert_algorithm.onnx"
torch.onnx.export(
    model, 
    dummy_input, 
    onnx_path, 
    input_names=["observation"], 
    output_names=["action"],
    opset_version=11
)
print(f"Model has been converted to {onnx_path}")