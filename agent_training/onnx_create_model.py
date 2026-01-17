import torch
from LearningAlgorithms.expert import ExpertModel
from Helpers.export_helpers import export_to_onnx

# Instantiate the model
model = ExpertModel()

# Dummy input to trace the model
obs_dim = 15
action_dim = 3

# Export the model to ONNX
onnx_path = "TrainedModels/expert_algorithm.onnx"
export_to_onnx(model,onnx_path, action_dim, obs_dim, opset_version=11,)
print(f"Model has been converted to {onnx_path}")