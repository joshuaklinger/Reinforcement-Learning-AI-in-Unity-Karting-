import torch
import numpy as np

from LearningAlgorithms.ImitationActor import load_expert_data, train_imitation_actor

# Main function to load data, train the model, and save the trained model
def main() -> None:
    # Load expert data from pickle file
    filepath = "DataStorage/expert_data_10episodes_400steps.pkl"
    expert_data = load_expert_data(filepath)
    if len(expert_data) == 0:
        raise ValueError("Loaded expert data is empty. Please check the expert data file.")

    state_dim = 12  # State dimensions as per the data
    action_dim = 3  # Action dimensions (steering, braking, accelerating)
    max_action = [1, 1, 1]  # Max values for each action dimension

    # Train the imitation actor using the expert data
    actor = train_imitation_actor(expert_data, state_dim, action_dim, max_action, epochs=80)

    # Save the trained model to a file
    torch.save(actor.state_dict(), "DataStorage/imitation_actor.pth")

if __name__ == "__main__":
    main()
