# Reinforcement Racers

This project is based on the Unity Karting project, designed to allow agents to be trained using reinforcement learning algorithms or similar approaches. The project is structured into three main directories:

- **Baselines**: Contains gym baselines for the karting project.
- **agent_training**: Contains the Python code for training the agents.
- **karting-challenge-main-12sensoren**: Contains the Unity Karting project.

## Table of Contents
1. [Setup and Installation](#setup-and-installation)
2. [Agent Training, Evaluation and Result Plotting](#agent-training-evaluation-and-result-plotting)
3. [Contribution](#contribution)
4. [License](#license)

## 1. Setup and Installation

### Python Environment Setup

1. **Install the required Python packages:**

    ```sh
    conda install --yes --file requirements.txt
    ```
    Provided here: [requirements.txt](requirements.txt)
    If you use an other virtual enviroment tool, to could see the specific need in the requirements.txt file.

    You may see some dependency errors because the stable-baseline-3 package is not compatible with the ml-agents package. However, with the provided requirements, all mentioned files are executable without error.

### Unity Setup

Unity is needed to test the generated `.onnx` files directly in Unity. Also, Unity is needed to see our testing and evaluation scenes and generate new builds of the project if needed. If the provided builds of the project are sufficient for your platform, you don't necessarily have to do the Unity setup.

1. **Download and install Unity 2022.3.30f1** from the [Unity archive](https://unity3d.com/get-unity/download/archive).

2. **Open the Unity project:**

    - Launch Unity Hub.
    - Click on "Open" and navigate to the `karting-challenge-main-12sensoren` directory.
    - Select the folder and open the project.

3. **Install the ml-agents (v2.3.0, Release 20) package**

    - Open Unity.
    - Go to `Window` > `Package Manager`.
    - Click on the `+` button and select `Add package from git URL...`.
    - Enter `https://github.com/Unity-Technologies/ml-agents.git#release_20` and click `Add`.


## 2. Agent Training, Evaluation und Result Plotting
The trainng and evaluation part of this project is realized in the package [agent_training](agent_training).
If you want to execute a python file you have to do it within this folder.
So if you are in the root directory of the repository change your directory.
```sh
    cd agent_training
 ```
Additional Note: The paths to the builds of the unity project are hardcoded and will only work if you are working on and Mac system. If you want to use widnows or linux instead, you wave to change the path to the coressponding build.
For windows a few builds are also added in this repo.
If you miss a specific build, you can create one in unity see [video](https://www.youtube.com/watch?v=7nxKAtxGSn8&pp=ygUSY3JlYXRlIGJ1aWxkIHVuaXR5).


### 2.1 Executables

All the files directly in the `agent_training` folder are executable.

We implemented three approaches to learn/drive the kart-agent:

- **Reinforcement Learning Approach**: MADDPG
- **Imitation Learning Approach**
- **Expert Policy Approach**: To collect data for the Imitation Learner

Additionally, we trained a baseline model using [stable-baselines3](Baselines/stable-baselines3-master):

- **Baseline Approach**: PPO

The approaches have specific prefixes:

- `expert_`: Expert Policy Approach
- `baseline_ppo_`: Baseline Approach: PPO
- `imitation_`: Imitation Learning Approach
- `maddpg_`: Reinforcement Learning Approach: MADDPG

Common suffixes are used:

- `_demo`: Demonstrates the behavior of a chosen approach by loading a previously trained model.
- `_training`: Shows the training iteration of the approach.
- `_evaluation`: Collects and logs data for plotting evaluation.

### 2.2 Supporting Packages

The following folders within the `agent_training` parent folder are used for:

- **DataStorage**: Stores pretrained models and replay buffer data.
    - To continue training from a previously saved point or to load the best model for evaluation.
- **Helpers**: Provides reusable helpers and simplifies the logic of the main executables.
- **LearningAlgorithms**: Implements the RL algorithms and expert policy.
- **Logs**: Saves the evaluation and training data in .csv format.
- **Plots**: Contains a few example plots but more are possible with the logged data.
- **ScriptProfile**: Analyzes the execution time of code parts.
- **TrainedModels**: Stores .onnx models to use in Unity.
- **UnityProjectBuilds**: Contains builds of the project scenes (for reference: `karting-challenge-main-12sensoren/Assets/Karting/Scenes`).

## 3. Contribution

### Maria
1. Main contributions:
    - Baseline: `baseline_ppo_demo.py`, `baseline_ppo_evaluate.py`, `baseline_ppo_train.py`
    - Plotting: `visualization.ipynb` , `visualization2.ipynb`
    - Logging: `logging_helpers.py`

2. Support contributions:
    - Project structure
    - Design of training logic

### Joshua
1. Main contributions:
    - MADDPG: `maddpg_demo.py`, `maddpg_train.py`, `maddpg_evaluate.py`
    - LearningAlgorithm: `ddpg_agent2.py`,`actor.py`, `critic.py`, `replaybuffer.py`

2. Support contributions:
    - Project structure
    - Design of training logic

### Nick
1. Main contributions:
    - Expert Policy: `expert_collect_data.py`, `expert_demo.py`, `expert_evaluation.py`
    - Imitation Learning: `imitation_demo.py`, `imitation_training.py`, `imitation_evaluation.py`
    - Unity: Scene design and side channels:
        - Sidechannels Unity: `karting-challenge-main-12sensoren/Assets/Karting/Scripts/AI/KartAgent.cs`
        - Sidechannels Python: `Helpers/sidechannels.py`
    - Project design and structure

2. Support contributions:
    - Data design
    - Actor and replay buffer design
