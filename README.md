# RL Water Tank Control (DDPG)

Reinforcement learning controller for a water tank, built in MATLAB/Simulink
with the Reinforcement Learning Toolbox.

## Files
- `water_tank_system_RL.slx`: Simulink model (plant + RL Agent block)
- `env_water.m`: environment, DDPG agent and training script
- `localResetFcn.m`: randomizes reference level and initial height per episode
- `plot_results.m`: plots the agent's action and tank height after simulation
- `fully_trained_WaterTank_DDPG.mat`: trained agent

## Usage
1. Open `water_tank_system_RL.slx` once so MATLAB can find it.
2. Run `env_water.m` to train (Ts = 1 s, 200 steps per episode).
3. Load the saved agent and run `sim(env, agent)`, then `plot_results.m`.

## Setup
- Observations (3): integrated error, error, tank height
- Action (1): inflow rate
- Reference and initial height: random, mean 10, std 3, within (0, 20)
- The script assumes the agent block is named `RL Agent` and the plant integrator is `H`. Rename them in the script if yours differ.

## Requirements
MATLAB, Simulink, Reinforcement Learning Toolbox.
