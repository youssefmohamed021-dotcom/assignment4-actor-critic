# Actor-critic methods in classic control

**CMPS458 · Assignment 4**

Youssef Sherif Amin and Abdelrahman Mahmoud

[Read the five-page report](Assignment4_Report.pdf) · [View the charts](charts/) · [Watch the agents](videos/) · [Browse the test records](results/) · [Open W&B](https://forge.coreweave.com/wandb/deslayer624-cufe-2026/assignment4-actor-critic)

PPO and A2C reached the CartPole limit on all 100 primary tests. Discrete SAC reached it on 23. All three policies reached the Acrobot and MountainCar goals on every test. On MountainCar, PPO reached the flag in the fewest steps among the new agents. A2C produced the smallest variation in completion time.

## Test duration

Each cell shows the mean ± population SD in environment steps across the same 100 test starts. CartPole rewards longer episodes. Acrobot and MountainCar reward faster completion. The DDQN column uses the [tuned models from Assignment 3](https://github.com/youssefmohamed021-dotcom/assignment3-dqn-ddqn/blob/3d78569/Assignment3_Report.md).

| Task | PPO | Discrete SAC | A2C | A3 DDQN |
|---|---:|---:|---:|---:|
| CartPole-v1 | 500.00 ± 0.00 | 199.54 ± 165.36 | 500.00 ± 0.00 | 500.00 ± 0.00 |
| Acrobot-v1 | 83.52 ± 14.16 | 115.14 ± 42.22 | 83.23 ± 9.56 | 75.67 ± 12.02 |
| MountainCar-v0 | 110.38 ± 12.04 | 120.79 ± 26.42 | 118.82 ± 3.51 | 100.57 ± 5.99 |

**Initialization matters.** The initial greedy CartPole actor at seed 42 already achieved 500. With seed 7 the starting mean was 9.71 and PPO improved it to 500. At seed 123 PPO reached just 76.35. [All four seeds](results/seed_check.json) are reported separately to distinguish repeatability across training runs from stability across test starts.

## Experiment charts and videos

The live W&B project is private. The links below work without W&B access. Each chart combines validation histories, individual test durations and a heat map of the nine screening trials. [Native W&B panel definitions and chart tables](charts/wandb/) accompany the portable PNGs. Each run's **cloud.json** contains its W&B URL and verified history. The videos use a separate start at seed 2026. They include early failures such as the 104-step SAC CartPole episode.

| Task | W&B data and plots | PPO video | SAC video | A2C video |
|---|---|---|---|---|
| CartPole | [Chart](charts/cartpole.png) · [Data](results/cartpole/) | [MP4](videos/cartpole-ppo.mp4) | [MP4](videos/cartpole-sac.mp4) | [MP4](videos/cartpole-a2c.mp4) |
| Acrobot | [Chart](charts/acrobot.png) · [Data](results/acrobot/) | [MP4](videos/acrobot-ppo.mp4) | [MP4](videos/acrobot-sac.mp4) | [MP4](videos/acrobot-a2c.mp4) |
| MountainCar | [Chart](charts/mountaincar.png) · [Data](results/mountaincar/) | [MP4](videos/mountaincar-ppo.mp4) | [MP4](videos/mountaincar-sac.mp4) | [MP4](videos/mountaincar-a2c.mp4) |

In the [Acrobot SAC video](videos/acrobot-sac.mp4), the tip crosses the line on the last step. [View the final frame at step 89](videos/acrobot-sac-step-89.png). The recording includes the reset and all 89 actions at 15 frames per second.

![MountainCar validation, duration and hyperparameter charts](charts/mountaincar.png)

## Reproduce the results

The code was tested with Python 3.13.7, PyTorch on CPU and Gymnasium on Windows. Run these commands from the repository root in PowerShell. The tests are offline and require no W&B credentials.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v test_agents
.\.venv\Scripts\python.exe charts.py
~~~

The tests cover advantage calculation, time-limit handling, replay wraparound, entropy-adjusted values and parameter updates. They also re-evaluate both finalists per model, replay all 900 selected-policy test episodes and compare every decoded video frame with a new Gymnasium replay. Exact replay can depend on numerical libraries and CPU architecture.

Use a separate destination for fresh training. The first command below runs all tasks and algorithms. The second records nine new videos after training. To run one pair, append **--env acrobot --algo sac** to the first command and **--available** to the second. Valid environment keys are **cartpole**, **acrobot** and **mountaincar**. Algorithm keys are **ppo**, **sac** and **a2c**.

~~~powershell
.\.venv\Scripts\python.exe experiment.py --out rerun
.\.venv\Scripts\python.exe record.py --results rerun --out rerun-videos
~~~

The training script resumes completed trials in the chosen directory. Choose an unused directory when changing the experiment. [seed_check.py](seed_check.py) independently repeats the CartPole initialization check using the selected settings in the supplied results. It writes the diagnostic to **results/seed_check.json**.

## Design and selection

- [agents.py](agents.py) implements categorical PPO, discrete Soft Actor-Critic and the bonus Advantage Actor-Critic. Each policy maps the observation to logits over the available actions. PPO clips the probability ratio and reuses a rollout for four epochs. A2C updates once per rollout. SAC reuses transitions from replay and averages the entropy-adjusted targets over all actions with two critics.
- [experiment.py](experiment.py) runs 16 Gymnasium environments per trial. For each task and model, all nine combinations of γ ∈ {0.5, 0.7, 0.9} and learning rate ∈ {0.001, 0.0001, 0.00001} receive 8,192 transitions. The screen winner and a fixed comparator (0.99, 0.001) each start again for 65,536 transitions. The primary study comprises 81 screens and 18 longer fits.
- Training uses seed 42. Validation uses eight starts (20,000–20,007) every 8,192 transitions. Higher mean raw return wins, followed by lower duration SD, then the earliest entry. **candidate-0** contains the grid winner's refit and **candidate-1** contains the comparator. Each folder holds the best actor weights and all validation checks. **test.json** identifies the chosen candidate and lists each held-out episode (10,000–10,099).
- Training uses fixed observation scales within each task. CartPole uses its original reward. The swing-up tasks use 0.05 times the environment reward plus the change in a state score and a goal bonus of 5. Acrobot's score is twice the tip height. MountainCar's score is 30,000 × (v²/2 + 0.0025 × sin(3x)/3). These dense signals can change the objective. Evaluation always uses unmodified Gymnasium dynamics, rewards, time limits and greedy actions.
- CartPole success means lasting 500 steps. Acrobot and MountainCar success requires goal termination. A successful Acrobot episode earns zero on its last step, giving a return of 1 minus duration. MountainCar earns −1 on every step.
- The full-fit and search times in the report measure setup and training, excluding validation and recording. Three environment jobs ran concurrently. Assignment 3 used different budgets and objectives. The [matched DDQN durations](ddqn_durations.json) provide a policy comparison, with limited evidence about algorithm effects in isolation.

## W&B logging

[track.py](track.py) uploads measured results after training. It creates one run per task and algorithm, with the nine-trial table, both validation trajectories, losses for the selected configuration, per-episode metrics, summary and two native W&B plots. The W&B run duration measures upload time. Use **final/fit_seconds** and **final/search_seconds** for actual training costs.

If you want to publish your own fresh results, sign into W&B and use your own entity and project. This step is optional. The supplied charts rebuild offline from the saved W&B exports.

~~~powershell
.\.venv\Scripts\wandb.exe login
.\.venv\Scripts\python.exe track.py --results rerun --entity YOUR_ENTITY --project YOUR_PROJECT
~~~

Use **--verify** with the same arguments to check existing histories without uploading. [charts.py](charts.py) compares the supplied W&B tables to the downloaded histories before drawing. Its **--export-native** option refreshes the native exports when the corresponding original local W&B logs are present.
