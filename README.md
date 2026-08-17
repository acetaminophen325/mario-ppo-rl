# Mario PPO-RL

Deep reinforcement learning agents that learn to play Super Mario Bros from raw pixels, using PPO with a CNN policy and a CNN-LSTM (recurrent) variant.

![A trained CNN agent clearing World 1-1](assets/mario_cnn_0309_1754_final_world1-1.gif)

## Overview

This project trains agents to play Super Mario Bros directly from pixel input with Proximal Policy Optimization (PPO). Agents learn from stacked grayscale frames using a CNN policy, and a CNN-LSTM variant (RecurrentPPO) adds temporal memory across frames.

It is my rebuild of my portion of a team project for UC Irvine CS 175, published with the repo owner's permission, plus two components I wrote fresh for this repo (a custom reward-shaping wrapper and the recurrent training variant). What is mine, co-authored, and my teammates' is spelled out under [Contribution & Credits](#contribution--credits).

## Demo

The clips below are recordings of trained agents from the project.

| CNN agent, World 1-1 | CNN agent, longer run |
|---|---|
| ![](assets/mario_cnn_0309_1754_final_world1-1.gif) | ![](assets/mario_cnn_gameplay_1_min.gif) |

| Specialist (single level) | Generalist (across levels) | CNN-LSTM agent |
|---|---|---|
| ![](assets/specialist_1-1.gif) | ![](assets/generalist_1-1.gif) | ![](assets/lstm_1-1.gif) |

More clips (early/interrupted checkpoints, an MLP baseline, additional levels) are in [`assets/`](assets/).

## Approach

- **Algorithm:** PPO (Stable-Baselines3) with a `CnnPolicy`, plus a CNN-LSTM variant using `RecurrentPPO` (SB3-Contrib) with a `CnnLstmPolicy` for temporal memory.
- **Observations:** raw NES frames preprocessed to grayscale, resized to 84×84, frame-skipped (4), and stacked (last 4 frames) so the policy can perceive motion.
- **Environment:** Super Mario Bros via `gym-super-mario-bros` / `nes-py` with the `SIMPLE_MOVEMENT` action set, bridged from the legacy Gym API to Gymnasium with Shimmy, and run across 8 vectorized environments (`SubprocVecEnv`) for parallel rollouts.
- **Reward design (`src/rewards.py`, mine):** the environment's built-in reward is replaced with an explicit shaped signal computed from the `info` dict, so every term is legible: forward progress (clamped so a death's `x_pos` reset isn't a spike), score and coin gains, power-up changes (+ for a mushroom/fire flower, − for taking a hit), a small per-step time cost, a stuck penalty when there's no forward progress for a while, a death penalty, and a large bonus for clearing the level. The total is clipped to keep PPO's value targets stable, and normalized at train time with `VecNormalize`.
- **Training and diagnostics:** monitored with TensorBoard (episode reward, explained variance, entropy) to catch training stalls and local minima. Checkpoints and the `VecNormalize` statistics are saved periodically.

## Results

The metrics below come from the team project's recorded training runs (the CNN-LSTM agent):

| Win rate over training | TensorBoard curves |
|---|---|
| ![](assets/lstm_winrate.png) | ![](assets/lstm_tensorboard.png) |

Qualitatively, the agents learn to run right, clear gaps, and finish World 1-1, as the demo GIFs show. This repository is the reimplementation and extension of the code behind those runs; re-running training here reproduces comparable behavior rather than these exact recordings.

## Tech Stack

Python, PyTorch, Stable-Baselines3, SB3-Contrib, gym-super-mario-bros, nes-py, Gymnasium, Shimmy, TensorBoard.

## Repository layout

```text
├─ src/
│  ├─ rewards.py       # custom reward-shaping wrapper (mine)
│  ├─ env.py           # env factory: base env + reward + preprocessing (mine)
│  ├─ wrappers.py      # grayscale / resize / frame-stack / frame-skip (Farin's)
│  ├─ train_cnn.py     # PPO + CnnPolicy training (co-authored, adapted)
│  ├─ train_lstm.py    # RecurrentPPO + CnnLstmPolicy training (mine)
│  └─ record_gif.py    # record a GIF from a trained model (co-authored, adapted)
├─ assets/             # gameplay GIFs and result plots
├─ requirements.txt
└─ README.md
```

Models, TensorBoard logs, and freshly recorded replays are git-ignored (regenerate them by training).

## Running it

You need a working `gym-super-mario-bros` install (which bundles the ROM). Then:

```bash
pip install -r requirements.txt
```

Some dependency pins matter for this stack to run together: `gymnasium==1.0.0`, `gym-super-mario-bros==7.4.0`, `nes-py==8.2.1`, `pyglet==1.5.21`, and `numpy<2.0.0` (already set in `requirements.txt`).

Train the CNN agent, or the CNN-LSTM variant:

```bash
python -m src.train_cnn
python -m src.train_lstm
```

Watch TensorBoard while training:

```bash
tensorboard --logdir logs/
```

Record a GIF from a saved model:

```bash
python -m src.record_gif models/mario_cnn_XXXX_final --algo cnn --level 1-1
python -m src.record_gif models/mario_lstm_XXXX_final --algo lstm --level 1-1
```

## Contribution & Credits

This repository isolates and rebuilds my portion of a team RL project (UC Irvine CS 175), published with the repo owner's permission, and adds two components I wrote for this repo.

**Mine:**
- The reward-shaping wrapper (`src/rewards.py`) — written for this repo.
- The CNN-LSTM RecurrentPPO training variant (`src/train_lstm.py`) — written for this repo.
- The shared environment factory (`src/env.py`).

**Co-authored (adapted from the team project):**
- The CNN PPO training pipeline (`src/train_cnn.py`), which I co-authored with Farin Soriano; roughly half the lines are mine.
- The GIF recorder (`src/record_gif.py`), adapted from Farin's original.

**My teammates' work, included with credit (not mine):**
- The observation preprocessing wrappers (`src/wrappers.py`) — Farin Soriano.
- The team project's own recurrent (LSTM) experiments, and many of the trained models and demo GIFs, were the work of the team (Farin Soriano and christianlasam). The recurrent code in this repo is my own separate implementation, not the team's.

Original team repository: [Niraaf/super-mario-rl](https://github.com/Niraaf/super-mario-rl). Full credit to the team for the collaborative project.
