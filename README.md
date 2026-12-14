# 2048 with Reinforcement Learning

A Dueling Double DQN (D3QN) agent that learns to play 2048, built in PyTorch with a custom game environment in NumPy. This was my high school final project.

## Results

Evaluation over 500 games, compared with a random agent:

| Metric | D3QN agent | Random agent |
| --- | --- | --- |
| Reached 1024 or higher | 65.4% | 0% |
| Reached 2048 | 13.2% | 0% |
| Average moves per game | 713 | 119 |
| Average max tile | 957 | 108 |

## Approach

- **State:** the 4x4 board stored as log2 values and one-hot encoded into 16 channels.
- **Network:** parallel convolutions (2x2 for merges, 1x4 and 4x1 for rows and columns), plus global board features, with separate value and advantage heads.
- **Training:** Double DQN targets, prioritized experience replay, invalid-move masking, soft target updates, multi-step returns and board-symmetry augmentation.
- **Reward:** merge score, empty cells, monotonicity, smoothness, progress toward larger tiles and a corner bonus.

## Files

| File | Contents |
| --- | --- |
| `2048 (1.1),12.2.26.ipynb` | Environment, model, training and evaluation (written for Google Colab) |
| `D3QN.py` | The network |
| `replay_buffer.py` | Prioritized replay buffer |
| `Env.py` | Game environment and GUI |
| `main.py` | Loads a checkpoint and opens the GUI |
| `2048_checkpoint2.pth` | Saved checkpoint |
| `2048 with reinforcement learning.docx` | Project report (Hebrew) |

## Running the GUI

```
pip install torch numpy customtkinter
python main.py
```

Before running, set `checkpoint_path` in `main.py` to the location of your checkpoint file. It currently points to a path on my computer.

## Known issues

The results above were produced with the following issues in the training code:

1. **Rotation augmentation:** `np.rot90` rotates counterclockwise, while `rotate_action` maps actions clockwise, so the 90 and 270 degree copies are stored with the wrong action.
2. **Multi-step return:** the next state, done flag and valid-move mask are taken from the first step in the window instead of the last, and the final moves of each game are not stored.

Fixing these and retraining is the next step.
