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

These numbers come from the evaluation saved in the training notebook. The weights included here (the episode 22,000 checkpoint) reached 1024 or higher in 68% of 500 games and 2048 in 6%.

## Approach

- **State:** the 4x4 board stored as log2 values and one-hot encoded into 16 channels.
- **Network:** parallel convolutions (2x2 for merges, 1x4 and 4x1 for rows and columns), plus global board features, with separate value and advantage heads.
- **Training:** Double DQN targets, prioritized experience replay, invalid-move masking, soft target updates, multi-step returns and board-symmetry augmentation.
- **Reward:** merge score, empty cells, monotonicity, smoothness, progress toward larger tiles and a corner bonus.

## Files

| File | Contents |
| --- | --- |
| `2048_training.ipynb` | Environment, model, training and evaluation (written for Google Colab) |
| `D3QN.py` | The network |
| `replay_buffer.py` | Prioritized replay buffer |
| `Env.py` | Game environment and GUI |
| `main.py` | Loads the trained weights and opens the GUI |
| `2048_d3qn_weights.pt` | Trained network weights (episode 22,000) |
| `project_report_hebrew.docx` | Project report (Hebrew) |

## Running the GUI

```
pip install -r requirements.txt
python main.py
```

Click **Enable AI Autoplay** to watch the agent play, or use the arrow keys to play yourself.
