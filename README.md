# Arena Survivor - Cyberpunk Q-Learning Combat Arena

## Overview
Arena Survivor is a cyberpunk-themed 2D arena survival game where a **tabular Q-learning** agent learns to survive, fight enemies, and collect health packs on an 11x11 grid. The project is built with Pygame and includes real-time visualization of state, actions, rewards, and Q-values.

## Game Design

### Objective
Survive as long as possible while eliminating enemies that spawn from the edges of the arena.

### State Space (Discrete, Relative)
State is a tuple of 6 components:
- **Near wall**: 0/1
- **Nearest enemy direction**: 8 directions + none = 9
- **Nearest enemy distance**: close/medium/far/none = 4
- **Agent health**: low/medium/high = 3
- **Nearest health pack direction**: 8 directions + none = 9
- **Nearest enemy type**: none/drone/sentinel/phantom = 4

**Total states**: 2 * 9 * 4 * 3 * 9 * 4 = **7,776**

### Action Space (10 actions)
| Action ID | Action      | Description                |
|-----------|-------------|----------------------------|
| 0-7       | MOVE_N/NE/E/SE/S/SW/W/NW | Move in 8 directions |
| 8         | STAY        | Stay in current position   |
| 9         | ATTACK      | Attack nearest enemy       |

### Reward Function
| Event              | Reward | Rationale                         |
|--------------------|--------|-----------------------------------|
| Kill enemy         | +20.0  | Primary objective                 |
| Hit enemy          | +5.0   | Progress toward kill              |
| Pick up health     | +5.0   | Survival                          |
| Survive each step  | +0.1   | Encourages longevity              |
| Approach (HP > 50) | +0.3   | Offensive positioning when healthy|
| Flee (HP <= 30)    | +0.3   | Defensive positioning when low HP |
| Cautious flee      | +0.15  | Slight flee when 30 < HP <= 50    |
| Hit wall           | -1.0   | Penalize invalid moves            |
| Miss attack        | -0.5   | Penalize wasted attacks           |
| Take damage        | -8.0   | Avoid getting hit                 |
| Death              | -30.0  | Strong terminal penalty           |

## Q-Learning Implementation

### Update Rule
```
Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
```
If the next state is terminal:
```
Q(s, a) <- Q(s, a) + alpha * [r - Q(s, a)]
```

### Epsilon-Greedy Exploration
- With probability `eps`: choose a random action (exploration)
- With probability `1 - eps`: choose the best known action (exploitation)
- `eps` decays after each episode:
```
eps <- max(eps_min, eps * eps_decay)
```

### Hyperparameters
| Parameter       | Value   | Description                              |
|----------------|---------|------------------------------------------|
| alpha          | 0.15    | Learning rate                            |
| alpha_min      | 0.01    | Minimum learning rate                    |
| alpha_decay    | 0.9998  | Learning rate decay per episode          |
| gamma          | 0.95    | Discount factor                          |
| eps (start)    | 1.0     | Initial exploration rate                 |
| eps_min        | 0.05    | Minimum exploration rate                 |
| eps_decay      | 0.9997  | Epsilon decay per episode                |
| Episodes       | 10000   | Default training episodes                |

## Setup and Installation

### Requirements
- Python 3.8+
- Pygame 2.5+
- NumPy
- Matplotlib (for training curve plots)

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run the Game
```bash
python main.py
```

### Headless Training (for Google Colab)
```bash
# Resume from existing q_table.pkl (default behavior)
python train_headless.py 10000

# Start a fresh run from scratch
python train_headless.py 10000 --fresh
```

### Evaluate Trained Policy (Headless)
```bash
python evaluate_policy.py --episodes 200 --json eval_metrics.json
```

## Controls
| Key   | Action                          |
|-------|---------------------------------|
| T     | Start training (10000 episodes) |
| P     | Play mode (watch trained agent) |
| R     | Reset current episode           |
| S     | Save Q-table to file            |
| L     | Load Q-table from file          |
| G     | Generate training curve plots   |
| +/-   | Increase/decrease game speed    |
| ESC   | Quit                            |

## Project Structure
```
arena_survivor/
|-- main.py              # Main entry point (Pygame game loop)
|-- config.py            # All configuration, colors, hyperparameters
|-- environment.py       # Game environment (arena, entities, state/reward)
|-- agent.py             # Q-Learning agent implementation
|-- renderer.py          # Cyberpunk Pygame renderer and HUD
|-- plotter.py           # Training curve visualization
|-- train_headless.py    # Headless training script (for Colab)
|-- evaluate_policy.py   # Headless policy evaluation and random baseline
|-- requirements.txt     # Python dependencies
|-- README.md            # This file
```

## Files Generated During Training
- `q_table.pkl` - Saved Q-table (can be loaded to resume training or play)
- `training_curves.png` - Training progress plots (rewards, kills, epsilon, steps)

## License
This project was created for CDS524 Assignment 1.
