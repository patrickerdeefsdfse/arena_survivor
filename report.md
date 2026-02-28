# Arena Survivor: A Cyberpunk Q-Learning Combat Arena

## 1. Introduction

Arena Survivor is a cyberpunk-themed 2D grid-based arena survival game where an AI agent learns to fight, survive, and make tactical decisions through Q-learning, a model-free reinforcement learning algorithm. The player (or AI agent) controls a cyber mech on an 11x11 grid arena, battling three distinct enemy types—Drones, Sentinels, and Phantoms—while collecting health packs to stay alive. The project is built with Python and Pygame, featuring a neon-styled user interface that displays real-time state information, Q-values, and reward feedback.

## 2. Game Design

### 2.1 Objective and Rules

The agent's objective is to survive for 300 steps while maximizing its score by eliminating enemies. The arena contains fixed obstacles, spawning enemies, and health packs. The agent has 100 HP and deals 35 damage per attack within a range of 2 cells. Three enemy types provide strategic diversity:

- **Drone** (orange): 30 HP, 8 damage, moves every 2 steps (fast), melee range. Easiest to kill but swarms quickly.
- **Sentinel** (red): 60 HP, 10 damage, moves every 3 steps (normal), melee range. The balanced tank enemy.
- **Phantom** (purple): 40 HP, 12 damage, moves every 4 steps (slow), but has range-2 attacks and retreats when the agent gets too close.

Enemies spawn at weighted rates (Drone 40%, Sentinel 35%, Phantom 25%) with a maximum of 3 enemies on the field simultaneously. Health packs spawn periodically and restore 30 HP.

### 2.2 State Space and Action Space

The state space uses a discretized 6-tuple representation to keep the Q-table tractable:

| Dimension | Values | Description |
|-----------|--------|-------------|
| Near Wall | 2 | Whether the agent is at the grid boundary |
| Enemy Direction | 9 | 8 compass directions + none |
| Enemy Distance | 4 | close (≤2) / medium (≤5) / far (>5) / none |
| Agent Health | 3 | low (≤30) / medium (≤65) / high (>65) |
| Health Pack Direction | 9 | 8 compass directions + none |
| Enemy Type | 4 | none / drone / sentinel / phantom |

This yields **2 × 9 × 4 × 3 × 9 × 4 = 7,776** possible states. In practice, only 3,672 states were encountered during training (47.2%), as many combinations are unreachable.

The action space consists of **10 discrete actions**: 8 directional movements (N, NE, E, SE, S, SW, W, NW), Stay, and Attack (targets the nearest enemy within range 2).

### 2.3 Reward Function

The reward function is designed with careful shaping to guide learning:

| Event | Reward | Rationale |
|-------|--------|-----------|
| Kill an enemy | +20.0 | Primary objective |
| Hit an enemy | +5.0 | Encourages aggression |
| Collect health pack | +5.0 | Sustain survivability |
| Survive each step | +0.1 | Encourages longevity |
| Approach enemy (HP > 50) | +0.3 | Offensive when healthy |
| Flee enemy (HP ≤ 30) | +0.3 | Defensive when low HP |
| Cautious flee (30 < HP ≤ 50) | +0.15 | Medium-risk behavior |
| Take damage | -8.0 | Penalizes getting hit |
| Death | -30.0 | Strong death penalty |
| Hit wall/obstacle | -1.0 | Discourages wasted moves |
| Miss attack | -0.5 | Discourages random attacks |

The approach/flee shaping rewards create context-dependent behavior: the agent learns to be aggressive when healthy and retreat to find health packs when injured.

## 3. Q-Learning Implementation

### 3.1 Algorithm

The core Q-learning update rule is:

**Q(s, a) ← Q(s, a) + α [r + γ · max_a' Q(s', a') - Q(s, a)]**

The Q-table is implemented as a Python `defaultdict` mapping state tuples to numpy arrays of size 10 (one value per action). This allows automatic expansion as new states are discovered, with no pre-allocation needed.

### 3.2 Hyperparameters

| Parameter | Value | Details |
|-----------|-------|---------|
| Learning rate (α) | 0.15 → 0.01 | Decays by 0.9998 per episode |
| Discount factor (γ) | 0.95 | Balances immediate and future rewards |
| Epsilon (ε) | 1.0 → 0.05 | Decays by 0.9997 per episode |
| Training episodes | 10,000 | Sufficient for convergence |

**Epsilon-greedy exploration**: The agent starts fully random (ε=1.0) and gradually shifts to exploitation. The decay rate of 0.9997 is calibrated so ε reaches its minimum of 0.05 at exactly episode 10,000, ensuring thorough exploration before convergence.

**Decaying learning rate**: Unlike a fixed α, the learning rate decays from 0.15 to 0.01 over training. This allows large updates early (fast learning) and small updates later (stable convergence), preventing oscillation in late training.

### 3.3 Action Selection

During training, the agent uses ε-greedy: with probability ε it takes a random action (exploration), otherwise it selects the action with the highest Q-value for the current state (exploitation). During evaluation, ε is set to 0 for pure exploitation.

## 4. Evaluation Results

### 4.1 Training Performance

After 10,000 episodes of training:

- **Average reward (last 100 episodes)**: 395.8
- **Average kills (last 100 episodes)**: 20.8
- **Best single-episode reward**: 498.4
- **Total states explored**: 3,672
- **Steps per episode**: Consistently reaches 300/300 (maximum)

The training curves show clear convergence: reward climbs steeply in the first 2,000 episodes and stabilizes around episode 5,000. The kill count follows a similar pattern, plateauing at approximately 21 kills per episode. Epsilon decays smoothly from 1.0 to 0.05, and the transition from exploration to exploitation is visible as reduced variance in later episodes.

### 4.2 Learned Behavior Analysis

The trained agent demonstrates sophisticated behavior:

1. **Health-aware aggression**: When HP is high (>65), the agent actively approaches and attacks enemies. When HP drops below 30, it prioritizes retreating toward health packs.
2. **Enemy type adaptation**: The agent tends to engage Drones first (one-hit kills for +20 reward), is more cautious against Sentinels (requires two hits), and maintains distance from Phantoms until healthy enough to close in.
3. **Spatial awareness**: The agent avoids cornering itself near walls and obstacles, keeping escape routes available.
4. **Survival mastery**: The agent consistently survives all 300 steps, ending episodes via timeout rather than death, with HP often above 80.

## 5. Challenges and Solutions

### Challenge 1: State Space Explosion

**Problem**: The initial design used absolute grid coordinates (x, y) in the state, yielding 117,612 states—too large for efficient tabular Q-learning.

**Solution**: Replaced absolute positions with relative features: `near_wall` (binary), `enemy_direction` (8 compass + none), `enemy_distance` (3 bins + none). This reduced the state space to 7,776 while preserving all strategically relevant information. The agent learned position-independent tactics that generalize across the grid.

### Challenge 2: Balancing Three Enemy Types

**Problem**: Introducing Drones, Sentinels, and Phantoms with different speeds, ranges, and HP created a much harder learning problem. The Phantom's range-2 attack and retreat AI were particularly challenging.

**Solution**: Added `enemy_type` as a state dimension so the agent can distinguish between enemies. Implemented reward shaping (approach/flee based on HP level) to guide early learning. The weighted spawn system (40/35/25) ensures the agent encounters all types frequently enough to learn appropriate responses.

### Challenge 3: Epsilon Decay Calibration

**Problem**: With the original decay rate (0.9995), epsilon reached only 0.082 after 5,000 episodes—still too exploratory, causing unstable late-training performance.

**Solution**: Recalculated the decay rate using the formula: `decay = (ε_min / ε_start)^(1/N)`. For 10,000 episodes: `0.9997 = (0.05/1.0)^(1/10000)`. This ensures ε reaches exactly 0.05 at the end of training, providing a smooth transition from exploration to exploitation.

### Challenge 4: Enemy Attack Fairness

**Problem**: Enemies initially attacked every step when adjacent, dealing damage far too quickly and making survival nearly impossible.

**Solution**: Introduced per-enemy attack cooldown timers (2 steps for Drones/Sentinels, 3 for Phantoms). This gives the agent time to react—flee or attack—between enemy strikes, creating more tactical gameplay.

## 6. Conclusion

Arena Survivor successfully demonstrates that tabular Q-learning can learn complex, multi-objective behavior in a dynamic combat environment. The agent learns to balance aggression and self-preservation, adapt to three distinct enemy types, and consistently survive the full 300-step episodes while achieving an average of 20.8 kills. The cyberpunk-themed Pygame interface provides real-time visualization of the agent's state, Q-values, actions, and rewards, making the learning process transparent and interpretable. The project showcases that even classical reinforcement learning methods, when combined with thoughtful state space design and reward shaping, can produce intelligent and entertaining game AI.
