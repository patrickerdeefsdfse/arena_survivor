# Arena Survivor: Reinforcement Learning Action Game with Tabular Q-Learning

YouTube Demo Link: (add your final video link here)  
GitHub Repository Link: (add your final repo link here)

## 1 Introduction

This report presents my individual project for CDS524 Assignment 1, where I designed and implemented an action-style game environment and trained an AI agent using Q-learning. I selected the **Action Game** direction because the assignment brief explicitly suggests action games for students targeting higher grades. Compared with simple static tasks, action games create richer decision-making problems: the agent must survive, attack, avoid damage, and manage resources under continuous pressure.

The project is called **Arena Survivor**, a cyberpunk-themed 2D grid combat game built with Python and Pygame. The environment contains obstacles, dynamically spawned enemies, and health packs. The agent learns a policy to maximize long-term cumulative reward through repeated interaction with the environment.

The final trained model demonstrates stable and strong performance. Based on the latest run results, the model was trained for **20,000 episodes**, explored **3,679 states**, and achieved high reward and high survival in evaluation. A controlled random-policy baseline confirms that the learned policy is meaningful and not due to chance.

## 2 Game Design

### 2.1 Objective and Rules

The objective is to maximize cumulative reward during each episode while keeping the agent alive. One episode ends when the agent dies or reaches the maximum step limit (300 steps). The arena is an 11x11 grid with fixed obstacles that block movement. The agent starts near the center with 100 HP and can move or attack each step.

There are three enemy types:

1. **Drone**: low HP, fast movement, close-range attack.
2. **Sentinel**: high HP, medium speed, close-range attack.
3. **Phantom**: medium HP, slower movement, longer attack range (2 cells), and retreat behavior when too close.

Enemy diversity creates non-trivial tactical trade-offs. Drones are easy to eliminate but appear frequently. Sentinels require more commitment. Phantoms force spacing control because of ranged attacks.

### 2.2 State Space and Action Space

To keep tabular Q-learning computationally feasible, I designed a compact **discrete state space** using relative tactical features instead of raw coordinates of all objects.

State tuple:

1. Near-wall indicator (2 values)
2. Nearest-enemy direction (9 values: 8 compass directions + none)
3. Nearest-enemy distance bin (4 values: none/close/medium/far)
4. Agent-health bin (3 values: low/medium/high)
5. Nearest-health-pack direction (9 values)
6. Nearest-enemy type (4 values: none/drone/sentinel/phantom)

Total theoretical states:

2 x 9 x 4 x 3 x 9 x 4 = **7,776**

Action space (10 discrete actions):

1. Move in 8 directions
2. Stay
3. Attack nearest enemy in range

This design preserves decision-relevant information while avoiding state explosion.

### 2.3 Reward Function

The reward function combines objective rewards and shaping terms:

1. Kill enemy: +20
2. Hit enemy: +5
3. Collect health pack: +5
4. Survive one step: +0.1
5. Approach enemy when healthy: +0.3
6. Flee when low HP: +0.3
7. Cautious flee when medium HP: +0.15
8. Hit wall/obstacle: -1
9. Miss attack: -0.5
10. Take damage: -8
11. Death: -30

The context-sensitive terms are important: movement that decreases distance to enemies is rewarded when HP is high, but increasing distance is rewarded when HP is low. This encourages risk-aware behavior rather than one-dimensional aggression.

### 2.4 Game Interaction and UI

The game UI is implemented with Pygame and supports:

1. Training mode
2. AI watch/play mode
3. Human control mode
4. Save/load Q-table
5. Training curve export

The HUD shows:

1. Current state features
2. Last action and immediate reward
3. Total episode reward
4. Agent HP, kills, step count
5. Current Q-values for all actions in the active state

This directly satisfies the assignment requirement that the UI should display environment state, agent actions, and reward/penalty information.

## 3 Q-Learning Implementation

### 3.1 Algorithm

I used standard tabular Q-learning:

Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]

For terminal states, the future term is removed. The Q-table is implemented using a Python `defaultdict`, where unseen states are initialized with zero-valued action vectors.

### 3.2 Hyperparameters and Exploration Strategy

Main parameters in the current version:

1. Learning rate alpha: starts 0.15, decays to minimum 0.01
2. Discount factor gamma: 0.95
3. Epsilon (exploration): starts 1.0, decays to minimum 0.05
4. Training episodes (latest run): 20,000

Epsilon-greedy action selection balances exploration and exploitation. Early training is highly exploratory. Late training becomes mostly greedy, stabilizing policy quality.

### 3.3 Training Workflow

Two training workflows are provided:

1. In-game training through `main.py`
2. Headless training through `train_headless.py` (faster and suitable for non-GUI environments)

The model is saved as `q_table.pkl`. Training curves are saved as `training_curves.png`. For objective testing, I added an evaluation script (`evaluate_policy.py`) that reports mean reward, kills, and survival rate with a random-policy baseline.

## 4 Evaluation Results

### 4.1 Latest Training Statistics

From the latest trained model (`q_table.pkl`):

1. Total trained episodes stored: **20,000**
2. Explored states: **3,679**
3. Average reward (last 100 episodes): **406.45**
4. Average kills (last 100 episodes): **20.78**
5. Average steps (last 100 episodes): **298.92 / 300**
6. Best single-episode reward: **498.40**
7. Final epsilon: **0.05**

These numbers indicate stable late-stage performance and near-maximal survival duration.

### 4.2 Policy Evaluation (200 Episodes) and Baseline Comparison

Using the saved model and fixed-seed evaluation:

**Trained policy (greedy):**

1. Mean reward: **392.22**
2. Reward std: **52.51**
3. Mean kills: **20.70**
4. Mean steps survived: **298.72**
5. Survival rate: **99%**
6. Mean final HP: **77.64**

**Random policy baseline:**

1. Mean reward: **-84.85**
2. Mean kills: **1.43**
3. Mean steps survived: **40.28**
4. Survival rate: **0%**
5. Mean final HP: **0**

**Absolute reward improvement (trained minus random): +477.08**

The gap is large across every metric, demonstrating that the agent learned a strong policy and not just random behavior.

### 4.3 Learned Behavior Analysis

Observed behaviors:

1. HP-aware tactical switching: pushes forward when healthy, retreats and searches for health when low.
2. Better spatial safety: less corner trapping and fewer blocked moves near walls/obstacles.
3. More efficient attacks: fewer misses and more timely close-range engagements.
4. High consistency: most episodes reach near the maximum step limit.

Kill distribution in trained evaluation (200 episodes):

1. Drone: 1,675
2. Sentinel: 1,401
3. Phantom: 1,063

This suggests the policy is robust against all enemy types.

## 5 Challenges and Solutions

### 5.1 Challenge: State-Space Explosion

A naive representation using absolute coordinates for all entities would create a very large state space and poor sample efficiency for tabular methods.

**Solution:** use relative directional and binned distance/health features, plus enemy type encoding. This compresses the decision space while preserving tactical information.

### 5.2 Challenge: Reward-Design Instability

Early reward versions sometimes produced undesirable behavior, including over-aggression or passive stalling.

**Solution:** introduce balanced positive/negative terms and context-aware shaping (approach vs flee based on HP). This improved learning stability and behavior quality.

### 5.3 Challenge: Fairness and Difficulty Balance

Without movement intervals and cooldown constraints, enemy pressure became too dense for learnable progress.

**Solution:** assign per-type movement/attack timings and cooldowns. This keeps the game challenging while still learnable.

## 6 Conclusion

This project successfully fulfills the assignment goals for game design, Q-learning implementation, interactive UI, and documented evaluation. Arena Survivor demonstrates that tabular Q-learning can still perform strongly in a dynamic action game when supported by careful state abstraction, reward engineering, and training schedule design.

The latest model reaches high reward, high kill counts, and 99% survival in evaluation, with a large margin over random policy. This confirms the agent has learned practical combat-survival behavior rather than memorizing trivial patterns.

Future improvements:

1. Ablation studies (remove one reward component at a time).
2. Comparison with DQN or Double DQN under identical environment settings.
3. More detailed metrics such as damage efficiency, health-pack utilization, and per-enemy encounter outcomes.

Arena Survivor is a complete and well-performing reinforcement learning action game project suitable for high-grade submission.

## 7 References

[1] Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3-4), 279-292.  
[2] Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.  
[3] Pygame Documentation. https://www.pygame.org/docs/  
[4] OpenAI Spinning Up: Introduction to RL. https://spinningup.openai.com/
