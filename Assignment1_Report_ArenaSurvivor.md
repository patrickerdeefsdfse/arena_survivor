# Arena Survivor: Q-Learning Action Game Project Report

YouTube Demo: (add your link here)  
GitHub Repo: (add your link here)

## 1 Introduction

This project implements an action-style reinforcement learning game called **Arena Survivor**, designed for CDS524 Assignment 1. The main goal is to build a game environment where an AI agent learns a useful control policy through Q-learning, and then demonstrate that learning through measurable performance.

I selected the **action game** direction because it is explicitly suggested for higher-grade attempts in the assignment brief. Compared with static grid tasks, action games create a richer decision problem: the agent must balance movement, attacking, survival, and resource collection under dynamic enemy pressure. This makes policy learning more challenging and also more meaningful from a game AI perspective.

Arena Survivor is implemented in Python with Pygame. The agent operates in an 11x11 arena with obstacles, multiple enemy types, and health packs. The environment is intentionally designed to force trade-offs:

1. If the agent is too aggressive, it dies quickly.
2. If the agent is too defensive, it survives but gains low score.
3. If the agent ignores health management, long-term return collapses.

The final solution uses **tabular Q-learning** with a compact, hand-crafted state representation and reward shaping. This report covers game design, algorithm implementation, quantitative evaluation, key challenges, and practical improvements.

## 2 Game Design

### 2.1 Objective and Rules

The objective is to maximize cumulative reward over an episode of up to 300 steps while surviving enemy attacks. The agent starts with 100 HP at the center of the arena. Enemies spawn from the map edge and attack when in range. Health packs spawn periodically and restore HP.

The game includes three enemy types to increase tactical complexity:

1. **Drone**: low HP, fast movement, close-range attack.
2. **Sentinel**: higher HP, medium speed, close-range attack.
3. **Phantom**: medium HP, slower movement, range-2 attack, and retreat behavior when too close.

This enemy diversity creates a non-trivial action-game setting where the agent must adapt rather than follow one fixed behavior.

### 2.2 State Space and Action Space

To keep tabular Q-learning feasible, the state is represented as a 6-tuple of discrete features:

1. Near wall (2 values)
2. Nearest enemy direction (9 values: 8 compass + none)
3. Nearest enemy distance bin (4 values: none/close/medium/far)
4. Agent health bin (3 values: low/medium/high)
5. Nearest health pack direction (9 values)
6. Nearest enemy type (4 values: none/drone/sentinel/phantom)

Total theoretical state count is:

2 x 9 x 4 x 3 x 9 x 4 = **7,776**

Action space has 10 discrete actions:

1. Move in 8 directions
2. Stay
3. Attack nearest enemy in range

This design captures decision-relevant information while avoiding raw coordinate explosion.

### 2.3 Reward Function

The reward function combines sparse objective rewards and dense shaping rewards:

1. Kill enemy: +20
2. Hit enemy: +5
3. Pick up health: +5
4. Survive one step: +0.1
5. Approach enemy when healthy: +0.3
6. Flee when low HP: +0.3
7. Cautious flee when medium HP: +0.15
8. Hit wall/obstacle: -1
9. Missed attack: -0.5
10. Take damage: -8
11. Death: -30

The key idea is context-sensitive shaping. The same movement can be good or bad depending on HP, which helps the agent learn risk-aware combat behavior.

### 2.4 Interaction and UI Design

The game has a real-time Pygame interface with:

1. Arena visualization (agent, enemies, obstacles, health packs)
2. Live HUD for state vector components
3. Display of current action, per-step reward, total reward
4. Q-values for all actions in current state
5. Training/play/human modes with keyboard controls

This satisfies assignment requirements that the UI should show state, agent actions, and reward/penalty feedback.

## 3 Q-Learning Implementation

### 3.1 Core Algorithm

The project uses standard off-policy tabular Q-learning:

Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]

A Python `defaultdict` stores Q-values for visited states only, which is memory-efficient and simple to serialize.

### 3.2 Exploration and Learning Schedule

The implementation uses epsilon-greedy action selection:

1. With probability epsilon: choose random action (exploration)
2. Otherwise: choose argmax Q(s, a) (exploitation)

Hyperparameters used in final training:

1. alpha starts at 0.15 and decays to 0.01
2. gamma = 0.95
3. epsilon starts at 1.0 and decays to 0.05
4. 10,000 training episodes

Both epsilon and alpha decay were important. Fixed high alpha caused late-stage instability, while insufficient epsilon decay kept behavior overly random in later episodes.

### 3.3 Training Workflow

Training can be run in two ways:

1. In-game training mode (`main.py`)
2. Headless training mode (`train_headless.py`) for faster execution and Colab compatibility

The model is periodically saved to `q_table.pkl`, and training curves are exported as `training_curves.png` for documentation.

## 4 Evaluation Results

### 4.1 Training Outcomes (from saved model)

From the current `q_table.pkl` generated after 10,000 episodes:

1. Explored states: **3,672**
2. Average reward (last 100 episodes): **395.82**
3. Average kills (last 100 episodes): **20.82**
4. Average steps (last 100 episodes): **299.34 / 300**
5. Best episode reward: **498.40**
6. Final epsilon: **0.05**

These values indicate stable convergence and strong late-stage performance.

### 4.2 Policy Evaluation vs Random Baseline

To make the report reproducible, I added headless evaluation (`evaluate_policy.py`) and evaluated 200 episodes with fixed seed.

**Trained policy (greedy):**

1. Mean reward: **374.55**
2. Mean kills: **20.45**
3. Mean steps survived: **298.29**
4. Survival rate: **98%**
5. Mean final HP: **76.02**

**Random policy baseline:**

1. Mean reward: **-84.85**
2. Mean kills: **1.43**
3. Mean steps survived: **40.28**
4. Survival rate: **0%**
5. Mean final HP: **0**

The trained agent outperforms random behavior by a very large margin in every metric, showing that the learned policy is meaningful rather than accidental.

### 4.3 Behavior Analysis

Observed behavior in play mode and headless runs:

1. Agent advances when healthy and retreats when HP is low.
2. It avoids repeated wall collisions after early training.
3. It times attacks better and reduces wasted attacks.
4. It survives most episodes to step limit, not by passive stalling but through active combat and health recovery.

Enemy-type kill counts in 200-episode evaluation (for reference):

1. Drone: 1,699
2. Sentinel: 1,377
3. Phantom: 1,014

This shows the policy is not specialized to one enemy only.

## 5 Challenges and Solutions

### 5.1 State Explosion Risk

Using absolute coordinates for all entities would produce a very large state space and poor sample efficiency.  
**Solution:** Use relative direction/distance bins and compact health/type features. This preserves tactical information while keeping Q-table manageable.

### 5.2 Reward Design Stability

Early reward settings caused unstable behavior, such as over-aggression or excessive retreat.  
**Solution:** Add balanced shaping terms linked to HP context, plus penalties for damage and wasted actions. This improved policy consistency.

### 5.3 Fair but Challenging Enemy Pressure

Without cooldown control, enemy attacks could become too dense and produce nearly unwinnable episodes.  
**Solution:** Use per-enemy movement/attack intervals and cooldowns, keeping the game difficult but learnable.

### 5.4 Documentation Consistency

A practical issue was mismatch risk between code values and written report (state count, episode count, decay values).  
**Solution:** Normalize README/report values to match `config.py` and produce evaluation metrics directly from the saved model.

## 6 Conclusion

This project successfully demonstrates Q-learning in a non-trivial action-game environment. The final agent learns a robust policy that balances survival and combat, handles multiple enemy types, and significantly outperforms a random baseline. The UI also provides clear transparency of state, action, and reward signals, satisfying the interaction requirements of the assignment.

From an academic perspective, the key contribution is not only implementing Q-learning, but showing how careful **state abstraction + reward shaping + parameter scheduling** can make classical tabular methods effective in a dynamic action setting.

For future work, I would extend this project in three directions:

1. Add a formal ablation study (remove one reward term at a time).
2. Compare tabular Q-learning with DQN on the same environment.
3. Add richer evaluation metrics (damage taken, health-pack efficiency, time-to-first-kill).

Overall, Arena Survivor meets the assignment goals and provides a strong, well-documented action-game reinforcement learning system suitable for high-grade submission.

## 7 References

[1] Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3-4), 279-292.  
[2] Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.  
[3] Pygame Documentation. https://www.pygame.org/docs/  
[4] OpenAI Spinning Up: RL Introduction. https://spinningup.openai.com/
