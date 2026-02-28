# Arena Survivor: A Cyberpunk Combat Game Based on Tabular Q-Learning

## 1 Introduction

Reinforcement learning (RL) is a branch of machine learning in which an agent learns to make decisions by interacting with an environment and receiving rewards or penalties [1]. Among the foundational RL algorithms, Q-learning, first proposed by Watkins [2], provides a model-free approach that enables an agent to learn optimal action-selection policies by iteratively updating a value function. While recent advances in deep reinforcement learning (DRL) have achieved remarkable success in complex game environments such as Atari [3], tabular Q-learning remains a powerful and interpretable method when the state space can be effectively discretized [1].

This project applies tabular Q-learning to design and implement a cyberpunk-themed 2D arena survival game called Arena Survivor. In this game, an AI-controlled agent must survive in an 11×11 grid arena by fighting diverse enemy types, evading attacks, and collecting health packs. The agent learns its combat and survival strategy entirely through reinforcement learning without any hand-crafted behavioral rules. The project is built using Python as the primary language, Pygame [4] for real-time game rendering and event handling, and Matplotlib for training curve visualization.

## 2 Game Design

### 2.1 Rules of the Game

The AI agent is placed at the center of an 11×11 grid arena containing 12 fixed obstacles. The objective is to survive as long as possible while eliminating enemies that periodically spawn from the edges of the map. Each episode lasts a maximum of 300 steps and terminates early if the agent's HP reaches zero.

Three distinct enemy types provide varied tactical challenges. **Drones** are fast-moving units with low HP (30) and 8 damage, moving every 2 steps. **Sentinels** are balanced enemies with moderate HP (60) and 10 damage, moving every 3 steps. **Phantoms** are ranged attackers with 40 HP and 12 damage that can strike from 2 cells away; uniquely, they retreat when the agent approaches within melee range. Up to 3 enemies and 2 health packs (each restoring 30 HP) can coexist on the map at any time.

The action space consists of 10 discrete actions: 8 directional movements (N, NE, E, SE, S, SW, W, NW), staying in place, and attacking the nearest enemy within a range of 2 cells. The agent has 100 HP and deals 35 damage per attack.

### 2.2 Class Design of the Game

The project follows a modular object-oriented architecture with clear separation of concerns. The **ArenaEnvironment** class manages all game logic, including entity spawning, collision detection, state computation, and reward calculation, exposing a standard RL interface with `reset()` and `step(action)` methods. The **QLearningAgent** class implements the tabular Q-learning algorithm with epsilon-greedy exploration, maintaining a dictionary-based Q-table where unseen states auto-initialize to zero. The **Entity**, **Agent**, **Enemy**, and **HealthPack** classes form the entity hierarchy, with Enemy supporting type-specific behavior through configurable parameters for HP, damage, movement speed, attack range, and movement AI. The **CyberpunkRenderer** class handles all visual output using Pygame, and the **Plotter** module generates training curve visualizations.

### 2.3 UI Design

The game interface adopts a cyberpunk sci-fi aesthetic. The arena occupies the left portion of the screen, rendered as a dark grid with neon cyan borders and scan-line animations. The agent is depicted as a cyber mech with a glowing visor and pulsing core, while each enemy type has a distinct visual: Drones appear as arrow-shaped ships with thruster flames, Sentinels as hexagons with crosshair patterns, and Phantoms as diamonds with antennae and pulsing eyes. Health packs are rendered as rotating green crosses. The right-side HUD panel provides real-time display of agent status, the 6-component state vector, current action and reward, and Q-values for all actions in the current state. The game also supports a human play mode where users control the agent via keyboard.

## 3 Implementation of Q-Learning Algorithm

Q-learning is a value-based, off-policy RL algorithm that estimates the optimal action-value function Q*(s, a), representing the expected cumulative reward of taking action a in state s and thereafter following the optimal policy [2]. The update rule, rooted in the Bellman optimality equation [5], is:

**Q(s, a) ← Q(s, a) + α [r + γ max_a' Q(s', a') − Q(s, a)]**

where α is the learning rate, γ is the discount factor, and r is the immediate reward. For terminal states, the target simplifies to r since no future reward exists [1].

A critical design decision in this project is the state representation. Rather than using absolute grid coordinates, which would produce an unmanageably large state space, the state is encoded as a 6-component tuple of relative, discretized features: (1) whether the agent is near a wall (2 values), (2) direction to the nearest enemy (9 values: 8 compass directions + none), (3) binned distance to the nearest enemy: close/medium/far/none (4 values), (4) agent health level: low/medium/high (3 values), (5) direction to the nearest health pack (9 values), and (6) type of the nearest enemy: none/drone/sentinel/phantom (4 values). This yields 2 × 9 × 4 × 3 × 9 × 4 = **7,776** possible states, making tabular Q-learning both feasible and efficient.

The epsilon-greedy strategy [1] balances exploration and exploitation. Epsilon starts at 1.0 and decays by a factor of 0.9997 per episode, reaching the minimum of 0.05 after approximately 10,000 episodes. The learning rate α similarly decays from 0.15 to a minimum of 0.01 (decay factor 0.9998), ensuring stable convergence. The discount factor γ is set to 0.95.

The reward function incorporates multiple components following the principles of reward shaping [6]. Killing an enemy yields +20.0, hitting an enemy +5.0, and collecting a health pack +5.0. Each survival step provides +0.1 to encourage longevity. Penalties include −8.0 for taking damage, −30.0 for death, −1.0 for hitting walls, and −0.5 for missed attacks. Critically, context-dependent shaping rewards encourage adaptive behavior: approaching enemies when healthy (HP > 50) earns +0.3, while fleeing when injured (HP ≤ 30) earns +0.3, and cautious retreat at moderate health yields +0.15.

## 4 Challenges and Solutions

The primary challenge was designing a state representation compact enough for tabular Q-learning while retaining sufficient tactical information. Absolute coordinates would produce millions of states, preventing convergence within a practical number of episodes. The solution was to use relative, binned features that capture the agent's tactical situation rather than its exact position. This reduced the state space to under 8,000 states while preserving the information essential for combat decisions, a design approach supported by research on state abstraction in RL [7].

Handling three enemy types with distinct behaviors presented another difficulty. Phantoms, being ranged attackers that retreat when approached, require fundamentally different strategies from melee enemies. Including the enemy type in the state vector enabled the agent to develop type-specific responses.

Balancing the reward function required extensive iteration. Initial designs with only survival rewards produced overly passive agents that avoided all combat. Adding strong kill rewards (+20.0) and health-dependent shaping rewards successfully incentivized aggressive engagement when healthy and cautious retreat when injured, aligning with the principles discussed by Ng et al. [6].

## 5 Conclusion

Evaluation over 200 episodes demonstrates the effectiveness of the trained policy. The Q-learning agent achieved a mean reward of 392.2 (std = 52.5), an average of 20.7 kills per episode (max = 21), a **99% survival rate**, and a mean final HP of 77.6. In contrast, a random baseline policy yielded a mean reward of −84.9, only 1.4 kills, and a 0% survival rate. The trained agent outperformed the random baseline by approximately **477 points** in mean reward, representing a substantial improvement. The agent successfully learned to differentiate between enemy types, as evidenced by the kill distribution: 1,675 drones, 1,401 sentinels, and 1,063 phantoms across all evaluation episodes.

This project demonstrates that tabular Q-learning, when combined with a carefully designed discrete state representation and reward function, can produce highly competent game AI without requiring neural networks. The agent learned to aggressively engage enemies when healthy, retreat and seek health packs when injured, and adapt its tactics to different enemy types. These results align with the broader RL literature showing that classical algorithms remain effective for problems with tractable state spaces [1][7].

## 6 References

[1] Sutton, R.S. & Barto, A.G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.

[2] Watkins, C.J.C.H. & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3-4), 279–292.

[3] Mnih, V., Kavukcuoglu, K., Silver, D. et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529–533.

[4] Pygame Community. (2024). Pygame (v2.6) [Computer software]. https://www.pygame.org/

[5] Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.

[6] Ng, A.Y., Harada, D. & Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. *Proceedings of the 16th International Conference on Machine Learning (ICML)*, 278–287.

[7] Shao, K., Tang, Z., Zhu, Y., Li, N. & Zhao, D. (2019). A survey of deep reinforcement learning in video games. *arXiv preprint arXiv:1912.10944*.
