"""
Arena Survivor - Q-Learning Agent
Implements tabular Q-learning with epsilon-greedy exploration.
"""

import random
import pickle
import os
from collections import defaultdict
from config import *


class QLearningAgent:
    """
    Tabular Q-Learning agent.
    
    Uses a dictionary-based Q-table: Q[state][action] -> value
    
    Hyperparameters:
        - alpha (learning rate): How much new info overrides old. Higher = learn faster but less stable.
        - gamma (discount factor): How much future rewards matter. Higher = more foresight.
        - epsilon: Probability of random action (exploration). Decays over time.
    """

    def __init__(self, num_actions=NUM_ACTIONS, alpha=LEARNING_RATE,
                 gamma=DISCOUNT_FACTOR, epsilon=EPSILON_START,
                 epsilon_min=EPSILON_MIN, epsilon_decay=EPSILON_DECAY,
                 alpha_min=LEARNING_RATE_MIN, alpha_decay=LEARNING_RATE_DECAY):
        self.num_actions = num_actions
        self.alpha = alpha
        self.alpha_min = alpha_min
        self.alpha_decay = alpha_decay
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: defaultdict so unseen states auto-initialize to 0
        self.q_table = defaultdict(lambda: [0.0] * self.num_actions)

        # Statistics
        self.training_rewards = []
        self.training_steps = []
        self.training_kills = []
        self.training_epsilons = []

    def choose_action(self, state, training=True):
        """
        Epsilon-greedy action selection.
        
        During training: with probability epsilon, pick a random action (explore).
                         otherwise, pick the best known action (exploit).
        During evaluation: always pick the best action (greedy).
        """
        if training and random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        else:
            q_values = self.q_table[state]
            max_q = max(q_values)
            # Break ties randomly
            best_actions = [a for a, q in enumerate(q_values) if q == max_q]
            return random.choice(best_actions)

    def update(self, state, action, reward, next_state, done):
        """
        Q-learning update rule:
        Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
        
        If done (terminal state), there's no future reward:
        Q(s, a) <- Q(s, a) + alpha * [r - Q(s, a)]
        """
        current_q = self.q_table[state][action]

        if done:
            target = reward
        else:
            max_next_q = max(self.q_table[next_state])
            target = reward + self.gamma * max_next_q

        # Update Q-value
        self.q_table[state][action] = current_q + self.alpha * (target - current_q)

    def decay_epsilon(self):
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def decay_alpha(self):
        """Decay learning rate after each episode for stable convergence."""
        self.alpha = max(self.alpha_min, self.alpha * self.alpha_decay)

    def save(self, filepath="q_table.pkl"):
        """Save Q-table and stats to file."""
        data = {
            'q_table': dict(self.q_table),
            'epsilon': self.epsilon,
            'alpha': self.alpha,
            'training_rewards': self.training_rewards,
            'training_steps': self.training_steps,
            'training_kills': self.training_kills,
            'training_epsilons': self.training_epsilons,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"[SAVE] Q-table saved to {filepath} ({len(self.q_table)} states)")

    def load(self, filepath="q_table.pkl"):
        """Load Q-table and stats from file."""
        if not os.path.exists(filepath):
            print(f"[LOAD] No saved Q-table found at {filepath}")
            return False
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.q_table = defaultdict(lambda: [0.0] * self.num_actions, data['q_table'])
        self.epsilon = data.get('epsilon', EPSILON_MIN)
        self.alpha = data.get('alpha', LEARNING_RATE_MIN)
        self.training_rewards = data.get('training_rewards', [])
        self.training_steps = data.get('training_steps', [])
        self.training_kills = data.get('training_kills', [])
        self.training_epsilons = data.get('training_epsilons', [])
        print(f"[LOAD] Q-table loaded from {filepath} ({len(self.q_table)} states)")
        return True

    def get_q_values(self, state):
        """Get Q-values for a state (for display)."""
        return list(self.q_table[state])

    def get_stats_summary(self):
        """Return summary statistics of training."""
        if not self.training_rewards:
            return "No training data yet."
        
        n = len(self.training_rewards)
        last_100 = self.training_rewards[-100:]
        last_100_kills = self.training_kills[-100:]
        
        return {
            'total_episodes': n,
            'total_states': len(self.q_table),
            'avg_reward_last_100': sum(last_100) / len(last_100),
            'max_reward': max(self.training_rewards),
            'avg_kills_last_100': sum(last_100_kills) / len(last_100_kills),
            'current_epsilon': self.epsilon,
        }
