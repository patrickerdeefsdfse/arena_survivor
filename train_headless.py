"""
Arena Survivor - Headless Training Script (for Google Colab)
=============================================================
This script trains the Q-learning agent WITHOUT Pygame rendering,
making it suitable for Google Colab or any headless environment.

Usage:
    python train_headless.py [num_episodes]

Example:
    python train_headless.py 10000
    python train_headless.py 5000 --fresh --save-path run_fresh.pkl
"""

import argparse
import os
import time
import random
from config import *
from environment import ArenaEnvironment
from agent import QLearningAgent


def train(num_episodes=NUM_TRAINING_EPISODES, save_path="q_table.pkl", resume=True):
    """
    Train the Q-learning agent in headless mode.
    
    This function implements the core Q-learning training loop:
    1. For each episode, reset the environment
    2. Agent observes state, selects action (epsilon-greedy)
    3. Environment returns next state and reward
    4. Agent updates Q-table using the Q-learning update rule
    5. Epsilon decays after each episode
    """
    env = ArenaEnvironment()
    agent = QLearningAgent()
    start_episode = 0

    # Set random seed for reproducibility
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    # Load existing Q-table if available
    if resume and os.path.exists(save_path):
        agent.load(save_path)
        start_episode = len(agent.training_rewards)
        print(f"Resuming training from episode {start_episode}")
    elif not resume and os.path.exists(save_path):
        print(f"Starting fresh training (ignoring existing model at {save_path})")

    target_episode = start_episode + num_episodes
    print(f"\n{'='*60}")
    print(f"  ARENA SURVIVOR - Q-Learning Training")
    print(f"  Episodes this run: {num_episodes}")
    print(f"  Episode range: {start_episode + 1} -> {target_episode}")
    print(f"  Grid: {GRID_SIZE}x{GRID_SIZE}")
    print(f"  Actions: {NUM_ACTIONS}")
    print(f"  Hyperparameters: alpha={agent.alpha}, gamma={DISCOUNT_FACTOR}, eps={agent.epsilon:.4f}")
    print(f"  alpha decay={LEARNING_RATE_DECAY}, eps decay={EPSILON_DECAY}")
    print(f"  Random seed: {RANDOM_SEED}")
    print(f"{'='*60}\n")

    start_time = time.time()

    for episode in range(start_episode + 1, target_episode + 1):
        state = env.reset()
        done = False
        episode_reward = 0.0

        while not done:
            # 1. Choose action using epsilon-greedy policy
            action = agent.choose_action(state, training=True)

            # 2. Take action, observe next state and reward
            next_state, reward, done, info = env.step(action)

            # 3. Update Q-table
            # Q(s,a) <- Q(s,a) + alpha * [r + gamma * max Q(s',a') - Q(s,a)]
            agent.update(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward

        # 4. Decay epsilon and alpha (reduce exploration and learning rate over time)
        agent.decay_epsilon()
        agent.decay_alpha()

        # Record statistics
        agent.training_rewards.append(episode_reward)
        agent.training_steps.append(env.step_count)
        agent.training_kills.append(env.agent.kills)
        agent.training_epsilons.append(agent.epsilon)

        # Progress logging
        if (episode - start_episode) % 100 == 0:
            last_100_r = agent.training_rewards[-100:]
            last_100_k = agent.training_kills[-100:]
            last_100_s = agent.training_steps[-100:]
            avg_r = sum(last_100_r) / len(last_100_r)
            avg_k = sum(last_100_k) / len(last_100_k)
            avg_s = sum(last_100_s) / len(last_100_s)
            elapsed = time.time() - start_time
            run_eps = episode - start_episode
            eps_per_sec = run_eps / elapsed if elapsed > 0 else 0.0

            print(f"  EP {episode:>5d}/{target_episode} | "
                  f"Avg R: {avg_r:>7.1f} | Avg K: {avg_k:.1f} | "
                  f"Avg Steps: {avg_s:.0f} | "
                  f"eps: {agent.epsilon:.4f} | "
                  f"States: {len(agent.q_table):>6d} | "
                  f"{eps_per_sec:.0f} ep/s")

        # Save periodically
        if (episode - start_episode) % 1000 == 0:
            agent.save(save_path)

    # Final save
    agent.save(save_path)
    elapsed = time.time() - start_time

    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE")
    print(f"  Episodes in this run: {num_episodes}")
    print(f"  Total stored episodes: {len(agent.training_rewards)}")
    print(f"  Time: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"  Q-table states: {len(agent.q_table)}")

    stats = agent.get_stats_summary()
    if isinstance(stats, dict):
        print(f"  Avg reward (last 100): {stats['avg_reward_last_100']:.1f}")
        print(f"  Avg kills (last 100): {stats['avg_kills_last_100']:.1f}")
        print(f"  Best episode reward: {stats['max_reward']:.1f}")
    print(f"{'='*60}\n")

    # Generate training curves
    try:
        from plotter import plot_training_curves
        plot_training_curves(agent, "training_curves.png")
    except Exception as e:
        print(f"[PLOT] Could not generate plots: {e}")

    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Headless Q-learning training for Arena Survivor.")
    parser.add_argument(
        "episodes",
        nargs="?",
        type=int,
        default=NUM_TRAINING_EPISODES,
        help="Number of episodes to train in this run.",
    )
    parser.add_argument(
        "--save-path",
        default="q_table.pkl",
        help="Path to save/load Q-table.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start from scratch instead of resuming from existing model.",
    )
    args = parser.parse_args()

    train(
        num_episodes=args.episodes,
        save_path=args.save_path,
        resume=not args.fresh,
    )
