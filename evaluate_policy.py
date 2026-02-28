"""
Arena Survivor - Headless Policy Evaluation
===========================================
Evaluate a trained Q-learning agent in headless mode and optionally compare
against a random policy baseline.

Usage:
    python evaluate_policy.py
    python evaluate_policy.py --episodes 300 --seed 7 --json eval_metrics.json
"""

import argparse
import json
import random
import statistics as stats
from collections import Counter

from agent import QLearningAgent
from config import NUM_ACTIONS
from environment import ArenaEnvironment


def _summarize(values):
    """Return basic summary stats for a list."""
    if not values:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "mean": float(stats.mean(values)),
        "std": float(stats.pstdev(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _evaluate(num_episodes, policy_fn, seed):
    """
    Evaluate a policy function that maps state -> action.
    Returns aggregate metrics and kill distribution by enemy type.
    """
    random.seed(seed)
    env = ArenaEnvironment()

    rewards = []
    kills = []
    steps = []
    survived = []
    final_hp = []
    kill_types = Counter()

    for _ in range(num_episodes):
        state = env.reset()
        done = False

        while not done:
            enemy_before = {id(e): e.enemy_type for e in env.enemies if e.alive}

            action = policy_fn(state)
            state, _, done, _ = env.step(action)

            enemy_after = {id(e): e.enemy_type for e in env.enemies if e.alive}
            dead_ids = set(enemy_before.keys()) - set(enemy_after.keys())
            for dead_id in dead_ids:
                kill_types[enemy_before[dead_id]] += 1

        rewards.append(env.agent.total_reward)
        kills.append(env.agent.kills)
        steps.append(env.step_count)
        survived.append(1 if env.agent.alive else 0)
        final_hp.append(env.agent.hp)

    return {
        "episodes": num_episodes,
        "reward": _summarize(rewards),
        "kills": _summarize(kills),
        "steps": _summarize(steps),
        "survival_rate": float(stats.mean(survived)) if survived else 0.0,
        "final_hp": _summarize(final_hp),
        "kill_distribution": dict(kill_types),
        "total_kills": int(sum(kill_types.values())),
    }


def _print_summary(title, result):
    """Pretty-print evaluation metrics."""
    print(f"\n=== {title} ===")
    print(f"Episodes: {result['episodes']}")
    print(
        "Reward: mean={:.2f}, std={:.2f}, min={:.2f}, max={:.2f}".format(
            result["reward"]["mean"],
            result["reward"]["std"],
            result["reward"]["min"],
            result["reward"]["max"],
        )
    )
    print(
        "Kills:  mean={:.2f}, std={:.2f}, min={:.2f}, max={:.2f}".format(
            result["kills"]["mean"],
            result["kills"]["std"],
            result["kills"]["min"],
            result["kills"]["max"],
        )
    )
    print(
        "Steps:  mean={:.2f}, std={:.2f}, min={:.2f}, max={:.2f}".format(
            result["steps"]["mean"],
            result["steps"]["std"],
            result["steps"]["min"],
            result["steps"]["max"],
        )
    )
    print(f"Survival rate: {result['survival_rate'] * 100:.1f}%")
    print(f"Final HP mean: {result['final_hp']['mean']:.2f}")
    print(f"Kill distribution: {result['kill_distribution']}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Arena Survivor policies.")
    parser.add_argument("--model", default="q_table.pkl", help="Path to saved Q-table model.")
    parser.add_argument("--episodes", type=int, default=200, help="Evaluation episodes.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for evaluation.")
    parser.add_argument(
        "--no-random-baseline",
        action="store_true",
        help="Disable random policy baseline evaluation.",
    )
    parser.add_argument(
        "--json",
        default="",
        help="Optional output path for metrics JSON.",
    )
    args = parser.parse_args()

    agent = QLearningAgent()
    if not agent.load(args.model):
        raise SystemExit(f"[ERROR] Model not found: {args.model}")
    agent.epsilon = 0.0

    trained_result = _evaluate(
        num_episodes=args.episodes,
        policy_fn=lambda s: agent.choose_action(s, training=False),
        seed=args.seed,
    )
    _print_summary("Trained Q-Learning Policy", trained_result)

    random_result = None
    if not args.no_random_baseline:
        random_result = _evaluate(
            num_episodes=args.episodes,
            policy_fn=lambda _: random.randint(0, NUM_ACTIONS - 1),
            seed=args.seed,
        )
        _print_summary("Random Policy Baseline", random_result)

        trained_mean = trained_result["reward"]["mean"]
        random_mean = random_result["reward"]["mean"]
        delta = trained_mean - random_mean
        print("\nReward improvement (trained - random): {:.2f}".format(delta))
        if random_mean > 0:
            ratio = trained_mean / random_mean
            print("Relative reward ratio (trained/random): {:.2f}x".format(ratio))

    if args.json:
        output = {
            "trained_policy": trained_result,
            "random_baseline": random_result,
            "config": {
                "model": args.model,
                "episodes": args.episodes,
                "seed": args.seed,
            },
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        print(f"\n[OK] Metrics written to {args.json}")


if __name__ == "__main__":
    main()
