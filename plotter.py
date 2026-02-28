"""
Arena Survivor - Training Curve Plotter
Generates matplotlib plots of training progress.
"""

import os
from config import EPSILON_MIN


def plot_training_curves(agent, save_path="training_curves.png"):
    """
    Plot training curves: rewards, kills, epsilon over episodes.
    Uses matplotlib - imports here to avoid issues if not installed.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[PLOT] matplotlib not installed. Run: pip install matplotlib")
        return

    if not agent.training_rewards:
        print("[PLOT] No training data to plot.")
        return

    episodes = range(1, len(agent.training_rewards) + 1)

    # Smoothing function (moving average)
    def smooth(data, window=50):
        if len(data) < window:
            return list(range(1, len(data) + 1)), data
        smoothed = np.convolve(data, np.ones(window) / window, mode='valid')
        x_vals = range(window, window + len(smoothed))
        return x_vals, smoothed

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor('#0a0a1a')

    colors = {
        'cyan': '#00ffff',
        'magenta': '#ff00c8',
        'green': '#00ff80',
        'yellow': '#ffff00',
        'red': '#ff3030',
        'dim': '#555588',
    }

    for ax in axes.flat:
        ax.set_facecolor('#0f0f2a')
        ax.tick_params(colors='#888899')
        ax.spines['bottom'].set_color('#333366')
        ax.spines['top'].set_color('#333366')
        ax.spines['left'].set_color('#333366')
        ax.spines['right'].set_color('#333366')
        ax.xaxis.label.set_color('#aaaacc')
        ax.yaxis.label.set_color('#aaaacc')
        ax.title.set_color(colors['cyan'])

    # 1) Episode Rewards
    ax = axes[0, 0]
    ax.plot(episodes, agent.training_rewards, color=colors['dim'], alpha=0.3, linewidth=0.5)
    x_smoothed, smoothed = smooth(agent.training_rewards)
    ax.plot(x_smoothed, smoothed, color=colors['cyan'], linewidth=2, label='Smoothed (50ep)')
    ax.set_title("Episode Rewards")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend(facecolor='#1a1a3a', edgecolor='#333366', labelcolor=colors['cyan'])

    # 2) Episode Kills
    ax = axes[0, 1]
    ax.plot(episodes, agent.training_kills, color=colors['dim'], alpha=0.3, linewidth=0.5)
    x_smoothed, smoothed_kills = smooth(agent.training_kills)
    ax.plot(x_smoothed, smoothed_kills, color=colors['magenta'], linewidth=2, label='Smoothed (50ep)')
    ax.set_title("Kills per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Kills")
    ax.legend(facecolor='#1a1a3a', edgecolor='#333366', labelcolor=colors['magenta'])

    # 3) Epsilon Decay
    ax = axes[1, 0]
    ax.plot(episodes, agent.training_epsilons, color=colors['yellow'], linewidth=2)
    ax.set_title("Epsilon Decay (Exploration Rate)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.axhline(y=EPSILON_MIN, color=colors['red'], linestyle='--', alpha=0.5, label=f'Min eps = {EPSILON_MIN}')
    ax.legend(facecolor='#1a1a3a', edgecolor='#333366', labelcolor=colors['yellow'])

    # 4) Steps Survived
    ax = axes[1, 1]
    ax.plot(episodes, agent.training_steps, color=colors['dim'], alpha=0.3, linewidth=0.5)
    x_smoothed, smoothed_steps = smooth(agent.training_steps)
    ax.plot(x_smoothed, smoothed_steps, color=colors['green'], linewidth=2, label='Smoothed (50ep)')
    ax.set_title("Steps Survived per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.legend(facecolor='#1a1a3a', edgecolor='#333366', labelcolor=colors['green'])

    plt.suptitle("ARENA SURVIVOR - Q-Learning Training Curves",
                 fontsize=16, color=colors['cyan'], fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"[PLOT] Training curves saved to {save_path}")
