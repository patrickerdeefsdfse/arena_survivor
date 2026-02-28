"""
Arena Survivor - Main Entry Point
==================================
A cyberpunk-themed arena survival game with Q-Learning AI.

CDS524 Assignment 1 - Reinforcement Learning Game Design

How to run:
    python main.py

Controls:
    [T] - Start training (Q-Learning trains the agent)
    [P] - Play mode (watch the trained agent play)
    [H] - Human play mode (play the game yourself!)
    [R] - Reset current episode
    [S] - Save Q-table to file
    [L] - Load Q-table from file
    [G] - Generate training curve plots
    [+] - Increase game speed
    [-] - Decrease game speed
    [ESC] - Quit

Human play controls:
    Arrow keys / WASD - Move (combine for diagonals)
    SPACE - Attack nearest enemy
"""

import pygame
import sys
import os
import time
import random

from config import *
from environment import ArenaEnvironment
from agent import QLearningAgent
from renderer import CyberpunkRenderer
from plotter import plot_training_curves


class ArenaSurvivorGame:
    """Main game class that manages the game loop, training, and rendering."""

    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Arena Survivor // Cyberpunk Q-Learning")

        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()
        self.renderer = CyberpunkRenderer(self.screen)

        self.env = ArenaEnvironment()
        self.agent = QLearningAgent()

        self.mode = 'menu'  # 'menu', 'train', 'play', 'human', 'game_over'
        self.game_speed = 10  # steps per second in play mode
        self.human_speed = 8  # steps per second in human mode
        self.training_speed = 0  # 0 = max speed (no render during training)
        self.running = True

        self.current_state = None
        self.step_timer = 0
        self.training_episode = 0
        self.is_training = False

        # Auto-load if saved Q-table exists
        if os.path.exists("q_table.pkl"):
            self.agent.load("q_table.pkl")

        # Set random seed for reproducibility
        if RANDOM_SEED is not None:
            random.seed(RANDOM_SEED)

    def run(self):
        """Main game loop."""
        self.current_state = self.env.reset()

        while self.running:
            self._handle_events()

            if self.mode == 'train':
                self._training_step()
            elif self.mode == 'play':
                self._play_step()
            elif self.mode == 'human':
                self._human_step()

            self._render()
            self.clock.tick(FPS)

        pygame.quit()
        sys.exit()

    def _handle_events(self):
        """Handle keyboard and window events."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False

                elif event.key == pygame.K_t:
                    # Start training
                    self._start_training()

                elif event.key == pygame.K_p:
                    # Play mode (AI)
                    self.mode = 'play'
                    self.current_state = self.env.reset()
                    self.is_training = False
                    print("[MODE] Play mode - watching trained agent")

                elif event.key == pygame.K_h:
                    # Human play mode
                    self.mode = 'human'
                    self.current_state = self.env.reset()
                    self.is_training = False
                    print("[MODE] Human mode - use Arrow/WASD to move, SPACE to attack")

                elif event.key == pygame.K_r:
                    # Reset
                    self.current_state = self.env.reset()
                    if self.mode == 'game_over':
                        self.mode = 'human'

                elif event.key == pygame.K_s:
                    self.agent.save("q_table.pkl")

                elif event.key == pygame.K_l:
                    self.agent.load("q_table.pkl")

                elif event.key == pygame.K_g:
                    plot_training_curves(self.agent)

                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    self.game_speed = min(120, self.game_speed + 5)
                    print(f"[SPEED] {self.game_speed} steps/sec")

                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.game_speed = max(1, self.game_speed - 5)
                    print(f"[SPEED] {self.game_speed} steps/sec")

    def _start_training(self):
        """Start or resume training."""
        self.is_training = True
        self.mode = 'train'
        start_episode = len(self.agent.training_rewards)
        target_episodes = start_episode + NUM_TRAINING_EPISODES

        print(f"\n{'='*60}")
        print(f"  TRAINING START: Episodes {start_episode + 1} -> {target_episodes}")
        print(f"  alpha={self.agent.alpha:.4f}  gamma={self.agent.gamma}  eps={self.agent.epsilon:.4f}")
        print(f"{'='*60}\n")

        for episode in range(start_episode + 1, target_episodes + 1):
            self.training_episode = episode
            self.env.episode_number = episode

            state = self.env.reset()
            done = False
            episode_reward = 0

            while not done:
                # Handle events even during training (for ESC, etc.)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                        return
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            self.is_training = False
                            self.mode = 'play'
                            print(f"\n[TRAIN] Training interrupted at episode {episode}")
                            return

                action = self.agent.choose_action(state, training=True)
                next_state, reward, done, info = self.env.step(action)
                self.agent.update(state, action, reward, next_state, done)

                state = next_state
                episode_reward += reward

            # Episode finished
            self.agent.decay_epsilon()
            self.agent.decay_alpha()
            self.agent.training_rewards.append(episode_reward)
            self.agent.training_steps.append(self.env.step_count)
            self.agent.training_kills.append(self.env.agent.kills)
            self.agent.training_epsilons.append(self.agent.epsilon)

            # Logging
            if episode % 100 == 0:
                last_100_r = self.agent.training_rewards[-100:]
                last_100_k = self.agent.training_kills[-100:]
                avg_r = sum(last_100_r) / len(last_100_r)
                avg_k = sum(last_100_k) / len(last_100_k)
                print(f"  EP {episode:>5d} | Avg R: {avg_r:>7.1f} | Avg K: {avg_k:.1f} | "
                      f"eps: {self.agent.epsilon:.4f} | States: {len(self.agent.q_table)}")

            # Render occasionally during training
            if episode % DISPLAY_TRAINING_EVERY == 0 or episode == target_episodes:
                last_100_r = self.agent.training_rewards[-100:]
                last_100_k = self.agent.training_kills[-100:]
                avg_r = sum(last_100_r) / len(last_100_r)
                avg_k = sum(last_100_k) / len(last_100_k)

                extra = {
                    'episode': episode,
                    'epsilon': self.agent.epsilon,
                }
                self.renderer.render(self.env, self.agent, 'train', extra)
                self.renderer.draw_training_progress(
                    episode, target_episodes, avg_r, avg_k, self.agent.epsilon)
                pygame.display.flip()

        # Training complete
        print(f"\n{'='*60}")
        print(f"  TRAINING COMPLETE: {target_episodes} episodes")
        stats = self.agent.get_stats_summary()
        if isinstance(stats, dict):
            print(f"  States explored: {stats['total_states']}")
            print(f"  Avg reward (last 100): {stats['avg_reward_last_100']:.1f}")
            print(f"  Avg kills (last 100): {stats['avg_kills_last_100']:.1f}")
            print(f"  Best episode reward: {stats['max_reward']:.1f}")
        print(f"{'='*60}\n")

        # Auto-save after training
        self.agent.save("q_table.pkl")
        plot_training_curves(self.agent)

        self.is_training = False
        self.mode = 'play'
        self.current_state = self.env.reset()

    def _play_step(self):
        """Execute one step in play mode at controlled speed."""
        self.step_timer += self.game_speed
        while self.step_timer >= FPS:
            self.step_timer -= FPS
            if self.mode == 'game_over':
                break

            action = self.agent.choose_action(self.current_state, training=False)
            self.current_state, reward, done, info = self.env.step(action)

            if done:
                self.mode = 'game_over'
                break

    def _training_step(self):
        """Training is handled in _start_training() - this is a placeholder."""
        pass

    # Key-to-direction mapping for human play: (dx, dy) -> action
    _DIR_TO_ACTION = {
        (0, -1): 0,   # N
        (1, -1): 1,   # NE
        (1, 0): 2,    # E
        (1, 1): 3,    # SE
        (0, 1): 4,    # S
        (-1, 1): 5,   # SW
        (-1, 0): 6,   # W
        (-1, -1): 7,  # NW
        (0, 0): 8,    # STAY
    }

    def _human_step(self):
        """Execute one step in human play mode based on keyboard input."""
        self.step_timer += self.human_speed
        if self.step_timer < FPS:
            return
        self.step_timer -= FPS

        if self.mode == 'game_over':
            return

        keys = pygame.key.get_pressed()

        # Space = attack
        if keys[pygame.K_SPACE]:
            action = 9  # ATTACK
        else:
            # Arrow keys / WASD for movement
            dx, dy = 0, 0
            if keys[pygame.K_UP] or keys[pygame.K_w]:
                dy = -1
            if keys[pygame.K_DOWN] or keys[pygame.K_s]:
                dy = 1
            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                dx = -1
            if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                dx = 1
            action = self._DIR_TO_ACTION[(dx, dy)]

        self.current_state, reward, done, info = self.env.step(action)

        if done:
            self.mode = 'game_over'

    def _render(self):
        """Render the current frame."""
        extra = {
            'episode': self.training_episode,
            'epsilon': self.agent.epsilon,
        }

        self.renderer.render(self.env, self.agent, self.mode, extra)

        if self.mode == 'game_over':
            self.renderer.draw_game_over(self.env)

        if self.mode == 'menu':
            self._draw_menu()

        pygame.display.flip()

    def _draw_menu(self):
        """Draw the start menu overlay."""
        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        self.screen.blit(overlay, (0, 0))

        font_title = pygame.font.SysFont("Consolas", 48, bold=True)
        font_sub = pygame.font.SysFont("Consolas", 20)
        font_info = pygame.font.SysFont("Consolas", 16)

        cx = WINDOW_WIDTH // 2

        # Title
        title = font_title.render("ARENA SURVIVOR", True, COLOR_NEON_CYAN)
        self.screen.blit(title, title.get_rect(center=(cx, 180)))

        subtitle = font_sub.render("// Q-LEARNING CYBERPUNK COMBAT ARENA //", True, COLOR_NEON_MAGENTA)
        self.screen.blit(subtitle, subtitle.get_rect(center=(cx, 240)))

        # Menu options
        options = [
            ("[T]  TRAIN AI AGENT", COLOR_NEON_YELLOW),
            ("[H]  HUMAN PLAY (you play!)", COLOR_NEON_CYAN),
            ("[P]  WATCH AI AGENT", COLOR_NEON_GREEN),
            ("[L]  LOAD SAVED Q-TABLE", COLOR_NEON_BLUE),
            ("[ESC]  QUIT", COLOR_NEON_RED),
        ]
        y = 320
        for text, color in options:
            surf = font_sub.render(text, True, color)
            self.screen.blit(surf, surf.get_rect(center=(cx, y)))
            y += 45

        # Info
        info_lines = [
            "CDS524 Assignment 1 - Reinforcement Learning Game Design",
            f"Grid: {GRID_SIZE}x{GRID_SIZE}  |  Actions: {NUM_ACTIONS}  |  "
            f"alpha={LEARNING_RATE}  gamma={DISCOUNT_FACTOR}  eps={EPSILON_START}",
        ]
        y = 560
        for line in info_lines:
            surf = font_info.render(line, True, COLOR_TEXT_DIM)
            self.screen.blit(surf, surf.get_rect(center=(cx, y)))
            y += 25


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    game = ArenaSurvivorGame()
    game.run()
